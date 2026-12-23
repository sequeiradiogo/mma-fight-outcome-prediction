"""
rolling.py — Compute pre-fight rolling statistics and upsert into the database.

Reads from and writes to the UFCStats DB (config.DB_PATH = db/ufc_ufcstats.db).
Every stat is shifted so a fighter's row for fight N only contains data
from fights 1 … N-1 — no future leakage.

Run:
    python db/rolling.py

Or import and call main(db_path=...) directly.
"""

import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Project imports ───────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import DB_BACKUPS_KEEP, DB_PATH
from db.backup import backup_db
from utils.logger import get_logger

log = get_logger(__name__)

pd.set_option("display.max_columns", None)

# ── Column groups ─────────────────────────────────────────────────────────────
_STATS        = ["body", "clinch", "dist", "ground", "head", "leg", "sig_str", "td", "total_str"]
_LANDED_COLS  = [s + "_landed"  for s in _STATS]
_ATMPTED_COLS = [s + "_atmpted" for s in _STATS]
_ACC_COLS     = [s + "_acc"     for s in _STATS]
_SUM_STATS    = ["ctrl", "kd", "sub_att"]
_AVG_STATS    = [
    "landed_body_per", "landed_clinch_per", "landed_dist_per",
    "landed_ground_per", "landed_head_per", "landed_leg_per",
]
_ROLLING_STATS        = ["losses", "wins"]
_TIME_DEPENDENT_STATS = ["sub_avg", "td_avg", "splm"]
_RELATIVE_STATS       = ["sapm", "str_def", "td_def", "head_def", "body_def", "dist_def", "ground_def"]

_TARGET_TABLE = "fight_stats"
_MATCH_COLS   = ["fight_id", "fighter_id"]
_BATCH        = 1000
_BUSY_TIMEOUT = 30_000


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_raw_data(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load fight_stats joined with fight metadata."""
    query = """
        SELECT fs.*, f.winner_id, f.match_time_sec,
               f.finish_round, f.r_fighter_id, f.b_fighter_id,
               f.date AS fight_date
        FROM fight_stats AS fs
        JOIN fights AS f ON fs.fight_id = f.fight_id
    """
    df = pd.read_sql_query(query, conn)
    # Order by fights.date, not fight_stats.date: rows inserted without a
    # fight_stats.date sort last (NaT) and then by fight_id hash, which
    # scrambled the chronology of fighters with several such rows.
    df["date"] = pd.to_datetime(df.pop("fight_date"))

    # Only coerce columns that are actually present (UFCStats schema omits some
    # mdabbert-only columns like wins/losses and landed_*_per percentages).
    present = set(df.columns)
    numeric_cols = [c for c in _LANDED_COLS + _ATMPTED_COLS + _SUM_STATS + _AVG_STATS + _ROLLING_STATS
                    if c in present]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    # UFCStats schema: compute location-share percentages from raw counts.
    if "landed_body_per" not in df.columns:
        _sig = df["sig_str_landed"].replace(0, float("nan"))
        _loc_map = {
            "landed_body_per":   "body_landed",
            "landed_clinch_per": "clinch_landed",
            "landed_dist_per":   "dist_landed",
            "landed_ground_per": "ground_landed",
            "landed_head_per":   "head_landed",
            "landed_leg_per":    "leg_landed",
        }
        for col, src in _loc_map.items():
            df[col] = (df[src] / _sig).fillna(0)

    # UFCStats schema: wins/losses not stored natively in fight_stats; rolling.py
    # computes and upserts them on each run. Detect UFCStats schema by the presence
    # of raw per-fight columns (kd) that only exist in UFCStats, not mdabbert.
    # On UFCStats schema, always reset to 0 so _compute_win_loss uses pure DB-derived
    # cumulative counts -- avoids corruption on second and subsequent runs.
    is_ufcstats = "kd" in df.columns
    if "wins" not in df.columns or is_ufcstats:
        df["wins"]   = 0
        df["losses"] = 0
        df["_wins_losses_absent"] = True
    else:
        df["_wins_losses_absent"] = False

    # UFCStats schema: time-dependent and relative stats are computed by rolling.py,
    # not stored in fight_stats. Initialise to 0 so column-selection in the compute
    # functions does not KeyError; values are overwritten before being used.
    for col in _TIME_DEPENDENT_STATS + _RELATIVE_STATS:
        if col not in df.columns:
            df[col] = 0.0

    # Sort order is CRITICAL for correct rolling calculation
    df = df.sort_values(
        ["fighter_id", "date", "fight_id", "r_fighter_id", "b_fighter_id"]
    ).reset_index(drop=True)

    log.info("Loaded %d fight-stat rows for %d unique fighters.", len(df), df["fighter_id"].nunique())
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Rolling-stat computation helpers
# ══════════════════════════════════════════════════════════════════════════════

def _compute_win_loss(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cumulative wins/losses *before* each fight (shift-based)."""
    wins_losses_absent = bool(df["_wins_losses_absent"].iloc[0]) if "_wins_losses_absent" in df.columns else False
    rolling = df[["fighter_id", "date", "winner_id", "corner"] + _ROLLING_STATS].copy()
    rolling["is_win"]  = (rolling["fighter_id"] == rolling["winner_id"]).astype(int)
    # Exclude No Contests (winner_id IS NULL / NaN) and DQ/Overturned oddities
    # where winner_id may be the string "None". Neither counts as a loss.
    rolling["is_loss"] = (
        (rolling["fighter_id"] != rolling["winner_id"]) &
        rolling["winner_id"].notna() &
        (rolling["winner_id"] != "None")
    ).astype(int)

    grp = rolling.groupby("fighter_id")
    rolling["wins_shift"]   = grp["is_win"].shift(1).fillna(0).astype(int)
    rolling["losses_shift"] = grp["is_loss"].shift(1).fillna(0).astype(int)
    rolling["wins_prov"]    = grp["wins_shift"].cumsum().astype(int)
    rolling["losses_prov"]  = grp["losses_shift"].cumsum().astype(int)

    if wins_losses_absent:
        # UFCStats schema: complete fight history is in the DB, so DB-derived
        # cumulative counts are authoritative — no mdabbert offset needed.
        rolling["wins"]   = rolling["wins_prov"]
        rolling["losses"] = rolling["losses_prov"]
    else:
        rolling["wins"]   = rolling["wins_prov"]   + (rolling["wins"]   - grp["is_win"].transform("sum"))
        rolling["losses"] = rolling["losses_prov"] + (rolling["losses"] - grp["is_loss"].transform("sum"))

    rolling["outcome"] = np.where(
        rolling["is_win"],
        rolling["corner"],
        np.where(
            rolling["is_loss"] & (rolling["corner"] == "Blue"), "Red",
            np.where(rolling["is_loss"] & (rolling["corner"] == "Red"), "Blue", "NA"),
        ),
    )
    drop_cols = [
        "is_win", "is_loss", "wins_prov", "losses_prov",
        "wins_shift", "losses_shift", "fighter_id", "date", "winner_id",
    ]
    return rolling.drop(columns=drop_cols)


def _compute_cumulative_stats(df: pd.DataFrame) -> tuple:
    """Compute cumulative landed/attempted/accuracy/other stats before each fight."""
    grp = df.groupby("fighter_id")

    cum_landed  = grp[_LANDED_COLS].cumsum()
    cum_atmpted = grp[_ATMPTED_COLS].cumsum()
    cum_others  = grp[_SUM_STATS].cumsum()
    cum_avg     = grp[_AVG_STATS].cumsum()

    prior_landed  = cum_landed.groupby(df["fighter_id"]).shift(1).fillna(0)
    prior_atmpted = cum_atmpted.groupby(df["fighter_id"]).shift(1).fillna(0)
    prior_others  = cum_others.groupby(df["fighter_id"]).shift(1).fillna(0)
    prior_avg     = cum_avg.groupby(df["fighter_id"]).shift(1).fillna(0)

    prior_counts = df.groupby("fighter_id").cumcount().replace(0, np.nan)
    prior_avg    = prior_avg.div(prior_counts, axis=0).fillna(0)

    raw_acc    = (prior_landed.values / prior_atmpted.values) * 100
    prior_acc  = pd.DataFrame(raw_acc, columns=_ACC_COLS).fillna(0)

    return prior_landed, prior_atmpted, prior_acc, prior_others, prior_avg


def _compute_time_dependent(df: pd.DataFrame, prior_landed: pd.DataFrame, prior_others: pd.DataFrame) -> pd.DataFrame:
    """Compute per-minute / per-15-min stats from cumulative fight time."""
    td = df[["fighter_id", "date", "match_time_sec", "finish_round"] + _TIME_DEPENDENT_STATS].copy()
    td["fight_time"]      = td["match_time_sec"] + (td["finish_round"] - 1) * 300
    td["total_fight_time"] = (
        td.groupby("fighter_id")["fight_time"].cumsum()
          .groupby(df["fighter_id"]).shift(1).fillna(0)
    )

    time_div = td["total_fight_time"].replace(0, np.nan)
    td["td_avg"]  = (prior_landed["td_landed"]    / time_div) * 15 * 60
    td["sub_avg"] = (prior_others["sub_att"]       / time_div) * 15 * 60
    td["splm"]    = (prior_landed["sig_str_landed"] / time_div) * 60
    td = td.fillna(0)

    td = td.drop(columns=["date", "fighter_id", "match_time_sec", "finish_round", "fight_time"])
    return td


def _compute_relative_stats(df: pd.DataFrame, total_fight_time: pd.Series) -> pd.DataFrame:
    """Compute strike/takedown defense and strikes absorbed per minute."""
    _zone_cols = ["head", "body", "dist", "ground"]
    _zone_atm_src  = [f"{z}_atmpted" for z in _zone_cols]
    _zone_land_src = [f"{z}_landed"  for z in _zone_cols]

    rel = df[[
        "fighter_id", "date", "fight_id",
        "r_fighter_id", "b_fighter_id",
        "td_atmpted", "td_landed",
        "sig_str_atmpted", "sig_str_landed",
    ] + _RELATIVE_STATS].copy()

    rel["opponent_id"] = np.where(
        rel["fighter_id"] == rel["r_fighter_id"],
        rel["b_fighter_id"],
        rel["r_fighter_id"],
    )

    opp = df[[
        "fight_id", "fighter_id",
        "td_atmpted", "td_landed",
        "sig_str_atmpted", "sig_str_landed",
    ] + _zone_atm_src + _zone_land_src].rename(
        columns={
            "fighter_id":      "opp_id",
            "td_atmpted":      "td_atmpted_against",
            "td_landed":       "td_landed_against",
            "sig_str_atmpted": "sig_str_atmpted_against",
            "sig_str_landed":  "sig_str_landed_against",
            **{f"{z}_atmpted": f"{z}_atmpted_against" for z in _zone_cols},
            **{f"{z}_landed":  f"{z}_landed_against"  for z in _zone_cols},
        }
    )
    rel = rel.merge(opp, left_on=["fight_id", "opponent_id"], right_on=["fight_id", "opp_id"], how="left")
    rel = rel.drop(columns=["opp_id"])

    against_cols = (
        ["td_atmpted_against", "td_landed_against", "sig_str_atmpted_against", "sig_str_landed_against"]
        + [f"{z}_atmpted_against" for z in _zone_cols]
        + [f"{z}_landed_against"  for z in _zone_cols]
    )
    rel[against_cols] = rel.groupby("fighter_id")[against_cols].transform(
        lambda g: g.cumsum().shift(1).fillna(0)
    )

    rel["str_def"] = (
        ((rel["sig_str_atmpted_against"] - rel["sig_str_landed_against"]) / rel["sig_str_atmpted_against"]) * 100
    ).fillna(0)
    rel["sapm"] = (rel["sig_str_landed_against"] / total_fight_time.replace(0, np.nan) * 60).fillna(0)
    rel["td_def"] = (
        ((rel["td_atmpted_against"] - rel["td_landed_against"]) / rel["td_atmpted_against"]) * 100
    ).fillna(0)

    # Zone-specific defense: how well the fighter prevents opponent zone strikes
    for z in _zone_cols:
        att  = rel[f"{z}_atmpted_against"]
        land = rel[f"{z}_landed_against"]
        rel[f"{z}_def"] = ((att - land) / att * 100).fillna(0)

    drop = [
        "fighter_id", "date", "fight_id", "r_fighter_id", "b_fighter_id",
        "td_atmpted", "td_landed", "sig_str_atmpted", "sig_str_landed",
        "td_atmpted_against", "td_landed_against",
        "sig_str_atmpted_against", "sig_str_landed_against",
    ] + [f"{z}_atmpted_against" for z in _zone_cols] + [f"{z}_landed_against" for z in _zone_cols]
    return rel.drop(columns=drop)


# ══════════════════════════════════════════════════════════════════════════════
# Assemble final DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def build_prior_df(df: pd.DataFrame) -> pd.DataFrame:
    """Combine all rolling-stat components into a single DataFrame."""
    log.info("Computing win/loss rolling stats…")
    rolling = _compute_win_loss(df)

    log.info("Computing cumulative landed/attempted/accuracy stats…")
    prior_landed, prior_atmpted, prior_acc, prior_others, prior_avg = _compute_cumulative_stats(df)

    log.info("Computing time-dependent stats (splm, td_avg, sub_avg)…")
    time_dep = _compute_time_dependent(df, prior_landed, prior_others)

    log.info("Computing relative stats (str_def, sapm, td_def)…")
    relative = _compute_relative_stats(df, time_dep["total_fight_time"])

    # weight is derived from division at ingest time; guard in case of older DBs
    if "weight" not in df.columns:
        df = df.copy()
        df["weight"] = pd.NA

    # Drop the sentinel column used by _compute_win_loss before concat
    df = df.drop(columns=["_wins_losses_absent"], errors="ignore")

    prior_df = pd.concat(
        [
            df[["fighter_id", "date", "fight_id", "corner",
                "dob", "height", "reach", "stance", "weight"]].reset_index(drop=True),
            prior_landed.reset_index(drop=True),
            prior_atmpted.reset_index(drop=True),
            prior_acc.reset_index(drop=True),
            prior_others.reset_index(drop=True),
            prior_avg.reset_index(drop=True),
            rolling.reset_index(drop=True),
            time_dep.reset_index(drop=True),
            relative.reset_index(drop=True),
        ],
        axis=1,
    )

    # Remove any duplicate columns (e.g. sapm, str_def, td_def from original + computed)
    prior_df = prior_df.loc[:, ~prior_df.columns.duplicated()]
    log.info("Prior DataFrame built. Shape: %s", prior_df.shape)
    return prior_df


# ══════════════════════════════════════════════════════════════════════════════
# DB upsert
# ══════════════════════════════════════════════════════════════════════════════

def upsert_to_db(prior_df: pd.DataFrame, db_path: Path) -> None:
    """Backup the DB and upsert the computed rolling stats into fight_stats."""
    # ── Backup ────────────────────────────────────────────────────────────────
    backup = backup_db(db_path)
    log.info("DB backup created: %s (keeping the last %d)", backup, DB_BACKUPS_KEEP)

    # ── Prepare export df ────────────────────────────────────────────────────
    df_export = prior_df.copy()
    for col, dtype in df_export.dtypes.items():
        if pd.api.types.is_datetime64_any_dtype(dtype):
            df_export[col] = df_export[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT};")
    cur = conn.cursor()

    try:
        # Ensure table exists
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (_TARGET_TABLE,))
        if cur.fetchone() is None:
            raise RuntimeError(f"Target table '{_TARGET_TABLE}' not found.")

        # Add any columns from prior_df that don't yet exist in the table.
        cur.execute(f"PRAGMA table_info({_TARGET_TABLE})")
        existing_cols = {row[1] for row in cur.fetchall()}
        for col in df_export.columns:
            if col not in existing_cols:
                col_type = "TEXT" if df_export[col].dtype == object else "REAL"
                log.info("Adding column '%s' (%s) to '%s'…", col, col_type, _TARGET_TABLE)
                cur.execute(f'ALTER TABLE "{_TARGET_TABLE}" ADD COLUMN "{col}" {col_type}')
        conn.commit()

        # Unique index for upsert
        idx = f"idx_{_TARGET_TABLE}_{'_'.join(_MATCH_COLS)}_unique"
        cur.execute(f"""
            CREATE UNIQUE INDEX IF NOT EXISTS "{idx}"
            ON "{_TARGET_TABLE}" ({",".join(_MATCH_COLS)});
        """)
        conn.commit()

        # Determine write columns (intersection of DF and DB).
        # Exclude raw per-fight stats written by the scraper -- rolling.py only
        # writes derived/computed stats to avoid double-cumulation on repeated runs.
        # kd/ctrl/sub_att (_SUM_STATS) are read from fight_stats to compute their
        # cumulative, so writing them back would cause double-cumulation on re-runs.
        # total_fight_time is computed from match_time_sec (fights table) and is
        # never read from fight_stats, so it has no double-cumulation risk and IS
        # written so that debut fighters show 0.
        _SCRAPER_COLS = set(_LANDED_COLS + _ATMPTED_COLS + _SUM_STATS)
        cur.execute(f'PRAGMA table_info("{_TARGET_TABLE}");')
        tgt_cols  = {r[1] for r in cur.fetchall()}
        write_cols = [
            c for c in df_export.columns
            if c in tgt_cols and c not in _SCRAPER_COLS
        ]
        if not write_cols:
            raise RuntimeError("No matching columns to write.")

        cols_sql    = ",".join([f'"{c}"' for c in write_cols])
        placeholders = ",".join(["?"] * len(write_cols))
        set_clause  = ", ".join(
            [f'"{c}" = excluded."{c}"' for c in write_cols if c not in _MATCH_COLS]
        )
        sql = (
            f'INSERT INTO "{_TARGET_TABLE}" ({cols_sql}) VALUES ({placeholders}) '
            f'ON CONFLICT({",".join(_MATCH_COLS)}) DO UPDATE SET {set_clause};'
        )

        rows  = df_export[write_cols].where(df_export[write_cols].notnull(), None).values.tolist()
        total = len(rows)
        log.info("Upserting %d rows (%d columns)…", total, len(write_cols))
        t0 = time.time()

        for i in range(0, total, _BATCH):
            cur.executemany(sql, rows[i : i + _BATCH])
            conn.commit()
            log.info(
                "  Batch %d/%d done.", i // _BATCH + 1, math.ceil(total / _BATCH)
            )

        log.info("Upsert complete in %.2fs.", time.time() - t0)

    finally:
        conn.close()
        log.info("DB connection closed.")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main(fighter_ids: set | None = None, db_path: Path | None = None) -> None:
    """
    Compute rolling stats and upsert into the DB.

    Pass *fighter_ids* to only recompute stats for a specific subset of fighters
    (incremental mode used by refresh_data.py --auto). Rolling stats for each
    fighter are independent so a partial recompute is safe; upsert_to_db uses
    ON CONFLICT to update existing rows without touching others.

    Omit *fighter_ids* (or pass None) for a full rebuild of all fighters.
    Pass *db_path* to target a database other than the default DB_PATH (e.g.
    the UFCStats per-fight DB at config.DB_UFCSTATS_PATH).
    """
    target = db_path or DB_PATH
    if not target.exists():
        log.error("Database not found: %s", target)
        log.error("Run the ingestion step first.")
        sys.exit(1)

    log.info("Connecting to database: %s", target)
    conn = sqlite3.connect(str(target))
    df = load_raw_data(conn)
    conn.close()

    if fighter_ids:
        log.info(
            "Incremental mode: recomputing rolling stats for %d fighters.",
            len(fighter_ids),
        )
        df = df[df["fighter_id"].isin(fighter_ids)].copy()

    prior_df = build_prior_df(df)
    upsert_to_db(prior_df, target)
    log.info("Rolling stats update complete.")


if __name__ == "__main__":
    main()
