"""
predict.py — UFC Fight Outcome Predictor CLI
============================================

Usage
-----
    python predict.py "Fighter A" "Fighter B"
    python predict.py "Islam Makhachev" "Charles Oliveira" --model lr
    python predict.py "Jones" "Miocic" --division "light heavyweight" --title

Arguments
---------
    red_fighter   Name of the Red corner fighter (partial names OK)
    blue_fighter  Name of the Blue corner fighter (partial names OK)
    --model       Model to use: 'xgb' (default), 'lr', 'rf', 'lgbm', or 'mlp'
    --division    Weight division (optional — for division feature encoding)
    --title       Flag if this is a title fight (default: False)
    --five-rounds Scheduled for 5 rounds, e.g. a non-title main event (finish method only)

Notes
-----
- Models must have been trained first (ml/train_v1_models.py).
- Fighter stats are taken from their most recent recorded fight.
- ELO ratings are computed by replaying all historical fights.
- Recent form (win rate, finish rate, win streak) is computed from fight history.
"""

import argparse
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ── Allow imports from project root ──────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from config import (
    DB_PATH,
    DB_V1_PATH,
    DIV_REACH_STD,
    DIV_REACH_STD_FALLBACK,
    DIV_SPLM_STD,
    LEAGUE_DEF,
    DIV_SPLM_STD_FALLBACK,
    MODELS_V1_DIR,
    MODELS_V1_PROD_DIR,
    STARTING_ELO, K_FACTOR_NORMAL, K_FACTOR_PROVISIONAL, PROVISIONAL_LIMIT,
    GLICKO_START_R, GLICKO_START_RD,
    FINISH_CLASS_NAMES,
    DIVISIONS,
    EXCLUDE_STAT_KEYWORDS,
    EXCLUDED_FEATURES,
    RECENT_FORM_WINDOW,
    FINISH_METHOD_MAP,
    SOS_WINDOW,
    EWMA_SPAN,
    TRAJECTORY_WINDOW,
    NAME_ALIASES,
)
from ml.calibration import apply_temperature, symmetric_proba
from ml.opp_adjusted_defense import current_adj_defense
from ml.adj_performance import current_adj_land_ratio
from ml.pre_ufc import MODEL_FEATURES as PRE_UFC_FEATURES, current_model_features
from ml.shrinkage import OFF as SHRINK_OFF, SETTINGS_NAME as SHRINK_SETTINGS, read_settings, shrink_corner
from ml.ELO_calculator import build_elo_features, get_current_glicko_by_division, get_current_ratings
from utils.odds import print_value_bet_summary
from utils.logger import get_logger

log = get_logger(__name__)

_EPS = 1e-6


# ── UFCStats defensive stats lookup ─────────────────────────────

_DEFENSIVE_STAT_ZEROS = {
    "sapm": 0.0, "str_def": 0.0, "td_def": 0.0,
    "head_acc": 0.0, "body_acc": 0.0, "leg_acc": 0.0, "dist_acc": 0.0,
    "head_def": 0.0, "body_def": 0.0, "dist_def": 0.0, "ground_def": 0.0,
}


def _restrict_to_before(conn: sqlite3.Connection, as_of: str) -> None:
    """Make *conn* see only fights before *as_of*, like the training row of a fight on that date.

    Shadows fights / fight_stats / fight_stats_rounds with TEMP views (the temp
    schema wins for unqualified names; nothing is written to the DB file), so
    every history replay on this connection -- ELO, SOS, KO vulnerability,
    EWMA, round-1 and opponent-adjusted stats -- stops at as_of, not just the
    helpers that take a before_date. Without it, re-predicting a past event on
    a DB that already holds it leaked the result into those features. A no-op
    when the DB has nothing from as_of on (the normal upcoming-event case).
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of or ""):
        raise ValueError(f"as_of must be YYYY-MM-DD, got {as_of!r}")
    if not conn.execute("SELECT 1 FROM fights WHERE date >= ? LIMIT 1", (as_of,)).fetchone():
        return
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    keep = f"SELECT fight_id FROM main.fights WHERE date < '{as_of}'"
    conn.execute(f"CREATE TEMP VIEW fights AS SELECT * FROM main.fights WHERE date < '{as_of}'")
    for t in ("fight_stats", "fight_stats_rounds"):
        if t in tables:
            conn.execute(f"CREATE TEMP VIEW {t} AS SELECT * FROM main.{t} WHERE fight_id IN ({keep})")


def _get_ufcstats_defensive_stats(
    conn_ufcstats: sqlite3.Connection, fighter_name: str, fighter_id: str | None = None
) -> dict:
    """
    Return the most recent pre-fight sapm/str_def/td_def/zone-accuracy/zone-defense
    for a fighter from the UFCStats DB, matched by *fighter_id* or exact name.
    Returns zeros on no match.
    """
    fid = fighter_id or _resolve_ufcstats_id(conn_ufcstats, fighter_name)
    if not fid:
        return dict(_DEFENSIVE_STAT_ZEROS)
    stats = conn_ufcstats.execute(
        """
        SELECT CAST(fs.sapm     AS REAL), CAST(fs.str_def  AS REAL), CAST(fs.td_def   AS REAL),
               CAST(fs.head_acc AS REAL), CAST(fs.body_acc AS REAL), CAST(fs.leg_acc  AS REAL),
               CAST(fs.dist_acc AS REAL),
               CAST(fs.head_def AS REAL), CAST(fs.body_def AS REAL),
               CAST(fs.dist_def AS REAL), CAST(fs.ground_def AS REAL)
        FROM fight_stats fs
        JOIN fights f ON fs.fight_id = f.fight_id
        WHERE fs.fighter_id = ?
        ORDER BY f.date DESC, f.fight_id DESC
        LIMIT 1
        """,
        (fid,),
    ).fetchone()
    if not stats:
        return dict(_DEFENSIVE_STAT_ZEROS)
    keys = ["sapm", "str_def", "td_def", "head_acc", "body_acc", "leg_acc",
            "dist_acc", "head_def", "body_def", "dist_def", "ground_def"]
    return {k: float(v or 0) for k, v in zip(keys, stats)}


# Zone accuracy / defence keys returned by compute_live_career_stats()
_ZONE_KEYS = ("head_acc", "body_acc", "leg_acc", "dist_acc", "head_def", "body_def", "dist_def", "ground_def")


# ── Live career stat refresh from UFCStats DB ─────────────────────────────────

def _ufcstats_name(conn_ufcstats: sqlite3.Connection, *candidates: str | None) -> str | None:
    """
    Return the UFCStats fighters-table spelling of the first candidate that
    exists there (exact, NAME_ALIASES, then case-insensitive).

    compute_prediction() resolves names against ufc_v2.db, whose Kaggle-era
    spelling can differ from UFCStats ("Kai Kamaka" vs "Kai Kamaka III"); the
    live stats then silently fell back to the stale mdabbert snapshot.
    """
    for name in candidates:
        if not name:
            continue
        for cand in (name, NAME_ALIASES.get(name.lower().strip())):
            if not cand:
                continue
            row = conn_ufcstats.execute(
                "SELECT name FROM fighters WHERE name = ? COLLATE NOCASE LIMIT 1", (cand,)
            ).fetchone()
            if row:
                return row[0]
    return None


def _v1_fighter_for_ufcstats_id(
    conn: sqlite3.Connection, conn_ufcstats: sqlite3.Connection, ufcstats_id: str, name: str | None = None
) -> tuple[str, str, str]:
    """(ufc_v2.db fighter_id, display name, UFCStats name) for a known UFCStats fighter.

    ufc_v2.db only supplies the display name and the snapshot fallback, so a
    fighter it doesn't have yet (UFCStats history, no ufc_v2.db row) falls back
    to his UFCStats ID and name instead of failing name resolution.
    """
    row = conn_ufcstats.execute("SELECT name FROM fighters WHERE fighter_id = ?", (ufcstats_id,)).fetchone()
    if row is None:
        print(f"\n[ERROR]  No UFCStats fighter with id '{ufcstats_id}'.")
        sys.exit(1)
    us_name = row[0]
    # ufc_v2.db may hold the Kaggle spelling, which NAME_ALIASES maps to us_name
    kaggle = [k for k, v in NAME_ALIASES.items() if v.lower() == us_name.lower()]
    for cand in (us_name, name, *kaggle):
        if not cand:
            continue
        hit = conn.execute(
            "SELECT fighter_id, name FROM fighters WHERE name = ? COLLATE NOCASE LIMIT 1", (cand,)
        ).fetchone()
        if hit:
            return hit[0], hit[1], us_name
    log.info("%s has no ufc_v2.db row -- using UFCStats data only", us_name)
    return ufcstats_id, us_name, us_name


def _resolve_ufcstats_id(
    conn_ufcstats: sqlite3.Connection, name: str, before_date: str | None = None
) -> str | None:
    """Return the UFCStats hex fighter_id for an exact name match, or None.

    Different UFCStats fighters can share a name (two "Bruno Silva"s). Then the
    one who fought on *before_date* wins (rebuild_career_stats.py passes the
    fight's own date), else the one with the latest fight before it. Callers
    that already know the ID (predict_event.py) should pass it instead.
    """
    ids = [r[0] for r in conn_ufcstats.execute("SELECT fighter_id FROM fighters WHERE name = ?", (name,))]
    if len(ids) <= 1:
        return ids[0] if ids else None
    ranked = conn_ufcstats.execute(
        f"""
        SELECT fs.fighter_id,
               MAX(CASE WHEN f.date = ? THEN 1 ELSE 0 END)              AS fought_on,
               MAX(CASE WHEN ? IS NULL OR f.date < ? THEN f.date END)  AS last_before
        FROM fight_stats fs
        JOIN fights f ON f.fight_id = fs.fight_id
        WHERE fs.fighter_id IN ({",".join("?" * len(ids))})
        GROUP BY fs.fighter_id
        ORDER BY fought_on DESC, last_before DESC
        """,
        (before_date, before_date, before_date, *ids),
    ).fetchall()
    if not ranked:
        return ids[0]
    if not ranked[0][1]:
        log.warning("%d UFCStats fighters named '%s' -- using %s (latest fight %s); "
                    "pass the fighter ID to choose", len(ids), name, ranked[0][0], ranked[0][2])
    return ranked[0][0]


def compute_live_career_stats(
    conn_ufcstats: sqlite3.Connection,
    fighter_name: str,
    trajectory_window: int = TRAJECTORY_WINDOW,
    before_date: str | None = None,
    fighter_id: str | None = None,
) -> dict | None:
    """
    Recompute career aggregate stats and trajectory slopes from raw per-fight
    data in the UFCStats DB, including the fighter's most recent fight result.

    The mdabbert DB stores pre-fight snapshots, so its most recent row always
    lags one fight behind.  This function eliminates that gap by computing all
    career averages from scratch using cumulative sums over every fight on
    record.

    Slope computation matches the training pipeline: polyfit is applied to the
    series of *running career averages* (avg_sig_str_pct, splm, avg_td_pct)
    over the last trajectory_window fights -- NOT per-fight accuracy.

    Pass *before_date* ('YYYY-MM-DD') to get the pre-fight snapshot for a fight
    on that date: only fights strictly before it count, and age is taken at
    that date. Training features are built this way so they match live
    inference by construction.

    Pass *fighter_id* (UFCStats hex ID) when known -- names aren't unique.

    Returns None if the fighter cannot be found in the UFCStats DB.
    """
    fid = fighter_id or _resolve_ufcstats_id(conn_ufcstats, fighter_name, before_date)
    if fid is None:
        return None

    df = pd.read_sql_query(
        """
        SELECT f.date, f.method, f.winner_id,
               CAST(f.title_fight    AS INTEGER) AS title_fight,
               CAST(f.finish_round   AS INTEGER) AS finish_round,
               CAST(f.match_time_sec AS REAL)    AS match_time_sec,
               CAST(p.sig_str_landed  AS REAL)   AS p_sig_landed,
               CAST(p.sig_str_atmpted AS REAL)   AS p_sig_atmpted,
               CAST(p.td_landed       AS REAL)   AS p_td_landed,
               CAST(p.td_atmpted      AS REAL)   AS p_td_atmpted,
               CAST(p.sub_att         AS REAL)   AS p_sub_att,
               CAST(p.total_fight_time AS REAL)  AS pre_fight_time,
               CAST(o.sig_str_landed  AS REAL)   AS o_sig_landed,
               CAST(o.sig_str_atmpted AS REAL)   AS o_sig_atmpted,
               CAST(o.td_landed       AS REAL)   AS o_td_landed,
               CAST(o.td_atmpted      AS REAL)   AS o_td_atmpted,
               CAST(p.head_landed AS REAL) AS p_head_landed, CAST(p.head_atmpted AS REAL) AS p_head_atmpted,
               CAST(p.body_landed AS REAL) AS p_body_landed, CAST(p.body_atmpted AS REAL) AS p_body_atmpted,
               CAST(p.leg_landed  AS REAL) AS p_leg_landed,  CAST(p.leg_atmpted  AS REAL) AS p_leg_atmpted,
               CAST(p.dist_landed AS REAL) AS p_dist_landed, CAST(p.dist_atmpted AS REAL) AS p_dist_atmpted,
               CAST(o.head_landed AS REAL) AS o_head_landed, CAST(o.head_atmpted AS REAL) AS o_head_atmpted,
               CAST(o.body_landed AS REAL) AS o_body_landed, CAST(o.body_atmpted AS REAL) AS o_body_atmpted,
               CAST(o.dist_landed AS REAL) AS o_dist_landed, CAST(o.dist_atmpted AS REAL) AS o_dist_atmpted,
               CAST(o.ground_landed AS REAL) AS o_ground_landed, CAST(o.ground_atmpted AS REAL) AS o_ground_atmpted
        FROM fights f
        JOIN fight_stats p ON p.fight_id = f.fight_id AND p.fighter_id = ?
        JOIN fight_stats o ON o.fight_id = f.fight_id AND o.fighter_id != ?
        WHERE (? IS NULL OR f.date < ?)
        ORDER BY f.date ASC, f.fight_id ASC
        """,
        conn_ufcstats,
        params=(fid, fid, before_date, before_date),
    )
    if df.empty:
        return None

    df["won"] = (df["winner_id"] == fid).astype(int)

    # `pre_fight_time` (fight_stats.total_fight_time) is the CUMULATIVE seconds
    # fought BEFORE this fight (0 on debut) -- rolling.py writes it that way as
    # of commit a33e19e. It must NOT be re-summed across rows (each value already
    # contains every prior fight). To get the running total THROUGH each fight,
    # add that fight's own duration, computed the same way rolling.py does.
    df["own_fight_time"] = df["match_time_sec"] + (df["finish_round"] - 1) * 300
    df["cum_fight_time_sec"] = df["pre_fight_time"] + df["own_fight_time"]
    df["fight_time_min"] = df["cum_fight_time_sec"] / 60.0

    # Running cumulative sums for career average computation
    df["cum_sig_landed"]  = df["p_sig_landed"].cumsum()
    df["cum_sig_atmpted"] = df["p_sig_atmpted"].cumsum()
    df["cum_td_landed"]   = df["p_td_landed"].cumsum()
    df["cum_td_atmpted"]  = df["p_td_atmpted"].cumsum()
    df["cum_fight_time"]  = df["fight_time_min"]

    # Career average after each fight (matches mdabbert snapshot format)
    df["career_str_acc"] = np.where(
        df["cum_sig_atmpted"] > 0,
        df["cum_sig_landed"] / df["cum_sig_atmpted"],
        0.0,
    )
    df["career_td_acc"] = np.where(
        df["cum_td_atmpted"] > 0,
        df["cum_td_landed"] / df["cum_td_atmpted"],
        0.0,
    )
    df["career_splm"] = np.where(
        df["cum_fight_time"] > 0,
        df["cum_sig_landed"] / df["cum_fight_time"],
        0.0,
    )

    # Slope of career averages over last trajectory_window fights
    window_df = df.tail(trajectory_window)

    def _slope(series: pd.Series) -> float:
        vals = series.values.astype(float)
        valid = vals[~np.isnan(vals)]
        if len(valid) < 2:
            return 0.0
        return float(np.polyfit(np.arange(len(valid), dtype=float), valid, 1)[0])

    str_acc_slope = _slope(window_df["career_str_acc"])
    splm_slope    = _slope(window_df["career_splm"])
    td_acc_slope  = _slope(window_df["career_td_acc"])

    # Final career averages (after all fights) -- total career minutes is the
    # cumulative time THROUGH the most recent fight, not a sum of per-row values
    # (each row's fight_time_min is already a running total, see above).
    total_time = float(df["cum_fight_time"].iloc[-1])

    # Integrity guard: career minutes from the cumulative total_fight_time must
    # equal the sum of this fighter's own fight durations. A mismatch means the
    # DB is stale (rolling.py not re-run) or fights lack a duration -- the state
    # UFC 329 (2026-07-11) was predicted from, with live splm of 0.0 and 20.7.
    summed_secs = df["own_fight_time"].sum(min_count=len(df))
    if np.isnan(total_time) or np.isnan(summed_secs) or \
            abs(summed_secs - total_time * 60) > max(60.0, 0.01 * summed_secs):
        raise ValueError(
            f"Career fight time for {fighter_name} is inconsistent "
            f"(cumulative {total_time * 60:.0f}s vs per-fight sum {summed_secs:.0f}s) -- "
            "run scripts/check_db_health.py and re-run db/rolling.py"
        )

    avg_sig_str_pct = float(df["career_str_acc"].iloc[-1])
    avg_td_pct      = float(df["career_td_acc"].iloc[-1])
    splm            = float(df["career_splm"].iloc[-1])
    sapm            = df["o_sig_landed"].sum() / total_time if total_time > 0 else 0.0
    td_avg          = df["p_td_landed"].sum() / (total_time / 15.0) if total_time > 0 else 0.0
    avg_sub_att     = float(df["p_sub_att"].mean()) if not df.empty else 0.0

    valid_o_str = df[df["o_sig_atmpted"] > 0]
    str_def = (
        (1.0 - valid_o_str["o_sig_landed"].sum() / valid_o_str["o_sig_atmpted"].sum()) * 100.0
        if not valid_o_str.empty else 0.0
    )
    valid_o_td = df[df["o_td_atmpted"] > 0]
    td_def = (
        (1.0 - valid_o_td["o_td_landed"].sum() / valid_o_td["o_td_atmpted"].sum()) * 100.0
        if not valid_o_td.empty else 0.0
    )

    # Zone accuracy / defence over every fight to date -- the formulas rolling.py
    # uses for the training columns (cumulative landed / attempted x 100). The
    # stored fight_stats row for the latest fight is the snapshot *before* it,
    # so reading that (as this used to) lagged one fight behind training.
    def _pct(num: str, den: str, invert: bool = False) -> float:
        n = pd.to_numeric(df[num], errors="coerce").sum()
        d = pd.to_numeric(df[den], errors="coerce").sum()
        if d <= 0:
            return 0.0
        return float((d - n) / d * 100.0) if invert else float(n / d * 100.0)

    zone = {f"{z}_acc": _pct(f"p_{z}_landed", f"p_{z}_atmpted") for z in ("head", "body", "leg", "dist")}
    zone.update({f"{z}_def": _pct(f"o_{z}_landed", f"o_{z}_atmpted", invert=True)
                 for z in ("head", "body", "dist", "ground")})

    # Win/loss counts and methods — exclude No Contest fights (winner_id IS NULL)
    df_decided = df[df["winner_id"].notna()].copy()
    wins   = int((df_decided["won"] == 1).sum())
    losses = int((df_decided["won"] == 0).sum())

    def _fc(m):
        return FINISH_METHOD_MAP.get(m, -1)

    win_by_ko  = int(((df_decided["won"] == 1) & (df_decided["method"].map(_fc) == 1)).sum())
    win_by_sub = int(((df_decided["won"] == 1) & (df_decided["method"].map(_fc) == 2)).sum())
    win_by_dec_split     = int(((df_decided["won"] == 1) & (df_decided["method"] == "Decision - Split")).sum())
    win_by_dec_unanimous = int(((df_decided["won"] == 1) & (df_decided["method"] == "Decision - Unanimous")).sum())

    # Trailing streak and longest win streak — skip NC fights
    streak = 0
    max_win_streak = 0
    cur_win_streak = 0
    for won in df_decided["won"].tolist():
        if won:
            cur_win_streak += 1
            max_win_streak = max(max_win_streak, cur_win_streak)
        else:
            cur_win_streak = 0
    # Trailing streak
    streak = 0
    for won in reversed(df_decided["won"].tolist()):
        if streak == 0:
            streak = 1 if won else -1
        elif (streak > 0 and won) or (streak < 0 and not won):
            streak += 1 if won else -1
        else:
            break
    career_win_streak  = max(0,  streak)
    career_lose_streak = max(0, -streak)
    longest_win_streak = max_win_streak

    total_rounds_fought = int(df["finish_round"].fillna(0).sum())
    total_title_bouts   = int(df["title_fight"].fillna(0).astype(int).sum())

    # height/reach/dob are static per-fighter attributes (fighters table), not
    # per-fight history -- training reads height/reach the same way from the
    # fighters table (via the CSV/mdabbert snapshot). Without this, height_diff/
    # reach_diff/age_ratio_diff silently default to 0 for every prediction
    # (build_feature_vector falls back to red_stats.get(...), which was never
    # populated).
    phys_row = conn_ufcstats.execute(
        "SELECT height, reach, dob, stance FROM fighters WHERE fighter_id = ?", (fid,)
    ).fetchone()
    height = float(phys_row[0]) if phys_row and phys_row[0] is not None else 0.0
    reach  = float(phys_row[1]) if phys_row and phys_row[1] is not None else 0.0
    # build_feature_vector() reads stance for southpaw_adv_diff / both_southpaw;
    # without it every fighter defaulted to Orthodox and both were always 0.
    stance = (phys_row[3] or "Orthodox").strip() if phys_row else "Orthodox"
    # 30.0 fallback matches training's fillna(30.0) for unknown DOB
    # (ML_data_preparation_v1.py) -- keeps age_ratio_diff at 0 for unknowns
    # instead of distorting it with an artificial extreme age.
    age = 30.0
    if phys_row and phys_row[2]:
        try:
            dob = date.fromisoformat(str(phys_row[2])[:10])
            as_of = date.fromisoformat(before_date[:10]) if before_date else date.today()
            age = (as_of - dob).days / 365.25
        except ValueError:
            age = 30.0

    return {
        "height":               height,
        "reach":                reach,
        "stance":               stance,
        "age":                  age,
        "wins":                 wins,
        "losses":               losses,
        "win_by_ko":            win_by_ko,
        "win_by_sub":           win_by_sub,
        "win_by_dec_unanimous": win_by_dec_unanimous,
        "win_by_dec_split":     win_by_dec_split,
        "career_win_streak":    career_win_streak,
        "career_lose_streak":   career_lose_streak,
        "longest_win_streak":   longest_win_streak,
        "total_rounds_fought":  total_rounds_fought,
        "avg_sig_str_pct":      avg_sig_str_pct,
        "avg_td_pct":           avg_td_pct,
        "splm":                 splm,
        "td_avg":               td_avg,
        "avg_sub_att":          avg_sub_att,
        "total_title_bouts":    total_title_bouts,
        "str_acc_slope":        str_acc_slope,
        "splm_slope":           splm_slope,
        "td_acc_slope":         td_acc_slope,
        "sapm":                 sapm,
        "str_def":              str_def,
        "td_def":               td_def,
        **zone,
    }


# ── Live rankings lookup ──────────────────────────────────────────────────────

_RANKINGS_CSV = ROOT_DIR / "raw_data" / "rankings_history.csv"
_rankings_cache: pd.DataFrame | None = None

def _get_current_rank(fighter_name: str, division: str | None, as_of: str | None = None) -> float:
    """
    Return the most recent UFC ranking for a fighter in the given division,
    from snapshots dated <= *as_of* (default: all) -- the same rule as
    scripts/add_rankings_to_csv.py at training time.
    Returns 16.0 (unranked encoding) if not found.
    """
    global _rankings_cache
    _UNRANKED = 16.0
    if not _RANKINGS_CSV.exists():
        return _UNRANKED
    if _rankings_cache is None:
        _rankings_cache = pd.read_csv(_RANKINGS_CSV)
    rh = _rankings_cache
    rh = rh[~rh["weightclass"].str.contains("Pound-for-Pound", case=False, na=False)]
    key = fighter_name.lower().strip()
    name_lower = NAME_ALIASES.get(key, key).lower()
    mask = rh["fighter"].str.lower().str.strip() == name_lower
    if not mask.any():
        return _UNRANKED
    matches = rh[mask].copy()
    if as_of:
        matches = matches[matches["date"].astype(str).str[:10] <= as_of[:10]]
        if matches.empty:
            return _UNRANKED
    # Ranked in the fight's own division only, exactly like training
    # (add_rankings_to_csv.py): a fighter ranked elsewhere -- or any catch-weight
    # bout -- is unranked here. This used to fall back to another division.
    if division:
        div_norm = division.lower().strip()
        matches = matches[matches["weightclass"].str.lower().str.strip() == div_norm]
        if matches.empty:
            return _UNRANKED
    # Most recent row
    matches = matches.sort_values("date", ascending=False)
    rank = matches.iloc[0]["rank"]
    try:
        r = float(rank)
        return r  # 0 = champion, 1-15 = ranked, keep as-is
    except (ValueError, TypeError):
        return _UNRANKED


# ── Fighter Resolution ────────────────────────────────────────────────────────

def _resolve_alias(name: str) -> str:
    """Substitute a known alternate name with its canonical UFCStats name."""
    return NAME_ALIASES.get(name.lower().strip(), name)


def search_fighter(conn: sqlite3.Connection, name: str) -> list[tuple]:
    """Return (fighter_id, name) pairs whose name contains *name* (case-insensitive)."""
    name = _resolve_alias(name)
    cur = conn.cursor()
    cur.execute(
        "SELECT fighter_id, name FROM fighters WHERE name LIKE ? ORDER BY name",
        (f"%{name}%",),
    )
    return cur.fetchall()


def resolve_fighter(
    conn: sqlite3.Connection, query: str, interactive: bool = True
) -> tuple[str, str]:
    """
    Find a fighter by partial name.  If multiple matches are found, prompt the
    user to choose -- or, with *interactive* False (API, scheduled scripts),
    list them and exit: input() blocks a web worker or dies with EOFError in CI.
    Returns (fighter_id, full_name).
    """
    matches = search_fighter(conn, query)
    if not matches:
        print(f"\n[ERROR]  No fighter found matching '{query}'.")
        print("    Tip: try a shorter part of the name, e.g. 'McGregor' instead of 'Conor McGregor'.")
        sys.exit(1)

    if len(matches) == 1:
        return matches[0]

    # Exact match check (case-insensitive)
    exact = [m for m in matches if m[1].lower() == query.lower()]
    if len(exact) == 1:
        return exact[0]

    print(f"\nMultiple fighters found for '{query}':")
    display = matches[:10]
    for i, (fid, fname) in enumerate(display, 1):
        print(f"  {i:2}. {fname}")
    if not interactive:
        print("[ERROR]  Ambiguous fighter name -- use the full name.")
        sys.exit(1)
    while True:
        try:
            choice = int(input("Enter number: ")) - 1
            if 0 <= choice < len(display):
                return display[choice]
        except EOFError:
            sys.exit(1)
        except (ValueError, KeyboardInterrupt):
            pass
        print("  Invalid — enter a number from the list above.")


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_latest_stats(conn: sqlite3.Connection, fighter_id: str) -> pd.Series:
    """
    Fetch the most recent fight_stats row for a fighter.
    These are pre-fight rolling stats — best approximation of current skill.
    Returns an empty Series if the fighter has no recorded fights.
    """
    query = """
        SELECT fs.*
        FROM fight_stats AS fs
        JOIN fights AS f ON fs.fight_id = f.fight_id
        WHERE fs.fighter_id = ?
        ORDER BY f.date DESC
        LIMIT 1
    """
    df = pd.read_sql_query(query, conn, params=(fighter_id,))
    return df.iloc[0] if not df.empty else pd.Series(dtype=float)


# ── ELO ───────────────────────────────────────────────────────────────────────

def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 200))


def compute_current_elo(conn: sqlite3.Connection) -> dict[str, float]:
    """
    Replay every fight in chronological order and return each fighter's ELO
    rating *after* their most recent bout -- ELO_calculator's global replay,
    the same one add_computed_features_to_csv.py trains on.
    """
    return get_current_ratings(conn)


# ── Recent Form ───────────────────────────────────────────────────────────────

def _is_finish_method(method: str | None) -> int:
    if not isinstance(method, str):
        return 0
    return int(method in FINISH_METHOD_MAP and FINISH_METHOD_MAP[method] > 0)


def compute_recent_form(
    conn: sqlite3.Connection,
    fighter_id: str,
    window: int = RECENT_FORM_WINDOW,
    before_date: str | None = None,
) -> dict[str, float]:
    """
    Compute recent form stats for a single fighter from their fight history
    (fights before *before_date* only, when given -- see compute_live_career_stats).
    Returns: {recent_win_rate, recent_finish_rate, win_streak}
    """
    df = pd.read_sql_query(
        """
        SELECT f.date, f.winner_id, f.method,
               f.r_fighter_id, f.b_fighter_id
        FROM fights f
        WHERE (f.r_fighter_id = ? OR f.b_fighter_id = ?) AND (? IS NULL OR f.date < ?)
        ORDER BY f.date ASC, f.fight_id ASC
        """,
        conn,
        params=(fighter_id, fighter_id, before_date, before_date),
    )

    if df.empty:
        return {"recent_win_rate": 0.0, "recent_finish_rate": 0.0, "win_streak": 0}

    # Exclude No Contest fights (winner_id IS NULL) from win/loss/streak stats
    df = df[df["winner_id"].notna()].copy()
    if df.empty:
        return {"recent_win_rate": 0.0, "recent_finish_rate": 0.0, "win_streak": 0}

    df["won"]      = (df["winner_id"] == fighter_id).astype(int)
    df["finished"] = df["method"].apply(_is_finish_method)

    # Recent window (last `window` fights excluding the hypothetical next fight)
    recent = df.tail(window)

    win_rate    = recent["won"].mean()
    finish_rate = recent["finished"].mean()

    # Win streak: count consecutive wins from the end
    streak = 0
    for w in reversed(df["won"].tolist()):
        if w == 1:
            streak += 1
        else:
            break

    return {
        "recent_win_rate":    float(win_rate),
        "recent_finish_rate": float(finish_rate),
        "win_streak":         float(streak),
    }


# ── Extra features: bio, finish rates, inactivity, SOS ───────────────────────

def get_fighter_bio(conn: sqlite3.Connection, fighter_id: str) -> dict[str, object]:
    """Return height (cm), reach (cm), and stance for a fighter."""
    cur = conn.cursor()
    cur.execute(
        "SELECT height, reach, stance FROM fighters WHERE fighter_id = ?",
        (fighter_id,),
    )
    row = cur.fetchone()
    if not row:
        return {"height": 0.0, "reach": 0.0, "stance": "orthodox"}
    h, r, s = row
    return {
        "height": float(h) if h is not None else 0.0,
        "reach":  float(r) if r is not None else 0.0,
        "stance": (s or "Orthodox").strip(),
    }


def compute_finish_rates_single(
    conn: sqlite3.Connection, fighter_id: str, before_date: str | None = None
) -> dict[str, float]:
    """Return career KO/sub/dec win rates for a fighter (fights before *before_date*, default all)."""
    df = pd.read_sql_query(
        """
        SELECT winner_id, method FROM fights
        WHERE (r_fighter_id = ? OR b_fighter_id = ?) AND (? IS NULL OR date < ?)
        ORDER BY date ASC, fight_id ASC
        """,
        conn,
        params=(fighter_id, fighter_id, before_date, before_date),
    )
    if df.empty:
        return {"ko_rate": 0.0, "sub_rate": 0.0, "dec_rate": 0.0}

    df = df[df["winner_id"].notna()]
    if df.empty:
        return {"ko_rate": 0.0, "sub_rate": 0.0, "dec_rate": 0.0}

    won = df["winner_id"] == fighter_id
    total_wins = int(won.sum())
    if total_wins == 0:
        return {"ko_rate": 0.0, "sub_rate": 0.0, "dec_rate": 0.0}

    method_cls = df["method"].map(FINISH_METHOD_MAP)
    ko_wins  = int((won & (method_cls == 1)).sum())
    sub_wins = int((won & (method_cls == 2)).sum())
    dec_wins = int((won & (method_cls == 0)).sum())
    return {
        "ko_rate":  ko_wins  / total_wins,
        "sub_rate": sub_wins / total_wins,
        "dec_rate": dec_wins / total_wins,
    }


def compute_inactivity_single(
    conn: sqlite3.Connection, fighter_id: str, as_of: str | None = None
) -> dict[str, float]:
    """Return days since the fighter's most recent fight before *as_of* (default today)."""
    df = pd.read_sql_query(
        """
        SELECT date FROM fights
        WHERE (r_fighter_id = ? OR b_fighter_id = ?) AND (? IS NULL OR date < ?)
        ORDER BY date DESC
        LIMIT 1
        """,
        conn,
        params=(fighter_id, fighter_id, as_of, as_of),
    )
    if df.empty:
        return {"days_since_last": 365.0}

    last_fight = pd.to_datetime(df.iloc[0]["date"])
    # Training measures the layoff up to the fight date; predict_event passes
    # the event date so a Friday run doesn't come out one day short.
    today = pd.Timestamp(as_of) if as_of else pd.Timestamp.now().normalize()
    days = max(0, (today - last_fight).days)
    return {"days_since_last": float(days)}


def compute_sos_single(
    conn: sqlite3.Connection,
    fighter_id: str,
    elo_history: pd.DataFrame,
    window: int = SOS_WINDOW,
) -> dict[str, float]:
    """Return the average pre-fight ELO of the last `window` opponents (strength of schedule).

    *elo_history* is build_elo_features() joined with the fights' corners and
    dates (see compute_prediction) -- each opponent counts at the rating they
    had going into that fight, exactly as compute_sos_features() does in
    training. Using opponents' *current* ELO here drifted ~17% from training.
    """
    h = elo_history[(elo_history["r_fighter_id"] == fighter_id) | (elo_history["b_fighter_id"] == fighter_id)]
    if h.empty:
        return {"sos": float(STARTING_ELO)}
    h = h.sort_values(["date", "fight_id"]).tail(window)
    opp_elo = np.where(h["r_fighter_id"] == fighter_id, h["elo_blue"], h["elo_red"])
    return {"sos": float(np.mean(opp_elo))}


def compute_ko_vulnerability_single(
    conn: sqlite3.Connection,
    fighter_id: str,
) -> dict[str, float]:
    """Return lifetime KO vulnerability: cumulative KO/TKO losses + knockdowns received.

    When connected to the UFCStats DB (has per-fight kd column), recomputes from raw
    fight history.  When connected to the mdabbert DB (has stored ko_vuln/kd_received),
    reads the most recent stored value.
    """
    # Detect which DB we have by checking for the per-fight kd column
    has_kd = bool(conn.execute(
        "SELECT COUNT(*) FROM pragma_table_info('fight_stats') WHERE name='kd'"
    ).fetchone()[0])

    if has_kd:
        # UFCStats DB: recompute from raw history
        df = pd.read_sql_query(
            """
            SELECT f.winner_id, f.method,
                   CAST(opp.kd AS INTEGER) AS kd_received
            FROM fights f
            JOIN fight_stats opp ON opp.fight_id = f.fight_id
                                 AND opp.fighter_id != ?
            WHERE f.r_fighter_id = ? OR f.b_fighter_id = ?
            ORDER BY f.date ASC, f.fight_id ASC
            """,
            conn,
            params=(fighter_id, fighter_id, fighter_id),
        )
        if df.empty:
            return {"ko_vuln": 0.0, "kd_received": 0.0}
        ko_stopped = 0
        kd_total = 0
        for _, row in df.iterrows():
            if pd.notna(row["winner_id"]) and row["winner_id"] != fighter_id:
                if FINISH_METHOD_MAP.get(row["method"], -1) == 1:
                    ko_stopped += 1
            kd_total += int(row["kd_received"] or 0)
        return {"ko_vuln": float(ko_stopped), "kd_received": float(kd_total)}
    else:
        # mdabbert DB: read the most recent stored cumulative values
        row = conn.execute(
            """
            SELECT fs.ko_vuln, fs.kd_received
            FROM fight_stats fs
            JOIN fights f ON fs.fight_id = f.fight_id
            WHERE fs.fighter_id = ?
            ORDER BY f.date DESC, f.fight_id DESC
            LIMIT 1
            """,
            (fighter_id,),
        ).fetchone()
        if row is None:
            return {"ko_vuln": 0.0, "kd_received": 0.0}
        return {"ko_vuln": float(row[0] or 0), "kd_received": float(row[1] or 0)}


_EWMA_STATS_ZERO = {
    "ewma_str_acc": 0.0, "ewma_td_acc": 0.0, "str_acc_var": 0.0,
    "ewma_splm": 0.0, "ewma_td_avg": 0.0, "ewma_sapm": 0.0,
    "ewma_head_acc": 0.0, "ewma_body_acc": 0.0, "ewma_dist_acc": 0.0,
    "ewma_clinch_per": 0.0, "ewma_sub_att": 0.0, "ewma_kd_received": 0.0,
    "ewma_reversals": 0.0, "career_reversals": 0.0,
}


def compute_ewma_stats_single(
    conn: sqlite3.Connection,
    fighter_id: str,
    span: int = EWMA_SPAN,
) -> dict[str, float]:
    """Return EWMA striking/TD/zone accuracy, accuracy variance, per-fight output
    rates, and career reversal counts. Returns zeros on schema mismatch (e.g. v1
    career-aggregate DB) or missing columns (e.g. reversals pre-backfill)."""
    _zero = dict(_EWMA_STATS_ZERO)
    _has_reversals = False
    try:
        _cols = {row[1] for row in conn.execute("PRAGMA table_info(fight_stats)").fetchall()}
        _has_reversals = "reversals" in _cols
        _rev_sel = "CAST(fs.reversals AS REAL)" if _has_reversals else "0"
        df = pd.read_sql_query(
            f"""
            SELECT CAST(fs.sig_str_landed  AS REAL) AS str_land,
                   CAST(fs.sig_str_atmpted AS REAL) AS str_att,
                   CAST(fs.td_landed       AS REAL) AS td_land,
                   CAST(fs.td_atmpted      AS REAL) AS td_att,
                   CAST(fs.head_landed     AS REAL) AS head_land,
                   CAST(fs.head_atmpted    AS REAL) AS head_att,
                   CAST(fs.body_landed     AS REAL) AS body_land,
                   CAST(fs.body_atmpted    AS REAL) AS body_att,
                   CAST(fs.dist_landed     AS REAL) AS dist_land,
                   CAST(fs.dist_atmpted    AS REAL) AS dist_att,
                   CAST(fs.clinch_landed   AS REAL) AS clinch_land,
                   CAST(fs.sub_att         AS REAL) AS sub_att,
                   {_rev_sel}                        AS reversals,
                   CAST(f.match_time_sec   AS REAL) AS match_time_sec,
                   CAST(f.finish_round     AS INTEGER) AS finish_round,
                   CAST(opp.sig_str_landed  AS REAL) AS opp_str_land,
                   CAST(opp.kd              AS REAL) AS opp_kd
            FROM fight_stats fs
            JOIN fights f ON fs.fight_id = f.fight_id
            JOIN fight_stats opp
                ON opp.fight_id = f.fight_id AND opp.fighter_id != fs.fighter_id
            WHERE fs.fighter_id = ?
            ORDER BY f.date ASC, f.fight_id ASC
            """,
            conn,
            params=(fighter_id,),
        )
    except Exception:
        return _zero
    if df.empty:
        return _zero

    _eps = 1e-6
    df["pf_str_acc"] = df["str_land"] / (df["str_att"] + _eps)
    df.loc[df["str_att"] == 0, "pf_str_acc"] = 0.0
    df["pf_td_acc"]  = df["td_land"]  / (df["td_att"]  + _eps)
    df.loc[df["td_att"]  == 0, "pf_td_acc"]  = 0.0
    df["pf_head_acc"] = df["head_land"] / (df["head_att"] + _eps)
    df.loc[df["head_att"] == 0, "pf_head_acc"] = 0.0
    df["pf_body_acc"] = df["body_land"] / (df["body_att"] + _eps)
    df.loc[df["body_att"] == 0, "pf_body_acc"] = 0.0
    df["pf_dist_acc"] = df["dist_land"] / (df["dist_att"] + _eps)
    df.loc[df["dist_att"] == 0, "pf_dist_acc"] = 0.0

    # This fight's own duration -- NOT read from fight_stats.total_fight_time,
    # which stores the CUMULATIVE seconds fought BEFORE this fight (see
    # compute_live_career_stats). Computed the same way rolling.py does.
    df["fight_time"] = df["match_time_sec"] + (df["finish_round"] - 1) * 300
    fight_min = df["fight_time"] / 60.0
    df["pf_splm"]        = df["str_land"]      / fight_min.clip(lower=_eps)
    df["pf_td_avg"]      = df["td_land"] * 900.0 / df["fight_time"].clip(lower=_eps)
    df["pf_sapm"]        = df["opp_str_land"]  / fight_min.clip(lower=_eps)
    df["pf_clinch_per"]  = df["clinch_land"]   / fight_min.clip(lower=_eps)
    df["pf_sub_att"]     = df["sub_att"] * 900.0 / df["fight_time"].clip(lower=_eps)
    df["pf_kd_received"] = df["opp_kd"].fillna(0) / fight_min.clip(lower=_eps)
    df["pf_reversals"]   = df["reversals"].fillna(0) * 900.0 / df["fight_time"].clip(lower=_eps)
    for col in ("pf_splm", "pf_td_avg", "pf_sapm", "pf_clinch_per", "pf_sub_att",
                "pf_kd_received", "pf_reversals"):
        df.loc[df["fight_time"] <= 0, col] = 0.0

    def _ewma(col: str) -> float:
        return float(df[col].ewm(span=span, min_periods=1).mean().iloc[-1])

    result = {
        "ewma_str_acc": _ewma("pf_str_acc"), "ewma_td_acc": _ewma("pf_td_acc"),
        "str_acc_var": float(df["pf_str_acc"].rolling(span, min_periods=2).std().fillna(0).iloc[-1]),
        "ewma_splm": _ewma("pf_splm"), "ewma_td_avg": _ewma("pf_td_avg"), "ewma_sapm": _ewma("pf_sapm"),
        "ewma_head_acc": _ewma("pf_head_acc"), "ewma_body_acc": _ewma("pf_body_acc"),
        "ewma_dist_acc": _ewma("pf_dist_acc"),
        "ewma_clinch_per": _ewma("pf_clinch_per"), "ewma_sub_att": _ewma("pf_sub_att"),
        "ewma_kd_received": _ewma("pf_kd_received"),
        "ewma_reversals": _ewma("pf_reversals") if _has_reversals else 0.0,
        "career_reversals": float(df["reversals"].fillna(0).sum()) if _has_reversals else 0.0,
    }
    return result


_R1_STATS_ZERO = {"ewma_ctrl_r1": 0.0, "ewma_splm_r1": 0.0, "ewma_reversals_r1": 0.0}


def compute_r1_ewma_stats(
    conn: sqlite3.Connection,
    fighter_id: str,
    span: int = EWMA_SPAN,
) -> dict[str, float]:
    """
    Return EWMA of round-1-only control time, striking output, and reversals.
    Mirrors add_computed_features_to_csv.py's Group F. Requires the
    fight_stats_rounds table (populated by scripts/backfill_rounds.py) --
    returns zeros if it doesn't exist or the fighter has no round-1 rows.
    """
    _zero = dict(_R1_STATS_ZERO)
    has_table = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='fight_stats_rounds'"
    ).fetchone()
    if not has_table:
        return _zero
    try:
        df = pd.read_sql_query(
            """
            SELECT CAST(fsr.ctrl           AS REAL) AS ctrl_r1,
                   CAST(fsr.sig_str_landed AS REAL) AS sig_land_r1,
                   CAST(fsr.reversals      AS REAL) AS reversals_r1,
                   CAST(f.match_time_sec   AS REAL) AS match_time_sec,
                   CAST(f.finish_round     AS REAL) AS finish_round
            FROM fight_stats_rounds fsr
            JOIN fights f ON fsr.fight_id = f.fight_id
            WHERE fsr.fighter_id = ? AND fsr.round = 1
            ORDER BY f.date ASC, f.fight_id ASC
            """,
            conn,
            params=(fighter_id,),
        )
    except Exception:
        return _zero
    if df.empty:
        return _zero

    # R1 duration: 300s if the fight went past round 1, else match_time_sec
    # (fight ended in round 1) -- same as add_computed_features_to_csv.py.
    r1_dur_sec = df["match_time_sec"].fillna(0).where(
        df["finish_round"].fillna(0) <= 1, 300.0
    ).clip(lower=1.0)
    r1_dur_min = r1_dur_sec / 60.0

    df["pf_ctrl_r1"]      = df["ctrl_r1"].fillna(0) / r1_dur_sec
    df["pf_splm_r1"]      = df["sig_land_r1"].fillna(0) / r1_dur_min.clip(lower=1e-6)
    df["pf_reversals_r1"] = df["reversals_r1"].fillna(0) / r1_dur_min.clip(lower=1e-6)

    return {
        "ewma_ctrl_r1":      float(df["pf_ctrl_r1"].ewm(span=span, min_periods=1).mean().iloc[-1]),
        "ewma_splm_r1":      float(df["pf_splm_r1"].ewm(span=span, min_periods=1).mean().iloc[-1]),
        "ewma_reversals_r1": float(df["pf_reversals_r1"].ewm(span=span, min_periods=1).mean().iloc[-1]),
    }


# ── Opponent-adjusted stats ────────────────────────────────────────────────────

def compute_opp_adjusted_stats(
    conn: sqlite3.Connection,
    fighter_id: str,
    own_splm: float,
    own_td_avg: float,
    own_head_acc: float,
    own_body_acc: float,
    own_dist_acc: float,
    league: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Normalize offensive output by the defensive quality of career opponents
    (mirrors add_computed_features_to_csv.py). own stats are multiplied by
    (league-average-allowed / this-fighter's-average-opponent-allowed) --
    facing weaker defenses inflates the adjustment down, tougher defenses
    inflate it up, relative to the league baseline.
    """
    # Frozen league averages (config.LEAGUE_DEF), the same constants the
    # training CSV uses -- averaging the (as_of-truncated) DB here was ~0.1% off.
    league = league or LEAGUE_DEF
    row = conn.execute(
        """
        SELECT AVG(NULLIF(CAST(opp.str_def  AS REAL), 0)),
               AVG(NULLIF(CAST(opp.td_def   AS REAL), 0)),
               AVG(NULLIF(CAST(opp.head_def AS REAL), 0)),
               AVG(NULLIF(CAST(opp.body_def AS REAL), 0)),
               AVG(NULLIF(CAST(opp.dist_def AS REAL), 0))
        FROM fight_stats fs
        JOIN fights f ON fs.fight_id = f.fight_id
        JOIN fight_stats opp ON opp.fight_id = f.fight_id AND opp.fighter_id != fs.fighter_id
        WHERE fs.fighter_id = ?
        """,
        (fighter_id,),
    ).fetchone()
    keys = ["str_def", "td_def", "head_def", "body_def", "dist_def"]
    avg_opp = {k: (float(v) if v is not None else league[k]) for k, v in zip(keys, row)}

    def _allowed(def_pct: float) -> float:
        return max(1.0 - def_pct / 100.0, 0.05)

    league_str_allowed  = 1.0 - league["str_def"]  / 100.0
    league_td_allowed   = 1.0 - league["td_def"]   / 100.0
    league_head_allowed = 1.0 - league["head_def"] / 100.0
    league_body_allowed = 1.0 - league["body_def"] / 100.0
    league_dist_allowed = 1.0 - league["dist_def"] / 100.0

    return {
        "opp_adj_splm":     own_splm     * (league_str_allowed  / _allowed(avg_opp["str_def"])),
        "opp_adj_td_avg":   own_td_avg   * (league_td_allowed   / _allowed(avg_opp["td_def"])),
        "opp_adj_head_acc": own_head_acc * (league_head_allowed / _allowed(avg_opp["head_def"])),
        "opp_adj_body_acc": own_body_acc * (league_body_allowed / _allowed(avg_opp["body_def"])),
        "opp_adj_dist_acc": own_dist_acc * (league_dist_allowed / _allowed(avg_opp["dist_def"])),
    }


# ── Style Ratios ──────────────────────────────────────────────────────────────

def _style_ratios(stats: pd.Series) -> tuple[float, float]:
    """Return (grapple_ratio, strike_ratio) from a fighter's stats."""
    splm   = float(pd.to_numeric(stats.get("splm",   0), errors="coerce") or 0)
    td_avg = float(pd.to_numeric(stats.get("td_avg", 0), errors="coerce") or 0)
    denom  = splm + td_avg + _EPS
    return td_avg / denom, splm / denom


# ── Feature Vector ────────────────────────────────────────────────────────────

def build_feature_vector(
    red_stats:    pd.Series,
    blue_stats:   pd.Series,
    elo_r:        float,
    elo_b:        float,
    form_r:       dict[str, float],
    form_b:       dict[str, float],
    division:     str | None,
    title_fight:  int,
    feature_names: list[str],
    extra_r:      dict | None = None,
    extra_b:      dict | None = None,
    shrink:       dict | None = None,
    five_rounds:  int = 0,
) -> pd.DataFrame:
    """
    Compute all features the model expects.

    Handles:
      - Standard _diff features (Red - Blue rolling stats)
      - elo_diff
      - is_debutant_diff
      - recent_win_rate_diff / recent_finish_rate_diff / win_streak_diff
      - age_diff  (set to 0 - DOB not typically known for future fights)
      - grapple_ratio_diff / strike_ratio_diff / striker_vs_wrestler / wrestler_vs_striker
      - div_*  (one-hot division encoding)
      - title_fight  (direct binary feature)
      - height_diff / reach_diff  (from extra_r/extra_b)
      - southpaw_adv_diff / both_southpaw  (from extra_r/extra_b stance)
      - ko_rate_diff / sub_rate_diff / dec_rate_diff  (from extra_r/extra_b)
      - days_since_last_diff  (from extra_r/extra_b)
      - sos_diff  (from extra_r/extra_b)
      - <stat>_sum / <stat>_absdiff / five_rounds  (finish-type model, corner-invariant)
    """
    # Style ratios from the raw stats: in training they are fight-level columns
    # stored in the DB (add_computed_features_to_csv.py), never shrunk.
    grapple_r, strike_r = _style_ratios(red_stats)
    grapple_b, strike_b = _style_ratios(blue_stats)

    # Shrink noisy per-fighter rates toward the league average by pre-fight
    # rounds (ml/shrinkage.py) -- the same transform ML_data_preparation_v1.py
    # applies to the per-corner columns before building training diffs. *shrink*
    # is the loaded model's feature_settings (read_settings), never config.py:
    # None = off, as for every model trained before the settings were recorded.
    _s = shrink or SHRINK_OFF
    _sk = dict(k=_s["shrink_k"], division=division, by_division=_s["shrink_by_division"],
               per_stat=_s.get("shrink_per_stat", False))
    r_rounds = red_stats.get("total_rounds_fought", 0)
    b_rounds = blue_stats.get("total_rounds_fought", 0)
    red_stats  = shrink_corner(red_stats,  r_rounds, **_sk)
    blue_stats = shrink_corner(blue_stats, b_rounds, **_sk)
    _er = shrink_corner(extra_r or {}, r_rounds, **_sk)
    _eb = shrink_corner(extra_b or {}, b_rounds, **_sk)

    def _corner_value(stat: str, stats: pd.Series, extra: dict, form: dict) -> float:
        """One fighter's (shrunk) value of *stat*, from the source its _diff uses."""
        if stat in form:
            v = form[stat]
        elif stat in extra:
            v = extra[stat]
        else:
            v = stats.get(stat, 0)
        v = pd.to_numeric(v, errors="coerce")
        return 0.0 if v is None or pd.isna(v) else float(v)

    r_time = float(red_stats.get("total_fight_time",  0) or 0)
    b_time = float(blue_stats.get("total_fight_time", 0) or 0)

    # Division one-hot lookup
    div_lower = (division or "").lower().strip()

    def _div_col(name: str) -> str:
        return "div_" + name.replace(" ", "_").replace("'", "")

    row: dict = {}

    for feat in feature_names:

        # ── ELO ──────────────────────────────────────────────────────────────
        if feat == "elo_diff":
            row[feat] = elo_r - elo_b

        # ── Debutant ─────────────────────────────────────────────────────────
        elif feat == "is_debutant_diff":
            row[feat] = int(r_time == 0) - int(b_time == 0)

        # ── Recent form ───────────────────────────────────────────────────────
        elif feat in ("recent_win_rate_diff", "recent_finish_rate_diff", "win_streak_diff"):
            base = feat[: -len("_diff")]
            row[feat] = form_r.get(base, 0.0) - form_b.get(base, 0.0)

        # ── Age ───────────────────────────────────────────────────────────────
        elif feat == "age_diff":
            row[feat] = 0.0   # DOB unknown for hypothetical future fights

        # ── Style matchup ─────────────────────────────────────────────────────
        elif feat == "grapple_ratio_diff":
            row[feat] = grapple_r - grapple_b
        elif feat == "strike_ratio_diff":
            row[feat] = strike_r - strike_b
        elif feat == "striker_vs_wrestler":
            row[feat] = strike_r * grapple_b
        elif feat == "wrestler_vs_striker":
            row[feat] = grapple_r * strike_b

        # ── Division (one-hot) ────────────────────────────────────────────────
        elif feat.startswith("div_"):
            matched = bool(div_lower) and any(feat == _div_col(d) and div_lower == d for d in DIVISIONS)
            row[feat] = int(matched)

        # ── Title fight ───────────────────────────────────────────────────────
        elif feat == "title_fight":
            row[feat] = title_fight

        # ── Finish-type model: corner-invariant features (issue #30) ─────────
        # Sum / |difference| of the two fighters' values; training builds them
        # in ML_data_preparation_v1.py from the same per-corner columns.
        elif feat == "five_rounds":
            row[feat] = int(five_rounds)
        elif feat.endswith("_sum") or feat.endswith("_absdiff"):
            stat, kind = feat.rsplit("_", 1)
            r_val = _corner_value(stat, red_stats, _er, form_r)
            b_val = _corner_value(stat, blue_stats, _eb, form_b)
            row[feat] = r_val + b_val if kind == "sum" else abs(r_val - b_val)

        # ── Stance matchup ────────────────────────────────────────────────────
        # stance is in fight_stats; use red_stats / blue_stats directly
        elif feat == "southpaw_adv_diff":
            r_st = str(red_stats.get("stance", "Orthodox") or "Orthodox").lower()
            b_st = str(blue_stats.get("stance", "Orthodox") or "Orthodox").lower()
            row[feat] = int(r_st == "southpaw" and b_st == "orthodox") - int(r_st == "orthodox" and b_st == "southpaw")
        elif feat == "both_southpaw":
            r_st = str(red_stats.get("stance", "Orthodox") or "Orthodox").lower()
            b_st = str(blue_stats.get("stance", "Orthodox") or "Orthodox").lower()
            row[feat] = int(r_st == "southpaw" and b_st == "southpaw")

        # ── Finish-method rates ───────────────────────────────────────────────
        elif feat == "ko_rate_diff":
            row[feat] = _er.get("ko_rate", 0.0) - _eb.get("ko_rate", 0.0)
        elif feat == "sub_rate_diff":
            row[feat] = _er.get("sub_rate", 0.0) - _eb.get("sub_rate", 0.0)
        elif feat == "dec_rate_diff":
            row[feat] = _er.get("dec_rate", 0.0) - _eb.get("dec_rate", 0.0)

        # ── Inactivity ────────────────────────────────────────────────────────
        elif feat == "days_since_last_diff":
            row[feat] = _er.get("days_since_last", 365.0) - _eb.get("days_since_last", 365.0)

        # ── Strength of schedule ──────────────────────────────────────────────
        elif feat == "sos_diff":
            row[feat] = _er.get("sos", float(STARTING_ELO)) - _eb.get("sos", float(STARTING_ELO))

        # ── Glicko-2 ──────────────────────────────────────────────────────────
        elif feat == "glicko_diff":
            row[feat] = _er.get("glicko", float(GLICKO_START_R)) - _eb.get("glicko", float(GLICKO_START_R))
        elif feat == "glicko_rd_diff":
            row[feat] = _er.get("glicko_rd", float(GLICKO_START_RD)) - _eb.get("glicko_rd", float(GLICKO_START_RD))

        # ── KO vulnerability ──────────────────────────────────────────────────
        elif feat == "ko_vuln_diff":
            row[feat] = _er.get("ko_vuln", 0.0) - _eb.get("ko_vuln", 0.0)
        elif feat == "kd_received_diff":
            row[feat] = _er.get("kd_received", 0.0) - _eb.get("kd_received", 0.0)

        # ── EWMA accuracy and variance ────────────────────────────────────────
        elif feat == "ewma_str_acc_diff":
            row[feat] = _er.get("ewma_str_acc", 0.0) - _eb.get("ewma_str_acc", 0.0)
        elif feat == "ewma_td_acc_diff":
            row[feat] = _er.get("ewma_td_acc", 0.0) - _eb.get("ewma_td_acc", 0.0)
        elif feat == "str_acc_var_diff":
            row[feat] = _er.get("str_acc_var", 0.0) - _eb.get("str_acc_var", 0.0)

        # ── EWMA per-fight output rates ───────────────────────────────────────
        elif feat == "ewma_splm_diff":
            row[feat] = _er.get("ewma_splm", 0.0) - _eb.get("ewma_splm", 0.0)
        elif feat == "ewma_td_avg_diff":
            row[feat] = _er.get("ewma_td_avg", 0.0) - _eb.get("ewma_td_avg", 0.0)
        elif feat == "ewma_sapm_diff":
            row[feat] = _er.get("ewma_sapm", 0.0) - _eb.get("ewma_sapm", 0.0)
        elif feat == "ewma_head_acc_diff":
            row[feat] = _er.get("ewma_head_acc", 0.0) - _eb.get("ewma_head_acc", 0.0)
        elif feat == "ewma_body_acc_diff":
            row[feat] = _er.get("ewma_body_acc", 0.0) - _eb.get("ewma_body_acc", 0.0)
        elif feat == "ewma_dist_acc_diff":
            row[feat] = _er.get("ewma_dist_acc", 0.0) - _eb.get("ewma_dist_acc", 0.0)
        elif feat == "ewma_clinch_per_diff":
            row[feat] = _er.get("ewma_clinch_per", 0.0) - _eb.get("ewma_clinch_per", 0.0)
        elif feat == "ewma_sub_att_diff":
            row[feat] = _er.get("ewma_sub_att", 0.0) - _eb.get("ewma_sub_att", 0.0)
        elif feat == "ewma_kd_received_diff":
            row[feat] = _er.get("ewma_kd_received", 0.0) - _eb.get("ewma_kd_received", 0.0)
        elif feat == "ewma_reversals_diff":
            row[feat] = _er.get("ewma_reversals", 0.0) - _eb.get("ewma_reversals", 0.0)
        elif feat == "career_reversals_diff":
            row[feat] = _er.get("career_reversals", 0.0) - _eb.get("career_reversals", 0.0)

        # ── Round-1 EWMA ───────────────────────────────────────────────────────
        elif feat == "ewma_ctrl_r1_diff":
            row[feat] = _er.get("ewma_ctrl_r1", 0.0) - _eb.get("ewma_ctrl_r1", 0.0)
        elif feat == "ewma_splm_r1_diff":
            row[feat] = _er.get("ewma_splm_r1", 0.0) - _eb.get("ewma_splm_r1", 0.0)
        elif feat == "ewma_reversals_r1_diff":
            row[feat] = _er.get("ewma_reversals_r1", 0.0) - _eb.get("ewma_reversals_r1", 0.0)

        # -- Pre-UFC record / opponent quality / mma_elo (ml/pre_ufc.py) --
        elif feat[: -len("_diff")] in PRE_UFC_FEATURES:
            stat = feat[: -len("_diff")]
            row[feat] = _er.get(stat, 0.0) - _eb.get(stat, 0.0)

        # ── Opponent-adjusted stats ────────────────────────────────────────────
        elif feat in ("adj_str_def_diff", "adj_acc_def_diff", "adj_sig_land_ratio_diff"):
            stat = feat[: -len("_diff")]
            row[feat] = _er.get(stat, 0.0) - _eb.get(stat, 0.0)
        elif feat == "opp_adj_splm_diff":
            row[feat] = _er.get("opp_adj_splm", 0.0) - _eb.get("opp_adj_splm", 0.0)
        elif feat == "opp_adj_td_avg_diff":
            row[feat] = _er.get("opp_adj_td_avg", 0.0) - _eb.get("opp_adj_td_avg", 0.0)
        elif feat == "opp_adj_head_acc_diff":
            row[feat] = _er.get("opp_adj_head_acc", 0.0) - _eb.get("opp_adj_head_acc", 0.0)
        elif feat == "opp_adj_body_acc_diff":
            row[feat] = _er.get("opp_adj_body_acc", 0.0) - _eb.get("opp_adj_body_acc", 0.0)
        elif feat == "opp_adj_dist_acc_diff":
            row[feat] = _er.get("opp_adj_dist_acc", 0.0) - _eb.get("opp_adj_dist_acc", 0.0)

        # ── Defensive metrics (extra_r/extra_b, else red_stats/blue_stats) ───
        elif feat == "sapm_diff":
            r_val = _er["sapm"] if "sapm" in _er else float(pd.to_numeric(red_stats.get("sapm",    0), errors="coerce") or 0)
            b_val = _eb["sapm"] if "sapm" in _eb else float(pd.to_numeric(blue_stats.get("sapm",   0), errors="coerce") or 0)
            row[feat] = r_val - b_val
        elif feat == "str_def_diff":
            r_val = _er["str_def"] if "str_def" in _er else float(pd.to_numeric(red_stats.get("str_def",  0), errors="coerce") or 0)
            b_val = _eb["str_def"] if "str_def" in _eb else float(pd.to_numeric(blue_stats.get("str_def", 0), errors="coerce") or 0)
            row[feat] = r_val - b_val
        elif feat == "td_def_diff":
            r_val = _er["td_def"] if "td_def" in _er else float(pd.to_numeric(red_stats.get("td_def",  0), errors="coerce") or 0)
            b_val = _eb["td_def"] if "td_def" in _eb else float(pd.to_numeric(blue_stats.get("td_def", 0), errors="coerce") or 0)
            row[feat] = r_val - b_val

        # ── Strike zone accuracy (head/body/leg) ──────────────────────────────
        elif feat == "head_acc_diff":
            r_val = _er.get("head_acc") if "head_acc" in _er else float(pd.to_numeric(red_stats.get("head_acc",  0), errors="coerce") or 0)
            b_val = _eb.get("head_acc") if "head_acc" in _eb else float(pd.to_numeric(blue_stats.get("head_acc", 0), errors="coerce") or 0)
            row[feat] = (r_val or 0.0) - (b_val or 0.0)
        elif feat == "body_acc_diff":
            r_val = _er.get("body_acc") if "body_acc" in _er else float(pd.to_numeric(red_stats.get("body_acc",  0), errors="coerce") or 0)
            b_val = _eb.get("body_acc") if "body_acc" in _eb else float(pd.to_numeric(blue_stats.get("body_acc", 0), errors="coerce") or 0)
            row[feat] = (r_val or 0.0) - (b_val or 0.0)
        elif feat == "leg_acc_diff":
            r_val = _er.get("leg_acc") if "leg_acc" in _er else float(pd.to_numeric(red_stats.get("leg_acc",  0), errors="coerce") or 0)
            b_val = _eb.get("leg_acc") if "leg_acc" in _eb else float(pd.to_numeric(blue_stats.get("leg_acc", 0), errors="coerce") or 0)
            row[feat] = (r_val or 0.0) - (b_val or 0.0)

        # ── UFC ranking differential (v1 only; unranked encoded as 16) ───────
        elif feat == "weightclass_rank_diff":
            _UNRANKED = 16.0
            if "weightclass_rank" in _er:
                r_rank = float(_er["weightclass_rank"])
            else:
                r_val = float(pd.to_numeric(red_stats.get("weightclass_rank", _UNRANKED), errors="coerce") or _UNRANKED)
                r_rank = _UNRANKED if pd.isna(r_val) else r_val
            if "weightclass_rank" in _eb:
                b_rank = float(_eb["weightclass_rank"])
            else:
                b_val = float(pd.to_numeric(blue_stats.get("weightclass_rank", _UNRANKED), errors="coerce") or _UNRANKED)
                b_rank = _UNRANKED if pd.isna(b_val) else b_val
            row[feat] = r_rank - b_rank

        # ── TD offense vs defense matchup ────────────────────────────────────
        elif feat == "td_offense_matchup":
            r_td_avg = float(pd.to_numeric(red_stats.get("td_avg",  0), errors="coerce") or 0)
            b_td_avg = float(pd.to_numeric(blue_stats.get("td_avg", 0), errors="coerce") or 0)
            r_td_def = _er.get("td_def", float(pd.to_numeric(red_stats.get("td_def",  0), errors="coerce") or 0))
            b_td_def = _eb.get("td_def", float(pd.to_numeric(blue_stats.get("td_def", 0), errors="coerce") or 0))
            row[feat] = (r_td_avg * (1.0 - min(b_td_def, 100.0) / 100.0) -
                         b_td_avg * (1.0 - min(r_td_def, 100.0) / 100.0))

        # ── Age x inactivity interaction ──────────────────────────────────────
        elif feat == "age_x_layoff_diff":
            r_age  = float(pd.to_numeric(red_stats.get("age",  30.0), errors="coerce") or 30.0)
            b_age  = float(pd.to_numeric(blue_stats.get("age", 30.0), errors="coerce") or 30.0)
            r_days = _er.get("days_since_last", 365.0)
            b_days = _eb.get("days_since_last", 365.0)
            row[feat] = r_age * r_days - b_age * b_days

        # ── Age ratio (relative age advantage; 0 when either age unknown) ────
        elif feat == "age_ratio_diff":
            r_age = float(pd.to_numeric(red_stats.get("age",  30.0), errors="coerce") or 30.0)
            b_age = float(pd.to_numeric(blue_stats.get("age", 30.0), errors="coerce") or 30.0)
            if r_age > 0 and b_age > 0:
                # log ratio: antisymmetric under a corner swap, as in training
                row[feat] = float(np.log(max(r_age, 1.0) / max(b_age, 1.0)))
            else:
                row[feat] = 0.0

        # ── UFC experience (total UFC fights as a proxy) ──────────────────────
        elif feat == "ufc_experience_diff":
            r_exp = float(pd.to_numeric(red_stats.get("wins", 0),  errors="coerce") or 0) + \
                    float(pd.to_numeric(red_stats.get("losses", 0), errors="coerce") or 0)
            b_exp = float(pd.to_numeric(blue_stats.get("wins", 0),  errors="coerce") or 0) + \
                    float(pd.to_numeric(blue_stats.get("losses", 0), errors="coerce") or 0)
            row[feat] = r_exp - b_exp

        # ── Zone defense (head/body/dist/ground) ──────────────────────────────
        elif feat == "head_def_diff":
            row[feat] = _er.get("head_def", 0.0) - _eb.get("head_def", 0.0)
        elif feat == "body_def_diff":
            row[feat] = _er.get("body_def", 0.0) - _eb.get("body_def", 0.0)
        elif feat == "dist_def_diff":
            row[feat] = _er.get("dist_def", 0.0) - _eb.get("dist_def", 0.0)
        elif feat == "ground_def_diff":
            row[feat] = _er.get("ground_def", 0.0) - _eb.get("ground_def", 0.0)

        # ── Height / reach: 0 when either side is unknown ─────────────────────
        # UFCStats has no height/reach for some newcomers (stored as 0); a raw
        # difference would read as a ~180 cm gap. Same rule in
        # ML_data_preparation_v1.py.
        elif feat in ("height_diff", "reach_diff"):
            base = feat[: -len("_diff")]
            r_val = float(pd.to_numeric(red_stats.get(base,  0), errors="coerce") or 0)
            b_val = float(pd.to_numeric(blue_stats.get(base, 0), errors="coerce") or 0)
            row[feat] = r_val - b_val if r_val > 0 and b_val > 0 else 0.0

        # ── Division-normalized reach diff ────────────────────────────────────
        elif feat == "reach_div_norm_diff":
            r_reach = float(pd.to_numeric(red_stats.get("reach",  0), errors="coerce") or 0)
            b_reach = float(pd.to_numeric(blue_stats.get("reach", 0), errors="coerce") or 0)
            div_std = DIV_REACH_STD.get(div_lower, DIV_REACH_STD_FALLBACK) if div_lower else DIV_REACH_STD_FALLBACK
            row[feat] = (r_reach - b_reach) / max(div_std, 1.0) if r_reach > 0 and b_reach > 0 else 0.0

        # ── Reach ratio (R/B - 1, zeros when either reach unknown) ───────────
        elif feat == "reach_ratio_diff":
            r_reach = float(pd.to_numeric(red_stats.get("reach",  0), errors="coerce") or 0)
            b_reach = float(pd.to_numeric(blue_stats.get("reach", 0), errors="coerce") or 0)
            if r_reach > 0 and b_reach > 0:
                row[feat] = (r_reach / max(b_reach, 1.0)) - 1.0
            else:
                row[feat] = 0.0

        # ── Division-normalized SPLM diff ─────────────────────────────────────
        elif feat == "splm_div_norm_diff":
            r_splm = float(pd.to_numeric(red_stats.get("splm",  0), errors="coerce") or 0)
            b_splm = float(pd.to_numeric(blue_stats.get("splm", 0), errors="coerce") or 0)
            div_std = DIV_SPLM_STD.get(div_lower, DIV_SPLM_STD_FALLBACK) if div_lower else DIV_SPLM_STD_FALLBACK
            row[feat] = (r_splm - b_splm) / max(div_std, 0.1)

        # ── Standard _diff features ───────────────────────────────────────────
        elif feat.endswith("_diff"):
            base  = feat[: -len("_diff")]
            r_val = pd.to_numeric(red_stats.get(base,  0), errors="coerce")
            b_val = pd.to_numeric(blue_stats.get(base, 0), errors="coerce")
            row[feat] = (r_val if not pd.isna(r_val) else 0) - (b_val if not pd.isna(b_val) else 0)

        else:
            row[feat] = 0  # unknown feature — default to 0

    return pd.DataFrame([row])[feature_names]   # enforce exact column order


# ── Core Prediction Logic ─────────────────────────────────────────────────────

def compute_prediction(
    red_name:    str,
    blue_name:   str,
    model_type:  str = "ensemble",
    division:    str | None = None,
    title_fight: int = 0,
    db_path:     Path | None = None,
    models_dir:  Path | None = None,
    r_fighter_id: str | None = None,
    b_fighter_id: str | None = None,
    as_of:        str | None = None,
    r_ufcstats_id: str | None = None,
    b_ufcstats_id: str | None = None,
    interactive:  bool = False,
    five_rounds:  int | None = None,
) -> dict:
    """
    Compute a fight prediction and return a result dict.

    *as_of* ('YYYY-MM-DD', normally the event date) makes age, layoff,
    career stats and rankings be taken as of that date, matching how the
    training features are built. Default: today.

    Returns keys: red_name, blue_name, winner, red_prob, blue_prob,
                  confidence, elo_red, elo_blue, form_red, form_blue.

    db_path defaults to DB_V1_PATH; models_dir defaults to MODELS_V1_PROD_DIR
    (falling back to MODELS_V1_DIR if the prod tier doesn't exist).
    Every feature only sees fights before *as_of* (_restrict_to_before), so a
    past event can be re-predicted without leaking its result.

    Pass r_fighter_id / b_fighter_id (ufc_v2.db IDs) to bypass name resolution.
    Pass r_ufcstats_id / b_ufcstats_id when the caller has the UFCStats IDs
    (predict_event.py): names aren't unique there, and a fighter with UFCStats
    history but no ufc_v2.db row yet is still predicted.

    *interactive* lets resolve_fighter() prompt on an ambiguous name (CLI only).

    *five_rounds*: the fight is scheduled for 5 rounds (finish-type model only).
    Default: title fights only -- pass 1 for a non-title main event
    (predict_event.py does).
    """
    db_path    = db_path    or DB_V1_PATH
    # Prefer production models (trained on 100% of data) when available
    if models_dir is None:
        models_dir = MODELS_V1_PROD_DIR if MODELS_V1_PROD_DIR.exists() and any(MODELS_V1_PROD_DIR.iterdir()) else MODELS_V1_DIR

    # ── Resolve artifact paths from models_dir ────────────────────────────────
    _paths = {
        "xgb":      (models_dir / "xgboost.joblib",            models_dir / "xgb_features.joblib",  None,                              False),
        "lr":       (models_dir / "logistic_regression.joblib", models_dir / "lr_features.joblib",   models_dir / "lr_scaler.joblib",   True),
        "rf":       (models_dir / "random_forest.joblib",       models_dir / "rf_features.joblib",   None,                              False),
        "lgbm":     (models_dir / "lightgbm.joblib",            models_dir / "lgbm_features.joblib", None,                              False),
        "mlp":      (models_dir / "mlp.joblib",                 models_dir / "mlp_features.joblib",  models_dir / "mlp_scaler.joblib",  True),
        "ensemble": (models_dir / "ensemble.joblib",            None,                                None,                              False),
        "stacking": (models_dir / "stacking.joblib",            None,                                None,                              False),
    }
    model_path, features_path, scaler_path, _is_lr = _paths[model_type]
    if model_type == "stacking" and not model_path.exists() and (MODELS_V1_DIR / "stacking.joblib").exists():
        # Stacking is only trained on the eval tier (its meta-model needs
        # out-of-sample base predictions), so the prod tier never has one
        log.info("No prod stacking model -- using the eval tier's")
        model_path = MODELS_V1_DIR / "stacking.joblib"
    # Shrink live features exactly as this model was trained (ml/shrinkage.py);
    # stacking may come from the eval tier above, so read next to the model.
    shrink_settings = read_settings(model_path.parent / SHRINK_SETTINGS)

    script_map = {
        "xgb":      "ml/train_v1_models.py --model xgb",
        "lr":       "ml/train_v1_models.py --model lr",
        "rf":       "ml/train_v1_models.py --model rf",
        "lgbm":     "ml/train_v1_models.py --model lgbm",
        "mlp":      "ml/train_v1_models.py --model mlp",
        "ensemble": "ml/train_v1_models.py --model ensemble",
        "stacking": "ml/train_v1_models.py --model stacking",
    }
    if not model_path.exists():
        script = script_map[model_type]
        log.error("No saved model found at '%s'. Run  python %s  first.", model_path, script)
        print(f"\n[ERROR]  No saved model found at '{model_path}'.")
        print(f"   Run  python {script}  first to train and save the model.")
        sys.exit(1)

    artifact      = joblib.load(model_path)
    feature_names = joblib.load(features_path) if features_path is not None else None
    scaler        = joblib.load(scaler_path) if scaler_path and scaler_path.exists() else None

    if model_type == "ensemble":
        ensemble_weights     = artifact.get("weights", {})
        ensemble_calibrators = artifact.get("calibrators", {})
        ensemble_temperature = artifact.get("temperature", 1.0)
        model = base_model = platt = None
    elif model_type == "stacking":
        model = base_model = platt = None
        ensemble_weights = None
    elif isinstance(artifact, dict):
        base_model  = artifact["base"]
        platt       = artifact["platt"]
        model       = None
        ensemble_weights = None
    else:
        model       = artifact
        base_model  = None
        platt       = None
        ensemble_weights = None

    finish_path  = models_dir / "finish_type.joblib"
    finish_shrink_settings = read_settings(models_dir / SHRINK_SETTINGS)
    finish_feats_path = models_dir / "finish_type_features.joblib"
    finish_model = joblib.load(finish_path)       if finish_path.exists()       else None
    finish_feats = joblib.load(finish_feats_path) if finish_feats_path.exists() else None

    # ── DB connections ────────────────────────────────────────────────────────
    if not db_path.exists():
        print(f"\n[ERROR]  Database not found at '{db_path}'.")
        print("   Run the database builder scripts first.")
        sys.exit(1)

    # ufc_v2.db (mdabbert): fuzzy name resolution + fallback stats
    conn    = sqlite3.connect(str(db_path))
    # UFCStats: always-fresh career stats and fight-history features
    conn_ufcstats = sqlite3.connect(str(DB_PATH)) if DB_PATH.exists() else None

    try:
        if as_of:
            for c in (conn, conn_ufcstats):
                if c is not None:
                    _restrict_to_before(c, as_of)

        # ── Resolve fighters ──────────────────────────────────────────────────
        def _resolve(name: str, v1_id: str | None, us_id: str | None) -> tuple:
            """(ufc_v2.db id, display name, UFCStats name or None, UFCStats id or None)."""
            if us_id and conn_ufcstats:
                return (*_v1_fighter_for_ufcstats_id(conn, conn_ufcstats, us_id, name), us_id)
            if v1_id:
                return v1_id, name, None, None
            return (*resolve_fighter(conn, name, interactive=interactive), None, None)

        r_id, r_name, r_us_name, r_us_id = _resolve(red_name, r_fighter_id, r_ufcstats_id)
        b_id, b_name, b_us_name, b_us_id = _resolve(blue_name, b_fighter_id, b_ufcstats_id)

        if (r_us_id == b_us_id) if (r_us_id and b_us_id) else (r_id == b_id):
            print("\n[WARN]  Both names resolved to the same fighter — please check the names.")
            sys.exit(1)

        div_lower = (division or "").lower().strip()

        _excluded    = set(EXCLUDED_FEATURES)
        # The win models exclude Glicko, but the finish-type model uses it --
        # skipping it here left glicko_diff / glicko_rd_diff at 0 for that model.
        _glicko_feats = {"glicko_diff", "glicko_rd_diff"}
        _need_glicko = bool(_glicko_feats - _excluded) or bool(finish_feats and _glicko_feats & set(finish_feats))
        _def_glicko_t = (GLICKO_START_R, GLICKO_START_RD, 0.06)

        # UFCStats hex IDs (used for all history-replay queries on conn_ufcstats)
        # UFCStats spelling: try the caller's name first, then the ufc_v2.db one.
        if r_us_id is None:
            r_us_name = (_ufcstats_name(conn_ufcstats, red_name, r_name) or r_name) if conn_ufcstats else r_name
            r_us_id = _resolve_ufcstats_id(conn_ufcstats, r_us_name, as_of) if conn_ufcstats else None
        if b_us_id is None:
            b_us_name = (_ufcstats_name(conn_ufcstats, blue_name, b_name) or b_name) if conn_ufcstats else b_name
            b_us_id = _resolve_ufcstats_id(conn_ufcstats, b_us_name, as_of) if conn_ufcstats else None

        # Per-fighter stat connection / ID: prefer UFCStats (always fresh),
        # fall back to the ufc_v2.db snapshot when UFCStats ID not found.
        _r_conn = conn_ufcstats if (conn_ufcstats and r_us_id) else conn
        _b_conn = conn_ufcstats if (conn_ufcstats and b_us_id) else conn
        _r_fid  = r_us_id if (conn_ufcstats and r_us_id) else r_id
        _b_fid  = b_us_id if (conn_ufcstats and b_us_id) else b_id

        # ── Career stats ──────────────────────────────────────────────────────
        # compute_live_career_stats recomputes from raw UFCStats data (always
        # includes the fighter's latest fight; the ufc_v2.db snapshot lags one event).
        _live_r = (compute_live_career_stats(conn_ufcstats, r_us_name, before_date=as_of, fighter_id=r_us_id)
                   if conn_ufcstats and r_us_id else None)
        _live_b = (compute_live_career_stats(conn_ufcstats, b_us_name, before_date=as_of, fighter_id=b_us_id)
                   if conn_ufcstats and b_us_id else None)

        if _live_r:
            red_stats = pd.Series(_live_r)
        else:
            log.warning("Live career stats unavailable for %s -- using the ufc_v2.db snapshot.", r_name)
            red_stats = get_latest_stats(conn, r_id).copy()

        if _live_b:
            blue_stats = pd.Series(_live_b)
        else:
            log.warning("Live career stats unavailable for %s -- using the ufc_v2.db snapshot.", b_name)
            blue_stats = get_latest_stats(conn, b_id).copy()

        if red_stats.empty:
            print(f"[WARN]  No fight history for {r_name} -- all stats set to 0.")
        if blue_stats.empty:
            print(f"[WARN]  No fight history for {b_name} -- all stats set to 0.")

        # ── ELO ───────────────────────────────────────────────────────────────
        # Computed once from the freshest available DB; result reused for SOS.
        # SOS itself is always computed (for display) even though sos_diff is
        # excluded from the trained models -- it's cheap and reuses elo_ratings.
        _elo_conn = conn_ufcstats if conn_ufcstats else conn
        _elo_r_id = r_us_id if r_us_id else r_id
        _elo_b_id = b_us_id if b_us_id else b_id
        log.info("Computing current ELO ratings...")
        elo_ratings = compute_current_elo(_elo_conn)
        elo_r = elo_ratings.get(_elo_r_id, STARTING_ELO)
        elo_b = elo_ratings.get(_elo_b_id, STARTING_ELO)
        # Pre-fight ELO of every past fight, for SOS (opponents at the rating
        # they had going into each fight, as in training)
        elo_history = build_elo_features(_elo_conn).merge(
            pd.read_sql_query("SELECT fight_id, date, r_fighter_id, b_fighter_id FROM fights", _elo_conn),
            on="fight_id",
        )

        # ── Glicko-2 ──────────────────────────────────────────────────────────
        glicko_r_tuple = glicko_b_tuple = _def_glicko_t
        if _need_glicko:
            log.info("Computing current Glicko-2 ratings...")
            _glicko_conn = conn_ufcstats if conn_ufcstats else conn
            _gr_id = r_us_id if r_us_id else r_id
            _gb_id = b_us_id if b_us_id else b_id
            div_glicko = get_current_glicko_by_division(_glicko_conn, as_of=as_of)
            r_gid_divs = [(k, v) for k, v in div_glicko.items() if k[0] == _gr_id]
            b_gid_divs = [(k, v) for k, v in div_glicko.items() if k[0] == _gb_id]
            if div_lower:
                # Ratings are per division: a fighter new to this division starts
                # from the default, as in training (not another division's rating)
                glicko_r_tuple = div_glicko.get((_gr_id, div_lower), _def_glicko_t)
                glicko_b_tuple = div_glicko.get((_gb_id, div_lower), _def_glicko_t)
            else:
                glicko_r_tuple = r_gid_divs[0][1] if r_gid_divs else _def_glicko_t
                glicko_b_tuple = b_gid_divs[0][1] if b_gid_divs else _def_glicko_t

        # ── Recent form + extra features ──────────────────────────────────────
        log.info("Computing recent form and extra features...")
        form_r   = compute_recent_form(_r_conn, _r_fid, before_date=as_of)
        form_b   = compute_recent_form(_b_conn, _b_fid, before_date=as_of)
        finish_r = compute_finish_rates_single(_r_conn, _r_fid, before_date=as_of)
        finish_b = compute_finish_rates_single(_b_conn, _b_fid, before_date=as_of)
        inact_r  = compute_inactivity_single(_r_conn, _r_fid, as_of=as_of)
        inact_b  = compute_inactivity_single(_b_conn, _b_fid, as_of=as_of)
        sos_r    = compute_sos_single(_r_conn, _r_fid, elo_history)
        sos_b    = compute_sos_single(_b_conn, _b_fid, elo_history)
        kovuln_r = compute_ko_vulnerability_single(_r_conn, _r_fid)
        kovuln_b = compute_ko_vulnerability_single(_b_conn, _b_fid)
        ewma_r   = compute_ewma_stats_single(_r_conn, _r_fid)
        ewma_b   = compute_ewma_stats_single(_b_conn, _b_fid)
        r1_r     = compute_r1_ewma_stats(_r_conn, _r_fid)
        r1_b     = compute_r1_ewma_stats(_b_conn, _b_fid)

        glicko_extra_r = {"glicko": glicko_r_tuple[0], "glicko_rd": glicko_r_tuple[1]}
        glicko_extra_b = {"glicko": glicko_b_tuple[0], "glicko_rd": glicko_b_tuple[1]}
        extra_r = {**finish_r, **inact_r, **sos_r, **kovuln_r, **ewma_r, **r1_r, **glicko_extra_r}
        extra_b = {**finish_b, **inact_b, **sos_b, **kovuln_b, **ewma_b, **r1_b, **glicko_extra_b}

        # ── Defensive / strike-zone stats ─────────────────────────────────────
        if _live_r:
            extra_r["sapm"]    = _live_r["sapm"]
            extra_r["str_def"] = _live_r["str_def"]
            extra_r["td_def"]  = _live_r["td_def"]
            for k in _ZONE_KEYS:
                extra_r[k] = _live_r[k]
        elif conn_ufcstats:
            extra_r.update(_get_ufcstats_defensive_stats(conn_ufcstats, r_us_name, r_us_id))

        if _live_b:
            extra_b["sapm"]    = _live_b["sapm"]
            extra_b["str_def"] = _live_b["str_def"]
            extra_b["td_def"]  = _live_b["td_def"]
            for k in _ZONE_KEYS:
                extra_b[k] = _live_b[k]
        elif conn_ufcstats:
            extra_b.update(_get_ufcstats_defensive_stats(conn_ufcstats, b_us_name, b_us_id))

        # ── Opponent-adjusted stats (needs own splm/td_avg/zone accs above) ────
        if conn_ufcstats and r_us_id:
            extra_r.update(compute_opp_adjusted_stats(
                conn_ufcstats, r_us_id,
                own_splm=float(pd.to_numeric(red_stats.get("splm", 0), errors="coerce") or 0),
                own_td_avg=float(pd.to_numeric(red_stats.get("td_avg", 0), errors="coerce") or 0),
                own_head_acc=extra_r.get("head_acc", 0.0),
                own_body_acc=extra_r.get("body_acc", 0.0),
                own_dist_acc=extra_r.get("dist_acc", 0.0),
            ))
        if conn_ufcstats and b_us_id:
            extra_b.update(compute_opp_adjusted_stats(
                conn_ufcstats, b_us_id,
                own_splm=float(pd.to_numeric(blue_stats.get("splm", 0), errors="coerce") or 0),
                own_td_avg=float(pd.to_numeric(blue_stats.get("td_avg", 0), errors="coerce") or 0),
                own_head_acc=extra_b.get("head_acc", 0.0),
                own_body_acc=extra_b.get("body_acc", 0.0),
                own_dist_acc=extra_b.get("dist_acc", 0.0),
            ))

        # -- Opponent-adjusted striking defence (same code path as training) --
        if conn_ufcstats and (r_us_id or b_us_id):
            _adj_def = current_adj_defense(
                conn_ufcstats, [f for f in (r_us_id, b_us_id) if f], before_date=as_of,
            )
            if r_us_id:
                extra_r.update(_adj_def[r_us_id])
            if b_us_id:
                extra_b.update(_adj_def[b_us_id])
            # Opponent-adjusted landing ratio (ml/adj_performance.py, issue #68)
            _adj_land = current_adj_land_ratio(
                conn_ufcstats, [f for f in (r_us_id, b_us_id) if f], before_date=as_of,
            )
            if r_us_id:
                extra_r.update(_adj_land[r_us_id])
            if b_us_id:
                extra_b.update(_adj_land[b_us_id])

        # -- Pre-UFC record / opponent quality / mma_elo (same code path as training).
        #    Always filled for both corners: an unknown fighter gets the no-history
        #    values, which are not 0 (a missing key would silently diff as 0).
        if conn_ufcstats:
            _pre = current_model_features(
                conn_ufcstats, [r_us_id, b_us_id], before_date=as_of or date.today().isoformat(),
            )
            extra_r.update(_pre[r_us_id])
            extra_b.update(_pre[b_us_id])

    finally:
        conn.close()
        if conn_ufcstats:
            conn_ufcstats.close()

    # ── Live rankings (always from rankings_history.csv) ─────────────────────
    extra_r["weightclass_rank"] = _get_current_rank(r_name, division, as_of=as_of)
    extra_b["weightclass_rank"] = _get_current_rank(b_name, division, as_of=as_of)

    # ── Build & predict ───────────────────────────────────────────────────────
    if model_type == "ensemble":
        _specs = [
            ("xgb",  models_dir / "xgboost.joblib",            models_dir / "xgb_features.joblib",  None,                              False),
            ("lr",   models_dir / "logistic_regression.joblib", models_dir / "lr_features.joblib",   models_dir / "lr_scaler.joblib",   True),
            ("rf",   models_dir / "random_forest.joblib",       models_dir / "rf_features.joblib",   None,                              False),
            ("lgbm", models_dir / "lightgbm.joblib",            models_dir / "lgbm_features.joblib", None,                              False),
            ("mlp",  models_dir / "mlp.joblib",                 models_dir / "mlp_features.joblib",  models_dir / "mlp_scaler.joblib",  True),
        ]
        model_probas   = []
        active_weights = []
        for m_key, m_path, m_feats_path, m_scaler_path, m_is_lr in _specs:
            # A model the ensemble has no weight for was left out of it at
            # training time; a 1.0 default handed it ~half of the vote.
            if not m_path.exists() or m_key not in ensemble_weights:
                continue
            m_artifact      = joblib.load(m_path)
            m_feature_names = joblib.load(m_feats_path)
            m_scaler        = joblib.load(m_scaler_path) if m_scaler_path and m_scaler_path.exists() else None
            Xm = build_feature_vector(
                red_stats, blue_stats,
                elo_r, elo_b,
                form_r, form_b,
                division, title_fight,
                m_feature_names,
                extra_r=extra_r, extra_b=extra_b, shrink=shrink_settings,
            ).fillna(0)
            m_base = m_artifact["base"] if m_is_lr else m_artifact
            raw_p  = float(symmetric_proba(
                lambda Z: m_base.predict_proba(m_scaler.transform(Z) if m_scaler is not None else Z.values)[:, 1],
                Xm,
            )[0])
            if m_is_lr:
                if m_key in ensemble_calibrators:
                    cal_p = float(ensemble_calibrators[m_key].predict([raw_p])[0])
                else:
                    m_platt = m_artifact["platt"]
                    if hasattr(m_platt, "predict_proba"):
                        cal_p = float(m_platt.predict_proba([[raw_p]])[0, 1])
                    else:
                        cal_p = float(m_platt.predict([raw_p])[0])
                m_proba = [1 - cal_p, cal_p]
            else:
                cal_p   = (float(ensemble_calibrators[m_key].predict([raw_p])[0])
                           if m_key in ensemble_calibrators else raw_p)
                m_proba = [1 - cal_p, cal_p]
            model_probas.append(m_proba)
            active_weights.append(ensemble_weights[m_key])
        if not model_probas:
            print("\n[ERROR]  No base models found for ensemble. Train base models first.")
            sys.exit(1)
        total_w        = sum(active_weights)
        active_weights = [w / total_w for w in active_weights]
        p_red = apply_temperature(float(np.average(model_probas, axis=0, weights=active_weights)[1]),
                                  ensemble_temperature)
        proba = [1 - p_red, p_red]
    elif model_type == "stacking":
        # Run each base model, collect calibrated probs, feed to meta-LR
        stk_specs  = artifact.get("specs", [])
        meta_lr    = artifact["meta"]
        meta_sc    = artifact["meta_scaler"]
        base_probs = []
        for m_key, m_path, f_path, s_path, m_is_lr in stk_specs:
            # Base models sit next to stacking.joblib; older artifacts stored
            # absolute paths, so only the file name is used
            m_path = model_path.parent / Path(m_path).name
            f_path = model_path.parent / Path(f_path).name
            s_path = model_path.parent / Path(s_path).name if s_path else None
            if not m_path.exists() or not f_path.exists():
                log.warning("Stacking: base model %s not found, using 0.5", m_key)
                base_probs.append(0.5)
                continue
            m_art  = joblib.load(m_path)
            m_feat = joblib.load(f_path)
            m_sc   = joblib.load(s_path) if s_path and s_path.exists() else None
            Xm = build_feature_vector(
                red_stats, blue_stats, elo_r, elo_b, form_r, form_b,
                division, title_fight, m_feat, extra_r=extra_r, extra_b=extra_b, shrink=shrink_settings,
            ).fillna(0)
            m_base = m_art["base"] if m_is_lr else m_art
            raw_p  = float(symmetric_proba(
                lambda Z: m_base.predict_proba(m_sc.transform(Z) if m_sc is not None else Z.values)[:, 1],
                Xm,
            )[0])
            base_probs.append(raw_p)
        stacked  = np.array(base_probs).reshape(1, -1)
        stacked_s = meta_sc.transform(stacked)
        red_p    = float(meta_lr.predict_proba(stacked_s)[0, 1])
        proba    = [1 - red_p, red_p]
    else:
        X = build_feature_vector(
            red_stats, blue_stats,
            elo_r, elo_b,
            form_r, form_b,
            division, title_fight,
            feature_names,
            extra_r=extra_r, extra_b=extra_b, shrink=shrink_settings,
        ).fillna(0)

        _m = model if model is not None else base_model
        raw_prob = float(symmetric_proba(
            lambda Z: _m.predict_proba(scaler.transform(Z) if scaler is not None else Z.values)[:, 1], X,
        )[0])

        if model is not None:
            proba = [1 - raw_prob, raw_prob]
        else:
            if hasattr(platt, "predict_proba"):
                calibrated = platt.predict_proba([[raw_prob]])[0, 1]
            else:
                calibrated = float(platt.predict([raw_prob])[0])
            proba = [1 - calibrated, calibrated]

    red_win_prob  = float(proba[1])
    blue_win_prob = float(proba[0])
    winner_name   = r_name if red_win_prob >= 0.5 else b_name
    confidence    = max(red_win_prob, blue_win_prob)

    finish_proba = None
    if finish_model is not None and finish_feats is not None:
        X_fin = build_feature_vector(
            red_stats, blue_stats,
            elo_r, elo_b,
            form_r, form_b,
            division, title_fight,
            finish_feats,
            extra_r=extra_r, extra_b=extra_b, shrink=finish_shrink_settings,
            five_rounds=int(title_fight) if five_rounds is None else int(five_rounds),
        ).fillna(0)
        finish_proba = finish_model.predict_proba(X_fin.values)[0].tolist()

    def _fv(stats: pd.Series, extra: dict, key: str, default: float = 0.0) -> float:
        v = extra.get(key, stats.get(key, default))
        try:
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    def _pct(stats: pd.Series, extra: dict, key: str) -> float:
        # str_def / str_acc / td_acc can be stored as 0-100 or 0-1 depending on source.
        # Normalise to 0-1 fraction.
        v = _fv(stats, extra, key)
        return v / 100.0 if v > 1.5 else v

    stats_red = {
        "str_acc":    _pct(red_stats,  extra_r, "avg_sig_str_pct"),
        "splm":       _fv(red_stats,   extra_r, "splm"),
        "td_acc":     _pct(red_stats,  extra_r, "avg_td_pct"),
        "td_avg":     _fv(red_stats,   extra_r, "td_avg"),
        "str_def":    _pct(red_stats,  extra_r, "str_def"),
        "td_def":     _pct(red_stats,  extra_r, "td_def"),
        "sapm":       _fv(red_stats,   extra_r, "sapm"),
        "win_rate":   float(form_r.get("recent_win_rate", 0.0)),
        "win_streak": float(form_r.get("win_streak", 0.0)),
        "ko_rate":    _fv(red_stats,  extra_r, "win_by_ko") / max(
            _fv(red_stats, extra_r, "wins") + _fv(red_stats, extra_r, "losses"), 1),
        "sos":        _fv(red_stats,  extra_r,    "sos", float(STARTING_ELO)),
    }
    stats_blue = {
        "str_acc":    _pct(blue_stats, extra_b, "avg_sig_str_pct"),
        "splm":       _fv(blue_stats,  extra_b, "splm"),
        "td_acc":     _pct(blue_stats, extra_b, "avg_td_pct"),
        "td_avg":     _fv(blue_stats,  extra_b, "td_avg"),
        "str_def":    _pct(blue_stats, extra_b, "str_def"),
        "td_def":     _pct(blue_stats, extra_b, "td_def"),
        "sapm":       _fv(blue_stats,  extra_b, "sapm"),
        "win_rate":   float(form_b.get("recent_win_rate", 0.0)),
        "win_streak": float(form_b.get("win_streak", 0.0)),
        "ko_rate":    _fv(blue_stats, extra_b, "win_by_ko") / max(
            _fv(blue_stats, extra_b, "wins") + _fv(blue_stats, extra_b, "losses"), 1),
        "sos":        _fv(blue_stats, extra_b,    "sos", float(STARTING_ELO)),
    }

    return {
        "red_name":    r_name,
        "blue_name":   b_name,
        "winner":      winner_name,
        "red_prob":    red_win_prob,
        "blue_prob":   blue_win_prob,
        "confidence":  confidence,
        "elo_red":     elo_r,
        "elo_blue":    elo_b,
        "form_red":    form_r,
        "form_blue":   form_b,
        "finish_proba": finish_proba,
        "stats_red":   stats_red,
        "stats_blue":  stats_blue,
    }


def predict_fight(
    red_name:        str,
    blue_name:       str,
    model_type:      str = "xgb",
    division:        str | None = None,
    title_fight:     int = 0,
    five_rounds:     int | None = None,
    odds_red:        float | None = None,
    odds_blue:       float | None = None,
    market_blend:    float = 0.0,
) -> None:

    model_labels = {
        "xgb":      "XGBoost",
        "lr":       "Logistic Regression",
        "rf":       "Random Forest",
        "lgbm":     "LightGBM",
        "mlp":      "MLP Neural Network",
        "ensemble": "Ensemble (Soft Vote)",
        "stacking": "Stacking Meta-Learner",
    }
    model_label = model_labels.get(model_type, model_type)

    result = compute_prediction(red_name, blue_name, model_type, division, title_fight, interactive=True,
                                five_rounds=five_rounds)

    r_name        = result["red_name"]
    b_name        = result["blue_name"]
    red_win_prob  = result["red_prob"]
    blue_win_prob = result["blue_prob"]
    winner_name   = result["winner"]
    confidence    = result["confidence"]
    elo_r         = result["elo_red"]
    elo_b         = result["elo_blue"]
    form_r        = result["form_red"]
    form_b        = result["form_blue"]
    finish_proba  = result["finish_proba"]

    # ── Item 1b: Blend model probability with closing market line ─────────────
    if market_blend > 0.0 and odds_red is not None and odds_blue is not None:
        from utils.odds import american_to_prob, remove_vig
        raw_r = american_to_prob(odds_red)
        raw_b = american_to_prob(odds_blue)
        fair_r, fair_b = remove_vig(raw_r, raw_b)
        red_win_prob  = (1.0 - market_blend) * red_win_prob  + market_blend * fair_r
        blue_win_prob = (1.0 - market_blend) * blue_win_prob + market_blend * fair_b
        _total = red_win_prob + blue_win_prob
        red_win_prob  /= _total
        blue_win_prob /= _total
        winner_name = r_name if red_win_prob >= 0.5 else b_name
        confidence  = max(red_win_prob, blue_win_prob)

    # ── Display results ───────────────────────────────────────────────────────
    print(f"\n[FIGHT]  {r_name}  (Red)  vs  {b_name}  (Blue)")
    if division:
        print(f"         Division: {division.title()}" + ("  [TITLE FIGHT]" if title_fight else ""))
    print("-" * 56)

    _bar = lambda p: "#" * int(p * 20) + "-" * (20 - int(p * 20))

    print(f"\n  ELO:  {r_name} = {elo_r:.0f}  |  {b_name} = {elo_b:.0f}")
    print(f"\n  Recent form (last {RECENT_FORM_WINDOW} fights):")
    print(f"    {r_name[:25]:25s}  win_rate={form_r['recent_win_rate']:.0%}  "
          f"finish_rate={form_r['recent_finish_rate']:.0%}  "
          f"streak={int(form_r['win_streak'])}")
    print(f"    {b_name[:25]:25s}  win_rate={form_b['recent_win_rate']:.0%}  "
          f"finish_rate={form_b['recent_finish_rate']:.0%}  "
          f"streak={int(form_b['win_streak'])}")

    print(f"\n  Predicted Winner: {winner_name}  ({confidence:.1%} confidence)")
    print()
    print(f"  {r_name} (Red)")
    print(f"  {_bar(red_win_prob)} {red_win_prob:.1%}")
    print()
    print(f"  {b_name} (Blue)")
    print(f"  {_bar(blue_win_prob)} {blue_win_prob:.1%}")
    blend_label = f"  (market blend: {market_blend:.0%})" if market_blend > 0.0 and odds_red and odds_blue else ""
    print(f"\n  Model: {model_label}{blend_label}")

    if finish_proba is not None:
        print(f"\n  Predicted Finish Method:")
        for name, p in zip(FINISH_CLASS_NAMES, finish_proba):
            print(f"    {name:12s}  {_bar(p)} {p:.1%}")

    # ── Betting odds value-bet analysis ───────────────────────────────────────
    print_value_bet_summary(
        r_name, b_name,
        red_win_prob, blue_win_prob,
        odds_red_american=odds_red,
        odds_blue_american=odds_blue,
    )



# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict the outcome of a UFC fight.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python predict.py "Islam Makhachev" "Charles Oliveira"
  python predict.py "Conor McGregor" "Khabib Nurmagomedov" --model lr
  python predict.py "Jones" "Miocic" --division "light heavyweight" --title
  python predict.py "Holloway" "Poirier" --division lightweight
        """,
    )
    parser.add_argument("red_fighter",  help="Red corner fighter name (partial OK)")
    parser.add_argument("blue_fighter", help="Blue corner fighter name (partial OK)")
    parser.add_argument(
        "--model",
        choices=["xgb", "lr", "rf", "lgbm", "mlp", "ensemble", "stacking"],
        default="xgb",
        help="Model: 'xgb' = XGBoost (default), 'lr' = Logistic Regression, 'rf' = Random Forest, 'lgbm' = LightGBM, 'mlp' = MLP Neural Network, 'ensemble' = Soft-Vote Ensemble, 'stacking' = Stacking Meta-Learner",
    )
    parser.add_argument(
        "--division",
        default=None,
        help="Weight division (e.g. 'lightweight', 'welterweight'). Enables division encoding.",
    )
    parser.add_argument(
        "--title",
        action="store_true",
        default=False,
        help="Flag if this is a title fight.",
    )
    parser.add_argument(
        "--five-rounds",
        action="store_true",
        default=False,
        help="Scheduled for 5 rounds (e.g. a non-title main event); implied by --title. "
             "Only affects the predicted finish method.",
    )
    parser.add_argument(
        "--odds-red",
        type=float,
        default=None,
        help="American moneyline odds for Red corner (e.g. -150 or +200).",
    )
    parser.add_argument(
        "--odds-blue",
        type=float,
        default=None,
        help="American moneyline odds for Blue corner (e.g. -150 or +200).",
    )
    parser.add_argument(
        "--market-blend",
        type=float,
        default=0.0,
        metavar="W",
        help="Blend model probability with closing market line: 0=pure model, 1=pure market. "
             "Requires --odds-red and --odds-blue. Recommended: 0.3-0.5.",
    )

    args = parser.parse_args()
    predict_fight(
        args.red_fighter,
        args.blue_fighter,
        args.model,
        division=args.division,
        title_fight=int(args.title),
        five_rounds=int(args.title or args.five_rounds),
        odds_red=args.odds_red,
        odds_blue=args.odds_blue,
        market_blend=args.market_blend,
    )


if __name__ == "__main__":
    main()
