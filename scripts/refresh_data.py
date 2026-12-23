"""
refresh_data.py -- Refresh the UFC database with new fight data from live scrapes.
====================================================================================

--auto  : Scrapes new fights from two sources since the last recorded event:
            - ufcstats.com    (fight results and per-fight stats)
            - bestfightodds.com  (American moneyline odds)
          Converts scraped data into ufc-master.csv format, appends to the CSV,
          and rebuilds the DB from scratch via ingest_mdabbert. Run the v1 CSV
          enrichment scripts + ml/ML_data_preparation_v1.py + train_v1_models.py
          separately afterward (see CLAUDE.md / monthly-refresh.yml).

Usage
-----
  python scripts/refresh_data.py --auto
  python scripts/refresh_data.py --auto --dry-run   # preview without changes
"""

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from config import DB_PATH, DB_V1_PATH, RAW_DIR
from utils.logger import get_logger

log = get_logger("refresh")


# -- Last event date -----------------------------------------------------------

def get_last_event_date() -> date | None:
    """Return the date of the most recent fight in the database, or None."""
    if not DB_PATH.exists():
        return None
    conn = sqlite3.connect(str(DB_PATH))
    cur  = conn.cursor()
    row  = cur.execute("SELECT MAX(date) FROM fights").fetchone()
    conn.close()
    if row and row[0]:
        return date.fromisoformat(row[0][:10])
    return None


def _existing_fighter_ids(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT fighter_id FROM fighters").fetchall()
    return {r[0] for r in rows}


# -- Scraping ------------------------------------------------------------------

# An event UFCStats lists as completed but that yields no fights is a scrape
# failure, unless it's this recent (results can be posted after the listing).
EMPTY_EVENT_GRACE_DAYS = 2


def check_empty_events(empty_events: list[dict], today: date | None = None) -> None:
    """Exit 1 if a completed event older than EMPTY_EVENT_GRACE_DAYS yielded no
    fights. Until 2026-11 a page that failed to load (or a ufcstats.com markup
    change) was indistinguishable from "no new fights", and the monthly refresh
    went green while skipping two events."""
    today = today or date.today()
    stale = [e for e in empty_events
             if e.get("date") and (today - date.fromisoformat(e["date"])).days > EMPTY_EVENT_GRACE_DAYS]
    for e in empty_events:
        level = log.error if e in stale else log.warning
        level("Completed event yielded no fights: %s (%s) %s", e.get("name"), e.get("date"), e.get("url"))
    if stale:
        log.error(
            "%d completed event(s) older than %d days scraped to 0 fights -- the "
            "UFCStats page failed to load or its markup changed. Not treating this "
            "as 'no new fights'.", len(stale), EMPTY_EVENT_GRACE_DAYS,
        )
        sys.exit(1)


def scrape_new_fights(since: date) -> dict:
    """
    Scrape new fights since *since* from ufcstats.com and enrich with odds
    from bestfightodds.com.

    Returns {"fighters": [...], "fights": [...], "fight_stats": [...]}.
    """
    from scrapers.ufcstats import scrape_new_data
    from scrapers.bestfightodds import scrape_odds

    # Pass existing fighter IDs so we skip bio scraping for known fighters
    conn = sqlite3.connect(str(DB_PATH))
    known_fids = _existing_fighter_ids(conn)
    conn.close()

    data = scrape_new_data(since, existing_fighter_ids=known_fids)

    if not data["fights"]:
        return data

    # Enrich fight records with names for BFO matching
    fid_to_name: dict[str, str] = {f["fighter_id"]: f["name"] for f in data["fighters"]}
    # Also pull names for fighters already in DB
    conn = sqlite3.connect(str(DB_PATH))
    for fid, name in conn.execute("SELECT fighter_id, name FROM fighters").fetchall():
        fid_to_name.setdefault(fid, name)
    conn.close()

    for fight in data["fights"]:
        fight["r_name"] = fid_to_name.get(fight["r_fighter_id"], "")
        fight["b_name"] = fid_to_name.get(fight["b_fighter_id"], "")

    log.info("Fetching odds from BestFightOdds...")
    try:
        odds_map = scrape_odds(data["fights"])
        for fight in data["fights"]:
            odds_r, odds_b = odds_map.get(fight["fight_id"], (None, None))
            fight["odds_red"]  = odds_r
            fight["odds_blue"] = odds_b
    except Exception as exc:
        log.warning("BFO odds scrape failed (%s) -- continuing without odds", exc)

    # Strip the helper keys before returning
    for fight in data["fights"]:
        fight.pop("r_name", None)
        fight.pop("b_name", None)

    return data


# -- Incremental DB insert -----------------------------------------------------

_FIGHTER_COLS   = ("fighter_id", "name", "height", "reach", "stance", "dob")
_FIGHT_COLS     = (
    "fight_id", "event_id", "date", "division",
    "r_fighter_id", "b_fighter_id", "winner_id",
    "method", "title_fight", "odds_red", "odds_blue",
    # Fight duration: rolling.py and predict.py derive fight time as
    # match_time_sec + (finish_round - 1) * 300 -- without these every
    # refreshed fight counts as 0 minutes (Jul-Sep 2026 were inserted so).
    "finish_round", "match_time_sec",
    "location", "country", "finish_details",
    "no_of_rounds",
)
_STAT_COLS = (
    "fight_id", "fighter_id", "date", "corner",
    "kd",
    "sig_str_landed",  "sig_str_atmpted",
    "total_str_landed","total_str_atmpted",
    "td_landed",       "td_atmpted",
    "sub_att", "ctrl",
    "head_landed",   "head_atmpted",
    "body_landed",   "body_atmpted",
    "leg_landed",    "leg_atmpted",
    "dist_landed",   "dist_atmpted",
    "clinch_landed", "clinch_atmpted",
    "ground_landed", "ground_atmpted",
    # The scraper parses reversals; leaving it out here left every fight from
    # Jul 2026 on with NULL reversals (check_db_health.py now catches it).
    "reversals",
    "total_fight_time",
)


def _row(d: dict, cols: tuple) -> tuple:
    return tuple(d.get(c) for c in cols)


def _mmss_to_secs(text: str | None) -> int | None:
    """'3:42' -> 222 (time elapsed in the final round)."""
    try:
        mins, secs = str(text).split(":")
        return int(mins) * 60 + int(secs)
    except (ValueError, AttributeError):
        return None


def _placeholders(cols: tuple) -> str:
    return ",".join("?" * len(cols))


def _db_cols(cur, table: str) -> set[str]:
    """Return the set of column names that actually exist in *table*."""
    return {r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}


def _insert_new_data(data: dict, conn: sqlite3.Connection) -> set[str]:
    """
    Insert scraped rows into all three tables using INSERT OR IGNORE semantics.
    Adapts to the actual DB schema so it works with both UFCStats-format and
    mdabbert-format databases.

    Returns the set of affected fighter_ids (for incremental rolling stats).
    """
    cur = conn.cursor()

    # Auto-add odds columns to fights if they are missing (one-time migration)
    fight_db_cols = _db_cols(cur, "fights")
    for col in ("odds_red", "odds_blue"):
        if col not in fight_db_cols:
            cur.execute(f"ALTER TABLE fights ADD COLUMN {col} REAL")
            log.info("Migrated: added column %s to fights", col)
            fight_db_cols.add(col)

    # The scraper reports the final-round clock as "m:ss" and the fight date
    # only on the fight dict; the DB stores match_time_sec, and rolling.py
    # also expects fight_stats.date to be set.
    fight_dates = {}
    for f in data["fights"]:
        f.setdefault("match_time_sec", _mmss_to_secs(f.get("finish_round_time")))
        f.setdefault("no_of_rounds", f.get("scheduled_rounds") or (5 if f.get("title_fight") else 3))
        fight_dates[f["fight_id"]] = f.get("date")
    for s in data["fight_stats"]:
        s.setdefault("date", fight_dates.get(s["fight_id"]))

    # Restrict each insert to columns that actually exist in the DB
    fighter_cols =tuple(c for c in _FIGHTER_COLS if c in _db_cols(cur, "fighters"))
    fight_cols   = tuple(c for c in _FIGHT_COLS   if c in fight_db_cols)
    stat_cols    = tuple(c for c in _STAT_COLS     if c in _db_cols(cur, "fight_stats"))

    if len(stat_cols) < len(_STAT_COLS):
        missing = set(_STAT_COLS) - set(stat_cols)
        log.warning(
            "fight_stats is missing %d UFCStats columns (%s...). "
            "This DB was built from mdabbert format -- rolling stats will not be "
            "recomputed for new fights. Rebuild the DB from UFCStats CSV for full functionality.",
            len(missing), ", ".join(sorted(missing)[:3]),
        )

    # fighters
    if data["fighters"] and fighter_cols:
        cur.executemany(
            f"INSERT OR IGNORE INTO fighters ({','.join(fighter_cols)}) "
            f"VALUES ({_placeholders(fighter_cols)})",
            [_row(f, fighter_cols) for f in data["fighters"]],
        )
        log.info("Inserted/skipped %d fighters", len(data["fighters"]))

    # fights
    if data["fights"] and fight_cols:
        cur.executemany(
            f"INSERT OR IGNORE INTO fights ({','.join(fight_cols)}) "
            f"VALUES ({_placeholders(fight_cols)})",
            [_row(f, fight_cols) for f in data["fights"]],
        )
        log.info("Inserted/skipped %d fights", len(data["fights"]))

    # fight_stats
    if data["fight_stats"] and stat_cols:
        cur.executemany(
            f"INSERT OR IGNORE INTO fight_stats ({','.join(stat_cols)}) "
            f"VALUES ({_placeholders(stat_cols)})",
            [_row(s, stat_cols) for s in data["fight_stats"]],
        )
        log.info("Inserted/skipped %d fight_stats rows", len(data["fight_stats"]))

    affected_fids = {s["fighter_id"] for s in data["fight_stats"]}
    return affected_fids


# -- Refresh modes -------------------------------------------------------------

_MASTER_CSV = RAW_DIR / "ufc-master.csv"


def refresh_auto(dry_run: bool = False) -> None:
    """
    Scrape new fights, append to ufc-master.csv, rebuild DB, and retrain.

    Flow:
      1. Scrape ufcstats.com + BestFightOdds for new events
      2. Convert per-fight stats to pre-fight career snapshots (csv_builder)
      3. Append new rows to raw_data/ufc-master.csv
      4. Rebuild DB from updated CSV via ingest_mdabbert
      5. Rerun feature engineering + model training (steps 4-7)
         -- ELO and all diff features are recomputed from scratch on the full updated DB
    """
    last_date = get_last_event_date()
    if last_date is None:
        log.error("No existing database found. Run the full pipeline first.")
        sys.exit(1)

    if not _MASTER_CSV.exists():
        log.error("Source CSV not found: %s", _MASTER_CSV)
        log.error("Expected raw_data/ufc-master.csv to be the source-of-truth CSV.")
        sys.exit(1)

    log.info("Last recorded event: %s. Checking for new fights...", last_date)

    data = scrape_new_fights(since=last_date)
    check_empty_events(data.get("empty_events", []))

    if not data["fights"]:
        log.info("No new fights found since %s. Database is up to date.", last_date)
        return

    log.info(
        "Found %d new fights (%d fighters, %d stat rows).",
        len(data["fights"]),
        len(data["fighters"]),
        len(data["fight_stats"]),
    )

    # ---- Build career-snapshot CSV rows ----
    log.info("Converting scraped stats to career-snapshot format for CSV...")
    from scrapers.csv_builder import build_csv_rows
    new_rows_df = build_csv_rows(data, DB_PATH, DB_V1_PATH)

    if new_rows_df.empty:
        log.warning("No CSV rows could be built from scraped data. Aborting.")
        return

    if dry_run:
        log.info(
            "[DRY RUN] Would append %d rows to %s and retrain.",
            len(new_rows_df), _MASTER_CSV,
        )
        return

    # ---- Persist scraped data into the UFCStats DB ----
    # Without this, get_last_event_date() never advances and every future
    # run re-scrapes the same "new" events indefinitely.
    conn = sqlite3.connect(str(DB_PATH))
    try:
        _insert_new_data(data, conn)
        conn.commit()
    finally:
        conn.close()
    log.info("Persisted scraped fights into %s", DB_PATH)

    # ---- Append to ufc-master.csv ----
    existing_df = pd.read_csv(_MASTER_CSV, low_memory=False)
    # Align columns: new_rows_df may be missing some CSV columns -- fill with NaN
    updated_df = pd.concat([existing_df, new_rows_df], ignore_index=True, sort=False)
    updated_df.to_csv(_MASTER_CSV, index=False)
    log.info(
        "Updated %s: %d total rows (+%d new).",
        _MASTER_CSV, len(updated_df), len(new_rows_df),
    )

    # ---- Rebuild DB from updated CSV ----
    log.info("Rebuilding DB from updated CSV via ingest_mdabbert...")
    from db.ingest_mdabbert import ingest
    ingest(_MASTER_CSV, DB_V1_PATH)

    log.info("Refresh complete. Run the v1 CSV enrichment scripts, ml/ML_data_preparation_v1.py, "
              "and ml/train_v1_models.py next.")


# -- CLI -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh the UFC database and retrain models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python scripts/refresh_data.py --auto
  python scripts/refresh_data.py --auto --dry-run
        """,
    )
    parser.add_argument("--auto", action="store_true", required=True, help="Auto-scrape new events")
    parser.add_argument("--dry-run", action="store_true", help="Preview without making changes")

    args = parser.parse_args()

    last = get_last_event_date()
    log.info("UFC Predictor -- Data Refresh")
    log.info("Last DB event : %s", last or "N/A (no DB)")

    refresh_auto(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
