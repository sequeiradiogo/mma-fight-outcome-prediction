"""
ML_data_preparation_v1.py -- Build the v1 (mdabbert) feature CSV.

Uses ufc_v2.db (career-aggregate fight_stats) and applies the same
feature improvements as v2 PRs 36, 46, 50, 52:
  PR 36: stance matchup, finish rates, inactivity, KO vulnerability, SOS,
         corrected symmetry augmentation for striker/wrestler interaction terms
  PR 46: calibrated ensemble (handled in train_v1_models.py)
  PR 46: slope features -- slope of career avg_sig_str_pct, splm, avg_td_pct
         over the last TRAJECTORY_WINDOW fights (slope of the running career
         average, not per-fight values -- still a valid trajectory signal)
  PR 50: age_diff removed (dead feature)
  PR 52: Glicko-2 (glicko_diff, glicko_rd_diff)

Group B EWMA expansion (issue #63):
  ewma_head_acc_diff, ewma_body_acc_diff, ewma_dist_acc_diff (zone accuracy decay)
  ewma_clinch_per_diff, ewma_sub_att_diff, ewma_kd_received_diff (rate decay)

v1 already covers win/loss streaks via career_win_streak_diff / career_lose_streak_diff.

Output: ml/ufc_ml_data_v1.csv

Usage:
    python ml/ML_data_preparation_v1.py
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import (
    CSV_V1_WITH_ELO,
    DB_V1_PATH,
    DIV_REACH_STD,
    DIV_REACH_STD_FALLBACK,
    DIV_SPLM_STD,
    DIV_SPLM_STD_FALLBACK,
    DIVISIONS,
    FINISH_INV_STATS,
    FINISH_METHOD_MAP,
    META_COLS,
    MIN_FIGHT_DATE,
    NAME_ALIASES,
    RANDOM_STATE,
    SAMPLE_WEIGHT_ALPHA,
    STARTING_ELO,
    TARGET_COL,
    TRAIN_TEST_SPLIT,
)
from utils.logger import get_logger
from ml.pre_ufc import MODEL_FEATURES as PRE_UFC_FEATURES, NO_DATA as PRE_UFC_NO_DATA  # noqa: E402
from ml.shrinkage import config_settings, csv_settings_path, shrink_wide, write_settings  # noqa: E402

log = get_logger(__name__)


# Career-aggregate columns from v1 fight_stats to diff
_STAT_COLS = [
    "wins", "losses",
    "career_win_streak", "career_lose_streak", "longest_win_streak",
    "total_rounds_fought", "total_title_bouts",
    "avg_sig_str_pct", "avg_sub_att", "avg_td_pct",
    "height", "reach",
    "splm", "td_avg",
    "win_by_ko", "win_by_sub", "win_by_dec_unanimous", "win_by_dec_split",
    # age_diff excluded per permutation importance (PR 50)
]


def compute_sample_weights(dates: pd.Series) -> np.ndarray | None:
    """Power-law decay weights: exp(-alpha * delta^beta), delta = max_year - year.
    beta=1 is flat exponential; beta>1 steepens decay for older fights.
    Returns None when SAMPLE_WEIGHT_ALPHA is 0 (uniform weights)."""
    from config import SAMPLE_WEIGHT_ALPHA, SAMPLE_WEIGHT_BETA
    if SAMPLE_WEIGHT_ALPHA == 0.0:
        return None
    years = pd.to_datetime(dates).dt.year.astype(float)
    max_year = float(years.max())
    delta = max_year - years
    return np.exp(-SAMPLE_WEIGHT_ALPHA * (delta ** SAMPLE_WEIGHT_BETA)).values


# ── Dataset builder ───────────────────────────────────────────────────────────

def build_v1_dataset(conn: sqlite3.Connection, min_date: str | None = None) -> pd.DataFrame:
    """
    Build the full v1 ML feature DataFrame (one row per fight, pre-augmentation).

    Returns a DataFrame with META_COLS + all feature columns.
    Does NOT apply symmetry augmentation -- that is done per-fold during training.
    """
    log.info("Loading fights and fight_stats from v1 DB...")

    fights = pd.read_sql_query(
        "SELECT * FROM fights ORDER BY date ASC, fight_id ASC",
        conn,
    )
    fights["date"] = pd.to_datetime(fights["date"])

    fs = pd.read_sql_query("SELECT * FROM fight_stats", conn)

    r_stats = (
        fs[fs["corner"] == "r"]
        .drop(columns=["corner", "fighter_id"])
        .rename(columns=lambda c: f"r_{c}" if c != "fight_id" else c)
    )
    b_stats = (
        fs[fs["corner"] == "b"]
        .drop(columns=["corner", "fighter_id"])
        .rename(columns=lambda c: f"b_{c}" if c != "fight_id" else c)
    )

    wide = (
        fights
        .merge(r_stats, on="fight_id", how="left")
        .merge(b_stats, on="fight_id", how="left")
    )

    # Shrink noisy per-fighter rates toward the league average by pre-fight
    # rounds (ml/shrinkage.py; no-op while config.SHRINK_K is 0). Done on the
    # per-corner columns before anything below derives from them, exactly as
    # predict.build_feature_vector does live.
    shrink_wide(wide)

    # ── Pre-computed features (stored in fight_stats via ingest_mdabbert.py) ──
    # All features were pre-computed by add_computed_features_to_csv.py and
    # ingested as r_<col>/b_<col> in fight_stats. Alias to <col>_red/<col>_blue
    # for the diff section below.
    _PRECOMPUTED = (
        "elo", "glicko", "glicko_rd",
        "recent_win_rate", "recent_finish_rate",
        "sos", "ko_rate", "sub_rate", "dec_rate",
        "days_since_last", "ko_vuln", "kd_received",
        "str_acc_slope", "splm_slope", "td_acc_slope",
        "sapm", "str_def", "td_def",
        "head_acc", "body_acc", "leg_acc",
        "ewma_str_acc", "ewma_td_acc", "ewma_head_acc", "ewma_body_acc", "ewma_dist_acc", "str_acc_var",
        "ewma_splm", "ewma_td_avg", "ewma_sapm", "ewma_clinch_per", "ewma_sub_att", "ewma_kd_received",
        "opp_adj_splm", "opp_adj_td_avg",
        "head_def", "body_def", "dist_def", "ground_def",
        "opp_adj_head_acc", "opp_adj_body_acc", "opp_adj_dist_acc",
        "adj_str_def", "adj_acc_def", "adj_sig_land_ratio",
        # Group E: reversals
        "career_reversals", "ewma_reversals",
        # Group F: R1 stats (zero-filled when backfill not yet run)
        "ewma_ctrl_r1", "ewma_splm_r1", "ewma_reversals_r1",
        # Pre-UFC record / opponent quality / mma_elo (ml/pre_ufc.py)
        *PRE_UFC_FEATURES,
    )
    for col in _PRECOMPUTED:
        wide[f"{col}_red"]  = pd.to_numeric(wide.get(f"r_{col}"), errors="coerce")
        wide[f"{col}_blue"] = pd.to_numeric(wide.get(f"b_{col}"), errors="coerce")

    # ── Build output ──────────────────────────────────────────────────────────
    log.info("Building diff and derived features...")

    ml = pd.DataFrame()
    ml["fight_id"] = wide["fight_id"]
    ml["date"]     = wide["date"]
    ml["division"] = wide["division"]
    ml["target"]   = (wide["winner_id"] == wide["r_fighter_id"]).astype(int)

    # Career-aggregate diff features
    for col in _STAT_COLS:
        r_vals = pd.to_numeric(wide.get(f"r_{col}", 0), errors="coerce").fillna(0)
        b_vals = pd.to_numeric(wide.get(f"b_{col}", 0), errors="coerce").fillna(0)
        diff = r_vals - b_vals
        if col in ("height", "reach"):
            # UFCStats has no height/reach for some newcomers (stored as 0):
            # unknown on either side -> no difference, not a ~180 cm gap.
            # Same rule in predict.build_feature_vector.
            diff = diff.where((r_vals > 0) & (b_vals > 0), 0.0)
        ml[f"{col}_diff"] = diff

    # Rating diffs
    ml["elo_diff"]      = wide["elo_red"].fillna(STARTING_ELO)  - wide["elo_blue"].fillna(STARTING_ELO)
    ml["glicko_diff"]   = wide["glicko_red"].fillna(1500)        - wide["glicko_blue"].fillna(1500)
    ml["glicko_rd_diff"]= wide["glicko_rd_red"].fillna(350)      - wide["glicko_rd_blue"].fillna(350)

    # Recent form diffs
    for stat in ("recent_win_rate", "recent_finish_rate"):
        r_col = wide[f"{stat}_red"].fillna(0)
        b_col = wide[f"{stat}_blue"].fillna(0)
        ml[f"{stat}_diff"] = (r_col - b_col).values

    # Style, stance, division, rank features -- pre-computed in fights table
    for col in (
        "grapple_ratio_diff", "striker_vs_wrestler", "wrestler_vs_striker",
        "southpaw_adv_diff", "both_southpaw", "weightclass_rank_diff",
    ):
        ml[col] = pd.to_numeric(wide[col] if col in wide.columns else 0, errors="coerce").fillna(0).values

    for div in DIVISIONS:
        col = "div_" + div.replace(" ", "_").replace("'", "")
        ml[col] = pd.to_numeric(wide[col] if col in wide.columns else 0, errors="coerce").fillna(0).astype(int).values

    # Simple diffs for all pre-stored per-fighter features
    _DIFF_STATS = (
        "recent_win_rate", "recent_finish_rate",
        "ko_rate", "sub_rate", "dec_rate",
        "days_since_last", "sos", "ko_vuln", "kd_received",
        "str_acc_slope", "splm_slope", "td_acc_slope",
        "sapm", "str_def", "td_def",
        "head_acc", "body_acc", "leg_acc",
        "ewma_str_acc", "ewma_td_acc", "ewma_head_acc", "ewma_body_acc", "ewma_dist_acc", "str_acc_var",
        "ewma_splm", "ewma_td_avg", "ewma_sapm", "ewma_clinch_per", "ewma_sub_att", "ewma_kd_received",
        "opp_adj_splm", "opp_adj_td_avg",
        "head_def", "body_def", "dist_def", "ground_def",
        "opp_adj_head_acc", "opp_adj_body_acc", "opp_adj_dist_acc",
        "adj_str_def", "adj_acc_def", "adj_sig_land_ratio",
        # Group E: reversals
        "career_reversals", "ewma_reversals",
        # Group F: R1 stats
        "ewma_ctrl_r1", "ewma_splm_r1", "ewma_reversals_r1",
        # Pre-UFC record / opponent quality / mma_elo
        *PRE_UFC_FEATURES,
    )
    _FILLNA = {
        "days_since_last": 365,
        "sos": STARTING_ELO,
        **PRE_UFC_NO_DATA,   # a fight not mapped to UFCStats: the no-history value, not 0
    }
    for stat in _DIFF_STATS:
        fill = _FILLNA.get(stat, 0)
        r_col = wide[f"{stat}_red"].fillna(fill)
        b_col = wide[f"{stat}_blue"].fillna(fill)
        ml[f"{stat}_diff"] = (r_col - b_col).values

    ml["title_fight"] = pd.to_numeric(wide["title_fight"], errors="coerce").fillna(0).astype(int).values

    # ── Items 4+5: Division-normalized reach and SPLM diffs ───────────────────
    # A reach/output advantage matters more in lower weight classes where the
    # distribution is compressed.  Per-division std normalisation makes a single
    # coefficient work across all divisions.
    # The per-division stds are fixed constants shared with predict.py --
    # recomputing them from the data on every build made live values drift.
    r_reach_num = pd.to_numeric(wide.get("r_reach"), errors="coerce").fillna(0)
    b_reach_num = pd.to_numeric(wide.get("b_reach"), errors="coerce").fillna(0)
    div_key = wide["division"].astype(str).str.lower().str.strip()
    per_row_reach_std = div_key.map(DIV_REACH_STD).fillna(DIV_REACH_STD_FALLBACK).clip(lower=1.0)
    ml["reach_div_norm_diff"] = (ml["reach_diff"] / per_row_reach_std.values).fillna(0)

    # Reach ratio: relative advantage vs raw gap; 0 when either reach is unknown
    _both_known = (r_reach_num > 0) & (b_reach_num > 0)
    ml["reach_ratio_diff"] = (
        ((r_reach_num / b_reach_num.clip(lower=1.0)) - 1.0)
        .where(_both_known, 0.0)
        .fillna(0.0)
        .values
    )

    r_splm_num = pd.to_numeric(wide.get("r_splm"), errors="coerce").fillna(0)
    b_splm_num = pd.to_numeric(wide.get("b_splm"), errors="coerce").fillna(0)
    per_row_splm_std = div_key.map(DIV_SPLM_STD).fillna(DIV_SPLM_STD_FALLBACK).clip(lower=0.1)
    ml["splm_div_norm_diff"] = ((r_splm_num - b_splm_num) / per_row_splm_std.values).fillna(0)

    # ── Item 6: TD offense vs TD defense matchup ──────────────────────────────
    # Expected net grappling edge: how many TDs will Red land given Blue's defense
    # minus how many Blue will land given Red's defense.
    # td_def is stored as a percentage (0-100); convert to fraction.
    r_td_avg_vals = pd.to_numeric(wide.get("r_td_avg"), errors="coerce").fillna(0)
    b_td_avg_vals = pd.to_numeric(wide.get("b_td_avg"), errors="coerce").fillna(0)
    r_td_def_frac = wide["td_def_red"].fillna(0).clip(0, 100) / 100.0
    b_td_def_frac = wide["td_def_blue"].fillna(0).clip(0, 100) / 100.0
    ml["td_offense_matchup"] = (
        r_td_avg_vals.values * (1.0 - b_td_def_frac.values) -
        b_td_avg_vals.values * (1.0 - r_td_def_frac.values)
    )

    # ── Item 7: Age x inactivity interaction ──────────────────────────────────
    # An older fighter returning from a long layoff degrades more than a young one.
    # The interaction captures this joint effect (neither alone predicts it as well).
    r_age_vals  = pd.to_numeric(wide.get("r_age"), errors="coerce").fillna(30.0)
    b_age_vals  = pd.to_numeric(wide.get("b_age"), errors="coerce").fillna(30.0)
    r_days_vals = wide["days_since_last_red"].fillna(365)
    b_days_vals = wide["days_since_last_blue"].fillna(365)
    ml["age_x_layoff_diff"] = (
        r_age_vals.values * r_days_vals.values -
        b_age_vals.values * b_days_vals.values
    )

    # ── Group D: Age ratio + UFC experience (issue #63) ───────────────────────
    # age_ratio_diff: mma-ai.net feature #7 -- relative age advantage.
    # log(r/b), not r/b - 1: swapping corners must negate it (make_symmetric,
    # ml.calibration.symmetric_proba); r/b - 1 gave +0.162 one way, -0.139 the other.
    _both_age_known = (r_age_vals > 0) & (b_age_vals > 0)
    ml["age_ratio_diff"] = (
        np.log(r_age_vals.clip(lower=1.0) / b_age_vals.clip(lower=1.0))
        .where(_both_age_known, 0.0)
        .fillna(0.0)
        .values
    )

    # ufc_experience_diff: mma-ai.net feature #9 -- total UFC fights as proxy.
    r_exp = pd.to_numeric(wide.get("r_wins"), errors="coerce").fillna(0) + \
            pd.to_numeric(wide.get("r_losses"), errors="coerce").fillna(0)
    b_exp = pd.to_numeric(wide.get("b_wins"), errors="coerce").fillna(0) + \
            pd.to_numeric(wide.get("b_losses"), errors="coerce").fillna(0)
    ml["ufc_experience_diff"] = (r_exp - b_exp).values

    # ── Finish-type model: corner-invariant features (issue #30) ─────────────
    # Sum and |difference| of the same shrunk per-corner values the diffs above
    # use; predict.build_feature_vector builds them the same way live. The win
    # models drop them (config.FINISH_ONLY_FEATURES).
    for stat in FINISH_INV_STATS:
        r_val = pd.to_numeric(wide[f"r_{stat}"], errors="coerce").fillna(0)
        b_val = pd.to_numeric(wide[f"b_{stat}"], errors="coerce").fillna(0)
        ml[f"{stat}_sum"]     = (r_val + b_val).values
        ml[f"{stat}_absdiff"] = (r_val - b_val).abs().values
    ml["five_rounds"] = (pd.to_numeric(wide["no_of_rounds"], errors="coerce") == 5).astype(int).values

    # ── Exclusion filters ─────────────────────────────────────────────────────
    n_before = len(ml)

    cutoff = min_date or MIN_FIGHT_DATE
    ml = ml[pd.to_datetime(ml["date"]) >= cutoff].copy()
    n_date = n_before - len(ml)

    # Debut filter: total_fight_time == 0 in v1 means no prior recorded fights
    r_time = pd.to_numeric(wide["r_total_fight_time"], errors="coerce").fillna(0)
    b_time = pd.to_numeric(wide["b_total_fight_time"], errors="coerce").fillna(0)
    debut_mask = pd.Series((r_time.values == 0) | (b_time.values == 0), index=wide.index)
    ml = ml[~debut_mask.reindex(ml.index, fill_value=False)].copy()
    n_debut = (n_before - n_date) - len(ml)

    log.info(
        "Filtered: %d pre-%s | %d debuts | %d rows remaining",
        n_date, cutoff, n_debut, len(ml),
    )

    return ml


# ── Symmetry augmentation (with PR 36 bug fix) ───────────────────────────────

# Red-minus-Blue features whose names lack the _diff suffix; negated on flip.
_ANTISYMMETRIC_COLS = {"td_offense_matchup"}


def mirror_features(df: pd.DataFrame) -> pd.DataFrame:
    """The same fights with Red and Blue swapped (features only -- the target,
    if present, is left alone). The corner flip make_symmetric() trains on, and
    what ml.calibration.symmetric_proba() predicts on at inference."""
    df_flip = df.copy()
    diff_cols = [c for c in df.columns if "_diff" in c or c in _ANTISYMMETRIC_COLS]
    df_flip[diff_cols] = df_flip[diff_cols] * -1
    if "striker_vs_wrestler" in df.columns and "wrestler_vs_striker" in df.columns:
        df_flip["striker_vs_wrestler"] = df["wrestler_vs_striker"]
        df_flip["wrestler_vs_striker"] = df["striker_vs_wrestler"]
    return df_flip


def make_symmetric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flip Red <-> Blue to double training data and remove corner bias.
    Applied per-fold during training, NOT in the saved CSV.

    Fixes PR 36 bug: striker_vs_wrestler and wrestler_vs_striker
    must be swapped (not just negated) when corners are flipped.

    td_offense_matchup is a Red-minus-Blue difference without the _diff
    suffix; until 2026-10 it was left un-negated, which made it exactly
    uncorrelated with the target after augmentation (pure noise to the models).
    """
    df_flip = mirror_features(df)
    df_flip[TARGET_COL] = 1 - df[TARGET_COL]
    return pd.concat([df, df_flip], ignore_index=True).sort_values("date").reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v1 feature CSV.")
    parser.add_argument(
        "--min-date",
        default=None,
        metavar="YYYY-MM-DD",
        help=f"Earliest fight date to include (default: config.MIN_FIGHT_DATE={MIN_FIGHT_DATE}).",
    )
    args = parser.parse_args()

    if not DB_V1_PATH.exists():
        log.error("v1 DB not found at '%s'.", DB_V1_PATH)
        sys.exit(1)

    conn = sqlite3.connect(str(DB_V1_PATH))
    df   = build_v1_dataset(conn, min_date=args.min_date)
    conn.close()

    feature_cols = [c for c in df.columns if c not in META_COLS]
    log.info("Feature set: %d features", len(feature_cols))
    log.info("Feature names: %s", feature_cols)

    CSV_V1_WITH_ELO.parent.mkdir(exist_ok=True)
    df.to_csv(CSV_V1_WITH_ELO, index=False)
    log.info("Saved %d rows to %s", len(df), CSV_V1_WITH_ELO)
    # How the rates were shrunk -- training copies this into the model tier so
    # predict.py shrinks live features the way the loaded model was trained.
    write_settings(csv_settings_path(CSV_V1_WITH_ELO), config_settings())

    # Quick sanity check
    n_test = int(len(df) * (1 - TRAIN_TEST_SPLIT))
    log.info(
        "Train/test split: %d train | %d test (%.0f%% split)",
        len(df) - n_test, n_test, (1 - TRAIN_TEST_SPLIT) * 100,
    )


if __name__ == "__main__":
    main()
