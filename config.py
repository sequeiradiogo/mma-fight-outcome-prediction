"""
config.py — Central configuration for the UFC Predictor project.

All file paths and tunable constants live here so every script can import
them instead of hardcoding values.
"""

from pathlib import Path

# ── Directories ───────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent
DB_DIR     = ROOT_DIR / "db"
ML_DIR     = ROOT_DIR / "ml"
RAW_DIR    = ROOT_DIR / "raw_data"

# ── Database ──────────────────────────────────────────────────────────────────
DB_UFCSTATS_PATH = DB_DIR / "ufc_ufcstats.db"    # UFCStats per-fight DB with rolling stats
DB_PATH          = DB_UFCSTATS_PATH               # active DB for ML pipeline (branch: feat/ufcstats-schema)
_DB_MDABBERT     = DB_DIR / "ufc_v2.db"           # mdabbert career-aggregate DB (primary prediction source)
DB_BACKUPS_KEEP  = 5                              # automatic *_backup_<timestamp>.db copies kept per DB (db/backup.py)

# ── ML Datasets ───────────────────────────────────────────────────────────────
CSV_MASTER         = RAW_DIR / "ufc-master.csv"          # mdabbert source CSV with historical odds
CSV_V1_WITH_ELO    = ML_DIR / "ufc_ml_data_v1.csv"

# ── v1 (mdabbert) Model Artifacts ─────────────────────────────────────────────
MODELS_V1_DIR          = ROOT_DIR / "models_v1"
MODEL_V1_XGB_PATH      = MODELS_V1_DIR / "xgboost.joblib"
MODEL_V1_XGB_FEATURES  = MODELS_V1_DIR / "xgb_features.joblib"
MODEL_V1_LR_PATH       = MODELS_V1_DIR / "logistic_regression.joblib"
MODEL_V1_LR_SCALER     = MODELS_V1_DIR / "lr_scaler.joblib"
MODEL_V1_LR_FEATURES   = MODELS_V1_DIR / "lr_features.joblib"
MODEL_V1_RF_PATH       = MODELS_V1_DIR / "random_forest.joblib"
MODEL_V1_RF_FEATURES   = MODELS_V1_DIR / "rf_features.joblib"
MODEL_V1_LGBM_PATH     = MODELS_V1_DIR / "lightgbm.joblib"
MODEL_V1_LGBM_FEATURES = MODELS_V1_DIR / "lgbm_features.joblib"
MODEL_V1_ENSEMBLE_PATH = MODELS_V1_DIR / "ensemble.joblib"
MODEL_V1_MLP_PATH      = MODELS_V1_DIR / "mlp.joblib"
MODEL_V1_MLP_FEATURES  = MODELS_V1_DIR / "mlp_features.joblib"
MODEL_V1_MLP_SCALER    = MODELS_V1_DIR / "mlp_scaler.joblib"
MODEL_V1_STACKING_PATH = MODELS_V1_DIR / "stacking.joblib"
MODEL_V1_FINISH_PATH      = MODELS_V1_DIR / "finish_type.joblib"
MODEL_V1_FINISH_FEATURES  = MODELS_V1_DIR / "finish_type_features.joblib"

# Production models -- trained on 100% of data, used exclusively for inference
MODELS_V1_PROD_DIR          = ROOT_DIR / "models_v1_prod"
MODEL_V1_PROD_XGB_PATH      = MODELS_V1_PROD_DIR / "xgboost.joblib"
MODEL_V1_PROD_XGB_FEATURES  = MODELS_V1_PROD_DIR / "xgb_features.joblib"
MODEL_V1_PROD_LR_PATH       = MODELS_V1_PROD_DIR / "logistic_regression.joblib"
MODEL_V1_PROD_LR_SCALER     = MODELS_V1_PROD_DIR / "lr_scaler.joblib"
MODEL_V1_PROD_LR_FEATURES   = MODELS_V1_PROD_DIR / "lr_features.joblib"
MODEL_V1_PROD_RF_PATH       = MODELS_V1_PROD_DIR / "random_forest.joblib"
MODEL_V1_PROD_RF_FEATURES   = MODELS_V1_PROD_DIR / "rf_features.joblib"
MODEL_V1_PROD_LGBM_PATH     = MODELS_V1_PROD_DIR / "lightgbm.joblib"
MODEL_V1_PROD_LGBM_FEATURES = MODELS_V1_PROD_DIR / "lgbm_features.joblib"
MODEL_V1_PROD_ENSEMBLE_PATH = MODELS_V1_PROD_DIR / "ensemble.joblib"
MODEL_V1_PROD_MLP_PATH      = MODELS_V1_PROD_DIR / "mlp.joblib"
MODEL_V1_PROD_MLP_FEATURES  = MODELS_V1_PROD_DIR / "mlp_features.joblib"
MODEL_V1_PROD_MLP_SCALER    = MODELS_V1_PROD_DIR / "mlp_scaler.joblib"
MODEL_V1_PROD_FINISH_PATH     = MODELS_V1_PROD_DIR / "finish_type.joblib"
MODEL_V1_PROD_FINISH_FEATURES = MODELS_V1_PROD_DIR / "finish_type_features.joblib"
DB_V1_PATH             = _DB_MDABBERT    # public alias for v1 DB

# ── ELO ───────────────────────────────────────────────────────────────────────
STARTING_ELO         = 1400   # slightly below 1500 to penalise unknowns
K_FACTOR_NORMAL      = 32
K_FACTOR_PROVISIONAL = 90     # large jumps for first few fights
PROVISIONAL_LIMIT    = 3      # fights before becoming "established"

# ── Glicko-2 ──────────────────────────────────────────────────────────────────
GLICKO_START_R     = 1500    # initial rating (Glicko-2 scale)
GLICKO_START_RD    = 350.0   # initial rating deviation (high = very uncertain)
GLICKO_START_SIGMA = 0.06    # initial volatility
GLICKO_TAU         = 0.5     # system constant; constrains how fast volatility changes

# ── ML Training ───────────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT = 0.80        # 80 % history → train, 20 % recent → test
RANDOM_STATE     = 42
TARGET_COL       = "target"   # 1 = Red wins, 0 = Blue wins
META_COLS        = ["fight_id", "date", "division", "target"]

# All *_PARAMS below were tuned in 2026-06 on an older feature set; re-tuning on the
# current data was worse (issue #42, docs/decisions.md "Hyperparameter tuning").

# ── XGBoost Hyperparameters (tuned via Optuna, 100 trials, 2026-06-11) ───────
XGB_PARAMS: dict = {
    "n_estimators":     674,
    "learning_rate":    0.011268,
    "max_depth":        2,
    "subsample":        0.7935,
    "colsample_bytree": 0.4755,
    "min_child_weight": 8,
    "gamma":            1.6109,
    "reg_alpha":        0.3191,
    "reg_lambda":       2.6403,
}

# ── Logistic Regression Hyperparameters (tuned via Optuna, 100 trials, 2026-06-11) ──
LR_PARAMS: dict = {
    "C":            0.002849,
    "solver":       "lbfgs",
    "max_iter":     888,
    "class_weight": "balanced",
}

# ── Random Forest Hyperparameters (tuned via Optuna, 100 trials, 2026-06-11) ──
RF_PARAMS: dict = {
    "n_estimators":      323,
    "max_depth":         10,
    "min_samples_split": 7,
    "min_samples_leaf":  10,
    "max_features":      "sqrt",
    "class_weight":      None,
}

# ── LightGBM Hyperparameters (tuned via Optuna, 100 trials, 2026-06-11) ─────
LGBM_PARAMS: dict = {
    "n_estimators":     563,
    "learning_rate":    0.010007,
    "max_depth":        4,
    "num_leaves":       122,
    "subsample":        0.7463,
    "colsample_bytree": 0.9553,
    "reg_alpha":        0.9506,
    "reg_lambda":       1.6967,
}

# ── MLP Hyperparameters (PyTorch; tuned via Optuna, 100 trials, 2026-06-11) ──
MLP_PARAMS: dict = {
    "hidden_sizes": [64, 64],   # a list, not a tuple: DVC reads this file as params (dvc.yaml)
    "dropout":      0.4775,
    "lr":           4.388e-3,
    "weight_decay": 4.476e-3,
    "batch_size":   64,
    "max_epochs":   300,
    "patience":     20,
    "batch_norm":   False,
}

# ── Feature Engineering ───────────────────────────────────────────────────────
# Columns excluded from the automatic difference-feature loop
# Columns excluded from the automatic difference-feature loop.
# total_fight_time is a proxy for career length (wins+losses) used only
# for debutant detection — its diff is a linear combo of wins_diff + losses_diff.
# Raw per-fight counts (_landed/_atmpted are cumulative totals for ONE fight only,
# far noisier than the derived rolling accuracy/rate stats kept below).
EXCLUDE_STAT_KEYWORDS = [
    "stance", "dob", "opponent_id", "weight", "total_fight_time",
    "_landed", "_atmpted", "sub_att", "ctrl", "kd",
]

# Features built but dropped at training and inference time (docs/decisions.md,
# "Feature selection and shrinkage").
EXCLUDED_FEATURES: list[str] = [
    # Dead columns -- all zeros (phantom diffs from rolling stats join)
    "date_diff",
    "outcome_diff",
    # Zero importance across all 4 models
    "age_diff",
    # Glicko-2 features: near-zero target correlation (0.004 / -0.002); removing
    # them improves 2026 accuracy by +1.5pp (67.0% total vs 66.7% with Glicko).
    # ELO already captures the rating signal more cleanly. Re-tested 2026-10-18
    # after the Glicko same-date sort fix: still no log-loss gain.
    "glicko_diff",
    "glicko_rd_diff",
    # SHAP ablation (2026-06-11): negative permutation importance across 3-4 models.
    # str_def_diff: target corr=-0.033 (wrong direction) + r=0.49 with sapm_diff (collinear).
    # sos_diff: target corr=-0.049 (wrong direction) + redundant with career record features.
    # Ablation with equal-weight ensemble: dropping these gave +0.44pp on 2025+ set.
    # Re-tested 2026-10-18 on leak-free data (700 fights 2025-02..2026-09, 5 seeds):
    # str_def_diff / sos_diff still hurt log-loss and stay out; elo_diff
    # (originally dropped with them) now helps (+0.6pp, -0.003 log-loss) and is back in.
    "str_def_diff",
    "sos_diff",
    # Pruned 2026-10-21 (per-feature permutation importance + group drop-and-retrain
    # of the real eval pipeline over 9 seeds): dropping all 20 below improved the
    # base models' test log-loss by 0.004 (P=1.00) and the ensemble's hold-out
    # log-loss by 0.003 (7/9 seeds); no group hurt on its own.
    # Exact / near-exact duplicates of features that stay in
    "ufc_experience_diff",        # = wins_diff + losses_diff
    "reach_div_norm_diff",        # rho 0.995 with reach_diff
    "reach_ratio_diff",
    "splm_div_norm_diff",         # rho 0.996 with splm_diff
    "grapple_ratio_diff",         # R^2 0.99 from td_avg_diff & co
    "striker_vs_wrestler",
    "wrestler_vs_striker",
    "win_by_ko_diff",             # R^2 0.99 from ko/sub/dec rates + record
    "win_by_sub_diff",
    "win_by_dec_unanimous_diff",
    # No measurable signal (permutation importance within noise for every model)
    "career_reversals_diff",
    "ewma_reversals_diff",
    "ewma_reversals_r1_diff",
    "southpaw_adv_diff",
    "both_southpaw",
    "title_fight",
    "td_acc_slope_diff",
    "splm_slope_diff",
    "avg_td_pct_diff",
    "ground_def_diff",
    # Pre-UFC features (ml/pre_ufc.py) left out 2026-11-11: all 14 are computed
    # and stored, 6 are used. Real eval pipeline, 9 seeds, vs no pre-UFC features:
    # the 6-feature set gave hold-out log-loss -0.0037 (6/9; -0.0011 on fights
    # with odds) and accuracy 63.1% -> 63.9%; all 14 gave -0.0034 (7/9) but
    # +0.0007 on fights with odds and 62.0%. Dropping only the opponent-quality
    # trio was worst (hold-out +0.0001).
    "ext_wins_diff",
    "ext_losses_diff",
    "ext_ko_losses_diff",
    "ext_win_streak_diff",
    "ext_named_promo_fights_diff",
    "pro_days_since_last_diff",
    "ext_win_opp_elo_diff",
    "ext_opp_win_rate_diff",
]

# Minimum fight date included in the ML training set.
# Set to 2018-01-01 based on adversarial validation (issue #47) -- pre-2018 fights
# show significant distribution shift and hurt out-of-sample accuracy.
MIN_FIGHT_DATE = "2018-01-01"

# Temporal sample weighting: weight = exp(-alpha * delta^beta) where delta = max_year - year.
# alpha=0.0 disables weighting entirely. beta=1.0 is flat exponential decay (original);
# beta>1.0 accelerates decay for older fights while keeping recent fights near full weight.
SAMPLE_WEIGHT_ALPHA = 0.01
SAMPLE_WEIGHT_BETA  = 1.5

# Shrinkage of per-fighter rates toward the league average (ml/shrinkage.py, issue #69):
# k pseudo-rounds of league average added to each fighter's rounds. 0 = off.
# Only decides how the training CSV is built: live inference uses the settings
# recorded with the loaded model (feature_settings.joblib), so a change takes
# effect at the next full retrain (monthly-refresh.yml), never before.
# On since 2026-11-16: k = 6 by division was better at 9 of 10 forecast origins
# (2023-06..2026-11 hold-outs, 9 seeds each), mean hold-out log-loss -0.0046,
# ECE 6.4 -> 5.9pp, accuracy +0.5pp; the exception is the most recent hold-out
# (+0.0023), mostly 5 fights of 1-UFC-fight fighters (issue #69).
SHRINK_K = 6.0
# Shrink toward the fight's division average instead of the UFC-wide one
# (ml/shrinkage.DIV_PRIORS; small divisions fall back to the UFC-wide prior).
SHRINK_BY_DIVISION = True
# One k per stat (ml/shrinkage.STAT_K, estimated by next-fight regression on
# 2018-01..2022-06, scripts/estimate_shrink_k.py) instead of SHRINK_K for all;
# SHRINK_K stays the k of stats without an estimate and SHRINK_K = 0 still
# switches everything off. Off: tested 2026-11-16 (issue #69, pre-registration
# 5, 11 origins x 9 seeds) it was -0.0001 hold-out log-loss vs k = 6 (6/11
# origins) and no better than a uniform k = 12; kept because it is the
# statistically sounder model and may matter with other features or more data.
SHRINK_PER_STAT = False

# Recent form window (number of prior fights to average)
RECENT_FORM_WINDOW = 3

# Opponents to average for strength-of-schedule (SOS) computation
SOS_WINDOW = 5

# KO vulnerability: fights to look back for recent KO/TKO stoppages
KO_VULN_WINDOW = 3

# EWMA span for time-decay striking/TD accuracy features
EWMA_SPAN = 5

# Fights to look back when computing trajectory/momentum slopes and streaks
TRAJECTORY_WINDOW = 5

# Known UFC weight divisions (lowercase, as stored in DB) in ascending weight order
DIVISIONS = [
    "women's strawweight",
    "women's flyweight",
    "women's bantamweight",
    "women's featherweight",
    "flyweight",
    "bantamweight",
    "featherweight",
    "lightweight",
    "welterweight",
    "middleweight",
    "light heavyweight",
    "heavyweight",
]

# Finish method → integer class (used by finish_type_model.py)
FINISH_METHOD_MAP: dict[str, int] = {
    "Decision - Unanimous": 0,
    "Decision - Split":     0,
    "Decision - Majority":  0,
    "KO/TKO":               1,
    "TKO - Doctor's Stoppage": 1,
    "Could Not Continue":   1,
    "Submission":           2,
}
FINISH_CLASS_NAMES = ["Decision", "KO/TKO", "Submission"]

# Finish-type model features (issue #30). How a fight ends doesn't depend on who
# is in the red corner, so it uses corner-invariant features only: for each stat
# below, the sum and the absolute difference of the two fighters' pre-fight values
# (shrunk like the win features), plus the fight context -- division one-hots,
# title_fight and five_rounds (scheduled for 5 rounds; live: title fight or main
# event). Built by ML_data_preparation_v1.py and, live, by
# predict.build_feature_vector; the win models drop them (train_v1_models.preprocess).
FINISH_INV_STATS: list[str] = [
    "ko_rate", "sub_rate", "dec_rate", "ko_vuln", "kd_received", "ewma_kd_received",
    "splm", "sapm", "td_avg", "avg_sub_att", "ewma_sub_att", "ewma_ctrl_r1",
    "str_def", "td_def", "recent_finish_rate", "win_by_ko", "win_by_sub",
    "total_rounds_fought",
]
FINISH_ONLY_FEATURES: list[str] = [
    f"{s}_{kind}" for s in FINISH_INV_STATS for kind in ("sum", "absdiff")
] + ["five_rounds"]
# Small on purpose: the old 400-tree, depth-4 model on every v1 column (~110 features,
# ~2,800 fights) had worse test log-loss than division + title + rounds alone at
# 8 of 8 forecast origins (issue #30). Fixed before the experiment, not tuned.
FINISH_XGB_PARAMS: dict = {
    "n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "min_child_weight": 20,
    "subsample": 0.8, "colsample_bytree": 0.8,
}

# ── Division normalization constants ─────────────────────────────────────────
# Per-division reach std (cm) for reach_div_norm_diff feature. Used by BOTH training
# (ML_data_preparation_v1.py) and inference (predict.build_feature_vector) -- training
# used to recompute them from the data on every build, so live drifted ~6% (splm).
# Recomputed 2026-10-09 from ufc_v2.db, 2018+, leak-free career stats.
DIV_REACH_STD: dict[str, float] = {
    "bantamweight":         5.89,
    "catch weight":         9.87,
    "featherweight":        5.49,
    "flyweight":            5.78,
    "heavyweight":          6.84,
    "light heavyweight":    6.44,
    "lightweight":          5.69,
    "middleweight":         6.00,
    "welterweight":         6.50,
    "women's bantamweight": 4.77,
    "women's featherweight": 5.34,
    "women's flyweight":    5.64,
    "women's strawweight":  5.78,
}
DIV_REACH_STD_FALLBACK = 6.5     # average within-division reach std

# Per-division sig-strike-per-minute std for splm_div_norm_diff feature.
DIV_SPLM_STD: dict[str, float] = {
    "bantamweight":         1.62,
    "catch weight":         2.04,
    "featherweight":        1.89,
    "flyweight":            1.55,
    "heavyweight":          2.18,
    "light heavyweight":    1.79,
    "lightweight":          2.13,
    "middleweight":         2.31,
    "welterweight":         2.41,
    "women's bantamweight": 1.63,
    "women's featherweight": 2.07,
    "women's flyweight":    1.64,
    "women's strawweight":  1.47,
}
DIV_SPLM_STD_FALLBACK = 2.0      # conservative cross-division default

# League-average defence (%) used by the opp_adj_* features (opp_adj = own stat x
# league allowed / avg allowed by the fighter's past opponents). Frozen and shared
# by add_computed_features_to_csv.py and predict.compute_opp_adjusted_stats: both
# used to average the UFCStats DB on the fly -- training over the whole DB, live
# over the DB truncated at the event date -- so live values were ~0.1% off and
# check_live_parity.py failed once shrinkage (issue #69) made the diffs smaller.
# Mean of non-zero UFCStats fight_stats values, 2026-11-11 refresh.
LEAGUE_DEF: dict[str, float] = {
    "str_def":  55.9925,
    "td_def":   65.9923,
    "head_def": 64.8425,
    "body_def": 33.2334,
    "dist_def": 62.7042,
}

# ── Fighter name aliases ──────────────────────────────────────────────────────
# Maps alternate/historical names (lowercased) -> canonical UFCStats name.
# Covers Kaggle CSV typos, married name changes, nickname vs legal name, and
# transliteration differences between the Kaggle dataset and UFCStats.
# Keys must be lowercase; values must match the name in the fighters table.
NAME_ALIASES: dict[str, str] = {
    # Kaggle CSV typos
    "alekander volkov":     "Alexander Volkov",
    "caludia gadelha":      "Claudia Gadelha",
    "caludio puelles":      "Claudio Puelles",
    "krzystof jotko":       "Krzysztof Jotko",
    "vincente luque":       "Vicente Luque",
    "isabela de pauda":     "Isabela de Padua",
    "ode obsourne":         "Ode Osbourne",
    "youssef zalel":        "Youssef Zalal",
    "zhalgas zhamagulov":   "Zhalgas Zhumagulov",
    "nina ansaroff":        "Nina Nunes",
    "ariane lipski":        "Ariane da Silva",
    "brianna van buren":    "Brianna Fortino",
    "ulka sasaki":          "Yuta Sasaki",
    "roberto sanchez":      "Robert Sanchez",
    # Married name changes
    "ariane lipski":        "Ariane Carnelossi",
    "cheyanne buys":        "Cheyanne Vlismas",
    "joanne calderwood":    "Joanne Wood",
    "katlyn chookagian":    "Katlyn Cerminara",
    "michelle waterson":    "Michelle Waterson-Gomez",
    "nina ansaroff":        "Nina Nunes",
    "tecia torres":         "Tecia Pennington",
    # Nickname / ring name vs legal name
    "cris cyborg":          "Cristiane Justino",
    "mirko cro cop":        "Mirko Filipovic",
    "rampage jackson":      "Quinton Jackson",
    "minotauro nogueira":   "Antonio Rodrigo Nogueira",
    "patricio freire":      "Patricio Pitbull",
    # Name format differences (spacing, transliteration, Chinese name order)
    "weili zhang":          "Zhang Weili",
    "tiequan zhang":        "Zhang Tiequan",
    "na liang":             "Liang Na",
    "aori qileng":          "Aoriqileng",
    "rong zhu":             "Rongzhu",
    "su mudaerji":          "Sumudaerji",
    "wuliji buren":         "Wulijiburen",
    "heili alateng":        "Alatengheili",
    "an ying wang":         "Anying Wang",
    "seohee ham":           "Seo Hee Ham",
    "da un jung":           "Da Woon Jung",
    "da-un jung":           "Da Woon Jung",
    "jun yong park":        "JunYong Park",
    "chanmi jeon":          "Chan-Mi Jeon",
    "roldan sangcha-an":    "Roldan Sangcha'an",
    # Shortened / informal vs full name
    "alex munoz":           "Alexander Munoz",
    "alexandra albu":       "Aleksandra Albu",
    "ali qaisi":            "Ali AlQaisi",
    "benny alloway":        "Ben Alloway",
    "bradley scott":        "Brad Scott",
    "carlo pedersoli":      "Carlo Pedersoli Jr.",
    "costas philippou":     "Constantinos Philippou",
    "grigorii popov":       "Grigory Popov",
    "heather jo clark":     "Heather Clark",
    "ian garry":            "Ian Machado Garry",
    "jim crute":            "Jimmy Crute",
    "jimmy wallhead":       "Jim Wallhead",
    "joshua culibao":       "Josh Culibao",
    "joshua sampo":         "Josh Sampo",
    "kai kamaka":           "Kai Kamaka III",
    "kai kamaka iii":       "Kai Kamaka",
    "kai kara france":      "Kai Kara-France",
    "luci pudilova":        "Lucie Pudilova",
    "montserrat conejo":    "Montserrat Conejo Ruiz",
    "montserrat rendon":    "Montse Rendon",
    "nico musoke":          "Nicholas Musoke",
    "peter yan":            "Petr Yan",
    "philip rowe":          "Phil Rowe",
    "phillip hawes":        "Phil Hawes",
    "rick glenn":           "Ricky Glenn",
    "rob whiteford":        "Robert Whiteford",
    "roberto sanchez":      "Robert Sanchez",
    "waldo cortes-acosta":  "Waldo Cortes Acosta",
    "zachary reese":        "Zach Reese",
    # Kaggle names unresolved by rebuild_career_stats.py (2026-10): rename / legal name / order
    "bobby green":           "King Green",
    "yana kunitskaya":       "Yana Santos",
    "veronica macedo":       "Veronica Hardy",
    "liu pingyuan":          "Pingyuan Liu",
    "danaa batgerel":        "Batgerel Danaa",
    "mizuki inoue":          "Mizuki",
    "polo reyes":            "Marco Polo Reyes",
    "elizeu dos santos":     "Elizeu Zaleski dos Santos",
    "rocco martin":          "Anthony Rocco Martin",
    "raphael pessoa nunes":  "Raphael Pessoa",
    "alvaro herrera":        "Alvaro Herrera Mendoza",
    "luiz garagorri":        "Eduardo Garagorri",
    "kalinn williams":       "Khaos Williams",
    "omar antonio morales ferrer": "Omar Morales",
    "tim johnson":           "Timothy Johnson",
}
