"""
train_v1_models.py -- Train all v1 (mdabbert) models and calibrated ensemble.

Trains XGBoost, Logistic Regression, Random Forest, LightGBM, and a
calibrated soft-vote ensemble from the v1 feature CSV. Saves all
artifacts to models_v1/.

Usage:
    python ml/train_v1_models.py
    python ml/train_v1_models.py --tune --trials 100      # CV log-loss on the eval fit window
    python ml/train_v1_models.py --model xgb
    python ml/train_v1_models.py --model lr --tune --trials 50
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import (
    CSV_V1_WITH_ELO,
    EXCLUDED_FEATURES,
    FINISH_ONLY_FEATURES,
    LGBM_PARAMS,
    LR_PARAMS,
    META_COLS,
    MLP_PARAMS,
    MODEL_V1_ENSEMBLE_PATH,
    MODEL_V1_STACKING_PATH,
    MODEL_V1_LGBM_FEATURES,
    MODEL_V1_LGBM_PATH,
    MODEL_V1_LR_FEATURES,
    MODEL_V1_LR_PATH,
    MODEL_V1_LR_SCALER,
    MODEL_V1_MLP_FEATURES,
    MODEL_V1_MLP_PATH,
    MODEL_V1_MLP_SCALER,
    MODEL_V1_RF_FEATURES,
    MODEL_V1_RF_PATH,
    MODEL_V1_XGB_FEATURES,
    MODEL_V1_XGB_PATH,
    MODELS_V1_DIR,
    MODEL_V1_PROD_ENSEMBLE_PATH,
    MODEL_V1_PROD_LGBM_FEATURES,
    MODEL_V1_PROD_LGBM_PATH,
    MODEL_V1_PROD_LR_FEATURES,
    MODEL_V1_PROD_LR_PATH,
    MODEL_V1_PROD_LR_SCALER,
    MODEL_V1_PROD_MLP_FEATURES,
    MODEL_V1_PROD_MLP_PATH,
    MODEL_V1_PROD_MLP_SCALER,
    MODEL_V1_PROD_RF_FEATURES,
    MODEL_V1_PROD_RF_PATH,
    MODEL_V1_PROD_XGB_FEATURES,
    MODEL_V1_PROD_XGB_PATH,
    MODELS_V1_PROD_DIR,
    RANDOM_STATE,
    RF_PARAMS,
    TARGET_COL,
    TRAIN_TEST_SPLIT,
    XGB_PARAMS,
)
from ml.calibration import symmetric_proba
from ml.shrinkage import csv_settings_path, read_settings, stamp_models_dir
from ml.ML_data_preparation_v1 import compute_sample_weights, make_symmetric
from ml.purged_cv import PurgedWalkForwardCV
from ml.pytorch_mlp import PyTorchMLP
from utils.logger import get_logger

log = get_logger(__name__)

MODELS_V1_DIR.mkdir(exist_ok=True)
MODELS_V1_PROD_DIR.mkdir(exist_ok=True)

# Calibration holdout fraction of training data
CAL_FRAC = 0.20

# Bounds on isotonic-calibrated probabilities. Unbounded, the top/bottom bin of
# a ~560-row calibration window is often all wins/losses, so calibrators output
# exactly 1.0/0.0 for any score beyond it -- 3-4 confidently wrong fights per
# hold-out window and absurd EV in value-bet calculations. The bounds are stored
# inside each calibrator, so predict.py / api.py / backtest_v1.py inherit them.
# 0.05/0.95 beat both 0.03/0.97 and unbounded on hold-out log-loss in every
# seed tested (2026-10-19).
CAL_PROB_MIN = 0.05
CAL_PROB_MAX = 0.95


def _isotonic() -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=CAL_PROB_MIN, y_max=CAL_PROB_MAX)


def _mirror(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calibration data plus its corner-swapped copy (p -> 1-p, y -> 1-y).

    The base models are trained corner-symmetric, but the calibration window
    holds real fights only, where Red wins ~55%: calibrators fit on it learned
    a red-corner prior (2025+ backtest: Red +5.6pp on average, 19% of picks
    flipped when the corners were swapped). Isotonic / Platt fits on
    point-symmetric data are point-symmetric, so c(1-p) = 1 - c(p). Works for
    a single probability column or a (n, k) matrix of base-model probabilities.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    return np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y])

_ALL_MODELS = ["xgb", "lr", "rf", "lgbm", "mlp", "ensemble", "stacking"]


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_data(min_date: str | None = None) -> pd.DataFrame:
    if not CSV_V1_WITH_ELO.exists():
        log.error(
            "v1 feature CSV not found at '%s'. "
            "Run: python ml/ML_data_preparation_v1.py",
            CSV_V1_WITH_ELO,
        )
        sys.exit(1)
    df = pd.read_csv(CSV_V1_WITH_ELO)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if min_date:
        n_before = len(df)
        df = df[df["date"] >= min_date].reset_index(drop=True)
        log.info("Date filter %s: dropped %d rows, %d remaining", min_date, n_before - len(df), len(df))
    log.info("Loaded %d rows x %d columns from %s", *df.shape, CSV_V1_WITH_ELO.name)
    return df


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=META_COLS).fillna(0).replace([np.inf, -np.inf], 0)
    X = X.drop(columns=[f for f in EXCLUDED_FEATURES + FINISH_ONLY_FEATURES if f in X.columns])
    y = df[TARGET_COL]
    return X, y


def eval_fit_end(n: int) -> int:
    """Eval tier: every base model trains on rows [:eval_fit_end(n)].

    Rows [eval_fit_end(n):split] are the calibration window (LR Platt, MLP
    isotonic, the ensemble's per-model calibrators, the stacking meta-model) and
    must be out-of-sample for every base model. Until 2026-10 the tree models
    trained on the whole [:split] window, so the ensemble calibrated them on
    in-sample predictions: calibrated test log-loss was RF 0.78 / LGBM 0.70
    instead of 0.63 / 0.64, and Optuna weighted them down accordingly.
    """
    return int(int(n * TRAIN_TEST_SPLIT) * (1 - CAL_FRAC))


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) for the eval tier -- train stops at the calibration window."""
    fit_end = eval_fit_end(len(df))
    idx     = int(len(df) * TRAIN_TEST_SPLIT)
    train   = df.iloc[:fit_end]
    test    = df.iloc[idx:]
    log.info("Train: %d fights up to %s", len(train), train["date"].max().date())
    log.info("Test:  %d fights from %s", len(test),  test["date"].min().date())
    return train, test


# ── Hyperparameter tuning (--tune) ────────────────────────────────────────────

# CV objective of --tune: "logloss" (on corner-symmetrised probabilities, as at
# inference) or "accuracy" (the only objective until 2026-11, issue #42).
TUNE_METRIC = "logloss"


def _tune_window(df: pd.DataFrame, prod: bool) -> pd.DataFrame:
    """Rows --tune may see: all of them for prod, only the base models' fit window
    for the eval tier. Until 2026-11 eval tuning ran its CV over the whole CSV, so
    tuned params had seen the calibration window and the test split (issue #42)."""
    return df if prod else df.iloc[:eval_fit_end(len(df))]


def _tune(name: str, df: pd.DataFrame, n_trials: int, suggest, fit_proba,
          metric: str | None = None) -> dict:
    """Optuna search (seeded TPE) over purged walk-forward CV folds of *df*.

    suggest(trial) -> params; fit_proba(params, X_tr, y_tr, weights, X_va) ->
    corner-symmetrised P(red) on X_va. Log-loss is minimised, accuracy maximised.
    """
    import optuna
    from sklearn.metrics import log_loss

    metric = metric or TUNE_METRIC
    if metric not in ("logloss", "accuracy"):
        raise ValueError(f"unknown tune metric {metric!r}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("Tuning %s on %s (%d trials, %d fights up to %s)...",
             name, metric, n_trials, len(df), df["date"].max().date())
    folds = []
    for tr_idx, va_idx in PurgedWalkForwardCV(n_splits=5, gap_days=180).split(df["date"]):
        sym = make_symmetric(df.iloc[tr_idx].copy())
        X_tr, y_tr = preprocess(sym)
        X_va, y_va = preprocess(df.iloc[va_idx])
        folds.append((X_tr, y_tr, compute_sample_weights(sym["date"]), X_va, y_va.values))

    def objective(trial) -> float:
        params = suggest(trial)
        scores = []
        for X_tr, y_tr, w, X_va, y_va in folds:
            p = np.clip(fit_proba(params, X_tr, y_tr, w, X_va), 1e-6, 1 - 1e-6)
            scores.append(log_loss(y_va, p, labels=[0, 1]) if metric == "logloss"
                          else float(np.mean((p >= 0.5) == y_va)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize" if metric == "logloss" else "maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False, catch=(Exception,))
    log.info("%s best CV %s: %.4f  params: %s", name, metric, study.best_value, study.best_params)
    return study.best_params


# ── XGBoost ───────────────────────────────────────────────────────────────────

def train_xgb(df: pd.DataFrame, tune: bool = False, n_trials: int = 50, prod: bool = False) -> None:
    log.info("=== XGBoost%s ===", " (prod)" if prod else "")
    params = _tune_xgb(_tune_window(df, prod), n_trials) if tune else {**XGB_PARAMS, "random_state": RANDOM_STATE}
    fit_p  = {k: v for k, v in params.items() if k != "eval_metric"}

    if prod:
        train_sym     = make_symmetric(df)
        X_tr, y_tr    = preprocess(train_sym)
        w             = compute_sample_weights(train_sym["date"])
        feature_names = list(X_tr.columns)
        model = XGBClassifier(**fit_p, eval_metric="logloss")
        model.fit(X_tr, y_tr, sample_weight=w, verbose=False)
        print("XGBoost prod: trained on 100% of data")
        joblib.dump(model,         MODEL_V1_PROD_XGB_PATH)
        joblib.dump(feature_names, MODEL_V1_PROD_XGB_FEATURES)
        log.info("Saved prod xgboost.joblib + xgb_features.joblib")
    else:
        train_df, test_df = time_split(df)
        train_sym     = make_symmetric(train_df)
        X_tr, y_tr    = preprocess(train_sym)
        X_te, y_te    = preprocess(test_df)
        w             = compute_sample_weights(train_sym["date"])
        feature_names = list(X_tr.columns)
        # No early stopping: it used the test set to pick the tree count, and the
        # prod tier always trains the full n_estimators
        model = XGBClassifier(**fit_p, eval_metric="logloss")
        model.fit(X_tr, y_tr, sample_weight=w, verbose=False)
        acc = accuracy_score(y_te, symmetric_proba(lambda Z: model.predict_proba(Z)[:, 1], X_te) >= 0.5)
        log.info("XGBoost test accuracy: %.2f%%", acc * 100)
        print(f"XGBoost test accuracy: {acc:.2%}")
        joblib.dump(model,         MODEL_V1_XGB_PATH)
        joblib.dump(feature_names, MODEL_V1_XGB_FEATURES)
        log.info("Saved xgboost.joblib + xgb_features.joblib")


def _tune_xgb(df: pd.DataFrame, n_trials: int) -> dict:
    def suggest(trial) -> dict:
        return {
            "n_estimators":     trial.suggest_int("n_estimators",     100, 800),
            "learning_rate":    trial.suggest_float("learning_rate",   0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth",         2, 7),
            "subsample":        trial.suggest_float("subsample",       0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight",  1, 10),
            "gamma":            trial.suggest_float("gamma",           0.0, 2.0),
            "reg_alpha":        trial.suggest_float("reg_alpha",       0.0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda",      0.5, 5.0),
            "random_state":     RANDOM_STATE,
        }

    def fit_proba(p, X_tr, y_tr, w, X_va):
        m = XGBClassifier(**p, eval_metric="logloss", verbosity=0)
        m.fit(X_tr, y_tr, sample_weight=w)
        return symmetric_proba(lambda Z: m.predict_proba(Z)[:, 1], X_va)

    return {**_tune("XGBoost", df, n_trials, suggest, fit_proba), "random_state": RANDOM_STATE}


# ── Logistic Regression ───────────────────────────────────────────────────────

def train_lr(df: pd.DataFrame, tune: bool = False, n_trials: int = 50, prod: bool = False) -> None:
    log.info("=== Logistic Regression%s ===", " (prod)" if prod else "")
    params = _tune_lr(_tune_window(df, prod), n_trials) if tune else LR_PARAMS

    n = len(df)
    if prod:
        # 85% train, 15% Platt calibration -- no held-out test
        tr_end  = int(n * 0.85)
        cal_end = n
    else:
        # Train up to the shared calibration window, Platt on it, 20% test
        tr_end  = eval_fit_end(n)
        cal_end = int(n * TRAIN_TEST_SPLIT)

    train_sym  = make_symmetric(df.iloc[:tr_end].copy())
    df_cal     = df.iloc[tr_end:cal_end]
    X_tr, y_tr   = preprocess(train_sym)
    X_cal, y_cal = preprocess(df_cal)
    feature_names = list(X_tr.columns)
    w = compute_sample_weights(train_sym["date"])

    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)

    base = LogisticRegression(**params)
    base.fit(X_tr_s, y_tr, sample_weight=w)

    probs_cal_raw = symmetric_proba(lambda Z: base.predict_proba(scaler.transform(Z))[:, 1], X_cal)
    platt = LogisticRegression(max_iter=1000)
    p_fit, y_fit = _mirror(probs_cal_raw, y_cal.values)
    platt.fit(p_fit.reshape(-1, 1), y_fit)

    if prod:
        print("LR prod: trained on 85% + calibrated on 15%")
        joblib.dump({"base": base, "platt": platt}, MODEL_V1_PROD_LR_PATH)
        joblib.dump(scaler,        MODEL_V1_PROD_LR_SCALER)
        joblib.dump(feature_names, MODEL_V1_PROD_LR_FEATURES)
        log.info("Saved prod logistic_regression.joblib")
    else:
        df_test   = df.iloc[cal_end:]
        X_te, y_te = preprocess(df_test)
        raw_te     = symmetric_proba(lambda Z: base.predict_proba(scaler.transform(Z))[:, 1], X_te)
        probs_te   = platt.predict_proba(raw_te.reshape(-1, 1))[:, 1]
        acc = accuracy_score(y_te, (probs_te >= 0.5).astype(int))
        log.info("LR test accuracy: %.2f%%", acc * 100)
        print(f"LR test accuracy: {acc:.2%}")
        joblib.dump({"base": base, "platt": platt}, MODEL_V1_LR_PATH)
        joblib.dump(scaler,        MODEL_V1_LR_SCALER)
        joblib.dump(feature_names, MODEL_V1_LR_FEATURES)
        log.info("Saved logistic_regression.joblib + lr_scaler.joblib + lr_features.joblib")


def _tune_lr(df: pd.DataFrame, n_trials: int) -> dict:
    def suggest(trial) -> dict:
        return {
            "C":            trial.suggest_float("C", 0.001, 10.0, log=True),
            "solver":       trial.suggest_categorical("solver", ["lbfgs", "saga"]),
            "max_iter":     trial.suggest_int("max_iter", 200, 2000),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }

    def fit_proba(p, X_tr, y_tr, w, X_va):
        sc = StandardScaler()
        m = LogisticRegression(**p)
        m.fit(sc.fit_transform(X_tr), y_tr, sample_weight=w)
        return symmetric_proba(lambda Z: m.predict_proba(sc.transform(Z))[:, 1], X_va)

    return _tune("LR", df, n_trials, suggest, fit_proba)


# ── Random Forest ─────────────────────────────────────────────────────────────

def train_rf(df: pd.DataFrame, tune: bool = False, n_trials: int = 50, prod: bool = False) -> None:
    log.info("=== Random Forest%s ===", " (prod)" if prod else "")
    params = _tune_rf(_tune_window(df, prod), n_trials) if tune else {**RF_PARAMS, "random_state": RANDOM_STATE}

    if prod:
        train_sym     = make_symmetric(df)
        X_tr, y_tr    = preprocess(train_sym)
        feature_names = list(X_tr.columns)
        w             = compute_sample_weights(train_sym["date"])
        model = RandomForestClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=w)
        print("RF prod: trained on 100% of data")
        joblib.dump(model,         MODEL_V1_PROD_RF_PATH)
        joblib.dump(feature_names, MODEL_V1_PROD_RF_FEATURES)
        log.info("Saved prod random_forest.joblib + rf_features.joblib")
    else:
        train_df, test_df = time_split(df)
        train_sym     = make_symmetric(train_df)
        X_tr, y_tr    = preprocess(train_sym)
        X_te, y_te    = preprocess(test_df)
        feature_names = list(X_tr.columns)
        w             = compute_sample_weights(train_sym["date"])
        model = RandomForestClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=w)
        acc = accuracy_score(y_te, symmetric_proba(lambda Z: model.predict_proba(Z)[:, 1], X_te) >= 0.5)
        log.info("RF test accuracy: %.2f%%", acc * 100)
        print(f"RF test accuracy: {acc:.2%}")
        joblib.dump(model,         MODEL_V1_RF_PATH)
        joblib.dump(feature_names, MODEL_V1_RF_FEATURES)
        log.info("Saved random_forest.joblib + rf_features.joblib")


def _tune_rf(df: pd.DataFrame, n_trials: int) -> dict:
    def suggest(trial) -> dict:
        return {
            "n_estimators":      trial.suggest_int("n_estimators",      100, 800),
            "max_depth":         trial.suggest_int("max_depth",          4, 20),
            "min_samples_split": trial.suggest_int("min_samples_split",  2, 20),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf",   1, 10),
            "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight":      trial.suggest_categorical("class_weight", [None, "balanced"]),
            "random_state":      RANDOM_STATE,
        }

    def fit_proba(p, X_tr, y_tr, w, X_va):
        m = RandomForestClassifier(**p)
        m.fit(X_tr, y_tr, sample_weight=w)
        return symmetric_proba(lambda Z: m.predict_proba(Z)[:, 1], X_va)

    return {**_tune("RF", df, n_trials, suggest, fit_proba), "random_state": RANDOM_STATE}


# ── LightGBM ──────────────────────────────────────────────────────────────────

def train_lgbm(df: pd.DataFrame, tune: bool = False, n_trials: int = 50, prod: bool = False) -> None:
    log.info("=== LightGBM%s ===", " (prod)" if prod else "")
    params = _tune_lgbm(_tune_window(df, prod), n_trials) if tune else {**LGBM_PARAMS, "random_state": RANDOM_STATE}

    if prod:
        train_sym     = make_symmetric(df)
        X_tr, y_tr    = preprocess(train_sym)
        feature_names = list(X_tr.columns)
        w             = compute_sample_weights(train_sym["date"])
        model = LGBMClassifier(**params, verbosity=-1)
        model.fit(X_tr.values, y_tr, sample_weight=w)
        print("LightGBM prod: trained on 100% of data")
        joblib.dump(model,         MODEL_V1_PROD_LGBM_PATH)
        joblib.dump(feature_names, MODEL_V1_PROD_LGBM_FEATURES)
        log.info("Saved prod lightgbm.joblib + lgbm_features.joblib")
    else:
        train_df, test_df = time_split(df)
        train_sym     = make_symmetric(train_df)
        X_tr, y_tr    = preprocess(train_sym)
        X_te, y_te    = preprocess(test_df)
        feature_names = list(X_tr.columns)
        w             = compute_sample_weights(train_sym["date"])
        model = LGBMClassifier(**params, verbosity=-1)
        model.fit(X_tr.values, y_tr, sample_weight=w)
        acc = accuracy_score(y_te, symmetric_proba(lambda Z: model.predict_proba(Z.values)[:, 1], X_te) >= 0.5)
        log.info("LightGBM test accuracy: %.2f%%", acc * 100)
        print(f"LightGBM test accuracy: {acc:.2%}")
        joblib.dump(model,         MODEL_V1_LGBM_PATH)
        joblib.dump(feature_names, MODEL_V1_LGBM_FEATURES)
        log.info("Saved lightgbm.joblib + lgbm_features.joblib")


def _tune_lgbm(df: pd.DataFrame, n_trials: int) -> dict:
    def suggest(trial) -> dict:
        return {
            "n_estimators":     trial.suggest_int("n_estimators",     100, 800),
            "learning_rate":    trial.suggest_float("learning_rate",   0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth",         2, 8),
            "num_leaves":       trial.suggest_int("num_leaves",        16, 128),
            "subsample":        trial.suggest_float("subsample",       0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha",       0.0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda",      0.0, 3.0),
            "random_state":     RANDOM_STATE,
        }

    def fit_proba(p, X_tr, y_tr, w, X_va):
        m = LGBMClassifier(**p, verbosity=-1)
        m.fit(X_tr.values, y_tr, sample_weight=w)
        return symmetric_proba(lambda Z: m.predict_proba(Z.values)[:, 1], X_va)

    return {**_tune("LightGBM", df, n_trials, suggest, fit_proba), "random_state": RANDOM_STATE}


# ── MLP Neural Network ────────────────────────────────────────────────────────

def train_mlp(df: pd.DataFrame, tune: bool = False, n_trials: int = 50, prod: bool = False) -> None:
    log.info("=== MLP Neural Network (PyTorch)%s ===", " (prod)" if prod else "")
    params = _tune_mlp(_tune_window(df, prod), n_trials) if tune else {**MLP_PARAMS, "random_state": RANDOM_STATE}

    n = len(df)
    if prod:
        tr_end  = int(n * 0.85)
        cal_end = n
    else:
        tr_end  = eval_fit_end(n)
        cal_end = int(n * TRAIN_TEST_SPLIT)

    train_sym  = make_symmetric(df.iloc[:tr_end].copy())
    df_cal     = df.iloc[tr_end:cal_end]
    X_tr, y_tr   = preprocess(train_sym)
    X_cal, y_cal = preprocess(df_cal)
    feature_names = list(X_tr.columns)

    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)

    base = PyTorchMLP(**params)
    base.fit(X_tr_s, y_tr.values)

    raw_cal    = symmetric_proba(lambda Z: base.predict_proba(scaler.transform(Z))[:, 1], X_cal)
    calibrator = _isotonic()
    calibrator.fit(*_mirror(raw_cal, y_cal.values))

    if prod:
        print("MLP prod: trained on 85% + calibrated on 15%")
        joblib.dump({"base": base, "platt": calibrator}, MODEL_V1_PROD_MLP_PATH)
        joblib.dump(scaler,        MODEL_V1_PROD_MLP_SCALER)
        joblib.dump(feature_names, MODEL_V1_PROD_MLP_FEATURES)
        log.info("Saved prod mlp.joblib + mlp_scaler.joblib + mlp_features.joblib")
    else:
        df_test   = df.iloc[cal_end:]
        X_te, y_te = preprocess(df_test)
        probs_te   = calibrator.predict(symmetric_proba(lambda Z: base.predict_proba(scaler.transform(Z))[:, 1], X_te))
        acc = accuracy_score(y_te, (probs_te >= 0.5).astype(int))
        log.info("MLP test accuracy: %.2f%%", acc * 100)
        print(f"MLP test accuracy: {acc:.2%}")
        joblib.dump({"base": base, "platt": calibrator}, MODEL_V1_MLP_PATH)
        joblib.dump(scaler,        MODEL_V1_MLP_SCALER)
        joblib.dump(feature_names, MODEL_V1_MLP_FEATURES)
        log.info("Saved mlp.joblib + mlp_scaler.joblib + mlp_features.joblib")


def _tune_mlp(df: pd.DataFrame, n_trials: int) -> dict:
    def suggest(trial) -> dict:
        return {
            "hidden_sizes": trial.suggest_categorical(
                "hidden_sizes",
                [(64, 64), (128, 64), (128, 128), (256, 128, 64), (256, 128, 64, 32)],
            ),
            "dropout":       trial.suggest_float("dropout",       0.1, 0.5),
            "lr":            trial.suggest_float("lr",            1e-4, 1e-2, log=True),
            "weight_decay":  trial.suggest_float("weight_decay",  1e-5, 1e-2, log=True),
            "batch_size":    trial.suggest_categorical("batch_size", [32, 64, 128]),
            "batch_norm":    trial.suggest_categorical("batch_norm", [True, False]),
            "max_epochs":    200,
            "patience":      15,
            "random_state":  RANDOM_STATE,
        }

    def fit_proba(p, X_tr, y_tr, w, X_va):
        # PyTorchMLP takes no sample weights (as in train_mlp)
        sc = StandardScaler()
        m = PyTorchMLP(**p)
        m.fit(sc.fit_transform(X_tr), y_tr.values)
        return symmetric_proba(lambda Z: m.predict_proba(sc.transform(Z))[:, 1], X_va)

    best = _tune("MLP", df, n_trials, suggest, fit_proba)
    return {**best, "random_state": RANDOM_STATE, "max_epochs": 300, "patience": 20}


# ── Stacking meta-learner ─────────────────────────────────────────────────────

def train_stacking(df: pd.DataFrame) -> None:
    """
    Train a LogisticRegression meta-learner on top of the 5 calibrated base models.

    Uses the eval tier's chronological split:
      - [:eval_fit_end]        -- base models were already trained here (no leakage)
      - [eval_fit_end:split]   -- base model predictions on unseen data feed meta-LR
      - [split:]  (20%)        -- honest hold-out for accuracy reporting

    The stacking artifact is a dict with:
      "meta": LogisticRegression fitted on stacked probs
      "meta_scaler": StandardScaler for the stacked probability matrix
      "specs": list of (m_key, m_path, f_path, s_path, is_lr)
    """
    log.info("=== Stacking Meta-Learner ===")

    n       = len(df)
    tr_end  = eval_fit_end(n)
    cal_end = int(n * TRAIN_TEST_SPLIT)

    df_meta = df.iloc[tr_end:cal_end]   # meta-train slice
    df_test = df.iloc[cal_end:]          # honest hold-out

    feature_cols = [c for c in df.columns if c not in META_COLS]

    specs = [
        ("xgb",  MODEL_V1_XGB_PATH,  MODEL_V1_XGB_FEATURES,  None,                False),
        ("lr",   MODEL_V1_LR_PATH,   MODEL_V1_LR_FEATURES,   MODEL_V1_LR_SCALER,  True),
        ("rf",   MODEL_V1_RF_PATH,   MODEL_V1_RF_FEATURES,   None,                False),
        ("lgbm", MODEL_V1_LGBM_PATH, MODEL_V1_LGBM_FEATURES, None,                False),
        ("mlp",  MODEL_V1_MLP_PATH,  MODEL_V1_MLP_FEATURES,  MODEL_V1_MLP_SCALER, True),
    ]

    def _raw_proba(artifact, feat_names, scaler, is_lr, X_df) -> np.ndarray:
        Xm = X_df.reindex(columns=feat_names, fill_value=0).fillna(0)
        base = artifact["base"] if is_lr else artifact
        return symmetric_proba(
            lambda Z: base.predict_proba(scaler.transform(Z) if scaler else Z.values)[:, 1], Xm)

    loaded = []
    for m_key, m_path, f_path, s_path, is_lr in specs:
        if not m_path.exists() or not f_path.exists():
            log.warning("Skipping %s -- not found", m_key)
            continue
        artifact   = joblib.load(m_path)
        feat_names = joblib.load(f_path)
        scaler     = joblib.load(s_path) if s_path and s_path.exists() else None
        loaded.append((m_key, artifact, feat_names, scaler, is_lr))

    if len(loaded) < 2:
        log.error("Need at least 2 trained base models.")
        sys.exit(1)

    log.info("Building stacked feature matrix from %d models", len(loaded))
    X_meta_df = df_meta[feature_cols]
    X_test_df = df_test[feature_cols]
    y_meta    = df_meta[TARGET_COL].values
    y_test    = df_test[TARGET_COL].values

    # Collect raw base-model probabilities (no additional calibration — meta-LR learns the mapping)
    meta_probs = []
    test_probs = []
    for m_key, artifact, feat_names, scaler, is_lr in loaded:
        meta_probs.append(_raw_proba(artifact, feat_names, scaler, is_lr, X_meta_df))
        test_probs.append(_raw_proba(artifact, feat_names, scaler, is_lr, X_test_df))

    X_meta_stack = np.column_stack(meta_probs)
    X_test_stack = np.column_stack(test_probs)

    X_meta_stack, y_meta = _mirror(X_meta_stack, y_meta)
    meta_sc = StandardScaler()
    X_meta_s = meta_sc.fit_transform(X_meta_stack)
    X_test_s = meta_sc.transform(X_test_stack)

    meta_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE)
    meta_lr.fit(X_meta_s, y_meta)

    acc = accuracy_score(y_test, meta_lr.predict(X_test_s))
    log.info("Stacking test accuracy: %.2f%%", acc * 100)
    print(f"Stacking test accuracy: {acc:.2%}")
    print("Meta-LR coefficients per model:")
    for (m_key, *_), coef in zip(loaded, meta_lr.coef_[0]):
        print(f"  {m_key:<8s}  {coef:+.4f}")

    # File names only, resolved next to stacking.joblib at load time: absolute
    # paths pinned the artifact to this machine (a pickled WindowsPath doesn't
    # even load on Linux).
    loaded_keys = {x[0] for x in loaded}
    joblib.dump({
        "meta":        meta_lr,
        "meta_scaler": meta_sc,
        "specs":       [(m_key, m_path.name, f_path.name, s_path.name if s_path else None, is_lr)
                        for m_key, m_path, f_path, s_path, is_lr in specs
                        if m_key in loaded_keys],
        "model_keys":  [x[0] for x in loaded],
    }, MODEL_V1_STACKING_PATH)
    log.info("Saved stacking.joblib")


# ── Calibrated soft-vote ensemble ─────────────────────────────────────────────

def train_ensemble(df: pd.DataFrame, prod: bool = False) -> None:
    log.info("=== Calibrated Ensemble%s ===", " (prod)" if prod else "")

    feature_cols = [c for c in df.columns if c not in META_COLS]
    X_all = df[feature_cols]
    y_all = df[TARGET_COL].values

    if prod:
        # Calibrators are fitted on the last 20% using EVAL base model predictions
        # (eval models trained on 80%, so their predictions on the last 20% are unbiased).
        # Weights are borrowed from the eval ensemble (tuned on honest held-out data).
        # This avoids in-sample leakage from using prod base models (trained on 100%) for calibration.
        cal_idx  = int(len(df) * TRAIN_TEST_SPLIT)
        X_cal  = X_all.iloc[cal_idx:]
        y_cal  = y_all[cal_idx:]
        X_hold, y_hold = None, None   # weights + temperature come from the eval ensemble
        hold_dates     = df.iloc[cal_idx:]["date"]
        ensemble_save_path = MODEL_V1_PROD_ENSEMBLE_PATH
        log.info("Prod ensemble: calibrators on the last %d fights (%s to %s)",
                 len(y_cal), hold_dates.min().date(), hold_dates.max().date())
    else:
        split_idx = int(len(df) * TRAIN_TEST_SPLIT)
        cal_idx   = eval_fit_end(len(df))
        X_cal  = X_all.iloc[cal_idx:split_idx]
        y_cal  = y_all[cal_idx:split_idx]
        X_test = X_all.iloc[split_idx:]
        y_test = y_all[split_idx:]
        half   = len(X_test) // 2
        X_first, y_first = X_test.iloc[:half], y_test[:half]
        X_hold,  y_hold  = X_test.iloc[half:], y_test[half:]
        first_dates = df.iloc[split_idx:split_idx + half]["date"]
        hold_dates  = df.iloc[split_idx + half:]["date"]
        ensemble_save_path = MODEL_V1_ENSEMBLE_PATH
        log.info(
            "Ensemble split: %d cal | test %d (%s to %s) + hold-out %d (%s to %s)",
            len(y_cal), len(y_first), first_dates.min().date(), first_dates.max().date(),
            len(y_hold), hold_dates.min().date(), hold_dates.max().date(),
        )

    if prod:
        specs = [
            ("xgb",  MODEL_V1_PROD_XGB_PATH,  MODEL_V1_PROD_XGB_FEATURES,  None,                    False),
            ("lr",   MODEL_V1_PROD_LR_PATH,   MODEL_V1_PROD_LR_FEATURES,   MODEL_V1_PROD_LR_SCALER, True),
            ("rf",   MODEL_V1_PROD_RF_PATH,   MODEL_V1_PROD_RF_FEATURES,   None,                    False),
            ("lgbm", MODEL_V1_PROD_LGBM_PATH, MODEL_V1_PROD_LGBM_FEATURES, None,                    False),
            ("mlp",  MODEL_V1_PROD_MLP_PATH,  MODEL_V1_PROD_MLP_FEATURES,  MODEL_V1_PROD_MLP_SCALER, True),
        ]
    else:
        specs = [
            ("xgb",  MODEL_V1_XGB_PATH,  MODEL_V1_XGB_FEATURES,  None,               False),
            ("lr",   MODEL_V1_LR_PATH,   MODEL_V1_LR_FEATURES,   MODEL_V1_LR_SCALER, True),
            ("rf",   MODEL_V1_RF_PATH,   MODEL_V1_RF_FEATURES,   None,               False),
            ("lgbm", MODEL_V1_LGBM_PATH, MODEL_V1_LGBM_FEATURES, None,               False),
            ("mlp",  MODEL_V1_MLP_PATH,  MODEL_V1_MLP_FEATURES,  MODEL_V1_MLP_SCALER, True),
        ]

    loaded = []
    for m_key, m_path, f_path, s_path, is_lr in specs:
        if not m_path.exists() or not f_path.exists():
            log.warning("Skipping %s -- model not found at %s", m_key, m_path)
            continue
        artifact   = joblib.load(m_path)
        feat_names = joblib.load(f_path)
        scaler     = joblib.load(s_path) if s_path and s_path.exists() else None
        loaded.append((m_key, artifact, feat_names, scaler, is_lr))
        log.info("Loaded %s", m_key)

    if len(loaded) < 2:
        log.error("Need at least 2 trained base models. Train them first.")
        sys.exit(1)

    def _raw_proba(artifact, feat_names, scaler, is_lr, X_df) -> np.ndarray:
        Xm = X_df.reindex(columns=feat_names, fill_value=0).fillna(0)
        base = artifact["base"] if is_lr else artifact
        return symmetric_proba(
            lambda Z: base.predict_proba(scaler.transform(Z) if scaler else Z.values)[:, 1], Xm)

    if prod:
        # For prod: calibrators are fitted on eval base model predictions (unbiased --
        # eval models trained on 80%, so their last-20% predictions are held-out).
        # Weights are borrowed from the eval ensemble (tuned on honest held-out data).
        eval_specs = [
            ("xgb",  MODEL_V1_XGB_PATH,  MODEL_V1_XGB_FEATURES,  None,               False),
            ("lr",   MODEL_V1_LR_PATH,   MODEL_V1_LR_FEATURES,   MODEL_V1_LR_SCALER, True),
            ("rf",   MODEL_V1_RF_PATH,   MODEL_V1_RF_FEATURES,   None,               False),
            ("lgbm", MODEL_V1_LGBM_PATH, MODEL_V1_LGBM_FEATURES, None,               False),
            ("mlp",  MODEL_V1_MLP_PATH,  MODEL_V1_MLP_FEATURES,  MODEL_V1_MLP_SCALER, True),
        ]
        eval_ensemble = joblib.load(MODEL_V1_ENSEMBLE_PATH)
        prod_keys     = {m_key for m_key, *_ in loaded}

        log.info("Fitting calibrators on eval base model predictions (last 20%% = unbiased holdout)...")
        calibrators = {}
        print("\nCalibration (eval models, unbiased last-20%% predictions):")
        for m_key, m_path, f_path, s_path, is_lr in eval_specs:
            if m_key not in prod_keys:
                continue
            if not m_path.exists() or not f_path.exists():
                # No out-of-sample predictions to calibrate on: leave the model
                # out of the prod ensemble. It used to get an unfitted
                # IsotonicRegression, which raised NotFittedError on every
                # prediction.
                log.warning("Eval model not found for %s -- left out of the prod ensemble", m_key)
                continue
            eval_artifact   = joblib.load(m_path)
            eval_feat_names = joblib.load(f_path)
            eval_scaler     = joblib.load(s_path) if s_path and s_path.exists() else None
            raw = _raw_proba(eval_artifact, eval_feat_names, eval_scaler, is_lr, X_cal)
            ir  = _isotonic()
            ir.fit(*_mirror(raw, y_cal))
            calibrators[m_key] = ir
            acc = ((raw >= 0.5).astype(int) == y_cal).mean()
            print(f"  {m_key:<8s}  {acc:.2%}")

        model_keys   = [k for k in eval_ensemble["weights"] if k in calibrators]
        w_total      = sum(eval_ensemble["weights"][k] for k in model_keys)
        if not model_keys or w_total <= 0:
            log.error("No calibrated model left for the prod ensemble.")
            sys.exit(1)
        best_weights = {k: eval_ensemble["weights"][k] / w_total for k in model_keys}

        print(f"\nProd ensemble weights (from eval ensemble):")
        for k, w in best_weights.items():
            print(f"  {k:<8s}  {w:.4f}")
        hold_acc = eval_ensemble["test_accuracy"]
        print(f"Reference eval accuracy: {hold_acc:.2%}")

    else:
        # Fit isotonic calibrators on calibration holdout (inside training window)
        log.info("Fitting isotonic calibrators (%d samples)...", len(y_cal))
        calibrators = {}
        print("\nBase model calibration accuracy:")
        for m_key, artifact, feat_names, scaler, is_lr in loaded:
            raw = _raw_proba(artifact, feat_names, scaler, is_lr, X_cal)
            ir  = _isotonic()
            ir.fit(*_mirror(raw, y_cal))
            calibrators[m_key] = ir
            acc = ((raw >= 0.5).astype(int) == y_cal).mean()
            print(f"  {m_key:<8s}  {acc:.2%}")

        model_keys    = []
        first_probas  = []
        hold_probas   = []
        print(f"\nBase model hold-out accuracy ({hold_dates.min().date()} to {hold_dates.max().date()}, calibrated):")
        for m_key, artifact, feat_names, scaler, is_lr in loaded:
            cal_first = calibrators[m_key].predict(_raw_proba(artifact, feat_names, scaler, is_lr, X_first))
            cal_hold  = calibrators[m_key].predict(_raw_proba(artifact, feat_names, scaler, is_lr, X_hold))
            acc = ((cal_hold >= 0.5).astype(int) == y_hold).mean()
            print(f"  {m_key:<8s}  {acc:.2%}")
            model_keys.append(m_key)
            first_probas.append(cal_first)
            hold_probas.append(cal_hold)

        # Plain mean of the calibrated models, no temperature (issue #73). Optuna
        # weights and a temperature fit on the first half of the test split were
        # in-sample there: over 9 seeds x 7 forecast origins (hold-outs from
        # 2024-08 to 2026-11) the plain mean had lower hold-out log-loss at 6 of
        # 7 origins (-0.0042 on average), and it removed the over-confidence at
        # the top (85%+ said 90% and won 82%; now 88% / 91%). The weights also
        # swung between retrains (MLP 84% -> 24%). Both halves of the test split
        # are now out of sample for the ensemble; the hold-out is still reported
        # separately to stay comparable with earlier figures.
        from sklearn.metrics import log_loss
        best_weights = {k: 1.0 / len(model_keys) for k in model_keys}
        temperature  = 1.0

        for label, probas, y_part in [("first half of test", first_probas, y_first),
                                      ("hold-out",           hold_probas,  y_hold)]:
            p = np.clip(np.mean(probas, axis=0), 1e-6, 1 - 1e-6)
            print(f"Ensemble {label}: accuracy {((p >= 0.5).astype(int) == y_part).mean():.2%}, "
                  f"log-loss {log_loss(y_part, p):.4f}")
        hold_acc = ((np.mean(hold_probas, axis=0) >= 0.5).astype(int) == y_hold).mean()

    if prod:
        temperature = float(eval_ensemble.get("temperature", 1.0))
        print(f"Temperature (from eval ensemble): {temperature:.3f}")

    hold_label = f"{hold_dates.min().date()} to {hold_dates.max().date()}" if y_hold is not None else "n/a"
    print(f"\nEnsemble hold-out accuracy ({hold_label}): {hold_acc:.2%}")
    if not prod:
        print("Weights:")
        for k, w in best_weights.items():
            print(f"  {k:<8s}  {w:.4f}")

    joblib.dump({
        "mode":          "calibrated_soft_vote",
        "weights":       best_weights,
        "calibrators":   calibrators,
        "temperature":   temperature,
        "model_keys":    model_keys,
        "test_accuracy": hold_acc,
    }, ensemble_save_path)
    log.info("Saved ensemble.joblib")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global TUNE_METRIC
    parser = argparse.ArgumentParser(description="Train all v1 models and calibrated ensemble.")
    parser.add_argument(
        "--model",
        choices=_ALL_MODELS,
        default=None,
        help="Train a single model (default: all)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter search before training (slow).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Optuna trials per model (default: 50; use 100 for production tuning).",
    )
    parser.add_argument(
        "--tune-metric",
        choices=("logloss", "accuracy"),
        default=TUNE_METRIC,
        help="CV objective for --tune (default: logloss; accuracy was the objective until 2026-11).",
    )
    parser.add_argument(
        "--min-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Earliest fight date to include in training (default: all rows in CSV).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Sample weight decay: weight=exp(alpha*(year-max_year)). "
             "Overrides config.SAMPLE_WEIGHT_ALPHA. 0.0=uniform, 0.3=moderate, 0.5=strong.",
    )
    parser.add_argument(
        "--prod",
        action="store_true",
        help="Train production models on 100%% of data, saved to models_v1_prod/. "
             "Use the evaluation models (models_v1/) for backtesting and hyperparameter tuning.",
    )
    args = parser.parse_args()

    if args.alpha is not None:
        import config as _cfg
        _cfg.SAMPLE_WEIGHT_ALPHA = args.alpha
        log.info("Sample weight alpha set to %.3f", args.alpha)

    TUNE_METRIC = args.tune_metric

    df = load_data(min_date=args.min_date)
    # Record how the CSV's rates were shrunk in the tier being trained; a
    # single-model retrain must match what the tier already holds.
    stamp_models_dir(MODELS_V1_PROD_DIR if args.prod else MODELS_V1_DIR,
                     read_settings(csv_settings_path(CSV_V1_WITH_ELO)),
                     partial=args.model is not None)
    targets = [args.model] if args.model else [m for m in _ALL_MODELS if m != "stacking"]

    for target in targets:
        if target == "xgb":
            train_xgb(df, tune=args.tune, n_trials=args.trials, prod=args.prod)
        elif target == "lr":
            train_lr(df, tune=args.tune, n_trials=args.trials, prod=args.prod)
        elif target == "rf":
            train_rf(df, tune=args.tune, n_trials=args.trials, prod=args.prod)
        elif target == "lgbm":
            train_lgbm(df, tune=args.tune, n_trials=args.trials, prod=args.prod)
        elif target == "mlp":
            train_mlp(df, tune=args.tune, n_trials=args.trials, prod=args.prod)
        elif target == "ensemble":
            train_ensemble(df, prod=args.prod)
        elif target == "stacking":
            train_stacking(df)


if __name__ == "__main__":
    main()
