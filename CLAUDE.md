# CLAUDE.md

Guidance for Claude Code in this repository. Kept short on purpose: it is loaded in every session. Read the detail when the task needs it:

- [`docs/architecture.md`](docs/architecture.md) -- pipeline, GitHub Actions, DB schemas, every feature, odds scraping, config, full command list
- [`docs/decisions.md`](docs/decisions.md) -- experiments, what was adopted or rejected and why, the history behind each rule below. **Read it before proposing a model, feature, calibration or tuning change**: it may already have been tested
- Current accuracy: `metrics/*.json` (backtest), `predictions/SUMMARY.md` (live, vs the bookmaker favorite). Don't write accuracy figures in this file; they go stale

## What this is

Predicts UFC fights. One active pipeline ("v1"):

UFCStats scrape -> `db/ufc_ufcstats.db` (raw per-fight stats) -> `raw_data/ufc-master.csv` enrichment -> `db/ufc_v2.db` (career averages + features) -> `ml/ufc_ml_data_v1.csv` -> models -> predictions

- `models_v1/` = eval tier (80/20 split; backtests only). `models_v1_prod/` = trained on 100% of the data; **what live predictions load**. An eval-only retrain doesn't change predictions
- The model used is the ensemble: plain mean of 5 calibrated models (XGB, LR, RF, LightGBM, MLP)
- Live predictions recompute every feature from the UFCStats DB (`predict.py`; `api.py` wraps it)
- Actions: `weekly-predictions.yml` (Fri), `monday-results.yml` (scoring), `monthly-refresh.yml` (1st: scrape, `dvc repro`, retrain), `tests.yml` (PRs). Scheduled runs can be hours late; if two overlap, the second `git push` fails although its job worked, so read the log
- Data and models are versioned with DVC in a private R2 bucket, not in git

## Main commands

```bash
python -m pytest tests/ -v                                   # tests needing a DB/model skip if it is absent
python predict.py "Islam Makhachev" "Charles Oliveira" --model ensemble
python scripts/predict_event.py --model ensemble             # this weekend's card -> predictions/
python scripts/score_event.py                                # score the latest event (--summary-only rebuilds SUMMARY.md)
python scripts/backtest_v1.py --from-year 2025               # honest backtest (2024 and earlier are training data)

dvc pull                                                     # data + models of the current commit
dvc status                                                   # which stages / files changed
dvc repro                                                    # enrich -> features -> train -> evaluate -> validate -> parity
dvc metrics diff HEAD~1

python scripts/check_db_health.py                            # DB fit for predictions?
python scripts/check_live_parity.py --events 6               # live features == training features?
```

## Rules that fail silently

Breaking these raises no error, it just makes the model or the results wrong. Detail: `docs/decisions.md`, "Rules in detail".

**Leakage**
- Every feature uses only fights *before* the one predicted (`shift(1)` in `db/rolling.py`; ratings taken before the fight is processed)
- Never bring back the Kaggle career stats: they include the fight being predicted. `scripts/rebuild_career_stats.py` overwrites them, `tests/test_leakage.py` checks it. Check any imported dataset the same way
- ESPN's `record` / `displayRecord` is today's record, not the pre-fight one: never a feature
- Past events are predicted with `as_of=<event date>`

**Training and live inference must build the same features**
- A `<stat>_diff` missing from the live stats silently becomes 0. After any feature or pipeline change run `scripts/check_live_parity.py`. Best pattern: build the training column with the live function itself (`before_date=`)
- `raw_data/ufc-master.csv` is the source of truth. Features are computed by the enrichment scripts; `ML_data_preparation_v1.py` only takes red - blue differences
- After changing `ml/ELO_calculator.py`, re-run the pipeline and retrain: training ELO is frozen in the CSV, live ELO is not
- Match fighters between sources by id (date + both fighters), never by name alone: names differ and aren't unique
- Keep the ML pins in `requirements.txt` equal to the versions the models were trained with; `InconsistentVersionWarning` is a real bug signal

**Corners**
- Red/Blue come from the fight detail page, not the event listing (which puts the winner first)
- Predictions must not depend on who is Red: every feature must negate when the corners swap, calibrators are fit on mirrored data, base models go through `ml/calibration.symmetric_proba()`
- Symmetry augmentation applies to the training split only

**Data**
- `fight_stats.total_fight_time` is cumulative time *before* the fight. Never sum it; one fight's duration is `match_time_sec + (finish_round - 1) * 300`
- Some numeric columns are stored as TEXT (`kd`, `ctrl`): use `CAST(col AS REAL)`
- `refresh_data.py` only inserts raw rows: `backfill_rounds.py`, `backfill_reversals.py` and `rolling.py` must run after it
- `ufc_v2.db` is updated monthly, not per event
- A local DB can differ from CI's: check with `dvc status` before trusting a local repro
- `rankings_history.csv` can't be rebuilt (the site only shows today's rankings)
- BestFightOdds events are matched by date and fighters, never by title; skip the Polymarket/Kalshi columns

**DVC**
- `dvc push` before `git push`, or later `dvc pull`s break
- A new script in the pipeline goes in its stage's `deps` in `dvc.yaml`, a new `config.py` constant in its `params` (literal values only)

**Models**
- Don't use `--tune` for routine retraining: it was worse than the defaults in `config.py`
- Don't re-fit ensemble weights or a temperature without data no other fit has seen
- Judge a change on log-loss over several seeds and forecast origins, not on one run's accuracy; the baseline that matters is the bookmaker favorite, not "always Red"
- Every model trains on `[:eval_fit_end]`, calibrates on `[eval_fit_end:split]`, is tested on `[split:]`

**Public contract**: `predictions/feed.json` is read by the match-analyzer app. Adding fields is fine; removing or renaming one needs a `SCHEMA` bump there too

## Code conventions

- Paths, constants and hyperparameters come from `config.py`; never hardcode them
- Python source is ASCII only (`->`, `--`, `-`, `#`): the Windows cp1252 console rejects Unicode symbols
- Prediction folders are `predictions/<date>-<name>/`; don't rename them

## Before committing

Files that must never be committed:

- `**/__pycache__/` and `*.pyc` -- Python bytecode
- `db/ufc_ufcstats.db` -- UFCStats SQLite DB (versioned with DVC: `dvc pull`; or regenerate with `scripts/scrape_history.py`)
- `db/ufc_v2.db` -- mdabbert SQLite DB (versioned with DVC: `dvc pull`)
- `db/*_backup_*.db` -- rolling.py backup files
- `logs/` -- runtime logs
- `ml/*.csv` -- intermediate ML datasets
- `raw_data/*.db` -- raw database files
- `models_v1/`, `models_v1_prod/` -- trained model artifacts (versioned with DVC)
- `raw_data/espn_cache/`, `raw_data/espn_cache.tar.gz`, `.dvc/config.local` (R2 credentials)

Files that ARE tracked:

- `predictions/*.md` -- event prediction files
- `dvc.yaml`, `dvc.lock` (hashes of every pipeline input/output, incl. `raw_data/ufc-master.csv` -- the source of truth for the v1 pipeline, 264 columns including all pre-computed features, versioned with DVC since 2026-12 -- `db/ufc_v2.db` and both model dirs) and `metrics/*.json`
- the `.dvc` pointer files of the scraped sources: `db/ufc_ufcstats.db.dvc`, `raw_data/rankings_history.csv.dvc`, `raw_data/espn_*.csv.dvc` (and `raw_data/espn_cache.tar.gz.dvc`)

If any excluded files were previously committed, untrack them with `git rm --cached <file>` (without deleting the local copy), then verify `.gitignore` covers them before staging the commit.
