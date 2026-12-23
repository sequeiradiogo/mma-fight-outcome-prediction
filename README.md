# UFC Fight Predictor

A machine-learning system that predicts UFC fight outcomes with **66.8% accuracy** on 2025-2026 fights (847 fights; 65.2% on the 359 most recent, which no part of training has seen). Predictions are generated weekly via GitHub Actions and published to [`predictions/`](./predictions/).

---

## Results

**Backtest** (`python scripts/backtest_v1.py --from-year 2025`, ensemble, 2026-12-09 retrain):

| Period | Fights | Accuracy |
|--------|--------|----------|
| 2025 | 431 | 67.5% |
| 2026 | 416 | 66.1% |
| **Total** | **847** | **66.8%** |
| Hold-out (Mar - Dec 2026, untouched by any fit) | 359 | 65.2% |

On the 338 hold-out fights with odds, the model gets 65.7% and the bookmaker favorite 70.1%: the model doesn't beat the favorite yet. Live results for every event are in [`predictions/SUMMARY.md`](./predictions/SUMMARY.md).

---

## How it works

```
UFCStats.com  -->  UFCStats DB (raw per-fight stats)
                       |
              CSV enrichment pipeline  <--  ESPN (pre-UFC records), UFC rankings
              (ELO, form, EWMA, opponent-adjusted stats, pre-UFC career)
                       |
               mdabbert DB (career averages + pre-computed features)
                       |
              v1 Feature CSV (76 win-model features, mostly Red - Blue)
                       |
    XGBoost / LR / RF / LightGBM / MLP  -->  Ensemble (66.8%)
                       |
                  Predictions
```

The ensemble is the plain mean of five calibrated base models. Fitted weights and a final temperature were dropped in 2026-11 (issue #73): fit on the test split's first half, they did worse out of sample than the plain mean. All features are pre-fight snapshots. Predictions are corner-symmetric: swapping Red and Blue gives exactly the complementary probability. `scripts/check_live_parity.py` checks that live inference builds the same features as training.

---

## Setup

**Clone and install:**
```bash
git clone https://github.com/sequeiradiogo/mma-fight-outcome-prediction.git
cd mma-fight-outcome-prediction
pip install -r requirements.txt
```

**Data (databases, rankings history, source CSVs, trained models) is versioned with [DVC](https://dvc.org) in a private Cloudflare R2 bucket** -- see [Data storage](#data-storage). With access to the bucket:
```bash
pip install "dvc[s3]==3.67.1"
dvc remote modify --local r2 access_key_id     "<R2 access key id>"
dvc remote modify --local r2 secret_access_key "<R2 secret access key>"
dvc pull db/ufc_ufcstats.db db/ufc_v2.db raw_data/rankings_history.csv raw_data/espn_dwcs_fights.csv raw_data/espn_fighter_map.csv raw_data/espn_career_fights.csv raw_data/espn_opponent_bouts.csv models_v1_prod
```
Without it, the UFCStats DB can be rebuilt from scratch with `scripts/scrape_history.py` (overnight) and the rest of the pipeline below.

---

## Making a prediction

```bash
# Default: ensemble model
python predict.py "Islam Makhachev" "Charles Oliveira"

# Specific model
python predict.py "Jon Jones" "Stipe Miocic" --model xgb

# With division and title context
python predict.py "Jones" "Miocic" --model ensemble --division "heavyweight" --title
```

**Example output:**
```
Islam Makhachev  (Red)  vs  Charles Oliveira  (Blue)
------------------------------------------------------------
ELO:   Islam Makhachev 1624  |  Charles Oliveira 1598

Predicted winner: Islam Makhachev  (68.4% confidence)

  Islam Makhachev (Red)     ||||||||||||||||.... 68.4%
  Charles Oliveira (Blue)   |||||||............. 31.6%

Finish: Decision (54%) / Submission (27%) / KO-TKO (19%)
Model: Ensemble (Soft Vote)
```

---

## Predicting an upcoming event

Scrapes the next UFC event from UFCStats and generates predictions for every non-debut fight:
```bash
python scripts/predict_event.py
python scripts/predict_event.py --model ensemble
```

Output: a Markdown table + interactive HTML dashboard saved to `predictions/<event-slug>/`.

---

## REST API

```bash
uvicorn api:app --reload
```

Endpoints: `POST /predict`, `GET /fighters?q=`, `GET /` (health check). Full schema at `/docs` (Swagger UI) once the server is running.

---

## Keeping data current

After each UFC event, sync the database and retrain:
```bash
# 1. Scrape new fights into the UFCStats DB, then backfill round stats / reversals and rebuild rolling stats
python scripts/refresh_data.py --auto
python scripts/backfill_rounds.py
python scripts/backfill_reversals.py
python -c "from db.rolling import main; from config import DB_UFCSTATS_PATH; main(db_path=DB_UFCSTATS_PATH)"
python scripts/check_db_health.py

# 2. Get the latest rankings history (gitignored, versioned with DVC) and refresh the pre-UFC records from ESPN
dvc pull raw_data/rankings_history.csv
python scripts/scrape_espn.py
python scripts/scrape_espn_careers.py
python scripts/scrape_espn_careers.py --opponents

# 3. Enrich the v1 CSV (in this order)
python scripts/add_defensive_stats_to_csv.py
python scripts/add_rankings_to_csv.py
python scripts/rebuild_career_stats.py
python scripts/add_computed_features_to_csv.py

# 4. Rebuild the mdabbert DB and v1 feature dataset
python db/ingest_mdabbert.py
python ml/ML_data_preparation_v1.py

# 5. Retrain v1 models (eval tier, then production tier) and the finish-type model
python ml/train_v1_models.py
python ml/train_v1_models.py --prod
python ml/finish_type_model.py
python ml/finish_type_model.py --prod

# 6. Check before committing
python scripts/backtest_v1.py --from-year 2025
python scripts/check_live_parity.py --events 6
```

Or, after step 1-2, run steps 3-6 as the DVC pipeline (`dvc.yaml`): `dvc repro` reruns only the stages whose code, data or `config.py` constants changed, records every input and output hash in `dvc.lock`, and writes the backtest / validation / parity metrics to `metrics/` (`dvc metrics show`, `dvc metrics diff`). The automated GitHub Actions workflow does all of it on the 1st of each month.

---

## Automation

GitHub Actions workflows keep the system running without manual intervention:

| Workflow | Schedule | What it does |
|----------|----------|--------------|
| `weekly-predictions.yml` | Every Friday | Refreshes UFC.com rankings, checks DB health, predicts the upcoming card, commits to `predictions/` |
| `monday-results.yml` | Every Monday | Scores the weekend's predictions against results and closing odds (incl. the bookmaker-favorite baseline), updates accuracy and P/L |
| `monthly-refresh.yml` | 1st of month | Scrapes new fights, then runs the DVC pipeline (`dvc repro`: enrichment, features, retraining eval + prod, backtest, out-of-sample validation and live-feature parity gates) and pushes the data and models to R2 |
| `tests.yml` | Every PR + push to `main` | Runs the test suite (`pytest tests/ -v`) |

---

## Project structure

```
mma-fight-outcome-prediction/
├── predict.py                    -- Prediction CLI (start here)
├── api.py                        -- FastAPI REST wrapper
├── config.py                     -- All paths and constants
│
├── scripts/
│   ├── predict_event.py          -- Predict a full upcoming event card
│   ├── score_event.py            -- Score predictions against actual results + odds
│   ├── build_feed.py             -- Build predictions/feed.json (public feed for match-analyzer)
│   ├── refresh_data.py           -- Scrape new fights into the UFCStats DB
│   ├── backfill_rounds.py / backfill_reversals.py  -- Per-round stats and reversals of new fights
│   ├── scrape_espn.py / scrape_espn_careers.py     -- Pre-UFC records (DWCS, regional) from ESPN
│   ├── backtest_v1.py            -- Out-of-sample accuracy evaluation
│   ├── check_db_health.py        -- Fail loudly on a DB that would corrupt live predictions
│   ├── check_live_parity.py      -- Compare live-inference features with training rows
│   ├── validate_prod_retrain.py  -- Out-of-sample gate for the production retrain
│   ├── add_defensive_stats_to_csv.py
│   ├── add_rankings_to_csv.py
│   ├── rebuild_career_stats.py   -- Pre-fight career stats (same code path as inference)
│   └── add_computed_features_to_csv.py
│
├── ml/
│   ├── train_v1_models.py        -- Train all v1 models (XGB/LR/RF/LightGBM/MLP/ensemble)
│   ├── finish_type_model.py      -- Decision / KO-TKO / Submission classifier
│   ├── ML_data_preparation_v1.py -- Build v1 feature CSV from mdabbert DB
│   ├── ELO_calculator.py         -- ELO + Glicko-2 rating engine
│   ├── calibration.py            -- Corner-symmetric probabilities, ensemble temperature
│   ├── opp_adjusted_defense.py   -- Opponent-adjusted striking defence
│   ├── adj_performance.py        -- Opponent-adjusted share of strikes landed
│   ├── pre_ufc.py                -- Pre-UFC career features and MMA-wide ELO
│   ├── shrinkage.py              -- Pulls small-sample rates toward the division average
│   └── pytorch_mlp.py            -- PyTorch MLP
│
├── db/
│   ├── ingest_mdabbert.py        -- Rebuild mdabbert DB from enriched CSV
│   └── rolling.py                -- Compute rolling stats (leakage-safe shift)
│
├── scrapers/
│   ├── ufcstats.py               -- Fight results + stats from ufcstats.com
│   ├── espn.py                   -- Pre-UFC bouts from ESPN
│   ├── ufc_rankings_web.py       -- Weekly UFC.com rankings snapshot
│   └── bestfightodds.py          -- Closing moneyline odds
│
├── dvc.yaml / dvc.lock           -- The monthly pipeline's stages and the hashes of every input/output
├── metrics/                      -- Backtest, prod-validation and parity metrics of the last refresh
├── models_v1/                    -- v1 eval-tier model artifacts (versioned with DVC)
├── models_v1_prod/               -- Production models (100% training data; versioned with DVC)
├── predictions/                  -- Weekly prediction outputs (MD + HTML)
├── raw_data/ufc-master.csv       -- Source CSV (versioned with DVC)
│
├── analytics/                    -- One-off studies (home advantage, moving up in weight)
├── docs/                         -- architecture.md (reference) and decisions.md (experiments, why)
└── tests/                        -- Unit + integration tests
```

---

## Models

| Model | 2025+ Accuracy | Notes |
|-------|---------------|-------|
| XGBoost | 66.6% | Default params; tuning consistently hurts |
| Logistic Regression | 65.9% | Platt-calibrated |
| Random Forest | 66.1% | |
| LightGBM | 67.3% | |
| MLP | 65.5% | PyTorch |
| **Ensemble** | **66.8%** | Calibrated soft-vote (plain mean of the five models) |

Eval-tier models (`models_v1/`), 847 fights, 2026-12-09 retrain. On a single backtest run the individual models land within about two points of each other, so no one of them is clearly better. The ensemble is used for predictions because it gives better-calibrated probabilities (lower hold-out log-loss), not higher accuracy. Live predictions load the production tier (`models_v1_prod/`), which is trained on 100% of the data and borrows the eval ensemble's weights and temperature (equal and 1.0 since 2026-11).

Training data: post-2018 fights only (adversarial validation confirmed distribution shift pre-2018). Evaluated with `--from-year 2025` because the chronological 80/20 split falls in late April 2025, so 2024 and earlier are training data and Jan-Apr 2025 is used for calibration.

---

## Data

As of the 2026-12-09 refresh:

- 2,350 fighters, 7,594 fights in `ufc-master.csv` (2010 - Dec 2026). The UFCStats DB has 9,029 fights back to 1994
- 3,590 fights in the model dataset (2018+, debuts excluded; includes the 20% test split)
- 76 features per matchup for the win models. The finish-type model uses its own set of 50

The pipeline is fully reproducible -- rebuild the DB from scratch with `scripts/scrape_history.py` (takes 8-10 hours) or, with access to the bucket, `dvc pull`.

### Credits

- **[mdabbert](https://www.kaggle.com/mdabbert)** -- the career-aggregate UFC dataset (`ufc-master.csv`) that powers the v1 prediction pipeline. The feature engineering and enrichment pipeline in this repo builds directly on top of his dataset.
- **[martj42](https://www.kaggle.com/datasets/martj42/ufc-rankings)** -- the UFC rankings dataset used to enrich fights with pre-fight weightclass rankings.
- **[UFCStats.com](http://www.ufcstats.com/)** -- primary source for per-fight statistics, scraped to build the UFCStats DB.
- **ESPN** -- fighters' bouts outside the UFC (DWCS and regional promotions), used for the pre-UFC features.
- **[BestFightOdds](https://www.bestfightodds.com/)** -- closing odds, used to compare the model with the bookmaker favorite (not a model feature).

---

## Data storage

Trained model artifacts (`.joblib`, up to ~27MB each), the SQLite databases, the rankings history, the source CSVs (`ufc-master.csv` and the ESPN `espn_*.csv` files, since 2026-12) and the raw ESPN response cache are not committed to git -- binary artifacts don't diff and the CSVs change every month, so committing a new copy on every refresh would bloat the repo's history indefinitely. They are versioned with DVC: git tracks a small `.dvc` file per artifact, and the content lives in a private Cloudflare R2 bucket, so `git checkout <commit> && dvc pull` restores exactly the data a given commit used. The code and the predictions stay public. `monthly-refresh.yml` pushes each retrain's artifacts to R2 and commits `dvc.lock` (the pipeline's record of every input and output hash) and the scraped sources' `.dvc` files.

## License

MIT -- see [LICENSE](./LICENSE).
