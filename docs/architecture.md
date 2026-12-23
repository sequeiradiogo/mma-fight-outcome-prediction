# Architecture

Reference detail, moved out of `CLAUDE.md` (2026-12) so it is only read when needed. The rules that must not be broken are in [`CLAUDE.md`](../CLAUDE.md); why things are the way they are, and what was tested, is in [`decisions.md`](decisions.md). Current accuracy figures: `metrics/`, `predictions/SUMMARY.md` and the README.

## Pipeline overview

The v1 pipeline (mdabbert career-average DB) is the active, only prediction pipeline. An earlier v2 pipeline (UFCStats rolling-stats DB, its own model set under `models/`) was reference-only and has been removed.

UFCStats scrape -> UFCStats DB (raw) -> ufc-master.csv enrichment -> mdabbert DB (career averages + pre-computed features) -> v1 feature CSV -> v1 models -> Predictions

The CSV enrichment step runs four scripts in order:
1. `scripts/add_defensive_stats_to_csv.py` -- adds `sapm`, `str_def`, `td_def` from UFCStats DB
2. `scripts/add_rankings_to_csv.py` -- adds `R/B_match_weightclass_rank` from `rankings_history.csv`
3. `scripts/rebuild_career_stats.py` -- overwrites the career-stat columns (`wins`, `losses`, streaks, `win_by_*`, `total_rounds_fought`, `total_title_bouts`, `avg_SIG_STR_pct`, `avg_TD_pct`, `avg_SIG_STR_landed`, `avg_TD_landed`, `avg_SUB_ATT`, `age`), the trajectory slopes, recent form, KO/sub/dec win rates and height/reach/stance with the live-inference functions (`predict.compute_live_career_stats` / `compute_recent_form` / `compute_finish_rates_single`, `before_date=<fight date>`) -- pre-fight only, identical to inference by construction. The Kaggle-sourced values leaked the current fight (see "Rules in detail" in decisions.md)
4. `scripts/add_computed_features_to_csv.py` -- adds ELO, Glicko-2, SOS, inactivity, KO vulnerability, EWMA / round-1 / opponent-adjusted stats, pre-UFC career / MMA-wide rating (`ml/pre_ufc.py`, from the `raw_data/espn_*.csv` files), style matchup, stance features, division one-hots. It no longer computes slopes / recent form / finish rates: it read `ufc_v2.db`, which is rebuilt from this CSV only *after* it runs, so those lagged one pipeline run

After enrichment, `db/ingest_mdabbert.py` ingests everything into `ufc_v2.db`. `ML_data_preparation_v1.py` then reads the DB and builds the feature CSV as a pure diff-builder (no computation -- all features are pre-stored in the CSV/DB).

## Automation (GitHub Actions)

Four workflows in `.github/workflows/` automate the weekly/monthly cycle plus PR checks:

| Workflow | Schedule | What it does |
|----------|----------|---------------|
| `weekly-predictions.yml` | Fridays 12:00 UTC | `dvc pull`s both DBs, `raw_data/rankings_history.csv`, the four `raw_data/espn_*.csv` files (pre-UFC features; `predict_event.py` exits 1 without them) and `models_v1_prod/` from R2, refreshes today's live rankings snapshot via `scrapers/ufc_rankings_web.py` (`continue-on-error`, so a ufc.com markup change degrades to the existing stale CSV instead of blocking the run) and, if it succeeded, `dvc add` + `dvc push`es the CSV (plus the transition mirror to the release), runs `scripts/check_db_health.py` (fails the run on a broken DB instead of predicting from garbage), then `scripts/predict_event.py --model ensemble --skip-existing` (only an event between the run day and the coming Sunday; a weekend without an event publishes nothing), commits new `predictions/*.md` and `raw_data/rankings_history.csv.dvc` |
| `monday-results.yml` | Mondays 12:00 UTC | Runs `scripts/score_event.py --min-confidence 0.55` to score the weekend's event against actual results + BFO odds (incl. the bookmaker-favorite baseline), regenerates `predictions/SUMMARY.md`, commits the updated markdown |
| `monthly-refresh.yml` | 1st of month, 06:00 UTC | Full refresh: `scripts/refresh_data.py --auto` -> `scripts/backfill_rounds.py` + `scripts/backfill_reversals.py` (new fights only) -> full `db/rolling.py` rebuild -> `scripts/check_db_health.py` -> ESPN pre-UFC refresh (`scrape_espn.py` + `scrape_espn_careers.py` + `--opponents`, incremental, `continue-on-error`) -> `dvc add` of the scraped sources (UFCStats DB, `rankings_history.csv`, the four `raw_data/espn_*.csv`) -> `dvc repro` of `dvc.yaml` (since 2026-12, issue #70 phase 3; see "Pipeline" below): `enrich` (four CSV enrichment scripts + `db/ingest_mdabbert.py`) -> `features` (`ml/ML_data_preparation_v1.py`) -> `train` (`ml/train_v1_models.py` + `--prod`, `ml/finish_type_model.py` + `--prod`) -> `evaluate` (`scripts/backtest_v1.py --metrics`) -> `validate` (`scripts/validate_prod_retrain.py`, gate: a trial retrain on data up to 3 months ago, scored on the held-out fights against the closing line, must not be clearly broken; it also shadow-scores the V2 prod design and appends new fights to `analytics/reports/prod_v2_shadow.csv`, issue #76) -> `parity` (`scripts/check_live_parity.py`, gate) -- a failed gate stops `dvc repro`, so nothing is uploaded or committed; the metrics diff vs the previous refresh goes to the job summary. Then `dvc push`es the sources and the stage outputs to R2 and commits `dvc.lock`, `metrics/`, the sources' `.dvc` files and the shadow CSV (see "Data storage"). During the transition it still mirrors everything to the old public releases (`data-artifacts-latest` + a dated `data-YYYY-MM-DD`) |
| `tests.yml` | Every PR + push to `main` | Runs `python -m pytest tests/ -v` with no DB/model artifacts downloaded -- `test_inference.py`'s and `test_api.py`'s test classes `pytest.mark.skipif()` when `DB_PATH`/`DB_V1_PATH`/`MODELS_V1_DIR`/`MODELS_V1_PROD_DIR` don't exist, so CI always exercises the artifact-free unit tests in `test_refresh.py` plus whatever else can run, with no release-asset downloads or secrets needed (works on fork PRs) |

The three scheduled workflows also support `workflow_dispatch` for manual runs. **Scheduled GitHub Actions runs can be delayed by minutes to hours** (a shared-runner queueing behavior, not a repo bug) -- if a manual run and a delayed scheduled run overlap, whichever pushes second will fail with a non-fast-forward git error even though the underlying job succeeded; check the job output, not just the workflow conclusion, before assuming something didn't run.

**Data storage -- private Cloudflare R2 bucket + DVC (issue #70, since 2026-11-25)**: the data CI and predictions need -- `db/ufc_ufcstats.db`, `db/ufc_v2.db`, `raw_data/rankings_history.csv`, `models_v1/`, `models_v1_prod/`, and since 2026-12 (phase 2) `raw_data/ufc-master.csv` and the four `raw_data/espn_*.csv` files -- is gitignored and versioned with DVC: git tracks a small `.dvc` file per scraped source (hash + size) and, for everything the pipeline derives from them (`ufc-master.csv`, `ufc_v2.db`, the feature CSV, both model dirs), their hashes in `dvc.lock` (since phase 3); the content lives in the private R2 bucket `ufc-predictor-data` (remote `r2` in `.dvc/config`, region `auto`). `git checkout <commit> && dvc pull` restores exactly the data that commit used -- this replaces the dated snapshot releases. Storage is content-addressed, so an unchanged file (or a joblib identical in both model tiers) is stored and uploaded once. Credentials: locally in `.dvc/config.local` (gitignored by DVC's own `.dvc/.gitignore`; set with `dvc remote modify --local r2 access_key_id ...`, never in `.dvc/config`); in CI the job-level env `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` from the repo secrets `R2_ACCESS_KEY_ID`/`R2_SECRET_ACCESS_KEY` (a token scoped to that bucket, Object Read & Write). `tests.yml` needs no data, so fork PRs (no secrets) still work. **Push order**: always `dvc push` before `git push` -- a commit whose `.dvc` file points at data the bucket doesn't have breaks every later `dvc pull`; both workflows push the data first. `dvc` is pinned (`3.67.1`) in both workflows, not in `requirements.txt` (tests don't need it).

**Pipeline (`dvc.yaml`, issue #70 phase 3, since 2026-12)**: the monthly chain after the scrape is six stages -- `enrich`, `features`, `train`, `evaluate`, `validate`, `parity` -- each with its code files, data inputs and the `config.py` constants it uses as `params` (DVC reads literal top-level constants of a `.py` file; a tuple or a comprehension can't be read, which is why `MLP_PARAMS.hidden_sizes` is a list -- `tests/test_pipeline.py` checks it). `dvc repro` reruns only what changed, so a change to `SHRINK_K` reruns `features` onwards, not the enrichment; `dvc exp run -S config.py:SHRINK_K=12` tries one without touching the tracked data. The scrape itself (`refresh_data.py`, backfills, `rolling.py`, the ESPN scrape, the weekly rankings scrape) is not a stage: web data can't be reproduced, so its results are versioned as sources with `.dvc` files. `raw_data/ufc-master.csv` and `db/ufc_v2.db` are `persist` outputs of `enrich`: `refresh_data.py` appends the new fights' rows to the CSV before the pipeline runs and the enrichment rewrites it in place ("CSV is the source of truth"), so DVC must not delete them before the stage. Metrics (git-tracked JSON in `metrics/`): `backtest.json` (eval tier from 2025, test window, hold-out, and the hold-out fights with odds vs the de-vigged closing line), `prod_validation.json` (the #67 gate's report; it was written into `models_v1_prod/` until 2026-12), `parity.json`. A new script or module in the chain must be added to its stage's `deps`, and a new `config.py` constant to its `params`, or `dvc repro` won't know it changed. The first `dvc.lock` (2026-12-09) recorded the 2026-12-01 refresh's data without re-running it (`dvc commit`), only the three check stages ran. `rankings_history.csv` is the one file that can't be rebuilt (the scraper only sees today's rankings; `predict.py`'s `_get_current_rank()` silently falls back to unranked (16) without it). Cloudflare has no hard spending cap for R2, only email budget alerts; egress is free, so the realistic cost risk is a bug uploading in a loop.

**Raw ESPN response cache in R2**: `raw_data/espn_cache/` (~105k JSON files, ~380 MB) is versioned as one deterministic archive, `raw_data/espn_cache.tar.gz` (~30 MB): `tar --sort=name --mtime='2000-01-01 00:00Z' --owner=0 --group=0 --numeric-owner -cf - -C raw_data espn_cache | gzip -n -9 > raw_data/espn_cache.tar.gz`, then `dvc add` + `dvc push`; restore with `dvc pull raw_data/espn_cache.tar.gz && tar -xzf raw_data/espn_cache.tar.gz -C raw_data`. Loose files would be ~105k R2 writes per push. CI never pulls it (the monthly scrape is incremental and only fetches fighters not yet stored, so it doesn't need it). `CachedFetcher` keeps competition / status / event responses forever (completed bouts don't change) but re-fetches an athlete's eventlog once its file is older than 30 days (`eventlog_max_age_days`; the archive's fixed 2000-01-01 mtime makes every restored eventlog stale, so they are re-fetched once). The cache key drops only `lang`/`region` (on every ESPN `$ref`), not the whole query string -- until 2026-11 it dropped all of it (eventlog page 2 got page 1's response) and cached eventlogs forever (`--full` with the cache present missed every later bout). Update the archive by hand after a local ESPN scrape.

**Transition (until two monthly refreshes have run on DVC)**: `monthly-refresh.yml` and `weekly-predictions.yml` still mirror their outputs to the old public releases (`data-artifacts-latest`, overwritten with `--clobber`, and the dated `data-YYYY-MM-DD` snapshots, the first `data-2026-11-11`); after that those steps are removed and the public releases deleted (they are public, which is what the move to R2 is for). Local `db/*_backup_<timestamp>.db` copies (made by `rolling.py` / `sync_v1_from_v2.py` via `db/backup.py`) are rotated to the newest `DB_BACKUPS_KEEP` (5) per DB; hand-named copies like `*_backup_local_*.db` are never deleted. Model artifacts were committed to git once; history was rewritten with `git filter-repo` to purge them (2026-08-31) -- if `git pull` conflicts on `main`, re-clone instead.

## Databases

| DB | Path | Schema | Status |
|----|------|--------|--------|
| **UFCStats** | `db/ufc_ufcstats.db` | Per-fight granular stats + rolling windows | Raw data source; updated by scraper |
| **mdabbert** | `db/ufc_v2.db` | Career-aggregate pre-fight snapshots + pre-computed features | **Primary** -- used by v1 models for predictions |

`DB_PATH` in `config.py` points to `DB_UFCSTATS_PATH` (UFCStats). `DB_V1_PATH` points to `ufc_v2.db` (mdabbert).

**Important**: The mdabbert DB (`ufc_v2.db`) does not auto-update from the scraper on every event -- `monthly-refresh.yml` runs the full chain once a month, but there's no per-event trigger. To update sooner: (1) run `scripts/scrape_history.py` to update UFCStats DB, (2) run the four CSV enrichment scripts, (3) run `db/ingest_mdabbert.py`, (4) run `ml/ML_data_preparation_v1.py`. `scripts/refresh_data.py --auto` automates steps 1-2 (scrape + rankings) but the CSV enrichment / ingest / feature-rebuild steps still need to be run separately, same as `monthly-refresh.yml` does.

### UFCStats DB schema (`db/ufc_ufcstats.db`)

Three tables:

- **`fighters`** -- one row per fighter: `fighter_id` (hex from UFCStats URL), `name`, `height`, `reach`, `stance`, `dob`
- **`fights`** -- one row per fight: `fight_id`, `event_id`, `date`, `division`, `r_fighter_id`, `b_fighter_id`, `winner_id`, `method`, `title_fight`, `odds_red`, `odds_blue`
- **`fight_stats`** -- two rows per fight (one per corner): raw per-fight stats (`kd`, `sig_str_landed`, `sig_str_atmpted`, `head_landed/atmpted`, `body_landed/atmpted`, `leg_landed/atmpted`, `dist/clinch/ground landed/atmpted`, `td_landed/atmpted`, `sub_att`, `reversals`, `ctrl`, `total_fight_time`) plus all rolling columns added by `rolling.py` (accuracies, rates, splm, sapm, str_def, td_avg, td_def, sub_avg, wins, losses, etc.). `reversals` was added by `backfill_reversals.py` after the initial scrape. `total_fight_time` is the CUMULATIVE seconds this fighter had fought **before** this fight (0 on debut), NOT this fight's own duration -- see the `total_fight_time` rule in decisions.md.

- **`fight_stats_rounds`** -- two rows per fight per round (one per corner): same columns as `fight_stats` per-fight counts but scoped to one round. Populated by `scripts/backfill_rounds.py` (historical backfill) and by the scraper going forward. Primary key `(fight_id, fighter_id, round)`. Round 0 is a sentinel row used by the backfill to mark fights where UFCStats had no round data. Used by `add_computed_features_to_csv.py` to compute R1 rolling features (`ewma_ctrl_r1`, `ewma_splm_r1`, `ewma_reversals_r1`).

Fighter IDs are hex strings from UFCStats.com URLs (e.g. `c2299ec916bc7c56`). Red/Blue corners are read from the fight detail page `div.b-fight-details__person` divs (first = Red, second = Blue) -- NOT from the event listing order which puts the winner first.

### mdabbert DB schema (`db/ufc_v2.db`)

Three tables:

- **`fighters`** -- one row per fighter: `fighter_id` (MD5 hash of name), `name`, `height`, `reach`, `stance`, `dob`, `weight`
- **`fights`** -- one row per fight: `fight_id`, `event_id`, `date`, `r_fighter_id`, `b_fighter_id`, `winner_id`, `method`, `division`, `title_fight`, plus pre-computed fight-level features: `grapple_ratio_diff`, `striker_vs_wrestler`, `wrestler_vs_striker`, `southpaw_adv_diff`, `both_southpaw`, `weightclass_rank_diff`, and 12 `div_*` one-hot columns
- **`fight_stats`** -- two rows per fight (one per corner): career-aggregate stats at the time of the fight (`avg_sig_str_pct`, `avg_td_pct`, `splm`, `td_avg`, `avg_sub_att`, `win_by_ko`, `win_by_sub`, `win_by_dec_unanimous`, `win_by_dec_split`, `wins`, `losses`, `career_win_streak`, `career_lose_streak`, `longest_win_streak`, `total_rounds_fought`, `total_title_bouts`, `total_fight_time`, `height`, `reach`, `stance`, `age`, `weightclass_rank`) plus pre-computed features: `elo`, `glicko`, `glicko_rd`, `recent_win_rate`, `recent_finish_rate`, `sos`, `str_acc_slope`, `splm_slope`, `td_acc_slope`, `ko_rate`, `sub_rate`, `dec_rate`, `days_since_last`, `ko_vuln`, `kd_received`, `sapm`, `str_def`, `td_def`, `head_def`, `body_def`, `dist_def`, `ground_def`, `opp_adj_head_acc`, `opp_adj_body_acc`, `opp_adj_dist_acc`, `adj_str_def`, `adj_acc_def`, `career_reversals`, `ewma_reversals`, `ewma_ctrl_r1`, `ewma_splm_r1`, `ewma_reversals_r1`

Note: `sapm`, `str_def`, `td_def` are enriched at CSV-build time from the UFCStats DB by `add_defensive_stats_to_csv.py`, then stored in `ufc-master.csv` and ingested into the mdabbert DB. `ML_data_preparation_v1.py` no longer does live cross-DB lookups.

## Rolling stats (`db/rolling.py`)

Reads `fight_stats`, sorts by date, applies `shift(1)` so each row only contains data from fights *before* the current one, then upserts the computed columns back into `fight_stats`. This is the critical leakage-prevention step -- never skip the shift.

`main()` accepts an optional `db_path` parameter so it can target either DB.

## UFCStats scraper (`scrapers/ufcstats.py`)

`scrape_events_iter(since, existing_fighter_ids, skip_event_ids)` is a generator that yields `(event, data)` pairs. `scrape_history.py` uses it with checkpointing every 10 events. Resume support: already-ingested `event_id`s are skipped automatically.

## ELO / Glicko-2 calculator (`ml/ELO_calculator.py`)

Replays all historical fights chronologically to produce pre-fight ratings. Two rating systems:

**ELO** (original):
- **Global** (current): `build_elo_features()` uses `_replay_fights()` which keys ratings by `fighter_id` only -- a single universal rating per fighter across all divisions. This fixes cold-start for division movers (fighters who move weight class no longer reset to 1400).
- Per-division variant still exists as `_replay_fights_by_division()` and `get_current_ratings_by_division()` -- used only in `predict.py` for inference on the mdabbert DB.
- K-factor is `K_FACTOR_PROVISIONAL=90` for fighters with <=3 fights, then `K_FACTOR_NORMAL=32`. Starting ELO is 1400 (config).

**Glicko-2** (issue #40, additive alongside ELO):
- Keyed per (fighter, division); replayed over the UFCStats fight history (see "Rules in detail" in decisions.md)
- Tracks rating `r`, deviation `rd`, and volatility `sigma` per fighter
- Fights grouped into calendar-quarter rating periods; fighters with no bouts get RD inflated (inactivity decay)
- Produces `glicko_diff` (rating gap) and `glicko_rd_diff` (uncertainty gap) features
- Public API: `build_glicko_features(conn)`, `get_current_glicko_by_division(conn, as_of=None)` -> `dict[(fighter_id, div), (r, rd, sigma)]`
- Constants: `GLICKO_START_R=1500`, `GLICKO_START_RD=350`, `GLICKO_START_SIGMA=0.06`, `GLICKO_TAU=0.5`

## v1 Feature dataset (`ml/ML_data_preparation_v1.py`)

Pure diff-builder: reads pre-computed feature columns from the mdabbert DB and converts them to `red - blue` diff columns. No computation is done here -- all features are pre-stored in `ufc-master.csv` via the three enrichment scripts and ingested into the DB by `db/ingest_mdabbert.py`.

Pre-computed features (stored in CSV/DB, diffed at build time):
- **Base stats from mdabbert**: `avg_sig_str_pct`, `avg_td_pct`, `splm`, `td_avg`, `avg_sub_att`, finish rates, wins, losses, streaks, `weightclass_rank`
- **Defensive stats** (from `add_defensive_stats_to_csv.py`): `sapm`, `str_def`, `td_def`, `head_acc`, `body_acc`, `leg_acc`, `head_def`, `body_def`, `dist_def`, `ground_def`
- **ELO** (global, from `add_computed_features_to_csv.py`): `elo_diff`
- **Glicko-2** (from `add_computed_features_to_csv.py`): `glicko_diff`, `glicko_rd_diff`
- **Recent form** (from `add_computed_features_to_csv.py`): `recent_win_rate_diff`, `recent_finish_rate_diff`
- **SOS** (from `add_computed_features_to_csv.py`): `sos_diff`
- **Finish rates** (from `add_computed_features_to_csv.py`): `ko_rate_diff`, `sub_rate_diff`, `dec_rate_diff`
- **Inactivity** (from `add_computed_features_to_csv.py`): `days_since_last_diff`
- **KO vulnerability** (from `add_computed_features_to_csv.py`): `ko_vuln_diff` -- cumulative KO/TKO losses (all history)
- **Knockdowns received** (from `add_computed_features_to_csv.py`): `kd_received_diff` -- cumulative knockdowns received; computed from UFCStats DB (has per-fight `kd`), mapped back to mdabbert IDs via MD5
- **Trajectory slopes** (from `add_computed_features_to_csv.py`): `str_acc_slope_diff`, `splm_slope_diff`, `td_acc_slope_diff`
- **Weightclass rank** (from `add_rankings_to_csv.py`): `weightclass_rank_diff` -- unranked fighters encoded as 16
- **Style matchup** (fight-level, from `add_computed_features_to_csv.py`): `grapple_ratio_diff`, `striker_vs_wrestler`, `wrestler_vs_striker`
- **Stance** (fight-level, from `add_computed_features_to_csv.py`): `southpaw_adv_diff`, `both_southpaw`
- **Division** (fight-level, from `add_computed_features_to_csv.py`): 12 `div_*` one-hot columns
- **Opponent-adjusted stats** (from `add_computed_features_to_csv.py`): `opp_adj_splm_diff`, `opp_adj_td_avg_diff`, `opp_adj_head_acc_diff`, `opp_adj_body_acc_diff`, `opp_adj_dist_acc_diff` -- output stats adjusted for opponent defense quality. The league defence averages they divide by are frozen in `config.LEAGUE_DEF` and shared with `predict.compute_opp_adjusted_stats` (until 2026-11 training averaged the whole DB and live the as_of-truncated DB, ~0.1% off -- `opp_adj_dist_acc_diff` matched only 93.5% in `check_live_parity.py`)
- **Opponent-adjusted defence** (`ml/opp_adjusted_defense.py`, written by `add_computed_features_to_csv.py`): `adj_str_def_diff` -- per prior fight, strikes absorbed per minute minus that opponent's pre-fight strikes landed per minute; `adj_acc_def_diff` -- the opponent's accuracy against the fighter minus the opponent's pre-fight accuracy. Minutes-weighted mean over prior fights, shrunk toward 0 (opponent rates shrunk toward frozen league constants `LEAGUE_SLPM`/`LEAGUE_STR_ACC`); negative = absorbs less than opponents usually land. The `opp_adj_*` features only adjust offence and their career-average x average-opponent formula couldn't be matched per fight. Live, `predict.py` calls `current_adj_defense(before_date=as_of)` on the same module, so training and inference share one code path (`tests/test_opp_adjusted_defense.py`)
- **Opponent-adjusted landing ratio** (`ml/adj_performance.py`, written by `add_computed_features_to_csv.py`, issue #68): `adj_sig_land_ratio_diff`. Per prior fight, the fighter's share of the significant strikes both fighters landed, as a robust z-score against what *that* opponent's earlier opponents achieved against him (decayed mean / mean absolute deviation, half-life 1.5 years, shrunk toward frozen division priors with `n_eff / (n_eff + 4)`, Kish n_eff, clipped to +/-7); the fighter's value is the decayed mean of those z-scores, shrunk toward 0 (2 effective fights). Adapted from mma-ai.net's "Adjusted Performance". Live, `predict.py` calls `current_adj_land_ratio(before_date=as_of)` on the same module (`tests/test_adj_performance.py`). Over 7 forecast origins not used to choose it, hold-out log-loss -0.0025 (6/7 origins, 16/21 seeds; 11 of 14 origins overall), ECE 6.1 -> 5.8pp; strong for hold-outs starting 2024-04 or later (data truncated 0-24 months back: -0.003 to -0.013), about neutral for those starting 2023-02..2024-01 (27-39 months back: -0.0015 to +0.0065; the 4 recent unseen origins -0.0055, the 3 older ones +0.0016). On fights with odds the gap to the closing line went 0.0230 -> 0.0206 over the 7 unseen origins (0.020 -> 0.015 on the 4 recent ones); the gain is larger for fighters with few UFC fights. The other 11 AdjPerf stats (accuracies, defences, round-1 strikes, reversals, SLpM, TD) were rejected: the accuracies duplicate the `ewma_*` features (|r| 0.68-0.87), ground defence / reversals had no signal, and together they destabilised RF / LightGBM (+0.025 log-loss each at one origin). Without the opponent adjustment the plain decayed ratios were much weaker (three ratios: -0.0025 unadjusted vs -0.0096 adjusted at the exploration origins). Also tested on top of it and not adopted (2026-11, 7 origins x 3 seeds): the 5 "what opponents did to the fighter" features (+0.0003) or the 2 that passed the screen (-0.0002, 3/7), and dropping the old `opp_adj_*` (+0.0008) or replacing them with per-fight AdjPerf versions (+0.0007)
- **Group E -- Reversals** (from `add_computed_features_to_csv.py`): `career_reversals_diff` -- cumulative reversals scored (all history); `ewma_reversals_diff` -- EWMA reversals per 15 min. Requires `backfill_reversals.py` to have been run; zero-filled until then.
- **Group F -- Round 1 stats** (from `add_computed_features_to_csv.py`): `ewma_ctrl_r1_diff`, `ewma_splm_r1_diff`, `ewma_reversals_r1_diff` -- EWMA of control time, striking output, and reversals in round 1 specifically. Requires `backfill_rounds.py` to have been run; zero-filled until then.
- **Pre-UFC career and MMA-wide rating** (`ml/pre_ufc.py`, written by `add_computed_features_to_csv.py`, live via `predict.py` -> `current_model_features`; same function `prefight_model_features` for both): from ESPN's records of every UFC fighter's bouts outside the UFC (regional promotions, DWCS) plus their regional opponents' own dated histories. Used: `mma_elo_diff` -- ELO replayed over all ~63k known pro bouts (UFC + DWCS + regional, ~29k fighters, most of whom never reach the UFC; they are rating nodes, not training rows) with the K of non-UFC bouts x0.25 (full K inflated unbeaten regional records); `ext_fights_diff`, `ext_win_rate_diff`, `ext_finish_rate_diff` -- non-UFC record, rates shrunk toward frozen priors; `ext_opp_elo_diff` -- mean pre-bout rating of the non-UFC opponents (the competition-level adjustment, instead of hand-weighting promotions); `pro_years_diff`. Every `ext_*` value fades toward its no-history value as UFC fights accumulate (`x * 2 / (2 + n_ufc_fights)`): raw, the regional record helped low-experience fights and hurt veterans. 8 more are computed and stored but excluded (see `EXCLUDED_FEATURES`). Debut fights are still neither trained on nor predicted -- adding them to the training slices made the non-debut predictions worse (2026-11, 9 seeds)
- Training cutoff: `MIN_FIGHT_DATE = "2018-01-01"` (adversarial validation confirmed pre-2018 distribution shift)
- Sample weighting: `SAMPLE_WEIGHT_ALPHA = 0.01`, `SAMPLE_WEIGHT_BETA = 1.5` -- power-law decay `exp(-alpha * delta^beta)`; beta=1.5 steepens decay for older fights while keeping recent fights near full weight (issue #54)

## v1 Models

All v1 models are saved to `models_v1/` as `.joblib` files, gitignored and versioned with DVC in the private R2 bucket (see "Data storage" above). These are the **active prediction models**, used for backtesting and hyperparameter tuning.

| Model | Artifacts | Notes |
|-------|-----------|-------|
| XGBoost | `xgboost.joblib`, `xgb_features.joblib` | Default params in `config.XGB_PARAMS` |
| Logistic Regression | `logistic_regression.joblib`, `lr_scaler.joblib`, `lr_features.joblib` | Platt-calibrated |
| Random Forest | `random_forest.joblib`, `rf_features.joblib` | Default params in `config.RF_PARAMS` |
| LightGBM | `lightgbm.joblib`, `lgbm_features.joblib` | Default params in `config.LGBM_PARAMS` |
| MLP | `mlp.joblib`, `mlp_scaler.joblib`, `mlp_features.joblib` | PyTorch MLP (`ml/pytorch_mlp.py`); its ensemble weight swings the most between retrains (84% -> 24% across 2026-10 runs) |
| Stacking | `stacking.joblib` | Meta-model over base model predictions; trained separately via `--model stacking`, not part of the default "train all" run. Selectable in `predict.py`/`api.py` (`--model stacking`; always the eval tier's artifact, since there is no prod one) but not in `predict_event.py`, which only supports `xgb`/`lr`/`rf`/`lgbm`/`ensemble`. Base models are stored as file names next to `stacking.joblib` (they were absolute paths) |
| Ensemble | `ensemble.joblib` | Calibrated soft-vote: plain mean of the 5 calibrated models, no temperature (since issue #73, 2026-11; until then Optuna weights + a temperature fit on the test split's first half) -- **this is the model actually used for predictions** |

**Production tier (`models_v1_prod/`)**: A second, parallel set of the same model artifacts, trained on **100% of the data** (no train/test split) via `train_v1_models.py --prod`. This is what `predict.py` and `predict_event.py` actually load for live predictions -- the `models_v1/` eval tier exists solely for honest backtesting/tuning, since a model trained on all data can't be honestly evaluated on a held-out set. The prod ensemble borrows its per-model weights and final temperature from the eval ensemble (equal and 1.0 since issue #73) and its calibrators are fit on eval-model predictions on the last 20% of data. `predict.py`/`predict_event.py` auto-select `models_v1_prod/` when it exists and is non-empty, falling back to `models_v1/` otherwise.

**Finish-type model**: `ml/finish_type_model.py` trains a separate 3-class classifier (Decision/KO-TKO/Submission) on the same v1 feature CSV, used as a soft signal in `predict.py`'s "Finish:" output. Since issue #30 (2026-11) it uses corner-invariant features only (`config.FINISH_ONLY_FEATURES`): for 18 stats (`FINISH_INV_STATS`) the sum and the absolute difference of the two fighters' shrunk pre-fight values (two KO artists and two decision fighters both have a ~0 corner diff), plus division one-hots, `title_fight` and `five_rounds`, in a small XGBoost (`FINISH_XGB_PARAMS`: depth 2, 150 trees). The old model (400 trees, every corner-diff column) had worse test log-loss than division + title + rounds alone at 8 of 8 forecast origins; the new one beat that context-only model by 0.028 over 5 exploration origins (5/5) and 0.033 over 3 unseen ones (3/3), 5 seeds each (test log-loss ~0.976 vs 1.007 context-only and 1.031 class frequencies). Its probabilities are calibrated by class, but Submission is almost never the most likely class (argmax recall ~1%), so judge it on log-loss, not recall. The win models drop these columns (`train_v1_models.preprocess`); `predict.build_feature_vector` builds them live from the same per-corner sources as the `_diff` features (`check_live_parity.py` reports them as finish-only). `five_rounds` is `fights.no_of_rounds == 5` in training; live it is "title fight or main event" (`predict_event.five_rounds`: the first bout on the scraped card), `--five-rounds` on the CLI, `five_rounds` in the API. Until 2026-11 the scraper pipeline stored `no_of_rounds` from the title flag alone, so every non-title main event from 2026-04 on was 3 rounds (23 rows repaired by card position in `ufc-master.csv`); `scrapers/ufcstats._scheduled_rounds()` now reads the fight page's "Time format". It is a standalone script, not part of `train_v1_models.py`'s "train all" run -- `monthly-refresh.yml` runs it explicitly (`python ml/finish_type_model.py` for the eval tier, `--prod` for the production tier) alongside `train_v1_models.py`. Saves `finish_type.joblib`/`finish_type_features.joblib` to `models_v1/` or `models_v1_prod/` respectively; `predict.py` loads it from whichever tier directory it resolved (`.exists()`-gated, fails soft if missing).

## Prediction (`predict.py` and `api.py`)

`predict.py` is the CLI; `api.py` is the FastAPI wrapper around the same logic. Both default to v1 (`DB_V1_PATH` for name resolution) and auto-select `MODELS_V1_PROD_DIR` over `MODELS_V1_DIR` when the prod tier exists (see "Production tier" above).

Career stats are **not** read from a stale mdabbert snapshot row -- they're recomputed live from the UFCStats DB at prediction time, closing the "one-fight-behind" staleness gap the mdabbert DB otherwise has for a fighter's most recent bout:

1. Resolve fighter names (fuzzy LIKE search against `fighters` table)
2. Recompute career-aggregate stats live from the UFCStats DB (`total_rounds_fought`, `longest_win_streak`, `win_by_dec_split`/`win_by_dec_unanimous` as exclusive buckets matching training, etc.) via `compute_live_career_stats()`. This also reconstructs each fighter's total career minutes fought (needed for `splm`/`sapm`/`td_avg`) by taking the most recent fight's `total_fight_time` (cumulative time *before* that fight) and adding that fight's own duration (`match_time_sec + (finish_round-1)*300`, same formula as `rolling.py`) -- it must NOT re-sum `total_fight_time` across rows, since each value is already a running total (see the `total_fight_time` rule in decisions.md). It also pulls static `height`/`reach` from the `fighters` table so `height_diff`/`reach_diff` aren't silently zero.
3. Compute current ELO and Glicko-2 by replaying fight history from the UFCStats DB (`get_current_ratings_by_division`, `get_current_glicko_by_division`) -- both rating systems live in the UFCStats DB now, independent of the training-time computation frozen in `ufc-master.csv`
4. Compute recent form
5. `sapm`/`str_def`/`td_def` and the zone accuracies/defences (`head/body/leg/dist_acc`, `head/body/dist/ground_def`) also come from `compute_live_career_stats()`, over every fight to date (the stored `fight_stats` row for the latest fight is the snapshot *before* it -- reading it lagged one fight behind training)
   - opponent-adjusted offence (`compute_opp_adjusted_stats`) and defence (`ml/opp_adjusted_defense.current_adj_defense`, as of `as_of`)
6. Read `weightclass_rank` live from `rankings_history.csv` instead of a stale mdabbert value
   - `compute_prediction(as_of=...)`: age, layoff, career stats and rankings are taken as of that date; `predict_event.py` passes the event date (a Friday run otherwise came out one day short on `days_since_last`). Both DB connections are also restricted to fights before as_of (`_restrict_to_before()`: TEMP views shadowing `fights`/`fight_stats`/`fight_stats_rounds`), because ELO, SOS, KO vulnerability, EWMA, round-1 and opponent-adjusted offence replay whole tables -- re-predicting a past event used to leak its result into them. `api.py`'s `/card` passes `event_date` the same way
7. Build the feature vector via `build_feature_vector()` -- must match the feature names the model was trained on
8. Ensemble only: take each base model's raw probability corner-symmetrised (`ml/calibration.symmetric_proba`), calibrate it, average with the stored weights, then apply the stored temperature (`ml/calibration.apply_temperature`; equal weights and T = 1 since issue #73, kept so older artifacts behave as trained)
9. Optionally compute value bets via `odds.py` if American moneyline odds are supplied

**`build_feature_vector()`'s generic `<stat>_diff` handler falls back to `red_stats.get(<stat>, 0)`/`blue_stats.get(<stat>, 0)` for any feature not explicitly handled** -- a real, non-excluded, trained feature will silently compute as `0 - 0 = 0` for every prediction if the live-stats dict (`compute_live_career_stats()`'s return value) doesn't include that key, with no error or warning. This is how `height_diff`/`reach_diff` went dead (fixed 2026-07-24) and is the general failure mode to check for whenever a new feature is added to training but not to `compute_live_career_stats()`.

No Contest fights (`winner_id IS NULL`) are excluded from win/loss/streak calculations but still count toward stat averages.

## Event predictions (`scripts/predict_event.py`)

Scrapes the next upcoming UFC event from UFCStats (requires Playwright), runs v1 predictions for every non-debut fight, and writes a Markdown file to `predictions/`.

- Debut check uses the UFCStats DB (fighter IDs from the scraper match UFCStats hex IDs)
- The scraper's UFCStats fighter IDs are passed straight to `compute_prediction(r_ufcstats_id=, b_ufcstats_id=)`: UFCStats names aren't unique (two different "Bruno Silva"s), and a fighter with UFCStats history but no `ufc_v2.db` row yet is still predicted (`_v1_fighter_for_ufcstats_id()`). Name-only callers resolve duplicates by fight date (`_resolve_ufcstats_id(before_date=)`), which is also how `rebuild_career_stats.py` builds training rows. A fight whose prediction fails (`SystemExit` or the career-time `ValueError`) is skipped, not the whole card. `resolve_fighter()` only prompts on an ambiguous name with `interactive=True` (the CLI); the API and scripts get `SystemExit` instead of a blocking `input()`
- **Only this weekend's event**: `predict_event.py` predicts the next event only if it falls between today and the coming Sunday (`in_run_week()`; `--any-date` overrides). Until 2026-12 it predicted whatever came next: on 2026-11-27, a weekend without an event, it published the 2026-12-05 card 8 days early with the pre-retrain models; the main event then changed (Magomedov -> Kopylov), the 2026-12-04 run wrote a second folder, and `score_event.py` scored the stale one (fixed by hand: the stale folder was removed and the 2026-12-04 predictions scored). `--skip-existing` now matches existing predictions by event date (`existing_predictions()`), not by slug, since the slug carries the main event's names
- Output format: single-model table
- Predictions are stored in `predictions/<slug>/<slug>.md` (+ matching `.json`/`.html`) and tracked in git. `_event_slug()` generates `<date>-<name>` (e.g. `2026-07-25-ufc-fight-night-ankalaev-vs-guskov`), date first -- GitHub's web/mobile UI has no configurable sort order and always lists folders alphabetically, so date-first is what makes that alphabetical order match chronological order. Older event folders predating this convention were one-time renamed to match; don't rename them back.
- `predictions/feed.json` (`scripts/build_feed.py`, written at the end of `predict_event.py` and `score_event.py`): the latest event's per-fight probabilities and comparison stats (`radar`/`bars`/`form`), each scored event's fights (`events`, via `score_event.event_fights()`) and the `SUMMARY.md` totals (`score_event.summary_totals()`) over the events dated `TRACK_RECORD_SINCE` or later (2026-10-24, the first card predicted after the 2026-10-19..21 model fixes -- earlier events say little about the current model; `SUMMARY.md` keeps the full history), read by the match-analyzer app (`JaimeFerreira2002/match-analyzer`, UFC tab) from GitHub's raw URL. It is a public contract: adding fields is fine, but removing or renaming one needs a `SCHEMA` bump there too. A feed failure only logs a warning so it can't block the weekly/Monday commits.

## Scoring & odds (`scripts/score_event.py`, `scrapers/bestfightodds.py`)

Run by `monday-results.yml` after a weekend event to grade the prior week's predictions against actual UFCStats results and bestfightodds.com (BFO) closing odds, then updates the prediction markdown in place (adds an Odds column, an Actual Result / Correct? column, and a Post-Event Summary + P/L section).

- `MIN_CONFIDENCE` (default `0.55`, override with `--min-confidence`) gates the "high-confidence" accuracy breakout and which picks the model bets in the P/L simulation (EUR 1 flat per pick); below it the model passes (P/L 0) -- the fight still counts in the comparison with the favorite (next bullet).
- **Bookmaker-favorite baseline**: every scored event shows the favorite's accuracy on the same fights next to the model's, and how often the model picked against the favorite and was right (`_favorite_baseline`). The P/L section (`_bet_comparison`) covers **every eligible fight** -- a result and a price for both corners: the model bets its >= `MIN_CONFIDENCE` picks and passes on the rest, the favorite is backed in every one, and the two totals are compared on that same set ("Model vs favorite"). Not betting is one of the model's decisions, so the favorite isn't limited to the fights the model bet (until 2026-12 it was: "Favorite on the same fights", plus a separate "Always backing the favorite" line). Fights without both prices aren't eligible; a pick'em has no favorite to back. `predictions/SUMMARY.md` is rebuilt from all scored markdowns after every run (`write_summary`; `--summary-only` to rebuild by hand); `_event_record` recomputes the P/L from each event's predictions table (pick, confidence, odds, result), not from its summary text, so events scored under the old format count the same way and `--min-confidence` applies retroactively -- the cumulative model-vs-favorite gap is the honest measure of whether the model adds anything.
- **Names are matched to a corner, never against a fixed similarity floor**: within a fight, the pick, the favorite and the winner are each assigned to the closer of the two corner names (`_is_red` / `_same_fighter`). Fighters sharing a surname clear any floor -- "Yana Santos" vs "Luana Santos" is 0.87 -- and until 2026-12 the model's Luana pick (-340) was staked at Yana's +275 and scored +EUR 2.75 instead of +0.29 (2026-10-31; the only affected fight of 225, accuracy unaffected).
- **Draws / no contests are pushes**: UFCStats' event listing puts a fighter in the "winner" slot even for a draw, and the method column can't tell a majority draw from a majority decision (`M-DEC` both). `scrape_results()` reads the W/L flag (`draw` / `nc`) in the first column and sets `method` to `Draw` / `No Contest`; such fights are marked `PUSH`, left out of accuracy and the favorite baseline, and their bets return the stake (P/L 0, not counted as staked). Until 2026-10 a draw was scored as a loss.
- **BFO event matching is date-based, not title-based**: BFO names events by location (e.g. `"UFC Oklahoma"`) while this repo names them by main-card fighters (e.g. `"UFC Fight Night: Du Plessis vs. Usman"`), so fuzzy-matching titles doesn't work. `scrapers/bestfightodds.odds_for_pairs()` (used by `score_event.scrape_bfo_odds()` and by `refresh_data.py` via `scrape_odds()`, so the odds stored in `ufc-master.csv`/the DBs follow the same rules) matches BFO events to the prediction's `event_date` (+/-1 day) instead, searching both `_fetch_bfo_events()` (BFO homepage -- upcoming events only) and `_fetch_bfo_archive_events()` (BFO `/archive` -- completed events, what `score_event.py` actually needs since it always runs after the event). When a date has multiple candidate events (other orgs fight the same weekend), it disambiguates by scraping each candidate and keeping every one whose card actually contains the predicted fighters (BFO splits one UFC card across several listings, e.g. `"UFC 332"` + a bare `"UFC"` page for prelims), not by fuzzy-matching event names. `/archive` only lists the ~20 most recent events across all orgs (~10 days), so any fight still uncovered is found through the fighter's own BFO page (`_fetch_fighter_events()`) -- this is what makes `--rescore` work on older events.
- **Per-fighter odds come from a single consistent sportsbook column, and prediction-market exchanges are skipped** -- BFO's first columns are Polymarket and Kalshi, ahead of FanDuel/Caesars/etc. Exchange prices are last trades that drift toward 0%/100% once a fight is decided (score_event always runs after the event), so taking the first column produced "closing odds" like -3487 / +2236 for a -205 / +163 fight from Aug-Oct 2026 until fixed. `_scrape_event_odds()` keys cells by BFO book id (`th[data-b]` / `td[data-li]`), not position, and uses the first non-exchange book pricing both sides; exchange-only fights get no odds.
- **A matchup is matched on both fighters and oriented to our corners** -- BFO lists the two fighters in its own order. Until 2026-11 `scrape_odds()` matched on either fighter's name across every date in the batch and took BFO's row order as Red/Blue: October 2026's stored odds had 10 of 26 checkable fights with the corners swapped and a fighter booked twice in one batch got the other fight's line (repaired by re-scraping). Odds aren't a model feature, but anything comparing against the favorite from the CSV/DB was wrong.
- Fighter-name lookups fall back to fuzzy matching (`_fuzzy_odds_lookup`, floor 0.75/side) when the exact `_name_key` match fails -- BFO and UFCStats disagree on hyphenation (`Saint-Denis` vs `Saint Denis`), suffixes (`Kai Kamaka III`), and nicknames (`Zach` vs `Zachary`).
- BFO's HTML has changed at least once without notice (a `table.event-table` selector silently returned zero rows for months); if odds start coming back empty again, re-inspect the live page structure before assuming the matching logic is at fault.

## Central config (`config.py`)

Single source of truth for all paths, constants, and hyperparameters. Always import from here -- never hardcode paths. Key constants:

- `DB_PATH` / `DB_UFCSTATS_PATH` -- UFCStats rolling DB (raw per-fight data)
- `DB_V1_PATH` -- mdabbert career-aggregate DB (primary prediction source)
- `MODELS_V1_DIR` -- v1 eval-tier model artifacts directory (backtesting/tuning)
- `MODELS_V1_PROD_DIR` -- v1 production-tier model artifacts directory (trained on 100% of data; what `predict.py`/`predict_event.py` actually load)
- `CSV_V1_WITH_ELO` -- v1 feature CSV (`ml/ufc_ml_data_v1.csv`)
- `XGB_PARAMS`, `LR_PARAMS`, `RF_PARAMS`, `LGBM_PARAMS` -- hyperparameters; do not re-tune without a solid reason
- `MIN_FIGHT_DATE` -- training data cutoff (currently `"2018-01-01"`; see issue #47)
- `SAMPLE_WEIGHT_ALPHA` / `SAMPLE_WEIGHT_BETA` -- power-law decay weight: `exp(-alpha * delta^beta)`; `alpha=0.01, beta=1.5` in production (issue #54)
- `EXCLUDE_STAT_KEYWORDS` -- columns excluded from the diff feature loop
- `EXCLUDED_FEATURES` -- features dropped at training and inference time; what was dropped and why: [decisions.md](decisions.md#feature-selection-and-shrinkage)
- `SHRINK_K`, `SHRINK_BY_DIVISION`, `SHRINK_PER_STAT` -- shrinkage of per-fighter rates toward league priors (`ml/shrinkage.py`); on with k = 6 by division. How to change it and what was tested: [decisions.md](decisions.md#feature-selection-and-shrinkage)
- `LEAGUE_DEF` -- frozen league defence averages for the `opp_adj_*` features (see above)
- `STARTING_ELO`, `GLICKO_START_R`, `GLICKO_START_RD`, `GLICKO_START_SIGMA`, `GLICKO_TAU` -- rating system constants
- `DIVISIONS`, `FINISH_METHOD_MAP`, `TRAIN_TEST_SPLIT`
- `NAME_ALIASES` -- maps alternate/historical fighter names (lowercase) to canonical UFCStats names. Covers Kaggle CSV typos, married name changes, nickname vs legal name, and transliteration differences. Keys must be lowercase; values must match the `fighters` table. Also duplicated locally in each enrichment script that needs it (`add_defensive_stats_to_csv.py`, `add_rankings_to_csv.py`, `append_new_fights.py`, etc.).

## Encoding note (Windows)

All Python source files must use ASCII-safe characters only. The Windows cp1252 console rejects Unicode symbols (->, --, -, #). Use `->`, `--`, `-`, `#` instead.

## Full command reference

```bash
# Run tests (DB/model-dependent tests skip gracefully if those artifacts are absent -- see tests.yml)
python -m pytest tests/ -v

# Run a single test class
python -m pytest tests/test_refresh.py::TestParseAmericanOdds -v

# Train v1 models (mdabbert career-aggregate DB) -- PRIMARY PREDICTION MODELS
python ml/train_v1_models.py                          # all models (xgb/lr/rf/lgbm/mlp/ensemble) -- eval tier, models_v1/
python ml/train_v1_models.py --model xgb              # single model (choices: xgb, lr, rf, lgbm, mlp, ensemble, stacking)
python ml/train_v1_models.py --tune --trials 100      # with Optuna tuning (base models)
python ml/train_v1_models.py --model ensemble         # ensemble weights only (fast)
python ml/train_v1_models.py --model stacking         # stacking meta-model (not included in the default "all" run)
python ml/train_v1_models.py --prod                   # train production tier on 100% of data -- models_v1_prod/

# Train the finish-type (Decision/KO-TKO/Submission) classifier -- standalone, not part of "train all"
python ml/finish_type_model.py                        # eval tier -- models_v1/
python ml/finish_type_model.py --prod                 # production tier -- models_v1_prod/

# Rebuild v1 feature CSV
python ml/ML_data_preparation_v1.py
python ml/ML_data_preparation_v1.py --min-date 2018-01-01

# v1 CSV enrichment pipeline (run in order after scraping new fights)
python scripts/add_defensive_stats_to_csv.py          # add sapm/str_def/td_def from UFCStats DB
python scripts/add_rankings_to_csv.py                 # add R/B_match_weightclass_rank from rankings_history.csv
python scripts/rebuild_career_stats.py                # career stats (wins, streaks, avg_*, splm, td_avg, age) pre-fight via predict.compute_live_career_stats
python scripts/add_computed_features_to_csv.py        # add ELO, Glicko, form, SOS, slopes, style, division one-hots

# Build the UFCStats per-fight DB from scratch (runs overnight ~8-10 hours)
python scripts/scrape_history.py --no-rolling
python -c "from db.rolling import main; from config import DB_UFCSTATS_PATH; main(db_path=DB_UFCSTATS_PATH)"

# Backfill reversals for historical fights (run once after scraper update, ~6 hours for ~8700 fights)
python scripts/backfill_reversals.py
python scripts/backfill_reversals.py --limit 100    # test first 100 fights

# Backfill per-round stats for historical fights (run once, ~6 hours for ~8700 fights)
python scripts/backfill_rounds.py
python scripts/backfill_rounds.py --limit 50        # test first 50 fights

# Sync v1 career-average DB from UFCStats DB after each event (replaces manual CSV update)
python scripts/sync_v1_from_v2.py
python scripts/sync_v1_from_v2.py --dry-run   # preview without writing

# Refresh the live UFC.com rankings snapshot into raw_data/rankings_history.csv (used by weekly-predictions.yml, before predict_event.py)
python scrapers/ufc_rankings_web.py
python scrapers/ufc_rankings_web.py --dry-run     # print the scraped snapshot without writing

# Pre-UFC data from ESPN (used by monthly-refresh.yml before the CSV enrichment; incremental, ~17 min)
python scripts/scrape_espn.py                        # DWCS bouts + ESPN <-> UFCStats fighter map (raw_data/espn_dwcs_fights.csv, espn_fighter_map.csv)
python scripts/scrape_espn_careers.py                # non-UFC bouts of newly mapped fighters -> raw_data/espn_career_fights.csv
python scripts/scrape_espn_careers.py --opponents    # their opponents' dated histories -> raw_data/espn_opponent_bouts.csv
python scripts/scrape_espn_careers.py --full         # re-fetch everyone (~1.5 h, +~5 h with --opponents; responses cached in raw_data/espn_cache/)

# Data (DBs, rankings, models, ESPN cache) lives in a private Cloudflare R2 bucket, versioned with DVC (issue #70)
pip install "dvc[s3]==3.67.1"                         # once; credentials: dvc remote modify --local r2 access_key_id / secret_access_key
dvc pull                                             # everything the current commit points at
dvc pull db/ufc_ufcstats.db db/ufc_v2.db raw_data/rankings_history.csv raw_data/espn_dwcs_fights.csv raw_data/espn_fighter_map.csv raw_data/espn_career_fights.csv raw_data/espn_opponent_bouts.csv models_v1_prod   # what predictions need
dvc add db/ufc_ufcstats.db && dvc push db/ufc_ufcstats.db   # version a changed source; commit the .dvc file AFTER the push
dvc status --cloud                                   # is the bucket in sync with the .dvc files / dvc.lock?

# Pipeline after the scrape (dvc.yaml, issue #70 phase 3): enrich -> features -> train -> evaluate -> validate -> parity
dvc status                                           # which stages are out of date (changed deps / params / outputs)
dvc repro                                            # run what changed; dvc.lock records every input/output hash
dvc repro features train evaluate                    # only these stages (+ anything upstream that changed)
dvc dag                                              # the stage graph
dvc metrics show                                     # metrics/*.json (backtest, prod validation, parity)
dvc metrics diff HEAD~1                              # vs the previous refresh
dvc params diff                                      # config.py constants the stages track (dvc.yaml params)
dvc exp run -S config.py:SHRINK_K=12                 # try a config change without touching the tracked data (dvc exp show)

# Incremental data refresh (scrape + enrich + ingest + rebuild CSV in one step; used by monthly-refresh.yml)
python scripts/refresh_data.py --auto
python scripts/refresh_data.py --auto --dry-run       # preview scrape, no writes

# Fail loudly if the UFCStats DB would silently corrupt live predictions (missing fight durations/dates,
# NULL rolling stats, missing round stats, NULL reversals, non-cumulative total_fight_time); run by both monthly + weekly workflows
python scripts/check_db_health.py

# Live-vs-training feature parity: replay predict.py on the last N events (DB truncated before each,
# as_of = event date) and compare every feature with its training row; exits 1 below --min-match
python scripts/check_live_parity.py --events 6
python scripts/check_live_parity.py --events 2 --dump /tmp/parity.csv   # per-fight values for debugging

# Out-of-sample check of a prod retrain (issue #67): retrains eval + prod on data up to 3 months ago in a
# temp dir (live tiers untouched), scores the trial prod ensemble on the held-out fights vs the closing line;
# exits 1 if the retrain is clearly broken; run by monthly-refresh.yml (~30 s locally)
python scripts/validate_prod_retrain.py
python scripts/validate_prod_retrain.py --hold-months 6 --report /tmp/prod_validation.json
python scripts/validate_prod_retrain.py --shadow-summary analytics/reports/prod_v2_shadow.csv   # where the V2 shadow comparison stands (issue #76)

# Score a completed event's predictions against actual results + odds (used by monday-results.yml)
python scripts/score_event.py                          # auto-detect most recent unscored prediction
python scripts/score_event.py --json path/to/f.json
python scripts/score_event.py --min-confidence 0.55    # threshold for high-confidence breakout + P/L gating
python scripts/score_event.py --summary-only           # rebuild predictions/SUMMARY.md (track record vs bookmaker favorite)
python scripts/score_event.py --json path/to/f.json --rescore   # re-score an already-scored event (re-fetches results + odds)

# Rebuild predictions/feed.json (latest event + track record; public contract read by match-analyzer).
# predict_event.py and score_event.py already call it at the end
python scripts/build_feed.py

# Predict a fight (uses v1 DB + models by default)
python predict.py "Islam Makhachev" "Charles Oliveira"
python predict.py "Islam Makhachev" "Charles Oliveira" --model ensemble
python predict.py "Jones" "Miocic" --model lr --division "light heavyweight" --title

# Predict a full upcoming event card (scrapes UFCStats, outputs predictions/ MD)
python scripts/predict_event.py
python scripts/predict_event.py --model ensemble
python scripts/predict_event.py --output predictions/my-event.md

# Backtest v1 model accuracy year-by-year (--from-year 2025 for honest out-of-sample)
python scripts/backtest_v1.py --from-year 2025
python scripts/backtest_v1.py --model ensemble

# Start the REST API
uvicorn api:app --reload

# Add odds columns to DB (one-time migration)
python utils/odds.py --migrate
```
