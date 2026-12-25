**English** · [繁體中文](README.md)

---

# trends_recogniser

A **trend segmentation labeling** project for stock price and fund NAV curves: it splits a price or a NAV history into consecutive segments of "uptrend / downtrend / sideways range" and marks the turning points. The output is segmented label data ready for machine-learning training and programmatic validation.

**This is a standalone project**: it was conceptually inspired by NAV event detection in `fund_analyzer`, but it is not a sub-project of it and does not depend on its code or data formats. It installs, runs and ships on its own; the only contact point is the optional integration described in [`docs/fund_analyzer_整合開發說明.md`](docs/fund_analyzer_整合開發說明.md). The goal is not trading signals but an objective description of "what trend is this stretch in". The z-score event detection in `fund_analyzer` catches 1–11 trading-day spikes; this project works at the 1–5 month trend scale.

## 1. Introduction

### 1.1 What the project contains

| Model / program | Scope | Method | Artifacts and entry points |
|---|---|---|---|
| **Unified model** | Indices, stocks and funds trained together (`data/labelled/`, 206 windows / 91 instruments) | **Stage 2: dilated CNN (primary, 3-seed average)**; Stage 1 GBDT and Stage 0 rule baseline are controls | `config.toml`; `artifacts/stage1_model.pkl`, `artifacts/stage2_causal_seed{0,1,2}_params.npz` (plus `slice` controls); `predict_gui.bat` / `scripts/predict_stage2.py` |
| **Stock-only model** | A-shares / US stocks with isolated data and split (`data/stock/`, 134 windows / 48 symbols) | Stock-only dense CNN (seed0) + HistGBDT segment classifier (seed0) + hybrid DP | `config.stock.toml`; `artifacts/stock/dense_seed0_params.npz`, `segment_clf_seed0.pkl` / `.json`; `predict_stock_gui.bat` / `scripts/predict_stock.py` |
| **Manual labeling program** | Fund / index / stock windows | tkinter + matplotlib labeler; graphical launcher, stock-specific entry and legacy CLI flow | Double-click `annotate.bat`, `annotate_stock.bat`, `annotate_cli.bat`; implementation `tools/labeler.py`, `annotate_gui.py`, `annotate.py` |

Detailed training methods are in §3 and §4; labeling and data formats are in §5. All trained models and backups are preserved in `artifacts/` and `artifacts/stock/` and must not be deleted.

### 1.2 Core concepts

| Topic | Design |
|---|---|
| Task form | Dense per-day classification (temporal segmentation), not "one window in → one label out"; inference is offline/retrospective and decodes the full history globally with DP. |
| Scale | Main segments `main`: `up` / `down` at least **5** trading days (5–19 days only warns, `warn_len = 20`; lowered from 10 on 2026-12-09), `range` is never length-checked; sub-segments `sub`: at least 5 days, not enabled yet. |
| Labels and endpoints | `up` requires `NAV_end > NAV_start`, `down` requires `NAV_end < NAV_start`, otherwise `label_endpoint` error (blocked by `Ctrl+E`); endpoint move `abs(Δlog) <= 0.05` may be labeled `range`, a human may override; `source` records `model` / `model_ok` / `human` / `human_edited` / `deleted`. |
| Values and segments | Always use `log(NAV)`; segments fill the history with no gaps, both ends inclusive, turning point = next segment's start; single-day shocks inside a segment do not split it (a separate shock layer is future work). |

The interface contract and per-key settings are in [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md); the latest numbers and settings are this document, `config.toml` and `config.stock.toml`.

### 1.3 Main entry points

| Entry point | Purpose |
|---|---|
| `annotate.bat` | Labeling graphical launcher: fetch, fetch-and-label, list, review suspicious segments |
| `annotate_stock.bat` | Stock-only labeling (`TRENDSEG_CONFIG=config.stock.toml`, isolated `data/stock/`) |
| `annotate_cli.bat` | Legacy command-line Q&A flow (`annotate.py`) |
| `tools/labeler.py` | The labeler itself (GUI; opened from the launcher or the command line) |
| `predict_gui.bat` | Unified-model inference GUI (`tools/predict_gui.py`) |
| `predict_stock_gui.bat` | Stock v3 inference GUI (`tools/predict_stock_gui.py`) |
| `train.bat` | Training entry point (pinned Python; training must be allowed first) |
| `run_tests.bat` | Runs all 38 test suites |

Environment and manual commands are in §5.6.

### 1.4 Display

[Model segementing trends](trends_recogniser_display/display_NVDA.mp4)

[Manual Annotation](trends_recogniser_display/manual_annotation.png)

Other exhibits can be viewed at [trends_recogniser_display](trends_recogniser_display)

## 2. Directory Layout

```
trendseg/                       pure computation layer (no GUI; network access confined to fetch modules)
  __init__.py                   package init and runtime bootstrap
  _env.py                       prelude for the conda env's BLAS DLL search path
  dataio.py                     data directory constants, filename rules, loading/cropping/archiving
  assets.py                     asset classification (index / stock / fund)
  fileio.py                     atomic writes and timestamped backups
  fetch.py / fetch_index.py / fetch_us.py / stockfetch.py / navsource.py   NAV, index and stock fetching and unified routing
  labeling.py                   label-file schema, load/save, validate() rules
  prelabel.py                   pre-labeler (3-state HMM + binary segmentation + multi-window slope rules)
  window.py                     labeling windows (DEFAULT_START = 2024-01-01)
  train_data.py                 features, dataset construction, supervision masks
  model.py / train.py           hand-written numpy dilated CNN forward/backward and Adam training loop
  decode.py / fitseg.py         DP segmentation decoding / segment-level linear fit cuts (fitseg off by default)
  eval.py / baseline.py         boundary and direction metrics / Stage 0 controls
  stage1.py                     Stage 1 feature model (sklearn HGB)
  postprocess.py                boundary refine, long-segment split, probability calibration
  conflicts.py / gt_rules.py    GT suspicious-segment scan and granularity rule audit
  provenance.py                 training fingerprint (git_head / dataset / config sha256)
  stock_common.py               stock model helpers (config.stock, manifest, feature names)
  stock_split.py                stock symbol-disjoint split (A/US stratified, frozen v3)
  stock_eval.py                 stock dense/hybrid evaluation and aggregation
  segment_features.py           segment-level shape_v1 features (49 dimensions)
  segment_dataset.py            segment sample dataset (positives + mixed negatives + groups)
  segment_model.py              HistGBDT segment classifier, temperature calibration, length prior, ensemble
  segment_decode.py             hybrid DP (candidate cuts + classifier + boundary + refine/merge)
tools/                          labeler and inference GUIs
  labeler.py / labeler_logic.py the manual labeler and its pure logic
  tooltip.py                    toolbar tooltip strings
  predict_logic.py / predict_gui.py   unified-model inference (pure logic / GUI)
  predict_stock_logic.py / predict_stock_gui.py  stock-model inference (pure logic / GUI)
annotate_gui.py / annotate_gui_logic.py / annotate_common.py  graphical launcher, pure logic, shared flow
annotate.py                     legacy command-line Q&A flow (CLI)
annotate.bat / annotate_stock.bat / annotate_cli.bat  labeling entry points
predict_gui.bat / predict_stock_gui.bat  inference GUI entry points
run_tests.bat                   runs every tests\test_*.py (custom check collector, not pytest)
train.bat                       training entry point (pinned Python; refuses unless training is allowed)
scripts/                        batch fetching, training, evaluation, inference and GT maintenance (grouped below)
tests/                          38 test files, each runnable independently
docs/                           model results, training architecture, corpus and labeling documents
config.toml                     single source of parameters for the unified model
config.stock.toml               stock-only model settings (TRENDSEG_CONFIG=config.stock.toml)
data/                           unified-model data (non_labelled, labelled, in_progress, candidates, retired_raw, ...)
data/stock/                     stock-only data (labelled, non_labelled, split plans, annotation_batch, ...)
artifacts/                      unified-model artifacts (stage1_model.pkl, stage2_causal_seed*, stage2_slice_seed*)
artifacts/stock/                stock-model artifacts (dense_seed0, segment_clf_seed0; v1/v2/v3 backup subdirectories)
outputs/                        default inference export destination (rebuildable; ignored)
labeling_spec.md                labeling spec (scale, conventions, validation rules, pilot flow)
requirements.txt                direct dependencies (numpy / pandas / matplotlib / scikit-learn; Python >= 3.11)
LICENSE                         Apache-2.0
```

`scripts/` is grouped by purpose:

- **Fetching / data preparation**: `fetch_nav.py`, `fetch_index.py`, `fetch_stock.py`, `fetch_windows.py`, `make_candidates.py`, `plan_train_windows.py`, `pick_old_funds.py`, `pick_sector_funds.py`, `prepare_stock_batch.py`, `sync_stock_data.py`
- **Unified model**: `run_baseline.py`, `run_stage1.py`, `predict_stage1.py`, `run_stage2.py`, `predict_stage2.py`, `eval_ensemble.py`, `eval_fitseg.py`, `eval_error_analysis.py`, `feature_ext_report.py`, `experiment_bnd.py`, `probe_range_amplitude.py`, `probe_range_bias.py`, `probe_range_prob.py`, `tune_postprocess.py`, `sweep_decode.py`, `deploy_compare.py`, `report_by_asset.py`, `build_train_manifest.py`
- **Stock model**: `freeze_stock_test.py`, `build_stock_manifest.py`, `build_segment_dataset.py`, `train_stock_dense.py`, `train_stock_segment.py`, `eval_stock_model.py`, `predict_stock.py`
- **GT / labeling maintenance**: `gt_lint.py`, `gt_ceiling.py`, `gt_conflicts.py`, `gt_p1_audit.py`, `gt_rules_audit.py`, `gt_rules_apply.py`, `gt_normalize.py`, `gt_fix_endpoints.py`, `gt_leak_plan.py`, `gt_flipflop_plan.py`, `gt_apply_merges.py`, `gt_split_plan.py`, `gt_range_audit.py`, `gt_range_repair_eval.py`, `gt_range_apply_b.py`, `gt_range_wide_plan.py`, `gt_range_relabel.py`, `gt_range_split_plan.py`, `gt_cleanup_loop.py`, `ai_segment.py`, `stock_ceiling_threeway.py`, `validate_labels.py`
- **One-off / helpers**: `migrate_filenames.py`, `trim_raw_window.py`, `_*.py`

File names are always `<code>_<startYYYYMMDD>_<endYYYYMMDD>.csv`; one instrument may have several windows at once. `data/non_labelled/` holds raw data, `data/labelled/` finished labels, `data/in_progress/` unfinished labels, `data/candidates/` rebuildable pre-labels, `data/retired_raw/` archived raw data after completion; `data/.autosave/` and `data/.tmp/` hold drafts and backups. The stock model uses the same structure under `data/stock/`; unified and stock data, config and weights are fully isolated.

## 3. Stock-Only Model (v3, final 2026-12-21)

The stock-only model trains exclusively on A-shares / US stocks. Its data, settings (`config.stock.toml`), split (`data/stock/split_v3.json`) and artifacts (`artifacts/stock/`) are fully isolated from the unified model. Full development and tuning logs: [`docs/stock_model_results.md`](docs/stock_model_results.md) and [`stock_trend_plan.md`](stock_trend_plan.md).

### 3.1 Data and Split

- Corpus: `data/stock/labelled/` holds **134 label files / 48 symbols (A-share 24, US 24) / 9,443 segments / 96,979 trading days**, validation 0 error.
- Split v3: train **28 symbols / 82 windows / 5,751 segments**; dev **10 / 24 / 1,659**; test **10 / 28 / 2,033 / 20,064 trading days**. The test split is frozen in `data/stock/split_v3_test_freeze.json` and is no longer used for any selection.
- Isolation: raw data awaiting labels is in `data/stock/non_labelled/`, archives in `data/stock/retired_raw/`, candidates in `data/stock/candidates/`; the labeling entry point is `annotate_stock.bat` (sets `TRENDSEG_CONFIG=config.stock.toml`).
- `[assets].stocks` in `config.stock.toml` lists 37 A-share codes (12 added for v4); code classification and fetching routes are described in §5.5.
- Inventory (2026-12-21): `data/stock/non_labelled/` has 70 windows awaiting labels (22 existing + 48 new for v4); `retired_raw/` has 131.

### 3.2 Features

The stock model uses two feature sets, both controlled by `config.stock.toml`:

- **Dense CNN features (ext12, 12 dimensions)**: the unified model's 8 columns plus 4 stock-specific columns.
  - 8 columns: `log_nav_z`, `ret_z`, `ret5_z`, `std20`, `std60`, `ma20_gap`, `ma60_gap`, `dd60`
  - 4 columns: `dist_hi20` (`log(NAV_t / 20-day high)`), `dist_lo20` (`log(NAV_t / 20-day low)`), `amp20` (20-day log high-low range), `dd120` (`log(NAV_t / 120-day high)`)
  - Windows are 200 trading days, normalized with causal rolling 250-day z-scores by default (`[training].zscore_mode = "causal"`).
- **Segment classifier features (shape_v1, 49 dimensions)**: each segment is resampled to a 32-point relative path plus 17 shape statistics: `length`, `total_return`, `mean_return`, `std_return`, `skew_return`, `up_ratio`, `slope`, `slope_t`, `r2`, `max_drawdown`, `drawdown_pos`, `max_runup`, `runup_pos`, `max_gain`, `max_loss`, `autocorr1`, `log_length`.
- `scripts/build_segment_dataset.py` builds the segment samples: classes `up` / `down` / `range` / `mixed`; besides full segments it adds 2 subintervals per segment and equally many mixed negatives. Train 32,286 samples, dev 9,214 samples (including subintervals and mixed negatives).

### 3.3 Training Method

**Dense CNN (stock-only)**

- `scripts/train_stock_dense.py` reuses the same dilated CNN and training loop from `trendseg/model.py`, `trendseg/train.py` and `trendseg/train_data.py`, but reads only `data/stock/` and the v3 split as configured in `config.stock.toml`.
- Settings: hidden 64, dilations 1/2/4, window 200, stride 20, causal normalization; direction loss uses segment-equal weighting (`dir_weight_mode = "segment"`); stock dense `class_weight = [1, 1, 1.2]` (range slightly up-weighted); boundary supervision keeps the σ=0.75 Gaussian-soft target and `bnd_weight = 0.1`; decoding is dir_only (`boundary_weight = 0.0`).
- Training: Adam (`lr=1e-3`, `weight_decay=1e-4`), batch 16, at most 80 epochs, patience 8 on dev loss. Only seed0 is kept in the v3 final; the 3-seed baseline remains in `artifacts/stock/v3_baseline_3seed/`.
- Reproduce (needs `--i-know-this-trains` or `TRENDSEG_ALLOW_TRAIN=1`):

```bat
python -X utf8 scripts\train_stock_dense.py --seed 0 --i-know-this-trains
```

Defaults: `artifacts/stock/dense_seed0_params.npz` and `docs/stock_dense_baseline.json`.

**Segment classifier (HistGBDT)**

- Build the dataset first, then train the 4-class HistGBDT in `trendseg/segment_model.py` (sklearn `HistGradientBoostingClassifier`) on shape_v1 features.
- Final settings (hpA): `max_iter=450`, `learning_rate=0.045`, `max_leaf_nodes=31`, `min_samples_leaf=25`, `l2_regularization=2.0`; class weights `class_weight_mult = [1, 1, 1.6, 1]`; temperature calibration `T = 1.565`; length prior is a Gaussian over train segment lengths (`length_prior_sigma_days = 4.0`).
- The training guard is strict: **both** `TRENDSEG_ALLOW_TRAIN=1` and `--i-know-this-trains` are required.

```bat
python -X utf8 scripts\build_segment_dataset.py --splits train,dev
set TRENDSEG_ALLOW_TRAIN=1
python -X utf8 scripts\train_stock_segment.py --seed 0 --i-know-this-trains
```

Outputs: `artifacts/stock/segment_clf_seed0.pkl`, `.json` and `docs/stock_segment_results.json`.

**Hybrid DP (Option A)**

- The final setup combines dense seed0 + segment classifier seed0. The classifier emits up/down/range/mixed probabilities, and the hybrid DP merges them with dense daily directions and candidate cuts.
- Decode settings: `boundary_weight=4.0`, `direction_weight=7.0`, `segment_penalty=-7.0`, `merge_short_span=2`, `candidate_top_k=75`, `candidate_quantile=0.85`, `candidate_zigzag_threshold=0.04`, `candidate_extrema_window=5`, class bias (up/down/range) = (0/-0.3/+0.4), refine off; length-prior and segment-prior weights are 0.
- Evaluation:

```bat
python -X utf8 scripts\eval_stock_model.py --split dev
python -X utf8 scripts\eval_stock_model.py --split test
```

v3 tuning used dev only, and the final setting was evaluated on test once. The v2 107-window results and v1 backup remain in `docs/v2_final_107/` and `artifacts/stock/v1_backup/` (the v3 3-seed baseline is in `artifacts/stock/v3_baseline_3seed/`).

### 3.4 Results

| Model (v3 final) | dev F1@5 | test F1@5 | test direction agreement | test count ratio | test MAE |
|---|---:|---:|---:|---:|---:|
| dense seed0 (stock-only CNN, dir_only, ext12, range weight 1.2) | 0.7639 | **0.7777** | 0.7812 | 0.991 | 1.350 |
| Option A hybrid (dense seed0 + segment classifier seed0 + hybrid DP) | **0.7713** | **0.7783** | 0.7848 | 1.004 | 1.213 |

- Hybrid beats dense by **+0.0074** on dev and only **+0.0006** on test, missing the ">= dense baseline + 0.02" threshold; all other thresholds pass: F1@5 >= 0.65, direction agreement, A/US markets regress by no more than 0.05, count ratio 0.85–1.15, MAE lower than dense.
- Segment classifier dev: accuracy 0.6659, macro-F1 0.6897, mixed AUC 0.7878, ECE 0.1043 -> 0.0264, mixed recall 0.608 (below the initial 0.7 target).
- Conclusion for v3: **hybrid improves dev steadily, but its test gain over dense is tiny**; hybrid is kept as the final setting while dense remains the control.

### 3.5 Inference and v4 Progress

- CLI: `scripts/predict_stock.py` (`--code` / `--start` / `--end` or `--csv`; loads the final seed0 model from `artifacts/stock/` by default).
- GUI: `predict_stock_gui.bat` / `tools/predict_stock_gui.py`, supporting codes or CSV, NAV / log(NAV) display toggle, re-decode, export (creates `outputs/<code>_<start>_<end>/` by default) and `--selftest` (69 checks); the chart title shows "code name · price and predicted segments", with name lookup order `data/stock/symbol_names.json` -> `stock_record.csv` -> `annotation_batch_*.json` -> network (only when fetching is allowed).
- **v4 preparation (2026-12-21)**: 24 new symbols (A 12 / US 12) x 2 windows = **48 windows, 35,465 trading days**, fetched into `data/stock/non_labelled/` awaiting labels; `data/stock/annotation_batch_v4.json` is `ready_to_label`, `data/stock/split_v4_plan.json` is `awaiting_labels`. The 72-symbol quota is train 32 / 90 windows, dev 16 / 36, test 24 / 56; the clean v4 test is 14 new symbols / 28 windows. See [`stock_v4_plan.md`](stock_v4_plan.md).

## 4. Unified Model

The unified model trains indices, stocks and funds on one corpus; every instrument is an independent group at split time. It is completely separate from the stock-only model. The primary model is the **Stage 2 dilated CNN (3-seed average)**; Stage 1 GBDT and Stage 0 rule baselines serve as controls.

### 4.1 Data, Features and Split

- Corpus (2026-12-21 inventory): `data/labelled/` has **206 label files / 205 usable windows / 91 instruments (17 indices + 23 stocks/ETFs + 51 funds) / 6,851 segments**; windows are 164–756 trading days (median 512 ≈ 2 years) with 5–99 segments each. `data/non_labelled/` has 110 windows awaiting labels, `candidates/` 52 files, `retired_raw/` 208 files.
- `build_dataset()` (`window = 200`) yields **2,995 samples x 200 days x 8 features** (205 windows, 91 instruments; `018147_20230317_20231205` is only 164 days and is skipped for not fitting one window).
- 8 features (past-and-current information only): `log_nav_z` (log NAV), `ret_z` (daily log return), `ret5_z` (5-day cumulative log return), `std20` / `std60` (rolling std of daily returns), `ma20_gap` / `ma60_gap` (log NAV - log moving average), `dd60` (drawdown from the 60-day high).
- Normalization defaults to causal (`[training].zscore_mode = "causal"`, rolling 250-day z-score); `slice` (whole-window mean/std) contains future information and is only an optimistic control.
- Splits (`docs/train_manifest.json`, rebuilt 2026-12-14):
  - default `md5`: train 79 instruments / 168 windows, dev 4 / 12, test 8 / 25 (segment baseline 5,727 / 320 / 804).
  - `asset`: train 76 / 168, dev 5 / 11, test 10 / 26; index / stock / fund pools split independently, guaranteeing stocks in test and dev.
- Labels are validated by `trendseg/labeling.py`; data format and validation rules are in §5.2.

### 4.2 Model Routes

**Stage 0: rule baselines**

- All-range, 3-state HMM and rule-slope non-learning controls; test micro F1 on the older 135-window corpus is 0.000 / 0.335 / 0.392 respectively (`docs/baseline_stage0.json`). The real bar is beating the best Stage 0 baseline, not merely the trivial all-range floor.

**Stage 1: gradient-boosted trees (GBDT, control)**

- `sklearn.ensemble.HistGradientBoostingClassifier` with two independent classifiers:
  - Direction head: every day, 8 features -> up / down / range.
  - Boundary head: every edge (`t -> t+1`), 32 dimensions (`x_t` 8 + `x_{t+1}` 8 + delta 8 + abs delta 8) -> is this a cut.
- Settings: 120 trees, `learning_rate=0.1`, `max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"`, `random_state=0`. Direction samples keep supervised days only (boundary ±1 day and outside short segments excluded); boundary samples keep edges where both days are labeled.
- About 2 minutes to train, 1.78 MB model, artifact `artifacts/stage1_model.pkl`; rerun `scripts/run_stage1.py` (writes `docs/stage1_results.json` by default).
- v7 GT baseline: test F1 **0.585** (±5 days; dir_only 0.584, w0.5 0.585, w1.0 0.580), dev 0.536; count ratio about 1.5–1.6 (clear over-segmentation), and the boundary head barely helps. Its role is a cheap, interpretable floor control.
- Note: Stage 1 has not been rerun on the 2026-12-14 rule-fixed GT.

**Stage 2: dilated CNN (primary)**

- Architecture (`trendseg/model.py`, pure numpy, no PyTorch/TensorFlow):

```text
X (B, 200, 8)
 -> Conv1d(8->64,  k=5, dilation=1) + ReLU   sees +/-2 days
 -> Conv1d(64->64, k=5, dilation=2) + ReLU   cumulative +/-6 days
 -> Conv1d(64->64, k=5, dilation=4) + ReLU   cumulative +/-14 days
 -> residual: hidden = h3 + X @ res_w
 -> direction head 64->3 (per day) / boundary head 128->1 (per edge)
```

- Three dilated layers give a 29-day receptive field covering "a few days / a dozen days / a month"; the direction and boundary heads share the trunk. Convolutions use `im2col` through `sliding_window_view`; backprop and Adam are hand-written. One model is about 169 KB and takes about 0.07 s for 566 trading days.
- Loss (three terms): direction cross-entropy (`dir_weight_mode = "segment"`: each segment gets the same total weight, 1/L per day; the old `boost` mode multiplying segments ≤15 days by 2.0 remains selectable); boundary binary cross-entropy on Gaussian-softened targets (`bnd_target_sigma = 0.75`: true cut 1.0, neighbours 0.62, further 0.11), weight `bnd_weight = 0.1`; direction supervision is ignored within ±1 day of a boundary (`ignore_band_days = 1`).
- Training: Adam (`lr=1e-3`, `weight_decay=1e-4`), batch 16, at most 80 epochs, patience 8 on dev loss. One seed takes 9–15 minutes (CPU, measured on the 183-window corpus: 640–876 s).
- Three seeds (`--seed 0/1/2`) have independent init and shuffling; inference averages probabilities (direction softmax and boundary sigmoid each averaged) before the same DP decoder. Production uses the 3-seed average because it is steadier on the untouched dev set, not because it has the highest test F1. Single-seed test F1 can differ by 0.03.
- Decode (`trendseg/decode.py`): current deployment uses `boundary_weight = 0.0` (dir_only since 2026-12-14), `refine_band = 4`, `merge_short_span = 2`, `boundary_norm = "percentile"` (q70/q95), `seg_prior_weight = 0.0`. `[fitseg]` segment-level fit fusion is off by default.

### 4.3 Training and Reproducibility

- Settings come from `config.toml`; weights are named `artifacts/stage2_<mode>_seed{0,1,2}_params.npz` (`<mode>` from `[training].zscore_mode`, currently `causal`); `slice` variants are kept as controls. Inference loads the matching mode automatically.
- Stage 1 and Stage 2 training require `--i-know-this-trains` or `TRENDSEG_ALLOW_TRAIN=1`; `train.bat` handles this guard (refuses without permission).

```bat
python -X utf8 scripts\run_stage1.py --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 0 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 1 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 2 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\eval_fitseg.py
```

- Split fingerprint: `scripts/build_train_manifest.py` rebuilds `docs/train_manifest.json`; `trendseg/provenance.py` writes `git_head`, dataset and config sha256 into each npz meta for reproducibility.
- Other evaluation tools: `eval_fitseg.py` (model + fitseg / official decode), `eval_ensemble.py` (multi-seed probability average), `deploy_compare.py` (decode settings comparison), `eval_error_analysis.py` (error analysis), `report_by_asset.py` (per-asset aggregation).

### 4.4 Results and Limitations

| Setting | test F1 | dev F1 | Note |
|---|---:|---:|---|
| Stage 0 slope rule | 0.392\* | — | non-learning floor |
| Stage 0 HMM | 0.335\* | — | very low recall |
| Stage 1 GBDT (causal) | 0.585 | 0.536 | v7 GT; dir_only 0.584 / w0.5 0.585; count ratio ~1.5–1.6 |
| **Stage 2 3-seed average (causal, official decode)** | **0.6471** | **0.6603** | v7 GT; P 0.7282 / R 0.5823 / count ratio 0.909 / direction agreement 0.729 |
| Stage 2 + fitseg fusion (`[fitseg]`, off by default) | 0.6561 | 0.6216 | strong windows may get chopped |
| Stage 2 `slice` control (uses future info) | 0.6421 | 0.6962 | old boost weights; not deployable |
| Current deployment: old causal weights + dir_only, new GT (asset split) | 0.6804 | 0.6520 | test 26 windows; fund 0.643 / index 0.741 / stock 0.690 |

\* Stage 0 numbers were measured on the older 135-window corpus and are a floor reference only. The v7 GT baseline is the 2026-12-13 `md5` split with the official deployment setup; the new GT is the 2026-12-14 rule-fixed corpus (206 windows / 6,851 segments) with the `asset` split. The two are not directly comparable because corpus and decoding differ. Retraining three seeds after the 2026-12-14 rule fixes (asset split, not deployed) gave dir_only test 0.6840; current deployment still uses the old `artifacts/stage2_causal_seed*` weights.

- The main bottleneck of the production model is **range determination**, not cut placement: the 2026-12-14 error analysis shows 83% of test FNs correspond to <5% reversals, 74–87% of FP/FN distances are >=6 days, and 22.9% of matched cut pairs have different labels (almost all range↔up/down). Feature expansion, direction class weights, Tversky and similar levers were verified ineffective; the 8 features are saturated ([`docs/error_analysis_2026-12-14.md`](docs/error_analysis_2026-12-14.md), [`docs/error_analysis.md`](docs/error_analysis.md)).
- Provisional acceptance: boundary F1 (±5 trading days) >= 0.6, direction agreement >= 0.8, segment count within 30% of gold, and no individual test instrument may collapse.
- Deployment comparison and per-asset numbers: [`docs/deploy_dir_only_compare.md`](docs/deploy_dir_only_compare.md); asset-split rationale: [`docs/asset_split_eval.md`](docs/asset_split_eval.md).

### 4.5 Inference

- `predict_gui.bat` / `tools/predict_gui.py`: enter a code or CSV, switch between Stage 1 and Stage 2, tick "3-seed average", adjust the boundary weight and re-decode live, and export segment CSV, daily CSV, JSON and PNG to `outputs/<code>_<start>_<end>/`; missing local data is fetched via `navsource` (funds from Eastmoney, A-shares/HK from Tencent, US from Yahoo).
- CLI: `scripts/predict_stage2.py` (supports `--ensemble`), `scripts/predict_stage1.py`; programmatic call `predict_logic.infer(..., ensemble=True)`.

## 5. Manual Labeling Program

### 5.1 Entry Points and Workflow

`annotate.bat` opens the graphical launcher `annotate_gui.py` (the primary workflow):

1. Enter a code (fund / index / stock) and start/end dates. Whether a 6-digit code is a fund or a stock is decided by `[assets].stocks` in `config.toml` (`trendseg/navsource.py`).
2. "Fetch only": fetch and write into `data/non_labelled/` without opening the labeler; "Fetch and label": write first, then open the labeler for that window.
3. The list combines `non_labelled` and `in_progress` windows; one row per window, priority labelled > in progress > candidates only > raw missing. Double-click a row to label that window directly.
4. "Delete this window" only moves the raw NAV and candidate file into `.tmp` backups (`data/.tmp/deleted_raw/`, `deleted_candidate/`, `deleted_in_progress/`); it does not really delete. For an in-progress row only the progress file moves; raw NAV and finished labels stay.
5. In the labeler: `Ctrl+S` saves progress to `data/in_progress/` (overwritable, not reviewed); `Ctrl+E` finishes and closes, running full validation first; on errors it lists them and stays open without writing or deleting; on success it writes `data/labelled/`, and the launcher runs `scripts/validate_labels.py` to confirm 0 errors before archiving raw NAV to `data/retired_raw/` and clearing progress/drafts.
6. `Ctrl+Q` quits (asks first on unsaved changes).

Other entry points:

- `annotate_stock.bat`: sets `TRENDSEG_CONFIG=config.stock.toml` and calls the same `annotate.bat`; labels are isolated in `data/stock/labelled/`.
- `annotate_cli.bat`: the legacy `annotate.py` command-line Q&A flow; the launcher is the primary workflow.
- Review suspicious segments: the launcher's review button uses `scripts/gt_conflicts.py`, writes `data/.tmp/gt_conflicts.json`, and opens the labeler per segment.

### 5.2 Data Formats and Validation

**Raw NAV file** (`data/non_labelled/*.csv`, UTF-8 with BOM):

```csv
Date,NAV,DailyReturn
2024-04-01,2.449,0.51
```

- `NAV` is cumulative NAV (Eastmoney `Data_ACWorthTrend`) or adjusted exchange closing price for stocks/indices; `DailyReturn` is a percentage (`0.51` = +0.51%), computed from NAV; the first row may be empty.
- Always three columns `Date,NAV,DailyReturn`; funds use Eastmoney cumulative NAV, A-shares/HK Tencent, US Yahoo (see §5.5).

**Label file** (`data/labelled/*.csv`):

```csv
fund,start_date,end_date,label,scale,source,note
000369,2013-12-10,2024-08-29,up,main,human,
```

- `label` ∈ `up` / `down` / `range`; `scale` ∈ `main` (only one in use) / `sub`; `source` ∈ `model` / `model_ok` / `human` / `human_edited` / `deleted`; `note` may be empty.
- Segment conventions: no gaps, both ends inclusive, turning point = next segment's start. `data/in_progress/*.csv` has the same format but is not finished.

**Validation rules** (`validate()` in `trendseg/labeling.py`, parameters from `config.toml`):

| Level | code | Condition |
|---|---|---|
| error | `empty` / `bad_enum` / `bad_date` | No rows, invalid enum, or date is not a trading day of that instrument (missing columns raise `ValueError` in `load_labels()`) |
| error | `reversed` / `overlap` / `gap` | Start after end, overlap with previous segment, gap before the next day |
| error | `incomplete` | `main` does not cover the whole history (first segment does not start on day one or last does not reach the last day) |
| error | `too_short` | `up`/`down` shorter than `min_len` (`main` = 5 days, `sub` = 5 days but not enabled); `range` is not checked |
| error | `label_endpoint` | `up` but `NAV_end <= NAV_start`; `down` but `NAV_end >= NAV_start` |
| warn | `short_advice` | `up`/`down` 10–19 days (`warn_len = 20`, recommends >= 20 days) |
| warn | `range_wide` | `range` but endpoint move > `range_tol_log` (0.05) |
| warn | `segment_long` / `too_many` / `flip_flop` | One segment > 50% of history / > 12 segments per year / adjacent same-label segments should merge |

### 5.3 Labeler Operation

The labeler is implemented in `tools/labeler.py` with pure logic in `tools/labeler_logic.py`; `F1` shows the shortcut help at any time. The left side shows the full-history price chart with segment bands, the lower plot shows a zoomed window (about 30 trading days before and after the cursor), and the right side lists segments. Typical flow: drag boundaries with the mouse, `s` splits at the cursor, `m` merges, `1/2/3` change the label, `p`/`a` accept, and `Ctrl+E` finishes.

### 5.4 Keyboard Shortcuts and Colors

| Category | Keys | Action |
|---|---|---|
| Segment | `↑` / `↓` | Previous / next segment (table selection follows) |
| Segment | `Ctrl+←` / `Ctrl+→` | Previous / next segment |
| Segment | Mouse click on plot | Move the cursor to the nearest trading day and select that segment |
| Cursor | `←` / `→` | Move the cursor one trading day (decides where a split lands) |
| Boundary | `[` / `]` | Move the selected segment's start back / forward one day |
| Boundary | `Shift+[` / `Shift+]` | Move the selected segment's end back / forward one day |
| Boundary | Drag dashed line | Move a boundary directly with the mouse |
| Label | `1` / `2` / `3` | Set up / down / range |
| Label | "Current label" dropdown | Label used when drag-selecting a new segment |
| Split | `s` or double-click | Cut at the cursor day |
| Split | Drag-select | Drag a range to create a new segment directly |
| Split | `m` | Merge the selected segment with the next one |
| Split | `x` | Delete the selected segment; neighbors join |
| Accept | `p` / `a` | Accept this segment / accept all segments in the window |
| Undo | `u` or `Ctrl+Z` | Undo the last step (up to 50 steps) |
| File | `Ctrl+S` | Save progress to `data/in_progress/` |
| File | `Ctrl+E` | Finish and close (writes `labelled` only after validation) |
| File | `Ctrl+D` | Reload the autosaved draft |
| File | `n` / `b` | Next / previous window |
| File | `L` | Load existing labels for this window |
| File | `Ctrl+Q` | Quit |
| View | `Ctrl+0` | Reset the timeline to full history |
| View | `F11` | Toggle full screen |
| View | `F1` | Help |
| View | Mouse wheel | Zoom the timeline around the cursor day |
| View | `Shift` + wheel | Pan the timeline left/right |

| Label | Hex | Note |
|---|---|---|
| `up` | `#b53d4c` | red |
| `down` | `#257445` | green |
| `range` | `#7f8c8d` | gray |

Band opacity: full-history plot 0.22, selected segment 0.30; zoomed plot 0.18 unselected, 0.32 selected.

### 5.5 Command Line, Data Fetching and GT Maintenance

**Labeler and batch tools**

```bat
python -X utf8 tools\labeler.py --list
python -X utf8 tools\labeler.py --next
python -X utf8 tools\labeler.py --fund 016452 --start 2024-01-02 --end 2026-12-03
python -X utf8 tools\labeler.py --fund 016452 --source candidates
python -X utf8 tools\labeler.py --fund 016452 --selftest
python -X utf8 scripts\fetch_nav.py 016452 --start 2024-01-02 --end 2026-12-03
python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05
python -X utf8 scripts\make_candidates.py --fund 016452
```

`--source` accepts `auto` (default: labelled -> in_progress -> candidates -> blank), `blank`, `labelled`, `progress`, `candidates`; `--label-dir PATH` writes labels/drafts elsewhere (default `data/labelled`), used for blind labeling and ceiling sampling.

**Stock daily bars (A-shares / HK / US)**

```bat
python -X utf8 scripts\fetch_stock.py 600519 --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py 00700 --windows plan
python -X utf8 scripts\fetch_stock.py AAPL --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py usAAPL US.MSFT SPY --dry-run
python -X utf8 scripts\fetch_stock.py --list-record
```

| Market | Accepted input | Internal code | Filename code | `source` |
|---|---|---|---|---|
| A-share | `600519` / `sh600519` / `SH600519` | `SH600519` | `600519` | `tencent` |
| HK | `00700` / `hk00700` | `HK00700` | `00700` | `tencent` |
| US | `AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` | `US.AAPL` | `AAPL` | `yahoo` |

- US stocks use only the Yahoo Finance chart API (`urllib`, no extra dependency); Eastmoney and Tencent US klines were measured as unusable. `--adjust hfq` (default, backward) / `qfq` (forward) / `none` (unadjusted). US mapping: `hfq` = Yahoo `adjclose` (split + dividend adjusted, always positive); `qfq` = Yahoo `close` (already split-adjusted, excludes dividends); `none` = restore historical raw traded prices (fake huge drops across split dates). The fetch layer errors on any `NAV <= 0`.
- Internal code: US has a `US.` prefix (stripped in filenames); code rule `^[A-Z][A-Z0-9.\-]{0,9}$`, purely numeric rejected. Filenames use the actual first/last trading day; full-history cache is `data/.cache/stock/<code>_<adjust>.csv`; fetch records are `data/stock_record.csv`, keyed by `(code, adjust, start, end)`, and re-fetching the same key overwrites that row.
- Integration with labeling/inference entries: the GUI fetch, `annotate.py --fetch/--refetch` and `predict_logic` all route through `trendseg/navsource.py` (`[assets].stocks` or alphabetic shape -> exchange data, otherwise -> Eastmoney fund) and always convert to the filename code, so one instrument is never split across two codes.

**GT ceiling sampling and maintenance**

- Protocol and interpretation: [`docs/gt_ceiling_protocol.md`](docs/gt_ceiling_protocol.md); blind labels always go to `data/gt_ceiling/labels/` and never overwrite real GT in `data/labelled/`.

```bat
python -X utf8 scripts\gt_ceiling.py sample
python -X utf8 scripts\gt_ceiling.py list
python -X utf8 scripts\gt_ceiling.py launch
python -X utf8 scripts\gt_ceiling.py score
```

- 2026-12-14 full-corpus lint (`gt_lint.py`): 0 errors, 205 files with warnings; 3,544 warnings (`short_advice` 3,370, `too_many` 164, `range_wide` 7, `flip_flop` 2, `segment_long` 1); 759 leak segments; `gt_rules_audit.py` leaves 258 findings needing humans (R4 251 / R3 7 / R5 1 / R6 2), 0 auto-fixable.
- Every batch modification leaves `<filename>.csv.<kind>bak` (ignored); rollback = copy the `.bak` back. Rule-fix backups are in `data/.tmp/gt_rules_backup_<UTC>/` (see [`docs/gt_rules_apply.md`](docs/gt_rules_apply.md)).

| Tool | Purpose |
|---|---|
| `gt_lint.py` | Full-corpus lint (error / warn / leak), JSON output |
| `gt_ceiling.py` | Blind-label ceiling sampling and scoring |
| `gt_conflicts.py` | Suspicious segments: endpoint contradiction or overshoot; opens the labeler per segment |
| `gt_p1_audit.py` / `gt_leak_plan.py` | Leak grading and split plan / apply |
| `gt_flipflop_plan.py` / `gt_apply_merges.py` / `gt_split_plan.py` | Adjacent same-direction detection, merging and high-risk splitting |
| `gt_rules_audit.py` / `gt_rules_apply.py` | Granularity rule audit (R1–R6) and auto-fix (`--apply` / `--restore`) |
| `gt_range_audit.py` / `gt_range_repair_eval.py` / `gt_range_apply_b.py` | Range amplitude audit, repair evaluation, class-B fixes |
| `gt_range_wide_plan.py` / `gt_range_relabel.py` / `gt_range_split_plan.py` | Over-wide range relabeling and oversized-range split suggestions (suggestions only) |
| `gt_cleanup_loop.py` | Iterate `range_wide` cleanup to convergence (plan -> relabel -> split -> lint) |
| `build_train_manifest.py` | Rebuild training-split fingerprint `docs/train_manifest.json` |

### 5.6 Environment and Tests

**The project environment is the conda env `machine_learning`** (Python 3.12). The `python` on `PATH` is a different 3.10 install and is not switched automatically; use the entry points above, or run manually with that env's Python and put `Library\bin` first in `PATH`:

```bat
set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_core.py
```

Without `Library\bin` first, numpy's BLAS fails to load and the process vanishes silently (exit -1066598273); the `trendseg` package bootstraps this itself, but standalone scripts should still set `PATH`. `.vscode/settings.json` sets the default interpreter and terminal `PATH`.

| Entry point | Purpose |
|---|---|
| `.vscode/settings.json` | VS Code/Cursor default interpreter and terminal `PATH` |
| `run_tests.bat` | Runs every `tests\test_*.py` (custom check collector, not pytest) |
| `train.bat` | Training entry point (pinned Python; checks `TRENDSEG_ALLOW_TRAIN=1` first) |
| `annotate.bat` / `annotate_stock.bat` | Labeling GUI |
| `predict_gui.bat` / `predict_stock_gui.bat` | Inference GUI |

- Tests: 38 suites, all exit 0 measured 2026-12-21; the stock GUI `--selftest` has 69 checks.
- Direct dependencies: `requirements.txt` (numpy / pandas / matplotlib / scikit-learn; Python >= 3.11 for `tomllib`). `trendseg/model.py` and `trendseg/train.py` intentionally depend on numpy only (hand-written forward/backward and Adam) and do not import torch.

### 5.7 Known Limitations

- Known GT limits: 759 leak segments (same-direction continuation inside strong reversals, which the model cannot learn), 258 rule findings needing human review, 3,370 short segments (5–19 days) warned but not individually reviewed; another 85 `source=model` segments (candidate drafts) have not been confirmed per segment.
- `annotate.py` (legacy CLI) and `annotate_gui.py` still share some duplicated logic; kept for now, not merged.
- [`docs/fund_analyzer_整合開發說明.md`](docs/fund_analyzer_整合開發說明.md) still needs syncing with the new multi-window filename contract.
- The v4 stock batch (48 windows) is not labeled yet; quota and lists are in §3.5 and [`stock_v4_plan.md`](stock_v4_plan.md).

## 6. License

This project is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

- **What you may do**: use, modify and distribute it freely, including commercially and in private derivative works, provided you keep the copyright/license notices and a copy of `LICENSE`, mark files you changed, and, if a `NOTICE` file is distributed, retain its attribution notices.
- **Patents**: section 3 of Apache-2.0 grants an express patent license; it terminates if you bring patent litigation against the project or its contributors.
- **Not covered**: NAV and market data under `data/` fetched from third parties (Eastmoney, Tencent, Yahoo, akshare, ...) is subject to those sources' own terms and is not covered by this license; check before redistributing. Hand labels in `data/labelled/*.csv` and model weights under `artifacts/` are released with the code under Apache-2.0; you may re-license them if you prefer.
- **Disclaimer**: this is a research/tooling project. Segment and direction outputs are statistical inferences and **not investment advice**; data may be delayed or wrong.
