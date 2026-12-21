**English** · [繁體中文](README.md)

---

# trends_recogniser

A **trend segmentation labeling** project for fund NAV curves: it splits a NAV history into consecutive segments of "uptrend / downtrend / sideways range" and marks the turning points. The output is segmented label data ready for machine-learning training.

**This is a standalone project**: it was conceptually inspired by NAV event detection in `fund_analyzer`, but it is not a sub-project of it and does not depend on its code or data formats. It installs, runs and ships on its own; the only contact point is the optional integration described in `docs/fund_analyzer_整合開發說明.md`.

The goal is not trading signals but an objective description of "what trend is this fund in during this stretch". The inspiring z-score event detection in `fund_analyzer` catches only 1–11 trading-day spikes, not 1–5 month trends; this project works at the latter scale.

## 1. Core Design Decisions (read this first; everything below follows from it)

| Decision | Content | Why |
|---|---|---|
| Task form | **Dense per-day classification** (temporal segmentation), not "cut a window → predict one label" | If the input window is the segment and the output is its label, the model only has to learn `sign(NAV_end − NAV_start)`; and at inference time the segment end is still unknown, so such training cannot answer "what is this stretch doing now" |
| Inference mode | **Offline (retrospective)** first: the whole history is visible, Viterbi global decoding | You want "segment correctly when reviewing", not "predict tomorrow" |
| Scale | Main segments `main`: `up`/`down` at least **5** trading days (5–19 days only a warning; lowered from 10 on 2026-12-09, also the floor for manual labeling), `warn_len = 20`; `range` is never length-checked. Sub-segments `sub`: at least 5 days, **not enabled yet** | The ML model only learns "up" and "down", so the minimum length constrains only those two; `range` is the directionless residue and even one day is legal |
| Direction check | `up` but `NAV_end <= NAV_start`, or `down` but `NAV_end >= NAV_start` → **error** (`label_endpoint`), blocked by `Ctrl+E` | A label opposite to the endpoint direction is simply wrong and must not enter the training data |
| Series handling | Always **log(NAV)**, never raw NAV | Removes level drift and makes price moves additive and comparable |
| Range test | Endpoint move `abs(Δlog) <= 0.05` → `range`; otherwise the sign decides `up` / `down`; **a human may override** | Endpoint-only tests mistake "spike then fall back" for a range, so the machine only suggests |
| Segment conventions | ① no gaps (next start = first trading day after previous end) ② inclusive of both ends ③ a turning point = the next segment's start | Lets the file validate itself without a separate coordinate system |
| Intra-segment shocks | Not part of segmentation training; a separate `shock` layer later | A single −4% day inside an uptrend does not change "this stretch is up" |
| Label source | The `source` column records `model / model_ok / human / human_edited / deleted` | The most valuable column in the dataset: it records where the pre-labeler was wrong and whether a human actually intervened |

## 2. Directory Layout

```
trendseg/                 pure computation layer (no GUI; network access confined to fetch)
  dataio.py               data directory constants, filename rules, loading/cropping/archiving
  fetch.py                fetch Eastmoney cumulative NAV (Data_ACWorthTrend) + akshare fallback
  labeling.py             label-file schema, load/save, validate() rules
  prelabel.py             pre-labeler: 3-state HMM + binary segmentation + multi-window slope rules, ensembled
  window.py               labeling windows (DEFAULT_START = 2024-01-01)
  train_data.py           features (8 columns) / dataset building / loose-labels supervision masks
  train.py                numpy hand-written CNN training loop (Adam, early stopping)
  model.py                numpy hand-written forward/backward (dilated convolution, two heads)
  decode.py               DP segmentation decoding (optional segment-level fit cuts)
  fitseg.py               segment-level linear-fit cuts (optional; `[fitseg]` off by default)
  eval.py                 boundary/direction metrics (±tol, micro/macro)
  baseline.py             Stage 0 control and fixed splits
stock_common.py         stock model shared helpers: config.stock, window loading, manifest entries
stock_split.py          stock-only symbol-disjoint split (A/US stratified, frozen v3)
stock_eval.py           stock evaluation: dense predictions, hybrid evaluation, per-market/tol aggregation
segment_features.py     segment shape features (shape_v1: resampled path + return/slope/vol/drawdown)
segment_dataset.py      segment sample dataset (positives + mixed negatives + length/symbol groups)
segment_model.py        HistGBDT segment classifier, temperature calibration, save/load, ensemble
segment_decode.py       hybrid DP segment decoding (candidates + classifier scores + boundary + refine + merge)
  provenance.py           training fingerprint (git_head / dataset / config sha256)
tools/
  labeler.py              labeling GUI (tkinter + matplotlib), with --list/--next/--source/--raw/--label-dir/--conflicts/--selftest
  labeler_logic.py        pure functions: split/merge/move/validate, colors and help text; unit-testable
  tooltip.py              toolbar tooltip strings
  predict_logic.py        pure logic behind the inference GUI: CSV parsing, model inference, summaries (unit-testable)
  predict_gui.py          inference GUI (tkinter + matplotlib), with --selftest
  predict_stock_logic.py  pure logic for stock v3 inference: dense boundary/direction + segment classifier + hybrid DP (unit-testable)
  predict_stock_gui.py    stock v3 inference GUI (same workflow as predict_gui, loads artifacts/stock), with --selftest
annotate_gui.py           graphical launcher: fetch, fetch-and-label, review suspicious segments, list, delete-this-window
annotate_gui_logic.py     pure logic for the launcher (list union, status, delete/move)
annotate.py               legacy command-line Q&A flow (CLI)
annotate.bat              double-click entry (= annotate_gui.py); annotate_gui.bat is identical
annotate_cli.bat          legacy CLI entry (= annotate.py)
predict_gui.bat           double-click entry for the inference GUI (= tools/predict_gui.py)
predict_stock_gui.bat     double-click entry for the stock v3 inference GUI (= tools/predict_stock_gui.py)
scripts/
  fetch_nav.py            batch NAV fetching (--start/--end/--refresh/--full)
  fetch_index.py          batch index fetching (Tencent)
  fetch_stock.py          stock daily bars (A-shares / HK / US; --adjust/--record/--windows plan)
  fetch_windows.py        batch-fetch multiple windows from a list
  make_candidates.py      generate pre-label candidate files
  plan_train_windows.py   plan windows for additional labeling
  run_baseline.py         Stage 0 baseline measurement (all-range / HMM / rule slope)
  run_stage1.py           Stage 1 feature-model measurement (direction HGB + boundary HGB + DP)
  predict_stage1.py       predict unlabeled windows with the trained Stage 1 model
  run_stage2.py           Stage 2 network training/evaluation (pure numpy CNN + DP, multi-seed)
  predict_stage2.py       predict unlabeled windows with the trained Stage 2 model
  eval_ensemble.py        ensemble evaluation (probability average across seeds)
  eval_fitseg.py          segment-level fit cuts / fused decoding evaluation (test/dev comparison)
  eval_error_analysis.py  error analysis (signed offsets, missed-reversal depth, label confusion, by asset)
  feature_ext_report.py   feature-extension experiment report
  sweep_decode.py         decode parameter sweep (segment-count prior / boundary weight, etc.)
  deploy_compare.py       deployed decode comparison (config default vs dir_only)
  report_by_asset.py      aggregate results by asset class (index/stock/fund)
  build_train_manifest.py rebuild the training split fingerprint `docs/train_manifest.json`
  gt_lint.py              full-corpus GT lint (error / warn / leak)
  gt_ceiling.py           blind-label ceiling sampling (sample/list/launch/score)
  gt_conflicts.py         GT suspicious-segment list and per-segment review
  gt_rules_audit.py       GT granularity rule audit (R1–R6)
  gt_rules_apply.py       GT granularity rule auto-fix (--apply / --restore)
  gt_normalize.py         GT internal structure normalization (re-cut by rules)
  gt_p1_audit.py          leak grading + stratified sampling (manual review)
  gt_leak_plan.py         leak split plan / apply
  gt_flipflop_plan.py     adjacent same-direction segment detection (applied with gt_apply_merges.py)
  gt_range_audit.py       range amplitude audit / repair evaluation
  gt_range_apply_b.py     apply class-B range fixes
  gt_range_wide_plan.py   over-wide range detection (re-labeled with gt_range_relabel.py)
  gt_range_split_plan.py  split suggestions for oversized-amplitude segments (suggestions only)
  stock_ceiling_threeway.py three-way comparison for 10 blind-labeled stock windows (human / model / GT)
  validate_labels.py      validate label files (human-readable conclusions)
  migrate_filenames.py    old naming → new naming (one-off)
  trim_raw_window.py      crop an over-wide raw file to a given range (one-off tool)

data/
  non_labelled/           raw NAV awaiting labeling (<code>_<startYYYYMMDD>_<endYYYYMMDD>.csv)
  labelled/               finished labels (same naming, one file per window)
  in_progress/            in-progress labels (Ctrl+S writes here; overwritable, not reviewed)
  candidates/             machine pre-label candidates (rebuildable, not a source of truth)
  retired_raw/            raw NAV archived after Ctrl+E (name clashes get a _1 suffix)
  .autosave/              labeling drafts (reloaded with Ctrl+D)
  .tmp/backup_raw/        backups taken before re-fetching overwrites a file
  .tmp/rename_backup/     backups taken before renaming
tests/                    38 test files, each runnable independently (incl. stock/segment tests)
docs/
  fund_analyzer_整合開發說明.md   optional integration note (not needed to run this project)
labeling_spec.md          labeling spec (scales, conventions, validation rules, pilot flow)
config.toml               single source of parameters (scales, tolerances, pre-label settings)
requirements.txt          direct dependencies (numpy / pandas / matplotlib; Python ≥ 3.11)
```

File names are always `<code>_<startYYYYMMDD>_<endYYYYMMDD>.csv`; one instrument may have several windows at once (for example `018147` has both a 2023 and a 2024 window).

## 3. Data Formats

**NAV file** (`data/non_labelled/*.csv`, UTF-8 with BOM)

```
Date,NAV,DailyReturn
2024-04-01,2.449,0.51
```

- `NAV` is always the **cumulative NAV** (Eastmoney `Data_ACWorthTrend`). Early versions used unit NAV, which produced fake gaps on dividends/splits; all data has been converted.
- `DailyReturn` is a percentage (`0.51` = +0.51%), computed from the cumulative NAV; the first row may be an empty string.
- The three columns are fixed as `Date,NAV,DailyReturn`.

**Label file** (`data/labelled/*.csv`)

```
fund,start_date,end_date,label,scale,source,note
000369,2013-12-10,2024-08-29,up,main,human,
```

- `label` ∈ `up` / `down` / `range`
- `scale` ∈ `main` (the only one in use) / `sub`
- `source` ∈ `model` / `model_ok` / `human` / `human_edited` / `deleted`
- `note` may be empty; use it to record anomalies inside a segment

**Validation rules** (`validate()` in `trendseg/labeling.py`, parameters from `config.toml`)

| Level | code | Condition |
|---|---|---|
| error | `empty` / `bad_enum` / `bad_date` | No rows, invalid enum value, date is not a trading day of that fund (missing columns raise `ValueError` in `load_labels()`, not an error code) |
| error | `reversed` / `overlap` / `gap` | Start after end, overlap with the previous segment, gap before the next trading day |
| error | `incomplete` | `main` does not cover the whole history (first segment does not start on day one, or last segment does not reach the last day) |
| error | `too_short` | `up`/`down` shorter than `min_len` (`main` = 5 days, lowered from 10 on 2026-12-09; `sub` = 5 days, not yet enabled); `range` is not checked |
| error | `label_endpoint` | `up` but `NAV_end <= NAV_start`; `down` but `NAV_end >= NAV_start` |
| warn | `short_advice` | `up`/`down` of length 10–19 days (`warn_len = 20`, recommends ≥ 20) |
| warn | `range_wide` | `range` but the endpoint move > `range_tol_log` (0.05) |
| warn | `segment_long` / `too_many` / `flip_flop` | One segment > 50% of history / > 12 segments per year / adjacent same-label segments should merge |

`data/in_progress/*.csv` uses the same format and naming as label files but is not final (`Ctrl+S` creates it, `Ctrl+E` clears it); it is never treated as a finished label.

## 4. Usage

### Graphical entry point (primary usage)

Double-click `annotate.bat` (or `annotate_gui.bat`):

1. Enter a fund / index / stock code (for example `016452`, `SH000001`, `600519`, `AAPL`), a start date and an end date.
   Funds use Eastmoney cumulative NAV; stocks and indices use Tencent (A-shares) / Yahoo (US) daily bars. Whether a 6-digit code is a fund or a stock is decided by `[assets].stocks` in `config.toml` (see `trendseg/navsource.py`).
2. `只抓取` (fetch only): fetch NAV → write into `data/non_labelled` → do not open the labeler
   or `抓取並標注` (fetch and label): same, but open the labeler for that window right after writing
3. In the labeler, drag boundaries with the mouse, press `s` to split, `m` to merge, `1/2/3` to change labels
4. `Ctrl+S` = **save progress**: writes only to `data/in_progress/`, overwritable, not counted as reviewed
5. `Ctrl+E` = **finish and close**: runs the full validation first (including the `raw_data_span` / `retire_blockers` pre-checks); on any error it pops a dialog listing each one and stays in the window, **writing no file and deleting none**; on success it writes `data/labelled/`, archives the raw NAV into `data/retired_raw/`, clears progress and drafts, then closes
6. `Ctrl+Q` = leave immediately (asks first if there are unsaved changes)

You can also **double-click any row** in the list to label that window without fetching first; the list shows both `non_labelled` windows and `in_progress` windows (one row per window, status priority: labelled > in progress > candidates only > raw missing). "Delete this window" at the bottom moves the raw NAV (and candidate file) into a `.tmp` backup rather than truly deleting it; for an "in progress" row it moves only the progress file, leaving the raw NAV and finished labels untouched.

### Keyboard shortcuts (complete list; `F1` shows it any time)

| Category | Keys | Action |
|---|---|---|
| Segment | `↑` / `↓` | Previous / next segment (the table selection follows) |
| Segment | `Ctrl+←` / `Ctrl+→` | Previous / next segment (equivalent to `↑`/`↓`, more intuitive direction) |
| Segment | Mouse click on plot | Move the cursor to the nearest trading day and select that segment |
| Cursor | `←` / `→` | Move the cursor one trading day back / forward (decides where a split lands) |
| Boundary | `[` / `]` | Move the selected segment's start back / forward one day |
| Boundary | `Shift+[` / `Shift+]` | Move the selected segment's end back / forward one day |
| Boundary | Drag the dashed line | Move a boundary directly with the mouse (works on both plots) |
| Label | `1` / `2` / `3` | Change to up / down / range |
| Label | "Current label" dropdown | Sets the label used when drag-selecting a new segment |
| Split | `s` or double-click | Cut at the cursor day |
| Split | Drag-select | Drag a range to create a new segment directly |
| Split | `m` | Merge the selected segment with the next one |
| Split | `x` | Delete the selected segment; neighbors join up |
| Accept | `p` / `a` | Accept this segment / accept all segments in the window |
| Undo | `u` or `Ctrl+Z` | Undo the last step (up to 50 steps) |
| File | `Ctrl+S` | Save progress to `data/in_progress/` |
| File | `Ctrl+E` | Finish and close (writes `labelled` only after validation passes) |
| File | `Ctrl+D` | Reload the autosaved draft |
| File | `n` / `b` | Next / previous window |
| File | `L` | Load this window's existing labels |
| File | `Ctrl+Q` | Quit |
| View | `Ctrl+0` | Reset the timeline to the full history |
| View | `F11` | Toggle full screen |
| View | `F1` | Help |
| View | Mouse wheel | Zoom the timeline around the cursor day |
| View | `Shift` + wheel | Pan the timeline left/right |

### Colors

| Label | Hex | Note |
|---|---|---|
| `up` | `#b53d4c` | red |
| `down` | `#257445` | green |
| `range` | `#7f8c8d` | gray |

Band opacity: full-history plot 0.22, selected segment 0.30; zoomed plot 0.18 for unselected, 0.32 for selected.

### Command line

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

`--source` accepts `auto` (default: labelled → in_progress → candidates → blank), `blank`, `labelled`, `progress`, `candidates`.
`--label-dir PATH` writes labels/drafts to another directory (default `data/labelled`), used for blind labeling and ceiling sampling.

### GT ceiling sampling (blind labeling → segment-boundary F1 ceiling)

```bat
python -X utf8 scripts\gt_ceiling.py sample   :: stratified 30 windows (10 each: index/stock/fund)
python -X utf8 scripts\gt_ceiling.py list     :: check progress
python -X utf8 scripts\gt_ceiling.py launch   :: open labeler per window for blind labeling (--source blank)
python -X utf8 scripts\gt_ceiling.py score    :: compute ceiling → docs\gt_ceiling_results.json
```

Why: the leak candidates from `gt_lint.py` (759 segments measured 2026-12-14; the old 660 are in `docs/gt_p1_audit.md`) imply a "semantic ceiling", but there was no number for it.
Blind labels always go to `data/gt_ceiling/labels/`, **never overwriting the real GT in `data/labelled/`**,
so no backup/restore is needed. Protocol and interpretation are in `docs/gt_ceiling_protocol.md`.

### Stock daily bars (A-shares / HK / US)

```bat
python -X utf8 scripts\fetch_stock.py 600519 --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py 00700 --windows plan
python -X utf8 scripts\fetch_stock.py AAPL --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py usAAPL US.MSFT SPY --dry-run
python -X utf8 scripts\fetch_stock.py --list-record
```

Positional arguments may mix all three markets; they are normalized internally:

| Market | Accepted input | Internal code | Filename code | `source` |
|---|---|---|---|---|
| A-share | `600519` / `sh600519` / `SH600519` | `SH600519` | `600519` | `tencent` |
| HK | `00700` / `hk00700` | `HK00700` | `00700` | `tencent` |
| US | `AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` | `US.AAPL` | `AAPL` | `yahoo` |

- **US data source**: Yahoo Finance chart API (`urllib`, no extra dependency) —
  `https://query1.finance.yahoo.com/v8/finance/chart/AAPL?period1=0&period2=9999999999&interval=1d&events=div%2Csplit`.
  One request returns the full history; the range is cropped in Python. **Both Eastmoney and Tencent fail, measured**: (1) Eastmoney's
  push2his kline path is completely cut off on this machine — quote endpoints on the same host return JSON, but kline
  returns `Remote end closed connection` regardless of parameters; (2) Tencent's fqkline is the A-share/HK endpoint and US
  is broken — `count=640` returns 2 rows, `count=3000` returns empty, and a date range returns 1 row.
  So `fetch_us.py` only uses Yahoo; a non-empty `chart.error` or empty `chart.result` is always an error.
- **Code format**: `US.` prefix (stored internally as `US.AAPL`), stripped in file names (`AAPL_*.csv`).
  Rule: after stripping the prefix it must match `^[A-Z][A-Z0-9.\-]{0,9}$`; purely numeric codes are rejected (they are A-shares/HK).
  Yahoo's own US tickers use hyphens (`BRK-B`); dotted forms (`BRK.B`) are not found, and the error message says so.
- **Adjustment**: `--adjust hfq` (default, backward adjustment) / `qfq` (forward) / `none` (unadjusted).
  US mapping: `hfq` = Yahoo `adjclose` (adjusted for splits and dividends; the last day equals the raw close and earlier
  days are scaled up, **always positive**); `qfq` = Yahoo `close` (Yahoo's `close` is **already split-adjusted**; measured
  AAPL 2014-06-05 `close` is 23.12 while the actual traded close was 647.35 = 23.12 × 28 (7:1 and
  4:1 splits), so there is no second split adjustment; it only lacks dividends); `none` = multiply `close`
  by the subsequent split factors to restore the actual traded price — this creates fake huge single-day drops across
  split dates (AAPL 2014-06-09 7:1 split looks like −85%), so split checks must use `hfq` / `qfq`.
  **Why forward adjustment can go negative**: that is Eastmoney `fqt=1` behavior — it scales early
  prices by later splits/rights issues, and high-dividend, long-history stocks get pushed below 0 (measured AAPL 1990-01-02 = −10.55,
  `sh600519` 2001-08-27 = −312.68); negative prices cannot be log-transformed, and trend segmentation is out of the question. Yahoo does not
  have this problem, but the fetch layer still errors on any `NAV <= 0` and the message says "use --adjust hfq instead".
- **File names and cache**: file names never include the market prefix and use the actual first/last trading day (`data/non_labelled/AAPL_20100104_20121231.csv`); the full-history cache is `data/.cache/stock/<code>_<adjust>.csv` (US example: `US.AAPL_hfq.csv`).
- **Fetch record**: `--list-record` reads the same `data/stock_record.csv` and **lists A-shares, HK and US together** (`source` column distinguishes `tencent` / `yahoo`). The record key is `(code, adjust, start, end)`; re-fetching the same key overwrites that row.
- **Tests**: `tests/test_fetch_us.py` (offline, 98 checks, fake `_http_bytes` + fake Yahoo payload), `tests/test_stockfetch.py` (with US routing, 94 checks), `tests/test_fetch_stock.py` (37 checks). US `full_history` / `get_range` / `plan_windows` / `fetch_and_record` share the same path with A-shares; only the source is routed by `fetch_us.is_us_symbol()`.
- **Integration with the annotation entry points**: the GUI's fetch / fetch-and-label and `annotate.py --fetch/--refetch` accept the same stock/index codes — routing is in `trendseg/navsource.py` (`[assets].stocks` or alphabetic shape → `stockfetch`, otherwise → `fetch`), and filenames are always converted to the filename code (`SH600519` → `600519_*.csv`, `US.AAPL` → `AAPL_*.csv`), matching `fetch_stock.py --record`, so one instrument is never split into two codes.
- **Integration with the inference GUI**: `predict_gui` / `predict_logic.load_window_with_fetch` also route on-demand fetching through `navsource` — stocks/indices (`600519`, `AAPL`, `SH000001`) hit exchange data, funds still use Eastmoney; both routes are covered by `--selftest` and `tests/test_predict_logic.py`.

## 5. Models: GBDT and the Dilated CNN

This section covers the two model routes themselves: what they are, how they are trained, what training produced, and why production inference averages three seeds. Per-key settings and the per-day label / dataset contracts live in [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md); full tuning logs are the `docs/*.json` files.

### 5.1 What both routes share

- **Same input**: `build_dataset()` yields **2,995 samples × 200 days × 8 features** (205 windows that fit a 200-day sample, 91 instruments; 206 label files, and `018147_20230317_20231205` is too short for one window and is skipped). All eight features use past data only: `log_nav_z`, `ret_z`, `ret5_z`, `std20`, `std60`, `ma20_gap`, `ma60_gap`, `dd60`.
- **Same split**: grouped by **instrument** (never by sample). `[split].mode = "md5"` (default, historically comparable): test 8 instruments / 25 windows, dev 4 / 12, train 79 / 168 (boundary baseline in `docs/train_manifest.json`: test 804 / dev 320 / train 5,727). Setting it to `"asset"` splits three pools (index / stock / fund) independently (test 10 instruments / 26 windows, dev 5 / 11, train 76 / 168), guaranteeing stocks are actually covered in test and dev for the first time (`scripts/report_by_asset.py` aggregates by class; `run_stage1/run_stage2 --split-mode asset` overrides). All numbers above are on the 2026-12-14 GT after the rule fixes.
- **Same output**: both models emit daily direction probabilities (3 classes) plus daily boundary probabilities (one per edge), fed to the same `decode_segments()` dynamic program (`[decode]`: percentile q70/q95, `boundary_weight=0.0` (dir_only since 2026-12-14), `refine_band=4`, `merge_short_span=2`, `seg_prior_weight=0.0`).
- So score differences reflect the **model**, not the decoder or post-processing.

### 5.2 Stage 1: gradient-boosted trees (GBDT)

**Model**: `sklearn.ensemble.HistGradientBoostingClassifier` (histogram-binned GBDT, CPU only), trained as **two independent classifiers**:

| Head | Sample | Features | Label |
|---|---|---|---|
| Direction | each day | 8 (that day's features) | up / down / range |
| Boundary | each edge (`t` -> `t+1`) | 32 (`x_t` 8 + `x_{t+1}` 8 + delta 8 + |delta| 8) | is it a cut |

**Training settings**: 120 trees (`max_iter=120`), `learning_rate=0.1`, `max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"` (to offset the `range` majority), `random_state=0`. Direction rows keep only supervised days (boundary +/-1 day and short segments excluded); boundary rows keep only edges where both days carry labels.

**Training cost**: about **2 minutes** per fit; model size **1.78 MB**; roughly 64k day-rows for the direction head. Rerun with `python -X utf8 scripts\run_stage1.py --i-know-this-trains` (writes `artifacts/stage1_model.pkl` and `docs/stage1_results.json` by default; feature standardization follows `[training].zscore_mode`, now `causal`, matching Stage 2).

**v7 GT baseline scores** (rerun 2026-12-12 evening on v7 GT; tolerance ±5 days; causal features, matching the default; Stage 1 has not been rerun on the 2026-12-14 rule-fixed GT yet):

| Setting | test F1 | P | R | direction agreement | count ratio |
|---|---|---|---|---|---|
| direction only (`dir_only`) | 0.584 | 0.508 | 0.688 | 0.617 | 1.64 |
| direction + boundary w1.0 | 0.580 | 0.523 | 0.651 | 0.559 | 1.48 |
| direction + boundary w0.5 | **0.585** | 0.523 | 0.664 | 0.580 | 1.53 |

dev 0.536 (direction only / w0.5 tie), train 0.612–0.616. Same-GT `slice` control (uses future information): test 0.595 (`dir_only`) / 0.587 / 0.582, dev 0.539, train 0.587–0.598 (`docs/stage1_results_slice.json`) — about a 0.01 difference; trees barely benefit from peeking at the future because the features are already local quantities.

**Reading**: recall is fine (0.65–0.69), but the count ratio of 1.5–1.6 means it cuts over 50% more segments than the human labels — trees have no notion of time, so they guess turns from pairwise features and over-segment; the boundary head adds almost nothing to F1. Its role in this project is a **cheap, interpretable control**, not the main model (Stage 2 causal ensemble test 0.6471).

### 5.3 Stage 2: the dilated CNN (primary model)

**Architecture** (`trendseg/model.py`, written in plain numpy, no PyTorch/TensorFlow):

```
X (B,200,8)
 -> Conv1d(8->64,  k=5, dilation 1) + ReLU   sees +/-2 days
 -> Conv1d(64->64, k=5, dilation 2) + ReLU   cumulative +/-6 days
 -> Conv1d(64->64, k=5, dilation 4) + ReLU   cumulative +/-14 days
 -> residual: hidden = h3 + X @ res_w        linear shortcut of the raw input
 -> direction head 64->3 (per day)           -> boundary head 128->1 (per edge)
```

- **Dilated convolutions**: the kernel is spread out (dilation 1/2/4) so the receptive field grows from 5 to **29 days** without extra parameters; three layers cover the "a few days / a dozen days / a month" scales that human labeling uses.
- **Two heads share one trunk**: the boundary head sees +/-14 days of representation, not just an adjacent-day difference — the main reason it beats GBDT.
- **Implementation**: `im2col` convolutions (`sliding_window_view` sampled by dilation), hand-written backprop and Adam; weights are only **169 KB** and inference on 566 trading days takes about **0.07 s** (single model).

**Loss** (three terms, all per day / per edge):

1. Direction cross-entropy with class weights. The direction weight mode is set by `[model].dir_weight_mode`, now **`"segment"`** (2026-12-13: every segment gets the same total weight, 1/L per day inside it, so long segments no longer dominate; dev 0.5987→0.6256, test 0.5892→0.6019, count ratio 0.858→0.905); the old `"boost"` remains selectable: segments up to 15 days are multiplied by `[model].short_boost_weight=2.0` (`short_boost_max_days=15`) — aimed squarely at the "model calls a 5–15 day middle `range`" failure.
2. Boundary binary cross-entropy against **Gaussian-softened targets** (`bnd_target_sigma=0.75`: true cut 1.0, neighbours 0.62, then 0.11), weighted by `bnd_weight=0.1`.
3. No direction supervision within ±1 day of a boundary (`ignore_band_days=1`; human labels carry that one-day blur).

**Training cost**: Adam (`lr=1e-3`, `weight_decay=1e-4`, bias correction), batch 16, up to 80 epochs, `patience=8` early stopping on dev loss. **One seed takes 9–15 minutes** (CPU, 183-window corpus: 640–876 s measured, varying with load); rerun with `python -X utf8 scripts\run_stage2.py --mode causal --seed 0 --hidden 64 --epochs 80`. Weights live in `artifacts/stage2_<mode>_seed{0,1,2}_params.npz` (~165–169 KB each); `<mode>` comes from `[training].zscore_mode` in `config.toml`, and the inference side (GUI / `predict_stage2.py` / `predict_logic.infer`) loads the matching mode automatically; the `slice` variant is kept as a control.

**v7 GT baseline scores** (2026-12-13, official deployment decode; tolerance ±5 days, three-seed probability average, v7 GT corpus 190 instruments / 25 test windows; early stopping on dev loss, no test peeking; **default `zscore_mode="causal"`**, **default `dir_weight_mode="segment"` (2026-12-13)**): test F1 **0.6471** (P 0.7282 / R 0.5823, count ratio 0.909, direction agreement 0.729); dev F1 **0.6603**. Rerun with `python -X utf8 scripts\eval_fitseg.py` (v7 GT). Results on the 2026-12-14 rule-fixed GT with the dir_only deployment decode are in §7.8–§7.9.

Control: `slice` normalization (each slice includes the mean/std of the next 250 days, valid only for offline review) test 0.6421 / dev 0.6962 — an **optimistic ceiling that uses future information**, not a deployable number (this row uses the old boost weights, not retrained with segment weighting). The optional `[fitseg]` fused decoding (off by default) gives causal test 0.6561 / dev 0.6216; strong GUI windows still get chopped, see §6.1 and `docs/gt_p1_audit.md`.

### 5.4 Three seeds (why production runs three models)

**What a seed is**: `[train].seed` changes exactly two things — weight initialization and the batch shuffle order. Same architecture, same data, same hyperparameters, another seed = **another independent fit** that lands in a different local minimum.

**How they are trained**: `--seed 0/1/2`, three fits with no shared weights (training cost ×3, about 30–45 minutes).

**How they are merged**: not a vote — the daily direction softmaxes and boundary sigmoids are **averaged in probability space**, then handed to the same DP decoder. The average is still a valid distribution, so the decoder is unchanged.

**Side-by-side on the same test set** (2026-12-11 old corpus; current numbers in §5.5):

| | test F1 | P | R | boundary MAE | dev F1 |
|---|---|---|---|---|---|
| seed0 | **0.634** | 0.775 | 0.536 | 1.35 | 0.643 |
| seed1 | 0.602 | 0.756 | 0.500 | 1.49 | 0.625 |
| seed2 | 0.606 | 0.766 | 0.501 | 1.64 | 0.648 |
| **three-seed average** | 0.623 | **0.795** | 0.512 | **1.30** | **0.694** |

**Reading**:

- Single seeds already differ by **0.03 F1** (0.602–0.634) — more than any tuning change produced, which is why a single-seed result must never be reported as "the model improved".
- The average is not the best on F1 (0.623 < seed0's 0.634) but has the **highest precision (0.795), lowest boundary MAE (1.30) and highest dev F1 (0.694)**; seed0's test lead does not reproduce on dev, so it is test-set luck.
- Production uses the three-seed average because it is clearly better on **dev, which was never used for tuning**, not because it wins the test score.

**Cost**: training ×3; at inference the features are computed once and only the model part triples (0.07 → 0.14 s on 566 trading days). Use it via the GUI checkbox "3-seed average (more accurate, ~2x slower)", `scripts/predict_stage2.py --ensemble`, or `predict_logic.infer(..., ensemble=True)`.

### 5.5 v7 GT baseline summary table (2026-12-13 snapshot; 2026-12-14 new GT / dir_only in §7.8–7.9)

| Model | test F1 | P | R | count ratio | Note |
|---|---|---|---|---|---|
| Stage 0 slope rule | 0.392\* | 0.360 | 0.237 | — | non-learning floor |
| Stage 0 HMM | 0.335\* | 0.633 | 0.228 | — | very low recall |
| Stage 1 GBDT | 0.585 | 0.523 | 0.664 | 1.53 | over-segments, no time model (causal rerun; slice 0.595) |
| Stage 2 three-seed average (**default causal**) | **0.6471** | 0.7282 | 0.5823 | 0.909 | dev 0.6603, ±5-day tolerance; early stop on dev; segment weighting |
| Stage 2 + segment-level FIT fusion (`[fitseg]`, off by default) | 0.6561 | 0.6894 | 0.6258 | 1.000 | dev 0.6216; strong GUI windows get chopped, see §6.1 |
| Stage 2 `slice` control (uses future info, old boost weights) | 0.6421 | 0.7674 | 0.5520 | 0.867 | dev 0.6962; optimistic offline-review ceiling |

\* Stage 0 numbers were measured on the older 135-window corpus and are a floor reference only. A count ratio below 1 means fewer segments than the human labels (conservative); above 1 means over-segmentation.

> This table is the v7 GT, `md5` split historical baseline. With the 2026-12-14 rule-fixed GT (206 windows, 6,851 segments), `asset` split, old deployed weights + `dir_only` decode: test micro F1 **0.6804** / dev **0.6520** (test 26 windows; new weights not deployed; see `docs/deploy_dir_only_compare.md`).

**Levers verified as ineffective** (2026-12-12, see `docs/error_analysis.md` appendix): fused decoding (hurts strong windows),
direction class weights (test −0.017), boundary Tversky (recall offset by q70 normalization), input feature expansion
(+2 columns +0.001, +6 columns −0.018); segment-level supervision weighting measured −0.028 under old boost,
but 2026-12-13 retested as pure `dir_weight_mode="segment"` it gave test **+0.013** / dev **+0.027** and became the default
(`docs/decode_calibration_2026-12-13.md`). Consistent conclusion: the existing 8 shape features are saturated;
the bottleneck is supervision signal and the human boundary definition, not model capacity or loss shape.

**Error sources (2026-12-14 expansion)**: `scripts/eval_error_analysis.py` now also reports signed offsets, missed-reversal depth,
range/trend label confusion, by-asset and by-volatility views. The conclusions complement `docs/error_analysis.md`:
83% of test FNs correspond to <5% reversals (fine GT granularity, not missed big turns); 74–87% of FP/FN distances are ≥6 days (whole-segment over/under-cut,
not boundary jitter); 22.9% of matched cut pairs have different labels, almost all range↔up/down (`up->down` only 1 pair),
so the main bottleneck is range determination, not cut placement. Details in [`docs/error_analysis_2026-12-14.md`](docs/error_analysis_2026-12-14.md).

**One-line summary**: GBDT is the fast, interpretable floor that over-segments; the dilated CNN lifts test F1 from 0.58 to 0.62–0.64; averaging three seeds is not about the F1 headline but about stabilising boundary position and dev performance.

Interface, every `config.toml` key, and the per-day label / dataset contracts are in [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md).

### 5.6 Stock-only model (Option A, v3, 2026-12-21)

Separate from the unified model: data, config (`config.stock.toml`), artifacts (`artifacts/stock/`) and split (`data/stock/split_v3.json`) are fully isolated. Data: **134 windows / 48 symbols (A 24 / US 24), 9,443 segments**, validate 0 error; v3 split: train 28 symbols 82 windows (5,751 segments), dev 10 symbols 24 windows (1,659 segments), test 10 symbols 28 windows (2,033 segments).

| Model (v3 final) | dev F1@5 | test F1@5 | test direction | test count ratio | test MAE |
|---|---:|---:|---:|---:|---:|
| dense seed0 (stock-only CNN, dir_only, ext12 features, range weight 1.2) | 0.7639 | **0.7777** | 0.7812 | 0.991 | 1.350 |
| Option A hybrid (dense seed0 + segment classifier seed0 + hybrid DP) | **0.7713** | **0.7783** (single v3 run) | 0.7848 | 1.004 | 1.213 |

- The v3 final hybrid beats dense by +0.0074 on dev and only **+0.0006** on test, **missing** the ">= dense baseline + 0.02" threshold; all other thresholds (F1@5 >= 0.65, direction agreement, A/US markets without >0.05 regression, count ratio 0.85–1.15, lower MAE than dense) pass. The final v3 setting was evaluated on test once. Pre-v3 v2 results (107 windows; test used twice) remain in `docs/v2_final_107/`; the v3 3-seed baseline remains in `docs/v3_baseline_3seed/`.
- Final settings: 12-dim ext12 `[features].names`; dense seed0 (`class_weight=[1,1,1.2]`); segment classifier seed0 (HP hpA: max_iter 450 / lr 0.045 / max_leaf_nodes 31 / min_samples_leaf 25 / l2 2.0; `class_weight_mult=[1,1,1.6,1]`; T=1.565); decode `boundary_weight=4.0`, `direction_weight=7.0`, `segment_penalty=-7.0`, `merge_short_span=2`, `candidate_top_k=75`, `candidate_quantile=0.85`, `candidate_zigzag_threshold=0.04`, `candidate_extrema_window=5`, bias (up/down/range) = (0, -0.3, +0.4), refine off.
- Classifier dev: accuracy 0.6659, macro-F1 0.6897, mixed AUC 0.7878, ECE 0.1043 -> 0.0264, mixed recall 0.608 (below the preliminary 0.7). v3 tuning used dev only; final test was run once. Full settings, tuning log and threshold table: [`docs/stock_model_results.md`](docs/stock_model_results.md).
- Inference entry points: `scripts/predict_stock.py` (CLI); `tools/predict_stock_gui.py` / `predict_stock_gui.bat` (GUI; loads the final single-seed0 dense + segment classifier from `artifacts/stock/`, supports code/CSV input, NAV/log(NAV) display toggle, live λ_b re-decode, export and `--selftest` 63 checks; the price chart has a "display window" preset/custom trading-day control, mouse-wheel zoom, drag-to-pan, double-click reset, and clicking a table row focuses that segment's context; hovering near the NAV line shows that date's NAV and, in log mode, log(NAV)).
- This v3 batch (12 new symbols + 24 new windows, plus 3 backfilled windows on existing symbols) and split freeze are documented in [`docs/stock_batch_v3_plan.md`](docs/stock_batch_v3_plan.md); only seed0 is kept in `artifacts/stock/`, the 3-seed v3 baseline is backed up in `artifacts/stock/v3_baseline_3seed/`.

## 6. Data Inventory (2026-12-14, after GT rule fixes)

Actual counts (rerun anytime):

```bat
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -c "import glob; [print(d, len(glob.glob(d+'/*.csv'))) for d in ('data/non_labelled','data/labelled','data/candidates','data/in_progress','data/retired_raw')]"
```

```
data/non_labelled 177
data/labelled 206
data/candidates 52
data/in_progress 0
data/retired_raw 208
```

- Labeled windows: **206 label files / 205 usable windows** (windows of the same instrument never overlap; most instruments have 2–9 windows)
- Instruments covered: **91** (17 indices + 23 stocks/ETFs + 51 funds; each is an independent instrument at split time)
- Total segments: **6,851** (2026-12-14 GT granularity rule auto-fix: 227 auto findings applied, iterated 3 rounds to auto=0; before the fix 6,625)
- Splits (`docs/train_manifest.json`, rebuilt 2026-12-14): `md5` train 79 instruments / 168 windows, dev 4 / 12, test 8 / 25 (boundary baseline train 5,727 / dev 320 / test 804); `asset` train 76 / 168, dev 5 / 11, test 10 / 26
- Window length: 164–756 trading days (median **512** ≈ 2.0 years); 5–99 segments per window
- Awaiting labeling: **177** files in `non_labelled`; pre-label candidates **52** (including stale drafts of already-labeled windows, kept for reference, no longer extended); archived raw NAV **208**; stock fetch records `data/stock_record.csv` **32** rows
- Historic decisions (2026-12-06 / 12-08): `012553_20210721_20261204` was moved out of `labelled` entirely (`data/.tmp/removed_labelled/`); indices, funds and stocks are all mixed in one model, each an independent instrument at split time, grouped only by the `fund` column.

**Sampling result** (`build_dataset()`, `window=200`): **2,995 samples, 91 instruments, 205 windows**, `truncated` 0. Only `018147_20230317_20231205` (164 trading days) is skipped for being shorter than one window.

The most segment-heavy instruments are `QQQ` (237 segments, about 3.5%), `SH000001` (234 segments, about 3.4%) and `TSLA` (211) — many segments just mean high volatility and fine cuts, not greater importance; neither the split nor the scores should let them dominate.

**GT quality now** (`scripts/gt_lint.py`, measured 2026-12-14): 0 errors, 205 instruments with warnings; **3,544 warnings** (`short_advice` 3,370, `too_many` 164, `range_wide` 7, `flip_flop` 2, `segment_long` 1); **759 leak segments** (same-direction continuation inside a strong reversal, which the model cannot learn; a main source of the recall ceiling). The `scripts/gt_rules_audit.py` rule audit leaves **258 findings needing human review** (R4 251 / R3 7 / R5 1 / R6 2), with 0 auto-fixable.

**GT maintenance tools** (all using the same `validate()` as the single source of truth):

| Tool | Purpose |
|---|---|
| `scripts/gt_lint.py` | Full-corpus lint (error / warn / leak), outputs JSON |
| `scripts/gt_ceiling.py` | Blind-label ceiling sampling and scoring (`sample` / `list` / `launch` / `score`) |
| `scripts/gt_conflicts.py` | Suspicious-segment list: endpoint direction contradiction or in-segment overshoot; opens the labeler per segment for review (see `docs/gt_conflicts.md`) |
| `scripts/gt_p1_audit.py` | Leak grading A/B/C + stratified sampling CSV (for manual review) |
| `scripts/gt_leak_plan.py` | Generate / apply "in-segment reversal" split plans (`.leakbak` backup) |
| `scripts/gt_flipflop_plan.py` + `gt_apply_merges.py` | Detect and merge adjacent same-direction segments |
| `scripts/gt_range_audit.py` / `gt_range_repair_eval.py` / `gt_range_apply_b.py` | Range amplitude audit, repair evaluation, apply class-B fixes |
| `scripts/gt_range_wide_plan.py` / `gt_range_relabel.py` | Re-label over-wide range segments as up/down |
| `scripts/gt_range_split_plan.py` | Suggestions for splitting oversized-amplitude up/down segments (suggestions only, never auto-applied) |
| `scripts/gt_rules_audit.py` + `scripts/gt_rules_apply.py` | GT granularity rule audit (R1–R6) and auto-fix (`--apply` backs up then writes; `--restore` restores; on 2026-12-14 applied 227 auto findings, iterated to 0 auto, see `docs/gt_rules_apply.md`) |
| `scripts/build_train_manifest.py` | Rebuild `docs/train_manifest.json` (training split fingerprint) |

All batch modifications leave `<filename>.csv.<kind>bak` (in `.gitignore`); rollback = copy the `.bak` back.
The 2026-12-14 rule auto-fix backups are in `data/.tmp/gt_rules_backup_<UTC>/` (`--restore` restores).

**Stock labeling plan**: `docs/stock_label_plan.md` (batch A ready train windows, batch C 10 blind-labeled ceiling windows, retraining and acceptance thresholds). Stocks are now labeled up to **48 windows / 23 instruments**; the 10-window three-way comparison is in `docs/stock_ceiling_results.md` (same-window ceiling 0.7738@5; model under the deployed dir_only decode 0.6967@5, count ratio 0.981, see `docs/deploy_dir_only_compare.md`).

**Known data-quality issues**: the corpus still holds **85 `source=model` segments** (candidate drafts carried over without per-segment review); the 3,370 `short_advice` short segments (5–19 days) are only warned about, not reviewed individually.

## 7. Next Steps (in order)

1. **GT cleanup is complete**: v7 cleanup (2026-12-12) merged 151 adjacent same-direction pairs, re-labeled 123 over-wide range segments, split 166 class-A leak segments; after the 2026-12-14 granularity rule fixes (item 8) the corpus is 206 windows / 6,851 segments, 0 errors, 205 instruments with warnings (see §6). Tools in §6.
2. **Reproducible retraining is done**: `scripts/build_train_manifest.py` freezes the split fingerprint, `trendseg/provenance.py` writes `git_head` / dataset / config sha256 into each npz meta; three seeds were retrained on v7 GT,
   causal test **0.6471** / dev **0.6603** (switched to `dir_weight_mode="segment"` on 2026-12-13;
   slice control 0.6421 / 0.6962 still uses old boost weights and includes future information; `docs/stage2_results.json`; these are v7 GT snapshots, newest new-GT results in items 8 and 9).
3. **Model levers are exhausted and capped**: fusion, direction weights, Tversky, feature expansion, segment-level supervision were all verified negative
   (§5.5, `docs/error_analysis.md`). Further gains require changing the labeling process (segment-level labeling / multiple labelers), not tuning.
4. **Remaining known GT limits**: after the rule fixes there are still 759 leak segments, plus 258 rule findings needing human review
   (R4 251 / R3 7 / R5 1 / R6 2). Human GT allows same-direction continuation inside strong reversals, which the model
   cannot learn — the main source of the recall ceiling; treat as "known" and stop chasing segment by segment.
5. **Optional feature**: `[fitseg] enabled=true` segment-fit fusion gains +0.03 on the test aggregate, but strong GUI windows get
   chopped (002910 F1 0.930→0.594); if used, first make it thresholded (enable only when CNN segment count is clearly too low).
6. **Product side (not done)**: `fund_analyzer` integration (`docs/fund_analyzer_整合開發說明.md` needs the multi-window
   filename contract synced). This is the most directly valuable external step right now.
7. **Asset-pool evaluation (done)**: added `[split].mode="asset"` (index / stock / fund
   split independently) and `scripts/report_by_asset.py`, giving stocks a test split for the first time;
   after labeling grew to 206 windows (48 stock windows / 23 instruments), the stock quota is `(4,2)`
   (test 10 instruments / 26 windows; fund 11, index 10, stock 5). On new GT with old weights, keeping the deployed decode
   (boundary_weight=0.05): test micro fund **0.619** / index **0.755** / stock **0.710**;
   switching to dir_only: fund 0.643 / index 0.741 / stock 0.690, see `docs/deploy_dir_only_compare.md`;
   quota rationale and per-instrument tables in `docs/asset_split_eval.md`.
   Control `--train-asset stock` (train on stocks only, same test; 190-window era):
   stock F1 0.600 vs unified 0.597 (within seed noise), but index dropped to 0.545 —
   **conclusion: keep the unified model**.
8. **GT rule auto-fix applied (2026-12-14)**: `scripts/gt_rules_apply.py` applied 227 auto findings (186 split → 24 relabel → 15 merge, iterated to 0 auto), corpus 206 windows / 6,851 segments,
   validation 0 errors; 258 findings remain for human review (R4 251 / R3 7 / R5 1 / R6 2). Retrained 3 seeds after the rule fixes
   (asset split, not deployed): w05 test micro 0.6329→**0.6251**, dev 0.5673→0.5769;
   `dir_only` test 0.6707→**0.6840**. Stock blind-labeled 10 windows three-way: human vs GT 0.774, model vs GT
   0.624→**0.594** (model count ratio 0.67→0.63). Details in `docs/gt_rules_apply.md`.
9. **Deployment decode switched to dir_only (2026-12-14, option B)**: `config.toml [decode].boundary_weight`
   0.05→**0.0**, deployed weights unchanged (`artifacts/stage2_causal_seed*`); `decode_segments` at
   weight=0 completely ignores boundary_probs (including refine), equivalent to dir_only evaluation.
   On the same new GT, asset split: test 0.6835→**0.6804**, dev 0.6264→**0.6520**, stock blind-labeled 10 windows
   F1@5 0.6573→**0.6967**; cost: index test 0.755→0.710. The GUI can still adjust the weight manually,
   and "fine" mode still forces boundary_weight ≥ 0.08. Details in `docs/deploy_dir_only_compare.md`.

### Acceptance criteria (provisional)

- Boundary F1 (±5 trading days) ≥ 0.6 to count as "usable" — but **the real bar is beating the best Stage 0 baseline** (the all-`range` floor is easy to mistake for a working model)
- Direction agreement rate ≥ 0.8
- Segment count within 30% of gold
- Must not only look good on one instrument: list all 8 `test` instruments and make sure the worst one does not collapse

## 8. Environment and Tests

**The project environment is the conda env `machine_learning`** (Python 3.12). The `python` on `PATH` is a different 3.10 install and is never switched automatically, so always go through one of these entry points:

| Entry point | Purpose |
|---|---|
| `.vscode/settings.json` | VS Code/Cursor default interpreter and terminal `PATH`; applies as soon as the folder opens |
| `run_tests.bat` | Runs every `tests\test_*.py` (custom check collector, not pytest) |
| `train.bat` | Training entry point with the correct python pinned; refuses to run without `TRENDSEG_ALLOW_TRAIN=1` |
| `annotate_gui.bat` | Labeling GUI |
| `predict_gui.bat` | Inference GUI (double-click) |
| `predict_stock_gui.bat` | Stock v3 inference GUI (double-click; loads `artifacts/stock/`) |

To run things by hand, still use that env's Python 3.12 executable and put its `Library\bin` at the front of `PATH`:

```bat
:: the python on PATH is 3.10 and lacks tomllib, so it cannot be used
:: without Library\bin first, numpy's BLAS fails to load and the process vanishes silently (exit -1066598273)
:: the trendseg package bootstraps this itself, but standalone scripts should still set PATH

set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_core.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_dataio_dirs.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_fetch.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_annotate.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_annotate_gui.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_labeler.py
```

| Test file | Checks | Result |
|---|---|---|
| `tests/test_core.py` | 42 | PASS |
| `tests/test_dataio_dirs.py` | 162 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS (network endpoint tests SKIP by default) |
| `tests/test_fetch_index.py` | 86 | ALL PASS |
| `tests/test_fetch_stock.py` | 37 | ALL PASS |
| `tests/test_fetch_us.py` | 98 | ALL PASS |
| `tests/test_annotate.py` | 154 | ALL PASS |
| `tests/test_annotate_gui.py` | 330 | PASS |
| `tests/test_labeler.py` | 78 | ALL PASS |
| `tests/test_train_data.py` | 46 | ALL PASS |
| `tests/test_train_arch.py` | 41 | ALL PASS |
| `tests/test_decode.py` | 32 | ALL PASS |
| `tests/test_eval.py` | 23 | ALL PASS |
| `tests/test_baseline.py` | 40 | ALL PASS |
| `tests/test_stage1.py` | 98 | ALL PASS |
| `tests/test_stage2.py` | 36 | ALL PASS |
| `tests/test_stage2_predict.py` | 30 | ALL PASS |
| `tests/test_predict_logic.py` | 70 | ALL PASS |
| `tests/test_export.py` | 42 | ALL PASS |
| `tests/test_postprocess.py` | 44 | ALL PASS |
| `tests/test_stockfetch.py` | 94 | ALL PASS |
| `tests/test_fitseg.py` | 10 | ALL PASS |
| `tests/test_provenance.py` | 5 | ALL PASS |
| `tests/test_plan_train_windows.py` | 142 | ALL PASS |
| `tests/test_assets.py` | 45 | PASS |
| `tests/test_conflicts.py` | 42 | OK |
| `tests/test_navsource.py` | 47 | PASS |
| `tests/test_validate_labels.py` | 16 | PASS |
| `tests/test_gt_rules.py` | 33 | PASS |
| `tests/test_gt_rules_apply.py` | 24 | ALL PASS |
| `tests/test_predict_stock_logic.py` | 8 | ALL PASS |

(One-shot run: `run_tests.bat`; **38 suites**, all exit 0 measured 2026-12-21; stock GUI `--selftest` 63 checks.)

Installed in `machine_learning`: numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.1, scikit-learn 1.9.1, akshare 1.20.74, tkinter 8.6, torch 2.15.0+cpu, tensorflow 2.21.0.
Direct dependencies are in `requirements.txt` (numpy / pandas / matplotlib; Python ≥ 3.11 for `tomllib`).

`trendseg/model.py` and `trendseg/train.py` deliberately depend on numpy only (hand-written forward/backward and Adam), so they do not import torch; torch is installed anyway, so switching the implementation to torch later needs no install step.

## 9. Known Issues and TODO

- [x] Stage 0 baseline (all-range / HMM / rule slope) measured and written to `docs/baseline_stage0.json` (new-corpus test micro F1 0.000 / 0.335 / 0.286)
- [x] Stage 2 network training and rerun after label expansion (setting D = hidden 64 / 80 epochs, `window=200`, σ=0.75; and all three seeds retrained after the boundary-head mask bug fix: report test w05 **0.651 ± 0.009**, deployment decode test **0.686 ± 0.006**, boundary MAE **1.65 days**, ±1-day **68.5%**; `docs/stage2_results.json`, `docs/boundary_fix_results.md`)
- [x] Stage 1 feature model (direction HGB + boundary HGB + DP decoding) measured and written to `docs/stage1_results.json`; rerun 2026-12-12 evening on v7 GT with causal features (test micro F1 **0.585**, dev 0.536, train 0.616; same-GT slice control 0.595 / 0.539 / 0.598, `docs/stage1_results_slice.json`); model persistence and the `scripts/predict_stage1.py` inference CLI are usable
- [x] Strictly causal normalization control (`zscore_mode=causal`, rolling 250 days) is done: test w05 **0.548** (−0.020), dev 0.539, train 0.673, `docs/stage1_results_causal.json`
- [x] Stage 2 hyperparameter sweep (6 settings × 2 seeds, fixed `slice`) is done: best is hidden 64 + 80 epochs (D), test w05 **0.626**, w1 **0.576**, `docs/stage2_sweep.json` / `docs/stage2_sweep.md`; the official `slice_seed0` was rerun with D (old corpus: w05 **0.609**, w1 **0.574**) and the default model `artifacts/stage2_slice_seed0_params.npz` was updated; new corpus + new split three seeds 0.623–0.657
- [x] `[model].bnd_weight` sweep (six weights, re-evaluated at the deployed decode 0.15, seed1 confirmation) and the `train_loop` cfg-plumbing fix are done: 0.1 is best on test/train (test 0.663 vs 0.647 for 0.3), the default changed from 0.3 to 0.1, the default artifact is now the bnd 0.1 model, `docs/stage2_bnd_sweep.md`
- [x] Interactive inference GUI (`tools/predict_gui.py` / `tools/predict_logic.py` / `predict_gui.bat`): code or CSV input, Stage 1/2 switch, live boundary-weight adjustment and re-decode, shaded price chart plus segment table; `Ctrl+Enter` runs inference, `--selftest` performs coordinate-level validation, and missing local data is fetched on demand (`data/.cache`) (test_predict_logic 70 checks; the "3-seed average" checkbox enables ensemble inference; the chart price button toggles NAV/log(NAV))
- [x] Result export (GUI "Export result" / `Ctrl+E`, CLI `--export --out-dir`): segment CSV, daily CSV (optionally with probabilities), JSON and chart PNG; `tests/test_export.py` 42 checks
- [x] Decode post-processing experiment (boundary re-alignment / long-segment splitting / adaptive weight) completed and **partly adopted**: after the head fix the boundary probabilities carry signal (AUC 0.84), so `refine_band=4` + `refine_score="raw"` are now part of the inference path (test MAE 2.22→1.73, ±1 49%→69.5%, F1 −0.015), and `merge_short_span=5` then lifts F1 0.651→0.686 with count ratio 1.14→0.90; `split` and adaptive were measured only on the broken head and were not re-measured, so they stay unadopted; `docs/postprocess_results.md`, `tests/test_postprocess.py` 44 checks
- [x] Boundary-head upgrade experiment (σ soft labels / Tversky / local feats / offset aux) completed: **σ=0.75 is adopted as the config default**; Tversky / local feats / offset are ineffective; none of the four moved the boundary-error median (2.00 days); **the real root cause turned out to be a boundary-loss mask bug (all positives filtered)**, fixed head AUC 0.466→0.84; `docs/bnd_experiment.md`, `docs/boundary_fix_results.md`, `tests/test_train_arch.py` 29 checks
- [x] Shortest segment floor 10→5 days (2026-12-09, `[scale.main].min_len=5`, shared by labeling / decoding / pre-labeling): the existing corpus has no 5–9 day segments, so the mask only unlocks 181 `range` days; with the existing three models re-decoded at min_len=5, test **0.686→0.665**, dev 0.706→0.681, Stage 1 0.563→0.549, Stage 0 slope rule 0.286→**0.392**; retraining seed0 gives no gain; also fixed the `merge_short_segments` adjacent-same-label bug (`tests/test_postprocess.py` 44 checks); `docs/min_len5_*.json`
- [x] Mixed-corpus retrain (2026-12-10): two rounds add 8 windows (601 segments, 231 of them 5–9 day up/down) → corpus **143 windows / 64 instruments / 3,604 segments**; second-round same-corpus comparison test F1 0.636 → **0.639**, dev 0.680 → 0.688, short-segment precision test 0.523 → **0.536**; official artifacts switched to the 143-window three-seed version (`docs/mixed_corpus_3seed.json`)
- [x] Boundary-head mask bug fix (2026-12-09): `boundary_mask` replaces the `direction_mask` pair mask, `loss_and_grads(bnd_mask=...)`, `[decode]` gains `boundary_norm="percentile"` (q70/q95) and `refine_band=4`; after retraining the three seeds, ±1-day boundary hit rate **34%→69.5%**, MAE **2.00→1.73** (F1 0.676→0.651, count ratio 0.90→1.14), and `merge_short_span=5` lifts F1 to **0.686** with count ratio 0.90; `docs/boundary_fix_results.md`, `tests/test_decode.py` 27, `tests/test_train_data.py` 43, `tests/test_train_arch.py` 41
- [x] Labeling completed (2026-12-08): all 39 `non_labelled` windows labeled; corpus 98 → **135 windows**, 54 → **58 instruments**, 2,151 → **3,003 segments**, boundary targets 2,032 → **2,835**; `[training].window` 250 → **200** (usable windows 118 → 134)
- [x] Tail blind spot fixed: inference appends a slice aligned to the window tail, so the last ≤19 days are no longer decoded as uniform (test score moved from 0.566 to 0.568)
- [x] Short-segment direction weighting (2026-12-11, `[model].short_boost_max_days=15` / `short_boost_weight=2.0`): the daily direction loss of 5–15 day labeled segments is multiplied by 2.0 (`train_data.short_segment_weight` → `dir_weight` → `loss_and_grads`, a pure multiplier like `class_weight`); after retraining the three seeds test F1 **0.601→0.626**, recall 0.485→**0.523**, boundary MAE 1.373→**1.247 days**, dev 0.685→0.684 (flat); official artifacts swapped, `docs/short_boost_results.json`, `tests/test_train_data.py` 43 and `tests/test_train_arch.py` 41 checks
- [ ] **85 `source=model` segments** (candidate drafts) still need per-segment human confirmation before they count as ground truth
- [ ] `docs/fund_analyzer_整合開發說明.md` needs syncing with the new multi-window filename contract
- [ ] `data/.autosave/` still holds drafts with the pre-rename filenames (such as `000369.csv`), so Ctrl+D does not match the new windows
- [ ] `annotate.py` (CLI) and `annotate_gui.py` duplicate some logic and could be consolidated later
- [x] GT v7 cleanup (2026-12-12): merged 151 adjacent same-direction pairs, re-labeled 123 over-wide range segments, split 166 class-A leak segments; `scripts/gt_lint.py` full corpus 0 errors, 5,598 segments (`docs/gt_lint_v7.json`, `docs/gt_p1_audit.md`)
- [x] Training provenance (2026-12-12): `scripts/build_train_manifest.py` + `trendseg/provenance.py`, npz meta includes `git_head` / dataset / config sha256; three seeds retrained on v7 GT (causal test 0.6328 / dev 0.6465; slice control 0.6421 / 0.6962; early stopping switched to dev loss, review #9)
- [x] Causal normalization as default (review #11): `[training].zscore_mode="causal"`, inference loads the same-mode weights, causal 3-seed retraining done; slice weights kept as the optimistic-ceiling control
- [x] Decode calibration and direction weighting (2026-12-13): `[decode]` gained `seg_prior_weight` / `prior_segments_per_100` (segment-count prior, 0 = off) + `scripts/sweep_decode.py` sweep; 3 seeds × 7 weights measured **w=0 is best** (positive weights cut fewer segments, negative weights over-segment, both worse), kept off. `[model].dir_weight_mode` changed from `boost` to **`segment`** (equal weight per segment): dev 0.5987→**0.6256**, test 0.5892→**0.6019**, recall 0.509→0.529, count ratio 0.858→0.905; official 3-seed weights retrained, official fitseg evaluation test **0.6471** / dev **0.6603** (fused 0.6561 / 0.6216). `docs/decode_calibration_2026-12-13.md`, `docs/stage2_results.json`, `docs/stage2_decode_sweep.json`, `tests/test_decode.py` 32 checks
- [ ] Known GT limits: 759 leak segments (same-direction continuation inside strong reversals) and 3,370 short segments of 5–19 days are only warned about, not reviewed individually; treat as known ceiling, stop chasing segment by segment
- [x] `docs/train_manifest.json` was rebuilt on 2026-12-14 after the GT rule fixes (train 5,727 / dev 320 / test 804 = 6,851); split lists match the current `data/labelled`
- [x] The git repo exists and the working tree is clean (`git status` prints nothing; no remote configured yet)

## 10. License

This project is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

- **What you may do**: use, modify and distribute it freely, including commercially and in private derivative works, provided you keep the copyright/license notices and a copy of `LICENSE`, mark files you changed, and — if a `NOTICE` file is distributed — retain its attribution notices.
- **Patents**: section 3 of Apache-2.0 grants an express patent license; it terminates if you bring patent litigation against the project or its contributors. This makes institutional adoption easier than MIT.
- **What is not covered** (important):
  - NAV and market data under `data/` fetched from third parties (Eastmoney, akshare, …) is subject to those sources' own terms and is **not** covered by this license; check them before redistributing.
  - The hand labels in `data/labelled/*.csv` and the model weights in `artifacts/*.npz` are released under Apache-2.0 together with the code; you may re-license them (for example, all rights reserved) if you prefer.
- **Disclaimer**: this is a research/tooling project. Its segments and direction labels are statistical inferences and **not investment advice**; data may be delayed or wrong.
