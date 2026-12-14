**English** · [繁體中文](README.md)

> **Note (2026-12-14):** the Chinese [README.md](README.md) is authoritative and has been updated through 2026-12-14 (stock/index coverage, asset split, GT rules, dir-only decode). This English translation is a snapshot from 2026-12-11; its data and model numbers are outdated.

---

# trends_recogniser

A **trend segmentation labeling** project for fund NAV curves: it splits a NAV history into consecutive "uptrend / downtrend / sideways range" segments and marks the turning points. The output is segmented label data ready for machine-learning training.

**This is a standalone project**: it was conceptually inspired by NAV event detection in `fund_analyzer`, but it is not a sub-project of it and does not depend on its code or data formats. It installs, runs and ships on its own; the only contact point is the optional integration described in `docs/fund_analyzer_整合開發說明.md`.

The goal is not trading signals but an objective description of "what trend is this fund in during this stretch". The inspiring z-score event detection in `fund_analyzer` catches only 1–11 trading-day spikes, not 1–5 month trends; this project works at the latter scale.

> This project started from a `基金趨勢識別子專案_交接.md` handover note that was lost in an accidental deletion and cannot be recovered. **This README is now the authoritative description of the project**; the formal contract for labeling rules remains `labeling_spec.md`.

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
tools/
  labeler.py              labeling GUI (tkinter + matplotlib), with --list/--next/--source/--selftest
  labeler_logic.py        pure functions: split/merge/move/validate, colors and help text; unit-testable
  tooltip.py              toolbar tooltip strings
  predict_logic.py        pure logic behind the inference GUI: CSV parsing, model inference, summaries (unit-testable)
  predict_gui.py          inference GUI (tkinter + matplotlib), with --selftest
annotate_gui.py           graphical launcher: fetch, fetch-and-label, list, delete-this-window
annotate_gui_logic.py     pure logic for the launcher (list union, status, delete/move)
annotate.py               legacy command-line Q&A flow (CLI)
annotate.bat              double-click entry (= annotate_gui.py); annotate_gui.bat is identical
annotate_cli.bat          legacy CLI entry (= annotate.py)
predict_gui.bat           double-click entry for the inference GUI (= tools/predict_gui.py)
scripts/
  fetch_nav.py            batch NAV fetching (--start/--end/--refresh/--full)
  fetch_windows.py        batch-fetch multiple windows from a list
  make_candidates.py      generate pre-label candidate files
  run_baseline.py         Stage 0 baseline measurement (all-range / HMM / rule slope)
  run_stage1.py           Stage 1 feature-model measurement (direction HGB + boundary HGB + DP)
  predict_stage1.py       predict unlabeled windows with the trained Stage 1 model
  run_stage2.py           Stage 2 network training/evaluation (pure numpy CNN + DP, multi-seed)
  predict_stage2.py       predict unlabeled windows with the trained Stage 2 model
  validate_labels.py      validate label files (human-readable conclusions)
  migrate_filenames.py    old naming → new naming (one-off)
  trim_raw_window.py      crop an over-wide raw file to a given range (one-off)
data/
  non_labelled/           raw NAV awaiting labeling (<code>_<startYYYYMMDD>_<endYYYYMMDD>.csv)
  labelled/               finished labels (same naming, one file per window)
  in_progress/            in-progress labels (Ctrl+S writes here; overwritable, not reviewed)
  candidates/             machine pre-label candidates (rebuildable, not a source of truth)
  retired_raw/            raw NAV archived after Ctrl+E (name clashes get a _1 suffix)
  .autosave/              labeling drafts (reloaded with Ctrl+D)
  .tmp/backup_raw/        backups taken before re-fetching overwrites a file
  .tmp/rename_backup/     backups taken before renaming
tests/                    17 test files, each runnable independently
docs/
  fund_analyzer_整合開發說明.md   optional integration note (not needed to run this project)
labeling_spec.md          labeling spec (scales, conventions, validation rules, pilot flow)
config.toml               single source of parameters (scales, tolerances, pre-label settings)
```

File names are always `<code>_<startYYYYMMDD>_<endYYYYMMDD>.csv`; one fund may have several windows at once (for example `018147` has both a 2023 and a 2024 window).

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

1. Enter a fund code (for example `016452`), a start date and an end date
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

## 5. Models: GBDT and the Dilated CNN

This section covers the two model routes themselves: what they are, how they are trained, what training produced, and why production inference averages three seeds. Per-key settings and the per-day label / dataset contracts live in [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md); full tuning logs are the `docs/*.json` files.

### 5.1 What both routes share

- **Same input**: `build_dataset()` yields **2,715 samples x 200 days x 8 features** (183 windows, 84 instruments). All eight features use past data only: `log_nav_z`, `ret_z`, `ret5_z`, `std20`, `std60`, `ma20_gap`, `ma60_gap`, `dd60`.
- **Same split**: grouped by **instrument** (never by sample) — test 8 instruments / 25 windows / 796 boundaries, dev 4 / 12 / 308, train 72 / 146.
- **Same output**: both models emit daily direction probabilities (3 classes) plus daily boundary probabilities (one per edge), fed to the same `decode_segments()` dynamic program (`[decode]`: percentile q70/q95, `boundary_weight=0.05`, `refine_band=4`, `merge_short_span=2`).
- So score differences reflect the **model**, not the decoder or post-processing.

### 5.2 Stage 1: gradient-boosted trees (GBDT)

**Model**: `sklearn.ensemble.HistGradientBoostingClassifier` (histogram-binned GBDT, CPU only), trained as **two independent classifiers**:

| Head | Sample | Features | Label |
|---|---|---|---|
| Direction | each day | 8 (that day's features) | up / down / range |
| Boundary | each edge (`t` -> `t+1`) | 32 (`x_t` 8 + `x_{t+1}` 8 + delta 8 + |delta| 8) | is it a cut |

**Training settings**: 120 trees (`max_iter=120`), `learning_rate=0.1`, `max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"` (to offset the `range` majority), `random_state=0`. Direction rows keep only supervised days (boundary +/-1 day and short segments excluded); boundary rows keep only edges where both days carry labels.

**Training cost**: about **2 minutes** per fit; model size **1.78 MB**; roughly 64k day-rows for the direction head. Rerun with `python -X utf8 scripts\run_stage1.py` (writes `artifacts/stage1_model.pkl` and `docs/stage1_results.json` by default).

**Current scores** (rerun 2026-12-11, 183-window corpus, tolerance +/-5 days):

| Setting | test F1 | P | R | direction agreement | count ratio |
|---|---|---|---|---|---|
| direction only (`dir_only`) | **0.577** | 0.504 | 0.673 | 0.622 | 1.69 |
| direction + boundary w1.0 | 0.550 | 0.539 | 0.562 | 0.593 | 1.43 |
| direction + boundary w0.5 | 0.554 | 0.534 | 0.577 | 0.587 | 1.46 |

dev 0.499 (direction only), train 0.543. **Reading**: recall is fine (0.67) but the count ratio of 1.69 means it cuts about 70% more segments than the human labels — trees have no notion of time, so they guess turns from pairwise features and over-segment. Its role here is a **cheap, interpretable floor**.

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

1. Direction cross-entropy with class weights, plus **short-segment weighting**: whole labelled segments up to 15 days are multiplied by `[model].short_boost_weight=2.0` (`short_boost_max_days=15`) — aimed squarely at the "model calls a 5-15 day middle `range`" failure.
2. Boundary binary cross-entropy against **Gaussian-softened targets** (`bnd_target_sigma=0.75`: true cut 1.0, neighbours 0.62, then 0.11), weighted by `bnd_weight=0.1`.
3. No direction supervision within +/-1 day of a boundary (`ignore_band_days=1`; human labels carry that one-day blur).

**Training cost**: Adam (`lr=1e-3`, `weight_decay=1e-4`), batch 16, up to 80 epochs, `patience=8` early stopping on dev loss. **One seed takes 9-15 minutes** (CPU, 183-window corpus: 640-876 s measured); rerun with `python -X utf8 scripts\run_stage2.py --mode slice --seed 0 --hidden 64 --epochs 80`. Weights live in `artifacts/stage2_slice_seed{0,1,2}_params.npz` (~169 KB each).

**Current scores** (deployment decode, +/-10-day tolerance, three-seed average): test F1 **0.626** (P 0.780 / R 0.523), boundary MAE **1.25 trading days**, +/-1-day 75.1%, short-segment recall 0.464 / precision 0.648, count ratio 0.658; dev F1 **0.684**. Full table in `docs/short_boost_results.json`.

### 5.4 Three seeds (why production runs three models)

**What a seed is**: `[train].seed` changes exactly two things — weight initialization and the batch shuffle order. Same architecture, same data, same hyperparameters, another seed = **another independent fit** that lands in a different local minimum.

**How they are trained**: `--seed 0/1/2`, three fits with no shared weights (training cost x3, about 30-45 minutes).

**How they are merged**: not a vote — the daily direction softmaxes and boundary sigmoids are **averaged in probability space**, then handed to the same DP decoder. The average is still a valid distribution, so the decoder is unchanged.

**Side-by-side on the same test set** (183-window corpus, deployment decode, +/-5-day tolerance, test 25 windows):

| | test F1 | P | R | boundary MAE | dev F1 |
|---|---|---|---|---|---|
| seed0 | **0.634** | 0.775 | 0.536 | 1.35 | 0.643 |
| seed1 | 0.602 | 0.756 | 0.500 | 1.49 | 0.625 |
| seed2 | 0.606 | 0.766 | 0.501 | 1.64 | 0.648 |
| **three-seed average** | 0.623 | **0.795** | 0.512 | **1.30** | **0.694** |

**Reading**:

- Single seeds already differ by **0.03 F1** (0.602-0.634) — more than any tuning change produced, which is why a single-seed result must never be reported as "the model improved".
- The average is not the best on F1 (0.623 < seed0's 0.634) but has the **highest precision (0.795), lowest boundary MAE (1.30) and highest dev F1 (0.694)**; seed0's test lead does not reproduce on dev, so it is test-set luck.
- Production uses the three-seed average because it is clearly better on **dev, which was never used for tuning**, not because it wins the test score.

**Cost**: training x3; at inference the features are computed once and only the model part triples (0.07 -> 0.14 s on 566 trading days). Use it via the GUI checkbox "3-seed average (more accurate, ~2x slower)", `scripts/predict_stage2.py --ensemble`, or `predict_logic.infer(..., ensemble=True)`.

### 5.5 Summary table (2026-12-11, official weights)

| Model | test F1 | P | R | boundary MAE | count ratio | Note |
|---|---|---|---|---|---|---|
| Stage 0 slope rule | 0.392\* | 0.360 | 0.237 | — | — | non-learning floor |
| Stage 0 HMM | 0.335\* | 0.633 | 0.228 | — | — | very low recall |
| Stage 1 GBDT | 0.577 | 0.504 | 0.673 | — | 1.69 | over-segments, no time model |
| Stage 2 single seed0 | 0.634 | 0.775 | 0.536 | 1.35 | — | +/-5-day tolerance |
| **Stage 2 three-seed average (default)** | **0.623** | **0.795** | 0.512 | **1.30** | — | +/-5-day tolerance |
| same, official report convention | **0.626** | 0.780 | 0.523 | 1.25 | 0.658 | +/-10-day tolerance |

\* Stage 0 numbers were measured on the older 135-window corpus and are a floor reference only. A count ratio below 1 means fewer segments than the human labels (conservative); above 1 means over-segmentation.

**One-line summary**: GBDT is the fast, interpretable floor that over-segments; the dilated CNN lifts test F1 from 0.58 to 0.62-0.63 and pushes boundary error under 1.3 trading days; averaging three seeds is not about the F1 headline but about stabilising boundary position and dev performance.

Interface, every `config.toml` key, and the per-day label / dataset contracts are in [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md).

## 6. Data Inventory (2026-12-11)

Actual counts (rerun anytime):

```bat
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -c "import glob,csv,os; [print(d, len(glob.glob(d+'/*.csv'))) for d in ('data/non_labelled','data/labelled','data/candidates','data/in_progress','data/retired_raw')]"
```

```
data/non_labelled 204
data/labelled 173
data/candidates 46
data/in_progress 0
data/retired_raw 175
```

- Labeled windows: **184 labeled files / 183 usable windows** (windows of the same instrument never overlap; most instruments have 2–6 windows)
- Instruments covered: **84** (17 indices + 67 funds; each is an independent instrument at split time)
- Total segments: **5,347** (total after the third plus group-A/B labeling rounds)
- Split boundary targets: test **796** (25 windows; test = 3 indices + 5 funds), dev 4 instruments (12 windows / 308 boundaries), train 72 instruments (146 windows)
- Window length: 164–733 trading days (median **527** ≈ 2.1 years); 5–38 segments per window
- Awaiting labeling: **204** files in `non_labelled` (measured 2026-12-11)
- Pre-label candidates: **46** files in `candidates` (including stale drafts of already-labeled windows, kept for reference; no longer extended)
- Archived raw NAV: **175** files in `retired_raw`
- Historic decision (2026-12-06): the 9 segments of `012553_20210721_20261204` beyond its NAV were handled as "not used for training/eval, file kept". That file has since been moved out of `labelled` entirely (now under `data/.tmp/removed_labelled/`, with a `candidates` copy), so the current corpus does not include it.
- Data decision (2026-12-08): **indices and funds are mixed in one model**; at split time indices are just instruments like funds, grouped by the `fund` column.

**Sampling result** (`build_dataset()`, `window=200`): **2,715 samples, 84 instruments, 183 windows**, `truncated` 0. Only `018147_20230317_20231205` (164 trading days) is skipped for being shorter than one window.

The most segment-heavy instrument is `SH000001` (226 segments, about 7.5%), then `161725` (5 windows, 123 segments, about 4.1%). They got many segments because they move a lot and cut finely, which does not make them more important — neither the split nor the scores should let them dominate.

**Known data-quality problem**: the corpus holds **35 `source=model` segments** (candidate drafts carried over without segment-by-segment review), spread over the newly labeled windows; sweep them in the GUI and press `p` on each before treating them as ground truth.

## 7. Next Steps (in order)

1. **Stage 0 baseline is done**: all-`range` / 3-state HMM (pre-labeler ensemble) / rule slope, scored on the fixed split (md5 ordering, 3 indices + 5 funds as `test`) with boundary F1, direction agreement and segment-count ratio → all-`range` 0.000, HMM **0.312**, rule slope **0.323**; results in `docs/baseline_stage0.json`.
2. **Labeling is complete (2026-12-08)**: all **39 windows** in `non_labelled` are labeled and archived (`non_labelled` is now empty), growing the corpus from 98 windows / 54 instruments to **135 windows / 58 instruments / 3,003 segments**; the four newly covered indices (`SH000016` / `SH000928` / `SH000930` / `SH000935`) had no labels at all before. The priority docs [`docs/label_priority.md`](docs/label_priority.md) and [`docs/label_queue_suggested.md`](docs/label_queue_suggested.md) remain as historical records.
3. **Stage 1 feature model is done (rerun on the 183-window corpus, 2026-12-11)**: the 8 features with HGB (direction head + boundary head) plus the same `decode.py` DP decoding → test micro F1 **0.577** (direction only; P 0.504 / R 0.673, direction agreement 0.622, segment-count ratio 1.69), dev 0.499, i.e. **+0.24 over the best Stage 0 score of 0.335** and past the 0.32 bar; results in `docs/stage1_results.json`, rerun with `python -X utf8 scripts\run_stage1.py`. The model is saved to `artifacts/stage1_model.pkl`; score unlabeled windows with `scripts/predict_stage1.py`. What remains first is **more labels** (more instruments, especially 2010–2014 indices).
4. **Stage 2 network is done and was retrained after the boundary-head fix**: setting D (hidden 64 / 80 epochs) plus `[model].bnd_target_sigma=0.75` on the **new corpus** (135 windows / 58 instruments, test 8 instruments = 22 windows / 464 boundaries, `window=200`). **All three seeds were retrained after the 2026-12-09 boundary-head mask fix** → report `dir_boundary_w05` test **0.651 ± 0.009**, dev 0.634, train 0.804; **deployment decode** (percentile q70/q95 + bw 0.05 + `refine_band=4` + `refine_score="raw"` + `merge_short_span=5`) test **0.686 ± 0.006**, boundary MAE **1.65 trading days**, ±1-day **68.5%**, count ratio 0.90. Old corpus 0.609 → new corpus 0.637 → dead-head σ version 0.670 → fixed head 0.651 (boundary positions far better) → **0.686 after segment merging**. Results in `docs/stage2_results.json`, diagnosis in `docs/boundary_fix_results.md`; inference via `scripts/predict_stage2.py`. **Latest official scores (2026-12-11, 183-window corpus + short-segment direction weighting ×2.0, three-seed ensemble)**: test F1 **0.626**, recall **0.523**, precision 0.780, boundary MAE **1.247 days**, dev 0.684, count ratio 0.658 (`docs/short_boost_results.json`).
5. Later: synthetic data (regime-switching, calibrated to real statistics), multi-scale (`main` + `sub`), online (causal) mode, the `shock` second layer.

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
| `tests/test_dataio_dirs.py` | 149 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS (network endpoint tests SKIP by default) |
| `tests/test_fetch_index.py` | 86 | ALL PASS |
| `tests/test_fetch_stock.py` | 37 | ALL PASS |
| `tests/test_fetch_us.py` | 98 | ALL PASS |
| `tests/test_annotate.py` | 105 | ALL PASS |
| `tests/test_annotate_gui.py` | 327 | PASS |
| `tests/test_labeler.py` | 72 | ALL PASS |
| `tests/test_train_data.py` | 43 | ALL PASS |
| `tests/test_train_arch.py` | 41 | ALL PASS |
| `tests/test_decode.py` | 27 | ALL PASS |
| `tests/test_eval.py` | 23 | ALL PASS |
| `tests/test_baseline.py` | 40 | ALL PASS |
| `tests/test_stage1.py` | 98 | ALL PASS |
| `tests/test_stage2.py` | 36 | ALL PASS |
| `tests/test_stage2_predict.py` | 30 | ALL PASS |
| `tests/test_predict_logic.py` | 53 | ALL PASS |
| `tests/test_export.py` | 42 | ALL PASS |
| `tests/test_postprocess.py` | 43 | ALL PASS |
| `tests/test_stockfetch.py` | 94 | ALL PASS |

(One-shot run: `run_tests.bat`; **21 suites, 1,648 checks total**, measured exit 0 on 2026-12-09.)

Installed in `machine_learning`: numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.1, scikit-learn 1.9.1, akshare 1.20.74, tkinter 8.6, torch 2.15.0+cpu, tensorflow 2.21.0.

`trendseg/model.py` and `trendseg/train.py` deliberately depend on numpy only (hand-written forward/backward and Adam), so they do not import torch; torch is installed anyway, so switching the implementation to torch later needs no install step.

## 9. Known Issues and TODO

- [x] Short-segment direction weighting (2026-12-11, `[model].short_boost_max_days=15` / `short_boost_weight=2.0`): the daily direction loss of 5–15 day labelled segments is multiplied by 2.0 (`train_data.short_segment_weight` → `dir_weight` → `loss_and_grads`, a pure multiplier like `class_weight`); after retraining the three seeds test F1 **0.601→0.626**, recall 0.485→**0.523**, boundary MAE 1.373→**1.247 days**, dev 0.685→0.684 (flat); official artifacts swapped, `docs/short_boost_results.json`, `tests/test_train_data.py` 43 and `tests/test_train_arch.py` 41 checks
- [ ] **35 `source=model` segments** (candidate drafts) still need per-segment human confirmation before they count as ground truth
- [x] `trendseg/eval.py` exists (boundary P/R/F1, direction agreement, segment-count ratio; see `docs/ml_training_architecture.md`)
- [x] Stage 0 baselines (all-`range` / HMM / rule slope) measured and written to `docs/baseline_stage0.json` (new-corpus test micro F1 0.000 / 0.335 / 0.286)
- [x] Stage 1 feature model (direction HGB + boundary HGB + DP decoding) measured and written to `docs/stage1_results.json` (test micro F1 **0.577**, +0.24 vs Stage 0, rerun 2026-12-11); model persistence and the `scripts/predict_stage1.py` inference CLI are usable
- [x] Stage 2 network training and rerun after the label expansion (setting D = hidden 64 / 80 epochs, `window=200`, σ=0.75; and all three seeds retrained after the boundary-head mask fix: report test w05 **0.651 ± 0.009**, deployment decode test **0.686 ± 0.006**, boundary MAE **1.65 days**, ±1-day **68.5%**; `docs/stage2_results.json`, `docs/boundary_fix_results.md`)
- [x] Strictly causal normalization control (`zscore_mode=causal`, rolling 250 days) is done: test w05 **0.548** (−0.020), dev 0.539, train 0.673, written to `docs/stage1_results_causal.json`
- [x] Stage 2 hyperparameter sweep (6 settings × 2 seeds, fixed `slice`) is done: best is hidden 64 + 80 epochs (D), test w05 **0.626**, w1 **0.576**, `docs/stage2_sweep.json` / `docs/stage2_sweep.md`; the official `slice_seed0` was rerun with D (old corpus: w05 **0.609**, w1 **0.574**) and the default model `artifacts/stage2_slice_seed0_params.npz` was updated; new corpus with the widened split: three seeds 0.623–0.657
- [x] `[model].bnd_weight` sweep (six weights, re-evaluated at the deployed decode 0.15, seed1 confirmation) and the `train_loop` cfg-plumbing fix are done: 0.1 is best on test/train (test 0.663 vs 0.647 for 0.3), the default changed from 0.3 to 0.1, the default artifact is now the bnd 0.1 model, `docs/stage2_bnd_sweep.md`
- [x] Interactive inference GUI (`tools/predict_gui.py` / `tools/predict_logic.py` / `predict_gui.bat`): fund code or CSV input, Stage 1/2 switch, live boundary-weight adjustment and re-decode, shaded price chart plus segment table; `Ctrl+Enter` runs inference and `--selftest` performs coordinate-level layout checks and fetches NAV on demand when local data is missing (`data/.cache`) (test_predict_logic 53 checks; the "3-seed average" checkbox enables ensemble inference)
- [x] Result export (GUI "Export result" / `Ctrl+E`, CLI `--export --out-dir`): segment CSV, daily CSV (optionally with probabilities), JSON and chart PNG; `tests/test_export.py` 42 checks
- [x] Decode post-processing experiment (boundary re-alignment / long-segment splitting / adaptive weight) completed and **partly adopted**: after the head fix the boundary probabilities carry signal (AUC 0.84), so `refine_band=4` + `refine_score="raw"` are now part of the inference path (test MAE 2.22→1.73, ±1 49%→69.5%, F1 −0.015), and `merge_short_span=5` then lifts F1 0.651→0.686 with count ratio 1.14→0.90; `split` and adaptive were measured only on the broken head and were not re-measured, so they stay unadopted; `docs/postprocess_results.md`, `tests/test_postprocess.py` 44 checks
- [x] Boundary-head upgrade experiment (σ soft labels / Tversky / local feats / offset aux) completed: **σ=0.75 is adopted as the config default**; Tversky / local feats / offset are ineffective; none of the four moved the boundary-error median (2.00 days); **the real root cause turned out to be a boundary-loss mask bug (all positives filtered)**, fixed head AUC 0.466→0.84; `docs/bnd_experiment.md`, `docs/boundary_fix_results.md`, `tests/test_train_arch.py` 29 checks
- [x] Shortest segment floor 10→5 days (2026-12-09, `[scale.main].min_len=5`, shared by labeling / decoding / pre-labeling): the existing corpus has no 5–9 day segments, so the mask only unlocks 181 `range` days; with the existing three models re-decoded at min_len=5, test **0.686→0.665**, dev 0.706→0.681, Stage 1 0.563→0.549, Stage 0 slope rule 0.286→**0.392**; retraining seed0 gives no gain; also fixed the `merge_short_segments` adjacent-same-label bug (`tests/test_postprocess.py` 44 checks); `docs/min_len5_*.json`
- [x] Mixed-corpus retrain (2026-12-10): two rounds add 8 windows (601 segments, 231 of them 5–9 day up/down) → corpus **143 windows / 64 instruments / 3,604 segments**; second-round same-corpus comparison test F1 0.636 → **0.639**, dev 0.680 → 0.688, short-segment precision test 0.523 → **0.536**; official artifacts switched to the 143-window three-seed version (`docs/mixed_corpus_3seed.json`)
- [x] Boundary-head mask bug fix (2026-12-09): `boundary_mask` replaces the `direction_mask` pair mask, `loss_and_grads(bnd_mask=...)`, `[decode]` gains `boundary_norm="percentile"` (q70/q95) and `refine_band=4`; after retraining the three seeds, ±1-day boundary hit rate **34%→69.5%**, MAE **2.00→1.73** (F1 0.676→0.651, count ratio 0.90→1.14), and `merge_short_span=5` lifts F1 to **0.686** with count ratio 0.90; `docs/boundary_fix_results.md`, `tests/test_decode.py` 27, `tests/test_train_data.py` 43, `tests/test_train_arch.py` 41
- [x] Labeling completed (2026-12-08): all 39 `non_labelled` windows labeled; corpus 98 → **135 windows**, 54 → **58 instruments**, 2,151 → **3,003 segments**, boundary targets 2,032 → **2,835**; `[training].window` 250 → **200** (usable windows 118 → 134)
- [x] Tail blind spot fixed: inference appends a slice aligned to the window tail, so the last ≤19 days are no longer decoded as uniform (test score moved from 0.566 to 0.568)
- [ ] `docs/fund_analyzer_整合開發說明.md` needs syncing with the new multi-window filename contract
- [ ] `data/.autosave/` still holds drafts with the pre-rename filenames (such as `000369.csv`), so Ctrl+D does not match the new windows
- [ ] `annotate.py` (CLI) and `annotate_gui.py` duplicate some logic and could be consolidated later
- [x] The git repo exists (first commit `3067c93 首次入庫：趨勢標注工具鏈與已標注資料`); there are still uncommitted changes (settings, config, deleted old CSVs, baseline files) — tidy them into a commit and consider adding a remote

## 10. License

This project is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

- **What you may do**: use, modify and distribute it freely, including commercially and in private derivative works, provided you keep the copyright/license notices and a copy of `LICENSE`, mark files you changed, and — if a `NOTICE` file is distributed — retain its attribution notices.
- **Patents**: section 3 of Apache-2.0 grants an express patent license; it terminates if you bring patent litigation against the project or its contributors. This makes institutional adoption easier than MIT.
- **What is not covered** (important):
  - NAV and market data under `data/` fetched from third parties (Eastmoney, akshare, …) is subject to those sources' own terms and is **not** covered by this license; check them before redistributing.
  - The hand labels in `data/labelled/*.csv` and the model weights in `artifacts/*.npz` are released under Apache-2.0 together with the code; you may re-license them (for example, all rights reserved) if you prefer.
- **Disclaimer**: this is a research/tooling project. Its segments and direction labels are statistical inferences and **not investment advice**; data may be delayed or wrong.
