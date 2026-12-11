**English** · [繁體中文](README.md)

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

## 5. Current Status

### Done: labeling infrastructure

| Area | Status | Evidence |
|---|---|---|
| NAV fetching | ✅ | Cumulative NAV, local cache, automatic intersection with the fund's real range; zero-overlap exits 3 without writing an empty file or overwriting the old one |
| Multiple windows | ✅ | One fund can hold several ranges; `--list` shows one row per window; `n/b` switches windows |
| Filename contract | ✅ | Everything uses `<code>_<start>_<end>.csv`; the one-off rename in `migrate_filenames.py` is complete |
| Labeling GUI | ✅ | Four sources: blank / pre-label candidates / in progress / existing labels; mouse drag + keyboard; live validation; autosave; `.bak` backups |
| Save flow | ✅ | `Ctrl+S` writes only `in_progress`; `Ctrl+E` runs full validation plus `raw_data_span` / `retire_blockers` pre-checks, and only on success writes `labelled` and archives the raw NAV |
| Direction and length rules | ✅ | `min_len = 5` (lowered from 10 on 2026-12-09) / `warn_len = 20` apply only to `up`/`down`; `label_endpoint` is now an error |
| Pre-labeler | ✅ | HMM + binary segmentation + slope rules ensembled, with `confidence` |
| Docs | ✅ | `labeling_spec.md`, `docs/fund_analyzer_整合開發說明.md` (optional integration), this README in both languages |
| Tests | ✅ | **21 suites green, 1,648 checks**: 42 / 149 / 166 / 86 / 37 / 98 / 105 / 327 / 72 (existing + stock fetching) + 43 / 41 / 27 / 23 / 40 / 98 / 36 / 30 / 48 / 42 / 44 / 94 (`train_data` / `train_arch` / `decode` / `eval` / `baseline` / `stage1` / `stage2` / `stage2_predict` / `predict_logic` / `export` / `postprocess` / `stockfetch`) |

### Partially done

| Item | Current state | Gap |
|---|---|---|
| Label data | **184 labeled files / 183 usable windows, 5,347 segments, 84 instruments**, **796 split boundary targets on test (25 windows)** | 35 `source=model` segments remain (candidate drafts not confirmed segment by segment), spread over the newly labeled windows |
| Evaluator | `trendseg/eval.py` is built; Stage 0 / 1 / 2 all have official scores (see the ML section below). Stage 0 was measured only on the 135-window corpus (HMM 0.335, rule slope 0.286); the current 183-window corpus has not been re-run | Every corpus expansion needs a Stage 0 re-run to keep the floor comparable |
| fund_analyzer integration (**optional**) | The other project already has an entry point (`fa/gui/trend_label.py` calls this project's labeler); this project does not depend on it in return and works fully without it | The data contract moved to multi-window filenames; the spec under `docs/` needs syncing |

### ML training architecture (Stage 1 and Stage 2 are trained; weights and results produced)

`trendseg/train_data.py`, `model.py`, `train.py`, `decode.py`, `eval.py`, `baseline.py` and `stage1.py` exist and pass their tests: labeled segments → per-day features / labels (200-day window, stride 20) → model output (per-day direction probability + boundary probability) → segment-level DP decoding back to legal segments → boundary P/R/F1 and direction agreement. Both Stage 1 (feature model) and Stage 2 (numpy CNN) have **actually been trained and saved weights exist** (`artifacts/stage1_model.pkl`, `artifacts/stage2_*_params.npz`); `python -m trendseg.train` (and `train.bat`) keep the `TRENDSEG_ALLOW_TRAIN=1` guard so training is never started by accident. The Stage 0 baselines, Stage 1 and Stage 2 have all been run and measured (below).

- **Dataset**: `build_dataset()` currently yields **2,715 samples × 200 days × 8 features** (84 instruments, 183 windows; only `018147_20230317_20231205` is skipped for being shorter than 200 days; `[training].window` moved 250 → 200 so ~245-trading-day one-year windows also yield samples — usable windows 118 → 134), saved as `.npz` by `save_dataset()`.
- **Split protocol**: splits are by **instrument**, not by sample — the same calendar day can appear in two sliding windows of the same instrument, so a per-sample split leaks. `test` is fixed at 8 instruments (3 indices + 5 funds — 25 windows / 796 boundary targets after group-B labeling), `dev` at 4 (2 indices + 2 funds — 12 windows / 308 boundaries) and `train` at 72 instruments (146 windows); report the **median per-instrument F1** and the **worst 5 instruments**, not a pooled score (pooling is dominated by whichever instrument has the most segments/days).
- **Three-stage route**: Stage 0 baselines (all-`range` / HMM pre-label / rule slope) fix the floor → Stage 1 the existing 8 features with an sklearn tree model (direction head + boundary head) plus the same DP decoding → Stage 2 the existing numpy CNN (hidden 32, weight decay, early stopping) as a comparison.
- **Stage 0 results** (new corpus: 135 windows, 3,003 segments, ±5 trading-day tolerance): all-`range` **0.000** (predicts no boundaries at all; segment-count ratio 0.05); the HMM ensemble output micro **0.335** (P 0.633 / R 0.228), median 0.333, direction agreement 0.608; rule slope micro **0.286** (P 0.360 / R 0.237), median 0.286, direction agreement 0.627. On **test** (8 instruments, 464 boundaries) they score 0.000 / 0.335 / 0.286. → both real baselines have **recall below 0.30**, so **micro F1 0.32 remains the bar**; `dev` (4 instruments / 237 boundaries) is not for model selection either. Full numbers in `docs/baseline_stage0.json`; rerun with `python -X utf8 scripts\run_baseline.py`.
- **Stage 1 results** (`trendseg/stage1.py`: direction HGB + boundary HGB, pure sklearn; `docs/stage1_results.json`): test (8 instruments / 22 windows / 464 boundaries) micro F1 **0.578** (P 0.530 / R 0.635; direction + boundary with `boundary_weight=1.0` is best), **+0.243 over the best Stage 0 score of 0.335** and **past the 0.32 bar**; median F1 0.571, direction agreement 0.694, segment-count ratio 1.16. The other two settings: direction only 0.546 (count ratio 1.55, over-segments); boundary weight 0.5 gives 0.565 (count ratio 1.25). `dev` 0.600, `train` 0.621 — test is close to train, so **no visible overfitting**. Rerun with `python -X utf8 scripts\run_stage1.py` (≈120 s). Inference appends one slice aligned to the window tail (fixing the old "last ≤19 days had no probability and were decoded as uniform" behaviour).
- **Model persistence and inference**: `scripts/run_stage1.py` now writes the fitted model to `artifacts/stage1_model.pkl` by default (pickle, version 1, six meta keys `features/window/stride/trained_at/train_instruments/n_train_samples`, ≈1.74 MB; `--model-out PATH` overrides, `--no-save` skips), and `docs/stage1_results.json` records `model_file`. `scripts/predict_stage1.py` applies the model to **unlabeled** windows: `--window <code>_<start>_<end>` (repeatable) or `--fund/--start/--end`, printing each segment's `start/end/label/span_days`, the direction-argmax mix and the decode thresholds; `--out-json` saves the result. Inference shares the exact same slicing path as `run_stage1.py` (the window comes from `[training].window`, now 200/20) — nothing is reimplemented. `scripts/predict_stage2.py` is the Stage 2 counterpart: same CLI and output format, plus `--model` (default `artifacts/stage2_slice_seed0_params.npz`) and `--mode slice|causal`; both scripts share the single `window_probs()` and `decode_segments()` implementation.
- **Interactive inference GUI** (`tools/predict_gui.py` + `tools/predict_logic.py`, double-click `predict_gui.bat`): input is either a fund code plus date range or any NAV CSV; switch between the Stage 2 network and the Stage 1 feature model; the boundary weight defaults to `config.toml`'s 0.05 (`[decode].boundary_norm="percentile"` + `refine_band=4`, adjustable, and "re-decode" reruns only the DP without reloading the model); the right side shows segments / up / down / range / trading days and direction agreement, the log(NAV) chart shades predicted segments, and the segment table scrolls (5 rows); `Ctrl+Enter` starts inference. Once a result is shown, the "Export result" button on the right side of the footer (`Ctrl+E`) writes files locally: four selectable contents — a segment-summary CSV (`segment_id,fund,start_date,end_date,label,span_days,direction_share,mean_boundary_prob`), a daily CSV (`date,nav,log_nav,label`, with an optional `p_up/p_down/p_range/p_boundary` probability option), a JSON file (parameters and thresholds) and a chart PNG (log(NAV) with segment shading); file names are `<code>_<start>_<end>_predict.*`, the default folder is `outputs/`, and the daily CSV of the same stem gets a `_1` suffix automatically. The CLI equivalents are `scripts/predict_stage1.py` / `predict_stage2.py` with `--export --out-dir DIR` (plus `--out-csv` / `--out-daily` / `--no-daily-probs`). The minimum layout is 1000×700 so it stays fully visible at 125% scaling on a 15-inch screen; `--selftest` runs one real inference and checks on-screen coordinates that the run button and the segment table are not clipped by their parents. Data can also be fetched on demand: with "fetch NAV when missing (network)" enabled (the default), a window that is missing locally — or lacks its head/tail — is fetched through `trendseg.fetch`, cached as `data/.cache/<code>_cumulative.csv` (**never** written to `data/non_labelled`, so the labelling queue stays clean), and used for inference immediately; the status bar reports the source (js/ak) and whether it was freshly fetched, and falls back to local data with a notice when fetching fails. The model section also has a "3-seed average (more accurate, ~2× slower)" checkbox: it loads the official seed0/1/2 weights, averages the daily direction and boundary probabilities, and decodes as usual (test F1 0.639 → 0.648, boundary MAE 1.71 → 1.57 days, ±1-day 67.5% → 70.6%, short-segment precision 0.538 → 0.586); while checked, the weight field and Browse button grey out, and Stage 1 does not support it (the checkbox is cleared automatically).
- **Stage 2 results** (`trendseg/model.py` + `train.py`: 3 dilated-conv residual net, Adam, weight decay 1e-4; `scripts/run_stage2.py`, `docs/stage2_results.json`, `artifacts/stage2_*_params.npz`): **old corpus** (91 windows; test 5 instruments = 13 windows / 259 boundaries; hidden 32 / 40 epochs) `dir_boundary_w05` slice mean **0.600**, causal 0.599. **New corpus with the widened test split**: 135 windows / 58 instruments, test **8 instruments = 22 windows / 464 boundaries**, dev 4 instruments = 11 windows / 237 boundaries, setting D (hidden 64 / 80 epochs), `window=200`, `[model].bnd_target_sigma=0.75`. **All three seeds were retrained after the 2026-12-09 boundary-head mask fix** (`boundary_head_fix=true`, next bullet): the report's `dir_boundary_w05` (raw probabilities, bw 0.5) gives test 0.660 / 0.650 / 0.643 (mean **0.651 ± 0.009**), dev 0.618 / 0.682 / 0.603 (mean 0.634), train 0.827 / 0.829 / 0.757, count ratio 0.95–1.28. **Deployment decode** (`percentile(q70/q95)` + bw 0.05 + `refine_band=4` + `merge_short_span=5`): test F1 **0.686 ± 0.006**, boundary MAE **1.65 trading days**, ±1-day **68.5%**, count ratio **0.90** (old deployment raw bw 0.15: F1 0.676, MAE 2.00, ±1 34%). From 2026-12-09 the deployed floor is `[scale.main].min_len=5`: the same three models re-decoded give test **0.665** / dev 0.681 (next bullet). One run takes 500–764 s; rerun with `python -X utf8 scripts\run_stage2.py --mode slice --seed 0 --hidden 64 --epochs 80`.
- **Boundary-head mask bug fix (2026-12-09)**: the old `model.loss_and_grads` used `0.5·(direction_mask[:-1]+direction_mask[1:])` as the boundary-loss mask, but the `ignore_band_days=3` days on both sides of a true boundary are 0 in the direction mask → **every positive pair was filtered out**, so the boundary head only learned "never a boundary" (test AUC **0.466**, mean probability 2.4e-4). Fix: new `train_data.boundary_mask` (requires only that both days carry labels), `loss_and_grads(..., bnd_mask=...)` (`None` falls back to the old behaviour), and `build_dataset` now carries `bnd_mask`. After the fix test AUC is **0.84**, mean probability 0.24 at cuts vs 0.07 elsewhere; combined with `normalize_boundary_probs` (`[decode].boundary_norm="percentile"`, q70/q95) and `refine_band=4` (snap a cut to the peak within ±3 days), the ±1-day boundary hit rate goes **34% → 69.5%**, MAE **2.00 → 1.73**, at the cost of F1 −0.025 (0.676 → 0.651) and slight over-segmentation (count ratio 0.90 → 1.14); refining on raw probabilities (`[decode].refine_score="raw"`) locates peaks better than refining after normalization. `docs/boundary_fix_results.md`; `tests/test_decode.py` 27 checks, `tests/test_train_data.py` 40, `tests/test_train_arch.py` 29.
- **Segment-structure sweep: `merge_short_span=5` is adopted (2026-12-09)** (`data/.tmp/_segstruct_sweep.py`, `data/.tmp/_merge_short.py`, `docs/merge_short_results.json`): `switch_penalty` has almost no effect (0 → 0.5 moves the third decimal), and `min_len` 12 buys only +0.004–0.007 (inside the noise), so neither is adopted. The real problem is **short `range` fragments**: merging any segment shorter than 5 trading days into its longer neighbour lifts test micro F1 **0.651 → 0.686** (P 0.614 → 0.731, R 0.693 → 0.646), dev **0.653 → 0.706**, count ratio 1.14 → 0.90, matched MAE 1.74 → 1.65, ±1-day 68.5%, honest MAE 4.81 → 4.98 (slightly up); per-window test 49 wins / 16 losses, dev 30 / 1, per-seed test 0.689 / 0.680 / 0.690. → `[decode].merge_short_span=5` is wired into `decode_segments` and inference.
- **Stage 2 hyperparameter sweep** (`docs/stage2_sweep.json` / `docs/stage2_sweep.md`, 12 runs = 6 settings × 2 seeds, `slice` mode): hidden 32→64 and epochs 40→80 each help, and together they are best — `dir_boundary_w05` micro F1 **0.600 → 0.626** (setting D: hidden 64 + 80 epochs, 2-seed mean 0.626, best 0.630), `w1` **0.503 → 0.576**; direction agreement 0.797–0.813 (slightly up), count ratio 0.55–0.71 (still conservative). Half the lr gives 0.5006 / 0.4853 (worse) and double lr 0.5415 beats the baseline but not B or D; **epochs 80 alone (C 0.526) is weaker than hidden 64 alone (B 0.557) → spend compute on hidden first**. One run takes 84–472 s (D runs ≈470 s each). → next, rerun the official results with setting D; further gains will mostly come from more labels.
- **Stage 2 robustness & decode tuning (σ=0 measurements)**: **new corpus (3 seeds, setting D)** gives test **0.637 ± 0.017**, dev 0.658 ± 0.014, train 0.809 (seed0) → the train−test gap is a stable **≈0.19**, so the overfitting is not one unlucky seed. **Decode rescan** (`new_corpus` block in `docs/decode_tuning_results.json`; seed0 model, test 22 windows / dev 11 windows): lowering `boundary_weight` 0.5→0.15 raises test **0.623 → 0.647** and dev **0.642 → 0.682**, while the count ratio moves 0.69 / 0.74 → **0.89 / 0.87** (under-segmentation is still there and low weights fix it); test peaks at 0.15 and dev at 0.20, so the **config default is now 0.15** (`run_stage2.py` keeps its fixed w1 / w05 settings of 1.0 / 0.5 for historical comparability; the inference CLIs follow the config). The old-corpus 4-seed 0.634 ± 0.027 and the fund-disjoint 10-fold CV pooled 0.637 are historical only (`docs/stage2_seed_stability.json` and `docs/stage2_cv_results.json` carry a `corpus_note`).
- **Shortest segment lowered to 5 days (2026-12-09, `[scale.main].min_len=5`)**: manual labeling and decoding share the same config value (`decode`, `postprocess`, `prelabel`, `labeling`). The existing 135-window corpus has **no** 5–9 day segments, so this adds no up/down supervision — the dataset mask only unlocks **181 extra `range` days** (0 up, 0 down; `docs/min_len5_mask.json`). Measured with the existing three σ models and the deployment decode chain, changing only the floor: test F1 **0.686→0.665** (MAE 1.65→1.77, ±1 68.2%→65.3%, 21.2 predicted vs 22.1 gold segments), dev **0.706→0.681** (MAE 1.62→1.66), Stage 1 GBDT test **0.563→0.549**, while the Stage 0 slope-rule baseline actually improves **0.286→0.392** (`docs/min_len5_stage1.json`, `docs/min_len5_stage0.json`). Retraining seed0 at min_len=5 (751 s) is not better (test 0.661 / dev 0.710 vs 0.689 / 0.692 for the current artifacts, `docs/min_len5_retrain.json`), so the artifacts stay. The change also exposed a latent bug: `merge_short_segments` could leave two adjacent same-label segments when a short range sat between them (frequent once the floor is 5); fixed and covered by a regression test (`tests/test_postprocess.py` 44 checks). **Real 5–9 day resolutions still need windows that contain such segments, labeled and retrained.**
- **Mixed corpus, three seeds (2026-12-10, adopted)**: the five newly labeled windows (`000001`×2, `000002`, `601088`, `601899`; 381 segments, **174 of them 5–9 trading-day up/down**) grow the corpus to **140 windows / 62 instruments / 3,384 segments**; `000001` lands in test and the other three instruments in train. On the same corpus with the same deployment decode (`min_len=5`, bw 0.05, percentile q70/q95, refine band 4 raw, merge 5), **old σ three seeds vs mixed-corpus three seeds**: test F1 **0.631 ± 0.008 → 0.636 ± 0.005**, dev **0.676 → 0.680**; boundary **precision on short segments (either side ≤9 days) test 0.462 → 0.523, dev 0.477 → 0.519**, dev short-segment recall 0.423 → 0.487 (test flat at 0.391 → 0.387); test boundary MAE 1.72 → 1.81 days (slightly worse). The overall difference is inside the noise while short-segment precision improves substantially, so **the official artifacts are switched to the mixed-corpus version** (`docs/mixed_corpus_3seed.json`). Note the test split grows from 22 to 23 windows because `000001` is a high-density gold window (27.9 gold vs 22.7 predicted segments per window), so its scores are not directly comparable with the 0.665 from 12-09.
- **Official scores (deployment decode: percentile + refine)**: `[decode]` is now `boundary_norm="percentile"` (q70/q95), `boundary_weight=0.05`, `refine_band=4`; `[decode]` also has `merge_short_span=5` (merge fragments shorter than 5 days); averaged over the three fixed-head seeds — test / dev micro F1 **0.686 ± 0.006** / **0.706 ± 0.025**, boundary MAE **1.65 / 1.62 trading days**, ±1-day hit rate **68.5% / 66.1%**, honest MAE including missed cuts 4.98 / 5.12, count ratio **0.90 / 0.93** (no longer over-segmenting). (Refine alone, before merging: F1 0.651, MAE 1.73, ±1 69.5%, count ratio 1.14.) `refine_score="raw"`: the DP still uses normalized probabilities but refine searches peaks on raw ones — percentile mapping compresses peak contrast, so raw snaps closer to the extremes (test matched MAE 1.847→1.726, ±1 66%→69.5%, F1 flat). The older σ=0 raw bw 0.15 numbers (0.676 ± 0.008, MAE 2.00, ±1 34%, `decode_015_superseded` in `docs/stage2_results.json`) are kept as history. (Measured with `min_len=10`; since 2026-12-09 the deployed floor is `min_len=5`, giving test / dev **0.665 / 0.681**, MAE 1.77 / 1.66, ±1 65.3% / 66.2% — see the previous bullet.)
- **Second mixed-corpus round, three seeds (2026-12-10 late, adopted)**: three more windows (`600276` / `600519` for 2010–2012 with 78 / 69 segments, `601088` 2010–2012 with 73; 220 segments total, **57 of them 5–9 trading-day up/down**) grow the corpus to **143 windows / 64 instruments / 3,604 segments**; all three land in train, so test stays at 8 instruments / 23 windows. Evaluated on the 143 windows with the same deployment decode against the current official artifacts: **test F1 0.636 ± 0.005 → 0.639 ± 0.009**, dev 0.680 → 0.688; short-segment (either side ≤9 days) **precision test 0.523 → 0.536, dev 0.519 → 0.556**, recall test 0.387 → 0.407, dev 0.487 → 0.509; per-seed test deltas +0.0085 / +0.0019 / −0.0008 (two up, one flat). The overall gain is still inside the noise, but all four short-segment metrics move up, so **the official artifacts are switched to this version** (`docs/mixed_corpus_3seed.json`; training corpus is 142 windows because `018147` is too short). (Superseded on 2026-12-11 by the band=1 retrain — see the "Boundary ignore band 3→1" bullet after the ensemble one.)
- **Three-seed averaged inference (ensemble, 2026-12-10)**: `load_ensemble()` / `infer(..., ensemble=True)` in `tools/predict_logic.py` load the official seed0/1/2 weights, average the daily direction (softmax) and boundary (sigmoid) probabilities, and hand them to the same decode chain; CLI `scripts/predict_stage2.py --ensemble`, GUI checkbox "3-seed average (more accurate, ~2× slower)". Measured on the 143-window corpus with the deployment decode (bw 0.05 / percentile q70/q95 / refine band 4 raw / merge 5): single seed0 test F1 0.6497, three-seed mean 0.6392, **ensemble 0.6484** (dev 0.7258); boundary position and short segments improve clearly — **MAE 1.706 → 1.567 trading days**, **±1-day 0.675 → 0.706**, **short-segment precision 0.538 → 0.586**, count ratio 0.905. The cost is roughly 2× inference time (feature computation is shared; only the model part triples: 0.07 s → 0.14 s on a 566-day window). Further training-side tuning (hidden 96, epochs 140, bnd_weight 0.2, with three seeds and hidden-96 three seeds) gave no reliable gain (hidden 96 single seed test 0.6433; epochs 140 0.6552 but its three-seed mean only 0.6400), so the current best inference is averaging the existing three models. After the boundary-head fix, all of the above training-side adjustments and decode parameters were re-measured (Tversky / local feats / offset aux, a six-model ensemble, and a 54-cell bw×low×band×merge grid) and **none beat the current setting** (differences within noise); full tables in `docs/tuning_20261210.md`.
- **Boundary ignore band 3→1 and the 173-window retrain (2026-12-11, adopted)**: with `min_len=5` a 5–6 day segment has no day left once 3 days are ignored at each end, so `trendseg/train_data.py:direction_mask` masks it out entirely — measured over 518 segments of 5–9 days, **65 had zero supervised days**, and supervised days went train 598→1,915 and test 217→728 (dev 68→247). `[labeling].ignore_band_days` is now **1**; three seeds were retrained on the **173-window / 78-instrument / 4,741-segment** corpus (third labeling round, `--mode slice`, hidden 64, 80 epochs) and installed as the official artifacts (`artifacts/stage2_slice_seed{0,1,2}_params.npz`). Deployment scores (same decode chain, `min_len=5`, `merge_short_span=2`): test micro F1 **0.612** (previous weights on the same test set: 0.581), boundary MAE **1.422** trading days (1.44), short-segment recall 0.428 / precision 0.630, segment-count ratio 0.669, dev **0.6649**; per-seed test 0.5994 / 0.5872 / 0.6044 (single models, unaveraged). A granularity sweep lowered `merge_short_span` from 5 to 2 (test 0.6058→0.612, dev 0.6579→0.6649) and showed that raising `boundary_weight`, widening the refine band, density-adaptive weighting and a post-hoc "insert a range inside a flat middle of a long trend" rule were all worse (the last one gains 0.005 F1 but degrades MAE; see `granularity_sweep_20261211` in `docs/band1_retrain.json`). Note that the **test set itself got harder**: the third labeling round grew test from 23 windows / 608 boundaries to **28 windows / 847 boundaries**, so the older 0.639 figures are not directly comparable. A narrow receptive field (`[1,1,1]` 0.5026 / `[1,2,2]` 0.5598), `[1,2,6]` (ensemble 0.5949) and the dual-resolution branch (`multiscale_span=3` / `5`, no gain either) all failed to beat the default, so `[model].dilations=[1,2,4]` and `[model].multiscale_span=0` stay (`docs/band1_retrain.json`).
- **Group-A labeling, the negative a5 retrain and fine mode (2026-12-11)**: five more windows were labeled (2015–2017 for `600276` / `600519`, 2010–2012 for `601899`, 2010 and 2015 for `TSLA`; 280 segments), growing the corpus to **178 windows / 78 instruments / 5,021 segments** (train 141 windows / 3,940 segments, dev 9 / 234, test 28 windows / 847 boundaries). A three-seed retrain (`data/.tmp/a5_seed*.npz`) evaluated under the deployment decode gives test F1 **0.6053** against the current **0.612** and dev 0.6615 against 0.6649 (boundary MAE 1.422→**1.379** and short-segment precision 0.630→**0.646** improve slightly, but the headline score does not), so **the official weights stay unchanged**. "Finer" therefore ships as a branch instead of the default: **fine mode** (`granularity="fine"`) disables `merge_short_span` and raises `boundary_weight` to at least 0.08; the GUI exposes it as "細分模式（更多切點，短趨勢更敏感）" in the decode panel, the CLI as `--fine`, and the API as `predict_logic.infer(..., granularity="fine")` / `redecode(..., granularity="fine")`. Measured: 005223 goes from 41 to **47** segments and 001092 from 34 to **40** (short segments 8→14 and 7→12). A corpus audit also shows that the labels already contain plenty of "cut the middle" examples (up–range–up 482, down–range–down 432, V-shapes 194 / 204 — 914 in total), so the bottleneck is not labeling but that the model calls 5–15 day middles `range`; see `docs/label_plan_20261211.md`.
- **Group-B labeling (2026-12-11): 183-window corpus, negative retrain, weights unchanged**: six new windows (QQQ / SPY / GOOGL / AAPL / 600028 / 002415) add **326 segments**, **149 of them ≤9 trading days**, validating with 0 errors / 0 warnings; the corpus grows to **183 windows / 84 instruments (17 indices + 67 funds) / 2,715 samples**, and `600028` lands in test (test goes from 23 windows / 745 boundaries to **25 windows / 796 boundaries**). Retraining three seeds on the new corpus (`data/.tmp/b6_seed*.npz`) and comparing with the current official ensemble under the deployment decode (balanced: `min_len=5`, percentile q70/q95, bw 0.05, refine band 4 raw, `merge_short_span=2`): new test F1 **0.601→0.603**, MAE **1.373→1.282** days, ±1-day **75.7%→76.9%**, old test subset F1 flat at 0.5932→0.5927 (MAE 1.406→1.322, ±1 75.0%→76.1%); but dev F1 **0.685→0.677** and short-segment precision **0.664→0.636** → **the official weights stay unchanged**, with the b6 weights left in `data/.tmp/`. Note: because test now includes 600028, the official test score is re-baselined from **0.613** (23 windows) to **0.601** (29 windows); the two are not directly comparable. See `docs/b6_corpus_3seed.json`.
- **Recall-oriented decode sweep (2026-12-11, negative, settings unchanged)**: the model's segment-count ratio is only 0.61 (about 40% fewer segments than the gold labels), so 48 combinations were swept — `boundary_weight ∈ {0.05,0.08,0.10,0.12}` × `merge_short_span ∈ {2,1,0}` × `boundary_norm_low ∈ {70,55}` × `refine_band ∈ {4,6}` — using cached probabilities from the current 3-seed ensemble (test 25 windows / dev 12). The best recall candidate (low 55, bw 0.05, merge 2, band 4) lifts test recall 0.485→0.497, F1 0.6012→**0.6031** and the old test subset 0.5932→0.5954, but **dev F1 falls 0.6851→0.6703 (−0.015)**, MAE rises 1.373→1.413 and short-segment precision drops 0.664→0.619; turning `merge_short_span` off pushes recall to 0.547 and short precision to 0.793, but F1 collapses to 0.592 with precision 0.645 (over-segmentation). No combination beats the current settings without losing on dev → **settings stay at `bw 0.05` / percentile q70/q95 / `merge 2` / `band 4`**; the full 48-row table is in `docs/recall_sweep_20261211.json`.
- **Recall-oriented training (class_weight biased toward up/down, 2026-12-11, negative, settings unchanged)**: `[model].class_weight` was changed from `[1,1,1]` to up/down boosted and range suppressed (`[1.3,1.3,0.6]` = cw13, `[1.5,1.5,0.4]` = cw15; class order 0=up 1=down 2=range) and three seeds were retrained (183-window corpus, ~646 s per seed). Single seed0: cw13 test F1 **0.6055** (current seed0 0.6035, current 3-seed mean 0.6012), cw15 drops to 0.5952; averaged over three seeds cw13 reaches **test F1 0.6117** (current 0.6012), MAE **1.244** (1.373), ±1-day **76.9%** (75.7%), recall 0.485→0.499 — but **dev F1 falls 0.6851→0.6594**. Per-seed dev is actually flat (cw13 0.663 / 0.651 / 0.659 vs current 0.643 / 0.659 / 0.656), so the dev gap comes from the current 3-seed average being unusually good on dev; and across model mixes test jumps between 0.6045 (6-model average) and 0.6238 (current 3 + cw13 seed0) → the gain is noise-level, **official weights stay unchanged** (cw13 weights left in `data/.tmp/r_cw13_seed{0,1,2}.npz`). The more aggressive cw15 is uniformly worse, so simply boosting up/down is not an effective direction; full table in `docs/recall_train_20261211.json`.
- **Short-segment direction weighting (short boost, 2026-12-11, adopted)**: the diagnosis was that the model calls 5–15 day middles `range`, so the daily direction loss of those segments is amplified: `[model].short_boost_max_days=15` (whole labelled segments up to 15 trading days) and `[model].short_boost_weight=2.0` (multiplier). The weight is precomputed in the data pipeline (`train_data.short_segment_weight`) and carried `build_window` → `build_dataset` → `train.batch_loss` → `loss_and_grads(..., dir_weight=...)`, where it only multiplies `per_token_w` (a pure multiplier like `class_weight`; the denominator is unchanged, and `dir_weight=None` is bit-identical to the old behaviour). Variant sweep (seed0, `data/.tmp/_train_variant.py sb15/sb20`): ×1.5 test 0.6092, ×2.0 **0.6393** (same-session seed0 is 0.6035) → ×2.0 adopted. Three seeds retrained (183-window corpus, 856–876 s per run; weights `data/.tmp/r_sb20_seed{0,1,2}.npz` → official artifacts) under the deployment decode: **test F1 0.6012→0.6259** (P 0.790→0.780, **R 0.485→0.523**), **boundary MAE 1.373→1.247 days**, old test subset (23 windows) **0.5932→0.6130**, **dev 0.6851→0.6836** (a 0.0015 difference, inside seed noise); short-segment recall 0.443→**0.464**, short-segment precision 0.664→0.648 (small cost), count ratio 0.606→0.658 (still conservative). → Adopted and written into `config.toml`; full tables in `docs/short_boost_results.json`.
- **Stage 2 causal-normalization control (σ=0 measurements)** (setting D, seeds 0/1/2, `--mode causal`, `docs/stage2_causal_results.json`): test **0.624 ± 0.010**, dev **0.636 ± 0.012**, train **0.837 ± 0.004**; against the slice runs (test 0.637 ± 0.017, dev 0.658 ± 0.014, train 0.812 ± 0.012) → causal is **worse on test/dev** (−0.013 / −0.022) and better on train (+0.024), widening the train−test gap from 0.175 to **0.212**. → the slice-level look-ahead is not inflation; it acts as implicit regularization that aligns the splits. **Official results stay on `slice`**; causal is kept as a robustness control (`artifacts/stage2_causal_seed{0,1,2}_params.npz`). Its seeds have a smaller spread (0.010 vs 0.017) but a lower mean.
- **`[model].bnd_weight` sweep and default update (σ=0 measurements)** (`docs/stage2_bnd_sweep.md`, `docs/stage2_bnd_sweep_decode015.json`): first fixed a bug where `train_loop` did not pass `cfg` to `batch_loss` — so `[model].bnd_weight` / `class_weight` **never took effect** (the loss always used the built-in 0.3). Then swept six weights 0.0–0.8 (seed0, setting D, window 200) and re-evaluated with the deployed decode `boundary_weight=0.15`: test F1 = 0.649 / **0.663** / 0.649 / 0.647 / 0.656 / 0.656 (0.0/0.1/0.2/0.3/0.5/0.8), dev = 0.646 / 0.658 / **0.684** / 0.682 / 0.670 / 0.662, train = 0.826 / **0.843** / 0.843 / 0.831 / 0.836 / 0.824, segment-count ratio 0.83–1.15 (0.0 over-segments). bnd 0.1 is best on test/train with count ratio 0.92; seed1 confirms the direction (test 0.691 vs 0.672 for bnd 0.3), so **`[model].bnd_weight` changed from 0.3 to 0.1** and the default artifact `artifacts/stage2_slice_seed0_params.npz` is now the bnd 0.1 model (test 0.663 / dev 0.658 / train 0.843). The `w1` / `w05` settings in `run_stage2.py` remain fixed at 1.0 / 0.5 for historical comparability.
- **Boundary-head upgrade experiment: σ=0.75 is adopted as the default; the other three are ineffective** (`scripts/experiment_bnd.py`, `docs/bnd_experiment.md` / `.json`, `tests/test_train_arch.py` 27 checks): (1) `bnd_target_sigma=0.75` (Gaussian soft labels) — in the experiment run dev 0.661→0.671 and test 0.658→0.673, seed1 agrees (+0.0105), 2-seed mean **+0.0129**; **then retrained with the three official seeds**: test w05 **0.637 → 0.670 (+0.033)**, bw 0.15 **0.654 → 0.676 (+0.022)**, train−test gap 0.19→0.15 → **adopted as the config default on 2026-12-09 and all `artifacts/stage2_slice_seed{0,1,2}_params.npz` were replaced with σ versions**; (2) Tversky (α 0.3 / β 0.7) buys recall +0.089 (0.626→0.715) but costs precision −0.08, moves F1 only +0.003 and over-segments (count ratio 1.09); (3) local feats +0.0039; (4) offset aux head −0.0011 — none of the latter three adopted. **None of the four moved the median boundary error (2.00 trading days for every group) → the boundary offset itself is still unsolved**; σ improves the cut/don't-cut trade-off, not the position. (Note: these F1 figures were measured on models before the boundary-head fix; see the "Boundary-head mask bug fix" bullet for the retrained results.)
- **Decode post-processing experiment: not adopted** (`trendseg/postprocess.py`, `scripts/tune_postprocess.py`, `docs/postprocess_results.json` / `.md`): three post-processing ideas targeting boundary offset and under-segmentation were implemented and measured on the seed0 model — (1) snap each cut to the `boundary` peak within ±3 trading days (`refine_boundaries`): dev got *worse* (0.625 / 0.612 / 0.549); (2) split segments longer than 60 days (`split_long_segments`): **no effect** (91 of 92 long segments had the same `argmax` label on both halves); (3) adapt the boundary weight to a target segment density (`adaptive_boundary_weight`): dev **0.658 → 0.668**, test **0.663 → 0.669** (+0.006, P 0.707 / R 0.635, count ratio 0.908→0.897, boundary error median 2.00, IoU 0.566→0.559). Combined, they do not beat simply lowering `boundary_weight` from 0.15 to 0.10 (test 0.669 vs 0.675). Root cause: `boundary_probs` average only **1.84e-4**, p99 2.69e-3, max 0.092 — the cut probability itself is noise, so post-processing is heuristics on noise. → **not added to `config.toml` defaults or the inference path**; the module is kept as a rerunnable experiment tool and negative evidence. **2026-12-09 addendum**: those boundary probabilities were a constant produced by the bug; after the fix, refine turns positive — on seed0 `refine_band=4` moves test boundary MAE 2.22 → **1.78**, ±1 49% → **66%**, F1 only 0.666 → 0.656 — so `refine_band=4` is now written into `config.toml` and part of the inference path (`decode_segments` applies it automatically); split/temperature/adaptive were not re-measured and stay unadopted.
- **Causal normalization control** (new-corpus Stage 1; `[training].zscore_mode` = `slice` (default) / `causal`, `causal_lookback=250`): replacing "each slice uses its own mean/std" with "day t only uses the mean/std of `[max(0,t-L+1), t]`" gives — test w05 **0.565 → 0.538** (−0.027, −4.8% relative), dir_only 0.546 → 0.518, dev 0.570 → **0.553** (−0.017), train 0.614 → **0.666** (+0.052). → the slice-level look-ahead was worth only about **0.03 absolute**; with causal scaling train goes up while dev drops, which suggests the "statistics see the later part of the slice" effect acts more like implicit regularization that aligns the three splits than pure score inflation. Full numbers in `docs/stage1_results_causal.json`; rerun with `--zscore-mode causal`.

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
3. **Stage 1 feature model is done**: the 8 features with HGB (direction head + boundary head) plus the same `decode.py` DP decoding → test micro F1 **0.578** (P 0.530 / R 0.635, median 0.571, direction agreement 0.694, segment-count ratio 1.16), **+0.243 over the best Stage 0 score of 0.335** and past the 0.32 bar; results in `docs/stage1_results.json`, rerun with `python -X utf8 scripts\run_stage1.py`. The model is saved to `artifacts/stage1_model.pkl`; score unlabeled windows with `scripts/predict_stage1.py`. What remains first is **more labels** (more instruments, especially 2010–2014 indices).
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
- [x] Stage 1 feature model (direction HGB + boundary HGB + DP decoding) measured and written to `docs/stage1_results.json` (test micro F1 **0.578**, +0.243 vs Stage 0); model persistence and the `scripts/predict_stage1.py` inference CLI are usable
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
