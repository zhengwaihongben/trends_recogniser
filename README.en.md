**English** · [繁體中文](README.md)

---

# trends_recogniser

A **trend segmentation labeling** sub-project for fund NAV curves: it splits a NAV history into consecutive "uptrend / downtrend / sideways range" segments and marks the turning points. The output is segmented label data ready for machine-learning training.

The goal is not trading signals but an objective description of "what trend is this fund in during this stretch" — the existing z-score event detection in `fund_analyzer` catches only 1–11 trading-day spikes, not the 1–5 month trends. Those are different scales.

> This project started from a `基金趨勢識別子專案_交接.md` handover note that was lost in an accidental deletion and cannot be recovered. **This README is now the authoritative description of the project**; the formal contract for labeling rules remains `labeling_spec.md`.

## 1. Core Design Decisions (read this first; everything below follows from it)

| Decision | Content | Why |
|---|---|---|
| Task form | **Dense per-day classification** (temporal segmentation), not "cut a window → predict one label" | If the input window is the segment and the output is its label, the model only has to learn `sign(NAV_end − NAV_start)`; and at inference time the segment end is still unknown, so such training cannot answer "what is this stretch doing now" |
| Inference mode | **Offline (retrospective)** first: the whole history is visible, Viterbi global decoding | You want "segment correctly when reviewing", not "predict tomorrow" |
| Scale | Main segments `main`: `up`/`down` at least 10 trading days (10–19 days only a warning), `warn_len = 20`; `range` is never length-checked. Sub-segments `sub`: at least 5 days, **not enabled yet** | The ML model only learns "up" and "down", so the minimum length constrains only those two; `range` is the directionless residue and even one day is legal |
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
annotate_gui.py           graphical launcher: fetch, fetch-and-label, list, delete-this-window
annotate_gui_logic.py     pure logic for the launcher (list union, status, delete/move)
annotate.py               legacy command-line Q&A flow (CLI)
annotate.bat              double-click entry (= annotate_gui.py); annotate_gui.bat is identical
annotate_cli.bat          legacy CLI entry (= annotate.py)
scripts/
  fetch_nav.py            batch NAV fetching (--start/--end/--refresh/--full)
  fetch_windows.py        batch-fetch multiple windows from a list
  make_candidates.py      generate pre-label candidate files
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
tests/                    6 test files, each runnable independently
docs/
  fund_analyzer_整合開發說明.md   integration spec for the fund_analyzer developer agent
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
| error | `too_short` | `up`/`down` shorter than `min_len` (`main` = 10 days, `sub` = 5 days, `sub` not yet enabled); `range` is not checked |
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
| Direction and length rules | ✅ | `min_len = 10` / `warn_len = 20` apply only to `up`/`down`; `label_endpoint` is now an error |
| Pre-labeler | ✅ | HMM + binary segmentation + slope rules ensembled, with `confidence` |
| Docs | ✅ | `labeling_spec.md`, `docs/fund_analyzer_整合開發說明.md`, this README in both languages |
| Tests | ✅ | 6 suites green, 848 checks total: 42 / 136 / 166 / 105 / 327 / 72 |

### Partially done

| Item | Current state | Gap |
|---|---|---|
| Label data | 29 windows, 508 segments, 15 funds | 16 segments still have `source=model` (`012553` all 12, `004877` 2, `023313` 2) and are unreviewed, so they are not gold |
| Evaluator | `scripts/_gold_draft.py` once computed boundary F1 = 0.17 | That used a draft rebuilt from a verbal description as gold, not ground truth; there is no proper `trendseg/eval.py` |
| fund_analyzer integration | The other side already has an entry point (`fa/gui/trend_label.py` calls this project's labeler) | The data contract moved to multi-window filenames; the spec under `docs/` needs syncing |

## 6. Data Inventory (2026-12-06)

Actual counts (rerun anytime):

```bat
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -c "import glob,csv,os; [print(d, len(glob.glob(d+'/*.csv'))) for d in ('data/non_labelled','data/labelled','data/candidates','data/in_progress','data/retired_raw')]"
```

```
data/non_labelled 11
data/labelled 29
data/candidates 9
data/in_progress 0
data/retired_raw 19
```

- Labeled windows: **29**
- Total segments: **508** (`human` 21, `human_edited` 471, `model` 16)
- Funds covered: **15**
- Awaiting labeling: **11** funds in `non_labelled`
- Pre-label candidates: **9** funds in `candidates` (excluding `000369`, which has labels only)
- Archived raw NAV: **19** files in `retired_raw` (2 are `_1` duplicates from name clashes)

Labeled volume per fund (windows / segments, with `human` + `human_edited` in parentheses):

| Fund | Windows | Segments | Confirmed segments |
|---|---|---|---|
| 000083 | 1 | 21 | 21 |
| 000216 | 1 | 21 | 21 |
| 000834 | 1 | 23 | 23 |
| 002910 | 4 | 50 | 50 |
| 004320 | 4 | 51 | 51 |
| 004877 | 1 | 13 | 11 |
| 012553 | 1 | 12 | 0 |
| 013415 | 3 | 61 | 61 |
| 014127 | 1 | 14 | 14 |
| 016452 | 1 | 11 | 11 |
| 016500 | 2 | 49 | 49 |
| 018147 | 2 | 23 | 23 |
| 023313 | 1 | 8 | 6 |
| 110020 | 1 | 28 | 28 |
| 161725 | 5 | 123 | 123 |

**Known data-quality problem**: the `labelled` files for `012553` and `023313` still contain `source=model` segments — pre-label seeds that landed directly in the formal directory without human review; `004877` has 2 more `model` segments. Before treating them as ground truth, sweep them in the GUI and press `p` on each segment.

## 7. Not Started and Next Steps

Not started (the actual ML work):

- `trendseg/eval.py`: boundary F1 (±5 trading days), direction agreement rate, segment-count ratio
- Synthetic data generator (regime-switching, parameters calibrated to real statistics)
- Baselines: formal scores for the 3-state HMM and the multi-scale rules
- Training-window slicing (`training.window = 250`, `stride = 20`)
- Per-day 3-class model (1D U-Net + Viterbi/dynamic-programming decoding) — `torch` is not installed
- Multi-scale (`main` + `sub`), online (causal) mode, the `shock` second layer

Recommended order:

1. **Complete the labels (human)**: first review the `model` segments in `012553`, `023313` and `004877`, then label the 11 windows in `non_labelled`.
2. **Evaluator (no human effort)**: `trendseg/eval.py` — precision / recall / F1 for boundary detection under a ±5 trading-day tolerance; sample the predicted label at each gold segment midpoint for the direction agreement rate; segment-count ratio and mean segment length difference. Use it first to measure "pre-labeler vs ground truth" and decide whether silver labels can serve as training data.
3. **Synthetic data + baselines**: calibrate the generator parameters from real statistics; HMM/rule baselines establish a lower-bound score.
4. **Model**: 1D U-Net with per-day 3 classes plus a boundary head plus dynamic-programming decoding. Leave-one-fund-out testing.

### Acceptance criteria (provisional)

- Boundary F1 (±5 trading days) ≥ 0.6 to count as "usable"
- Direction agreement rate ≥ 0.8
- Segment count within 30% of gold
- Must not only look good on one fund: at least 4 funds spanning different volatility profiles

## 8. Environment and Tests

Always use the Python 3.12 executable from the conda env `machine_learning`, and put that env's `Library\bin` at the front of `PATH`:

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
| `tests/test_dataio_dirs.py` | 136 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS (network endpoint tests SKIP by default) |
| `tests/test_annotate.py` | 105 | ALL PASS |
| `tests/test_annotate_gui.py` | 327 | PASS |
| `tests/test_labeler.py` | 72 | ALL PASS |

Installed in `machine_learning`: numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.1, scikit-learn 1.9.1, akshare 1.20.74, tkinter 8.6.
Not installed: `torch` (only needed for the model stage).

## 9. Known Issues and TODO

- [ ] The `source=model` segments in `012553`, `023313` and `004877` need per-segment human confirmation before they count as ground truth
- [ ] `trendseg/eval.py` does not exist yet
- [ ] `docs/fund_analyzer_整合開發說明.md` needs syncing with the new multi-window filename contract
- [ ] `data/.autosave/` still holds drafts with the pre-rename filenames (such as `000369.csv`), so Ctrl+D does not match the new windows
- [ ] `annotate.py` (CLI) and `annotate_gui.py` duplicate some logic and could be consolidated later
- [ ] The project has no git repo; at minimum `git init` for protection (an entire directory was once deleted unrecoverably)
