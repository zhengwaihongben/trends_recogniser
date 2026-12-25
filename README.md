**繁體中文** · [English](README.en.md)

---

# trends_recogniser

股票價格、基金淨值走勢的**趨勢分段標注**機器學習項目：把一條淨值曲線切成一段一段的「上漲／下跌／區間波動」，並標出轉折點。產出的是可供機器學習訓練的分段標注資料。

**本專案是獨立專案**：概念上受 `fund_analyzer` 的淨值事件偵測啟發，但不屬於它的子專案、不依賴它的程式碼或資料格式，可單獨安裝、執行與部署（唯一接觸點是 [`docs/fund_analyzer_整合開發說明.md`](docs/fund_analyzer_整合開發說明.md) 的可選整合）。目標不是交易訊號，而是客觀描述「這段期間在走什麼趨勢」；`fund_analyzer` 的 z-score 事件偵測抓的是 1–11 個交易日的急漲急跌，本專案處理的是 1–5 個月等級的趨勢段。

## 1. 簡介

### 1.1 專案包含什麼

| 模型／程式 | 範圍 | 方法 | 成品與入口 |
|---|---|---|---|
| **統一模型** | 指數、個股、基金混合訓練（`data/labelled/`，206 窗／91 檔標的） | **Stage 2：膨脹卷積 CNN（主力，3 種子平均）**；Stage 1 GBDT 與 Stage 0 規則 baseline 為對照 | `config.toml`；`artifacts/stage1_model.pkl`、`artifacts/stage2_causal_seed{0,1,2}_params.npz`（另保留 slice 對照）；`predict_gui.bat`／`scripts/predict_stage2.py` |
| **股票專用模型** | A 股／美股，獨立資料與切分（`data/stock/`，134 窗／48 檔） | 股票-only dense CNN（seed0）＋ HistGBDT 段分類器（seed0）＋混合 DP | `config.stock.toml`；`artifacts/stock/dense_seed0_params.npz`、`segment_clf_seed0.pkl`／`.json`；`predict_stock_gui.bat`／`scripts/predict_stock.py` |
| **人工標注程式** | 基金／指數／個股的窗口 | tkinter＋matplotlib 標注器；圖形啟動窗、股票專用入口與舊命令列流程 | 雙擊 `annotate.bat`、`annotate_stock.bat`、`annotate_cli.bat`；本體 `tools/labeler.py`、`annotate_gui.py`、`annotate.py` |

詳細訓練方法見 §3、§4；標注與資料格式見 §5。所有已訓練模型與備份都保留在 `artifacts/` 與 `artifacts/stock/`，不可刪除。

### 1.2 核心概念

| 主題 | 設計 |
|---|---|
| 任務形式 | 逐日密集分類（temporal segmentation），不是「輸入一窗→輸出一個標籤」；推論是離線回顧式，看完整歷史後以 DP 全域解碼。 |
| 尺度 | 主段 `main`：`up`／`down` 最短 **5** 個交易日（5–19 日只提示，`warn_len = 20`；2026-12-09 由 10 下修），`range` 不檢查長度；次段 `sub` 最短 5 日、尚未啟用。 |
| 標籤與端點 | `up` 需 `NAV_end > NAV_start`、`down` 需 `NAV_end < NAV_start`，否則為 `label_endpoint` error（`Ctrl+E` 會擋下）；端點位移 `abs(Δlog) <= 0.05` 可判 `range`，人工可覆寫；`source` 記錄 `model`／`model_ok`／`human`／`human_edited`／`deleted`。 |
| 數值與段落 | 一律用 `log(NAV)`；段落無空隙鋪滿、含頭含尾、轉折點＝下一段 start；段內單日暴動不切段，未來另立 shock 層。 |

架構介面與逐鍵設定見 [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md)；最新數值與設定以本文件與 `config.toml`／`config.stock.toml` 為準。

### 1.3 主要入口

| 入口 | 作用 |
|---|---|
| `annotate.bat` | 標注圖形啟動窗：抓取、抓取並標注、清單、複核可疑段 |
| `annotate_stock.bat` | 股票專用標注（`TRENDSEG_CONFIG=config.stock.toml`，隔離 `data/stock/`） |
| `annotate_cli.bat` | 舊的命令列問答流程（`annotate.py`） |
| `tools/labeler.py` | 標注器本體（GUI；可由啟動窗或命令列直接開） |
| `predict_gui.bat` | 統一模型推論 GUI（`tools/predict_gui.py`） |
| `predict_stock_gui.bat` | 股票 v3 推論 GUI（`tools/predict_stock_gui.py`） |
| `train.bat` | 訓練入口（固定正確的 Python；需先允許訓練） |
| `run_tests.bat` | 跑全部 38 套測試 |

環境與手動執行方式見 §5.6。

### 1.4 展示

[模型劃分趨勢](trends_recogniser_display/display_NVDA.mp4)

[人工標注](trends_recogniser_display/manual_annotation.png)

其他展示內容可見於 [trends_recogniser_display](trends_recogniser_display)

## 2. 目錄結構

```
trendseg/                       純計算層（不碰 GUI；網路抓取集中在 fetch 系列）
  __init__.py                   套件初始化與執行環境 bootstrap
  _env.py                       conda 環境的 BLAS DLL 搜尋路徑前處理
  dataio.py                     資料目錄常數、檔名規則、載入／裁切／歸檔
  assets.py                     資產類別判定（指數／個股／基金）
  fileio.py                     原子寫入與時間戳備份
  fetch.py / fetch_index.py / fetch_us.py / stockfetch.py / navsource.py   淨值、指數、個股抓取與統一入口
  labeling.py                   標注檔 schema、載入／儲存、validate() 驗證規則
  prelabel.py                   預標器（3 狀態 HMM＋二元分割＋多窗斜率規則）
  window.py                     標注窗口（DEFAULT_START = 2024-01-01）
  train_data.py                 特徵、資料集建構與監督遮罩
  model.py / train.py           numpy 手寫膨脹 CNN 前後向與 Adam 訓練迴圈
  decode.py / fitseg.py         DP 分段解碼／段級線性擬合切點（fitseg 預設關閉）
  eval.py / baseline.py         邊界與方向指標／Stage 0 對照
  stage1.py                     Stage 1 特徵模型（sklearn HGB）
  postprocess.py                邊界微調、長段補切、機率校正等後處理
  conflicts.py / gt_rules.py    GT 可疑段掃描、粒度規則稽核
  provenance.py                 訓練指紋（git_head／dataset／config sha256）
  stock_common.py               股票模型共用（config.stock、manifest、特徵名稱）
  stock_split.py                股票 symbol-disjoint split（A／US 分層、凍結 v3）
  stock_eval.py                 股票 dense／hybrid 評估與彙總
  segment_features.py           段級 shape_v1 形狀特徵（49 維）
  segment_dataset.py            段樣本資料集（正樣本＋mixed 負樣本＋分組）
  segment_model.py              HistGBDT 段分類器、溫度校準、長度先驗、ensemble
  segment_decode.py             混合 DP（候選切點＋分類器＋邊界項＋refine／merge）
tools/                          標注器與推論 GUI
  labeler.py / labeler_logic.py 人工標注器與純函式層
  tooltip.py                    工具列提示文字
  predict_logic.py / predict_gui.py   統一模型推論（純邏輯／GUI）
  predict_stock_logic.py / predict_stock_gui.py  股票模型推論（純邏輯／GUI）
annotate_gui.py / annotate_gui_logic.py / annotate_common.py  圖形啟動窗、純邏輯、共用流程
annotate.py                     舊的命令列問答流程（CLI）
annotate.bat / annotate_stock.bat / annotate_cli.bat  標注入口
predict_gui.bat / predict_stock_gui.bat  推論 GUI 入口
run_tests.bat                   跑所有 tests\test_*.py（自製 check 收集器，非 pytest）
train.bat                       訓練入口（固定正確 Python；未允許訓練會拒絕）
scripts/                        批次抓取、訓練、評估、推論與 GT 維護（分類見下方）
tests/                          38 個測試檔，全部可獨立執行
docs/                           模型結果、訓練架構、語料與標注文件
config.toml                     統一模型的唯一參數來源
config.stock.toml               股票專用模型設定（TRENDSEG_CONFIG=config.stock.toml）
data/                           統一模型資料（non_labelled、labelled、in_progress、candidates、retired_raw…）
data/stock/                     股票專用資料（labelled、non_labelled、split 計畫、annotation_batch 等）
artifacts/                      統一模型成品（stage1_model.pkl、stage2_causal_seed*、stage2_slice_seed*）
artifacts/stock/                股票模型成品（dense_seed0、segment_clf_seed0；v1/v2/v3 備份子目錄）
outputs/                        推論匯出預設目的地（可重建；已忽略）
labeling_spec.md                標注規格（尺度、慣例、驗證規則、pilot 流程）
requirements.txt                直接依賴（numpy／pandas／matplotlib／scikit-learn；Python ≥ 3.11）
LICENSE                         Apache-2.0
```

`scripts/` 內依用途分組：

- **抓取／資料準備**：`fetch_nav.py`、`fetch_index.py`、`fetch_stock.py`、`fetch_windows.py`、`make_candidates.py`、`plan_train_windows.py`、`pick_old_funds.py`、`pick_sector_funds.py`、`prepare_stock_batch.py`、`sync_stock_data.py`
- **統一模型**：`run_baseline.py`、`run_stage1.py`、`predict_stage1.py`、`run_stage2.py`、`predict_stage2.py`、`eval_ensemble.py`、`eval_fitseg.py`、`eval_error_analysis.py`、`feature_ext_report.py`、`experiment_bnd.py`、`probe_range_amplitude.py`、`probe_range_bias.py`、`probe_range_prob.py`、`tune_postprocess.py`、`sweep_decode.py`、`deploy_compare.py`、`report_by_asset.py`、`build_train_manifest.py`
- **股票模型**：`freeze_stock_test.py`、`build_stock_manifest.py`、`build_segment_dataset.py`、`train_stock_dense.py`、`train_stock_segment.py`、`eval_stock_model.py`、`predict_stock.py`
- **GT／標注維護**：`gt_lint.py`、`gt_ceiling.py`、`gt_conflicts.py`、`gt_p1_audit.py`、`gt_rules_audit.py`、`gt_rules_apply.py`、`gt_normalize.py`、`gt_fix_endpoints.py`、`gt_leak_plan.py`、`gt_flipflop_plan.py`、`gt_apply_merges.py`、`gt_split_plan.py`、`gt_range_audit.py`、`gt_range_repair_eval.py`、`gt_range_apply_b.py`、`gt_range_wide_plan.py`、`gt_range_relabel.py`、`gt_range_split_plan.py`、`gt_cleanup_loop.py`、`ai_segment.py`、`stock_ceiling_threeway.py`、`validate_labels.py`
- **一次性／輔助**：`migrate_filenames.py`、`trim_raw_window.py`、`_*.py`

檔名一律是 `<代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv`；同一標的可有多個窗口並存。`data/non_labelled/` 是原始資料、`data/labelled/` 是已完成標注、`data/in_progress/` 是未完成標注、`data/candidates/` 是可重建預標、`data/retired_raw/` 是完成後的原始歸檔；`data/.autosave/`、`data/.tmp/` 保存草稿與備份。股票專用模型使用相同結構，根目錄改為 `data/stock/`；統一模型與股票模型的資料、設定、權重完全隔離。

## 3. 股票專用模型（v3，2026-12-21 定稿）

股票專用模型只訓練 A 股／美股，資料、設定（`config.stock.toml`）、split（`data/stock/split_v3.json`）與成品（`artifacts/stock/`）全部獨立；與統一模型互不影響。完整開發與調參紀錄見 [`docs/stock_model_results.md`](docs/stock_model_results.md) 與 [`stock_trend_plan.md`](stock_trend_plan.md)。

### 3.1 資料與切分

- 語料：`data/stock/labelled/` 共 **134 個標注檔／48 檔標的（A 股 24、美股 24）／9,443 段／96,979 個交易日**，validate 0 error。
- split v3：train **28 檔／82 窗／5,751 段**；dev **10 檔／24 窗／1,659 段**；test **10 檔／28 窗／2,033 段／20,064 個交易日**。test 已封存於 `data/stock/split_v3_test_freeze.json`，不再用於任何選參。
- 資料隔離：未標注原始資料在 `data/stock/non_labelled/`，歸檔在 `data/stock/retired_raw/`，候選在 `data/stock/candidates/`；標注入口是 `annotate_stock.bat`（自動設定 `TRENDSEG_CONFIG=config.stock.toml`）。
- `config.stock.toml` 的 `[assets].stocks` 列出 37 檔 A 股代碼（v4 新增 12 檔）；股票代碼判定與抓取分流見 §5.5。
- 盤點（2026-12-21）：`data/stock/non_labelled/` 有 70 個待標注窗口（既有 22＋v4 新抓 48）；`retired_raw/` 131 個。

### 3.2 特徵

股票模型有兩組特徵，皆由 `config.stock.toml` 控制：

- **Dense CNN 特徵（ext12，12 維）**：統一模型的 8 欄加 4 欄股票擴充。
  - 8 欄：`log_nav_z`、`ret_z`、`ret5_z`、`std20`、`std60`、`ma20_gap`、`ma60_gap`、`dd60`
  - 4 欄：`dist_hi20`（`log(NAV_t / 20 日高點)`）、`dist_lo20`（`log(NAV_t / 20 日低點)`）、`amp20`（20 日 log 高低差）、`dd120`（`log(NAV_t / 120 日高點)`）
  - 以 200 個交易日為窗，預設做 causal 滾動 250 日 z-score 標準化（`[training].zscore_mode = "causal"`）。
- **段分類器特徵（shape_v1，49 維）**：每段重採樣成 32 點的相對路徑，加上 17 個形狀統計：`length`、`total_return`、`mean_return`、`std_return`、`skew_return`、`up_ratio`、`slope`、`slope_t`、`r2`、`max_drawdown`、`drawdown_pos`、`max_runup`、`runup_pos`、`max_gain`、`max_loss`、`autocorr1`、`log_length`。
- 段樣本由 `scripts/build_segment_dataset.py` 產生：類別 `up`／`down`／`range`／`mixed`，除了完整段，還包含每段 2 個子區間與等量的 mixed 負樣本；train 32,286 筆、dev 9,214 筆（含子段與 mixed 後）。

### 3.3 訓練方法

**Dense CNN（股票-only）**

- `scripts/train_stock_dense.py` 使用 `trendseg/model.py`、`trendseg/train.py`、`trendseg/train_data.py` 的同一個膨脹 CNN 與訓練迴圈，但資料只取 `config.stock.toml` 指向的 `data/stock/` 與 v3 split。
- 設定：hidden 64、dilations 1／2／4、window 200、stride 20、causal 標準化；方向損失採 segment 等權（`dir_weight_mode = "segment"`）；股票 dense 的 `class_weight = [1, 1, 1.2]`（range 略加權）；邊界品質沿用 σ=0.75 高斯軟標籤與 `bnd_weight = 0.1`；解碼使用 dir_only（`boundary_weight = 0.0`）。
- 訓練：Adam（`lr=1e-3`、`weight_decay=1e-4`）、batch 16、最多 80 epochs、patience 8（dev loss）；v3 最終只保留 seed0，3-seed baseline 留在 `artifacts/stock/v3_baseline_3seed/`。
- 重現（需 `--i-know-this-trains` 或環境變數 `TRENDSEG_ALLOW_TRAIN=1`）：

```bat
python -X utf8 scripts\train_stock_dense.py --seed 0 --i-know-this-trains
```

預設輸出 `artifacts/stock/dense_seed0_params.npz` 與 `docs/stock_dense_baseline.json`。

**段分類器（HistGBDT）**

- 先建資料集，再訓練 `trendseg/segment_model.py` 的 4 類 HistGBDT（sklearn `HistGradientBoostingClassifier`），輸入 shape_v1 特徵。
- 最終設定（hpA）：`max_iter=450`、`learning_rate=0.045`、`max_leaf_nodes=31`、`min_samples_leaf=25`、`l2_regularization=2.0`；類別權重 `class_weight_mult = [1, 1, 1.6, 1]`；溫度校準 `T = 1.565`；長度先驗為 train 段長的高斯分布（`length_prior_sigma_days = 4.0`）。
- 訓練守門較嚴格：**同時**需要 `TRENDSEG_ALLOW_TRAIN=1` 與 `--i-know-this-trains`。

```bat
python -X utf8 scripts\build_segment_dataset.py --splits train,dev
set TRENDSEG_ALLOW_TRAIN=1
python -X utf8 scripts\train_stock_segment.py --seed 0 --i-know-this-trains
```

輸出 `artifacts/stock/segment_clf_seed0.pkl`、`.json` 與 `docs/stock_segment_results.json`。

**混合 DP（方案 A）**

- 最終配置是 dense seed0＋段分類器 seed0。段分類器輸出 up／down／range／mixed 機率，混合 DP 再合併 dense 的逐日方向與候選切點。
- 解碼設定：`boundary_weight=4.0`、`direction_weight=7.0`、`segment_penalty=-7.0`、`merge_short_span=2`、`candidate_top_k=75`、`candidate_quantile=0.85`、`candidate_zigzag_threshold=0.04`、`candidate_extrema_window=5`、類別 bias（up／down／range）=（0／−0.3／+0.4）、refine 關閉；長度先驗與 segment prior 權重為 0。
- 評估：

```bat
python -X utf8 scripts\eval_stock_model.py --split dev
python -X utf8 scripts\eval_stock_model.py --split test
```

v3 的調參只使用 dev，最終設定只評估 test 一次。v2 的 107 窗結果與 v1 備份分別保留在 `docs/v2_final_107/`、`artifacts/stock/v1_backup/`（v3 baseline 3-seed 另在 `artifacts/stock/v3_baseline_3seed/`）。

### 3.4 結果

| 模型（v3 最終） | dev F1@5 | test F1@5 | test 方向一致 | test 段數比 | test MAE |
|---|---:|---:|---:|---:|---:|
| dense seed0（股票-only CNN，dir_only、ext12、range weight 1.2） | 0.7639 | **0.7777** | 0.7812 | 0.991 | 1.350 |
| 方案 A hybrid（dense seed0＋段分類器 seed0＋混合 DP） | **0.7713** | **0.7783** | 0.7848 | 1.004 | 1.213 |

- hybrid 比 dense 在 dev 高 **+0.0074**、test 只高 **+0.0006**，未達「≥ dense baseline + 0.02」門檻；其餘門檻皆達標：F1@5 ≥ 0.65、方向一致、A／US 兩個市場的退步不超過 0.05、段數比 0.85–1.15、MAE 低於 dense。
- 段分類器 dev：accuracy 0.6659、macro-F1 0.6897、mixed AUC 0.7878、ECE 0.1043→0.0264、mixed recall 0.608（未達初步目標 0.7）。
- 因此 v3 的結論是：**hybrid 已在 dev 穩定改善，但相對 dense 的 test 增益很小**；保留 hybrid 作為正式設定，同時保留 dense 作為對照。

### 3.5 推論與 v4 進度

- CLI：`scripts/predict_stock.py`（`--code`／`--start`／`--end` 或 `--csv`；預設載入 `artifacts/stock/` 的最終 seed0 模型）。
- GUI：`predict_stock_gui.bat`／`tools/predict_stock_gui.py`，支援代碼或 CSV、NAV／log(NAV) 顯示切換、重新解碼、匯出（預設建立 `outputs/<代碼>_<起日>_<迄日>/`）與 `--selftest`（69 checks）；圖表標題顯示「代碼 名稱 · 走勢與預測分段」，名稱查找順序為 `data/stock/symbol_names.json` → `stock_record.csv` → `annotation_batch_*.json` →（允許抓取時）網路。
- **v4 準備（2026-12-21）**：新增 24 檔股票（A 12／US 12）× 2 窗 = **48 窗、35,465 個交易日**，已抓入 `data/stock/non_labelled/` 待標注；`data/stock/annotation_batch_v4.json` 為 `ready_to_label`，`data/stock/split_v4_plan.json` 為 `awaiting_labels`。全部 72 檔的配額是 train 32／90 窗、dev 16／36 窗、test 24／56 窗；v4 乾淨 test 為新 14 檔／28 窗。規劃見 [`stock_v4_plan.md`](stock_v4_plan.md)。

## 4. 統一模型

統一模型把指數、個股、基金混在同一份語料中訓練，每個標的在切分時都是獨立分組；與股票專用模型完全分開。現行主力是 **Stage 2 膨脹卷積 CNN（3 種子平均）**，Stage 1 GBDT 與 Stage 0 規則 baseline 用於對照。

### 4.1 資料、特徵與切分

- 語料（2026-12-21 盤點）：`data/labelled/` **206 個標注檔／205 個可用窗／91 檔標的（17 指數＋23 個股／ETF＋51 檔基金）／6,851 段**；窗長 164–756 個交易日（中位 512 ≈ 2 年），每窗 5–99 段。`data/non_labelled/` 110 窗待標注、`candidates/` 52 檔、`retired_raw/` 208 檔。
- `build_dataset()`（`window = 200`）產出 **2,995 個樣本 × 200 日 × 8 個特徵**（205 窗、91 檔；`018147_20230317_20231205` 只有 164 日，不足一窗而跳過）。
- 8 個特徵（只用當日與以前資訊）：`log_nav_z`（log 淨值）、`ret_z`（日對數報酬）、`ret5_z`（5 日累積對數報酬）、`std20`／`std60`（日報酬滾動標準差）、`ma20_gap`／`ma60_gap`（log 淨值 − log 移動平均）、`dd60`（距 60 日高點的回撤）。
- 特徵標準化預設為因果式（`[training].zscore_mode = "causal"`，滾動 250 日 z-score）；`slice`（整窗均值／標準差）含未來資訊，只作上限對照。
- 切分（`docs/train_manifest.json`，2026-12-14 重建）：
  - 預設 `md5`：train 79 檔／168 窗、dev 4 檔／12 窗、test 8 檔／25 窗（段數基準 5,727／320／804）。
  - `asset`：train 76／168、dev 5／11、test 10／26；index／stock／fund 三池各自切分，確保 test 與 dev 有個股。
- 標注資料由 `trendseg/labeling.py` 驗證；資料格式與驗證規則見 §5.2。

### 4.2 模型路線

**Stage 0：規則 baseline**

- 全 range、3 狀態 HMM、規則斜率三種不學習的對照，舊 135 窗語料 test micro F1 分別為 0.000／0.335／0.392（`docs/baseline_stage0.json`）。真正的門檻是贏過 Stage 0 最好的 baseline，而不是勝過全 range 這種簡單下限。

**Stage 1：梯度提升樹（GBDT，對照組）**

- `sklearn.ensemble.HistGradientBoostingClassifier`，兩個獨立分類器：
  - 方向頭：每一天、8 特徵 → up／down／range。
  - 邊界頭：每一條 edge（`t → t+1`）、32 維（`x_t` 8＋`x_{t+1}` 8＋差值 8＋絕對差值 8）→ 是否切點。
- 設定：120 棵樹、`learning_rate=0.1`、`max_depth=6`、`min_samples_leaf=20`、`class_weight="balanced"`、`random_state=0`。方向樣本只取監督有效的日子（排除邊界 ±1 日與短段外），邊界樣本只取兩天都有標籤的 edge。
- 訓練約 2 分鐘、模型 1.78 MB，成品 `artifacts/stage1_model.pkl`；重跑 `scripts/run_stage1.py`（預設寫出 `docs/stage1_results.json`）。
- v7 GT 基準：test F1 **0.585**（±5 日；dir_only 0.584、w0.5 0.585、w1.0 0.580）、dev 0.536；段數比約 1.5–1.6（明顯過切），邊界頭幾乎沒有加分。它的角色是便宜、可解釋的下限對照。
- 注意：Stage 1 尚未在 2026-12-14 規則修正後的新 GT 重跑。

**Stage 2：膨脹卷積神經網路（主力）**

- 架構（`trendseg/model.py`，純 numpy，無 PyTorch／TensorFlow）：

```text
X (B, 200, 8)
 → Conv1d(8→64,  k=5, dilation=1) + ReLU   看前後 2 日
 → Conv1d(64→64, k=5, dilation=2) + ReLU   累積看前後 6 日
 → Conv1d(64→64, k=5, dilation=4) + ReLU   累積看前後 14 日
 → 殘差：hidden = h3 + X @ res_w
 → 方向頭 64→3（逐日）／邊界頭 128→1（逐 edge）
```

- 三層膨脹卷積的感受野共 29 日，涵蓋「幾天／十幾天／一個月」三個尺度；方向頭與邊界頭共享主幹。卷積用 `sliding_window_view` 的 `im2col`，反向傳播與 Adam 全部手寫；單模型權重約 169 KB，566 個交易日推論約 0.07 秒。
- 損失（三項）：方向交叉熵（`dir_weight_mode = "segment"`：每段總權重相同、段內每日 1/L；舊 `boost` 模式對 ≤15 日短段乘 2.0 仍可選）；邊界二元交叉熵，答案先高斯柔化（`bnd_target_sigma = 0.75`：真切點 1.0、前後一天 0.62、再遠 0.11），權重 `bnd_weight = 0.1`；邊界 ±1 日的方向不計分（`ignore_band_days = 1`）。
- 訓練：Adam（`lr=1e-3`、`weight_decay=1e-4`）、batch 16、最多 80 epochs、patience 8（監控 dev loss）。單一種子約 9–15 分鐘（CPU，183 窗語料實測 640–876 秒）。
- 3 個種子（`--seed 0/1/2`）各自獨立初始化與洗牌，推論時在機率空間平均（方向 softmax 與邊界 sigmoid 各取算術平均），再交給同一個 DP 解碼。正式部署用 3 種子平均是因為它在未參與調參的 dev 上更穩，不是因為 test F1 最高。單一 seed 之間的 test F1 差距可達 0.03。
- 解碼（`trendseg/decode.py`）：`config.toml` 現行部署 `boundary_weight = 0.0`（dir_only，2026-12-14 起）、`refine_band = 4`、`merge_short_span = 2`、`boundary_norm = "percentile"`（q70／q95）、`seg_prior_weight = 0.0`。`[fitseg]` 段級擬合融合預設關閉。

### 4.3 訓練與重現

- 設定來源是 `config.toml`；權重命名為 `artifacts/stage2_<mode>_seed{0,1,2}_params.npz`（`<mode>` 來自 `[training].zscore_mode`，現行是 `causal`）；`slice` 版本保留為對照。推論端會依設定自動載入同模式權重。
- Stage 1／Stage 2 訓練都需 `--i-know-this-trains` 或環境變數 `TRENDSEG_ALLOW_TRAIN=1`；`train.bat` 會處理這個守門（未允許時拒絕訓練）。

```bat
python -X utf8 scripts\run_stage1.py --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 0 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 1 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\run_stage2.py --mode causal --seed 2 --hidden 64 --epochs 80 --i-know-this-trains
python -X utf8 scripts\eval_fitseg.py
```

- 切分指紋：`scripts/build_train_manifest.py` 重建 `docs/train_manifest.json`；`trendseg/provenance.py` 把 `git_head`、dataset、config 的 sha256 寫入每個 npz 的 meta，方便重現。
- 其他評估工具：`eval_fitseg.py`（模型＋fitseg／官方解碼）、`eval_ensemble.py`（多 seed 機率平均）、`deploy_compare.py`（部署解碼差異）、`eval_error_analysis.py`（誤差分析）、`report_by_asset.py`（依資產類別彙總）。

### 4.4 結果與限制

| 設定 | test F1 | dev F1 | 備註 |
|---|---:|---:|---|
| Stage 0 規則斜率 | 0.392\* | — | 不學習的下限 |
| Stage 0 HMM | 0.335\* | — | 召回極低 |
| Stage 1 GBDT（causal） | 0.585 | 0.536 | v7 GT；dir_only 0.584／w0.5 0.585；段數比約 1.5–1.6 |
| **Stage 2 3 種子平均（causal，官方解碼）** | **0.6471** | **0.6603** | v7 GT；P 0.7282／R 0.5823／段數比 0.909／方向一致 0.729 |
| Stage 2＋fitseg 融合（`[fitseg]`，預設關閉） | 0.6561 | 0.6216 | 強窗可能被切碎 |
| Stage 2 slice 對照（含未來資訊） | 0.6421 | 0.6962 | 舊 boost 權重；不可部署 |
| 現行部署：舊 causal 權重＋dir_only，新 GT（asset split） | 0.6804 | 0.6520 | test 26 窗；fund 0.643／index 0.741／stock 0.690 |

\* Stage 0 分數量測於 135 窗舊語料，只作下限參考。v7 GT 基準為 2026-12-13 的 `md5` 切分與官方部署設定；新 GT 為 2026-12-14 規則修正後（206 窗／6,851 段）的 `asset` 切分，兩者語料與解碼不同，不能直接互比。2026-12-14 規則修正後重訓 3 seeds（asset 切分、尚未部署）的 dir_only test 為 0.6840；現行部署仍是 `artifacts/stage2_causal_seed*` 的舊權重。

- 正式模型的瓶頸在 **range 判定**而不是切點定位：2026-12-14 誤差分析顯示 test 的 FN 有 83% 對應 <5% 反轉、FP／FN 距離 ≥6 日佔 74–87%、22.9% 的配對切點標籤不同（幾乎全是 range↔up／down）。特徵擴充、方向類別權重、Tversky 等槓桿驗證無效，現有 8 維特徵已飽和（[`docs/error_analysis_2026-12-14.md`](docs/error_analysis_2026-12-14.md)、[`docs/error_analysis.md`](docs/error_analysis.md)）。
- 暫定驗收標準：邊界 F1（±5 交易日）≥ 0.6、方向一致率 ≥ 0.8、段數與金標差距 ≤ 30%，且 test 的每一檔不能個別崩掉。
- 目前部署設定比較與逐資產數據見 [`docs/deploy_dir_only_compare.md`](docs/deploy_dir_only_compare.md)；資產分池決策見 [`docs/asset_split_eval.md`](docs/asset_split_eval.md)。

### 4.5 推論

- `predict_gui.bat`／`tools/predict_gui.py`：輸入代碼或 CSV，可在 Stage 1／Stage 2 間切換、勾選「3 種子平均」、即時調整邊界權重並重新解碼，匯出分段 CSV、逐日 CSV、JSON 與 PNG 到 `outputs/<代碼>_<起日>_<迄日>/`；本機缺資料時經 `navsource` 即時抓取（基金走東財、A 股／港股走騰訊、美股走 Yahoo）。
- CLI：`scripts/predict_stage2.py`（支援 `--ensemble`）、`scripts/predict_stage1.py`；程式內呼叫 `predict_logic.infer(..., ensemble=True)`。

## 5. 人工標注程式

### 5.1 入口與工作流程

`annotate.bat` 開啟 `annotate_gui.py` 的圖形啟動窗（主要用法）：

1. 輸入代碼（基金／指數／個股）、開始與結束日期。6 位數代碼是基金還是個股由 `config.toml` 的 `[assets].stocks` 決定（`trendseg/navsource.py`）。
2. 按「只抓取」：抓取並寫入 `data/non_labelled/`，不開標注器；按「抓取並標注」：寫檔後直接開該窗口的標注器。
3. 清單同時列出 `non_labelled` 與 `in_progress` 的窗口；同一窗口只顯示一列，狀態優先序為已標注 > 進行中 > 只有候選 > 原始淨值已缺失。雙擊任一列可直接進該窗口標注。
4. 「刪除此窗口」只是把原始淨值與候選檔搬進 `.tmp` 備份（`data/.tmp/deleted_raw/`、`deleted_candidate/`、`deleted_in_progress/`），不是真正刪除；進行中的列只搬進度檔，原始淨值與已完成標注不動。
5. 標注器中：`Ctrl+S` 儲存進度到 `data/in_progress/`（可反覆覆蓋，不算已審核）；`Ctrl+E` 完成並關閉，會先跑完整驗證，有 error 就逐條列出並留在視窗、不寫不刪；通過才寫入 `data/labelled/`，啟動窗再用 `scripts/validate_labels.py` 確認 0 error 後把原始淨值歸檔到 `data/retired_raw/`、清掉進度與草稿。
6. `Ctrl+Q` 直接離開（有未存變更會先問）。

其他入口：

- `annotate_stock.bat`：設定 `TRENDSEG_CONFIG=config.stock.toml` 後呼叫同一個 `annotate.bat`，標注資料隔離在 `data/stock/labelled/`。
- `annotate_cli.bat`：舊的 `annotate.py` 命令列問答流程；新流程以圖形啟動窗為主。
- 複核可疑段：啟動窗的「複核可疑段」使用 `scripts/gt_conflicts.py`，結果寫到 `data/.tmp/gt_conflicts.json`，再逐段開標注器複核。

### 5.2 資料格式與驗證

**原始淨值檔**（`data/non_labelled/*.csv`，UTF-8 with BOM）：

```csv
Date,NAV,DailyReturn
2024-04-01,2.449,0.51
```

- `NAV` 是累計淨值（東財 `Data_ACWorthTrend`）或個股／指數的復權收盤價；`DailyReturn` 單位是百分比（`0.51` = +0.51%），由 NAV 計算，首列可為空字串。
- 三欄固定為 `Date,NAV,DailyReturn`；基金走東財累計淨值，A 股／港股走騰訊、美股走 Yahoo（詳見 §5.5）。

**標注檔**（`data/labelled/*.csv`）：

```csv
fund,start_date,end_date,label,scale,source,note
000369,2013-12-10,2024-08-29,up,main,human,
```

- `label` ∈ `up`／`down`／`range`；`scale` ∈ `main`（目前只用 main）／`sub`；`source` ∈ `model`／`model_ok`／`human`／`human_edited`／`deleted`；`note` 可留空。
- 段落慣例：無空隙鋪滿、含頭含尾、轉折點＝後一段的 start。`data/in_progress/*.csv` 與標注檔同格式，但不算完成。

**驗證規則**（`trendseg/labeling.py` 的 `validate()`，參數來自 `config.toml`）：

| 層級 | code | 條件 |
|---|---|---|
| error | `empty` / `bad_enum` / `bad_date` | 沒有資料列、列舉值不合法、日期不是該標的的交易日（欄位缺漏由 `load_labels()` 直接拋 `ValueError`） |
| error | `reversed` / `overlap` / `gap` | 起訖顛倒、與前段重疊、與前段之間有空隙 |
| error | `incomplete` | `main` 未覆蓋整段歷史（首段未從第一天開始、末段未到最後一天） |
| error | `too_short` | `up`／`down` 短於 `min_len`（`main` = 5 日、`sub` = 5 日但尚未啟用）；`range` 不檢查 |
| error | `label_endpoint` | `up` 但 `NAV_end <= NAV_start`；`down` 但 `NAV_end >= NAV_start` |
| warn | `short_advice` | `up`／`down` 長度 10–19 日（`warn_len = 20`，建議 ≥ 20 日） |
| warn | `range_wide` | `range` 但端點位移 > `range_tol_log`（0.05） |
| warn | `segment_long` / `too_many` / `flip_flop` | 單段 > 全長 50%／> 12 段每年／相鄰同標籤應合併 |

### 5.3 圖形標注器操作

標注器由 `tools/labeler.py` 實作，純邏輯在 `tools/labeler_logic.py`；`F1` 可隨時查看快捷鍵。左側是完整歷史走勢與分段色帶，下方是放大窗口（游標前後各 30 個交易日）；右側是段落表格。常用流程：用滑鼠拖邊界、`s` 在游標切分、`m` 合併、`1/2/3` 改標籤、`p`／`a` 接受，最後 `Ctrl+E` 完成。

### 5.4 快捷鍵與顏色

| 分類 | 按鍵 | 作用 |
|---|---|---|
| 選段 | `↑` / `↓` | 上一個／下一個段落（右側表格選取跟著移動） |
| 選段 | `Ctrl+←` / `Ctrl+→` | 切換前後段 |
| 選段 | 滑鼠點圖面 | 游標移到最近交易日，並選取那一段 |
| 游標 | `←` / `→` | 游標前後移一個交易日（決定切分落點） |
| 邊界 | `[` / `]` | 選取段起點往前／往後一日 |
| 邊界 | `Shift+[` / `Shift+]` | 選取段終點往前／往後一日 |
| 邊界 | 拖曳虛線 | 直接用滑鼠移動段界 |
| 標籤 | `1` / `2` / `3` | 改成上漲／下跌／區間 |
| 標籤 | 「目前標籤」下拉 | 設定滑鼠框選新段時要用的標籤 |
| 分段 | `s` 或雙擊 | 在游標那一天切一刀 |
| 分段 | 拖曳框選 | 框選一個區間，直接建成新段 |
| 分段 | `m` | 選取段與下一段合併 |
| 分段 | `x` | 刪除選取段，前後自動接起來 |
| 接受 | `p` / `a` | 接受這一段／接受整個窗口全部段落 |
| 復原 | `u` 或 `Ctrl+Z` | 復原上一步（最多 50 步） |
| 檔案 | `Ctrl+S` | 儲存進度到 `data/in_progress/` |
| 檔案 | `Ctrl+E` | 完成並關閉（驗證通過才寫 `labelled`） |
| 檔案 | `Ctrl+D` | 載回自動儲存的草稿 |
| 檔案 | `n` / `b` | 下一個／上一個窗口 |
| 檔案 | `L` | 載入這個窗口的既有標注 |
| 檔案 | `Ctrl+Q` | 離開 |
| 檢視 | `Ctrl+0` | 時間軸回到全歷史 |
| 檢視 | `F11` | 全螢幕切換 |
| 檢視 | `F1` | 操作說明 |
| 檢視 | 滾輪 | 以游標所在日為中心縮放時間軸 |
| 檢視 | `Shift` + 滾輪 | 時間軸左右平移 |

| 標籤 | 色碼 | 說明 |
|---|---|---|
| `up` | `#b53d4c` | 紅 |
| `down` | `#257445` | 綠 |
| `range` | `#7f8c8d` | 灰 |

色帶透明度：全歷史圖 0.22、選取段 0.30；放大圖非選取 0.18、選取 0.32。

### 5.5 命令列、資料抓取與 GT 維護

**標注器與批次工具**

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

`--source` 可選 `auto`（預設：labelled → in_progress → candidates → 空白）、`blank`、`labelled`、`progress`、`candidates`；`--label-dir PATH` 可把標注／草稿寫到別的目錄（預設 `data/labelled`），用於盲標與上限抽樣。

**個股日線抓取（A 股／港股／美股）**

```bat
python -X utf8 scripts\fetch_stock.py 600519 --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py 00700 --windows plan
python -X utf8 scripts\fetch_stock.py AAPL --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py usAAPL US.MSFT SPY --dry-run
python -X utf8 scripts\fetch_stock.py --list-record
```

| 市場 | 可輸入 | 內部代碼 | 檔名代碼 | `source` |
|---|---|---|---|---|
| A 股 | `600519` / `sh600519` / `SH600519` | `SH600519` | `600519` | `tencent` |
| 港股 | `00700` / `hk00700` | `HK00700` | `00700` | `tencent` |
| 美股 | `AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` | `US.AAPL` | `AAPL` | `yahoo` |

- 美股只走 Yahoo Finance chart API（`urllib`，無額外依賴）；東財與騰訊的美股 kline 實測不可用。`--adjust hfq`（預設，後復權）／`qfq`（前復權）／`none`（不復權）。美股對映：`hfq` = Yahoo `adjclose`（分割＋股息調整、恆正）；`qfq` = Yahoo `close`（已含分割調整、不含股息）；`none` = 還原歷史原始成交價（跨分割日會出現假大跌）。抓取層對任何 `NAV <= 0` 直接報錯。
- 內部代碼：美股為 `US.` 前綴（檔名去掉前綴）；代碼規則 `^[A-Z][A-Z0-9.\-]{0,9}$`，純數字拒絕。檔案用實際首尾交易日命名；全歷史快取在 `data/.cache/stock/<代碼>_<復權>.csv`；抓取記錄為 `data/stock_record.csv`，鍵是 `(代碼, 復權, 起, 迄)`，同鍵重抓只覆寫該列。
- 與標注／推論入口整合：GUI 的抓取、`annotate.py --fetch/--refetch` 與 `predict_logic` 都走 `trendseg/navsource.py` 分流（`[assets].stocks` 或字母形狀 → 交易所資料，其餘 → 東財基金），檔名一律轉成檔名代碼，避免同一標的被切成兩個代碼。

**GT 上限抽樣與維護**

- 盲標上限協議與判讀見 [`docs/gt_ceiling_protocol.md`](docs/gt_ceiling_protocol.md)；盲標一律寫到 `data/gt_ceiling/labels/`，不會覆蓋 `data/labelled/` 的真 GT。

```bat
python -X utf8 scripts\gt_ceiling.py sample
python -X utf8 scripts\gt_ceiling.py list
python -X utf8 scripts\gt_ceiling.py launch
python -X utf8 scripts\gt_ceiling.py score
```

- 2026-12-14 全語料體檢（`gt_lint.py`）：0 error、205 檔有 warn，warn 共 3,544（`short_advice` 3,370、`too_many` 164、`range_wide` 7、`flip_flop` 2、`segment_long` 1）；leak 759 段；`gt_rules_audit.py` 剩 258 條需人工（R4 251／R3 7／R5 1／R6 2），自動可修 0。
- 所有批次修改都留 `<檔名>.csv.<kind>bak`（已進 `.gitignore`），回滾＝把 `.bak` 複製回去；規則自動修正的備份在 `data/.tmp/gt_rules_backup_<UTC>/`（詳見 [`docs/gt_rules_apply.md`](docs/gt_rules_apply.md)）。

| 工具 | 用途 |
|---|---|
| `gt_lint.py` | 全語料體檢（error／warn／leak），輸出 JSON |
| `gt_ceiling.py` | 盲標上限抽樣與評分 |
| `gt_conflicts.py` | 可疑段清單：端點方向矛盾或段內越界，可逐段開標注器複核 |
| `gt_p1_audit.py` / `gt_leak_plan.py` | leak 分級與拆段計畫／套用 |
| `gt_flipflop_plan.py` / `gt_apply_merges.py` / `gt_split_plan.py` | 相鄰同向段偵測、合併與高風險拆段 |
| `gt_rules_audit.py` / `gt_rules_apply.py` | 粒度規則稽核（R1–R6）與自動修正（`--apply`／`--restore`） |
| `gt_range_audit.py` / `gt_range_repair_eval.py` / `gt_range_apply_b.py` | range 振幅體檢、修復評估、套用 B 類修正 |
| `gt_range_wide_plan.py` / `gt_range_relabel.py` / `gt_range_split_plan.py` | range 過寬重標、超大振幅段拆段建議（僅建議） |
| `gt_cleanup_loop.py` | 反覆清 `range_wide` 至收斂（plan → relabel → split → lint） |
| `build_train_manifest.py` | 重建訓練切分指紋 `docs/train_manifest.json` |

### 5.6 環境與測試

**專案環境固定為 conda env `machine_learning`**（Python 3.12）。PATH 上的 `python` 是另一套 3.10，不會被自動切換成專案環境，因此使用表格中的入口；手動執行時要用該 env 的 Python 並把 `Library\bin` 放到 `PATH` 最前：

```bat
set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_core.py
```

沒有先加 `Library\bin`，numpy 的 BLAS 載入失敗會讓行程無聲消失（exit -1066598273）；`trendseg` 套件會自動 bootstrap，但獨立腳本仍建議先 `set PATH`。`.vscode/settings.json` 已設定預設解譯器與終端機 `PATH`。

| 入口 | 用途 |
|---|---|
| `.vscode/settings.json` | VS Code／Cursor 的預設解譯器與終端機 `PATH` |
| `run_tests.bat` | 跑所有 `tests\test_*.py`（自製 check 收集器，非 pytest） |
| `train.bat` | 訓練入口（固定正確 Python；未設 `TRENDSEG_ALLOW_TRAIN=1` 會先確認） |
| `annotate.bat` / `annotate_stock.bat` | 標注 GUI |
| `predict_gui.bat` / `predict_stock_gui.bat` | 推論 GUI |

- 測試：38 套，2026-12-21 實測全部 exit 0；股票版 GUI `--selftest` 69 checks。
- 直接依賴：`requirements.txt`（numpy／pandas／matplotlib／scikit-learn；Python ≥ 3.11，因為 `tomllib`）。`trendseg/model.py` 與 `trendseg/train.py` 刻意只依賴 numpy（手寫前後向與 Adam），不 import torch。

### 5.7 已知限制

- GT 已知限制：759 段 leak（強反轉內的同向延續，模型學不到）、258 條規則 findings 待人工、3,370 個 5–19 日短段只提示未逐段重看；另有 85 段 `source=model`（候選草稿）尚未逐段人工確認。
- `annotate.py`（舊 CLI）與 `annotate_gui.py` 仍有部分重複邏輯；目前先保留，尚未合併。
- [`docs/fund_analyzer_整合開發說明.md`](docs/fund_analyzer_整合開發說明.md) 需要同步新的多窗口檔名契約。
- v4 股票批次 48 窗尚未標注；配額與清單見 §3.5 與 [`stock_v4_plan.md`](stock_v4_plan.md)。

## 6. 授權（License）

本專案採用 **Apache License 2.0**（全文見 [`LICENSE`](LICENSE)）。

- **你能做什麼**：自由使用、修改、散布（含商業用途與私有衍生作品），需保留版權／授權聲明與 `LICENSE` 副本；修改過的檔案要加上「已修改」的顯著說明；若散布時附有 `NOTICE`，需一併保留其歸屬聲明。
- **專利**：Apache-2.0 第 3 節給予明確的專利授權；若對本專案或其貢獻者提起專利訴訟，該授權即終止。
- **不涵蓋的部分**：`data/` 內由第三方來源（東方財富、騰訊、Yahoo、akshare 等）抓取的淨值與行情資料，適用各來源自己的條款，不在本授權範圍；散布前請自行確認。`data/labelled/*.csv` 的人工標注與 `artifacts/` 下的模型權重隨程式以 Apache-2.0 釋出，若要另外授權可自行調整。
- **免責**：本專案為研究／工具性質，分段與方向輸出僅為統計推論，**不構成投資建議**；資料可能延遲或有誤。
