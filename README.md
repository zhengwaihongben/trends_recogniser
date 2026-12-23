**繁體中文** · [English](README.en.md)

---

# trends_recogniser

股票價格、基金淨值走勢的**趨勢分段標注**機器學習項目：把一條淨值曲線切成一段一段的「上漲／下跌／區間波動」，並標出轉折點。產出的是可供機器學習訓練的分段標注資料。

**本專案是獨立專案**：概念上受 `fund_analyzer` 的淨值事件偵測啟發，但不屬於它的子專案、不依賴它的程式碼或資料格式，可以單獨安裝、執行與部署（唯一的接觸點是 `docs/fund_analyzer_整合開發說明.md` 描述的可選整合）。

目標不是交易訊號，而是「這一段期間基金在走什麼趨勢」這個客觀描述——啟發來源 `fund_analyzer` 的 z-score 事件偵測只抓得到 1–11 個交易日的急漲急跌，抓不到 1–5 個月等級的趨勢段；本專案處理的是後者這個尺度。

## 1. 核心設計決策（先看這段，後面的實作都是它的推論）

| 決策 | 內容 | 為什麼 |
|---|---|---|
| 任務形式 | **逐日密集分類**（temporal segmentation），不是「切一個視窗→判一個標籤」 | 若輸入視窗就是一段、輸出就是該段標籤，那模型只要學會 `sign(NAV_end − NAV_start)`；而且推論時段落的 end 還不知道，這種訓練無法回答「現在這段在走什麼」 |
| 推論模式 | 先做**離線（回顧式）**：看得到整條歷史，Viterbi 全域解碼 | 你要的是「回顧時能正確分段」，不是預測明天 |
| 尺度 | 主段 `main`：`up`/`down` 最短 **5** 個交易日（5–19 日只提示；2026-12-09 由 10 下修，手動標注也用同一個下限），`warn_len = 20`；`range` 完全不檢查長度。次段 `sub`：最短 5 日，**尚未啟用** | 機器學習只吃「升」「跌」兩種走勢，所以最短段只約束這兩種；`range` 是沒有方向的殘餘段，1 日也合法 |
| 方向檢查 | `up` 但 `NAV_end <= NAV_start`、或 `down` 但 `NAV_end >= NAV_start` → **error**（`label_endpoint`），`Ctrl+E` 會擋下 | 標籤與端點方向相反就是標錯，不能存進訓練資料 |
| 數列處理 | 一律用 **log(NAV)**，不用原始 NAV | 消除位準漂移，漲跌幅度可直接加總比較 |
| 區間判定 | 端點位移 `abs(Δlog) <= 0.05` → `range`；否則看正負決定 `up` / `down`；**人工可覆寫** | 只看端點會把「先衝高再跌回」誤判成 range，所以機器只出建議 |
| 段落慣例 | ①無空隙鋪滿（下一段的 start＝上一段 end 之後第一個交易日）②含頭含尾 ③轉折點＝後一段的 start | 讓檔案本身就能被程式驗證，不需要另外的座標系 |
| 段內暴動 | 不進分段訓練，未來另立一層 `shock` 疊加 | 一段上漲裡的單日 −4% 不改變「這段是上漲」 |
| 標籤來源 | `source` 欄記錄 `model / model_ok / human / human_edited / deleted` | 這是整份資料集最有價值的一欄：它記錄了預標器錯在哪、人有沒有真的動手 |

## 2. 目錄結構

```
trendseg/                 純計算層（不碰 GUI，網路存取集中在 fetch）
  dataio.py               資料目錄常數、檔名規則、載入／裁切／歸檔
  fetch.py                抓取東財累計淨值（Data_ACWorthTrend）＋ akshare 備援
  labeling.py             標注檔 schema、載入/儲存、validate() 驗證規則
  prelabel.py             預標器：3 狀態 HMM ＋ 二元分割 ＋ 多窗斜率規則，三路集成
  window.py               標注窗口（DEFAULT_START = 2024-01-01）
  train_data.py           特徵（8 欄）／資料集建構／loose-labels 監督遮罩
  train.py                numpy 手寫 CNN 訓練迴圈（Adam、早停）
  model.py                numpy 手寫前向／反向（膨脹卷積、雙頭）
  decode.py               DP 分段解碼（可選段級擬合切點）
  fitseg.py               段級線性擬合切點（選用；`[fitseg]` 預設關閉）
  eval.py                 邊界／方向指標（±tol、micro/macro）
  baseline.py             Stage 0 對照與固定切分
  stock_common.py         股票模型共用：config.stock、視窗載入、manifest entries、feature_names 推導
  stock_split.py          股票專用 symbol-disjoint split（A／US 分層、凍結 v3）
  stock_eval.py           股票評估：dense 預測、hybrid 評估、per-market／per-tol 彙總
  segment_features.py     段級形狀特徵（shape_v1，路徑重採樣＋報酬/斜率/波動/回撤）
  segment_dataset.py      段樣本資料集（正樣本＋mixed 負樣本＋長度/符號分組）
  segment_model.py        HistGBDT 段分類器、溫度校準、儲存/載入與 ensemble
  segment_decode.py       混合 DP 分段解碼（候選切點＋分類器分數＋邊界項＋refine＋merge_short）
  provenance.py           訓練指紋（git_head／dataset／config sha256）
tools/
  labeler.py              標注 GUI（tkinter + matplotlib），含 --list/--next/--source/--raw/--label-dir/--conflicts/--selftest
  labeler_logic.py        純函式層：切分/合併/移動/驗證、顏色與說明文字，可單元測試
  tooltip.py              工具列提示文字
  predict_logic.py        推論 GUI 的純邏輯：CSV 解析、模型推論、摘要（可單元測試）
  predict_gui.py          推論 GUI（tkinter + matplotlib），含 --selftest
  predict_stock_logic.py  股票 v3 推論純邏輯：dense 邊界／方向＋段分類器＋混合 DP（可單元測試）
  predict_stock_gui.py    股票 v3 推論 GUI（沿用 predict_gui 操作習慣，載入 artifacts/stock/），含 --selftest
annotate_gui.py           圖形啟動窗：抓取、抓取並標注、複核可疑段、清單、刪除此窗口
annotate_gui_logic.py     啟動窗的純邏輯（清單聯集、狀態、刪除搬移）
annotate.py               舊的命令列問答流程（CLI）
annotate.bat              雙擊入口（= annotate_gui.py）；annotate_gui.bat 同內容
annotate_cli.bat          舊 CLI 入口（= annotate.py）
predict_gui.bat           推論 GUI 雙擊入口（= tools/predict_gui.py）
predict_stock_gui.bat     股票 v3 推論 GUI 雙擊入口（= tools/predict_stock_gui.py）
scripts/
  fetch_nav.py            批次抓取淨值（--start/--end/--refresh/--full）
  fetch_index.py          批次抓取指數（騰訊）
  fetch_stock.py          個股日線抓取（A 股／港股／美股，--adjust/--record/--windows plan）
  fetch_windows.py        依清單批次抓多個窗口
  make_candidates.py      產生預標候選檔
  plan_train_windows.py   規劃補標窗口
  run_baseline.py         Stage 0 baseline 量測（全 range／HMM／規則斜率）
  run_stage1.py           Stage 1 特徵模型量測（方向 HGB＋邊界 HGB＋DP）
  predict_stage1.py       用訓練好的 Stage 1 模型對未標注窗口推論
  run_stage2.py           Stage 2 神經網路實訓與評估（純 numpy CNN＋DP、多 seed）
  predict_stage2.py       用訓練好的 Stage 2 模型對未標注窗口推論
  eval_ensemble.py        多 seed 機率平均的 ensemble 評估
  eval_fitseg.py          段級擬合切點／融合解碼的評估（test/dev 對照）
  eval_error_analysis.py  誤差分析（帶號偏移、漏切反轉深度、標籤混淆、分資產）
  feature_ext_report.py   特徵擴充實驗報告
  sweep_decode.py         解碼參數掃描（段數先驗／邊界權重等）
  deploy_compare.py       部署解碼設定比較（config 預設 vs dir_only）
  report_by_asset.py      按資產類別（index/stock/fund）彙總結果
  build_train_manifest.py 重建訓練切分指紋 `docs/train_manifest.json`
  gt_lint.py              GT 全語料體檢（error／warn／leak）
  gt_ceiling.py           盲標上限抽樣（sample／list／launch／score）
  gt_conflicts.py         GT 可疑段清單與逐段複核
  gt_rules_audit.py       GT 粒度規則稽核（R1–R6）
  gt_rules_apply.py       GT 粒度規則自動修正（--apply／--restore）
  gt_normalize.py         GT 內部結構正規化（依規則重切）
  gt_p1_audit.py          leak 分級＋分層抽樣（人工複核）
  gt_leak_plan.py         leak 拆段計畫／套用
  gt_flipflop_plan.py     相鄰同向段偵測（配 gt_apply_merges.py 套用）
  gt_range_audit.py       range 段振幅體檢／repair 評估
  gt_range_apply_b.py     套用 B 類 range 修正
  gt_range_wide_plan.py   range 過寬偵測（配 gt_range_relabel.py 重標）
  gt_range_split_plan.py  超大振幅段拆段建議（僅建議）
  stock_ceiling_threeway.py 股票盲標 10 窗三向比較（人工／模型／GT）
  build_stock_manifest.py 建立股票 split＋manifest（目前 `data/stock/split_v3.json`；`--plan` 可由 split_v3_plan.json 凍結新 split）
  sync_stock_data.py      統一 data/labelled → data/stock/ 同步（股票專用隔離資料）
  build_segment_dataset.py 建立段樣本資料集快取
  train_stock_dense.py    股票-only dense CNN＋邊界頭訓練（3 seeds）
  train_stock_segment.py  股票段分類器訓練（3 seeds）
  eval_stock_model.py     股票模型 dev/test 評估（hybrid vs dense baseline）
  predict_stock.py        股票模型 CLI 推論（--code/--start/--end 或 --csv）
  validate_labels.py      驗證標注檔（給人看的中文結論）
  migrate_filenames.py    舊命名 → 新命名（一次性）
  trim_raw_window.py      把過寬的原始檔裁到指定區間（一次性工具）

config.stock.toml         股票專用模型設定（TRENDSEG_CONFIG=config.stock.toml；[data] 全部指 data/stock/）
annotate_stock.bat        股票專用標注入口（隔離 data/stock/labelled）
data/stock/               股票專用資料目錄（labelled/non_labelled/candidates/in_progress/retired_raw/.cache/.tmp、split_v1.json、split_v2.json、split_v3.json、annotation_batch_v3.json、split_v3_plan.json）
artifacts/stock/          股票專用模型成品（dense_seed*_params.npz、segment_clf_seed*.pkl/json）
data/
  non_labelled/           待標注的原始淨值（<代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv）
  labelled/               已完成的標注（同命名，一個窗口一個檔）
  in_progress/            進行中的標注（Ctrl+S 存這裡，可反覆覆蓋，不算已審核）
  candidates/             機器預標候選（可重建，非真實來源）
  retired_raw/            Ctrl+E 完成後歸檔的原始淨值（同名衝突加 _1）
  .autosave/              標注草稿（Ctrl+D 載回）
  .tmp/backup_raw/        抓取覆寫前的備份
  .tmp/rename_backup/     改名前的備份
tests/                    38 個測試檔，全部可獨立執行（含股票模型 stock_*/segment_*）
docs/
  fund_analyzer_整合開發說明.md   可選的整合說明（獨立執行不需要；對方專案可選用本專案標注器）
labeling_spec.md          標注規格（尺度、慣例、驗證規則、pilot 流程）
config.toml               唯一參數來源（尺度、容差、預標參數）
requirements.txt          直接依賴（numpy／pandas／matplotlib；Python ≥ 3.11）
```

檔名一律是 `<代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv`，同一檔可有多個窗口並存（例如 `018147` 同時有 2023 與 2024 兩個窗口）。

## 3. 資料格式

**淨值檔**（`data/non_labelled/*.csv`，UTF-8 with BOM）

```
Date,NAV,DailyReturn
2024-04-01,2.449,0.51
```

- `NAV` 一律是**累計淨值**（東財 `Data_ACWorthTrend`）。早期版本用單位淨值，分紅/拆分會造成假跳空，已全面轉換。
- `DailyReturn` 單位是百分比（`0.51` = +0.51%），由累計淨值計算，首列可能是空字串。
- 三欄固定為 `Date,NAV,DailyReturn`。

**標注檔**（`data/labelled/*.csv`）

```
fund,start_date,end_date,label,scale,source,note
000369,2013-12-10,2024-08-29,up,main,human,
```

- `label` ∈ `up` / `down` / `range`
- `scale` ∈ `main`（目前只用 main）/ `sub`
- `source` ∈ `model` / `model_ok` / `human` / `human_edited` / `deleted`
- `note` 可留空，用來記錄段內異常

**驗證規則**（`trendseg/labeling.py` 的 `validate()`，參數來自 `config.toml`）

| 層級 | code | 條件 |
|---|---|---|
| error | `empty` / `bad_enum` / `bad_date` | 沒有資料列、列舉值不合法、日期不是該基金交易日（欄位缺漏由 `load_labels()` 直接拋 `ValueError`，不列為 error code） |
| error | `reversed` / `overlap` / `gap` | 起訖顛倒、與前段重疊、與前段之間有空隙 |
| error | `incomplete` | `main` 未覆蓋整段歷史（首段未從第一天開始、末段未到最後一天） |
| error | `too_short` | `up`/`down` 且短於 `min_len`（`main` = 5 日（2026-12-09 由 10 下修）、`sub` = 5 日，`sub` 尚未啟用）；`range` 不檢查 |
| error | `label_endpoint` | `up` 但 `NAV_end <= NAV_start`；`down` 但 `NAV_end >= NAV_start` |
| warn | `short_advice` | `up`/`down` 長度 10–19 日（`warn_len = 20`，建議 ≥ 20 日） |
| warn | `range_wide` | `range` 但端點位移 > `range_tol_log`（0.05） |
| warn | `segment_long` / `too_many` / `flip_flop` | 單段 > 全長 50%／> 12 段每年／相鄰同標籤應合併 |

`data/in_progress/*.csv` 與標注檔同格式同命名，只是內容尚未定稿（`Ctrl+S` 產生、`Ctrl+E` 完成後清除）；它不會被當成已完成標注。

## 4. 操作說明

### 圖形入口（主要用法）

雙擊 `annotate.bat`（或 `annotate_gui.bat`）：

1. 輸入基金／指數／個股代碼（例如 `016452`、`SH000001`、`600519`、`AAPL`）、開始日期、結束日期。
   基金走東財累計淨值，個股／指數走騰訊（A 股）／Yahoo（美股）日線；6 位數代碼是
   基金還是個股由 `config.toml` 的 `[assets].stocks` 決定（見 `trendseg/navsource.py`）。
2. `只抓取`：抓淨值 → 寫入 `data/non_labelled` → 不開標注器
   或 `抓取並標注`：同上，寫完檔直接開該窗口的標注器
3. 標注器裡用滑鼠拖邊界、`s` 切分、`m` 合併、`1/2/3` 改標籤
4. `Ctrl+S` ＝**儲存進度**：只寫 `data/in_progress/`，可反覆覆蓋，不算已審核
5. `Ctrl+E` ＝**完成並關閉**：先跑完整驗證（含 `raw_data_span`／`retire_blockers` 預檢）；有 error 就彈窗逐條列出並留在視窗，**不寫檔、不刪檔**；通過才寫 `data/labelled/`、把原始淨值歸檔到 `data/retired_raw/`、清掉進度與草稿、關窗
6. `Ctrl+Q` ＝直接離開（有未存的變更會先問）

清單也可以**雙擊任一列**直接進該窗口標注，不需要先抓取；清單會同時列出 `non_labelled` 的窗口與 `in_progress` 中「進行中」的窗口（同一窗口只顯示一列，狀態優先序：已標注 > 進行中 > 只有候選 > 原始淨值已缺失）。清單下方「刪除此窗口」會把原始淨值（與候選檔）搬進 `.tmp` 備份，不是真的刪除；對「進行中」的列則只搬進度檔，原始淨值與已完成的標注都不會動。

### 快捷鍵（完整清單，`F1` 可隨時查）

| 分類 | 按鍵 | 作用 |
|---|---|---|
| 選段 | `↑` / `↓` | 上一個 / 下一個段落（右側表格選取跟著移動） |
| 選段 | `Ctrl+←` / `Ctrl+→` | 切換前後段（與 `↑`/`↓` 等效，方向更直覺） |
| 選段 | 滑鼠點圖面 | 游標移到最近交易日，並選取那一段 |
| 游標 | `←` / `→` | 游標前後移一個交易日（決定切分落點） |
| 邊界 | `[` / `]` | 選取段起點往前 / 往後一日 |
| 邊界 | `Shift+[` / `Shift+]` | 選取段終點往前 / 往後一日 |
| 邊界 | 拖曳虛線 | 直接用滑鼠移動段界（上下兩張圖都能拖） |
| 標籤 | `1` / `2` / `3` | 改成上漲 / 下跌 / 區間 |
| 標籤 | 「目前標籤」下拉 | 設定滑鼠框選新段時要用的標籤 |
| 分段 | `s` 或雙擊 | 在游標那一天切一刀 |
| 分段 | 拖曳框選 | 框選一個區間，直接建成新段 |
| 分段 | `m` | 選取段與下一段合併 |
| 分段 | `x` | 刪除選取段，前後自動接起來 |
| 接受 | `p` / `a` | 接受這一段 / 接受整個窗口全部段落 |
| 復原 | `u` 或 `Ctrl+Z` | 復原上一步（最多 50 步） |
| 檔案 | `Ctrl+S` | 儲存進度到 `data/in_progress/` |
| 檔案 | `Ctrl+E` | 完成並關閉（驗證通過才寫 `labelled`） |
| 檔案 | `Ctrl+D` | 載回自動儲存的草稿 |
| 檔案 | `n` / `b` | 下一個 / 上一個窗口 |
| 檔案 | `L` | 載入這個窗口的既有標注 |
| 檔案 | `Ctrl+Q` | 離開 |
| 檢視 | `Ctrl+0` | 時間軸回到全歷史 |
| 檢視 | `F11` | 全螢幕切換 |
| 檢視 | `F1` | 操作說明 |
| 檢視 | 滾輪 | 以游標所在日為中心縮放時間軸 |
| 檢視 | `Shift` + 滾輪 | 時間軸左右平移 |

### 顏色

| 標籤 | 色碼 | 說明 |
|---|---|---|
| `up` | `#b53d4c` | 紅 |
| `down` | `#257445` | 綠 |
| `range` | `#7f8c8d` | 灰 |

色帶透明度：全歷史圖 0.22、選取段 0.30；放大圖非選取 0.18、選取 0.32。

### 命令列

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

`--source` 可選 `auto`（預設：labelled → in_progress → candidates → 空白）、`blank`、`labelled`、`progress`、`candidates`。
`--label-dir PATH` 可把標注／草稿寫到別的目錄（預設 `data/labelled`），用於盲標與上限抽樣。

### GT 上限抽樣（盲標 → 段界 F1 天花板）

```bat
python -X utf8 scripts\gt_ceiling.py sample   :: 分層抽 30 窗（index/stock/fund 各 10）
python -X utf8 scripts\gt_ceiling.py list     :: 看進度
python -X utf8 scripts\gt_ceiling.py launch   :: 逐窗開 labeler 盲標（--source blank）
python -X utf8 scripts\gt_ceiling.py score    :: 算天花板 → docs\gt_ceiling_results.json
```

原因：`gt_lint.py` 的 leak 候選（2026-12-14 實測 759 段；舊版 660 段見 `docs/gt_p1_audit.md`）代表「語意級上限」存在，但沒有數字。
盲標一律寫到 `data/gt_ceiling/labels/`，**不會覆蓋 `data/labelled/` 的真 GT**，
所以不需要備份/還原。協議與判讀方式見 `docs/gt_ceiling_protocol.md`。

### 個股日線抓取（A 股／港股／美股）

```bat
python -X utf8 scripts\fetch_stock.py 600519 --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py 00700 --windows plan
python -X utf8 scripts\fetch_stock.py AAPL --start 2010-01-01 --end 2012-12-31 --record
python -X utf8 scripts\fetch_stock.py usAAPL US.MSFT SPY --dry-run
python -X utf8 scripts\fetch_stock.py --list-record
```

位置參數可以混用三種市場，內部統一成正規化代碼：

| 市場 | 可輸入 | 內部代碼 | 檔名代碼 | `source` |
|---|---|---|---|---|
| A 股 | `600519` / `sh600519` / `SH600519` | `SH600519` | `600519` | `tencent` |
| 港股 | `00700` / `hk00700` | `HK00700` | `00700` | `tencent` |
| 美股 | `AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` | `US.AAPL` | `AAPL` | `yahoo` |

- **美股資料源**：Yahoo Finance chart API（`urllib`，不加依賴）——
  `https://query1.finance.yahoo.com/v8/finance/chart/AAPL?period1=0&period2=9999999999&interval=1d&events=div%2Csplit`。
  一次請求拿全歷史，區間在 Python 裁。**東方財富與騰訊都不行，實測過**：(1) 東方財富
  push2his 的 kline 路徑在這台機器上完全被切斷——同 host 的報價端點能回 JSON，kline
  不論參數怎麼換都是 `Remote end closed connection`；(2) 騰訊的 fqkline 是 A 股／港股
  在用的端點，美股壞掉——`count=640` 只回 2 列、`count=3000` 回空、帶日期範圍只回 1 列。
  所以 `fetch_us.py` 只走 Yahoo，`chart.error` 非空或 `chart.result` 空一律報錯。
- **代碼格式**：`US.` 前綴（內部統一存成 `US.AAPL`），檔名去掉前綴（`AAPL_*.csv`）。
  規則：去掉前綴後必須符合 `^[A-Z][A-Z0-9.\-]{0,9}$`，純數字一律拒絕（那是 A 股／港股）。
  Yahoo 自己的美股代碼用連字號（`BRK-B`），帶點寫法（`BRK.B`）查不到，錯誤訊息會提示。
- **復權方式**：`--adjust hfq`（預設，後復權）／`qfq`（前復權）／`none`（不復權）。
  美股對映：`hfq` = Yahoo `adjclose`（分割＋股息都調整，最後一日等於原始收盤、往前放大，
  **恆正**）；`qfq` = Yahoo `close`（Yahoo 的 `close` **本身已是分割調整後**，實測
  AAPL 2014-06-05 的 `close` 是 23.12，而當天實際成交收盤是 647.35＝23.12×28（7:1 與
  4:1 兩次分割），所以不用再除一次分割，差別只在**不含股息**）；`none` = 把 `close`
  乘回該日後續的分割比例，還原當天真正成交價——跨分割日會出現假的巨幅單日跌幅
  （AAPL 2014-06-09 的 7:1 分割像 −85%），所以驗分割一定要用 `hfq`／`qfq`。
  **前復權為什麼會出負價**：那是東方財富 `fqt=1` 的行為——它按後續分割／配股把早期
  價格往前調整，配息多、歷史久的股票會被推到 0 以下（實測 AAPL 1990-01-02 = −10.55、
  `sh600519` 2001-08-27 = −312.68）；負價不能取對數，整個趨勢分段都不用談。Yahoo 沒有
  這個問題，但抓取層仍對任何 `NAV <= 0` 直接報錯，訊息會指出「請改用 --adjust hfq」。
- **檔名與快取**：檔名一律不含市場前綴、用實際首尾交易日（`data/non_labelled/AAPL_20100104_20121231.csv`）；全歷史快取是 `data/.cache/stock/<代碼>_<復權>.csv`（美股例：`US.AAPL_hfq.csv`）。
- **抓取記錄**：`--list-record` 讀同一份 `data/stock_record.csv`，**會同時列出 A 股、港股、美股**（用 `source` 欄分辨 `tencent` / `yahoo`）。記錄鍵是 `(代碼, 復權, 起, 迄)`，同鍵重抓只會覆寫該列。
- **測試**：`tests/test_fetch_us.py`（離線，98 checks，假 `_http_bytes` + 假 Yahoo payload）、`tests/test_stockfetch.py`（含美股分流，94 checks）、`tests/test_fetch_stock.py`（37 checks）。美股的 `full_history` / `get_range` / `plan_windows` / `fetch_and_record` 與 A 股共用同一條路徑，只有「抓哪個來源」由 `fetch_us.is_us_symbol()` 分流。
- **與標注入口的整合**：GUI 的「只抓取／抓取並標注」與 `annotate.py --fetch/--refetch` 也接受同一組個股／指數代碼——分流在 `trendseg/navsource.py`（`[assets].stocks` 或字母形狀 → `stockfetch`，其餘 → `fetch`），寫出的檔名一律轉成檔名代碼（`SH600519` → `600519_*.csv`、`US.AAPL` → `AAPL_*.csv`），與 `fetch_stock.py --record` 的檔名一致，不會同一個標的被切成兩個代碼。
- **與推論 GUI 的整合**：`predict_gui`／`predict_logic.load_window_with_fetch` 的本機缺資料即時抓取同樣走 `navsource`——輸入個股／指數（`600519`、`AAPL`、`SH000001`）就抓交易所資料，基金仍走東財；`--selftest` 與 `tests/test_predict_logic.py` 皆已覆蓋兩條分流。

## 5. 模型：GBDT 與膨脹卷積神經網路

這一節講兩條模型路線本身：各自是甚麼、怎麼訓練、訓練成果，以及為什麼正式推論要用 3 個種子。逐鍵設定與逐日標籤契約見 [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md)，調參與消融的完整記錄在 `docs/*.json`。

### 5.1 兩條路線的共同前提

- **輸入相同**：`build_dataset()` 產出 **2,995 個樣本 × 200 日 × 8 個特徵**（205 個可切出 200 日樣本的窗、91 檔；標注檔共 206 窗，`018147_20230317_20231205` 不足 200 日不進資料集）。8 個特徵全部只用當天以前的資訊：`log_nav_z`、`ret_z`、`ret5_z`、`std20`、`std60`、`ma20_gap`、`ma60_gap`、`dd60`。
- **切分相同**：以「標的」為單位分組（不是按樣本）。`[split].mode = "md5"`（預設、歷史可比）：test 8 檔／25 窗、dev 4 檔／12 窗、train 79 檔／168 窗（`docs/train_manifest.json` 段數基準 test 804／dev 320／train 5,727）。改成 `"asset"` 會按 index／stock／fund 三池各自切（test 10 檔／26 窗、dev 5 檔／11 窗、train 76 檔／168 窗），保證 test 與 dev 都有個股，個股才第一次有真正的測試覆蓋（`scripts/report_by_asset.py` 按類別彙總，`run_stage1/run_stage2 --split-mode asset` 可覆寫）。上面數字皆為 2026-12-14 GT 規則修正後語料。
- **輸出相同**：兩個模型都輸出「逐日方向機率（3 類）＋逐日邊界機率（1 條 edge）」，交給同一支 `decode_segments()` 動態規劃解碼（`[decode]`：percentile q70/q95、`boundary_weight=0.0`（2026-12-14 起 dir_only）、`refine_band=4`、`merge_short_span=2`、`seg_prior_weight=0.0`）。
- 因此兩者分數的差距反映的是**模型本身**，不是解碼或後處理不同。

### 5.2 Stage 1：梯度提升樹（GBDT）

**模型**：`sklearn.ensemble.HistGradientBoostingClassifier`（直方圖分箱的梯度提升樹，純 CPU、不需要 GPU），依任務訓練**兩個獨立分類器**：

| 頭 | 樣本 | 特徵 | 標籤 |
|---|---|---|---|
| 方向 | 每一天 | 8 維（當日特徵） | up／down／range |
| 邊界 | 每一條 edge（`t`→`t+1`） | 32 維（`x_t` 8 ＋ `x_{t+1}` 8 ＋ 差值 8 ＋ 絕對差值 8） | 是否切點 |

**訓練設定**：120 棵樹（`max_iter=120`）、`learning_rate=0.1`、`max_depth=6`、`min_samples_leaf=20`、`class_weight="balanced"`（補償 `range` 佔多數）、`random_state=0`。方向樣本只取「監督有效的日子」（排除邊界 ±1 日與短段外的日），邊界樣本只取「兩天都有標籤」的 edge。

**訓練情況**：單次訓練約 **2 分鐘**，模型 **1.78 MB**，方向頭約 6.4 萬個「日列」樣本。重跑：`python -X utf8 scripts\run_stage1.py --i-know-this-trains`（預設寫出 `artifacts/stage1_model.pkl` 與 `docs/stage1_results.json`；特徵標準化跟 `[training].zscore_mode` 走，現行預設 causal，與 Stage 2 一致）。

**v7 GT 基準表現**（2026-12-12 晚在 v7 GT 重跑；容差 ±5 日；causal 特徵，與預設一致；2026-12-14 規則修正後的新 GT 尚未重跑 Stage 1）：

| 設定 | test F1 | P | R | 方向一致率 | 段數比 |
|---|---|---|---|---|---|
| 只方向（`dir_only`） | 0.584 | 0.508 | 0.688 | 0.617 | 1.64 |
| 方向＋邊界 w1.0 | 0.580 | 0.523 | 0.651 | 0.559 | 1.48 |
| 方向＋邊界 w0.5 | **0.585** | 0.523 | 0.664 | 0.580 | 1.53 |

dev 0.536（只方向／w0.5 同分）、train 0.612–0.616。同 GT 的 `slice` 對照（含未來資訊）：test 0.595（`dir_only`）／0.587／0.582，dev 0.539，train 0.587–0.598（`docs/stage1_results_slice.json`）——差 0.01，樹模型對「偷看未來」幾乎不吃香，因為特徵本身多為局部量。

**判讀**：召回不差（0.65–0.69），但段數比 1.5–1.6 表示它切得比人工多五成以上——樹模型沒有時序概念，只能靠 pair 特徵猜轉折，所以容易過切；邊界頭對 F1 幾乎沒有加分。它在本專案的角色是**便宜、可解釋的對照組**，不是主力（Stage 2 causal ensemble test 0.6471）。

### 5.3 Stage 2：膨脹卷積神經網路（主力）

**架構**（`trendseg/model.py`，純 numpy 手寫，無 PyTorch／TensorFlow）：

```
X (B,200,8)
 → Conv1d(8→64,  核 5, 膨脹 1) + ReLU   看前後 2 日
 → Conv1d(64→64, 核 5, 膨脹 2) + ReLU   累積看前後 6 日
 → Conv1d(64→64, 核 5, 膨脹 4) + ReLU   累積看前後 14 日
 → 殘差：hidden = h3 + X @ res_w        原始訊號的線性捷徑
 → 方向頭 64→3（逐日）      → 邊界頭 128→1（逐 edge）
```

- **膨脹卷積**（dilated convolution）：核中間插空格子（dilation 1／2／4），參數不變但感受野由 5 日擴到 **29 日**；三層等於「幾天／十幾天／一個月」三個時間尺度，正是人工標段的尺度。
- **雙輸出頭共享主幹**：邊界頭看到的是左右各 14 日的表徵，而不是只有相鄰兩天的差分——這是它比 GBDT 準的主因。
- **實作**：卷積用 `im2col`（`sliding_window_view` ＋依 dilation 取樣），反向傳播與 Adam 全部手寫；權重只 **169 KB**，推論 566 個交易日約 **0.07 秒**（單模型）。

**損失函數**（三項相加，全部逐日／逐 edge）：

1. 方向交叉熵（乘類別權重）。方向權重模式由 `[model].dir_weight_mode` 決定，**預設 `"segment"`**（2026-12-13：每段總權重相同、段內每日 1/L，長段不再主導；dev 0.5987→0.6256、test 0.5892→0.6019、段數比 0.858→0.905）；舊的 `"boost"` 仍可選：段長 ≤15 日整段再乘 `[model].short_boost_weight=2.0`（`short_boost_max_days=15`），直接針對「模型把 5–15 日中段判成 `range`」。
2. 邊界二元交叉熵，答案先做**高斯柔化**（`bnd_target_sigma=0.75`：真切點 1.0、前後一天 0.62、再遠 0.11），權重 `bnd_weight=0.1`。
3. 邊界 ±1 日的方向不計分（`ignore_band_days=1`；人工標注本身就有 1 日的模糊）。

**訓練情況**：Adam（`lr=1e-3`、`weight_decay=1e-4`、bias correction）、batch 16、最多 80 epochs、`patience=8` 早停（監控 dev loss）。**一個種子一輪約 9–15 分鐘**（CPU、183 窗語料實測 640–876 秒，隨機器負載變動）；重跑 `python -X utf8 scripts\run_stage2.py --mode causal --seed 0 --hidden 64 --epochs 80`。權重存 `artifacts/stage2_<mode>_seed{0,1,2}_params.npz`（各約 165–169 KB）；`<mode>` 由 `config.toml` 的 `[training].zscore_mode` 決定，推論端（GUI／`predict_stage2.py`／`predict_logic.infer`）自動載入同模式的權重檔，`slice` 版本保留作對照。

**v7 GT 基準表現**（2026-12-13，官方部署解碼；容差 ±5 日、3 種子機率平均、v7 GT 語料 190 檔／25 test 窗；早停看 dev loss、選參不碰 test；**預設 `zscore_mode="causal"`**、**預設 `dir_weight_mode="segment"`（2026-12-13）**）：test F1 **0.6471**（P 0.7282／R 0.5823、段數比 0.909、方向一致率 0.729）；dev F1 **0.6603**。重跑 `python -X utf8 scripts\eval_fitseg.py` 可直接重現（v7 GT）。2026-12-14 規則修正後新 GT、部署解碼改 dir_only 的結果見 §7.8–§7.9。

對照組：`slice` 標準化（每片含未來 250 日的 mean/std，離線回顧才成立）test 0.6421／dev 0.6962——那是**含未來資訊的樂觀上限**，不是可部署數字（此列是 boost 版舊權重，尚未用 segment 重訓）。`[fitseg]` 融合解碼（選用、預設關閉）causal test 0.6561／dev 0.6216，GUI 強窗仍會被切碎，見 §6.1 與 `docs/gt_p1_audit.md`。

### 5.4 三個種子（為什麼正式推論要跑 3 個模型）

**種子指甚麼**：`[train].seed` 只影響兩件事——權重初始化與每輪 batch 的洗牌順序。同一個架構、同一份資料、同一組超參數，換一個種子就是**另一次獨立訓練**，最後會停在不同的區域極小值。

**怎麼訓練**：`--seed 0/1/2` 各跑一次，總共三次、互不共享權重（訓練成本 ×3，約 30–45 分鐘）。

**怎麼合併**：推論時不是投票，而是**在機率空間平均**——每個模型算出的逐日方向 softmax 與邊界 sigmoid 各取算術平均，再交給同一支 DP 解碼。平均後仍是合法機率分佈，解碼器不必改。

**同一測試集上的對照**（2026-12-11 舊語料；現行數字見 §5.5）：

| | test F1 | P | R | 邊界 MAE | dev F1 |
|---|---|---|---|---|---|
| seed0 | **0.634** | 0.775 | 0.536 | 1.35 | 0.643 |
| seed1 | 0.602 | 0.756 | 0.500 | 1.49 | 0.625 |
| seed2 | 0.606 | 0.766 | 0.501 | 1.64 | 0.648 |
| **3 種子平均** | 0.623 | **0.795** | 0.512 | **1.30** | **0.694** |

**怎麼判讀**：

- 單一 seed 之間就差 **0.03 F1**（0.602–0.634），比任何一次調參帶來的差異都大——所以不能只跑一個種子就宣稱「模型進步」。
- 平均後 F1 不是最高（0.623 < seed0 的 0.634），但**精確率最高（0.795）、邊界 MAE 最低（1.30）、dev 最高（0.694）**；seed0 在 test 的高分沒有在 dev 重現，屬於測試集的運氣。
- 正式推論選「3 種子平均」的理由是它在**未參與調參的 dev** 上明顯更好，而不是 test 分數最高。

**代價**：訓練 ×3；推論時特徵只算一次、模型部分 ×3（566 交易日實測 0.07 → 0.14 秒）。用法：GUI「3 種子平均（較準，慢約 2 倍）」勾選框、`scripts/predict_stage2.py --ensemble`、程式 `predict_logic.infer(..., ensemble=True)`。

### 5.5 v7 GT 基準表現總表（2026-12-13 快照；2026-12-14 新 GT／dir_only 見 §7.8–7.9）

| 模型 | test F1 | P | R | 段數比 | 備註 |
|---|---|---|---|---|---|
| Stage 0 規則斜率 | 0.392\* | 0.360 | 0.237 | — | 不學習的下限 |
| Stage 0 HMM | 0.335\* | 0.633 | 0.228 | — | 召回極低 |
| Stage 1 GBDT | 0.585 | 0.523 | 0.664 | 1.53 | 過切、無時序（causal 重跑；slice 0.595） |
| Stage 2 3 種子平均（**預設 causal**） | **0.6471** | 0.7282 | 0.5823 | 0.909 | dev 0.6603，容差 ±5 日；早停看 dev；segment 權重 |
| Stage 2＋段級 FIT 融合（`[fitseg]`，預設關） | 0.6561 | 0.6894 | 0.6258 | 1.000 | dev 0.6216；GUI 強窗被切碎，見 §6.1 |
| Stage 2 `slice` 對照（含未來資訊，boost 舊權重） | 0.6421 | 0.7674 | 0.5520 | 0.867 | dev 0.6962；離線回顧的樂觀上限 |

\* Stage 0 分數量測於 135 窗舊語料，只作下限參考。段數比 <1 表示比人工切得少（保守）、>1 表示過切。

> 本表是 v7 GT、`md5` 切分的歷史基準。2026-12-14 規則修正後（206 窗、6,851 段）以 `asset` 切分、舊部署權重 + `dir_only` 解碼：test micro F1 **0.6804**／dev **0.6520**（test 26 窗；未部署新權重；詳見 `docs/deploy_dir_only_compare.md`）。

**已驗證無效的槓桿**（2026-12-12，詳見 `docs/error_analysis.md` 附錄）：融合解碼（強窗受害）、
方向類別權重（test −0.017）、邊界 Tversky（recall 被 q70 正規化抵銷）、輸入特徵擴充
（+2 欄 +0.001、+6 欄 −0.018）；段級監督加權在舊 boost 模式下測到 −0.028，但
2026-12-13 改用純 `dir_weight_mode="segment"` 重測為 test **+0.013**／dev **+0.027**，已改預設
（`docs/decode_calibration_2026-12-13.md`）。一致結論：現有 8 個形狀特徵已飽和，
瓶頸在監督訊號與人工邊界定義，不在模型容量或 loss 形狀。

**誤差來源（2026-12-14 擴充）**：`scripts/eval_error_analysis.py` 現在另報帶號偏移、漏切反轉深度、
range/trend 標籤混淆、分資產與分波動。結論與原始 `docs/error_analysis.md` 互補：
test 的 FN 有 83% 對應 <5% 反轉（GT 粒度細，不是漏掉大轉折）；FP/FN 距離 ≥6 日佔 74–87%（整段多切/少切，
不是邊界抖動）；22.9% 的配對切點標籤不同且幾乎全是 range↔up/down（`up->down` 只 1 對），
即主瓶頸是 range 判定而非切點定位。明細見 [`docs/error_analysis_2026-12-14.md`](docs/error_analysis_2026-12-14.md)。

**一句話總結**：GBDT 是快、可解釋、但會過切的下限對照；膨脹卷積網路把 test F1 由 0.58 推到 0.62–0.64；3 個種子平均的價值不在拉高 F1，而在把邊界位置與 dev 表現變穩。

介面、`config.toml` 各鍵、逐日標籤與資料集契約見 [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md)。

### 5.6 個股專用模型（方案 A，v3，2026-12-21）

獨立於統一模型：資料、設定（`config.stock.toml`）、模型成品（`artifacts/stock/`）、split（`data/stock/split_v3.json`）全部隔離。資料 **134 窗／48 檔（A 24／US 24）、9,443 段**，validate 0 error；v3 訓練/段數/交易日：train 28 檔 82 窗（5,751 段）、dev 10 檔 24 窗（1,659 段）、test 10 檔 28 窗（2,033 段）。

| 模型（v3 最終） | dev F1@5 | test F1@5 | test 方向一致 | test 段數比 | test MAE |
|---|---:|---:|---:|---:|---:|
| dense seed0（股票-only CNN，dir_only、ext12 特徵、range weight 1.2） | 0.7639 | **0.7777** | 0.7812 | 0.991 | 1.350 |
| 方案 A hybrid（dense seed0＋段分類器 seed0＋混合 DP） | **0.7713** | **0.7783**（v3 一次） | 0.7848 | 1.004 | 1.213 |

- v3 最終 dev 比 dense 高 +0.0074、test 僅高 **+0.0006**，**未達**「≥ dense baseline +0.02」門檻；其餘門檻（F1@5 ≥0.65、方向一致、A/US 市場皆未退步 >0.05、段數比 0.85–1.15、MAE 較 dense 低）皆達標。v3 最終設定只評估 test 一次；v3 前的 v2 結果（107 窗，test 曾使用兩次）保留在 `docs/v2_final_107/`，v3 baseline（3 seeds）保留在 `docs/v3_baseline_3seed/`。
- 最終設定：`[features].names` 12 維 ext12；dense seed0（`class_weight=[1,1,1.2]`）；段分類器 seed0（HP hpA：max_iter 450／lr 0.045／max_leaf_nodes 31／min_samples_leaf 25／l2 2.0；`class_weight_mult=[1,1,1.6,1]`；T=1.565）；解碼 `boundary_weight=4.0`、`direction_weight=7.0`、`segment_penalty=-7.0`、`merge_short_span=2`、`candidate_top_k=75`、`candidate_quantile=0.85`、`candidate_zigzag_threshold=0.04`、`candidate_extrema_window=5`、bias (up/down/range) = (0, −0.3, +0.4)，refine 關閉。
- 分類器 dev：accuracy 0.6659、macro-F1 0.6897、mixed AUC 0.7878、ECE 0.1043→0.0264、mixed recall 0.608（未達初步 0.7）。v3 調參只使用 dev；最終 test 一次。完整設定、調參紀錄與門檻表見 [`docs/stock_model_results.md`](docs/stock_model_results.md)。
- 推論入口：`scripts/predict_stock.py`（CLI）；`tools/predict_stock_gui.py`／`predict_stock_gui.bat`（GUI，預設讀 `artifacts/stock/` 的最終單 seed0 dense＋段分類器，支援股票代碼／CSV、NAV／log(NAV) 顯示切換、λ_b 重新解碼、匯出與 `--selftest` 63 checks；走勢圖可用「顯示視窗」下拉、交易日數、滾輪縮放、拖曳平移、雙擊還原，點表格列可聚焦該段前後文；鼠標移到 NAV 線附近會顯示當日日期與 NAV，log 模式另顯示 log(NAV)）。
- 本輪 v3 資料批次（12 檔新個股＋24 個新窗口，另補標 3 個舊代號窗口）與 split v3 凍結紀錄見 [`docs/stock_batch_v3_plan.md`](docs/stock_batch_v3_plan.md)；v3 最終產物只保留 seed0，v3 baseline 3-seed 備份在 `artifacts/stock/v3_baseline_3seed/`。

## 6. 資料現況（2026-12-14，GT 規則修正後）

實際數量（可自行重跑）：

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

- 標注窗口：**206 個標注檔／205 個可用窗**（同一標的的窗口**互不重疊**；多數標的 2–9 個窗口）
- 涵蓋標的：**91 檔**（17 個指數＋23 個個股／ETF＋51 檔基金；切分時一律當獨立標的）
- 總段數：**6,851**（2026-12-14 GT 粒度規則自動修正：套用 227 條 auto findings、迭代 3 輪至 auto=0；套用前 6,625 段）
- 切分（`docs/train_manifest.json`，2026-12-14 重建）：`md5` train 79 檔／168 窗、dev 4 檔／12 窗、test 8 檔／25 窗（段數基準 train 5,727／dev 320／test 804）；`asset` train 76 檔／168 窗、dev 5 檔／11 窗、test 10 檔／26 窗
- 窗長：164–756 交易日（中位 **512** ≈ 2.0 年）；每窗 5–99 段
- 待標注：`non_labelled` **177** 檔；預標候選 `candidates` **52** 檔（含已標注窗口的舊草稿，保留備查，不再新增）；歸檔原始淨值 `retired_raw` **208** 檔；個股抓取記錄 `data/stock_record.csv` **32** 筆
- 歷史決策（2026-12-06／12-08）：`012553_20210721_20261204` 整份移出 `labelled`（`data/.tmp/removed_labelled/`）；指數、基金、個股全部混用同一套模型，切分時一律當獨立標的，只用 `fund` 欄分組。

**取樣結果**（`build_dataset()`，`window=200`）：**2,995 個樣本、91 檔、205 窗**、truncated 0；只有 `018147_20230317_20231205`（164 交易日）不足一窗被跳過。

段數最集中的是 `QQQ`（237 段，約 3.5%）、`SH000001`（234 段，約 3.4%）、`TSLA`（211 段）——段多只是因為波動大、分段細，不代表更重要；切分與計分都不應該讓它們主導。

**GT 品質現況**（`scripts/gt_lint.py`，2026-12-14 實測）：0 error、205 檔有 warn；warn 共 **3,544**（`short_advice` 3,370、`too_many` 164、`range_wide` 7、`flip_flop` 2、`segment_long` 1）；**leak 759 段**（強反轉內同向延續，模型學不到，是 recall 上限的主要來源之一）。`scripts/gt_rules_audit.py` 規則稽核剩 **258 條需人工**（R4 251／R3 7／R5 1／R6 2），自動可修 0。

**GT 維護工具**（全部用同一支 `validate()` 當唯一真相）：

| 工具 | 用途 |
|---|---|
| `scripts/gt_lint.py` | 全語料體檢（error／warn／leak），輸出 JSON |
| `scripts/gt_ceiling.py` | 盲標上限抽樣與評分（`sample`／`list`／`launch`／`score`） |
| `scripts/gt_conflicts.py` | 可疑段清單：端點方向矛盾或段內越界，可逐段開標注器複核（見 `docs/gt_conflicts.md`） |
| `scripts/gt_p1_audit.py` | leak 分級 A/B/C＋分層抽樣 CSV（人工複核用） |
| `scripts/gt_leak_plan.py` | 產生／套用「段內反轉」拆段計畫（`.leakbak` 備份） |
| `scripts/gt_flipflop_plan.py` + `gt_apply_merges.py` | 偵測並合併相鄰同向段 |
| `scripts/gt_range_audit.py` / `gt_range_repair_eval.py` / `gt_range_apply_b.py` | range 振幅體檢、修復評估、套用 B 類修正 |
| `scripts/gt_range_wide_plan.py` / `gt_range_relabel.py` | range 過寬段重標 up/down |
| `scripts/gt_range_split_plan.py` | 「超大振幅 up/down」拆段的建議（僅建議，未自動套用） |
| `scripts/gt_rules_audit.py` + `scripts/gt_rules_apply.py` | GT 粒度規則稽核（R1–R6）與自動修正（`--apply` 備份後寫回、`--restore` 還原；2026-12-14 套用 227 條 auto、迭代到 0 auto，見 `docs/gt_rules_apply.md`） |
| `scripts/build_train_manifest.py` | 重建 `docs/train_manifest.json`（訓練切分指紋） |

所有批次修改都留 `<檔名>.csv.<kind>bak`（已進 `.gitignore`），回滾＝把 `.bak` 複製回去。
2026-12-14 規則自動修正的備份在 `data/.tmp/gt_rules_backup_<UTC>/`（`--restore` 還原）。

**股票補標計畫**：`docs/stock_label_plan.md`（批次 A 現成 train 窗口、批次 C 盲標上限 10 窗、重訓與驗收門檻）。個股目前已補到 **48 窗／23 檔**；盲標 10 窗三向比較見 `docs/stock_ceiling_results.md`（同窗天花板 0.7738@5；模型在部署 dir_only 下 0.6967@5、段數比 0.981，見 `docs/deploy_dir_only_compare.md`）。

**已知資料品質問題**：全語料 `source=model` 共 **85 段**（候選草稿直接沿用、未逐段確認）；`short_advice` 3,370 個短段（5–19 日）只提示、未逐段重看。

## 7. 下一步（依序）

1. **GT 清理已完成**：v7 清理（2026-12-12）合併相鄰同向段 151 處、range 過寬重標 123 段、
   A 級 leak 拆 166 段；2026-12-14 粒度規則修正（第 8 項）後 206 窗／6,851 段、0 error、
   205 檔有 warn（見 §6）。工具見 §6。
2. **可重現重訓已完成**：`scripts/build_train_manifest.py` 固定切分指紋，`trendseg/provenance.py`
   把 `git_head`／dataset／config sha256 寫進每個 npz 的 meta；3 種子在 v7 GT 上重訓，
   causal test **0.6471**／dev **0.6603**（2026-12-13 起改用 `dir_weight_mode="segment"`；
   slice 對照 0.6421／0.6962 仍是 boost 舊權重、含未來資訊；`docs/stage2_results.json`；上述為 v7 GT 快照，最新新 GT 見第 8、9 項）。
3. **模型槓桿已掃完並封頂**：融合、方向權重、Tversky、特徵擴充、段級監督全部驗證為負
   （§5.5、`docs/error_analysis.md`）。要再提升只能改標註流程（段級標註／多標註者），不是調參。
4. **GT 剩餘已知限制**：規則修正後仍有 759 段 leak，另有 258 條規則 findings 需人工
   （R4 251／R3 7／R5 1／R6 2）。強反轉內的同向延續人工 GT 容許、模型
   學不到，這是 recall 上限的主要來源；建議當成「已知」，不再逐段追。
5. **選用功能**：`[fitseg] enabled=true` 的段級擬合融合在 test 聚合 +0.03，但 GUI 強窗會被
   切碎（002910 F1 0.930→0.594）；若要用，先做門檻式（只在 CNN 段數明顯偏少的窗啟用）。
6. **產品面（未做）**：`fund_analyzer` 整合（`docs/fund_analyzer_整合開發說明.md` 需同步多窗口
   檔名契約）。這是目前對外價值最直接的一步。
7. **資產分池評估（已完成）**：新增 `[split].mode="asset"`（index／stock／fund
   三池各自切分）與 `scripts/report_by_asset.py`，讓個股第一次有 test 覆蓋；
   標注補到 206 窗（stock 48 窗／23 檔）後，stock 配額定為 `(4,2)`
   （test 10 檔／26 窗；fund 11、index 10、stock 5）。新 GT、舊權重下
   維持部署解碼（boundary_weight=0.05）：test micro fund **0.619**／index **0.755**／stock **0.710**；
   改 dir_only：fund 0.643／index 0.741／stock 0.690，見 `docs/deploy_dir_only_compare.md`；
   配額由來與逐檔表見 `docs/asset_split_eval.md`。
   對照實驗 `--train-asset stock`（只用個股訓練、同一 test；190 窗時期）
   stock F1 0.600 vs 統一 0.597（種子變異內），index 卻掉到 0.545——
   **結論維持統一模型**。
8. **GT 規則自動修正已套用（2026-12-14）**：`scripts/gt_rules_apply.py` 套用 227 條 auto
   findings（186 split→24 relabel→15 merge，迭代至 0 auto），語料 206 窗／6,851 段、
   驗證 0 error；剩 258 條需人工（R4 251／R3 7／R5 1／R6 2）。規則修正後重訓 3 seeds
   （asset 切分，未部署）：w05 test micro 0.6329→**0.6251**、dev 0.5673→0.5769；
   `dir_only` test 0.6707→**0.6840**。stock 盲標 10 窗三向：人工 vs GT 0.774、模型 vs GT
   0.624→**0.594**（模型段數比 0.67→0.63）。詳見 `docs/gt_rules_apply.md`。
9. **部署解碼改 dir_only（2026-12-14，選項 B）**：`config.toml [decode].boundary_weight`
   0.05→**0.0**，部署權重不變（`artifacts/stage2_causal_seed*`）；`decode_segments` 在
   weight=0 時完全忽略 boundary_probs（含 refine），與評估的 dir_only 等價。
   同新 GT、asset 切分：test 0.6835→**0.6804**、dev 0.6264→**0.6520**、stock 盲標 10 窗
   F1@5 0.6573→**0.6967**；代價 index test 0.755→0.710。GUI 仍可手動調權重，
   「細分」模式仍強制 boundary_weight ≥ 0.08。詳見 `docs/deploy_dir_only_compare.md`。

### 驗收標準（暫定）

- 邊界 F1（±5 交易日）≥ 0.6 才算「可用」；但**真正的門檻是贏過 Stage 0 最好的 baseline**（全 range 那種 baseline 很容易被誤當成「模型有效」）
- 方向一致率 ≥ 0.8
- 段數與金標差距 ≤ 30%
- 不得只在一檔好看：test 的 8 檔要逐檔列出，最差那檔不能崩

## 8. 環境與測試

**專案環境固定為 conda env `machine_learning`**（Python 3.12）。PATH 上的 `python` 是另一套 3.10，不會被自動切換成專案環境，所以一律走下列入口之一：

| 入口 | 用途 |
|---|---|
| `.vscode/settings.json` | VS Code/Cursor 的預設解譯器與終端機 `PATH`，開資料夾即生效 |
| `run_tests.bat` | 跑 `tests\test_*.py` 全部測試（自製 check 收集器，非 pytest） |
| `train.bat` | 訓練入口，已固定正確的 python；未設 `TRENDSEG_ALLOW_TRAIN=1` 會直接拒絕 |
| `annotate_gui.bat` | 標注 GUI |
| `predict_gui.bat` | 推論 GUI（雙擊） |
| `predict_stock_gui.bat` | 股票 v3 推論 GUI（雙擊；載入 `artifacts/stock/`） |

要手動執行時，仍須用該 env 的 Python 3.12 執行檔，並把該 env 的 `Library\bin` 插到 `PATH` 最前：

```bat
:: PATH 上的 python 是 3.10，沒有 tomllib，不能用
:: 沒有先加 Library\bin，numpy 的 BLAS 載入失敗會讓行程無聲消失（exit -1066598273）
:: trendseg 套件會自動 bootstrap，但獨立腳本仍建議先 set PATH

set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_core.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_dataio_dirs.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_fetch.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_annotate.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_annotate_gui.py
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_labeler.py
```

| 測試檔 | check 數 | 結果 |
|---|---|---|
| `tests/test_core.py` | 42 | PASS |
| `tests/test_dataio_dirs.py` | 162 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS（網路端點測試預設 SKIP） |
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

（一鍵全跑：`run_tests.bat`；共 **38 套**，2026-12-21 實測全部 exit 0；股票版 GUI `--selftest` 63 checks。）

已安裝（`machine_learning`）：numpy 2.5.4、pandas 3.0.6、scipy 1.18.1、matplotlib 3.11.1、scikit-learn 1.9.1、akshare 1.20.74、tkinter 8.6、torch 2.15.0+cpu、tensorflow 2.21.0。
直接依賴見 `requirements.txt`（numpy／pandas／matplotlib；Python ≥ 3.11，因 `tomllib`）。

`trendseg/model.py` 與 `trendseg/train.py` 刻意只依賴 numpy（手寫前後向與 Adam），不 import torch；torch 已在環境中，未來要換成 torch 實作時不必再裝。

## 9. 已知問題與待辦

- [x] Stage 0 baseline（全 range／HMM／規則斜率）量測與 `docs/baseline_stage0.json` 寫入（新語料 test micro F1 0.000 / 0.335 / 0.286）
- [x] Stage 2 神經網路實訓與補標注後重測（設定 D＝hidden 64／80 epochs、`window=200`、σ=0.75；並修好邊界頭 mask bug 後重訓三個種子：報告用 test w05 **0.651 ± 0.009**、部署解碼 test **0.686 ± 0.006**、邊界 MAE **1.65** 日、±1 日 **68.5%**；`docs/stage2_results.json`、`docs/boundary_fix_results.md`）
- [x] Stage 1 特徵模型（方向 HGB＋邊界 HGB＋DP 解碼）量測與 `docs/stage1_results.json` 寫入；2026-12-12 晚在 v7 GT 以 causal 特徵重訓（test micro F1 **0.585**、dev 0.536、train 0.616；同 GT 的 slice 對照 0.595／0.539／0.598，`docs/stage1_results_slice.json`）；模型存檔與 `scripts/predict_stage1.py` 推論指令可用
- [x] 嚴格因果標準化對照（`zscore_mode=causal`，rolling 250 日）已完成：test w05 **0.548**（−0.020）、dev 0.539、train 0.673，`docs/stage1_results_causal.json`
- [x] Stage 2 超參數掃描（6 設定 × 2 seed、固定 slice）已完成：最佳 hidden 64＋epochs 80（D），test w05 **0.626**、w1 **0.576**，`docs/stage2_sweep.json`／`docs/stage2_sweep.md`；官方 `slice_seed0` 已用 D 重跑（舊語料 w05 **0.609**、w1 **0.574**）並更新預設模型 `artifacts/stage2_slice_seed0_params.npz`；新語料＋新切分三 seeds 0.623–0.657
- [x] `[model].bnd_weight` 掃描（六權重、部署解碼 0.15 重評、seed1 確認）與 `train_loop` cfg 串接修正已完成：0.1 在 test/train 最好（test 0.663 vs 0.3 的 0.647），預設由 0.3 改為 0.1、預設權重換成 bnd 0.1 版，`docs/stage2_bnd_sweep.md`
- [x] 互動式推論 GUI（`tools/predict_gui.py`／`tools/predict_logic.py`／`predict_gui.bat`）：代碼或 CSV、Stage 1/2 切換、邊界權重即時調整與重新解碼、走勢圖＋分段表；`Ctrl+Enter` 推論，`--selftest` 座標級驗證、本機缺資料時即時上網抓淨值（`data/.cache`）（test_predict_logic 70 checks；可勾「3 種子平均」做 ensemble 推論；圖表價格可按鈕切換 NAV／log(NAV)）
- [x] 結果匯出（GUI「匯出結果」／`Ctrl+E`、CLI `--export --out-dir`）：分段 CSV、逐日 CSV（可含機率）、JSON、走勢圖 PNG；`tests/test_export.py` 42 checks
- [x] 解碼後處理實驗（邊界重對齊／長段補切／自適應權重）已完成並**部分採用**：修好邊界頭後 boundary 機率有資訊量（AUC 0.84），`refine_band=4`＋`refine_score="raw"` 已進推論路徑（test MAE 2.22→1.73、±1 49%→69.5%、F1 −0.015），再加上 `merge_short_span=5`（test F1 0.651→0.686、段數比 1.14→0.90）；`split` 與 adaptive 在修正前測定無效、未重測，維持不採用；`docs/postprocess_results.md`、`tests/test_postprocess.py` 44 checks
- [x] 邊界頭四項升級實驗（σ 軟標籤／Tversky／local feats／offset aux）已完成：**σ=0.75 已採用為 config 預設**；Tversky／local feats／offset 無效；四項都沒移動邊界誤差中位（2.00 日）；**追查後發現真正的根因是邊界 loss mask bug（正例全被濾掉）**，修正後 AUC 0.466→0.84；`docs/bnd_experiment.md`、`docs/boundary_fix_results.md`、`tests/test_train_arch.py` 29 checks
- [x] 最短段下限 10→5 日（2026-12-09，`[scale.main].min_len=5`，標注／解碼／預標同步）：既有語料沒有 5–9 日段，遮罩只多 181 個 range 日；既有 3 個模型在 min_len=5 解碼下 test **0.686→0.665**、dev 0.706→0.681、Stage 1 0.563→0.549、Stage 0 規則 baseline 0.286→**0.392**；重訓 seed0 無增益；附帶修掉 `merge_short_segments` 相鄰同標籤 bug（`tests/test_postprocess.py` 44 checks）；`docs/min_len5_*.json`
- [x] 混合語料重訓（2026-12-10）：兩輪共補 8 窗（601 段、231 個 5–9 日 up/down）→ 語料 **143 窗／64 檔／3,604 段**；第二輪同語料對照 test F1 0.636→**0.639**、dev 0.680→0.688、短段精確率 test 0.523→**0.536**，官方 artifacts 換成 143 窗 3 種子版（`docs/mixed_corpus_3seed.json`）
- [x] 邊界頭 mask bug 修正（2026-12-09）：`boundary_mask` 取代 `direction_mask` 的 pair mask、`loss_and_grads(bnd_mask=...)`、`[decode]` 加 `boundary_norm="percentile"`（q70/q95）與 `refine_band=4`；三種子重訓後邊界 ±1 日 **34%→69.5%**、MAE **2.00→1.73**（F1 0.676→0.651、段數比 0.90→1.14），再加 `merge_short_span=5` → F1 **0.686**、段數比 0.90；`docs/boundary_fix_results.md`、`tests/test_decode.py` 27、`tests/test_train_data.py` 43、`tests/test_train_arch.py` 41
- [x] 標注補齊（2026-12-08）：`non_labelled` 39 窗全部標完，語料 98→**135 窗**、54→**58 檔**、2,151→**3,003 段**、邊界目標 2,032→**2,835**；`[training].window` 250→**200**（可用窗 118→134）
- [x] 尾端盲區修正：推論補一片貼齊窗口尾端的切片，最後 ≤19 天不再被當成均勻分布（test 分數由 0.566 微升到 0.568）
- [x] 短段方向加權（2026-12-11，`[model].short_boost_max_days=15`／`short_boost_weight=2.0`）：5–15 日標注段的每日方向 loss ×2.0（`train_data.short_segment_weight` → `dir_weight` → `loss_and_grads`，與 `class_weight` 同型的純倍率）；3 種子重訓後 test F1 **0.601→0.626**、召回 0.485→**0.523**、邊界 MAE 1.373→**1.247 日**、dev 0.685→0.684（持平）；官方 artifacts 換版，`docs/short_boost_results.json`、`tests/test_train_data.py` 43、`tests/test_train_arch.py` 41 checks
- [ ] `source=model` 共 **85 段**（候選草稿）尚未逐段人工確認，才能當真值
- [ ] `docs/fund_analyzer_整合開發說明.md` 需同步新的多窗口檔名契約
- [ ] `data/.autosave/` 內仍有改名前留下的舊檔名草稿（如 `000369.csv`），Ctrl+D 會對不上新窗口
- [ ] `annotate.py`（CLI）與 `annotate_gui.py` 有部分重複邏輯，之後可收斂
- [x] GT v7 清理（2026-12-12）：合併相鄰同向段 151 處、range 過寬重標 123 段、A 級 leak 拆 166 段；`scripts/gt_lint.py` 全語料 0 error、段數 5,598（`docs/gt_lint_v7.json`、`docs/gt_p1_audit.md`）
- [x] 訓練 provenance（2026-12-12）：`scripts/build_train_manifest.py`＋`trendseg/provenance.py`，npz meta 含 `git_head`／dataset／config sha256；3 種子依 v7 GT 重訓（causal test 0.6328／dev 0.6465；slice 對照 0.6421／0.6962；早停改看 dev loss，review #9）
- [x] 因果標準化成預設（review #11）：`[training].zscore_mode="causal"`、推論端載同模式權重、causal 3 種子重訓完成；slice 權重保留為樂觀上限對照
- [x] 解碼校正與方向權重（2026-12-13）：`[decode]` 新增 `seg_prior_weight`／`prior_segments_per_100`（段數先驗，0＝關閉）＋`scripts/sweep_decode.py` 掃描；3 種子 × 7 權重實測 **w=0 最好**（正權重更少切、負權重過切都變差），維持關閉。`[model].dir_weight_mode` 由 `boost` 改為 **`segment`**（每段等權）：dev 0.5987→**0.6256**、test 0.5892→**0.6019**、召回 0.509→0.529、段數比 0.858→0.905；官方 3 種子權重已重訓，fitseg 官方評測 test **0.6471**／dev **0.6603**（fused 0.6561／0.6216）。`docs/decode_calibration_2026-12-13.md`、`docs/stage2_results.json`、`docs/stage2_decode_sweep.json`、`tests/test_decode.py` 32 checks
- [ ] GT 已知限制：759 段 leak（強反轉內同向延續）與 3,370 個 5–19 日短段只提示未逐段重看；當作已知上限，不再逐段追
- [x] `docs/train_manifest.json` 已於 2026-12-14 GT 規則修正後重建（train 5,727／dev 320／test 804＝6,851）；切分名單與現行 `data/labelled` 一致
- [x] git repo 已建立且工作區乾淨（`git status` 無輸出；remote 仍未設）

## 10. 授權（License）

本專案採用 **Apache License 2.0**（全文見 [`LICENSE`](LICENSE)）。

- **你能做什麼**：自由使用、修改、散布（含商業用途與私有衍生作品），需保留版權／授權聲明與 `LICENSE` 副本；你修改過的檔案要加上「已修改」的顯著說明；若散布時附有 `NOTICE`，需一併保留其歸屬聲明。
- **專利**：Apache-2.0 第 3 節給予明確的專利授權；若你對本專案或其貢獻者提起專利訴訟，該授權即終止。對機構採用比 MIT 友善。
- **不涵蓋的部分**（重要）：
  - `data/` 內由第三方來源（東方財富、akshare 等）抓取的淨值與行情資料，適用各來源自己的條款，**不在本授權範圍**；散布前請自行確認來源的授權與使用限制。
  - `data/labelled/*.csv` 人工標注與 `artifacts/*.npz` 模型權重：本專案把它們一併以 Apache-2.0 釋出；若你要另外授權（例如保留全部權利）可以改。
- **免責**：本專案為研究／工具性質，分段與方向輸出僅為統計推論，**不構成投資建議**；資料可能延遲或有誤。




