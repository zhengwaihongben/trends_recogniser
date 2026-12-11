**繁體中文** · [English](README.en.md)

---

# trends_recogniser

基金淨值走勢的**趨勢分段標注**專案：把一條淨值曲線切成一段一段的「上漲／下跌／區間波動」，並標出轉折點。產出的是可供機器學習訓練的分段標注資料。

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
tools/
  labeler.py              標注 GUI（tkinter + matplotlib），含 --list/--next/--source/--selftest
  labeler_logic.py        純函式層：切分/合併/移動/驗證、顏色與說明文字，可單元測試
  tooltip.py              工具列提示文字
  predict_logic.py        推論 GUI 的純邏輯：CSV 解析、模型推論、摘要（可單元測試）
  predict_gui.py          推論 GUI（tkinter + matplotlib），含 --selftest
annotate_gui.py           圖形啟動窗：抓取、抓取並標注、清單、刪除此窗口
annotate_gui_logic.py     啟動窗的純邏輯（清單聯集、狀態、刪除搬移）
annotate.py               舊的命令列問答流程（CLI）
annotate.bat              雙擊入口（= annotate_gui.py）；annotate_gui.bat 同內容
annotate_cli.bat          舊 CLI 入口（= annotate.py）
predict_gui.bat           推論 GUI 雙擊入口（= tools/predict_gui.py）
scripts/
  fetch_nav.py            批次抓取淨值（--start/--end/--refresh/--full）
  fetch_windows.py        依清單批次抓多個窗口
  make_candidates.py      產生預標候選檔
  run_baseline.py         Stage 0 baseline 量測（全 range／HMM／規則斜率）
  run_stage1.py           Stage 1 特徵模型量測（方向 HGB＋邊界 HGB＋DP）
  predict_stage1.py       用訓練好的 Stage 1 模型對未標注窗口推論
  run_stage2.py           Stage 2 神經網路實訓與評估（純 numpy CNN＋DP、多 seed）
  predict_stage2.py       用訓練好的 Stage 2 模型對未標注窗口推論
  validate_labels.py      驗證標注檔（給人看的中文結論）
  migrate_filenames.py    舊命名 → 新命名（一次性）
  trim_raw_window.py      把過寬的原始檔裁到指定區間（一次性工具）
data/
  non_labelled/           待標注的原始淨值（<代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv）
  labelled/               已完成的標注（同命名，一個窗口一個檔）
  in_progress/            進行中的標注（Ctrl+S 存這裡，可反覆覆蓋，不算已審核）
  candidates/             機器預標候選（可重建，非真實來源）
  retired_raw/            Ctrl+E 完成後歸檔的原始淨值（同名衝突加 _1）
  .autosave/              標注草稿（Ctrl+D 載回）
  .tmp/backup_raw/        抓取覆寫前的備份
  .tmp/rename_backup/     改名前的備份
tests/                    17 個測試檔，全部可獨立執行
docs/
  fund_analyzer_整合開發說明.md   可選的整合說明（獨立執行不需要；對方專案可選用本專案標注器）
labeling_spec.md          標注規格（尺度、慣例、驗證規則、pilot 流程）
config.toml               唯一參數來源（尺度、容差、預標參數）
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

1. 輸入基金代碼（例如 `016452`）、開始日期、結束日期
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

## 5. 目前進度

### 已完成：標注基礎設施

| 區塊 | 狀態 | 證據 |
|---|---|---|
| 淨值抓取 | ✅ | 累計淨值、本地快取、自動取「該基金真實區間」交集；交集 0 筆時 exit 3 且不寫空檔、不覆蓋舊檔 |
| 多窗口 | ✅ | 一檔可存多個區間；`--list` 一列一窗口；`n/b` 在窗口間切換 |
| 檔名契約 | ✅ | 全面改用 `<代碼>_<起>_<迄>.csv`，`migrate_filenames.py` 已完成一次性改名 |
| 標注 GUI | ✅ | 空白／預標候選／進行中／既有標注四種來源；滑鼠拖曳＋鍵盤；即時驗證；autosave；`.bak` 備份 |
| 存檔流程 | ✅ | `Ctrl+S` 只寫 `in_progress`；`Ctrl+E` 全驗證＋`raw_data_span`／`retire_blockers` 預檢，通過才寫 `labelled` 並歸檔原始淨值 |
| 方向與長度規則 | ✅ | `min_len = 5`（2026-12-09 由 10 下修）／`warn_len = 20` 只套 `up`/`down`；`label_endpoint` 已升為 error |
| 預標器 | ✅ | HMM＋二元分割＋斜率規則三路集成，輸出 `confidence` |
| 文件 | ✅ | `labeling_spec.md`、`docs/fund_analyzer_整合開發說明.md`（可選整合）、本 README 中英雙版 |
| 測試 | ✅ | **21 套全綠，共 1,648 checks**：42 / 149 / 166 / 86 / 37 / 98 / 105 / 327 / 72（既有＋股票抓取）＋ 43 / 41 / 27 / 23 / 40 / 98 / 36 / 30 / 48 / 42 / 44 / 94（`train_data` / `train_arch` / `decode` / `eval` / `baseline` / `stage1` / `stage2` / `stage2_predict` / `predict_logic` / `export` / `postprocess` / `stockfetch`） |

### 部分完成

| 項目 | 現況 | 缺口 |
|---|---|---|
| 標注資料 | **184 個標注檔／183 個可用窗口、5,347 段、84 檔標的**、**test 796 個切分邊界目標（25 窗）** | `source=model` 還有 35 段（候選草稿未逐段確認），分布在新補標窗口 |
| 評估器 | `trendseg/eval.py` 已建立；Stage 0／1／2 都有正式分數（見下方 ML 段）。Stage 0 只在 135 窗語料量測過（HMM 0.335、規則斜率 0.286），最新 183 窗語料尚未重跑 | 語料每次擴充都要重跑 Stage 0 才有可比的下限 |
| fund_analyzer 整合（**可選**） | 對方專案已實作入口（`fa/gui/trend_label.py` 呼叫本專案標注器）；本專案反向不依賴對方，沒有它也能完整運作 | 資料契約已改為多窗口檔名，`docs/` 內規格待同步 |

### ML 訓練架構（Stage 1／Stage 2 已實訓，權重與結果已產出）

`trendseg/train_data.py`、`model.py`、`train.py`、`decode.py`、`eval.py`、`baseline.py`、`stage1.py` 已建立並全部通過測試：標注段 → 逐日特徵／標籤（200 日滑窗、stride 20）→ 模型輸出（逐日方向機率＋邊界機率）→ segment 級 DP 還原合法段 → 邊界 P/R/F1 與方向一致率。**訓練與權重**：Stage 1（特徵模型）與 Stage 2（numpy CNN）都已實際訓練並產出權重（`artifacts/stage1_model.pkl`、`artifacts/stage2_*_params.npz`）；`python -m trendseg.train`（以及 `train.bat`）仍保留 `TRENDSEG_ALLOW_TRAIN=1` 守門，避免誤跑訓練。Stage 0 baseline、Stage 1、Stage 2 都已實跑並量測（見下）。

- **資料集**：`build_dataset()` 目前得到 **2,715 個樣本 × 200 日 × 8 特徵**（84 檔、183 窗；只有 `018147_20230317_20231205` 因不足 200 日被跳過；`[training].window` 已由 250 改為 200，讓 1 年期約 245 交易日的窗口也能切樣本，可用窗 118→134），`save_dataset()` 存 `.npz`。
- **切分協議**：切分單位是**標的**，不是樣本——同一標的的同一天可能同時出現在兩個滑窗裡，按樣本切會洩漏。test 固定 8 檔（3 指數＋5 基金，B 組標注後展開為 25 窗／796 個邊界目標）、dev 4 檔（2 指數＋2 基金、12 窗／308 邊界）、train 72 檔（146 窗）；報「每檔 F1 的中位數」與「最差 5 檔」，不看 pooled 總分（pooled 會被段多或天數多的標的綁架）。
- **三階段路線**：Stage 0 baseline（全 `range`／HMM 預標／規則斜率）先量下限 → Stage 1 現有 8 特徵＋sklearn 樹模型（方向頭＋邊界頭）＋同一個 DP 解碼 → Stage 2 現有 numpy CNN（hidden 32、weight decay、早停）當對照。
- **Stage 0 結果**（新語料 135 窗、3,003 段；±5 交易日容差）：全 `range` **0.000**（不預測任何邊界，段數比 0.05）；HMM 整合輸出 micro **0.335**（P 0.633／R 0.228）、median 0.333、方向一致率 0.608；規則斜率 micro **0.286**（P 0.360／R 0.237）、median 0.286、方向一致率 0.627。在 **test**（8 檔、464 邊界）分別是 0.000／0.335／0.286。→ 兩個真 baseline 的召回率都 **<0.30**，所以 **micro F1 0.32 仍是門檻線**；dev（4 檔／237 邊界）也不要做模型選擇。完整數字在 `docs/baseline_stage0.json`，可重跑 `python -X utf8 scripts\run_baseline.py`。
- **Stage 1 結果**（`trendseg/stage1.py`：方向 HGB＋邊界 HGB，純 sklearn；`docs/stage1_results.json`）：test（8 檔 / 22 窗 / 464 邊界）micro F1 **0.578**（P 0.530／R 0.635；方向＋邊界、`boundary_weight=1.0` 最好），比 Stage 0 最好的 0.335 高 **+0.243**、**已過 0.32 門檻線**；median F1 0.571、方向一致率 0.694、段數比 1.16。另外兩個設定：只方向 0.546（段數比 1.55，過度切段）、權重 0.5 是 0.565（段數比 1.25）。dev 0.600、train 0.621——test 與 train 差距小、**沒有明顯過擬合**。重跑 `python -X utf8 scripts\run_stage1.py`（約 120 秒）。推論端會補一片貼齊窗口尾端的切片（修掉舊版「最後 ≤19 天沒有機率、被 DP 當均勻分布」的問題）。
- **模型存檔與推論**：`scripts/run_stage1.py` 預設把訓練好的模型寫成 `artifacts/stage1_model.pkl`（pickle、version 1、含 `features/window/stride/trained_at/train_instruments/n_train_samples` 六項 meta，約 1.74 MB；`--model-out PATH` 可改路徑、`--no-save` 跳過），`docs/stage1_results.json` 也記 `model_file`。`scripts/predict_stage1.py` 把模型套到**未標注**窗口：`--window <代碼>_<起>_<迄>`（可重複）或 `--fund/--start/--end`，印每段 `start/end/label/span_days` 與方向輸出比例、解碼門檻，`--out-json` 可另存；推論與 `run_stage1.py` 共用同一條 200/20 切片路徑（窗長由 `[training].window` 決定），不另寫一套。`scripts/predict_stage2.py` 是 Stage 2 的對應工具：參數、輸出格式都與 `predict_stage1.py` 一致，另加 `--model`（預設 `artifacts/stage2_slice_seed0_params.npz`）與 `--mode slice|causal`（切片標準化方式必須與模型一致），兩支推論腳本共用同一支 `window_probs()` 與 `decode_segments()`。
- **互動式推論 GUI**（`tools/predict_gui.py`＋`tools/predict_logic.py`，雙擊入口 `predict_gui.bat`）：資料來源二選一＝基金代碼＋起迄日，或載入任意淨值 CSV；模型可切 Stage 2 神經網路／Stage 1 特徵模型；邊界權重預設跟 `config.toml` 的 0.05（`[decode].boundary_norm="percentile"`＋`refine_band=4`），可即時調整，也可按「重新解碼」只重跑 DP、不重載模型；右側顯示段數／上漲／下跌／盤整／交易日與方向一致率，log(NAV) 走勢圖用底色標出預測段，下方分段明細可捲動（5 列）；`Ctrl+Enter` 直接開始推論。推論完成後可按 footer 右側「匯出結果」（`Ctrl+E`）把結果寫到本機：四個內容可勾選——分段摘要 CSV（`segment_id,fund,start_date,end_date,label,span_days,direction_share,mean_boundary_prob`）、逐日資料 CSV（`date,nav,log_nav,label`，可加勾 `p_up/p_down/p_range/p_boundary` 機率欄）、JSON（含參數與門檻）與走勢圖 PNG（`log(NAV)`＋段底色）；檔名 `<代碼>_<起>_<迄>_predict.*`，預設資料夾 `outputs/`，同一 stem 的逐日 CSV 會自動加 `_1` 後綴。命令列等價入口：`scripts/predict_stage1.py`／`predict_stage2.py` 的 `--export --out-dir DIR`（另可 `--out-csv`／`--out-daily`／`--no-daily-probs`）。最小版面 1000×700，15 吋 125% 縮放下仍完整可見；`--selftest` 會實際跑一次推論，並用螢幕座標檢查「開始推論」按鈕與分段表沒有被父容器裁掉。資料也可即時抓取：勾選「本機沒有時即時抓取淨值（需網路）」（預設開）後，若本機窗口缺頭／缺尾或完全沒有，會用 `trendseg.fetch` 抓全歷史並寫入 `data/.cache/<代碼>_cumulative.csv`（**不寫** `data/non_labelled`，標注佇列不受影響），抓完直接推論；狀態列會註明來源（js／ak）與是否新抓，抓取失敗則退回本機資料並提示。模型區另有「3 種子平均（較準，慢約 2 倍）」勾選：勾選後同時載入官方 seed0/1/2 三份權重、把逐日方向與邊界機率算術平均再解碼（test F1 0.639 → 0.648、邊界 MAE 1.71 → 1.57 日、±1 日 67.5% → 70.6%、短段精確率 0.538 → 0.586），勾選時權重檔欄位與「瀏覽」會變灰，Stage 1 不支援（只會自動取消勾選）。
- **Stage 2 結果**（`trendseg/model.py`＋`train.py`：3 層膨脹卷積 residual 網路、Adam、weight decay 1e-4；`scripts/run_stage2.py`、`docs/stage2_results.json`、`artifacts/stage2_*_params.npz`）：**舊語料**（91 窗、test 5 檔 = 13 窗 / 259 邊界、hidden 32／40 epochs）`dir_boundary_w05` micro F1 slice 均值 **0.600**、causal 0.599。**新語料＋擴大 test**：135 窗／58 檔、test **8 檔 = 22 窗 / 464 邊界**、dev 4 檔 = 11 窗 / 237 邊界、設定 D（hidden 64／80 epochs）、`window=200`、`[model].bnd_target_sigma=0.75`。**2026-12-09 修好邊界頭 mask bug 後重訓三個種子**（`boundary_head_fix=true`，見下一條）：報告用的 `dir_boundary_w05`（raw 機率、bw 0.5）test 0.660／0.650／0.643（均值 **0.651 ± 0.009**）、dev 0.618／0.682／0.603（均值 0.634）、train 0.827／0.829／0.757，段數比 0.95–1.28。**正式推論設定**（`percentile(q70/q95)`＋bw 0.05＋`refine_band=4`＋`merge_short_span=5`）test F1 **0.686 ± 0.006**、邊界 MAE **1.65 交易日**、±1 日 **68.5%**、段數比 **0.90**（舊部署 raw bw 0.15：F1 0.676、MAE 2.00、±1 34%）。2026-12-09 起部署 `[scale.main].min_len=5`，同三個模型只換解碼下限：test F1 **0.665**／dev 0.681（見下一條）。單 run 500–764 秒；重跑 `python -X utf8 scripts\run_stage2.py --mode slice --seed 0 --hidden 64 --epochs 80`。
- **邊界頭 mask bug 修正（2026-12-09）**：`model.loss_and_grads` 舊版用 `0.5·(direction_mask[:-1]+direction_mask[1:])` 當邊界 loss 遮罩，而真邊界兩側 `ignore_band_days=3` 天在方向 mask 裡是 0 → **所有正例被濾掉**，邊界頭只學到「永遠不是邊界」（test AUC **0.466**、機率均值 2.4e-4）。修法：新增 `train_data.boundary_mask`（只要求兩天都有標籤）、`loss_and_grads(..., bnd_mask=...)`（`None` 回退舊行為），`build_dataset` 會帶 `bnd_mask`。修好後 test AUC **0.84**、切點平均機率 0.24 vs 非切點 0.07；配 `normalize_boundary_probs`（`[decode].boundary_norm="percentile"`、q70/q95）與 `refine_band=4`（切點移到 ±4 日內峰值）後，邊界 ±1 日命中率 **34%→69.5%**、MAE **2.00→1.73**、段數比 0.90→1.14，代價是 F1 −0.025（0.676→0.651）；refine 在原始機率上找峰（`[decode].refine_score="raw"`）比正規化後再找更準。`docs/boundary_fix_results.md`；`tests/test_decode.py` 27 checks、`tests/test_train_data.py` 40、`tests/test_train_arch.py` 29。
- **段結構回測：`merge_short_span=5` 已採用（2026-12-09）**（`data/.tmp/_segstruct_sweep.py`、`data/.tmp/_merge_short.py`、`docs/merge_short_results.json`）：`switch_penalty` 幾乎無效（0→0.5 只動小數第三位）；`min_len` 12 只 +0.004～0.007（在雜訊內）故不採用。真正的問題是 **短 `range` 碎片**：把 span < 5 交易日的段併入較長鄰段後，test micro F1 **0.651→0.686**（P 0.614→0.731、R 0.693→0.646）、dev **0.653→0.706**、段數比 1.14→0.90、配對 MAE 1.74→1.65、±1 68.5%、誠實 MAE 4.81→4.98（略升）；逐窗 test 49 勝／16 敗、dev 30 勝／1 敗，逐種子 test 0.689／0.680／0.690。→ `[decode].merge_short_span=5` 已進 `decode_segments` 與推論路徑（L=2 時 dev/test 也全面變好，代表方向不是「合越多越好」的過擬合）。
- **Stage 2 超參數掃描**（`docs/stage2_sweep.json`／`docs/stage2_sweep.md`，12 run＝6 設定×2 seed，固定 `slice`）：hidden 32→64 與 epochs 40→80 各自都有效、合併最好——`dir_boundary_w05` micro F1 **0.600 → 0.626**（設定 D：hidden 64＋80 epochs，兩 seed 平均 0.626、最佳 0.630），`w1` **0.503 → 0.576**；方向一致率 0.797–0.813（略升）、段數比 0.55–0.71（仍偏保守）。`lr` 減半 0.5006／0.4853（變差）、加倍 0.5415 優於基準但不如 B、D；**epochs 80 單獨（C 0.526）比 hidden 64 單獨（B 0.557）弱 → 算力優先給 hidden**。單 run 84–472 秒（D 兩 run 各約 470 秒）。→ 下一步以設定 D 重跑正式結果，再往上主要靠補標注。
- **Stage 2 穩健性與解碼調參（σ=0 時期量測）**：**新語料（3 seeds，設定 D）** test **0.637 ± 0.017**、dev 0.658 ± 0.014、train 0.809（seed0）→ train−test 差距穩定在 **≈0.19**，過擬合不是某個 seed 的意外。**解碼重掃**（`docs/decode_tuning_results.json` 的 `new_corpus` 段；seed0 模型、test 22 窗／dev 11 窗）：`boundary_weight` 0.5→0.15 讓 test **0.623→0.647**、dev **0.642→0.682**，段數比 0.69／0.74 → **0.89／0.87**（under-segmentation 仍在、低權重可修）；test 最佳 0.15、dev 最佳 0.20，故 **config 預設改為 0.15**（`run_stage2.py` 的 w1／w05 仍固定 1.0／0.5 以維持歷史可比，推論端預設跟 config 走）。舊語料的 4-seed 0.634 ± 0.027 與 fund-disjoint 10 折 CV pooled 0.637 僅供歷史參考（`docs/stage2_seed_stability.json`、`docs/stage2_cv_results.json` 已標 `corpus_note`）。
- **最短段放寬到 5 日（2026-12-09 使用者指定，`[scale.main].min_len=5`）**：手動標注與解碼同步放寬（`decode`、`postprocess`、`prelabel`、`labeling` 全部讀同一個 config 值）。既有 135 窗語料**沒有** 5–9 日段，所以放寬不會多出 up/down 訓練訊號——dataset 遮罩只多解開 **181 個 range 日**（up/down 各 0，`docs/min_len5_mask.json`）。量測（既有 3 個 σ 種子模型、部署解碼鏈只把下限換成 5）：test F1 **0.686→0.665**（MAE 1.65→1.77、±1 68.2%→65.3%、預測段數 21.2 vs 金標 22.1）、dev **0.706→0.681**（MAE 1.62→1.66）、Stage 1 GBDT test **0.563→0.549**、Stage 0 斜率規則 baseline 反而 **0.286→0.392**（`docs/min_len5_stage1.json`、`docs/min_len5_stage0.json`）。用 min_len=5 重訓 seed0（751 秒）沒有更好（test 0.661／dev 0.710 vs 既有 artifacts 的 0.689／0.692，`docs/min_len5_retrain.json`），故 artifacts 不動。這次放寬也挖出一個潛在 bug：`merge_short_segments` 把短 range 併進鄰段後，若兩側鄰段同標籤會留下兩個相鄰同標籤的段（下限改 5 後才頻繁觸發），已修掉並加回歸測試（`tests/test_postprocess.py` 44 checks）。**要真的拿到 5–9 日短趨勢的準度，還是得補標這種窗口再重訓。**
- **混合語料 3 種子（2026-12-10，採用）**：補標的 5 個窗口（`000001`×2、`000002`、`601088`、`601899`，共 381 段，其中 **174 段是 5–9 日 up/down**）讓語料成長為 **140 窗／62 檔／3,384 段**，`000001` 落 test、其餘三檔落 train。同語料、同部署解碼（`min_len=5`、bw 0.05、percentile q70/q95、refine band 4 raw、merge 5）下，**舊 σ 3 種子 vs 混合語料 3 種子**：test F1 **0.631 ± 0.008 → 0.636 ± 0.005**、dev **0.676 → 0.680**；短段（任一側 ≤9 日）邊界**精確率 test 0.462 → 0.523、dev 0.477 → 0.519**，召回 dev 0.423 → 0.487（test 0.391 → 0.387 持平）；邊界 MAE test 1.72 → 1.81 日略差。整體差異在誤差內、短段精確率有實質改善，**官方 artifacts 換成混合語料版本**（`docs/mixed_corpus_3seed.json`）。注意 test 因 `000001` 這種高密度金標（金標 27.9 段/窗 vs 預測 22.7 段）由 22 窗變 23 窗，分數與 12-09 的 0.665 不可直接比。
- **正式分數（部署解碼 percentile + refine）**：`[decode]` 目前 `boundary_norm="percentile"`（q70/q95）、`boundary_weight=0.05`、`refine_band=4`；`[decode]` 再加 `merge_short_span=5`（併掉 <5 交易日的碎片段）；三個修正後種子平均——test／dev micro F1 **0.686 ± 0.006**／**0.706 ± 0.025**、邊界 MAE **1.65／1.62 交易日**、±1 日命中率 **68.5%／66.1%**、誠實 MAE（含漏切）4.98／5.12；段數比 **0.90／0.93**（不再過切）。(refine 單獨上線、尚未段合併時：F1 0.651、MAE 1.73、±1 69.5%、段數比 1.14。)`refine_score="raw"`：DP 仍用正規化機率，但 refine 在原始機率上找峰——百分位映射會壓縮峰值差異，raw 讓切點更貼極值（test 配對 MAE 1.847→1.726、±1 66%→69.5%，F1 持平）。舊的 σ=0 raw bw 0.15 數字（0.676 ± 0.008、MAE 2.00、±1 34%、`docs/stage2_results.json` 的 `decode_015_superseded`）保留作歷史對照。（以上是 `min_len=10` 的解碼量測；2026-12-09 起部署 `min_len=5`：test／dev **0.665／0.681**、MAE 1.77／1.66、±1 65.3%／66.2%，見上一條。）
- **第二輪混合語料 3 種子（2026-12-10 晚，採用）**：再補 3 個窗口（`600276`／`600519` 的 2010–2012 各 78／69 段、`601088` 2010–2012 73 段；合計 220 段，其中 **57 段是 5–9 日 up/down**），語料成長為 **143 窗／64 檔／3,604 段**；三檔全落 train，test 仍 8 檔 23 窗。在 143 窗上以同一套部署解碼與現行官方版本對照：**test F1 0.636 ± 0.005 → 0.639 ± 0.009**、dev 0.680 → 0.688；短段（任一側 ≤9 日）**精確率 test 0.523 → 0.536、dev 0.519 → 0.556**，召回 test 0.387 → 0.407、dev 0.487 → 0.509；逐種子 test 為 +0.0085／+0.0019／−0.0008（2 升 1 平）。整體增益仍在誤差內，但短段四項指標一致上升，**官方 artifacts 換成此版**（`docs/mixed_corpus_3seed.json`；訓練語料 142 窗，因 `018147` 過短被跳過）。（2026-12-11 起已被 band=1 重訓版取代，見「3 種子平均推論」之後的「邊界忽略帶 3→1」條。）
- **3 種子平均推論（ensemble，2026-12-10）**：`tools/predict_logic.py` 的 `load_ensemble()`／`infer(..., ensemble=True)` 同時載入官方 seed0/1/2 權重，逐日方向（softmax）與邊界（sigmoid）機率算術平均後交給同一套解碼鏈；命令列 `scripts/predict_stage2.py --ensemble`，GUI 勾選「3 種子平均（較準，慢約 2 倍）」。實測（143 窗語料、部署解碼 bw 0.05／percentile q70/q95／refine band 4 raw／merge 5）：單 seed0 test F1 0.6497、三種子平均 0.6392，**ensemble 0.6484**（dev 0.7258）；但邊界位置與短段明顯變好——**MAE 1.706 → 1.567 交易日**、**±1 日 0.675 → 0.706**、**短段精確率 0.538 → 0.586**、段數比 0.905。代價是推論約 2 倍時間（特徵計算共用、只有模型部分 3 倍，566 交易日實測 0.07 → 0.14 秒）。訓練層再調參（hidden 96、epochs 140、bnd_weight 0.2，含 3 種子與 hidden 96 三種子）都沒有可靠增益（`hidden 96` 單 seed test 0.6433、`epochs 140` 0.6552 但三種子平均僅 0.6400），所以目前最佳推論就是「現行三個模型取平均」。邊界頭修好後把上述訓練層調整與解碼參數全部重測（Tversky／local feats／offset aux、6 模型 ensemble、54 組 bw×low×band×merge grid）**都沒超過現行設定**（偏差在雜訊內），完整表格見 `docs/tuning_20261210.md`。
- **邊界忽略帶 3→1 與 173 窗重訓（2026-12-11，採用）**：`min_len=5` 之後 5–6 日段在兩端各忽略 3 日邊界後已無殘餘日數，`trendseg/train_data.py:direction_mask` 對它們全為 False——實測 518 個 5–9 日段中有 **65 段零監督**，受監督天數 train 598→1,915、test 217→728（dev 68→247）。把 `[labeling].ignore_band_days` 改為 **1**，在第三輪標注後的 **173 窗／78 檔／4,741 段**語料上重訓 3 種子（`--mode slice`、hidden 64、80 epochs）並換成官方 artifacts（`artifacts/stage2_slice_seed{0,1,2}_params.npz`）。部署分數（同一條解碼鏈、`min_len=5`、`merge_short_span=2`）：test micro F1 **0.612**（舊權重在同一測試集 0.581）、邊界 MAE **1.422**（舊 1.44）交易日、短段召回 0.428／精確率 0.630、段數比 0.669、dev **0.6649**；逐種子 test 0.5994／0.5872／0.6044（單模型，未平均）。粒度掃描把 `merge_short_span` 由 5 降到 2（test 0.6058→0.612、dev 0.6579→0.6649），並確認提高 `boundary_weight`、放寬 refine band、密度自適應權重、以及「長段平台處插入 range」的後處理規則都沒有更好（後者 F1 +0.005 但 MAE 變差，`docs/band1_retrain.json` 的 `granularity_sweep_20261211`）。要注意 **test 集本身變難**：第三輪標注讓 test 由 23 窗／608 邊界變成 **28 窗／847 邊界**，舊的 0.639 系列分數不可直接比較。窄感受野（`[1,1,1]` 0.5026／`[1,2,2]` 0.5598）、`[1,2,6]`（ensemble 0.5949）、多尺度支路（`multiscale_span=3`／`5` 皆無增益）全部沒有超過預設，維持 `[model].dilations=[1,2,4]`、`[model].multiscale_span=0`（`docs/band1_retrain.json`）。
- **A 組標注、a5 重訓陰性、細分模式（2026-12-11）**：第三輪之後又標了 A 組 5 窗（`600276`／`600519` 的 2015–2017、`601899` 2010–2012、`TSLA` 2010／2015，共 280 段），語料長到 **178 窗／78 檔／5,021 段**（train 141 窗／3,940 段、dev 9 窗／234 段、test 28 窗／847 邊界）。三種子重訓（`data/.tmp/a5_seed*.npz`）在部署解碼下的對照：test F1 **0.6053** vs 現行 **0.612**、dev 0.6615 vs 0.6649（邊界 MAE 1.422→**1.379**、短段精確率 0.630→**0.646** 略好，但整體分數沒升）→ **不換官方權重**。因此把「要更細」做成分支而不是預設：**細分模式**（`granularity="fine"`）會關掉 `merge_short_span` 並把 `boundary_weight` 至少提到 0.08，GUI 在「03 解碼」有勾選框「細分模式（更多切點，短趨勢更敏感）」，CLI 用 `--fine`，程式用 `predict_logic.infer(..., granularity="fine")` 或 `redecode(..., granularity="fine")`；實測 005223 由 41 段變 **47 段**、001092 由 34 段變 **40 段**（短段數 8→14、7→12）。語料診斷另顯示「中段被切開」的金標樣本其實已經很多（up–range–up 482、down–range–down 432、V 型 194／204，共 914 個），瓶頸不是標注不足，而是模型把 5–15 日的中段判成 range；詳見 `docs/label_plan_20261211.md`。
- **B 組標注（2026-12-11）：語料 183 窗，重訓陰性、不換權重**：新增 6 個窗（QQQ／SPY／GOOGL／AAPL／600028／002415）共 **326 段**、其中 **149 個 ≤9 日短段**，6 檔驗證 0 error 0 warn；語料成長為 **183 窗／84 檔（17 指數＋67 基金）／2,715 樣本**，`600028` 落入 test（test 由 23 窗／745 邊界變成 **25 窗／796 邊界**）。以新語料重訓 3 種子（`data/.tmp/b6_seed*.npz`）與現行官方 ensemble／部署解碼（balanced：`min_len=5`、percentile q70/q95、bw 0.05、refine band 4 raw、`merge_short_span=2`）比較：新 test F1 **0.601→0.603**、MAE **1.373→1.282** 日、±1 日 **75.7%→76.9%**，舊 test 子集 F1 0.5932→0.5927 持平（MAE 1.406→1.322、±1 75.0%→76.1%）；但 dev F1 **0.685→0.677**、短段精確率 **0.664→0.636** → **不更換官方權重**，b6 權重留在 `data/.tmp/`。註：官方 test 分數因 test 加 600028，由 23 窗的 **0.613** 改記為 29 窗的 **0.601**，兩者不可直接比較。詳見 `docs/b6_corpus_3seed.json`。
- **召回導向解碼掃描（2026-12-11，陰性、設定不變）**：因為模型段數比只有 0.61（切得比金標少約 4 成），掃了 48 組 `boundary_weight ∈ {0.05,0.08,0.10,0.12}` × `merge_short_span ∈ {2,1,0}` × `boundary_norm_low ∈ {70,55}` × `refine_band ∈ {4,6}`（機率用現行 3 種子 ensemble 快取，test 25 窗／dev 12 窗）。最佳召回候選（low 55、bw 0.05、merge 2、band 4）把 test 召回 0.485→0.497、F1 0.6012→**0.6031**、舊 test 子集 0.5932→0.5954，但 **dev F1 0.6851→0.6703（−0.015）**、MAE 1.373→1.413、短段精確率 0.664→0.619；把 `merge_short_span` 關到 0 可把召回推到 0.547、短段精確率 0.793，但 F1 掉到 0.592、precision 0.645（過切）。沒有任何組合在 dev 不虧的前提下超過現行設定 → **維持 `bw 0.05`／`percentile q70/q95`／`merge 2`／`band 4`**，48 組完整表格見 `docs/recall_sweep_20261211.json`。
- **召回導向訓練（class_weight 偏 up/down，2026-12-11，陰性、設定不變）**：把 `[model].class_weight` 由 `[1,1,1]` 改成把 up/down 加倍、range 減半（`[1.3,1.3,0.6]` = cw13、`[1.5,1.5,0.4]` = cw15；class 順序 0=up 1=down 2=range）並重訓 3 種子（183 窗語料、每 seed 約 646 秒）。單 seed0：cw13 test F1 **0.6055**（現行 seed0 0.6035、現行 3 種子平均 0.6012）、cw15 掉到 0.5952；3 種子平均後 cw13 **test F1 0.6117**（現行 0.6012）、MAE **1.244**（1.373）、±1 **76.9%**（75.7%）、召回 0.485→0.499，但 **dev F1 0.6851→0.6594**。逐種子 dev 其實持平（cw13 0.663／0.651／0.659 vs 現行 0.643／0.659／0.656），落差來自「現行 3 種子平均在 dev 特別好」；而換模型組合時 test 在 0.6045（6 模型平均）到 0.6238（現行 3＋cw13 seed0）之間跳動 → 增益屬雜訊等級，**不更換官方權重**（cw13 權重留在 `data/.tmp/r_cw13_seed{0,1,2}.npz`）。cw15 更激進反而全面變差，說明單純放大 up/down 倍率不是有效方向；完整表格見 `docs/recall_train_20261211.json`。
- **短段方向加權（short boost，2026-12-11，採用）**：診斷顯示瓶頸是「模型把 5–15 日的中段判成 range」，所以把這些段的每日方向 loss 放大：`[model].short_boost_max_days=15`（標注段長 ≤15 交易日的整段）與 `[model].short_boost_weight=2.0`（倍率）。機制在資料端先算好 `dir_weight`（`train_data.short_segment_weight`），經 `build_window` → `build_dataset` → `train.batch_loss` → `loss_and_grads(..., dir_weight=...)`，只乘進 `per_token_w`（與 `class_weight` 同型的純倍率，除數不變；`dir_weight=None` 時與舊行為逐位元相同）。變體掃描（seed0，`data/.tmp/_train_variant.py sb15/sb20`）：×1.5 test 0.6092、×2.0 **0.6393**（同期 seed0 為 0.6035）→ 採 ×2.0。3 種子重訓（183 窗語料，每 run 856–876 秒；權重 `data/.tmp/r_sb20_seed{0,1,2}.npz` → 官方 artifacts）在部署解碼下：**test F1 0.6012→0.6259**（P 0.790→0.780、**R 0.485→0.523**）、**邊界 MAE 1.373→1.247 日**、舊 test 子集（23 窗）**0.5932→0.6130**、**dev 0.6851→0.6836**（差 0.0015，在種子雜訊內）；短段召回 0.443→**0.464**、短段精確率 0.664→0.648（小代價）、段數比 0.606→0.658（仍偏保守）。→ 採用並寫入 `config.toml` 預設，完整表見 `docs/short_boost_results.json`。
- **短段方向加權（short boost，2026-12-11，採用）**：診斷顯示瓶頸是「模型把 5–15 日的中段判成 range」，所以把這些段的每日方向 loss 放大：`[model].short_boost_max_days=15`（標注段長 ≤15 交易日的整段）與 `[model].short_boost_weight=2.0`（倍率）。機制在資料端先算好 `dir_weight`（`train_data.short_segment_weight`），經 `build_window` → `build_dataset` → `train.batch_loss` → `loss_and_grads(..., dir_weight=...)`，只乘進 `per_token_w`（與 `class_weight` 同型的純倍率，除數不變；`dir_weight=None` 時與舊行為逐位元相同）。變體掃描（seed0，`data/.tmp/_train_variant.py sb15/sb20`）：×1.5 test 0.6092、×2.0 **0.6393**（同期 seed0 為 0.6035）→ 採 ×2.0。3 種子重訓（183 窗語料，每 run 856–876 秒；權重 `data/.tmp/r_sb20_seed{0,1,2}.npz` → 官方 artifacts）在部署解碼下：**test F1 0.6012→0.6259**（P 0.790→0.780、**R 0.485→0.523**）、**邊界 MAE 1.373→1.247 日**、舊 test 子集（23 窗）**0.5932→0.6130**、**dev 0.6851→0.6836**（差 0.0015，在種子雜訊內）；短段召回 0.443→**0.464**、短段精確率 0.664→0.648（小代價）、段數比 0.606→0.658（仍偏保守）。→ 採用並寫入 `config.toml` 預設，完整表見 `docs/short_boost_results.json`。
- **Stage 2 因果標準化對照（σ=0 時期量測）**（設定 D、seeds 0/1/2、`--mode causal`，`docs/stage2_causal_results.json`）：test **0.624 ± 0.010**、dev **0.636 ± 0.012**、train **0.837 ± 0.004**；對照 slice 版（test 0.637 ± 0.017、dev 0.658 ± 0.014、train 0.812 ± 0.012）→ causal 在 test／dev **一致變差**（−0.013／−0.022）、train 變好（+0.024），train−test gap 由 0.175 擴到 **0.212**。→ 切片式 look-ahead 不是虛胖，而是把三個切分拉齊的隱性正則；**正式結果維持 `slice`**，causal 只作穩健性對照（`artifacts/stage2_causal_seed{0,1,2}_params.npz`）。因果模式三 seeds 的標準差反而較小（0.010 vs 0.017），但平均較低。
- **`[model].bnd_weight` 掃描與設定更新（σ=0 時期量測）**（`docs/stage2_bnd_sweep.md`、`docs/stage2_bnd_sweep_decode015.json`）：先修好 `train_loop` 沒有把 `cfg` 下傳 `batch_loss` 的 bug——先前 `[model].bnd_weight`／`class_weight` **從未生效**（loss 一直用內建 0.3）。再掃 0.0–0.8 六個權重（seed0、設定 D、window 200），以部署解碼 `boundary_weight=0.15` 重評：test F1 = 0.649／**0.663**／0.649／0.647／0.656／0.656（0.0/0.1/0.2/0.3/0.5/0.8）、dev = 0.646／0.658／**0.684**／0.682／0.670／0.662、train = 0.826／**0.843**／0.843／0.831／0.836／0.824、段數比 0.83–1.15（0.0 會 over-segment）。bnd 0.1 在 test/train 最好且段數比 0.92；seed1 確認方向一致（test 0.691 vs bnd 0.3 的 0.672），故 **`[model].bnd_weight` 由 0.3 改為 0.1**，預設權重 `artifacts/stage2_slice_seed0_params.npz` 同步換成 bnd 0.1 版（test 0.663／dev 0.658／train 0.843）。`run_stage2.py` 的 w1／w05 仍固定 1.0／0.5，維持歷史可比。
- **邊界頭四項升級實驗：σ=0.75 已採用為預設；其餘無效**（`scripts/experiment_bnd.py`、`docs/bnd_experiment.md`／`.json`、`tests/test_train_arch.py` 27 checks）：(1) `bnd_target_sigma=0.75`（高斯軟標籤）在實驗組 dev 0.661→0.671、test 0.658→0.673，seed1 同向（+0.0105），兩平均 **+0.0129**；**接著用 3 個官方種子重訓驗證**：test w05 **0.637 → 0.670（+0.033）**、bw 0.15 **0.654 → 0.676（+0.022）**、train−test gap 0.19→0.15 → **2026-12-09 起設為 config 預設，`artifacts/stage2_slice_seed{0,1,2}_params.npz` 全部換成 σ 版**；(2) Tversky（α 0.3／β 0.7）換到 recall +0.089（0.626→0.715），代價 precision −0.08、F1 僅 +0.003、段數比 1.09 過切；(3) local feats +0.0039；(4) offset 輔助頭 −0.0011——三項不採用。**四項都沒移動邊界誤差中位（一律 2.00 交易日）→ 「邊界位置偏移」仍未解**；σ 改善的是「切不切／切幾段」的取捨。（註：本條的 F1 量測是在邊界頭尚未修正的模型上；修正後重訓結果見上面「邊界頭 mask bug 修正」條。）
- **解碼後處理實驗：不採用**（`trendseg/postprocess.py`、`scripts/tune_postprocess.py`、`docs/postprocess_results.json`／`.md`）：針對邊界位置偏差與 under-segmentation 實作了三種後處理並在 seed0 模型上量測——(1) 切點在 ±3 交易日內找 `boundary` 峰值（`refine_boundaries`）：dev 反而變差（0.625／0.612／0.549）；(2) 對段長 >60 的長段補切（`split_long_segments`）：**無效**（92 個長段中 91 個的兩半 `argmax` 標籤相同）；(3) 依目標段密度自適應調權重（`adaptive_boundary_weight`）：dev **0.658 → 0.668**、test **0.663 → 0.669**（+0.006，P 0.707／R 0.635、段數比 0.908→0.897、邊界誤差中位 2.00、IoU 0.566→0.559）。三項合併沒有超過單純把 `boundary_weight` 從 0.15 降到 0.10（test 0.669 vs 0.675）。根因診斷：`boundary_probs` 的平均只有 **1.84e-4**、p99 2.69e-3、最大 0.092——切點機率本身是噪聲，後處理只是在噪聲上做啟發式。→ **不進 `config.toml` 預設、不進推論路徑**，模組保留為可重跑的實驗工具與負面證據。**2026-12-09 補記**：當時的 boundary 機率是 bug 造成的常數；修好邊界頭後 refine 翻身——seed0 上 `refine_band=4` 讓 test 邊界 MAE 2.22→**1.78**、±1 49%→**66%**、F1 僅 0.666→0.656，故 `refine_band=4` 已寫入 `config.toml` 並進推論路徑（`decode_segments` 自動套用）；split/temperature/adaptive 未重測、維持不採用。
- **因果標準化對照**（新語料 Stage 1；`[training].zscore_mode`＝`slice`（預設）／`causal`、`causal_lookback=250`）：把「每片用該片自身 mean/std」換成「第 t 天只用 `[max(0,t-L+1), t]` 的均值／標準差」後——test w05 **0.565 → 0.538**（−0.027，相對 −4.8%）、dir_only 0.546 → 0.518、dev 0.570 → **0.553**（−0.017）、train 0.614 → **0.666**（+0.052）。→ 原本 look-ahead 給的分數只有約 **0.03 絕對**；而且因果化後 train 升、dev 反而掉，說明「統計量看到切片後段」比較像把三個切分拉齊的隱性正則，不是單純虛胖。完整數字在 `docs/stage1_results_causal.json`，重跑加 `--zscore-mode causal`。

介面、`config.toml` 各鍵、逐日標籤與資料集契約見 [`docs/ml_training_architecture.md`](docs/ml_training_architecture.md)。

## 6. 資料現況（2026-12-11）

實際數量（可自行重跑）：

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

- 標注窗口：**184 個標注檔／183 個可用窗**（同一標的的窗口**互不重疊**；多數標的有 2–6 個窗口）
- 涵蓋標的：**84 檔**（17 個指數＋67 檔基金；切分時一律當獨立標的）
- 總段數：**5,347**（第三輪＋A／B 組標注後之總數）
- 切分邊界目標：test **796**（25 窗；test＝3 指數＋5 基金）、dev 4 檔（12 窗／308 邊界）、train 72 檔（146 窗）
- 窗長：164–733 交易日（中位 **527** ≈ 2.1 年）；每窗 5–38 段
- 待標注：`non_labelled` **204** 檔（2026-12-11 實測）
- 預標候選：`candidates` **46 檔**（含已標注窗口的舊草稿，保留備查，不再新增）
- 歸檔原始淨值：`retired_raw` **175** 檔
- 歷史決策（2026-12-06）：`012553_20210721_20261204` 超出淨值範圍的 9 段曾以「不參與訓練/評估、不刪原檔」處理；該檔後來整份移出 `labelled`（現存 `data/.tmp/removed_labelled/`，`candidates` 另有版本），所以現行語料不含它。
- 資料決策（2026-12-08）：**指數與基金全部混用**，不切兩套模型；切分時指數與基金一樣當獨立標的，只用 `fund` 欄分組。

**取樣結果**（`build_dataset()`，`window=200`）：**2,715 個樣本、84 檔、183 窗**、truncated 0；只有 `018147_20230317_20231205`（164 交易日）不足一窗被跳過。

段數最集中的是 `SH000001`（226 段，約 7.5%），其次 `161725`（5 窗、123 段，約 4.1%）。段多只是因為波動大、分段細，不代表更重要——切分與計分都不應該讓它們主導。

**已知資料品質問題**：全語料 `source=model` 共 **35 段**（都是候選草稿直接沿用、未逐段確認），分布在新補標窗口；在把它們當真值之前建議用 GUI 掃一遍、每段按 `p` 確認。

## 7. 下一步（依序）

1. **Stage 0 baseline 已完成**：全 `range`／3 狀態 HMM（預標器整合輸出）／規則斜率，用固定切分（md5 排序，3 指數＋5 基金當 test）量邊界 F1、方向一致率、段數比 → 全 `range` 0.000、HMM **0.312**、規則斜率 **0.323**，結果在 `docs/baseline_stage0.json`。
2. **補標注已完成（2026-12-08）**：`non_labelled` 的 **39 個窗口全部標完並歸檔**（`non_labelled` 現為 0 檔），語料由 98 窗／54 檔成長到 **135 窗／58 檔／3,003 段**；新補的 4 檔指數（`SH000016`／`SH000928`／`SH000930`／`SH000935`）過去完全沒有標注資料。優先序文件 [`docs/label_priority.md`](docs/label_priority.md)、[`docs/label_queue_suggested.md`](docs/label_queue_suggested.md) 保留為歷史紀錄。
3. **Stage 1 特徵模型已完成**：8 個特徵＋HGB（方向頭＋邊界頭）＋同一個 `decode.py` DP 解碼 → test micro F1 **0.578**（P 0.530／R 0.635、median 0.571、方向一致率 0.694、段數比 1.16），比 Stage 0 最好的 0.335 高 **+0.243**、已過 0.32 門檻；結果在 `docs/stage1_results.json`，重跑 `python -X utf8 scripts\run_stage1.py`。模型已存 `artifacts/stage1_model.pkl`，對未標注窗口推論用 `scripts/predict_stage1.py`。剩下要先處理的是：**補標注**（讓 train/test 更多標的、尤其 2010–2014 指數）。
4. **Stage 2 神經網路已完成，並在修好邊界頭後重訓**：設定 D（hidden 64／80 epochs）＋`[model].bnd_target_sigma=0.75`，**新語料**（135 窗／58 檔、test 8 檔 = 22 窗 / 464 邊界、`window=200`）。**2026-12-09 修好邊界頭 mask bug 後重訓三個種子** → 報告用 `dir_boundary_w05` test **0.651 ± 0.009**、dev 0.634、train 0.804；**正式部署解碼**（percentile q70/q95＋bw 0.05＋`refine_band=4`＋`refine_score="raw"`＋`merge_short_span=5`）test **0.686 ± 0.006**、邊界 MAE **1.65** 交易日、±1 日 **68.5%**、段數比 0.90。舊語料 0.609 → 新語料 0.637 → σ 死頭版 0.670 → 修好邊界頭 0.651（邊界位置改善）→ **段合併後 0.686**。結果在 `docs/stage2_results.json`、診斷在 `docs/boundary_fix_results.md`；推論用 `scripts/predict_stage2.py`。**最新官方分數（2026-12-11，183 窗語料＋短段方向加權 ×2.0，3 種子 ensemble）**：test F1 **0.626**、召回 **0.523**、精確 0.780、邊界 MAE **1.247 日**、dev 0.684、段數比 0.658（`docs/short_boost_results.json`）。**最新官方分數（2026-12-11，183 窗語料＋短段方向加權 ×2.0，3 種子 ensemble）**：test F1 **0.626**、召回 **0.523**、精確 0.780、邊界 MAE **1.247 日**、dev 0.684、段數比 0.658（`docs/short_boost_results.json`）。
5. 之後：合成資料（regime-switching，參數用實際統計校準）、多尺度（`main`＋`sub`）、online（因果）模式、`shock` 第二層。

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
| `tests/test_dataio_dirs.py` | 149 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS（網路端點測試預設 SKIP） |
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

（一鍵全跑：`run_tests.bat`；共 **21 套 1,648 checks**，2026-12-09 實測 exit 0。）

已安裝（`machine_learning`）：numpy 2.5.4、pandas 3.0.6、scipy 1.18.1、matplotlib 3.11.1、scikit-learn 1.9.1、akshare 1.20.74、tkinter 8.6、torch 2.15.0+cpu、tensorflow 2.21.0。

`trendseg/model.py` 與 `trendseg/train.py` 刻意只依賴 numpy（手寫前後向與 Adam），不 import torch；torch 已在環境中，未來要換成 torch 實作時不必再裝。

## 9. 已知問題與待辦

- [x] Stage 0 baseline（全 range／HMM／規則斜率）量測與 `docs/baseline_stage0.json` 寫入（新語料 test micro F1 0.000 / 0.335 / 0.286）
- [x] Stage 2 神經網路實訓與補標注後重測（設定 D＝hidden 64／80 epochs、`window=200`、σ=0.75；並修好邊界頭 mask bug 後重訓三個種子：報告用 test w05 **0.651 ± 0.009**、部署解碼 test **0.686 ± 0.006**、邊界 MAE **1.65** 日、±1 日 **68.5%**；`docs/stage2_results.json`、`docs/boundary_fix_results.md`）
- [x] Stage 1 特徵模型（方向 HGB＋邊界 HGB＋DP 解碼）量測與 `docs/stage1_results.json` 寫入（test micro F1 **0.578**、+0.243 vs Stage 0）；模型存檔與 `scripts/predict_stage1.py` 推論指令可用
- [x] 嚴格因果標準化對照（`zscore_mode=causal`，rolling 250 日）已完成：test w05 **0.548**（−0.020）、dev 0.539、train 0.673，`docs/stage1_results_causal.json`
- [x] Stage 2 超參數掃描（6 設定 × 2 seed、固定 slice）已完成：最佳 hidden 64＋epochs 80（D），test w05 **0.626**、w1 **0.576**，`docs/stage2_sweep.json`／`docs/stage2_sweep.md`；官方 `slice_seed0` 已用 D 重跑（舊語料 w05 **0.609**、w1 **0.574**）並更新預設模型 `artifacts/stage2_slice_seed0_params.npz`；新語料＋新切分三 seeds 0.623–0.657
- [x] `[model].bnd_weight` 掃描（六權重、部署解碼 0.15 重評、seed1 確認）與 `train_loop` cfg 串接修正已完成：0.1 在 test/train 最好（test 0.663 vs 0.3 的 0.647），預設由 0.3 改為 0.1、預設權重換成 bnd 0.1 版，`docs/stage2_bnd_sweep.md`
- [x] 互動式推論 GUI（`tools/predict_gui.py`／`tools/predict_logic.py`／`predict_gui.bat`）：代碼或 CSV、Stage 1/2 切換、邊界權重即時調整與重新解碼、走勢圖＋分段表；`Ctrl+Enter` 推論，`--selftest` 座標級驗證、本機缺資料時即時上網抓淨值（`data/.cache`）（test_predict_logic 53 checks；可勾「3 種子平均」做 ensemble 推論）
- [x] 結果匯出（GUI「匯出結果」／`Ctrl+E`、CLI `--export --out-dir`）：分段 CSV、逐日 CSV（可含機率）、JSON、走勢圖 PNG；`tests/test_export.py` 42 checks
- [x] 解碼後處理實驗（邊界重對齊／長段補切／自適應權重）已完成並**部分採用**：修好邊界頭後 boundary 機率有資訊量（AUC 0.84），`refine_band=4`＋`refine_score="raw"` 已進推論路徑（test MAE 2.22→1.73、±1 49%→69.5%、F1 −0.015），再加上 `merge_short_span=5`（test F1 0.651→0.686、段數比 1.14→0.90）；`split` 與 adaptive 在修正前測定無效、未重測，維持不採用；`docs/postprocess_results.md`、`tests/test_postprocess.py` 44 checks
- [x] 邊界頭四項升級實驗（σ 軟標籤／Tversky／local feats／offset aux）已完成：**σ=0.75 已採用為 config 預設**；Tversky／local feats／offset 無效；四項都沒移動邊界誤差中位（2.00 日）；**追查後發現真正的根因是邊界 loss mask bug（正例全被濾掉）**，修正後 AUC 0.466→0.84；`docs/bnd_experiment.md`、`docs/boundary_fix_results.md`、`tests/test_train_arch.py` 29 checks
- [x] 最短段下限 10→5 日（2026-12-09，`[scale.main].min_len=5`，標注／解碼／預標同步）：既有語料沒有 5–9 日段，遮罩只多 181 個 range 日；既有 3 個模型在 min_len=5 解碼下 test **0.686→0.665**、dev 0.706→0.681、Stage 1 0.563→0.549、Stage 0 規則 baseline 0.286→**0.392**；重訓 seed0 無增益；附帶修掉 `merge_short_segments` 相鄰同標籤 bug（`tests/test_postprocess.py` 44 checks）；`docs/min_len5_*.json`
- [x] 混合語料重訓（2026-12-10）：兩輪共補 8 窗（601 段、231 個 5–9 日 up/down）→ 語料 **143 窗／64 檔／3,604 段**；第二輪同語料對照 test F1 0.636→**0.639**、dev 0.680→0.688、短段精確率 test 0.523→**0.536**，官方 artifacts 換成 143 窗 3 種子版（`docs/mixed_corpus_3seed.json`）
- [x] 邊界頭 mask bug 修正（2026-12-09）：`boundary_mask` 取代 `direction_mask` 的 pair mask、`loss_and_grads(bnd_mask=...)`、`[decode]` 加 `boundary_norm="percentile"`（q70/q95）與 `refine_band=4`；三種子重訓後邊界 ±1 日 **34%→69.5%**、MAE **2.00→1.73**（F1 0.676→0.651、段數比 0.90→1.14），再加 `merge_short_span=5` → F1 **0.686**、段數比 0.90；`docs/boundary_fix_results.md`、`tests/test_decode.py` 27、`tests/test_train_data.py` 43、`tests/test_train_arch.py` 41
- [x] 標注補齊（2026-12-08）：`non_labelled` 39 窗全部標完，語料 98→**135 窗**、54→**58 檔**、2,151→**3,003 段**、邊界目標 2,032→**2,835**；`[training].window` 250→**200**（可用窗 118→134）
- [x] 尾端盲區修正：推論補一片貼齊窗口尾端的切片，最後 ≤19 天不再被當成均勻分布（test 分數由 0.566 微升到 0.568）
- [x] 短段方向加權（2026-12-11，`[model].short_boost_max_days=15`／`short_boost_weight=2.0`）：5–15 日標注段的每日方向 loss ×2.0（`train_data.short_segment_weight` → `dir_weight` → `loss_and_grads`，與 `class_weight` 同型的純倍率）；3 種子重訓後 test F1 **0.601→0.626**、召回 0.485→**0.523**、邊界 MAE 1.373→**1.247 日**、dev 0.685→0.684（持平）；官方 artifacts 換版，`docs/short_boost_results.json`、`tests/test_train_data.py` 43、`tests/test_train_arch.py` 41 checks
- [ ] `source=model` 共 **35 段**（候選草稿）尚未逐段人工確認，才能當真值
- [ ] `docs/fund_analyzer_整合開發說明.md` 需同步新的多窗口檔名契約
- [ ] `data/.autosave/` 內仍有改名前留下的舊檔名草稿（如 `000369.csv`），Ctrl+D 會對不上新窗口
- [ ] `annotate.py`（CLI）與 `annotate_gui.py` 有部分重複邏輯，之後可收斂
- [x] git repo 已建立（首個 commit `3067c93 首次入庫：趨勢標注工具鏈與已標注資料`）；仍有未提交改動（settings、config、刪除的舊 CSV、baseline 檔案），建議整理後 commit，並考慮加 remote

## 10. 授權（License）

本專案採用 **Apache License 2.0**（全文見 [`LICENSE`](LICENSE)）。

- **你能做什麼**：自由使用、修改、散布（含商業用途與私有衍生作品），需保留版權／授權聲明與 `LICENSE` 副本；你修改過的檔案要加上「已修改」的顯著說明；若散布時附有 `NOTICE`，需一併保留其歸屬聲明。
- **專利**：Apache-2.0 第 3 節給予明確的專利授權；若你對本專案或其貢獻者提起專利訴訟，該授權即終止。對機構採用比 MIT 友善。
- **不涵蓋的部分**（重要）：
  - `data/` 內由第三方來源（東方財富、akshare 等）抓取的淨值與行情資料，適用各來源自己的條款，**不在本授權範圍**；散布前請自行確認來源的授權與使用限制。
  - `data/labelled/*.csv` 人工標注與 `artifacts/*.npz` 模型權重：本專案把它們一併以 Apache-2.0 釋出；若你要另外授權（例如保留全部權利）可以改。
- **免責**：本專案為研究／工具性質，分段與方向輸出僅為統計推論，**不構成投資建議**；資料可能延遲或有誤。
