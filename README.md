**繁體中文** · [English](README.en.md)

---

# trends_recogniser

基金淨值走勢的**趨勢分段標注**子專案：把一條淨值曲線切成一段一段的「上漲／下跌／區間波動」，並標出轉折點。產出的是可供機器學習訓練的分段標注資料。

目標不是交易訊號，而是「這一段期間基金在走什麼趨勢」這個客觀描述——目前 `fund_analyzer` 的 z-score 事件偵測只抓得到 1–11 個交易日的急漲急跌，抓不到 1–5 個月等級的趨勢段，兩者是不同尺度的東西。

> 本專案最初由一份 `基金趨勢識別子專案_交接.md` 起頭，該檔案在一次誤刪事故中遺失且無法復原。**這份 README 現在是專案的權威說明**；標注規則的正式契約仍是 `labeling_spec.md`。

## 1. 核心設計決策（先看這段，後面的實作都是它的推論）

| 決策 | 內容 | 為什麼 |
|---|---|---|
| 任務形式 | **逐日密集分類**（temporal segmentation），不是「切一個視窗→判一個標籤」 | 若輸入視窗就是一段、輸出就是該段標籤，那模型只要學會 `sign(NAV_end − NAV_start)`；而且推論時段落的 end 還不知道，這種訓練無法回答「現在這段在走什麼」 |
| 推論模式 | 先做**離線（回顧式）**：看得到整條歷史，Viterbi 全域解碼 | 你要的是「回顧時能正確分段」，不是預測明天 |
| 尺度 | 主段 `main`：`up`/`down` 最短 10 個交易日（10–19 日只提示），`warn_len = 20`；`range` 完全不檢查長度。次段 `sub`：最短 5 日，**尚未啟用** | 機器學習只吃「升」「跌」兩種走勢，所以最短段只約束這兩種；`range` 是沒有方向的殘餘段，1 日也合法 |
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
annotate_gui.py           圖形啟動窗：抓取、抓取並標注、清單、刪除此窗口
annotate_gui_logic.py     啟動窗的純邏輯（清單聯集、狀態、刪除搬移）
annotate.py               舊的命令列問答流程（CLI）
annotate.bat              雙擊入口（= annotate_gui.py）；annotate_gui.bat 同內容
annotate_cli.bat          舊 CLI 入口（= annotate.py）
scripts/
  fetch_nav.py            批次抓取淨值（--start/--end/--refresh/--full）
  fetch_windows.py        依清單批次抓多個窗口
  make_candidates.py      產生預標候選檔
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
tests/                    6 個測試檔，全部可獨立執行
docs/
  fund_analyzer_整合開發說明.md   給 fund_analyzer 開發 agent 的整合規格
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
| error | `too_short` | `up`/`down` 且短於 `min_len`（`main` = 10 日、`sub` = 5 日，`sub` 尚未啟用）；`range` 不檢查 |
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

## 5. 目前進度

### 已完成：標注基礎設施

| 區塊 | 狀態 | 證據 |
|---|---|---|
| 淨值抓取 | ✅ | 累計淨值、本地快取、自動取「該基金真實區間」交集；交集 0 筆時 exit 3 且不寫空檔、不覆蓋舊檔 |
| 多窗口 | ✅ | 一檔可存多個區間；`--list` 一列一窗口；`n/b` 在窗口間切換 |
| 檔名契約 | ✅ | 全面改用 `<代碼>_<起>_<迄>.csv`，`migrate_filenames.py` 已完成一次性改名 |
| 標注 GUI | ✅ | 空白／預標候選／進行中／既有標注四種來源；滑鼠拖曳＋鍵盤；即時驗證；autosave；`.bak` 備份 |
| 存檔流程 | ✅ | `Ctrl+S` 只寫 `in_progress`；`Ctrl+E` 全驗證＋`raw_data_span`／`retire_blockers` 預檢，通過才寫 `labelled` 並歸檔原始淨值 |
| 方向與長度規則 | ✅ | `min_len = 10`／`warn_len = 20` 只套 `up`/`down`；`label_endpoint` 已升為 error |
| 預標器 | ✅ | HMM＋二元分割＋斜率規則三路集成，輸出 `confidence` |
| 文件 | ✅ | `labeling_spec.md`、`docs/fund_analyzer_整合開發說明.md`、本 README 中英雙版 |
| 測試 | ✅ | 6 套全綠，共 848 checks：42 / 136 / 166 / 105 / 327 / 72 |

### 部分完成

| 項目 | 現況 | 缺口 |
|---|---|---|
| 標注資料 | 29 個窗口、508 段、15 檔基金 | 其中 16 段 `source=model`（`012553` 全 12 段、`004877` 2 段、`023313` 2 段）仍未經人工確認，不能算金標 |
| 評估器 | `scripts/_gold_draft.py` 曾算過邊界 F1＝0.17 | 那是拿「依口述重建的草稿」當金標，不是真值；沒有正式的 `trendseg/eval.py` |
| fund_analyzer 整合 | 對方已實作入口（`fa/gui/trend_label.py` 呼叫本專案標注器） | 資料契約已改為多窗口檔名，`docs/` 內規格待同步 |

## 6. 資料現況（2026-12-06）

實際數量（可自行重跑）：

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

- 標注窗口數：**29**
- 總段數：**508**（`human` 21、`human_edited` 471、`model` 16）
- 涵蓋基金數：**15**
- 待標注：`non_labelled` **11** 檔
- 預標候選：`candidates` **9** 檔（不含 `000369`，該檔只有既有標注）
- 歸檔原始淨值：`retired_raw` **19** 個檔（其中 2 個是同名衝突的 `_1` 副本）

各基金標注量（窗口／段數，括號為 `human`＋`human_edited`）：

| 基金 | 窗口 | 段數 | 已確認段 |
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

**已知資料品質問題**：`012553`、`023313` 的 `labelled` 檔仍含 `source=model` 的段，是預標種子直接落在正式目錄，未經人工審核；`004877` 另有 2 段 `model`。在把它們當真值之前，需要用 GUI 掃一遍、每段按 `p` 確認。

## 7. 未開始與下一步

尚未開始（真正的 ML 部分）：

- `trendseg/eval.py`：邊界 F1（±5 交易日）、方向一致率、段數比
- 合成資料生成器（regime-switching，參數用實際統計校準）
- baseline：3 狀態 HMM 與多尺度規則的正式分數
- 訓練資料切窗（`training.window = 250`、`stride = 20`）
- 逐日 3 類模型（1D U-Net ＋ Viterbi／動態規劃解碼）——`torch` 尚未安裝
- 多尺度（`main` + `sub`）、online（因果）模式、`shock` 第二層

建議順序：

1. **補標注（人力）**：優先審核 `012553`、`023313`、`004877` 的 `model` 段，再把 `non_labelled` 的 11 個窗口標完。
2. **評估器（不需要人力）**：`trendseg/eval.py`——邊界偵測在 ±5 交易日容差下的 precision / recall / F1；以金標段落中點取預測標籤算方向一致率；段數比與平均段長差。先用它量「預標器 vs 真值」，決定銀標能不能直接當訓練資料。
3. **合成資料＋baseline**：生成器參數用實際統計校準；HMM／規則 baseline 先建立下限分數。
4. **模型**：1D U-Net 逐日 3 類 ＋ 邊界二分頭 ＋ 動態規劃解碼。留一檔測試（leave-one-fund-out）。

### 驗收標準（暫定）

- 邊界 F1（±5 交易日）≥ 0.6 才算「可用」
- 方向一致率 ≥ 0.8
- 段數與金標差距 ≤ 30%
- 不得只在一個基金上好看：至少 4 檔、跨不同波動特徵

## 8. 環境與測試

必須用 conda env `machine_learning` 的 Python 3.12 執行檔，並把該 env 的 `Library\bin` 插到 `PATH` 最前：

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
| `tests/test_dataio_dirs.py` | 136 | PASS |
| `tests/test_fetch.py` | 166 | ALL PASS（網路端點測試預設 SKIP） |
| `tests/test_annotate.py` | 105 | ALL PASS |
| `tests/test_annotate_gui.py` | 327 | PASS |
| `tests/test_labeler.py` | 72 | ALL PASS |

已安裝（`machine_learning`）：numpy 2.5.4、pandas 3.0.6、scipy 1.18.1、matplotlib 3.11.1、scikit-learn 1.9.1、akshare 1.20.74、tkinter 8.6。
尚未安裝：`torch`（模型階段才需要）。

## 9. 已知問題與待辦

- [ ] `012553`、`023313`、`004877` 的 `source=model` 段需人工逐段確認，才能當真值
- [ ] `trendseg/eval.py` 尚未建立
- [ ] `docs/fund_analyzer_整合開發說明.md` 需同步新的多窗口檔名契約
- [ ] `data/.autosave/` 內仍有改名前留下的舊檔名草稿（如 `000369.csv`），Ctrl+D 會對不上新窗口
- [ ] `annotate.py`（CLI）與 `annotate_gui.py` 有部分重複邏輯，之後可收斂
- [ ] 專案無 git repo；建議至少 `git init` 保護（曾發生整包誤刪且無法復原）
