# fund_analyzer × trends_recogniser 整合開發說明

| 項目 | 內容 |
|---|---|
| 版本 | v2 |
| 更新日期 | **2026-12-06** |
| 委託方 | trends_recogniser（趨勢分段子專案） |
| 執行方 | fund_analyzer 開發者 |
| 硬性限制 | **不得破壞 fund_analyzer 既有功能**；既有呼叫端行為必須完全不變 |

本文件是三項功能的開發規格。第 2、3 節是必做，第 4 節已取消（保留紀錄）。
文中 `檔案:行號` 是前置測繪的座標，**開發前請自行複核**（行號可能因近期改動位移）。

> **v2 變更摘要（2026-12-06）**
> 1. 檔案命名全面改成「**一窗口一檔**」：`<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv`，同一檔基金可同時存在多個窗口。v1 的「一檔一檔名」契約已作廢。
> 2. 標注入口變了：圖形入口 `annotate_gui.py`、命令列入口 `annotate.py`；開啟標注器的子進程多了 `--source auto` 與必填的 `--start`／`--end`。
> 3. 存檔語意變了：`Ctrl+S` 只寫 `data/in_progress/`（**不算完成**）；`Ctrl+E` 才是「完成並關閉」，會先擋驗證，通過才寫 `labelled/` 並歸檔原始淨值。
> 4. 驗證規則變了：最短段長度只約束 `up`／`down`，`range` 不看長度；`label_endpoint`（標籤與端點方向矛盾）已是 **error**。
> 若你手上是 v1 的實作，請照 3.3（檔案定位）與 3.4（子進程呼叫）重做。

---

## 1. 背景與分工

trends_recogniser 需要兩樣東西：**更長的淨值序列**、以及**人工標注的趨勢段**。
fund_analyzer 是淨值與視覺化的擁有者，因此由它提供入口；但標注編輯器的實作**不在 fund_analyzer**（理由見 3.1）。

```
┌──────────────────────┐        ① 全量 NAV CSV         ┌──────────────────────┐
│    fund_analyzer     │ ────────────────────────────▶ │   trends_recogniser  │
│  (淨值抓取 / 分析 /  │                               │  (預標 / 標注 / 訓練)│
│   Plotly 視覺化)     │ ◀──────────────────────────── │                      │
└──────────────────────┘   ② 子進程啟動標注器、回讀驗證結果  └──────────────────────┘
```

**資料契約只有兩份**：

1. fund_analyzer 自己既有的 `<output>/<code>/` 三欄淨值 CSV（`Date,NAV,DailyReturn`，**單位淨值**，只在 fund_analyzer 內部流通；**不屬於本專案契約**，本專案不讀這個路徑、也不認它的檔名）。
2. 趨勢專案的 `data/` 窗口檔（見 3.3，**累計淨值**、檔名帶窗口）。

標注 CSV 由趨勢專案獨佔，fund_analyzer 只寫淨值 CSV。兩邊都不得自行擴充欄位。

### 1.1 本專案對外介面速查（以程式碼為準）

| 項目 | 現況 | 出處 |
|---|---|---|
| 圖形入口（主要用法） | `annotate_gui.py`：一列一窗口的清單，支援「只抓取／抓取並標注／雙擊開標注／刪除此窗口」 | `annotate_gui.py:1-29` |
| 命令列入口 | `annotate.py`：`--list`／`--next`／`--fund CODE`／`--fetch CODE`／`--start`／`--end`／`--refetch`／`--no-launch`／`--force` | `annotate.py:958-1021` |
| 檔名規則 | `<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv`（`raw_filename`／`label_filename`／`candidate_filename`／`in_progress_filename` 共用同一組窗口） | `trendseg/dataio.py:161-178` |
| 目錄 | `[data]` 設定 `raw_dir`／`label_dir`／`candidate_dir` | `config.toml:4-9` |
| 淨值口徑 | **累計淨值**（東財 `Data_ACWorthTrend`），非單位淨值 | `trendseg/fetch.py:4`、`:83`、`:220` |
| 淨值欄位 | `Date,NAV,DailyReturn`，UTF-8 with BOM（`utf-8-sig`），`DailyReturn` 為百分比、首列可空 | `trendseg/fetch.py:20`、`:725-763` |
| 抓取工具 | `scripts/fetch_nav.py`（單／多檔）、`scripts/fetch_windows.py`（一次切多窗口） | `scripts/fetch_nav.py:1-31` |
| 存檔語意 | `Ctrl+S` → `data/in_progress/`；`Ctrl+E` → `data/labelled/` ＋ 原始檔歸檔 `data/retired_raw/` | `tools/labeler.py:2751-2782`、`:2784-2838` |

---

## 2. 功能一：結束日期（必做，fund_analyzer 端）

### 2.1 行為定義

| 情境 | 行為 |
|---|---|
| 結束日期留空 | 與現在完全相同（追蹤到資料最後一天） |
| 結束日期 = 合法日期 | 只保留 `[start_date, end_date]` 區間內的淨值供後續分析與繪圖 |
| 結束日期 < 開始日期 | 在 GUI 顯示錯誤訊息，**不啟動分析** |
| 結束日期 > 資料最後一天 | 允許，自動截到資料最後一天，並在結果頁註記 |
| 區間內無資料 | 明確錯誤「指定區間內無淨值資料」，不得讓下游以空 DataFrame 崩潰 |

日期型別：**全程 `str`，格式 `%Y-%m-%d`**（沿用 `fa/gui/app.py:581 _parse_date` 的既有慣例，不要引入 `datetime.date` 到 GUI 層）。

### 2.2 變更清單

| 檔案 | 位置 | 變更 |
|---|---|---|
| `fa/config/__init__.py` | `:31` `DEFAULT_CONFIG` | 新增 `"end_date": None` |
| `fa/gui/app.py` | `:317-325` | 新增 `self.end_date_var` 與 Label/Entry，放在開始日期同一 grid row 的右側（column 3/4）；提示文字「格式 YYYY-MM-DD，留空 = 到最新資料」 |
| `fa/gui/app.py` | `:524-542` | 解析結束日期（複用 `_parse_date`），加入 `cfg`，並在 `:527` 之後做「end >= start」檢查 |
| `fa/pipeline.py` | `:36` `analyze_fund(...)` | 新增關鍵字參數 `end_date: str | None = None` |
| `fa/pipeline.py` | `:65` | `fetch_nav(..., start_date=start_date, end_date=end_date)` |
| `fa/data/nav.py` | `:101` `fetch_nav(...)` | 新增 `end_date: str | None = None`；在 `:157-168` 的日期過濾加入上界 |
| `tests/` | 新檔 | 見 2.4 |

**不要修改** `fa/viz/charts.py`：`plot_trend` 收到的是已過濾的 DataFrame，Plotly 的 `autorange`（`charts.py:40`）與 rangeslider（`:35`）會自動收斂到新範圍。

### 2.3 最容易弄壞的地方（必讀）

1. **`fetch_nav` 目前把「過濾後」的資料寫回 fund_analyzer 自己的 `<output>/<code>/` 三欄淨值 CSV**（`fa/data/nav.py:170-171`）。
   加入結束日期後，若使用者輸入區間，CSV 會被寫成切片，且 `fa/utils/cache.py:23-30` 的 `_prune_stale_outputs` 永不刪除它 → **截斷檔永久殘留**。
   **本次要求：寫檔行為維持現狀不動**（不擴大既有語義風險），但必須在函式 docstring 與 log 明寫「給定 start/end 時輸出的 CSV 為切片」。
   截斷問題由功能二處理（標注前一律由趨勢專案用全量／明確窗口重抓，見 3.4 步驟 2）。
2. 下游全部吃同一條序列：`fa/analysis/event_review.py:266 load_nav_series`（硬性要求 Date/NAV/DailyReturn 三欄）、`nav_estimator.py:89`、風控與 SMA250。**任何欄位或檔名改動都會靜默失準**。
3. 「忽略緩存」不會刷新 NAV（`fa/pipeline.py:65` 沒傳 `use_cache`），維持現狀，不要順手改。

### 2.4 驗收

- [ ] 不傳 `end_date` 時，`fetch_nav` 回傳值與改動前**逐列相同**（mock `_fetch_nav_direct` 的固定資料，斷言 `df.equals()`）
- [ ] `end_date` 給定時，最後一列日期 <= `end_date`，且不早於區間內的實際最後交易日
- [ ] GUI 層：end < start 顯示錯誤且不提交 worker（測試 `_parse_date` 與驗證函式，不啟動 GUI）
- [ ] 空區間回傳明確錯誤（自訂例外或回傳 None + 訊息），不是 `KeyError` / `IndexError`

---

## 3. 功能二：趨勢標注入口（必做）

### 3.1 架構決策：不要重寫編輯器

fund_analyzer 的走勢圖是 **Plotly 靜態 HTML**（`fa/viz/charts.py:19` → `write_html`），GUI 沒有內嵌互動曲線的能力（唯一先例是 `fa/gui/research_canvas.py:280 draw_curves` 的 Tk Canvas）。在 fund_analyzer 內重建一個帶「拖動邊界 / undo / 即時驗證」的編輯器，需要新增 matplotlib 或大量 Tk Canvas 繪圖程式，**與既有架構衝突、且與趨勢專案的工具重複**。

**因此本功能的內容是「入口 + 工作區 + 子進程呼叫 + 結果回讀」**，編輯器本體使用 trends_recogniser 的 `tools/labeler.py`。

若你仍偏好內建編輯器，附錄 B 有需求規格與成本估計，但**不建議**。

### 3.2 新增設定項（`fa/config/__init__.py`）

```python
DEFAULT_CONFIG = {
    ...
    "trend_label_workspace": r"C:\Users\user\Desktop\Finance\codes\trends_recogniser",
    "trend_label_python":    r"C:\Users\user\anaconda3\envs\machine_learning\python.exe",
}
```

兩者都要支援環境變數覆寫（`FA_TREND_LABEL_WORKSPACE` / `FA_TREND_LABEL_PYTHON`），沿用 `fa/config` 既有慣例。
找不到路徑時**不要崩潰**，顯示一個可讀的設定提示。

> `trend_label_workspace` 只用來當**子進程的 cwd** 與定位 `data/`；**不要 import 趨勢專案的模組**（它需要 Python 3.12 與 conda env 的 BLAS DLL，見 `trendseg/_env.py`）。

### 3.3.0 淨值口徑（重要）

`data/non_labelled/*.csv` 的 `NAV` 欄一律是**累計淨值**（東財 `Data_ACWorthTrend`，`trendseg/fetch.py:4`、`:220`），**不是**單位淨值。原因是單位淨值遇到分紅／拆分會出現假跳空，分段器與模型會把它誤判成暴跌。

`trends_recogniser` 已自帶抓取（`trendseg/fetch.py`、`scripts/fetch_nav.py`、`annotate.py` 的 `[n]`／`--fetch` 分支），所以：

- **fund_analyzer 不需要也**不應該**再把 NAV 檔寫進 `data/non_labelled/`**。口徑與檔名都由趨勢專案負責；兩種口徑混在一起，模型會學到不一致的東西。
- fund_analyzer 自己的 `output/<code>/` 維持單位淨值不動（那是給 event_review／風控／SMA250 用的，改了會動到既有分析）。
- 首列 `DailyReturn` 可能留空（累計淨值沒有前一筆可算，`README.md:80`）。

### 3.3 資料契約（不可變）

**路徑**（相對於 `trend_label_workspace`，由趨勢專案 `config.toml` 的 `[data]` 決定）

```
data/non_labelled/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv   原始淨值（累計；一窗口一檔）
data/in_progress/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv    進行中進度（Ctrl+S 產生，不算完成）
data/candidates/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv     預標候選（8 欄，可重建）
data/labelled/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv       人工確認後的標注（7 欄，本功能回讀）
data/retired_raw/<同檔名>.csv                            Ctrl+E 完成後歸檔的原始淨值（同名衝突加 _1）
```

檔名規則由 `trendseg/dataio.py:161-178` 統一產生（`raw_filename`／`label_filename`／`candidate_filename`／`in_progress_filename` 都是同一個窗口字串）。

**一檔基金可以有多個窗口並存**（例如 `018147` 同時有 2023 與 2024 兩個窗口，`README.md:68`）。所以：

- **不要自己拼檔名**（會漏掉「這一檔有多個窗口、要開哪一個」的判斷）。
- 定位方式：掃 `<workspace>/data/non_labelled/<code>_*.csv`，或直接用 `trendseg.dataio.list_raw_entries()`（`dataio.py:288-296`，回傳每筆的 `fund`／`start`／`end`／`path`）；要「涵蓋某一天的那個窗口」用 `find_entry()`／`find_raw()`（`dataio.py:456-466`）。
- 交給標注器的 `--start`／`--end` 必須是**那個窗口檔的實際首尾交易日**：labeler 的 `--start/--end` 語意是「**選窗口**」而不是「裁切」（`tools/labeler.py:3076-3088`），給錯日期會選到別的窗口。

> **舊命名（已淘汰，僅供辨識舊資料）**：不帶窗口的單檔名（例如 `<code>.csv`）是 v1 的寫法，只可能出現在少數舊資料；讀取端有降級 fallback（`annotate.py:378-387`），**新程式不要依賴**，也不要再產生。

**三個目錄的角色**：`non_labelled` 是輸入（基金的真實來源）、`candidates` 是機器提案（丟了可重建）、`labelled` 是人手裁決結果（唯一有價值的產物）。**fund_analyzer 只准讀、不准寫 `labelled`**——那是人花時間裁決的結果，程式覆寫等於把人的判斷刪掉。同理 `in_progress` 是半成品、`retired_raw` 由標注器的完成流程負責，兩者 fund_analyzer 都不要碰。

候選檔比標注檔多兩欄（`confidence`, `method`），格式由 `scripts/make_candidates.py` 擁有；fund_analyzer 不要產生候選檔。

**編碼**：UTF-8 with BOM（`utf-8-sig`）

**欄位（順序固定）**

```csv
fund,start_date,end_date,label,scale,source,note
000369,2024-04-15,2024-08-30,up,main,human,
000369,2024-08-31,2024-12-31,down,main,human,
```

| 欄位 | 值域 |
|---|---|
| `fund` | 6 位代碼字串（保留前導零） |
| `start_date` / `end_date` | `YYYY-MM-DD`，必須是該基金淨值中存在的交易日 |
| `label` | `up` / `down` / `range` |
| `scale` | `main` / `sub` |
| `source` | `model` / `model_ok` / `human` / `human_edited` / `deleted` |
| `note` | 自由文字，可空 |

**慣例**：段與段首尾相接（無空隙、無重疊）、含頭含尾、`main` 尺度的段必須覆蓋整個窗口。

**驗證規則**（`trendseg/labeling.py` 的 `validate()`，參數來自 `config.toml:11-17`）

| 層級 | code | 條件 |
|---|---|---|
| error | `schema` / `bad_enum` / `bad_date` | 欄位缺漏、列舉值不合法、日期不是該基金交易日 |
| error | `reversed` / `overlap` / `gap` | 起訖顛倒、與前段重疊、與前段之間有空隙（`labeling.py:246-259`） |
| error | `incomplete` | `main` 未覆蓋整個窗口（首段未從第一天開始、末段未到最後一天） |
| error | `too_short` | `up`／`down` 且 `main` < 10 日（`min_len`）；`sub` < 5 日；**`range` 完全不看長度**（`labeling.py:193-207`） |
| error | `label_endpoint` | `up` 但 `NAV_end <= NAV_start`；`down` 但 `NAV_end >= NAV_start`（`labeling.py:223-240`，**已是 error，`Ctrl+E` 會擋下**） |
| warn | `short_advice` | `up`／`down` 長度 10–19 日（`warn_len = 20`，只提示不擋，`labeling.py:208-216`） |
| warn | `range_wide` | `range` 但端點位移 > `range_tol_log`（0.05，`labeling.py:241-244`） |
| warn | `segment_long` / `too_many` / `flip_flop` | 單段 > 全長 50%／> 12 段每年／相鄰同標籤應合併 |

**裁決者**：`scripts/validate_labels.py`。0 error 才算合格。
**fund_analyzer 端不得解析、重寫或「修正」這個 CSV**——欄位由趨勢專案擁有。

### 3.4 流程（6 步）

新增一個 module-level job 函式（**不可寫成捕獲 GUI 物件的閉包**，`fa/gui/worker.py:100 _validate_work` 會拒絕），放在 `fa/gui/app.py:141` 附近或獨立檔案 `fa/gui/trend_label.py`。

| 步驟 | 動作 | 實作 |
|---|---|---|
| 1 | 使用者在分析頁選定基金後點「趨勢標注」 | 按鈕插在 `fa/gui/app.py:378` 前；透過 `WindowRegistry`（`fa/gui/navigation.py:65`）註冊新視窗，註冊點在 `fa/gui/app.py:248-255` 之後 |
| 2 | **確認淨值已存在（只讀，不寫檔）** | 掃 `<workspace>/data/non_labelled/<code>_*.csv`（或 `dataio.list_raw_entries()`），挑出要標的窗口並記下它的實際首尾日。**一個都沒有**就提示「請先在工作區抓該檔淨值」並給出指令（見下）。**不要**由 fund_analyzer 寫入（口徑理由見 3.3.0） |
| 3 | 若該窗口的 `data/candidates/<code>_<s>_<e>.csv` 不存在 → 產生預標 | `subprocess.run([py,"-X","utf8","scripts/make_candidates.py","--funds",code], cwd=workspace, capture_output=True, timeout=300)`；或直接走下方「入口 A」讓 `annotate.py` 自己處理（`annotate.py:403-425`、`:548-550`） |
| 4 | 啟動標注器並等待結束 | 見下方「子進程規格」；同步等待即可（使用者會操作數十秒到數分鐘），期間父視窗顯示「標注中…」並禁用該按鈕。**是否由 fund_analyzer 自己幫使用者抓資料：由 fund_analyzer 端決定**，本專案建議不要（口徑單一化） |
| 5 | 回讀並驗證 | `scripts/validate_labels.py <labelled 檔> --start <s> --end <e>`，把 stdout 原文顯示在結果對話框 |
| 6 | 顯示摘要 | 段數、error/warn 數、耗時；提供「開啟已標注資料夾」按鈕（`os.startfile(<workspace>/data/labelled)`） |

**入口 A（建議）：交給本專案入口，fund_analyzer 只當 UI 殼**

```
<py> -X utf8 annotate.py --fund <code> --start <YYYY-MM-DD> --end <YYYY-MM-DD>
```

它會依序做：驗窗口（`annotate.py:536-545`）→ 缺候選就產候選（`:403-425`）→ 開標注器（`:564`）→ 關窗後 validate（`:566`）→ 印出段數／error／warn（`:569-578`）→ 0 error 才歸檔原始淨值（`dataio.post_label_retire`，`:584-593`）。
exit code：驗證有 error → `2`；找不到基金／產生候選失敗 → `1`；其餘 `0`（`annotate.py:37`）。

**不要加 `--refetch`**：那會先抓網路並覆寫 `data/non_labelled/`（`annotate.py:857-910`）。抓取時機由趨勢專案決定；要更新資料請另外跑 4.1 的 `fetch_nav.py`。

想先看它會下什麼指令、不開 GUI：加 `--no-launch`（只印出命令與窗口，`annotate.py:1003-1007`、`:558-561`）。

**入口 B：直接開標注器（與 `annotate_gui.py` 同一條路）**

```
<py> -X utf8 tools/labeler.py --source auto --fund <code> --start <YYYY-MM-DD> --end <YYYY-MM-DD>
```
關窗後自己跑驗證：
```
<py> -X utf8 scripts/validate_labels.py <workspace>/data/labelled/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv --start <YYYY-MM-DD> --end <YYYY-MM-DD>
```

兩支命令的來源：`annotate_gui.py:264-283`（`labeler_cmd`，含 `--source auto`）與 `annotate_gui.py:286-298`（`validate_cmd`）。

> **注意**：`annotate.py` 內建的標注器命令**沒有** `--source auto`（`annotate.py:347-353`），只有圖形入口有。`--source auto` 的語意是「載入優先序 labelled → in_progress → candidates → 空白均分」（`tools/labeler.py:3106-3110`），也就是「上次 Ctrl+S 的進度會自動接續」。**建議一律加上**，否則重開時不會接回進行中的進度。

**子進程規格**

| 項目 | 值 |
|---|---|
| 直譯器 | `cfg["trend_label_python"]` |
| 工作目錄 | `cfg["trend_label_workspace"]`（路徑一律相對 workspace 傳，不要傳絕對路徑給 `--fund`／`--start`／`--end`） |
| 環境 | 繼承父進程；不要注入 `FA_*` 以外的變數 |
| 參數 | 標注器至少 `--source auto --fund <code> --start <s> --end <e>`；驗證器 `<labelled 檔> --start <s> --end <e>` |
| 逾時 | 產生候選 300 秒；標注器不設逾時（人工操作） |
| 回傳碼 | 0 = 成功；`annotate.py` 另有 2 = 驗證有 error（`annotate.py:37`）。非 0 → 顯示 `stderr` 末 20 行，並保留完整輸出到 log |

### 3.5 存檔與完成語意（**最容易寫錯的一段**）

| 動作 | 行為 | 出處 |
|---|---|---|
| `Ctrl+S` | **只寫** `data/in_progress/<code>_<s>_<e>.csv`，可反覆覆蓋。**不寫 `labelled`、不動原始淨值**。空白畫布不存。因此「存過檔」≠「已完成」 | `tools/labeler.py:2751-2782` |
| `Ctrl+E` | 「完成並關閉」，**順序固定**：① 用該窗口的交易日重算驗證 ② 有任何 error → 彈窗逐條列出並留在視窗，**不寫 labelled、不歸檔、不關窗** ③ 再用 `dataio.retire_blockers()` 預檢（段數 ≥ 2、首段起日＝原始資料首日、末段迄日＝原始資料末日）→ 不通過同樣擋下並列原因 ④ 通過才寫 `data/labelled/`、把原始淨值歸檔到 `data/retired_raw/`、清掉 `in_progress` 與 `.autosave` 草稿、關窗 | `tools/labeler.py:2784-2838`、`:681-715`（`commit_window`）、`trendseg/dataio.py:563-626`、`:641-682` |
| 歸檔規則 | 只在「驗證 0 error 且標注檔存在」時搬檔；有 error 一律保留原始淨值以便重標。已歸檔過的窗口不重複搬。同名衝突加 `_1`、`_2` | `trendseg/dataio.py:685-718`、`:629-639` |
| 因此 | fund_analyzer **不要**自己在關窗後「搬檔／刪檔／寫 labelled」。檔案的落地與歸檔都由標注器的 `Ctrl+E` 負責；fund_analyzer 只負責呼叫與讀結果 | 同上 |

### 3.6 錯誤處理

| 情況 | 期望行為 |
|---|---|
| workspace 或 python 路徑不存在 | 對話框提示 + 指向設定項；不拋 traceback |
| 找不到 `data/non_labelled/<code>_*.csv` | 「查無淨值，請先在工作區抓取」，並附 4.1 的指令；**不要**由 fund_analyzer 寫入 |
| 該檔有多個窗口 | 讓使用者選（或明確指定日期），不要自己挑一個；挑錯窗口等於標錯資料 |
| 候選產生失敗 | 顯示 stderr，並詢問「是否在無候選的情況下開啟標注器？」（可以，標注器支援空白） |
| 標注器非 0 退出 | 顯示 stderr 末段；**不要**刪除使用者已 `Ctrl+S` 的進行中檔（`in_progress`） |
| 驗證有 error | 顯示明細，**不要**自動修改 CSV，也不要把 `in_progress` 當成完成品 |
| 使用者只按了 `Ctrl+S` 就關窗 | 這是正常情況：結果是「進行中」。回讀時請以 `data/labelled/` 是否存在判斷是否完成（狀態語意見 `annotate.py:29-33`） |

### 3.7 驗收

- [ ] 對 000369 點「趨勢標注」→ 定位到既有窗口 → （若缺）自動產生 candidates → 開啟標注器 → `Ctrl+E` 關閉後顯示驗證結果
- [ ] `Ctrl+S` 後檢查：`data/in_progress/` 多了檔、`data/labelled/` 沒變、原始淨值還在
- [ ] `Ctrl+E` 在有 error 的情境下（例如把一段 `up` 但淨值下跌）被擋下，`stderr`／對話框列出 `label_endpoint`
- [ ] 沒有 matplotlib 的環境（fund_analyzer 自己的 Python 3.10）仍能正常啟動，子進程使用 `trend_label_python`
- [ ] 設定項缺失時顯示可讀錯誤，不崩潰
- [ ] 測試以 `unittest.mock` 替換 `subprocess.run`，不實際開視窗

---

## 4. 功能三：批量淨值匯出（取消）

> **2026-12-04 取消，2026-12-06 再確認。** 趨勢專案已自帶抓取，且口徑是累計淨值；由 fund_analyzer 匯出單位淨值會造成口徑混用（見 3.3.0）。**請不要再實作 `batch-nav` 子命令，也不要寫入 `data/non_labelled/`。**

原本的 v1 規格（`fund_analyzer.py batch-nav --codes … --workspace-out …`，輸出三欄 CSV 到 `output/` 與工作區）已作廢，不再保留細節；需要時查 git 歷史。

### 4.1 要擴充基金池時的正確做法（在本專案執行，不是 fund_analyzer）

`scripts/fetch_nav.py`（單一／多檔，`scripts/fetch_nav.py:247-266`）：

```
python -X utf8 scripts/fetch_nav.py 000369 --start 2024-01-01 --end 2026-12-04
python -X utf8 scripts/fetch_nav.py --funds 000369 016452 --force --refresh
python -X utf8 scripts/fetch_nav.py --from-file funds.txt --match-existing-window
python -X utf8 scripts/fetch_nav.py 018147 --full
```

| 參數 | 作用 |
|---|---|
| `--start` / `--end` | 請求區間；寫檔名用**實際寫入區間**，不是使用者輸入的字串（`fetch_nav.py:11-13`） |
| `--funds` / `--from-file` | 多檔批次 |
| `--force` | 同窗口檔已存在仍覆寫（預設略過） |
| `--refresh` | 無視 `data/.cache` 快取重抓 |
| `--full` | 忽略 `--start/--end`，寫全歷史窗口 |
| `--match-existing-window` | 用該檔現有窗口的首尾日重抓（口徑轉換時窗口不變） |
| `--source` | `auto`（預設）／`js`／`ak` |

`--source`／`--refresh`／`--full` 三者本專案都支援；有沒有需要更多批次能力，**由 fund_analyzer 端決定是否另開需求**，但檔案落地一律走本專案這支。

另外 `scripts/fetch_windows.py` 可一次把一檔切成多個窗口（一次產生多個 `<code>_<s>_<e>.csv`），適合補齊長歷史。

exit code：任何一檔真失敗 → 1；請求區間不足 2 筆（因此沒寫檔）→ 3；全部成功（含略過）→ 0（`fetch_nav.py:28-30`）。

---

## 5. 風險清單

| # | 風險 | 對策 |
|---|---|---|
| 1 | `fetch_nav` 把切片寫回 fund_analyzer 自己 `output/<code>/` 的淨值 CSV，截斷檔永久殘留（`fa/utils/cache.py:23-30`） | 寫檔行為不動；docstring／log 明寫「為切片」；趨勢專案端一律用明確窗口重抓（3.4 步驟 2） |
| 2 | 下游（event_review、SMA250、風控）依賴 CSV 三欄且靜默失準 | 不改欄名、不改檔名、不改編碼 |
| 3 | worker 拒絕捕獲 GUI 的閉包（`fa/gui/worker.py:100`） | job 寫成 module-level 函式 |
| 4 | CONTRIBUTING.md 要求：新檔需 AGPL licence header、使用者字串用繁體中文、新行為必須加測試 | 三項都要做 |
| 5 | fund_analyzer 是 Python 3.10 專案，但標注器需要 3.12 | 用 `trend_label_python` 指定直譯器，不要 import 趨勢專案的模組 |
| 6 | 使用者可能同時開著標注器並改動 CSV | 標注器有 autosave 與 `in_progress`；fund_analyzer 端只讀不寫 |
| 7 | **一檔多窗口**：自己拼固定單檔名或假設「一檔一檔」會開錯窗口或找不到檔 | 用 `list_raw_entries()`／`find_entry()` 定位，`--start/--end` 傳該窗口實際首尾日 |
| 8 | 把 `in_progress`（`Ctrl+S` 的產物）當成已完成標注 | 完成與否只看 `data/labelled/` 是否存在；狀態語意見 `annotate.py:29-33` |
| 9 | 在 fund_analyzer 端「順手」搬檔／刪檔／歸檔 | 歸檔由標注器 `Ctrl+E` 負責（`dataio.post_label_retire`）；外部只讀 |

---

## 6. 測試要求

遵循 `CONTRIBUTING.md:45`（新行為必須加測試、不得弱化既有斷言）。至少：

| 測試 | 內容 |
|---|---|
| `tests/test_nav_end_date.py` | 不傳 `end_date` 的迴歸（`df.equals` 對照）；給定 `end_date` 的上界正確；空區間錯誤 |
| `tests/test_gui_date_parsing.py` | `end < start` 被拒；四種日期格式都能解析 |
| `tests/test_trend_label.py` | mock `subprocess.run`：窗口定位正確（單窗口／多窗口各一）；候選不存在時會呼叫 `make_candidates`；標注器命令含 `--source auto --start --end`；驗證命令的檔名帶窗口；非 0 回傳碼（含 `annotate.py` 的 2）的錯誤路徑 |
| `tests/test_trend_label_state.py` | `in_progress` 存在但 `labelled` 不存在 → 回報「進行中」而非「已完成」 |

指令：`python -m pytest -q`（`pytest.ini:3`）。

---

## 7. 交付清單

- [ ] 功能一：結束日期（含 GUI、cfg、pipeline、fetch_nav、測試）
- [ ] 功能二：趨勢標注入口（含設定項、窗口定位、子進程呼叫、驗證回讀、測試）
- [ ] ~~功能三：批量淨值匯出 CLI~~ **已取消**，不要實作
- [ ] 更新 `docs/` 內的功能文件與 `CHANGELOG`
- [ ] 回報時附上：修改檔案清單、測試輸出、**任何你認為需要 trends_recogniser 配合修改的地方**

---

## 附錄 A：標注器的互動規格（供參考，實作在 trends_recogniser）

若未來要在 fund_analyzer 內重建，必須達到以下水準才算等價（完整清單見 `README.md:126-155`，程式內按 `F1` 可查）：

| 分類 | 按鍵 | 功能 |
|---|---|---|
| 選段 | `↑` / `↓`、`Ctrl+←` / `Ctrl+→` | 上一個 / 下一個段落 |
| 選段 | 滑鼠點圖面 | 游標移到最近交易日並選取該段 |
| 游標 | `←` / `→` | 游標前後移一個交易日（決定切分落點） |
| 邊界 | `[` / `]`、`Shift+[` / `Shift+]`、拖曳虛線 | 移段首 / 段尾 / 直接拖段界 |
| 標籤 | `1` / `2` / `3` | 改成 `up` / `down` / `range` |
| 分段 | `s`（或雙擊）/ 拖曳框選 / `m` / `x` | 切分 / 框選建新段 / 與下一段合併 / 刪除並自動接起 |
| 接受 | `p` / `a` | 接受選中段 / 全部接受（`source` → `model_ok`） |
| 復原 | `u` 或 `Ctrl+Z` | 復原（最多 50 步） |
| 檔案 | `Ctrl+S` | **儲存進度**到 `data/in_progress/`（不算完成） |
| 檔案 | `Ctrl+E` | **完成並關閉**：驗證通過才寫 `labelled`、歸檔原始淨值 |
| 檔案 | `Ctrl+D` / `Ctrl+Q` | 載回 `.autosave` 草稿 / 離開 |
| 檔案 | `n` / `b` / `L` | 下一個 / 上一個窗口 / 載入本窗口既有標注 |
| 檢視 | `Ctrl+0` / `F11` / `F1` / 滾輪 | 回全歷史 / 全螢幕 / 說明 / 以游標日縮放 |

- 雙圖：整段歷史（log 尺度）＋ 選中段 ±30 日放大圖（`--zoom-pad`）
- 任何編輯後自動維持「首尾相接、無空隙、無重疊」
- 首段的 `start` 與末段的 `end` 不可移動
- 即時驗證（error 紅、warn 橘）
- 自動草稿（`data/.autosave/`，預設每 30 秒，`--autosave-seconds`）
- `source` 追蹤：改過 → `human_edited`；新增 → `human`；接受 → `model_ok`

## 附錄 B：內建編輯器的成本（不建議）

| 方案 | 可行性 | 成本 |
|---|---|---|
| Tk Canvas 自繪（沿用 `fa/gui/research_canvas.py`） | 可行，無新依賴 | 3–5 人日；需自行處理座標軸、縮放、色塊、undo |
| Plotly HTML + JS 回呼 | 需本地 HTTP 服務回傳編輯結果，與 `write_html` 靜態模式衝突 | 5+ 人日 |
| 新增 matplotlib 嵌 Tk | 可行但**違反既有架構**（專案刻意用 Plotly） | 2 人日 + 依賴污染 |

三者都與 `trends_recogniser/tools/labeler.py` 功能重複，且需要同步維護同一份 CSV 契約與同一套「一窗口一檔」命名規則。
