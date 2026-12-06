# 標注規格 v2（趨勢分段）

**版本：v2　日期：2026-12-06**

本文件是**人與程式之間的契約**。任何標注工具、預標器、資料載入器、驗證腳本都必須遵守本規格。
程式的唯一實作來源是 `trendseg/labeling.py`（schema 與 `validate()`）、`trendseg/dataio.py`（檔名、
目錄、歸檔）、`tools/labeler_logic.py`（編輯與本視窗驗證）、`tools/labeler.py`（存檔／完成流程）、
`config.toml`（所有門檻值）。本文件與程式碼衝突時，**以程式碼為準並回頭修本文件**。

改版記錄見 §10。

---

## 0. 目的

為「淨值趨勢分段」模型提供標注資料。模型輸入為淨值序列，輸出為**逐日**的三類別
（`up` 漲勢 / `down` 跌勢 / `range` 區間波動），段邊界由模型的輸出推導，**不是模型的輸入**。

因此標注的產物是「段」的清單；訓練前再由 `labeling.to_daily()` 展開成逐日標籤
（只展開指定 `scale`；未被任何段覆蓋的交易日為 `pd.NA`）。

## 1. 標的與尺度

一檔基金**一個窗口**（一個原始淨值檔，見 §3）內的走勢，切成互不重疊、首尾相接的**段**，
每段帶一個標籤。

| scale | 名稱 | `min_len`（硬下限） | `warn_len`（建議長度） | 用途 |
|---|---|---|---|---|
| `main` | 主段（月尺度） | `10` 個交易日 | `20` 個交易日 | 目前唯一啟用的尺度 |
| `sub` | 次段（週尺度） | `5` 個交易日 | `20` 個交易日 | 尚未啟用；在主段內部再切 |

值來自 `config.toml` 的 `[scale.main]` / `[scale.sub]`（`min_len`、`warn_len`）。

規則：

- 長度規則**只套 `up` / `down`**。`range` 是沒有方向的殘餘段，**完全不檢查長度**，1 日也合法。
- `span < min_len` → **error `too_short`**；`min_len <= span < warn_len` → **warn `short_advice`**
  （`elif` 結構：`span == warn_len` 不再提示）。
- `warn_len` 只是提示，不擋存檔。
- **標注器（GUI）例外**：短窗口會把本視窗的 `main` 下限放寬為
  `min_len_eff = min(配置值, max(5, n // 12))`（`labeler_logic.effective_min_len()`，`n` ＝本視窗交易日數；
  下限保底 5、除數 12）。只有在**真的放寬**（`min_len_eff < 配置值`）時，`too_short` 才被降級成
  warn 並附註「（本窗口下限 N 日，僅提示）」（`validate_window()`）。`warn_len` 不隨窗口調整。
  `scripts/validate_labels.py` 沒有這個放寬，所以長窗口的標注在兩邊判定一致。
- 主段必須覆蓋**整個視窗**（視窗＝該檔淨值在此窗口內實際存在的第一個到最後一個交易日）。

## 2. 三個慣例（每次標注都適用，不要逐檔重新定義）

1. **無空隙鋪滿**：`next.start_date` = `prev.end_date` 之後的**第一個交易日**
   （`labeling.next_trading_day()`，嚴格晚於 `prev.end_date`）。不留空、不重疊。
2. **含頭含尾**：`start_date` 與 `end_date` 都必須是該檔淨值資料中**實際存在的交易日**。
3. **轉折點定義**：轉折點 = **後一段的 `start_date`**。
   所以「前段最後一天」與「後段第一天」只是同一個切點的兩種描述，資料上不需要區分。

`range` 的建議判定以端點位移為準：`|log(NAV_end / NAV_start)| <= range_tol_log`（`config.toml`
`[labeling].range_tol_log = 0.05`）。**人為判斷優先**：程式只在端點位移與標籤矛盾時發出警告，
不阻止存檔（`range` 矛盾 → warn `range_wide`；`up`/`down` 方向相反 → error `label_endpoint`，見 §4）。

編輯器（`labeler_logic.normalize()`）在每次編輯後把段清單修成「鋪滿、不重疊、首尾釘死」的形狀；
`check_tiling()` 是同一不變式的獨立檢查（GUI 自檢與測試用）。

## 3. 檔案契約

### 3.1 一個窗口一個檔

檔名一律是：

```
<代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv
```

- `<代碼>`：純數字（`dataio._WINDOW_STEM` 為 `^(?P<fund>\d+)_(?P<start>\d{8})_(?P<end>\d{8})$`）；
  現有資料皆為 6 位，但格式只要求「數字」。
- 兩個日期是**請求區間**，不保證是交易日（例：`161725_20240901_20261204.csv` 的第一筆淨值是
  2024-09-02）。「窗口實際首尾」只能由資料內容決定（`dataio.raw_data_span()`）。
- 同一檔基金可同時有多個窗口，各自獨立成檔、獨立標注、互不覆蓋。

`raw_filename()` / `label_filename()` / `candidate_filename()` / `in_progress_filename()`
四個函式產生**完全相同**的檔名，差別只在目錄。

### 3.2 目錄與用途

| 目錄 | 內容 | 是否為真實來源 |
|---|---|---|
| `data/non_labelled/` | 待標注的原始累計淨值（`Date,NAV,DailyReturn`） | 是（輸入） |
| `data/labelled/` | 人手完成、經 `Ctrl+E` 落地的 7 欄標注 | **是**（唯一已完成來源） |
| `data/candidates/` | 機器預標候選（可隨時重建） | 否 |
| `data/in_progress/` | `Ctrl+S` 存的進行中標注（半成品，可反覆覆蓋） | 否 |
| `data/retired_raw/` | 完成後歸檔（搬移，非刪除）的原始淨值 | 否（歷史備份） |
| `data/.autosave/` | 自動草稿（`Ctrl+D` 載回），檔名同窗口 | 否 |
| `data/.tmp/` | 一次性工具／刪除操作的備份區 | 否 |
| `data/.cache/` | 全歷史淨值快取 `<代碼>_cumulative.csv` | 否（備援） |

- 目錄可由 `config.toml` `[data]` 覆寫：`raw_dir`、`label_dir`、`candidate_dir` 為現有鍵；
  `in_progress_dir`、`retired_dir` 由 `dataio.get_in_progress_dir()` / `get_retired_dir()` 讀取，
  未設定時預設 `data/in_progress`、`data/retired_raw`。相對路徑一律以專案根目錄解析。
- `data/in_progress/` **只認窗口命名**；不合命名的檔會被清單略過（不報錯）。
- `data/retired_raw/` 撞名時檔名加流水號 `<代碼>_<起>_<迄>_1.csv`、`_2`…（`_unique_retired_path()`），
  不覆蓋既有歸檔。
- `data/labelled/` 覆寫既有檔前，舊內容會先複製成 `<檔名>.csv.bak`（`commit_window()`）。
- `data/.tmp/` 目前子目錄：`backup_raw/`（抓取覆寫前備份）、`rename_backup/`（改名備份）、
  `deleted_raw/`、`deleted_candidate/`、`deleted_in_progress/`（入口 `annotate_gui.py` 的「刪除此窗口」
  會把檔案搬來這裡，原始淨值與 `labelled` 不動）、`deleted_labelled/`（人工清理腳本用）。
- **舊命名仍可讀**：`<代碼>.csv`、`<代碼>_daily_nav.csv`（`fund_code_from_name()`／`list_raw_entries()`
  由內容取首尾日，視為一個窗口）。標注／候選的查詢也保留 `<目錄>/<代碼>.csv` 的退回路徑
  （`label_path()`／`candidate_path()`）。**新資料一律用窗口命名**。

### 3.3 標注 CSV schema（唯一格式）

`labeling.COLUMNS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]`

```csv
fund,start_date,end_date,label,scale,source,note
000369,2024-04-15,2024-08-30,up,main,human,
000369,2024-08-31,2024-12-31,down,main,human,
```

| 欄位 | 必填 | 值 |
|---|---|---|
| `fund` | 是 | 純數字基金代碼（現有皆 6 位），如 `000369` |
| `start_date` | 是 | `YYYY-MM-DD`，必須是該基金淨值中存在的交易日 |
| `end_date` | 是 | 同上，且 `>= start_date` |
| `label` | 是 | `up` / `down` / `range`（`labeling.LABELS`） |
| `scale` | 是 | `main` / `sub`（`labeling.SCALES`） |
| `source` | 是 | `model` / `model_ok` / `human` / `human_edited` / `deleted`（`labeling.SOURCES`）；空字串視為未填，載入時當成 `model` |
| `note` | 否 | 異常說明，例如「段內 9/1-9/3 反彈」 |

- 檔案編碼 UTF-8 **with BOM**（`save_labels()` 用 `utf-8-sig`）。
- `load_labels()` 只要求前 5 欄（`fund`、`start_date`、`end_date`、`label`、`scale`）存在；
  缺 `source` / `note` 會補空字串。**缺前 5 欄任一欄直接拋 `ValueError`**（檔案層級失敗，
  不是 `Issue`）。
- 讀入後依 `(start_date, end_date)` 排序、索引重置。

### 3.4 `source` 值域與語意

| 值 | 意義 |
|---|---|
| `model` | 預標器產生，**尚未**經人確認 |
| `model_ok` | 預標器產生，人逐段確認無誤（GUI 按 `p`/`a` 接受） |
| `human` | 人從無到有新增（含空白畫布存檔：記憶體中的 `blank` 一律轉成 `human`，`blank` 不是合法存檔值） |
| `human_edited` | 人改過該段邊界或標籤（`touched()` 一律回 `human_edited`，即使原本是 `model_ok`） |
| `deleted` | 預標墓碑：記錄「這裡原本有一段候選但被否決」。**不是真段**，GUI 載入時直接跳過（`from_frame()`） |

`source` 是**最有價值的一欄**：它記錄預標器在哪些地方判斷錯，用於主動學習取樣與評估預標器品質。
不要省略。驗證時 `source` 只在**非空**且不在值域內才算 `bad_enum`。

### 3.5 候選檔額外欄位

`data/candidates/*.csv` 允許（且 `make_candidates.py` 會寫）額外兩欄：

`CANDIDATE_COLUMNS = COLUMNS + ["confidence", "method"]`

| 欄位 | 值 |
|---|---|
| `confidence` | 0–1 |
| `method` | 產生該候選的預標器名稱 |

`load_labels()` 只保留 7 欄，所以候選載入標注器時 9→7 自動完成；缺 `source` 的列載入後視為
`model`（`from_frame(default_source=MODEL)`）。

## 4. 驗證規則

`labeling.validate(df, nav_index, cfg, nav=None)` 回傳 `Issue(level, code, msg, row)` 清單；
`Issue.__str__` 格式為 `[level] code: msg (row N)`（`row` 為 0-based DataFrame 列序）。
`level` 只有 `"error"` 與 `"warn"`。

兩個參數的來源決定檢查範圍：

- `nav_index`：判定「該基金交易日」「覆蓋範圍」「段長」。GUI 傳入**本視窗**索引，`validate_labels.py`
  依 `--start/--end` 裁切後傳入，兩者都以傳進來的索引為準。
- `nav`：只有提供時才做端點方向檢查（`label_endpoint` / `range_wide`）。

`config.toml` 的 `[labeling].boundary_tolerance_days`、`ignore_band_days` 供評估／訓練用，
`validate()` **不讀**；`validate()` 只讀 `range_tol_log` 與 `max_segments_per_year`。

### 4.1 error（必須修，不可完成）

| code | 條件 | 訊息格式（程式實際輸出） |
|---|---|---|
| `empty` | 標注表 0 列（提早 return，不再做其他檢查） | `沒有任何標注列` |
| `bad_enum` | `label` 不在 `LABELS` | `label='x' 不合法` |
| `bad_enum` | `scale` 不在 `SCALES` | `scale='x' 不合法` |
| `bad_enum` | `source` 非空且不在 `SOURCES` | `source='x' 不合法` |
| `bad_date` | 日期無法解析（該列後續檢查略過） | `日期無法解析` |
| `bad_date` | 端點不是該基金的交易日（每個端點各一條） | `start_date=YYYY-MM-DD 不是該基金的交易日`（`end_date` 同理） |
| `reversed` | `start_date > end_date`（該列後續檢查略過） | `A > B` |
| `overlap` | 同 `scale` 中，`cur.start_date < next_trading_day(prev.end_date)` | `<scale>: A 與前段（結束 B）重疊` |
| `gap` | 同 `scale` 中，`cur.start_date > next_trading_day(prev.end_date)`（訊息附應接日期） | `<scale>: B 與 A 之間有缺口（應接 C）` |
| `incomplete` | **只檢查 `main`**：首段 `start_date` ≠ 索引第一天 | `main 未從 X 開始（實際 Y）` |
| `incomplete` | **只檢查 `main`**：末段 `end_date` ≠ 索引最後一天 | `main 未到 X 結束（實際 Y）` |
| `too_short` | `up`/`down` 且 `span < min_len`（`range` 永不檢查；`span == 0` 不檢查） | `A~B 僅 N 日（< M）` |
| `label_endpoint` | 有 `nav` 時：`up` 但 `log(NAV_end/NAV_start) <= 0`（即 `NAV_end <= NAV_start`） | `標 up 但結束淨值低於起始（位移 -0.0123）` |
| `label_endpoint` | 有 `nav` 時：`down` 但位移 `>= 0`（即 `NAV_end >= NAV_start`） | `標 down 但結束淨值高於起始（位移 +0.0123）` |

補充：

- `sub` **沒有** `incomplete` 檢查：次段只要求在自己的尺度內無空隙（`overlap`/`gap`），不要求
  覆蓋其父段；`sub` 的 `segment_long` / `too_many` 也不檢查（統計警告只算 `main`）。
- 段長 `span` 的定義：索引中 `start <= d <= end` 的交易日數（`_span()`；`start > end` 時為 0）。
- `too_short` 在 GUI 短窗口可能被降級成 warn（見 §1）。

### 4.2 warn（提示，可存檔／可完成）

| code | 條件 | 訊息格式 |
|---|---|---|
| `short_advice` | `up`/`down` 且 `min_len <= span < warn_len` | `A~B 僅 N 日（建議 ≥ M）` |
| `range_wide` | 有 `nav` 時：`range` 且 `|log(NAV_end/NAV_start)| > range_tol_log` | `標 range 但位移 +0.1042 > 0.05` |
| `segment_long` | `main` 單段 `span > 0.5 * 交易日總數`（每段一條） | `單段 N/M 日超過一半` |
| `too_many` | `main` 段數 / 年 > `max_segments_per_year`（年數 ＝ 交易日數 / 250） | `N 段 / Y 年 超過 K 段/年` |
| `flip_flop` | 同 `scale` 中相鄰兩段 `label` 相同（`main`、`sub` 都檢查） | `與前段同為 up，應考慮合併` |

### 4.3 完成前的額外閘門（不是 `Issue`）

`Ctrl+E`／`dataio.retire_blockers()` 在寫檔前檢查「原始檔能不能退休」，回傳訊息字串清單
（空清單＝可以）：

| 阻擋訊息 | 條件 |
|---|---|
| `找不到標注檔 labelled/<檔名>` | 沒傳入即將寫入的段，且 `data/labelled/` 沒有該窗口檔 |
| `標注只有 N 段（至少需 2 段）` | 段數 < 2 |
| `首段起日 X 晚於原始資料首日 Y（標注沒覆蓋整個窗口）` | 首段起日晚於 `raw_data_span()` 的實際首日 |
| `末段迄日 X 早於原始資料末日 Y（標注沒覆蓋整個窗口）` | 末段迄日早於實際末日 |
| `找到的原始檔 <檔名> 不是這個窗口` | 命中的原始檔既不叫該窗口名、首尾也不符 |

另外兩種情況**不算**阻擋（回空清單）：該窗口本來就沒有原始檔；該窗口已歸檔過
（`data/retired_raw/` 有精確檔）。

## 5. 標注流程

### 5.1 窗口

- 窗口＝`start`/`end` 指定的區間；實際索引＝淨值在此區間內的第一個到最後一個交易日
  （`trendseg/window.py` 的 `clip_index()` / `window_bounds()`，端點都含當日，不補值）。
- 未指定起點時的預設建議起點是 `DEFAULT_START = "2024-01-01"`
  （`suggest_window()` ＝ `max(該檔首日, DEFAULT_START) .. 該檔末日`）。
- 檔名上的日期是請求區間；`incomplete`／`segment_long` 一律以「視窗內實際交易日索引」為準。

### 5.2 開檔種子來源

`--source` 可選 `auto`（預設）/ `blank` / `labelled` / `progress` / `candidates`。
`auto` 的優先序固定為：**`labelled` → `in_progress` → `candidates` → 空白**
（`auto_source()`）。`progress` 載入的是 `data/in_progress/` 的半成品，格式與標注檔相同；
各段保留檔案裡的 `source`，缺 `source` 的列視為 `model`。`blank` 是記憶體狀態
（整段 `source=blank`，不畫色塊），存檔時轉成 `human`。

窗口外的既有段：完全在窗口外者丟棄，跨邊界者夾到窗口端點（`clip_to_index()`）。

### 5.3 每檔的操作順序

1. 以 `auto` 開啟該窗口（一般會載入 `candidates` 預標）。
2. 在整段歷史視圖（log 尺度）確認段的順序與數量是否合理。
3. 對每個可疑切點切到放大視圖判斷精確邊界。
4. 接受（`p` 單段 / `a` 全部）→ `model` 變 `model_ok`；移動邊界／拆分／合併／改標籤 → 該段變
   `human_edited`；新增段 → `human`。
5. `Ctrl+S` 存進行中；驗證面板 error 清零後 `Ctrl+E` 完成。

### 5.4 存檔與完成（兩個不同的落地點）

**`Ctrl+S` ＝ 儲存進度**（`save_progress()`）

- 只寫 `data/in_progress/<代碼>_<起>_<迄>.csv`，可反覆覆蓋。
- 不動 `data/labelled/`、不動 `data/non_labelled/`，也不因為存了進度就變成「已審核」。
- 空白畫布（單段 `source=blank`）拒絕寫入。

**`Ctrl+E` ＝ 完成並關閉**（`finish()` → `commit_window()`）

1. 以**本視窗**索引重跑驗證（`validate_window()`）；有任何 error → 彈窗列出（最多 8 條＋總數），
   **不寫檔、不刪檔、不關窗**。
2. 以「即將寫入的段」呼叫 `retire_blockers()`；有阻擋 → 同樣留在原地。
3. 通過後依序：寫 `data/labelled/`（既有檔先備份成 `.csv.bak`）→ 把原始淨值**搬移**到
   `data/retired_raw/`（`retire_raw()`，同磁碟 rename；撞名加 `_1`）→ 刪除該窗口的
   `data/in_progress/` 進度檔與 `data/.autosave/` 草稿 → 關窗。

**`Ctrl+D`**：把 `data/.autosave/<代碼>_<起>_<迄>.csv` 載回畫面（每 30 秒自動覆寫，可用 `u` 復原）。
自動草稿只放在 `[data].label_dir` 旁邊的 `.autosave/`，不是已完成資料。

**`Ctrl+Q`**：直接離開（有未存變更會先詢問）。

### 5.5 驗證命令

```bat
:: 單一窗口（建議：明確給 --start/--end，讓索引等於標注窗口）
python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05

:: 掃整個目錄（預設 data/labelled；多窗口檔案請搭配 --start/--end 逐窗驗）
python -X utf8 scripts\validate_labels.py
```

- exit code：有任何 error → `1`；全部通過 → `0`。
- 給 `--start`/`--end` 時：只找「真的蓋住該窗口」的淨值（`non_labelled` → `retired_raw` →
  `data/.cache`），並把標注列裁到窗口（整段在窗外略過、跨邊界夾到端點）。
- 找不到淨值時只印 warn（`找不到淨值（已歸檔或不存在），僅驗證標注檔本身`），用標注檔自己的
  首尾日（平日＋端點）當近似索引，且**不做**端點方向檢查。
- **注意**：不給 `--start/--end` 時，多窗口檔會用「該檔最新窗口」的 NAV 索引驗證，其他窗口的
  日期會被判 `bad_date`／`overlap`／`incomplete`。這是工具的已知限制，不是標注錯誤。

## 6. 品質檢查清單（每檔 30 秒）

- [ ] `incomplete` ＝ 0：首段釘在窗口第一天、末段釘在窗口最後一天。
- [ ] `up`/`down` 沒有短於 `min_len`（`main` 為 10）；10–19 日只會 `short_advice`，可存檔；
      `range` 不限長度。
- [ ] `up` 必漲、`down` 必跌：端點方向相反 → `label_endpoint` error，不可完成；
      `range` 端點位移超過 `range_tol_log` 只會 `range_wide` 警告。
- [ ] 最長 `main` 段不超過全窗口交易日數 50%（`segment_long`）。
- [ ] `main` 段數 / 年不超過 `max_segments_per_year`（12）。
- [ ] 相鄰同標籤已合併（`flip_flop`）。
- [ ] 驗證器 **0 error**。

## 7. 停損條件（先說好，避免白做）

標完 10 檔後以 `labeler_logic.summary_by_source()` 統計 `source`：

| `human_edited` + `human` 佔比 | 判讀 | 行動 |
|---|---|---|
| < 30% | 預標器有效 | 剩餘照做 |
| 30–50% | 可接受，省時有限 | 照做，但優先改進預標器 |
| > 50% | 預標器沒用 | 停止批量，改策略 |

判定「已審核」的程式定義（`review_state_of()`）：有 `labelled` 檔且**不含任何 `source=model` 的列**；
仍含 `model` 列者顯示為「已開啟」，不算審核過。

## 8. fund_analyzer 端需要輸出什麼

**只需要一件事**：更多基金的 `daily_nav.csv`（`Date,NAV,DailyReturn`）。
格式不變、不需要圖檔、不需要在此專案外另做標注工具。

批量擴大池子（目標 30–50 檔）即可，這是資料量瓶頸的唯一解法。

## 9. 檔案配置

```
trends_recogniser/
  config.toml               # 唯一參數來源：目錄、尺度門檻、容差、預標參數
  labeling_spec.md          # 本文件（標注規則的正式契約）
  README.md                 # 專案權威說明（設計決策、進度、操作）
  trendseg/
    dataio.py               # 目錄常數、窗口檔名、清單、歸檔（retire_raw）、快取
    labeling.py             # 7 欄 schema、validate()、to_daily()
    window.py               # 標注窗口裁切（DEFAULT_START = 2024-01-01）
    fetch.py                # 抓取累計淨值（含 data/.cache 快取）
    prelabel.py             # 預標器（HMM + 變點 + 斜率規則）
  tools/
    labeler.py              # 標注 GUI；Ctrl+S → in_progress、Ctrl+E → labelled + retire
    labeler_logic.py        # 純函式層：normalize／check_tiling／validate_window
    tooltip.py              # 工具列提示文字
  scripts/
    fetch_nav.py            # 批次抓取淨值
    fetch_windows.py        # 依清單抓多窗口
    make_candidates.py      # 產生 candidates CSV（多 confidence/method 兩欄）
    validate_labels.py      # 批次驗證（有 error → exit 1）
    migrate_filenames.py    # 舊命名 → 窗口命名（一次性，備份到 data/.tmp/rename_backup）
    trim_raw_window.py      # 裁原始檔到指定區間（一次性）
  data/
    non_labelled/           # <代碼>_<起YYYYMMDD>_<迄YYYYMMDD>.csv（原始累計淨值）
    labelled/               # 完成的 7 欄標注（同名；覆寫前留 .csv.bak）
    candidates/             # 機器預標候選（可重建）
    in_progress/            # Ctrl+S 進行中標注（可覆蓋）
    retired_raw/            # 完成後歸檔的原始淨值（撞名加 _1）
    .autosave/              # Ctrl+D 草稿（每 30 秒）
    .tmp/
      backup_raw/           # 抓取覆寫前的原始檔備份
      rename_backup/        # 改名前的備份
      deleted_raw/          # 入口 annotate_gui.py「刪除此窗口」搬移的原始淨值
      deleted_candidate/    # 同上，候選檔
      deleted_in_progress/  # 同上，進行中進度檔
    .cache/                 # <代碼>_cumulative.csv（全歷史淨值備援）
  tests/
```

## 10. 版本記錄

**v2（2026-12-06）**——與現行程式碼對齊：

- §3 由「一基金一檔 `labels/<split>/<fund>.csv`」改為**一窗口一檔**，補齊 `non_labelled` /
  `labelled` / `candidates` / `in_progress` / `retired_raw` 五個目錄與檔名格式；補 `.autosave`、
  `.tmp`、`.cache`；補候選檔 9 欄、`.bak`、`retired_raw` 的 `_1` 流水號。
- §3.4 `source` 補 `deleted`，說明空字串與 `blank`→`human` 的轉換、`model_ok` 的產生方式。
- §4 移除程式未實作的 `schema` 代碼（缺欄位是 `load_labels()` 的 `ValueError`，不是 `Issue`），
  新增 `empty`；`incomplete` 註明**只檢查 `main`**（v1 誤稱會檢查 `sub` 對父段的覆蓋）；
  補每個代碼的實際訊息格式與 `Issue.__str__` 格式。
- §1／§4 明確：`min_len` 只套 `up`/`down`，`warn_len = 20`（`main`/`sub` 皆是），
  `too_short` 只在 `span < min_len` 時是 error，並記錄 GUI 短窗口的放寬規則
  （`effective_min_len()`、`validate_window()` 降級）。
- §1 修正 `sub` 的 `warn_len`（v1 漏寫；`config.toml` `[scale.sub] warn_len = 20`）。
- §5 改寫為實際落地流程：`Ctrl+S` → `in_progress`、`Ctrl+E` → 驗證 → `retire_blockers` →
  `labelled` + 歸檔 → 清進度與草稿；補種子優先序與 `Ctrl+D`。
- §9 目錄樹改為現況（新增 `window.py`、`.tmp` 子目錄、`.cache` 等，移除不存在的 `prelabel.py`
  路徑錯誤與 `labels/gold`）。
- 移除 v1 的 pilot 名單與「預期段數」等非契約敘述（現況數據以 README 為準）。
