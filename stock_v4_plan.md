# 股票走向識別 v4：資料抽取與標註計劃

- 日期：2026-12-21
- 狀態：**v4 資料批次已抽取，等待人手標註**（`data/stock/annotation_batch_v4.json` 狀態 `ready_to_label`；48 窗已抓入 `data/stock/non_labelled/`；`data/stock/split_v4_plan.json` 已產生，仍為 `awaiting_labels`，**尚未啟用為 split v4**）
- 範圍：只做個股（A 股 + 美股），不含 ETF、指數、基金；不改統一模型語料
- 相關文件：`stock_trend_plan.md`（主開發計劃）、`labeling_spec.md`（標註規格）、`docs/stock_batch_v3_plan.md`（上一批紀錄）、`docs/stock_model_results.md`（v3 最終模型結果）

## 1. 目的與成功標準

v3 已完成（134 窗／48 檔）。v3 的主要限制是：只有 10 個 test 符號、A 股測試樣本偏少、時期集中在 2005–2007 與 2013–2025，且 v3 test 已被使用一次。v4 的目的：

1. **新增 24 個從未出現的股票代號**（A 股 12、美股 12），令資料庫由 48 檔增至 **72 檔**、由 134 窗增至 **182 窗**（全部標完後）。
2. **補上全新歷史時期**：主軸為 2008–2010 與 2018–2020，較晚上市公司使用上市後最早的 3 年窗口，連同少量 2010–2012、2013–2016、2020–2022 窗口。
3. **建立乾淨的 v4 test**：新 test 子集 = 本批新 test 的 **14 檔／28 窗**（A 股 7 檔、美股 7 檔）。v4 模型只以 dev 選參，最後在 v4 test 評估一次；v3 test 已封存，不再用於任何選擇。

成功標準沿用 v3（以 v4 test 為準，dense 為同 split 的單 seed dense baseline）：

- hybrid F1@5 ≥ dense + 0.02；
- F1@5 ≥ 0.65；
- 方向一致率 ≥ dense；
- 段數比在 0.85–1.15；
- A 股與美股市場各自不退步超過 0.05；
- MAE 不劣於 dense；
- 段分類器 mixed recall ≥ 0.7（初步品質門檻，非唯一決策依據）。

## 2. v3 已封存基準（不可再用於選參）

| 項目 | 數值 |
|---|---:|
| v3 已標窗口 | 134 窗／48 檔 |
| v3 段數／交易日 | 9,443 段／96,979 日 |
| v3 split v3 | train 28 檔/82 窗、dev 10 檔/24 窗、test 10 檔/28 窗 |
| v3 最終 hybrid（單 seed0、ext12）dev F1@5 | **0.7713** |
| v3 最終 hybrid test F1@5 | **0.7783** |
| v3 dense seed0 dev／test F1@5 | 0.7639／0.7777 |
| v3 hybrid 方向／段數比／MAE（test） | 0.7848／1.004／1.213 |

- **v3 test 封存檔**：`data/stock/split_v3_test_freeze.json`
  - 封存內容：10 檔／28 窗／2,033 段／20,064 交易日；
  - `test_windows_sha256 = 055d4e7f5f367976279d6919b4a98b24302e0ac8f8778dc13e9f5174d20ca881`；
  - 驗證命令：`python -X utf8 -B scripts/freeze_stock_test.py --verify`；
  - 封存規則：test 窗口、標籤檔與原始淨值檔已 hash 鎖定；不得參與訓練、特徵、模型、解碼、超參數、早停或任何選擇，只能用於最終報告或事後稽核。
- v3 的 134 窗標籤、`split_v3.json`、`v3_baseline_3seed` 與最終 artifacts 均保留；v4 只是新增，不覆寫 v3 test。

## 3. v4 split 設計

- 保留 v3 的 `by_symbol` 分組不變（舊 48 檔原 split 不重排）。
- 新 24 檔按 `sha256("stock_v4_20261221:" + symbol)` 在市場內排序，**在標註前預先指派**（不依賴淨值／標籤）：
  - A 股：test 7、dev 3、train 2；
  - 美股：test 7、dev 3、train 2。
- 同一個 symbol 的所有窗口只會落在同一個 split；不按窗口切分、不把同一公司放進不同 split。
- 新 split 版本名稱：`stock_split_v4_plan`（未凍結）→ 全部標完並驗證後凍結為 `stock_split_v4`。

### 3.1 合併後規模（全部 48 窗標完後）

| split | 舊 v3（檔／窗） | v4 新增（檔／窗） | v4 合計（檔／窗） | 合計市場分布 |
|---|---:|---:|---:|---|
| train | 28／82 | 4／8 | **32／90** | A 16／US 16（A 47 窗／US 43 窗） |
| dev | 10／24 | 6／12 | **16／36** | A 8／US 8（各 18 窗） |
| test | 10／28 | 14／28 | **24／56** | A 12／US 12（A 27 窗／US 29 窗） |
| 合計 | 48／134 | 24／48 | **72／182** | A 36／US 36（A 92 窗／US 90 窗） |

- **v4 乾淨 test（主要評估集）** = 本批新增的 test 子集：**14 檔／28 窗**（A 7 檔、US 7 檔）。
- **舊 v3 test** = 已封存的歷史基準（10 檔／28 窗）；不得因模型表現而改動，也不得參與 v4 選參。
- v4 dev 也加入新 dev 子集（6 檔／12 窗），連同舊 dev 合計 16 檔／36 窗；dev 只用於選參與品質監控。

### 3.2 新增 24 檔分配

| 代號 | 名稱 | 市場 | v4 split | 窗口數 |
|---|---|---|---|---:|
| 000001 | 平安銀行 | A | test | 2 |
| 000002 | 萬科A | A | train | 2 |
| 000333 | 美的集團 | A | test | 2 |
| 000725 | 京東方A | A | dev | 2 |
| 002594 | 比亞迪 | A | dev | 2 |
| 600000 | 浦發銀行 | A | test | 2 |
| 600050 | 中國聯通 | A | test | 2 |
| 600104 | 上汽集團 | A | test | 2 |
| 600438 | 通威股份 | A | dev | 2 |
| 600690 | 海爾智家 | A | test | 2 |
| 600809 | 山西汾酒 | A | train | 2 |
| 601668 | 中國建築 | A | test | 2 |
| ADBE | Adobe | US | test | 2 |
| AMD | AMD | US | test | 2 |
| AVGO | Broadcom | US | test | 2 |
| BAC | Bank of America | US | test | 2 |
| C | Citigroup | US | train | 2 |
| CVX | Chevron | US | train | 2 |
| INTC | Intel | US | test | 2 |
| NFLX | Netflix | US | dev | 2 |
| PEP | PepsiCo | US | dev | 2 |
| PFE | Pfizer | US | dev | 2 |
| QCOM | Qualcomm | US | test | 2 |
| WFC | Wells Fargo | US | test | 2 |

## 4. 新增 48 個窗口（已抓取至 `data/stock/non_labelled/`）

- 全部 48 窗已成功抓取；A 股 12 檔、美股 12 檔，每檔 2 窗。
- 共 **35,465 交易日**；本批市場分布：A 股 12 檔、美股 12 檔。
- 時間帶：2008-01-02..2010-12-31（多數舊股）、2018-01-02..2020-12-31（多數舊股）、000333 2014–2016＋2020–2022、002594 2013–2015＋2018–2020、601668 2010–2012＋2018–2020、AVGO 2010–2012＋2018–2020。
- `data/stock/non_labelled/` 由 22 檔增至 **70 檔**；`data/stock_record.csv` 由 152 列增至 **200 列**；`data/stock/labelled/` 仍為 134 檔。

| 代號 | split | 起 | 迄 | 交易日 | 檔名 |
|---|---|---|---|---:|---|
| 000001 | test | 2008-01-02 | 2010-12-31 | 668 | `000001_20080102_20101231.csv` |
| 000001 | test | 2018-01-02 | 2020-12-31 | 730 | `000001_20180102_20201231.csv` |
| 000002 | train | 2008-01-02 | 2010-12-31 | 726 | `000002_20080102_20101231.csv` |
| 000002 | train | 2018-01-02 | 2020-12-31 | 730 | `000002_20180102_20201231.csv` |
| 000333 | test | 2014-01-02 | 2016-12-30 | 711 | `000333_20140102_20161230.csv` |
| 000333 | test | 2020-01-02 | 2022-12-30 | 728 | `000333_20200102_20221230.csv` |
| 000725 | dev | 2008-01-02 | 2010-12-31 | 709 | `000725_20080102_20101231.csv` |
| 000725 | dev | 2018-01-02 | 2020-12-31 | 730 | `000725_20180102_20201231.csv` |
| 002594 | dev | 2013-01-04 | 2015-12-31 | 717 | `002594_20130104_20151231.csv` |
| 002594 | dev | 2018-01-02 | 2020-12-31 | 730 | `002594_20180102_20201231.csv` |
| 600000 | test | 2008-01-02 | 2010-12-31 | 717 | `600000_20080102_20101231.csv` |
| 600000 | test | 2018-01-02 | 2020-12-31 | 730 | `600000_20180102_20201231.csv` |
| 600050 | test | 2008-01-02 | 2010-12-31 | 719 | `600050_20080102_20101231.csv` |
| 600050 | test | 2018-01-02 | 2020-12-31 | 730 | `600050_20180102_20201231.csv` |
| 600104 | test | 2008-01-02 | 2010-12-31 | 719 | `600104_20080102_20101231.csv` |
| 600104 | test | 2018-01-02 | 2020-12-31 | 730 | `600104_20180102_20201231.csv` |
| 600438 | dev | 2008-01-02 | 2010-12-31 | 714 | `600438_20080102_20101231.csv` |
| 600438 | dev | 2018-01-02 | 2020-12-31 | 730 | `600438_20180102_20201231.csv` |
| 600690 | test | 2008-01-02 | 2010-12-31 | 718 | `600690_20080102_20101231.csv` |
| 600690 | test | 2018-01-02 | 2020-12-31 | 728 | `600690_20180102_20201231.csv` |
| 600809 | train | 2008-01-02 | 2010-12-31 | 726 | `600809_20080102_20101231.csv` |
| 600809 | train | 2018-01-02 | 2020-12-31 | 720 | `600809_20180102_20201231.csv` |
| 601668 | test | 2010-01-04 | 2012-12-31 | 722 | `601668_20100104_20121231.csv` |
| 601668 | test | 2018-01-02 | 2020-12-31 | 730 | `601668_20180102_20201231.csv` |
| ADBE | test | 2008-01-02 | 2010-12-31 | 757 | `ADBE_20080102_20101231.csv` |
| ADBE | test | 2018-01-02 | 2020-12-31 | 756 | `ADBE_20180102_20201231.csv` |
| AMD | test | 2008-01-02 | 2010-12-31 | 757 | `AMD_20080102_20101231.csv` |
| AMD | test | 2018-01-02 | 2020-12-31 | 756 | `AMD_20180102_20201231.csv` |
| AVGO | test | 2010-01-04 | 2012-12-31 | 754 | `AVGO_20100104_20121231.csv` |
| AVGO | test | 2018-01-02 | 2020-12-31 | 756 | `AVGO_20180102_20201231.csv` |
| BAC | test | 2008-01-02 | 2010-12-31 | 757 | `BAC_20080102_20101231.csv` |
| BAC | test | 2018-01-02 | 2020-12-31 | 756 | `BAC_20180102_20201231.csv` |
| C | train | 2008-01-02 | 2010-12-31 | 757 | `C_20080102_20101231.csv` |
| C | train | 2018-01-02 | 2020-12-31 | 756 | `C_20180102_20201231.csv` |
| CVX | train | 2008-01-02 | 2010-12-31 | 757 | `CVX_20080102_20101231.csv` |
| CVX | train | 2018-01-02 | 2020-12-31 | 756 | `CVX_20180102_20201231.csv` |
| INTC | test | 2008-01-02 | 2010-12-31 | 757 | `INTC_20080102_20101231.csv` |
| INTC | test | 2018-01-02 | 2020-12-31 | 756 | `INTC_20180102_20201231.csv` |
| NFLX | dev | 2008-01-02 | 2010-12-31 | 757 | `NFLX_20080102_20101231.csv` |
| NFLX | dev | 2018-01-02 | 2020-12-31 | 756 | `NFLX_20180102_20201231.csv` |
| PEP | dev | 2008-01-02 | 2010-12-31 | 757 | `PEP_20080102_20101231.csv` |
| PEP | dev | 2018-01-02 | 2020-12-31 | 756 | `PEP_20180102_20201231.csv` |
| PFE | dev | 2008-01-02 | 2010-12-31 | 757 | `PFE_20080102_20101231.csv` |
| PFE | dev | 2018-01-02 | 2020-12-31 | 756 | `PFE_20180102_20201231.csv` |
| QCOM | test | 2008-01-02 | 2010-12-31 | 757 | `QCOM_20080102_20101231.csv` |
| QCOM | test | 2018-01-02 | 2020-12-31 | 756 | `QCOM_20180102_20201231.csv` |
| WFC | test | 2008-01-02 | 2010-12-31 | 757 | `WFC_20080102_20101231.csv` |
| WFC | test | 2018-01-02 | 2020-12-31 | 756 | `WFC_20180102_20201231.csv` |

## 5. 標註標準與流程

### 5.1 標準

- 使用既有股票標註規則，不為 v4 改標準：`labeling_spec.md` 與 `config.stock.toml`。
  - 7 欄：`fund,start_date,end_date,label,scale,source,note`；
  - 類別：`up`、`down`、`range`，可標混合段（`mixed`）；
  - `up`／`down` 最短 `min_len=5` 交易日；`range_tol_log=0.05`；`boundary_tolerance_days=5`、`ignore_band_days=1`；
  - 端點方向、tiling、覆蓋、段界；`source` 要填（人手用 `human`／`human_edited`）；
  - 有疑問的短段或邊界在 `note` 註明，不自行改規則。
- **不要改舊 134 窗的標籤或邊界**；v4 只新增 48 窗。

### 5.2 標註操作

1. 開啟股票標註器（不是統一模型入口）：

   ```bat
   annotate_stock.bat
   ```

   資料夾已備妥，標註器會看到 `data/stock/non_labelled/` 的 v4 48 窗；依既有快捷鍵／拖曳完成，`Ctrl+S` 暫存、`Ctrl+E` 完成並落到 `data/stock/labelled/`（原始檔會歸檔到 `data/stock/retired_raw/`）。
2. 建議按 split 分批標：先完成 dev 新 12 窗，再 train 新 8 窗，最後 test 新 28 窗；**test 窗口的標籤只看圖形，不看模型、不看 dev 指標**。
3. 每完成一批，執行驗證（0 error 才繼續；warn 可接受）：

   ```bat
   set TRENDSEG_CONFIG=config.stock.toml
   C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -B scripts\validate_labels.py data\stock\labelled
   ```

4. 全部 48 窗完成後，檢查：
   - `data/stock/labelled/` 應有 134 + 48 = **182** 個 `.csv`；
   - `data/stock/non_labelled/` 只應剩下原本不屬於 v4 的 22 個舊符號窗口（若有的話）；
   - `data/stock_record.csv` 的 v4 48 筆都有對應 labeled 檔；
   - 驗證 0 error。

### 5.3 本批的特別注意窗口

- 2008–2010：金融海嘯與反彈，波動與趨勢長度不同於 2005–2007／2023–2025；屬真實 OOD，照現行標準標，不因「太長／太短」改規則。
- 2018–2020：含 2018 熊市、2020 COVID 急跌急彈；可能出現大量轉折，注意 tiling 與 5–9 日短段（只會是 warn，不會擋存檔）。
- 晚上市窗口：
  - 000333 美的集團：2014–2016、2020–2022；
  - 002594 比亞迪：2013–2015、2018–2020；
  - 601668 中國建築：2010–2012、2018–2020；
  - AVGO：2010–2012、2018–2020。
- 美股銀行（BAC、C、WFC）在 2008–2010 波動極大；若出現極短趨勢段，依 `min_len=5` 標，必要時在 `note` 記錄。

## 6. 標完後的 v4 凍結與模型流程

### 6.1 先凍結 split

1. 更新 `config.stock.toml` 的 `[stock_split]`（等全部標完才改；不要提前改）：

   ```toml
   [stock_split]
   version = "stock_split_v4"
   base_file = "data/stock/split_v3.json"
   freeze_file = "data/stock/split_v4.json"
   ```

2. 建 manifest（`--plan` 模式要求 48 窗全有 labelled 檔，缺一即拒絕）：

   ```bat
   C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -B scripts\build_stock_manifest.py ^
     --config config.stock.toml --plan data/stock/split_v4_plan.json ^
     --out data/stock/split_v4.json --version stock_split_v4
   ```

3. 立即封存 v4 test（只封存，不評估）：

   ```bat
   C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -B scripts\freeze_stock_test.py ^
     --manifest data/stock/split_v4.json --freeze data/stock/split_v4_test_freeze.json
   ```

   之後每次訓練/調參前先 `--verify`；v4 test 的 14 檔／28 窗為唯一主要最終評估集。
4. 目標規模核對：v4 應為 72 檔／182 窗；train 32/90、dev 16/36、test 24/56；A/US 各 36 檔（train 16、dev 8、test 12）。

### 6.2 訓練與選參（全部只看 dev）

- 用 v4 manifest 重建段資料集（`scripts/build_segment_dataset.py`，config 用 v4）、重訓 dense 與段分類器；dense 先做 1–3 seeds，再以 dev 選 single seed／ensemble。
- 若沿用 v3 的 ext12 特徵與最終解碼設定，把它們當**起始 baseline**，不是結論；任何特徵、HP、類別權重、解碼參數、候選生成都只以 v4 dev 決定並記錄。
- **v3 test 不可用於 v4 選參**；v4 test 在最終模型凍結前不可評估。所有 dev 實驗紀錄（JSON／log）保留，最終 test 只評估一次。
- 最終報告分開列：v4 新 test（主要）與（如需要）v3 封存 test 的 legacy 基準，後者只作歷史對照且要明確標示已封存、非選參依據。

## 7. 風險與限制

- 時期分布外：2008–2010 的極端行情可能令 v4 test 分數低於 v3；判讀要以「同 split dense baseline」為主，不只看絕對 F1。
- 風格集中：新 test 含較多銀行／半導體（A 股 7 檔中銀行 3 檔、美股 7 檔中半導體 3 檔），需要同時看每檔／每市場，不只 pooled micro。
- 標註漂移：2008–2010 與近期對「一階趨勢」的直覺可能不同；依 `labeling_spec.md`，拿不準時在 `note` 記，不要改舊標準。
- 資料洩漏：split 是 symbol-disjoint；禁止用 test 做任何形式的選擇（包括多次看 test 指標後改模型）。v4 test 凍結後任何改動都需另立 v5。
- 舊模型延續：v3 最終產物在 `artifacts/stock/`；重建 v4 前先備份 v3 最終 artifacts 與 docs，避免覆寫。

## 8. 目前狀態檢查表

- [x] v3 test 封存：`data/stock/split_v3_test_freeze.json`（10 檔/28 窗/2,033 段/20,064 日，sha256 055d4e…ca881）
- [x] v4 批次規格：`data/stock/annotation_batch_v4.json`（24 檔、48 窗、`ready_to_label`）
- [x] v4 新窗口抓取：48/48 檔已入 `data/stock/non_labelled/`（35,465 交易日）；紀錄 200 列
- [x] v4 split 計畫：`data/stock/split_v4_plan.json`（72 檔；train 32/90、dev 16/36、test 24/56；`awaiting_labels`）
- [x] 新 A 股已加入 `config.stock.toml` `[assets].stocks`（25→37 檔）
- [ ] 新 48 窗人手標註（0/48）
- [ ] `data/stock/labelled` 182 窗、`validate_labels.py` 0 error
- [ ] 凍結 `data/stock/split_v4.json` 與 `data/stock/split_v4_test_freeze.json`
- [ ] v4 段資料集、dense／段分類器重訓、dev-only 調參、v4 test 最終評估
- [ ] 更新 `stock_trend_plan.md`、`README.md`／`README.en.md`、`docs/stock_model_results.md`

## 9. 相關檔案與工具

- `data/stock/annotation_batch_v3.json`：上一批（已完成 v3）
- `data/stock/annotation_batch_v4.json`：本批 24 檔／48 窗、實際日期、檔名、列數
- `data/stock/split_v4_plan.json`：預分配 split（未凍結）
- `scripts/prepare_stock_batch.py`：批次抓取與規格產生器（預設 v4；`--dry-run`、`--refresh`、`--force`）
- `scripts/freeze_stock_test.py`：v3／v4 test 封存與驗證
- `scripts/build_stock_manifest.py --plan ... --version ...`：全部標完後凍結 v4 manifest
- `data/stock/split_v3_test_freeze.json`：v3 test 封存紀錄
- `docs/stock_batch_v3_plan.md`：v3 批次流程與實際紀錄（可作 v4 模板）
- `stock_trend_plan.md`：主開發計劃（v4 章節見本文件）
