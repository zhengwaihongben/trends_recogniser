# 股票走向識別（個股專用模型）詳細開發計劃

- 日期：2026-12-18（最後更新：2026-12-21 19:15，v4 批次已抽取）
- 範圍：**只做個股（A 股 + 美股），不含 ETF、指數、基金**
- 方向：**方案 A（段級形狀分類器）為核心**；邊界採「段分類器評分 + 邊界頭 + DP 全域拼段」混合解碼（v2/v3 關閉 refine）
- 狀態（2026-12-21）：**v3 完成、v3 test 已封存**；134 窗／48 檔（A 24／US 24）、9,443 段、split v3 已凍結；v3 最終 hybrid（單 seed0、ext12 特徵、zigzag+extrema 候選）dev **0.7713**／test **0.7783**；dense seed0 dev 0.7639／test 0.7777 → test +0.0006，仍未達 +0.02 門檻；方向、段數比、MAE、A/US 均達標；分類器 mixed recall 0.608 未達初步 0.7
- v4 準備（2026-12-21）：**新批次 24 檔／48 窗已抓入 `data/stock/non_labelled/`，等待人手標註**；`config.stock.toml` 已加入 12 檔新 A 股、`data/stock/split_v4_plan.json` 已產生（未凍結）；完整抽取與標註計劃見 **`stock_v4_plan.md`**
- 目前階段：v3 資料標注、split v3、dense/段分類器重訓、dev-only 調參、最終 test 評估與文件更新完成；最終產物只部署 seed0（`artifacts/stock/`），v3 baseline 3-seed 保留在 `artifacts/stock/v3_baseline_3seed/`；股票版 GUI 已完成（`tools/predict_stock_gui.py`／`predict_stock_gui.bat`）；v3 test 已使用一次；下一步標註 v4 48 窗（`annotate_stock.bat`）
- 相關現況：統一模型照舊凍結不動（`data/labelled` 206 窗、91 檔、6,851 段），股票專用資料全部走 `data/stock/` 與 `config.stock.toml`

---

## 目前進度總覽（2026-12-21）

### 已完成（v3）
- 資料：`data/stock/labelled` 134 窗／48 檔（A 24／US 24）、9,443 段；`validate_labels.py data\stock\labelled` → 0 error、5,441 warn（皆 short_advice/too_many）
- split v3（`data/stock/split_v3.json`）：train 28 檔／82 窗（5,751 段）、dev 10 檔／24 窗（1,659 段）、test 10 檔／28 窗（2,033 段），symbol-disjoint、A/US 各 14/5/5 檔
- 特徵：`[features].names` 新增 12 維 ext12；段資料集 v3（`data/stock/.cache/segment_dataset_v3.npz`；train 32,286／dev 9,214 樣本）
- dense：單 seed0（`class_weight=[1,1,1.2]`、ext12，dev dir_only F1@5 0.7639）；3-seed baseline 備份在 `artifacts/stock/v3_baseline_3seed/`
- 段分類器：HistGBDT HP hpA、`class_weight_mult=[1,1,1.6,1]`、T=1.565；dev accuracy 0.666、macro-F1 0.690、mixed AUC 0.788、mixed recall 0.608
- 混合 DP 最終設定：`boundary_weight=4.0`、`direction_weight=7.0`、`segment_penalty=-7.0`、`merge_short_span=2`、`candidate_top_k=75`、`candidate_quantile=0.85`、`candidate_zigzag_threshold=0.04`、`candidate_extrema_window=5`、class bias (0, −0.3, +0.4)、`refine_band=0`
- 結果：dev hybrid **0.7713**（dense 0.7639，+0.0074）；test hybrid **0.7783**（dense 0.7777，+0.0006）；方向 0.7848 vs 0.7812、段數比 1.004、MAE 1.213 vs 1.350；A/US 皆未退步 >0.05
- 文件：`docs/stock_model_results.md`（v3）、`docs/stock_dev_results.json`、`docs/stock_test_results.json`、`docs/stock_segment_results.json`、`docs/stock_dense_final_v3.json`、`docs/stock_batch_v3_plan.md`
- 備份：v1/v2/v3 baseline 成品與結果分别在 `artifacts/stock/{v1_backup,v2_baseline,v2_final_107,v3_baseline_3seed}/`、`docs/v2_final_107/`、`docs/v3_baseline_3seed/`

### 已完成（v2）
- 資料隔離與標注：`data/stock/`、`config.stock.toml`、`annotate_stock.bat`、`sync_stock_data.py`；**107 窗／36 檔（A 18／US 18）、7,408 段**；`validate_labels.py` 0 error（4,197 提示 warn）
- split v2（`data/stock/split_v2.json`，沿用 v1 的 36 檔 symbol 分組，symbol-disjoint）：train 24 檔／74 窗、dev 6 檔／15 窗、test 6 檔／18 窗
- 股票-only dense baseline 3 seeds 重訓（`artifacts/stock/dense_seed{0,1,2}_params.npz`；`docs/stock_dense_baseline.json`）
- 段資料集 v2（`data/stock/.cache/segment_dataset_v2.npz`；train 28,762／dev 5,578 樣本）＋ HistGBDT 段分類器 3 seeds，`class_weight_mult=[1,1,1.6,1]`、HP hpA_deep（`max_iter=450, learning_rate=0.045, min_samples_leaf=25, l2_regularization=2.0`）、溫度 T=1.643；dev acc 0.674、macro-F1 0.688、mixed AUC 0.797、mixed recall 0.628（`artifacts/stock/segment_clf_seed{0,1,2}.pkl/json`）
- 混合 DP（`trendseg/segment_decode.py`：候選切點／段分數＋`class_bias`／方向頭／邊界頭／merge_short）、評估腳本、CLI 預測（`scripts/predict_stock.py`）、股票版 GUI（`tools/predict_stock_gui.py`／`predict_stock_gui.bat`，NAV／log(NAV) 切換、走勢圖顯示視窗縮放／平移／表格聚焦、鼠標移到 NAV 線顯示當日價格，`--selftest` 63 checks）；v2 關閉 refine、`direction_weight=2.0`、`boundary_weight=4.0`、`segment_penalty=-4.0`、`merge_short_span=3`、`candidate_top_k=50`、`candidate_quantile=0.85`、bias (up/down/range) = (0, −0.3, +0.4)
- 測試：新增 8 個 stock/segment/GUI 測試檔（v2 另加 class weight／bias 測試）；全套 38 個測試檔全部通過
- 文件：`docs/stock_model_results.md`（v2）、`docs/stock_*_results.json`（含 v1/v2 版本副本）、README／README.en 更新

### v1 首次評估（歷史，93 窗）
| split | dense baseline（dir_only）F1@5 | 方案 A hybrid F1@5 | hybrid 方向／段數比／MAE |
|---|---:|---:|---|
| dev（13 窗） | 0.7305 | **0.7324** | 0.7420／0.923／1.140 |
| test（16 窗） | **0.7759** | 0.7249 | 0.7270／0.841／1.188 |

### v2 評估結果（107 窗，dev 選參；test 評估兩次，第二次為 hpA 診斷）
| split | dense baseline（dir_only）F1@5 | hybrid baseline F1@5 | hybrid hpA 最終 F1@5 | hpA 方向／段數比／MAE |
|---|---:|---:|---:|---|
| dev（15 窗） | 0.7529 | 0.7729 | **0.7757** | 0.7520／1.011／1.066 |
| test（18 窗） | 0.7780 | 0.7789（第一次） | 0.7768（第二次診斷） | 0.7785／0.947／1.130 |

→ dev hpA 達 +0.0228（baseline +0.0200）；test 第一次 +0.0009、第二次 hpA −0.0012（**未達** ≥baseline+0.02）。hpA 其餘端到端門檻（F1@5 ≥0.65、方向一致率 ≥baseline、段數比 0.85–1.15、A/US 市場、MAE）達標；分類器 mixed recall 0.628 未達初步 0.7。test 已二次使用，第二次僅為產物一致性診斷。

### v3 評估結果（134 窗，dev 選參；test 評估一次）
| split | dense seed0（dir_only）F1@5 | hybrid F1@5 | hybrid 方向／段數比／MAE |
|---|---:|---:|---|
| dev（24 窗） | 0.7639 | **0.7713** | 0.7570／1.052／1.194 |
| test（28 窗） | 0.7777 | **0.7783** | 0.7848／1.004／1.213 |

→ dev +0.0074；test +0.0006（**未達** ≥baseline+0.02）。F1@5 ≥0.65、方向一致、A/US 市場（A −0.0020／US +0.0029）、段數比 0.85–1.15、MAE 1.213 < 1.350 均達標；分類器 mixed recall 0.608 未達初步 0.7。v3 test 已使用一次。

### 目前資料與下一步
- 已標 **134 窗／48 檔**（A 24／US 24）、**9,443 段**、96,979 交易日；`data/stock/non_labelled` 現在 70 個原始檔（22 個既有未標窗口＋v4 新增 48 窗）
- v3 完成：split v3、validate（0 error／5,441 warn）、ext12 特徵、段資料集 v3、dense seed0（ext12、range weight 1.2）、段分類器（hpA、`class_weight_mult=[1,1,1.6,1]`）、dev-only 調參（zigzag/extrema 候選＋dw7/pen-7/merge2/topk75）、最終 test 一次、文件與備份；v3 test 已使用一次，v3 test 封存於 `data/stock/split_v3_test_freeze.json`（10 檔/28 窗），後續改進走 v4。
- **v4 批次（2026-12-21 已抽取）**：新增 24 檔（A 12／US 12）×2 窗 = 48 窗、35,465 交易日；`annotation_batch_v4.json` 為 `ready_to_label`；`split_v4_plan.json` 全部 72 檔（train 32/90、dev 16/36、test 24/56；`awaiting_labels`）；`config.stock.toml` `[assets].stocks` 25→37 檔；`data/stock_record.csv` 152→200 列。**下一步：先以 `annotate_stock.bat` 標註 48 窗（dev 12 → train 8 → test 28），0 error 後凍結 `split_v4.json`／`split_v4_test_freeze.json`，再重訓與 dev-only 調參。** v4 完整計劃：`stock_v4_plan.md`。
- 股票版 GUI 已完成並載入最終單 seed0（`tools/predict_stock_gui.py`／`predict_stock_gui.bat`，走勢圖可用「顯示視窗」下拉、交易日數、滾輪縮放、拖曳平移、雙擊還原，點表格列聚焦該段，鼠標移到 NAV 線附近顯示當日 NAV（log 模式另顯示 log(NAV)），`--selftest` 63 checks）；v3 baseline 3-seed 備份在 `artifacts/stock/v3_baseline_3seed/`、`docs/v3_baseline_3seed/`。

---

## 0. 決策摘要

1. **股票模型從零訓練**，不從統一模型權重微調；模型、資料、切分、評估、入口、成品全部獨立。
2. **模型架構採方案 A 混合式**：
   - 段級形狀分類器：對候選區間 `[s, e)` 判斷像 up／down／range（另含「跨邊界 mixed」拒絕類）；
   - 邊界頭：逐日（每個 edge）預測是否為段邊界；
   - DP 解碼：在「無空隙、覆蓋整窗、最短段長、長度先驗」約束下，聯合最大化
     「段分類分數 + 邊界分數 + 段數懲罰/長度先驗」；
   - refine：內部切點在 ±4 交易日內找邊界頭峰值（是否啟用依 dev 結果）。
3. **不使用 ETF／指數／基金資料**，也不把股票資料寫回統一語料。
4. **切分以 symbol 為單位**（同一檔股票的所有窗口只會落在同一 split），A 股／美股分層；test 是留出集，只做最後一次評估。
5. **標注標準維持現行 fine 標準**（up/down 最短 5 交易日、range 定義、邊界容忍 ±5 日），不為方案 A 額外改標準，也不需要多標「負樣本」（由現有 GT 自動生成）。
6. **趨勢長度可調參數先不做**（先前已討論並暫緩）；本計劃不包含，列為未來擴充。

---

## 1. 背景與目前資料狀態（2026-12-21 v3 統計）

### 1.1 已建好的隔離基礎

| 項目 | 位置／說明 |
|---|---|
| 股票資料夾 | `data/stock/{non_labelled,labelled,candidates,in_progress,retired_raw,.autosave}` |
| 股票設定 | `config.stock.toml`（`TRENDSEG_CONFIG=config.stock.toml`） |
| 股票標注入入口 | `annotate_stock.bat`（設定 env 後呼叫 `annotate.bat`） |
| 主→股票資料同步 | `scripts/sync_stock_data.py`（只複製純個股，預設 dry-run、`--apply` 才寫） |
| 既有工具設定 | `labeling_spec.md`、`config.toml` 的 `[scale.main]`/`[labeling]` 已同步複製到 `config.stock.toml` |
| 統一模型 | 不動 `config.toml`、`data/labelled`、`artifacts/` 的既有檔案 |

### 1.2 資料量（2026-12-21 統計）

| 資料集 | 窗口 | 股票檔數 | 段數 | 備註 |
|---|---:|---:|---:|---|
| `data/stock/labelled`（已標記） | **134** | **48**（A 股 24／美股 24） | **9,443** | up 2,717／down 2,456／range 4,270 |
| `data/stock/non_labelled`（未標原始） | 22 | 皆為既有符號 | — | 非 v3 新增批次；v3 的 24 個新窗已全數標完 |
| 全部股票（合計） | 156 | 已標 48 檔 | — | 已標 134/156 窗 |

- 已標窗口：9,443 段、96,979 交易日；validate 0 error、5,441 warn（皆 short_advice／too_many）。
- 標注來源：human_edited 8,692、human 735、model 13、model_ok 3。
- 48 檔符號全部至少 2 窗（2–5 窗）。
- split v3（`data/stock/split_v3.json`）：train 28 檔／82 窗（5,751 段）、dev 10 檔／24 窗（1,659 段）、test 10 檔／28 窗（2,033 段）；新 12 檔（A 6／US 6）每 split 2A＋2US；v2 的 107 窗結果保留在 `docs/v2_final_107/`。

### 1.3 現有可重用資產（統一模型，不污染前提下）

- 訓練資料/模型/解碼：`trendseg/train_data.py`、`trendseg/model.py`、`trendseg/train.py`、`trendseg/decode.py`、`trendseg/eval.py`、`trendseg/postprocess.py`
- 管線腳本：`scripts/run_stage2.py`、`scripts/eval_ensemble.py`、`scripts/report_by_asset.py`、`scripts/build_train_manifest.py`、`scripts/validate_labels.py`
- GT 工具：`trendseg/gt_rules.py`、`scripts/gt_rules_audit.py`（唯讀）、`scripts/validate_labels.py`
- 既有評估 API：`eval.match_boundaries`、`eval.boundary_prf1`、`eval.segment_count_ratio`、`eval.direction_agreement`、`eval.evaluate_window`、`eval.evaluate_all`
- 既有解碼 API：`decode.decode_segments`、`decode._boundary_terms`、`decode.normalize_boundary_probs`（新 DP 可重用思路，但股票端要獨立實作並支援段級分數）

### 1.4 既有參考數字（比較基準/天花板）

| 基準 | 指標（±5 日邊界 F1／其他） | 備註 |
|---|---|---|
| 統一模型 stock（asset 切分，w05 解碼） | test 約 0.60 級別（規則修正前後有波動） | 與新模型不可直接同口徑，只作參考 |
| 純股票資料先前的專用模型實驗 | stock 約 0.60 級別（曾高於統一模型約 +0.01） | 舊資料、舊流程 |
| 人工 vs GT（stock 盲標 10 窗，新 GT） | F1@5 **0.7738**、F1@0 0.5302、段數比 1.255、逐日一致 0.799 | 標注容忍 ±5 日，這是樂觀上限參考，非同一測試集 |
| 統一模型 vs GT（同上） | F1@5 0.5944、段數比 0.631、逐日一致 0.697 | 顯示模型偏少段 |
| GT 規則稽核（統一語料） | 套用 227 條 auto 修正後 206 窗／6,851 段；剩 258 條需人工 | 不同於股票專用語料 |
| 股票第一階段目標（D1） | **已達成**：實際 93 窗／36 檔（A 18／US 18），超過原目標 68 窗（符號數 36 為實際抓取清單） | 已建 split v1 |
| 股票-only dense baseline（v1） | dev F1@5 0.7305／test **0.7759** | dir_only、3 seeds 集合 |
| 方案 A hybrid（v1） | dev 0.7324／test **0.7249**、MAE 1.188、段數比 0.841 | 未達 §7.2 門檻 |
| 股票-only dense baseline（v2） | dev F1@5 0.7529／test **0.7780** | dir_only、3 seeds 集合 |
| 方案 A hybrid（v2 baseline，107 窗） | dev **0.7729**／test **0.7789**（第一次）、MAE 1.128、段數比 0.944 | dev +0.02 達標；test +0.0009 未達 +0.02 |
| 方案 A hybrid（v2 最終 hpA_deep） | dev **0.7757**／test **0.7768**（第二次診斷）、MAE 1.130、段數比 0.947 | dev +0.0228；test −0.0012 未達；其餘門檻達標 |
| 股票-only dense seed0（v3，ext12、range weight 1.2） | dev F1@5 0.7639／test **0.7777** | 最終部署單 seed0（3-seed 較差） |
| 方案 A hybrid（v3 最終） | dev **0.7713**／test **0.7783**（一次）、MAE 1.213、段數比 1.004 | dev +0.0074；test +0.0006 未達 +0.02；其餘門檻達標 |

> 注意：以上數字多數不是同一 split、同一 tolerance 口徑；新計劃會建獨立 stock split 後重新計算 baseline，舊數字只作 sanity check。

---

## 2. 目標、非目標、成功定義

### 2.1 目標

1. 在 `data/stock/` 上建立可重現的個股切分與訓練資料（窗口 / 段級樣本），全程只用 train 符號訓練。
2. 從零訓出：
   - 3 seeds 的**股票專用邊界頭**（含可選的方向頭作為表徵/輔助）；
   - **段級形狀分類器**（up／down／range／mixed 拒絕類）；
   - **混合 DP 解碼器**（段分類分數 + 邊界頭分數 + 長度/段數先驗 + refine）。
3. 在 symbol-disjoint 的 dev/test 上，指標明確優於股票-only dense CNN+DP baseline，且不輸統一模型的 stock 表現太多。
4. 輸出獨立入口（訓練、預測、評估）與文件；不改動統一模型預設行為與成品。

### 2.2 非目標（本階段不做）

- 統一模型的改動或重訓（`data/labelled`、`artifacts/stage*` 保持不變）。
- ETF、指數、基金資料；混合資產模型。
- 可調「趨勢長度」參數（未來另行設計；先維持 fine GT）。
- 深度大模型（BiLSTM／Transformer）、外部資料（成交量目前 NAV CSV 沒有；後續再評估）。
- 改寫標注 GUI 或標注標準。
- 把股票資料回寫到統一 GT。

### 2.3 成功定義（Definition of Done）

- [ ] `data/stock/` 的 GT 通過 `validate_labels.py` 0 error；股票 split 記錄在檔且可重現（symbol-disjoint）。
- [x] 段級分類器、邊界頭、混合 DP 解碼器均有單元測試與端到端 smoke test；全套 `run_tests.bat` 通過。
- [ ] 三個模型成品存於 `artifacts/stock/`，含 metadata（seed、設定 hash、manifest hash、特徵版本）。
- [ ] 在 test 上報告完整指標（F1@0/1/2/5、MAE、段數比、逐日一致、A/US 分組、逐符號），達 §7 驗收門檻。
- [ ] 獨立預測入口可用（載入 `artifacts/stock/`，不讀統一模型）。
- [ ] 文件更新：本計劃進度、實驗紀錄、README 補充股票入口。

---

## 3. 方案 A 技術設計

### 3.1 總覽

```
NAV(log) 序列（T 交易日）
        │
        ├──► 段級形狀分類器 ──► 對候選區間 [s,e) 給出 P(up/down/range/mixed)
        │
        ├──► 邊界頭（逐日 CNN）──► 每日 edge 的 boundary probability B[t]
        │
        ▼
   混合 DP 拼段（覆蓋整窗、無空隙、up/down 最短 5 日、長度先驗、段數/邊界/分類分數）
        │
        ▼
   邊界 refine（±4 日內找 B 峰值；可開關）
        │
        ▼
   分段結果 [(start_date, end_date, up|down|range), ...]
```

核心責任分工：
- **段分類器**：回答「這個區間的形狀像哪種趨勢」，不直接決定端點；
- **邊界頭**：回答「哪裡像轉折點」；
- **DP**：在候選區間 + 邊界證據 + 先驗之間做全域取捨，保證分段合法。

### 3.2 資料切分（股票專用 split v3；2026-12-21 已凍結，v2 為前版）

- 新設定（放 `config.stock.toml`，不要重用主 config 的 `split.mode="md5"` 行為）：

```toml
[stock_split]
mode = "symbol"
seed = 20261218
ratios = [0.70, 0.15, 0.15]   # train/dev/test（按符號數）
stratify_by = "market"        # A 股／美股各自按比例分；確保兩邊都有 dev/test
base_file = "data/stock/split_v2.json"     # 舊 36 檔沿用 v2 的 symbol 分組
freeze_file = "data/stock/split_v3.json"   # v3 實際使用（48 檔、134 窗）
```

- 規則：
  1. 以股票代碼（symbol）為單位；同一 symbol 的所有窗口（已標＋未來標完的）自動落在同一 split。
  2. 先按市場（A 股：純數字；美股：字母）分層，再以固定 seed 決定 dev/test（可用 hash(symbol+seed) 排序）；train = 其餘。
  3. 每個 split 都要有 A 股與美股；37 檔時建議 train ≈ 25–27／dev ≈ 5–6／test ≈ 5–6。
  4. **test 符號一經凍結不可改**；只看一次最終結果；所有調參、特徵/權重選擇、早停都在 dev 或 train 內部 fold 做。
  5. 產出 manifest（每窗：symbol、market、start、end、split、標注檔 mtime/hash、trading days）；後續訓練/評估一律讀 manifest。
  6. 重疊窗口：同一 symbol 的不同窗口若期間重疊，不會造成跨 split 洩漏（已按 symbol 切），但訓練時仍標記重疊、必要時在 loss 降權，避免同一段重複計數。

工具：新增 `scripts/build_stock_manifest.py`（或 `trendseg/stock_split.py` 提供 `make_split`、`write_manifest`），測試 `tests/test_stock_split.py`。

### 3.3 段樣本生成（段級分類器訓練資料）

從 train 符號的 GT 分段生成候選樣本（不新增標注）：

1. **正樣本（up/down/range）**
   - 每個 GT 主段 `[s,e)` 取 1 個完整段樣本，類別 = 段標籤；
   - 可選增強：段內隨機子區間（min len 5，覆蓋 50–100% 段長）標同一類別；用 dev 驗證是否有益；
   - 避免把端點偏離 1–2 日的子區間標錯：端點在段內即可，精確端點交給邊界頭。
2. **硬負樣本（mixed 類）**
   - 取跨過至少一個 GT 邊界的區間（涵蓋 ≥2 個 GT 段；含 `down-range-down`、`up-range-up` 這類外觀接近單一趨勢的形狀）；
   - 與正樣本等量或按類別平衡取樣；
   - 目標類別 = `mixed`（第 4 類）表示「不是合法單一段」；DP 解碼不會選 mixed。
3. **長度分佈**
   - 訓練樣本長度覆蓋推論時的候選長度（用 train GT 段長分佈 + 均勻取樣補齊），避免分類器只認特定長度；
   - 記錄 train GT 的長度先驗（見 §3.6）。
4. **洩漏防護**
   - 只用 train 符號的段生成；dev/test 符號的段只用於評估；
   - 特徵標準化參數（若有）僅在 train 上 fit；
   - 生成資料存快取（`data/stock/.cache/segment_dataset_v1.npz` 或 `data/stock/.tmp/`），含 manifest hash 以便版本追蹤。

工具：新增 `scripts/build_segment_dataset.py`，輸出樣本表 + train/dev 切分；測試 `tests/test_segment_dataset.py`。

### 3.4 段級形狀分類器

#### 輸入區間特徵（只用區間內資料，無未來資訊）

對候選 `[s,e)`（L = e−s 個交易日）：
- `y_t = log(NAV_t)`；`path_k = (y_{s+...} − y_s)` 以固定 K=32 點等距重採樣（線性內插；保留淨方向資訊，不做振幅歸一化，避免 range/up 混淆）；
- 統計特徵（建議初版約 20–30 維）：
  - L（交易日數）、總對數報酬 `y_{e-1}−y_s`；
  - 每日對數報酬的均值、標準差、偏度（可選）、上漲日比例；
  - 線性回歸斜率（以 L 正規化）、R²、斜率 t 值；
  - 最大回撤（running max drawdown）、最大反彈（running min run-up）、
    drawdown 發生位置（相對區間比例）；
  - 最大單日漲/跌幅、報酬自相關（lag-1，可選）；
  - 區間內成交量（目前無，若將來有才加）。
- 特徵版本化（`feature_version` 寫入模型 metadata）；訓練/推論共用同一 `segment_features.extract_interval_features()`。

#### 模型

- **基線 A1**：sklearn `HistGradientBoostingClassifier`（4 類：up/down/range/mixed），特徵為上述統計 + path。快、可解釋、資料量小亦可用。
- **候選 A2**：小型 1D CNN/MLP（輸入重採樣 path + 統計特徵），若 A1 在 dev 受限制再評估；維持純 numpy 推論或儲存權重。
- 類別不平衡：class weight / 平衡取樣；報告每類 precision/recall/F1、混淆矩陣、mixed 判別 AUC。
- **校準**：在 dev（或 train 內部 holdout）做 temperature scaling / isotonic，輸出校準後 log-prob 給 DP；報告 reliability/ECE；訓練資料與推論候選分佈差異要在校準時考慮。
- 儲存：`artifacts/stock/segment_clf_seed{0,1,2}.pkl`（或 json+npz，依模型類型），metadata 記錄特徵版本、訓練樣本 manifest hash、參數。

工具：`trendseg/segment_features.py`、`trendseg/segment_model.py`、`scripts/train_stock_segment.py`；測試 `tests/test_segment_features.py`、`tests/test_segment_model.py`。

### 3.5 邊界頭（逐日 CNN，股票專用）

重用現有 dense CNN 架構（`trendseg/model.py`），但**完全在 `data/stock/` 上從零訓練**：

- 輸入特徵：沿用 `train_data.FEATURE_NAMES`（8 維，含 log NAV 等）；或若特徵版本有變再擴充。窗口 200 日、stride 20（可依股票窗口長度調），causal z-score、lookback 250（與現行部署一致）。
- 監督：
  - boundary head：GT 邊界以高斯軟標籤 σ=0.75 的 BCE（沿用現行最佳設定）；mask 規則沿用 `train_data.boundary_mask`（只算兩天都有標籤的 edge）；
  - direction head：逐日 3 類 CE（`dir_weight_mode="segment"`、class weights、ignore_band_days=1）作為表徵/輔助；混合解碼以 boundary 輸出為主，direction 輸出可用於 ablation 或 ensemble。
- 訓練：3 seeds；Adam lr 1e-3、weight decay 1e-4、batch 16、epochs 80、patience 8（沿用現行 `[train]`，可在 dev 調）；只在 train 符號上訓練，dev 符號早停/選模型。
- 輸出：`artifacts/stock/dense_seed{0,1,2}_params.npz`（即股票-only dense baseline，同時其邊界機率供混合 DP 使用）；metadata 含 manifest/config hash。
- 邊界評估：`eval.boundary_prf1`（tol 0/1/2/5）、邊界 MAE、正負樣本分佈/校準；與統一模型在 stock test 的表現比較（同 split 同口徑）。
- 注意：`config.stock.toml` 的 `bnd_target_sigma`、`bnd_weight`、`offset_aux_weight` 等鍵照抄自統一設定時要檢查是否全部適用；本階段先按現行最佳值（σ=0.75、bnd_weight=0.1）跑 baseline，不預先改。

工具：`scripts/train_stock_dense.py` 或重用 `scripts/run_stage2.py --config config.stock.toml`（若現有 script 不支援 config 參數，新增獨立入口，不要改統一預設）；測試 `tests/test_stock_dense.py`。

### 3.6 混合 DP 拼段

對窗內 T 個交易日，選一組 tile `[s_i, e_i)`（`s_0=0`、`e_{n-1}=T`、`s_{i+1}=e_i`），每 tile 類別 `c_i ∈ {up, down, range}`（mixed 不可選）。目標最大化：

```
Score = Σ_i [ log p_clf(c_i | s_i, e_i) + α · log p_len(L_i | c_i) − β_seg(c_i) ]
        + λ_b · Σ_{j=1..n-1} B(e_j)
        + λ_dir · (可選) 逐日方向頭分數
```

其中：
- `p_clf`：校準後的段分類器機率（mixed 類別不參與，或用來額外扣分）；
- `p_len`：train GT 段長分佈（平滑直方圖/參數分佈），避免分類器對長短區間機率尺度不一致；
- `B(e)`：邊界頭在切點 e（edge e−1）的分數；可選 raw 或 `decode.normalize_boundary_probs`（percentile 70–95）；λ_b 先在 dev 掃描（含 0）；
- `β_seg` / 段數先驗：若啟用，用 train GT 段密度（例如 stock train 段數/100 日）與 `seg_prior_weight` 控制；
- 約束：
  - `up/down`：`L ≥ min_len = 5`（讀 `[scale.main].min_len`，不要硬編碼）；
  - `range`：`L ≥ 1`（或依 `[labeling]`；一般無最短限制，長 range 允許）；
  - 長度上限 `L_max`：可設定（初版用 train GT 99.5 分位 + 餘量，或 full-T 作 fallback）；`O(T·L_max)`；
  - 覆蓋整窗、無空隙、無重疊；
- 遞迴：`dp[e] = max_{s, c} [ dp[s] + tile_score(s,e,c) + λ_b·B(e) ]`（e<T 才加邊界項；traceback 取最優分段）；
- 分數計算效能：對每個窗預先以向量化方式抽取區間特徵並批次送分類器，快取在記憶體；T 約 250–750、L_max 合理時可接受；若過慢，候選切點可限制為邊界頭 local-max 候選 + 所有日 fallback（需 ablation 確認不降指標）。
- 推論輸出：分段列表（start/end/label）；可選輸出各段的 `p_clf`、邊界分數、DP 分數供 debug。

工具：`trendseg/segment_decode.py`（獨立於統一 `decode.py`，避免影響既有模型）；測試 `tests/test_segment_decode.py`。

### 3.7 邊界 refine

- 若 `λ_b > 0` 且啟用 refine：對 DP 內部切點，在 `±4` 交易日（可設 `refine_band`，沿用現行最佳 4）內找 `B`（raw 或 normalize；dev 決定）最大位置；
- 限制：移動後仍滿足無重疊、順序、up/down ≥5 日；必要時 clamp；無法移動則保留 DP 切點；
- 作為 ablation 開關（refine on/off、band 2/4/6）；若 λ_b=0，refine 關閉。

### 3.8 校準、先驗與穩定性

- 段分類器：溫度縮放/等張校準（dev），報告 ECE、log loss；避免僅用 hard accuracy 選模型。
- 混合權重（λ_b、α、β 等）只在 dev 網格/隨機搜尋；冷啟動用 §7 的初始網格：
  - λ_b ∈ {0, 0.05, 0.1, 0.2, 0.5}；refine ∈ {off, on}；
  - λ_dir ∈ {0, 0.1}；seg prior weight ∈ {0, 0.5, 1.0}（視 dev 結果）。
- 多種子：dense 邊界頭 3 seeds；段分類器至少 3 seeds；推論平均 probability（soft voting）再解碼；報告單 seed 與 ensemble 的差異。
- 穩健性檢查：A／US 分組、逐符號分數、時間早/晚期、震盪/單邊市場窗口、短段多/長段多窗口。

---

## 4. 資料與標注計劃

### 4.1 資料里程碑

| 里程碑 | 目標 | 現況／行動 | 備註 |
|---|---|---|---|
| D0（已完成） | 隔離 `data/stock/` + `config.stock.toml` + 標注入口 | 已建立；目前 93 窗／36 檔（A 18／US 18） | 不動統一資料 |
| **D1（已完成）** | 原目標 68 窗／37 檔（12 檔新 A 股各 1 窗） | 12 檔新 A 股全部完成；實際 93 窗／36 檔、6,408 段；已凍結 split v1 並完成首次評估（commit `5320d26`） | 實際符號 36 檔（A 18／US 18） |
| **D2（已完成，2026-12-20）** | **90–110 窗／30–37 檔** | 已達 **107 窗／36 檔**、7,408 段（使用者宣告標完）；尚餘 25 窗未標（train 16／dev 4／test 5，全屬現有符號） | split v2 已建（沿用 v1 的 36 檔分組）；v2 全流程與 A/B 改進完成（test 第一次 0.7789、hpA 第二次診斷 0.7768） |
| **D3（已完成，2026-12-21）** | 新符號＋新時期，擴大 test 代表性 | 新增 12 檔（A 6／US 6）＋24 新窗，另補標 3 個舊符號窗口；總計 **134 窗／48 檔、9,443 段**；split v3 已凍結並完成 v3 全流程（test 一次 **0.7783**） | 尚餘非 v3 批的 22 個未標原始檔 |

### 4.2 標注規範（不變）

- 使用 `annotate_stock.bat`（寫 `data/stock/`）；維持現行 `labeling_spec.md` 細尺度標準：
  - up/down 最短 5 交易日（`[scale.main].min_len=5`）；range 依定義（`|log(NAV_end/NAV_start)| ≤ 0.05` 僅警告）；
  - 邊界盡量標在實際轉折；評估容忍 ±5 日；不需為方案 A 另標負樣本；
  - 每窗存檔前驗證（Ctrl+E）；標注檔格式維持 7 欄 CSV。
- 品質檢查（唯讀，先報告不改資料）：
  - 跑 `scripts/validate_labels.py`（stock config）看 0 error；
  - 可跑 `scripts/gt_rules_audit.py`（唯讀）統計規則違規；自動套用需另外取得同意，與統一 GT 的處理方式一致。
- 同步/備份：`scripts/sync_stock_data.py` 為一次性同步工具；之後股票標注直接在 `data/stock/`，不回寫主語料。

### 4.3 標注順序建議

1. 先完成 12 檔新 A 股各 1 窗（優先選與其他窗口不同的年代；A/US 平衡）。
2. 補第二窗口：優先尚未有 2 窗的符號；每個符號選**不重疊**時期（如 2010–2012、2020–2022、2023–2025）。
3. 保留一部分符號作 dev/test 使用的窗口不要刻意挑特別容易的；標注時不要看模型預測（盲標），避免確認偏誤。

---

## 5. 實作藍圖

### 5.1 新增／修改檔案（建議）

| 類型 | 檔案 | 用途 |
|---|---|---|
| 設定 | `config.stock.toml`（擴充） | 新增 `[stock_split]`、`[segment_model]`、`[stock_decode]`；保持 `[data]` 指 `data/stock/` |
| 切分 | `trendseg/stock_split.py`、`scripts/build_stock_manifest.py` | symbol-disjoint 分層切分、manifest 寫入/讀取、hash/meta |
| 特徵 | `trendseg/segment_features.py` | 區間形狀特徵抽取（重採樣 path + 統計）、特徵版本 |
| 分類器 | `trendseg/segment_model.py`、`scripts/train_stock_segment.py` | 段級分類器訓練/校準/儲存/推論 |
| 邊界頭 | `scripts/train_stock_dense.py`（或擴充 `run_stage2.py` 的 config 選項，保持統一預設不變） | 股票-only dense CNN + 邊界頭 3 seeds |
| 解碼 | `trendseg/segment_decode.py` | 混合 DP（段分類分數 + 邊界分數 + 長度/段數先驗）+ refine |
| 評估 | `scripts/eval_stock_model.py`（重用 `trendseg/eval.py` 指標） | 分容忍度、分市場、逐符號、逐 seed/ensemble、ablations 輸出 JSON/MD |
| 預測 | `scripts/predict_stock.py`（CLI）；`tools/predict_stock_gui.py`／`predict_stock_gui.bat`（GUI，已做） | 載入 `artifacts/stock/` 推論；不依賴統一模型 |
| 訓練入口 | `train_stock.bat`（可選） | 包裝上述訓練流程 |
| 產物 | `artifacts/stock/`（新目錄） | dense/boundary params、segment classifier、metadata、版本 |
| 測試 | `tests/test_stock_split.py`、`test_segment_dataset.py`、`test_segment_features.py`、`test_segment_model.py`、`test_segment_decode.py`、`test_stock_eval.py` | 單元測試 + 小型合成資料端到端 |
| 文件 | `docs/stock_model_results.md`、`docs/stock_{dev,test,segment,dense_baseline}_results.json` | 實驗紀錄、結果表、決策 |

### 5.2 建議 config 新增區段（草案，實際數字待 dev 調）

```toml
[stock_split]
mode = "symbol"
seed = 20261218
ratios = [0.70, 0.15, 0.15]
stratify_by = "market"
freeze_file = "data/stock/split_v3.json"   # v3 實際使用；v2 為歷史檔案

[segment_model]
n_path_points = 32
model = "hist_gbdt"          # 初版；可比較 "mlp"/"cnn"
include_subintervals = true
negative_ratio = 1.0         # mixed 負樣本 vs 正樣本比例
calibration = "temperature"  # dev 擬合
min_len = 5                  # 與 [scale.main].min_len 同步檢查

[stock_decode]
boundary_weight = 0.1        # 待 dev 掃描（含 0）
segment_prior_weight = 0.0   # 待 dev 掃描
length_prior_weight = 1.0
refine_band = 4
refine_score = "raw"
max_segment_len = 0          # 0=不限；若不限太慢再用分位數 cap
```

> 所有實際參數必須走 config，不硬編碼；新增代碼開頭即從 config 讀取並做一致性檢查（例如 `segment_model.min_len == scale.main.min_len`）。

### 5.3 建議命令（環境：conda `machine_learning`）

```powershell
# 設定股票 config
$env:TRENDSEG_CONFIG = "config.stock.toml"

# 品質檢查（唯讀）
python -X utf8 scripts/validate_labels.py --all

# 建立 v2 split + manifest（沿用 v1 的 symbol 分組；v1 為歷史檔案）
python -X utf8 scripts/build_stock_manifest.py --seed 20261218 --out data/stock/split_v2.json

# 股票-only dense + 邊界頭 baseline（3 seeds，示意 CLI，實際以新 script 為準）
python -X utf8 scripts/train_stock_dense.py --seed 0 --model-out artifacts/stock/dense_seed0_params.npz --i-know-this-trains
python -X utf8 scripts/train_stock_dense.py --seed 1 --model-out artifacts/stock/dense_seed1_params.npz --i-know-this-trains
python -X utf8 scripts/train_stock_dense.py --seed 2 --model-out artifacts/stock/dense_seed2_params.npz --i-know-this-trains

# 段級分類器（3 seeds）
python -X utf8 scripts/build_segment_dataset.py --manifest data/stock/split_v2.json
python -X utf8 scripts/train_stock_segment.py --seed 0 --out artifacts/stock/segment_clf_seed0
# ... seed 1, 2

# 混合解碼 / 評估（dev 調參、test 最後一次）
python -X utf8 scripts/eval_stock_model.py --split dev --manifest data/stock/split_v2.json --out docs/stock_dev_results.json
python -X utf8 scripts/eval_stock_model.py --split test --manifest data/stock/split_v2.json --out docs/stock_test_results.json

# 測試
run_tests.bat
```

---

## 6. 訓練與實驗流程

### Phase 0：環境/資料檢查（已完成 2026-12-20）
- 確認 `config.stock.toml` 的 `[data]` 全部指 `data/stock/`；`TRENDSEG_CONFIG` 生效；`data/stock/labelled` 107 窗（截至 2026-12-20）。
- 跑 `validate_labels.py`（stock config）0 error。
- 建立/確認 `artifacts/stock/`、`data/stock/.cache/`。

### Phase 1：Split v1 + 股票-only dense baseline（已完成 2026-12-20）
1. 建立 `stock_split` v1（凍結；寫入 `data/stock/split_v1.json` 與 manifest）。
2. 訓練股票-only dense CNN 3 seeds（boundary head + direction head）並評估：
   - dense baseline 指標：F1@0/1/2/5、MAE、段數比、逐日一致、A/US 分組；
   - 輸出 `docs/stock_dense_baseline.md/json`。
3. 評估目前統一模型（可選）在**同一 stock split** 的表現（只載入、不重訓），作參考對照。
4. 檢查：若股票-only dense baseline 與統一模型差距大，先做誤差分析（GT 分佈、段數、A/US），再進 Phase 2。
- **結果**：split v1 train 24 檔／64 窗、dev 6 檔／13 窗、test 6 檔／16 窗；dense baseline dev F1@5 0.7305、test 0.7759（dir_only，3 seeds 集合）。

### Phase 2：段級分類器（已完成 2026-12-20）
1. 生成 segment dataset（正樣本 + mixed 負樣本 + 長度覆蓋）；保存分佈報告（每類數量、長度分佈、每符號樣本數）。
2. 訓練 A1（HistGBDT）基線；在 train 內部 CV / dev 上評估：
   - 4 類混淆矩陣、macro-F1、per-class P/R/F1；
   - mixed 拒絕門檻/AUC；
   - 校準（ECE、reliability）；
   - 與簡單啟發式（如只看總報酬分類）比較。
3. 視需要比較 A2（MLP/CNN path）；只保留 dev 較佳且模型小、推論快的版本。
4. 產生 `artifacts/stock/segment_clf_seed*` 與 metadata；記錄特徵版本、訓練 manifest hash。
- **結果**：HistGBDT 3 seeds（seed 0–2）；dev acc 0.690、macro-F1 0.691、mixed AUC 0.800、溫度 T=1.532；class F1 up 0.773／down 0.759／range 0.523／mixed 0.707。

### Phase 3：混合 DP 解碼（已完成 2026-12-20）
1. 實作 `trendseg/segment_decode.py`：分段 DP + constraints + refine；先用合成資料/現有 eval 測 legal 分段。
2. 在 dev 上做少量網格：
   - λ_b、length prior weight、seg prior weight、refine on/off、max length；
   - 個別窗 debug：分類器分數分佈、mixed 比例、DP 選段 vs GT；
   - 重點檢查使用者提出的 `down-range-down` 這類例子：短設定應該切成 2 段 down（中間 range），長設定/粗化才合併；本階段維持 fine GT，DP 選擇應該尊重標注。
3. 與 dense baseline 比較；做 ablation：
   - 只用段分類器（λ_b=0）；
   - 只用邊界頭 + 規則/舊 decode（如可重用）；
   - 段分類器 + 邊界頭 + DP + refine（主方案）；
   - 特徵 ablation、負樣本 ablation、校準 ablation、ensemble seeds。
4. 只在 dev 選定一組配置；**test 最後評估一次**，寫 `docs/stock_test_results.json`。
- **結果**：dev 選參 boundary_weight=1.0、class_score_scale=length、length_prior_weight=0、segment_penalty=-4.0、direction_weight=0.5、merge_short_span=2、candidate_top_k=100；dev F1@5 0.7324、test F1@5 0.7249（dense baseline 0.7759；未達門檻）。dev 掃描紀錄見 §9.3／`docs/stock_model_results.md`。

### Phase 4：穩健化與獨立入口（CLI 與股票版 GUI 已完成）
- 3 seeds 全流程重現（固定 seed、記錄 manifest/config hash）。
- 寫 `scripts/predict_stock.py` / `predict_stock.bat`：輸入股票代碼+日期或 CSV，載入 `artifacts/stock/`，輸出分段（txt/json/csv）與圖（可重用現有 predict GUI 繪圖元件，但參數/模型獨立）。
- 如使用者要求圖形介面：新增股票版預測窗（不覆蓋統一 `predict_gui.py` 的預設）；可先做 CLI。
- README 與 docs 更新；git 保持清晰 commit。
- **進度**：`scripts/predict_stock.py` CLI 已完成並 smoke test（本地 CSV）；股票版 GUI `tools/predict_stock_gui.py`／`predict_stock_gui.bat` 已完成，走勢圖顯示視窗縮放／平移、鼠標移到 NAV 線顯示當日價格，`--selftest` 63 checks、`tests/test_predict_stock_logic.py` 8 checks；README／README.en、`docs/stock_model_results.md` 已更新。`train_stock.bat` 仍未做（可選）。

---

## 7. 評估指標與驗收門檻

### 7.1 指標（全部在 symbol-disjoint test 上，另列 A/US 分組）

| 指標 | 定義/來源 | 方向 |
|---|---|---|
| 邊界 F1 @ tol 0,1,2,5 日 | `eval.boundary_prf1` / `match_boundaries` | 越高越好 |
| 邊界 MAE（配對切點日距） | 對應邊界位置平均絕對差 | 越低越好 |
| 逐日方向一致率 | `eval.direction_agreement`（排除金標 NA） | 越高越好 |
| 段數比（pred/gold） | `eval.segment_count_ratio` | 越接近 1 越好（避免系統性少段/多段） |
| 段級分類器指標 | 4 類 macro-F1、per-class P/R/F1、mixed 拒絕 AUC、ECE | 越高越好/校準好 |
| 逐符號/分市場/分時期 | 分組 aggregate | 不得有單一市場/型態崩潰 |
| 隨機種子變異 | 3 seeds 個別與 ensemble 均值 ± 標準差 | 報告穩定性 |

- 主要看 **邊界 F1@±5 的窗口宏觀平均（macro）** 與逐日一致率、段數比；同時必須看 F1@0/±1/±2 與 MAE，避免只迎合 ±5 容忍。
- 現有 `eval.aggregate`/`evaluate_all` 已能輸出 boundary_f1_macro、median_day_agreement、mean_count_ratio；股票評估腳本沿用相同口徑以便比較。
- 與人工天花板（`docs/stock_ceiling_results.md`：10 窗盲標人工 vs GT F1@5 0.7738）只作參考，不拿來調參；因為窗集合不同。

### 7.2 建議驗收門檻（暫定，Phase 1 baseline 後鎖定）

- **資料門檻**：stock GT `validate_labels.py` 0 error；split 無 symbol 洩漏；manifest 可重建。
- **分類器門檻**：dev 4 類 macro-F1 明顯高於多數類基線；mixed 類 recall ≥ 0.7（初步）；ECE 低於未校準；特徵/模型可重現。
- **端到端門檻（test）**：
  - 邊界 F1@±5 ≥ 股票-only dense baseline **+0.02（絕對值）**（同 split、同 seed 協議）；
  - 邊界 F1@±5 先驗目標 ≥ 0.65（若 baseline 已接近/超過則改為 ≥ baseline +0.02）；
  - 逐日方向一致率 ≥ baseline，且 A/US 任一市場不得比 baseline 退步 >0.05；
  - 段數比落在 0.85–1.15（或明顯比 baseline 更接近 1）；
  - 段級分類器 + DP 的錯誤分析顯示主要錯誤可解釋（邊界 ±1–2 日、range/trend 混淆、少數符號等）。
- **流程門檻**：全套測試通過、無修改統一模型成品/資料、無 test 調參、成品 metadata 完整。
- **2026-12-20 首次評估結果（v1，93 窗）**：test F1@5 hybrid 0.7249 vs dense baseline 0.7759（未達 +0.02 門檻）；test F1@5 0.7249 ≥ 0.65（達）；方向一致 0.7270 < baseline 0.7700（未達）；段數比 0.841（未進 0.85–1.15）。完整結果見 `docs/stock_model_results.md`。
- **2026-12-20 v2 評估結果（107 窗）**：baseline hybrid 第一次 test F1@5 **0.7789** vs dense **0.7780**（+0.0009，未達 +0.02）；A/B 後最終 hpA 第二次 test 診斷 **0.7768**（−0.0012，未達 +0.02；hpA dev 0.7757）。hpA ≥0.65（達）；方向一致 0.7785 ≥ baseline 0.7674（達）；A/US 市場 F1 差異 −0.0069／+0.0120（皆未退步 >0.05）；段數比 0.947（達）；MAE 1.130 < baseline 1.324（達）；分類器 mixed recall 0.628（未達初步 0.7）、ECE 0.1095→0.0232 達標。test 已二次使用。完整結果見 `docs/stock_model_results.md`。
- **2026-12-21 v3 評估結果（134 窗）**：test F1@5 hybrid **0.7783** vs dense seed0 **0.7777**（+0.0006，未達 +0.02）；dev 0.7713 vs 0.7639（+0.0074）。F1@5 ≥0.65 達；方向 0.7848 vs 0.7812 達；A/US 市場 hybrid/dense：A 0.7573/0.7593（−0.0020）、US 0.7964/0.7935（+0.0029），皆未退步 >0.05；段數比 1.004 達；MAE 1.213 vs 1.350 達；分類器 mixed recall 0.608 未達初步 0.7、ECE 0.1043→0.0264 達標。v3 test 只評估一次。完整結果見 `docs/stock_model_results.md`。

---

## 8. 開發里程碑與時間估計

| 順序 | 工作 | 產出／驗證 | 預估（可並行） |
|---:|---|---|---|
| 0 | 資料隔離（已完成） | `config.stock.toml`、`data/stock/`、`annotate_stock.bat` | 完成 |
| 1 | 使用者補 12 檔 A 股各 1 窗 | **68 窗／37 檔**；`validate_labels.py` 0 error | 標注時間為主（每窗約 15–60 分鐘，視長度） |
| 2 | split v1 + manifest | `data/stock/split_v1.json`；測試 | 0.5–1 天 |
| 3 | 股票-only dense baseline 3 seeds | `artifacts/stock/dense_seed*`；baseline 報告 | 1–2 天（訓練與評估） |
| 4 | 段樣本生成 + 段級分類器（A1/A2） | 分類器、混淆矩陣、校準報告 | 2–3 天 |
| 5 | 混合 DP + refine | `segment_decode.py`、合法分段測試 | 1–2 天 |
| 6 | dev 調參 + ablation | 實驗紀錄、決策 | 2–3 天 |
| 7 | test 評估 + 誤差分析 | test 結果、是否達門檻 | 0.5–1 天 |
| 8 | 使用者在 D1 後繼續補 D2 資料 | 90–110 窗 | 與 2–7 可交錯（注意新窗口可能屬 test 符號，只用於最終評估，不看） |
| 9 | 獨立預測入口、文件、commit | `predict_stock.bat`、README | 1–2 天 |

> 標注與模型開發可並行：D1 完成後先凍結 split v1 跑 baseline/POC；D2 新增窗口只加入對應 split（切勿讓人工依模型結果挑窗）。

**2026-12-20 進度**：里程碑 0–7、9 已完成，v2 重跑與 A/B 改進亦完成（隔離、split v1→v2、dense baseline、段分類器、混合 DP、dev 調參、hpA_deep、test 診斷、CLI／文件）；里程碑 1（D1）93 窗達標；**里程碑 8（D2）已完成**：使用者宣告標完 107 窗（尚餘 25 窗未標），split v2 已建（保留 v1 symbol 分組）並重跑 2–7；v2 baseline test F1@5 hybrid 0.7789 vs dense 0.7780（+0.0009），hpA test 診斷 0.7768（−0.0012），皆未達 +0.02，其餘端到端門檻達標。

**2026-12-21 進度**：v3 已完成（134 窗／48 檔、split v3、ext12 特徵、dense seed0＋range weight 1.2、段分類器 hpA/1.6、dev-only 調參、test 一次、文件更新）；test F1@5 hybrid **0.7783** vs dense seed0 **0.7777**（+0.0006，未達 +0.02），dev 0.7713 vs 0.7639。

---

## 9. 測試計劃

### 9.1 單元測試（tests/）

- `test_stock_split.py`：固定 seed 可重現；symbol 不跨 split；A/US 分層覆蓋；同 symbol 多窗口同 split；freeze 檔案不可被正常流程改動；manifest 欄位完整。
- `test_segment_dataset.py`：正樣本類別正確；mixed 負樣本確實跨邊界；不含 dev/test 符號；長度分佈與 mask 正確；空資料/短段不 crash。
- `test_segment_features.py`：特徵只依賴區間內資料；重採樣/短段/零波動/缺值處理；方向符號正確（上漲總報酬>0）；特徵維度/版本一致。
- `test_segment_model.py`：訓練可重現（固定 seed）；儲存/載入一致；機率校準輸出範圍/正規化；mixed 類別可預測；不依賴 dev/test。
- `test_segment_decode.py`：
  - 分段必覆蓋整窗、無重疊、無空隙、up/down ≥5；
  - 手動構造分數驗證 DP 最優（小 T 窮舉比對）；
  - 邊界項/段數先驗/長度先驗開關；
  - refine 不會產生非法分段（min_len、順序、端點）；
  - T 較大時效能可接受。
- `test_stock_eval.py`：與 `trendseg/eval.py` 口徑一致；分組統計正確；JSON 結構完整。
- 既有測試全套不可回歸（`run_tests.bat`）。

### 9.2 端到端 smoke test

- 合成小資料（2–3 個符號、短窗口）走完：split → dataset → 段模型 → dense → DP → eval，確認無錯誤且輸出格式正確。
- 已用 134 窗（split v3）跑完最終真實流程（Phase 1–4，見 §9.3）；v1／v2 歷史結果與 v3 結果並列。

---

## 9.3 執行結果（2026-12-20）

**v1（93 窗，歷史）**
- 資料：93 窗／36 檔、6,408 段、66,998 交易日；validate 0 error。
- split v1（`data/stock/split_v1.json`）：train 24 檔／64 窗、dev 6 檔／13 窗、test 6 檔／16 窗。
- dense baseline（3 seeds，dir_only）：dev F1@5 0.7305、test **0.7759**（macro 0.7734、方向 0.770、段數比 1.065、MAE 1.318）。
- 方案 A hybrid（3 seeds 集合，dev 選參）：dev F1@5 **0.7324**、test **0.7249**（macro 0.7260、方向 0.727、段數比 0.841、MAE 1.188）。
- 門檻檢核：test 未達「≥ baseline+0.02」、方向一致率低於 baseline、段數比 0.841 未進 0.85–1.15；方案 A 未證明優於 dense baseline。
- 分段分類器（HistGBDT seed 0–2）：dev acc 0.690、macro-F1 0.691、mixed AUC 0.800（溫度校準 T=1.532）。

**v2（107 窗，2026-12-20 完成）**
- 資料：107 窗／36 檔、7,408 段、77,146 交易日；validate 0 error、4,197 warn。
- split v2（`data/stock/split_v2.json`，保留 v1 symbol 分組）：train 24 檔／74 窗、dev 6 檔／15 窗、test 6 檔／18 窗。
- dense baseline（3 seeds，dir_only，重訓）：dev F1@5 0.7529、test **0.7780**（macro 0.7741、方向 0.7674、段數比 1.085、MAE 1.324）。
- 方案 A hybrid（baseline，3 seeds 集合，dev 選參）：dev F1@5 **0.7729**、第一次 test **0.7789**（macro 0.7764、方向 0.7762、段數比 0.944、MAE 1.128）。
- 方案 A hybrid（最終 hpA_deep）：dev F1@5 **0.7757**、第二次 test 診斷 **0.7768**（macro 0.7747、方向 0.7785、段數比 0.947、MAE 1.130）。
- 門檻檢核：hpA dev 達 +0.0228；test 第一次 +0.0009、第二次 −0.0012 未達「≥ baseline+0.02」；F1@5 ≥0.65、方向、段數比、A/US 市場、MAE 皆達標；分類器 mixed recall 0.628 未達初步 0.7。dev 調參（含 A/B：融合、候選聯集、段數 prior、66 維特徵、正規化路徑、hard-negative、集成、其他 HP）只有 hpA_deep 勝出（dev 0.7757），第二次 test 診斷未見泛化；test 已二次使用。
- 分段分類器（HistGBDT hpA_deep，`class_weight_mult=[1,1,1.6,1]`）：dev acc 0.674、macro-F1 0.688、mixed AUC 0.797、mixed recall 0.628、ECE 0.1095→0.0232（T=1.643）。
- 檔案：`config.stock.toml`、`trendseg/stock_common.py`、`stock_split.py`、`stock_eval.py`、`segment_features.py`、`segment_dataset.py`、`segment_model.py`、`segment_decode.py`、`scripts/build_stock_manifest.py`、`build_segment_dataset.py`、`train_stock_dense.py`、`train_stock_segment.py`、`eval_stock_model.py`、`predict_stock.py`、`tests/test_segment_*.py`、`tests/test_stock_*.py`、`artifacts/stock/`、`docs/stock_*_results.json`、`docs/stock_dense_baseline.json`、`docs/stock_model_results.md`。
- 已完成：股票版圖形預測 GUI（`tools/predict_stock_gui.py`／`predict_stock_gui.bat`）；未做：v3 重跑（test 已二次使用，需待新資料／另立 split v3）、剩餘 25 窗補標。

**v3（134 窗，2026-12-21 完成）**
- 資料：134 窗／48 檔（A 24／US 24）、9,443 段、96,979 交易日；validate 0 error、5,441 warn。
- split v3（`data/stock/split_v3.json`）：train 28 檔／82 窗（5,751 段）、dev 10 檔／24 窗（1,659 段）、test 10 檔／28 窗（2,033 段）。
- 特徵：`[features].names` 新增 12 維 ext12；dense 輸入 8→12 維，舊 8 維模型仍可載入前綴。
- dense seed0（dir_only、ext12、`class_weight=[1,1,1.2]`）：dev F1@5 **0.7639**、test **0.7777**（macro 0.7761、方向 0.7812、段數比 0.991、MAE 1.350）；3-seed ensemble dev 0.7576 較差，未採用。
- 方案 A hybrid（dense seed0＋分類器 seed0＋zigzag/extrema 候選解碼）：dev F1@5 **0.7713**（macro 0.7705、方向 0.7570、段數比 1.052、MAE 1.194）；第一次、也是唯一一次 v3 test **0.7783**（macro 0.7769、方向 0.7848、段數比 1.004、MAE 1.213）。
- 門檻檢核：dev +0.0074；test +0.0006 未達「≥ dense+0.02」；F1@5 ≥0.65、方向、段數比、A/US 市場、MAE 皆達標；分類器 mixed recall 0.608 未達初步 0.7。test 已使用一次，後續改進須另立 split v4。
- 解碼設定：`boundary_weight=4.0`、`direction_weight=7.0`、`segment_penalty=-7.0`、`merge_short_span=2`、`candidate_top_k=75`、`candidate_quantile=0.85`、`candidate_zigzag_threshold=0.04`、`candidate_extrema_window=5`、class bias (0, −0.3, +0.4)、`refine_band=0`。
- 段分類器（HistGBDT HP hpA、`class_weight_mult=[1,1,1.6,1]`）：dev acc 0.666、macro-F1 0.690、mixed AUC 0.788、mixed recall 0.608、ECE 0.1043→0.0264（T=1.565）。
- 產物：`artifacts/stock/` 僅 seed0；baseline 3-seed 備份在 `artifacts/stock/v3_baseline_3seed/`；結果 JSON 在 `docs/stock_dev_results.json`、`docs/stock_test_results.json`、`docs/stock_segment_results.json`、`docs/stock_dense_final_v3.json`；版本副本 `docs/stock_*_v3.json`；v3 baseline 在 `docs/v3_baseline_3seed/`。
- 文件：`docs/stock_model_results.md`（v3 完整報告）、`docs/stock_batch_v3_plan.md`、README／README.en.md、本計劃更新。
- 未採用（dev 無改善或較差）：3-seed dense ensemble、class range weight 1.4/1.5、classifier weight 1.4/1.8、class bias／boundary 組合、boundary skip/extra bonus、dense 多模型 blend、ext2 20 維特徵、relabel 後段分類器。

## 10. 風險與對策

| 風險 | 影響 | 對策 |
|---|---|---|
| 標注量不足／A 股符號偏少 | 泛化與 test 可信度低 | D1→68 窗/37 檔、D2→90–110 窗；符號分層；先小規模 POC 再決定補標 |
| GT 邊界容忍 ±5 日、標注主觀性 | 模型過度擬合邊界/上限 | 軟邊界標籤、分 tolerance 指標、盲標天花板參考、誤差分析、維持標注規範 |
| 段與段之間的 range/趨勢定義模糊 | 分類器混亂 | 特徵保留淨位移與震盪特徵、negative 涵蓋 down-range-down、dev 看混淆矩陣、必要時報告 GT 檢討 |
| 候選區間分數尺度不一 / 長度偏差 | DP 偏好某種長度或段數 | 長度先驗、校準（溫度/等張）、train/dev 分離調參、段數比監控 |
| 邊界頭與段分類器衝突 | 解碼不穩定 | DP 聯合目標 + dev 掃 λ_b/λ_dir；ablation 只用分類器/只用邊界；refine 前後比較 |
| 特徵洩漏（用未來或 dev/test） | 虛高指標 | 特徵只用區間內資料；統計標準化只在 train fit；symbol split 與 manifest hash |
| 計算慢（T² 候選、多 seed） | 開發/推論時間 | 向量化特徵、快取區間分數、L_max/candidate pruning；小模型優先 |
| 同符號窗口重疊、重複計數 | 評估偏樂觀/訓練偏重複 | symbol split 保證無跨 split；標記重疊窗口、必要時 loss 降權 |
| 與統一模型程式碼互相影響 | 回歸 | 股票功能新增模組/scripts/設定，共享模組改動需 opt-in + 全套測試；不寫入統一資料/artifacts |
| A/US 市場差異 | 一邊好一邊差 | 分層 split、分市場報告與誤差分析、必要時市場條件特徵（先不做） |
| 盲目追數據量 | 時間成本 | 以 dev 學習曲線/誤差分析決定是否繼續標；優先補符號多樣性與難例 |

---

## 11. 未來擴充（不在本階段）

1. **可調趨勢長度參數（先前暫緩）**：待方案 A 混合模型穩定後，再由 fine GT 程式粗化生成多尺度 GT、shared encoder + scale conditioning 或尺度專用解碼；之前已分析四方案（改 decode / coarsening GT / 分尺度模型 / 重標）。
2. 成交量或其他特徵（需先有資料來源）。
3. 更精細的邊界模型（端點偏移頭、變化點候選融合）——若方案 A 混合仍邊界不足再評估。
4. 圖形化股票預測介面與標注/預測整合。

---

## 12. 附錄

### 12.1 主要參考文件

- `docs/ml_training_architecture.md`：統一模型架構/介面契約
- `docs/asset_split_eval.md`：資產切分評估
- `docs/gt_rules_apply.md`：GT 粒度規則稽核/套用
- `docs/stock_ceiling_results.md`、`docs/stock_ceiling_threeway_after.json`、`docs/stock_ceiling_threeway.json`：股票盲標上限/三向比較
- `docs/gt_ceiling_results.md`：GT 上限方法
- `docs/error_analysis_2026-12-14.md`：錯誤分析
- `docs/feature_ext_results.md`：特徵擴充實驗（amp/ext 等未採納原因）
- `docs/decode_prior_index.md`、`docs/deploy_dir_only_compare.md`：解碼/邊界權重實驗
- `docs/stock_label_plan.md`：股票標注計畫（舊版，以本計劃 §4 為準）
- `config.stock.toml`、`labeling_spec.md`

### 12.2 名詞

- **段 / tile**：連續交易日區間，標籤 up/down/range。
- **edge**：第 t 日與第 t+1 日之間的位置；邊界頭對每個 edge 輸出邊界機率。
- **mixed**：候選區間跨過 GT 邊界、涵蓋不只一個段；屬負樣本/拒絕類。
- **DP**：動態規劃；此處指在整窗上選擇不重疊覆蓋的分段以最大化總分。
- **refine**：解碼後在切點附近 ±N 日重新移動到邊界分數峰值。
- **symbol-disjoint split**：同一股票代碼的所有窗口只出現在一個 split。

### 12.3 快速檢查清單（開始開發前）

- [x] `config.stock.toml` 的 `[data]` 路徑正確；`TRENDSEG_CONFIG` 已設定。
- [x] `data/stock/labelled` 驗證 0 error；目前 134 窗／48 檔。
- [x] 12 檔新 A 股已補完；split v1／v2 保留，split v3 已凍結（`data/stock/split_v3.json`；48 檔、134 窗）。
- [x] `artifacts/stock/` 為新目錄，不覆蓋統一模型；最終只保留 seed0，v3 baseline 備份在 `artifacts/stock/v3_baseline_3seed/`。
- [x] 新增測試／評估腳本，不影響既有 `run_tests.bat`（全套 38 檔；v3 收尾再驗）。
- [x] v3（2026-12-21）：134 窗／48 檔已標並 validate；split v3 凍結、ext12 特徵、dense seed0、段分類器、dev-only 調參、最終 test 一次（0.7783 vs dense 0.7777）、文件與備份完成。
- [x] 股票版 GUI／`predict_stock_gui.bat`（走勢圖顯示視窗縮放／平移、鼠標移到 NAV 線顯示當日價格；`--selftest` 63 checks；`tests/test_predict_stock_logic.py` 8 checks）
- [x] v3 前置批（2026-12-20）：新增 12 檔新個股＋24 個新窗口（含 2005–2007／上市早期＋2023–2025）已抓到 `data/stock/non_labelled/`；預分配 `split_v3_plan.json` 待標；`extend_split` 與 `prepare_stock_batch.py` 完成，`tests/test_stock_split.py` 70 checks 通過。
- [ ] 尚餘 22 個既有符號未標原始檔；若要再擴大資料／評估，需另立 split v4（v3 test 已使用，不可重複選參）。
