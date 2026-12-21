# 個股專用模型（方案 A：段級分類器＋邊界頭＋混合 DP）v2 結果報告

日期：2026-12-20。設定檔：`config.stock.toml`；資料：`data/stock/`（與統一模型完全隔離）。
計劃書：`stock_trend_plan.md`。前一版（split v1）報告保留在 git 歷史，對應資料檔 `docs/stock_*_v1.json`。

## 1. 資料與 split v2

- `data/stock/labelled`：**107 窗／36 檔**（A 股 18、美股 18），共 **7,408 段**、77,146 交易日；
  `validate_labels.py data/stock/labelled`（`TRENDSEG_CONFIG=config.stock.toml`）→ **0 error**、4,197 warn（皆 `short_advice`/`too_many` 提示）。
- `data/stock/non_labelled` 尚餘 25 窗，無新符號。
- split v2：`scripts/build_stock_manifest.py` 依 v1 已凍結的 36 檔 symbol 分組，把新標窗口歸入原 split（symbol-disjoint，A/US 各按 70/15/15 分層，seed 20261218；`freeze_file=data/stock/split_v2.json` 指向延續自 v1 的分組）：

| split | 檔數 | A／US 窗 | 窗口 | 段數 | 交易日 |
|---|---:|---|---:|---:|---:|
| train | 24 | 39／35 | 74 | 5,130 | 53,631 |
| dev | 6 | 7／8 | 15 | 1,001 | 10,816 |
| test | 6 | 9／9 | 18 | 1,277 | 12,699 |

- dev 符號：002415、600309、601899、CRM、TSLA、UNH；test 符號：600030、601088、601318、AAPL、AMZN、PG（與 v1 相同）。
- 段資料集 `data/stock/.cache/segment_dataset_v2.npz`（shape_v1，49 維）：train 28,762 樣本（full 5,083／sub 9,298／mixed 14,381；類別 up 4,161／down 3,781／range 6,439／mixed 14,381），dev 5,578 樣本；dev 混入 20% 非 train 符號候選區間作 mixed，分組為四類。

## 2. v2 實作差異

- **分類器**：`[segment_model].class_weight_mult = [1.0, 1.0, 1.6, 1.0]`，sample weight = `length / (4 × class_count) × mult`；A/B 改進階段以 dev 選定 HP `max_iter=450, learning_rate=0.045, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=2.0`（hpA_deep），3 seeds 結果相同。dev 溫度 T=1.643、accuracy 0.6735、macro-F1 0.6880、mixed AUC 0.7973；class F1：up 0.774、down 0.769、range 0.532、mixed 0.677；mixed recall 0.628；ECE 0.1095 → 0.0232（`docs/stock_segment_results.json`）。
- **dense baseline**：股票-only `train_stock_dense.py` 3 seeds 重訓（與統一模型同架構、causal zscore、segment 損失），`artifacts/stock/dense_seed{0,1,2}_params.npz`（`docs/stock_dense_baseline.json`）。
- **混合 DP**：`trendseg/segment_decode.py` 新增 `class_bias_up/down/range`（在段分類器平均 log 機率上逐類加偏置後才做長度乘數與正規化）；候選切點＝邊界頭前 K 名＋local maxima＋分位數＋dense 解碼切點（重疊者以 `merge_short_span` 合併）。
- **最終解碼設定**（`config.stock.toml [stock_decode]`，dev 選定）：`boundary_weight=4.0`、`boundary_norm=percentile 70/95`、`class_score_scale=length`、`length_prior_weight=0`、`segment_penalty=-4.0`、`segment_prior_weight=0`、`direction_weight=2.0`、`refine_band=0`、`refine_score=raw`、`merge_short_span=3`、`candidate_top_k=50`、`candidate_local_max=true`、`candidate_quantile=0.85`、`class_bias_up=0.0`、`class_bias_down=-0.3`、`class_bias_range=0.4`；其餘維持預設（`max_segment_len=0`、`range_min_len=1`）。
- 推論入口：`scripts/predict_stock.py`（CLI，`--code/--start/--end` 或 `--csv`）；`tools/predict_stock_gui.py`／`predict_stock_gui.bat`（GUI，預設載入 `artifacts/stock/` 的 3 seeds、顯示 dense／段分類器混合結果，支援股票代碼或 CSV、NAV／log(NAV) 顯示切換、λ_b 重新解碼、匯出；`--selftest` 43 checks）。

## 3. 最終結果（dev 選參；test 曾評估兩次，第二次僅為 post-selection 診斷）

| split | 模型 | F1@0 | F1@2 | **F1@5** | macro@5 | 方向一致 | 段數比 | MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev（15 窗） | hybrid（v2 baseline 設定） | 0.2678 | 0.7016 | **0.7729** | 0.7716 | 0.7493 | 1.014 | 1.076 |
| dev（15 窗） | hybrid（最終 hpA_deep） | 0.2732 | 0.7044 | **0.7757** | 0.7749 | 0.7520 | 1.011 | 1.066 |
| dev（15 窗） | dense baseline（dir_only） | — | — | **0.7529** | 0.7505 | 0.7449 | 1.134 | 1.263 |
| test（18 窗） | hybrid（v2 baseline，第一次 test） | 0.2611 | 0.7048 | **0.7789** | 0.7764 | 0.7762 | 0.944 | 1.128 |
| test（18 窗） | hybrid（最終 hpA，第二次 test 診斷） | 0.2556 | 0.7037 | **0.7768** | 0.7747 | 0.7785 | 0.947 | 1.130 |
| test（18 窗） | dense baseline（dir_only） | — | — | **0.7780** | 0.7741 | 0.7674 | 1.085 | 1.324 |

- 分市場（test F1@5／方向一致率）：最終 hybrid A 0.7496／0.754、US 0.8037／0.803；v2 baseline hybrid A 0.7481／0.7543、US 0.8090／0.7980；dense A 0.7565／0.7395、US 0.7917／0.7952（dense 以逐窗結果平均，hybrid 見 JSON `by_market`）。
- dev：hpA 比 dense 高 **+0.0228**（v2 baseline +0.0200）；test：第一次 baseline 高 **+0.0009**，第二次 hpA 為 **−0.0012**（未達 +0.02）。hpA 方向一致率高 +0.0111、段數比更接近 1、MAE 低 0.194。
- 完整 JSON：`docs/stock_dev_results.json`、`docs/stock_test_results.json`（最終 hpA）；版本副本 `*_v2.json`（v2 baseline 設定）、`*_v2_hpA.json`（hpA）、`*_v1.json`；`docs/stock_dense_baseline.json`、`docs/stock_segment_results.json`；v2 baseline 備份 `docs/stock_*_v2_baseline.json`、`docs/stock_dense_baseline_v2.json`。

## 4. 是否符合計劃門檻（§7.2）

| 條件 | 結果 |
|---|---|
| test F1@5 ≥ dense baseline +0.02 | **未達**（hpA 0.7768 vs baseline 0.7780，差 −0.0012；第一次 test 0.7789 差 +0.0009 亦未達） |
| test F1@5 ≥ 0.65 | 達到（0.7768） |
| 方向一致率 ≥ baseline | 達到（0.7785 vs 0.7674） |
| A/US 任一市場 F1 不比 baseline 退步 >0.05 | 達到（A −0.0069、US +0.0120；皆未退步 >0.05） |
| 段數比 0.85–1.15 | 達到（0.947） |
| 分類器 dev macro-F1 高於多數類基線、ECE 低於未校準 | 達到（macro-F1 0.688、ECE 0.1095→0.0232） |
| 分類器 mixed recall ≥ 0.7（初步） | **未達**（0.628） |
| 流程：測試全過、統一模型未改、test 只評一次 | **未完全達到**（38 個測試檔全過、統一模型未改；test 已二次評估作 hpA 診斷，不再是乾淨 holdout） |
| 誤差分析可解釋 | 達到（range/mixed 混淆為主；邊界誤差多在 ±1–2 日） |

- 結論：v2 baseline 把 hybrid 由 v1 test 0.7249 提升到 **0.7789**，dev 達 +0.02 目標（0.7729），test 在 F1@5 僅微幅領先 dense（+0.0009），**未達「≥ baseline+0.02」**；其餘端到端條件（方向、段數比、MAE、A/US 市場）達標。A/B 跟進以 dev 選出 hpA_deep，dev 提升到 **0.7757**，但第二次 test 診斷為 **0.7768**（比 dense 低 0.0012），**未見泛化增益**。分類器 mixed recall 0.628 未達初步門檻。

## 5. dev 調參與嘗試紀錄

- 起點：v2 dense dev F1@5 0.7529（dir_only）；hybrid 預設解碼 0.7298。
- 解碼網格（dev 15 窗）：best 0.7636（`boundary_weight=4`、`segment_penalty=-4`、`direction_weight=2`、`merge_short_span=3`、`refine_band=0`、`candidate_top_k=50`）；`refine` 會降分（rband=2/4 較差），段數懲罰與方向權重是關鍵。
- class bias：基礎權重模型最佳 (−0.2, −0.2, +0.5)→0.7681；R1.6 權重模型最佳 (0, −0.3, +0.4)→0.7723；再掃 q=0.85→**0.7729**（0.86 同分）。後續 local search（bias/λ/β/dir/merge/topk/q/prior/length prior）未再提升。
- 未採用（dev hybrid 無改善或更差）：特徵擴充 66 維（分類器 acc 0.6967 但 hybrid 0.7631）、hard-negative 邊界樣本（最佳 0.7651）、多特徵集合、class weight 其他倍數（1.5/1.7/1.8/2.0）、diverse 3-HGB 集成（0.7625）、segment prior/length prior/topk 75–200/bnorm 60、90（皆 ≤0.7729）。測試與腳本在 `data/stock/.tmp/`（`tune_decode_v2_stage*.py`、`exp_segment_*.py`、`eval_harness.py`、`local_search_r16.py`）。
- A/B headroom 跟進（2026-12-20 晚，全部 dev-only，最佳 dev 基準 0.7729）：
  - A（融合／候選／計數）：多 seed 邊界取 max/median、dense 方向取 max、seed 候選聯集、raw boundary mask、`extra_cut_bonus`、`boundary_skip_weight`、逐窗段數 prior（dense/mid/market，λ=0.05–0.3）全部 **≤0.7729**（最佳 0.7704）；因解碼器只輸出 up/down/range，mixed 相關鉤子無效，實驗鉤子已從 `segment_decode.py` 移除。
  - B（分類器）：66 維特徵 0.7635、正規化路徑 0.7636、hard-negative 0.7651、range gate 兩階段 0.7729（最佳等於 baseline）、溫度縮放 0.7729、多樣集成 0.7625、HP hpB–hpG 0.7676–0.7731；只有 **hpA_deep 0.7757**（classifier dev acc 0.6735、macro-F1 0.6880、mixed recall 0.628）在 dev 勝出並採用。
  - hpA 第二次 test 診斷 **0.7768**（見 §3）；此結果僅為產物一致性檢查，未再據此改參。
- 備份：`artifacts/stock/v2_baseline/`、`data/stock/.cache/segment_dataset_v2_baseline.npz`。

## 6. 重現指令（conda env machine_learning）

```bat
set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
set TRENDSEG_CONFIG=config.stock.toml

python -X utf8 -B scripts\validate_labels.py data\stock\labelled
python -X utf8 -B scripts\build_stock_manifest.py
python -X utf8 -B scripts\build_segment_dataset.py
set TRENDSEG_ALLOW_TRAIN=1
python -X utf8 -B scripts\train_stock_segment.py --seed 0 --i-know-this-trains
python -X utf8 -B scripts\train_stock_segment.py --seed 1 --i-know-this-trains
python -X utf8 -B scripts\train_stock_segment.py --seed 2 --i-know-this-trains
python -X utf8 -B scripts\train_stock_dense.py --seed 0 --i-know-this-trains
python -X utf8 -B scripts\train_stock_dense.py --seed 1 --i-know-this-trains
python -X utf8 -B scripts\train_stock_dense.py --seed 2 --i-know-this-trains
python -X utf8 -B scripts\eval_stock_model.py --split dev --out docs\stock_dev_results.json
python -X utf8 -B scripts\eval_stock_model.py --split test --out docs\stock_test_results.json   :: baseline 第一次；hpA 後第二次僅診斷用
python -X utf8 -B scripts\predict_stock.py --csv data\stock\sample.csv
```

## 7. 未完成／後續選項

1. test 的 +0.02 門檻未達；hpA 只提升 dev（0.7757），第二次 test 診斷 0.7768 未見泛化，且 test 已不再是乾淨 holdout。後續若要再改進，應只從 dev 驅動並等待新資料／另立 split v3；分類器 mixed recall 0.628 仍低於初步 0.7，range/mixed 混淆仍是主要瓶頸。
2. 股票版圖形 GUI 已完成：`tools/predict_stock_gui.py`／`predict_stock_gui.bat`（邏輯在 `tools/predict_stock_logic.py`，測試 `tests/test_predict_stock_logic.py` 8 checks）。
3. 使用者仍可補標剩餘 25 窗（無新符號）；補標後需另立 split v3 再重跑，不可重複使用已花掉的 test。
