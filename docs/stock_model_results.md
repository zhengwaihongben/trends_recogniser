# 個股專用模型（方案 A：段級分類器＋邊界頭＋混合 DP）v3 結果報告

日期：2026-12-21。設定檔：`config.stock.toml`；資料：`data/stock/`（與統一模型完全隔離）。
計劃書：`stock_trend_plan.md`。v1/v2 報告與結果保留在 `docs/stock_*_v1.json`、`docs/stock_*_v2*.json`、`docs/v2_final_107/`。

## 1. 資料與 split v3

- `data/stock/labelled`：**134 窗／48 檔**（A 股 24、美股 24），共 **9,443 段**、96,979 交易日；
  `validate_labels.py data/stock/labelled`（`TRENDSEG_CONFIG=config.stock.toml`）→ **0 error**、5,441 warn（皆 `short_advice`/`too_many` 提示）。
- 新增批次：12 檔全新個股＋24 個新窗口，另補標 3 個舊代號窗口；詳見 `docs/stock_batch_v3_plan.md`。
- split v3：`data/stock/split_v3.json`（符號分組凍結、symbol-disjoint；A/US 各自按 70/15/15 分層，seed 20261218）：

| split | 檔數 | A／US 窗 | 窗口 | 段數 | 交易日 |
|---|---:|---|---:|---:|---:|
| train | 28 | 43／39 | 82 | 5,751 | 59,483 |
| dev | 10 | 12／12 | 24 | 1,659 | 17,432 |
| test | 10 | 13／15 | 28 | 2,033 | 20,064 |

- dev 符號：000858、002415、300750、600309、601899、CRM、META、ORCL、TSLA、UNH；
  test 符號：000651、600019、600030、601088、601318、AAPL、ABBV、AMZN、MCD、PG。
- 段資料集 `data/stock/.cache/segment_dataset_v3.npz`（shape_v1，49 維）：
  train 32,286 樣本（full 5,701／sub 10,442／mixed 16,143；類別 up 4,649／down 4,201／range 7,293／mixed 16,143），
  dev 9,214 樣本（full 1,647／sub 2,960／mixed 4,607）。

## 2. 最終實作與設定

- **特徵**：`config.stock.toml [features].names` 新增 12 維特徵（`log_nav_z`、`ret_z`、`ret5_z`、`std20`、`std60`、`ma20_gap`、`ma60_gap`、`dd60`、`dist_hi20`、`dist_lo20`、`amp20`、`dd120`），dense 輸入由 8 維改為 12 維；舊模型仍可載入 8 維前綴。
- **dense 邊界／方向頭**：單一 **seed 0**（dev 選定；3-seed ensemble 反而較差，故只部署 seed 0）。
  `[model].class_weight = [1.0, 1.0, 1.2]`（range 段 1.2 倍），其餘沿用股票-only CNN、causal zscore、segment 方向損失；dev `dir_only` F1@5 **0.7639**。
- **段級分類器**：HistGradientBoosting（HP hpA：max_iter 450、learning_rate 0.045、max_leaf_nodes 31、min_samples_leaf 25、l2 2.0）；
  `class_weight_mult = [1.0, 1.0, 1.6, 1.0]`；seed 0/1/2 結果相同（確定性），最終部署 seed 0。
  dev 校準後：T=1.565、accuracy 0.6659、logloss 0.6970、macro-F1 0.6897、mixed AUC 0.7878、ECE 0.1043→0.0264；
  類別 F1：up 0.792／down 0.781／range 0.523／mixed 0.662；mixed recall 0.608。
- **混合 DP**（`config.stock.toml [stock_decode]`，dev 選定）：
  `boundary_weight=4.0`、`boundary_norm=percentile 70/95`、`class_score_scale=length`、`length_prior_weight=0`、
  `segment_penalty=-7.0`、`segment_prior_weight=0`、`direction_weight=7.0`、`refine_band=0`、`refine_score=raw`、
  `merge_short_span=2`、`candidate_top_k=75`、`candidate_local_max=true`、`candidate_quantile=0.85`、
  `candidate_zigzag_threshold=0.04`、`candidate_extrema_window=5`、`class_bias_up=0.0`、`class_bias_down=-0.3`、`class_bias_range=0.4`。
- **最終產物**：`artifacts/stock/` 只放 seed 0 的 `dense_seed0_params.npz`、`segment_clf_seed0.pkl/.json`；v3 baseline 3-seed 成品保留在 `artifacts/stock/v3_baseline_3seed/`。
- **推論入口**：`scripts/predict_stock.py`（CLI）；`tools/predict_stock_gui.py`／`predict_stock_gui.bat`（GUI，載入 `artifacts/stock/`，支援股票代碼或 CSV、NAV／log(NAV) 切換、λ_b 重新解碼、匯出（預設自動建立 `outputs/<代碼>_<起日>_<迄日>/`）；走勢圖顯示視窗可選預設／自訂交易日數、滾輪縮放、拖曳平移、雙擊還原、點表格列聚焦該段，鼠標移到 NAV 線附近顯示當日日期與 NAV（log 模式另顯示 log(NAV)）；圖表上方顯示「股票代碼 股票名稱 · 走勢與預測分段」，匯出 PNG 也有同樣標題（名稱優先查 `data/stock/symbol_names.json`、`stock_record.csv`、`annotation_batch_*.json`）；`--selftest` 69 checks）。

## 3. 最終結果（dev 選參；v3 test 最終設定評估一次）

| split | 模型 | F1@0 | F1@2 | **F1@5** | macro@5 | 方向一致 | 段數比 | MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev（24 窗） | hybrid 最終 | 0.2336 | 0.6868 | **0.7713** | 0.7705 | 0.7570 | 1.052 | 1.194 |
| dev（24 窗） | dense seed0（dir_only） | — | — | **0.7639** | 0.7629 | 0.7463 | 1.020 | 1.320 |
| test（28 窗） | hybrid 最終 | 0.2395 | 0.6915 | **0.7783** | 0.7769 | 0.7848 | 1.004 | 1.213 |
| test（28 窗） | dense seed0（dir_only） | — | — | **0.7777** | 0.7761 | 0.7812 | 0.991 | 1.350 |

- 分市場（test，hybrid F1@5／dense F1@5；方向一致）：
  A 股 0.7573／0.7593（0.7654／0.7630）；美股 0.7964／0.7935（0.8015／0.7969）。
- 分市場（dev）：A 股 hybrid 0.7735／dense 0.7621；美股 0.7690／0.7657。
- dev：hybrid 比 dense 高 **+0.0074**；test：高 **+0.0006**（未達 +0.02）。
- 完整 JSON：`docs/stock_dev_results.json`、`docs/stock_test_results.json`（v3 最終）；版本副本 `docs/stock_dev_results_v3.json`、`docs/stock_test_results_v3.json`；
  v3 baseline（3 seeds、12 維前綴）在 `docs/v3_baseline_3seed/`；dense 最終訓練結果 `docs/stock_dense_final_v3.json`；
  分類器 `docs/stock_segment_results.json`（v3）；v3 baseline 分類器 `docs/stock_segment_results_v3.json`。

## 4. 是否符合計劃門檻（§7.2）

| 條件 | 結果 |
|---|---|
| test F1@5 ≥ dense baseline +0.02 | **未達**（0.7783 vs 0.7777，+0.0006） |
| test F1@5 ≥ 0.65 | 達到（0.7783） |
| 方向一致率 ≥ baseline | 達到（0.7848 vs 0.7812） |
| A/US 任一市場 F1 不比 baseline 退步 >0.05 | 達到（A −0.0020、US +0.0029） |
| 段數比 0.85–1.15 | 達到（1.004） |
| MAE 低於 dense baseline | 達到（1.213 vs 1.350） |
| 分類器 dev macro-F1 高於多數類基線、ECE 低於未校準 | 達到（macro-F1 0.6897、ECE 0.1043→0.0264） |
| 分類器 mixed recall ≥ 0.7（初步） | **未達**（0.608） |
| 流程：全套測試通過、統一模型未改、test 一次 | 已驗證：38 套測試全部通過、GUI `--selftest` 69 checks 通過；統一模型未改；v3 最終設定 test 只評估一次 |
| 誤差分析可解釋 | 達到（range/mixed 混淆、個別窗口仍落後 dense；最大落後 −0.028） |

- 結論：v3 把 hybrid 由 v2 的 test 0.7768 提升到 **0.7783**，dev 為 0.7713（dense 0.7639），且方向、段數比、MAE、A/US 均達標；
  但 test 僅比 dense 高 **+0.0006**，**仍未達到 +0.02 的相對門檻**；分類器 mixed recall 0.608 也未達初步 0.7。v3 的 test 已使用一次，之後改進須另立 split v4。

## 5. dev 調參與嘗試紀錄

- 起點（v3 baseline）：dense 3 seeds dev F1@5 0.7482；hybrid 預設解碼 dev 0.7504。v3 baseline 3-seed 備份在 `artifacts/stock/v3_baseline_3seed/`、`docs/v3_baseline_3seed/`。
- dense 特徵／損失實驗（dev，全在 train 訓練）：
  - ext12 特徵、range class weight 1.2 的 seed0：dev dir_only **0.7640**（最佳），test 診斷 0.778；seed1 0.750、seed2 0.744；3-seed ensemble 0.7576（未採用）。
  - 其他 dense 變體皆低於 0.7640：tversky 0.763、bbox local 0.759、MS10 0.754、hidden96 0.741、dilation126 0.749、ext2 20 維 0.743、range weight 1.4/1.5 0.757/0.751。
- 解碼（單 seed0 + ext12 特徵）：
  - 預設（dw2/merge3/penalty-4、無 zigzag）hybrid 0.7652。
  - 單項掃描：dw7 0.7670、segment_penalty -7 0.7666、class_bias_range 0.6 0.7672、boundary_weight 2 0.7671；組合 dw7+pen-7+merge2 0.7684。
  - 候選切點：extrema5 + zigzag 0.04 再把 hybrid 推至 0.7707；topk 75 達 **0.7713**（最終）。
- 段分類器：v3 下 weight 1.4/1.8 hybrid 0.7689/0.7679（低於 1.6 的 0.7695 基準）；class bias 變體均未超過最終設定；HP hpA 仍是 dev 最佳。
- 未採用（dev 無明確改善）：3-seed ensemble、候選密集網格（ext3/4/6、zigzag 0.02–0.05、ext2、dense 多模型 blend）、A/B 分類器加權與偏差組合、boundary skip/extra bonus（未帶來改善）。

## 6. 重現指令（conda env machine_learning）

```bat
set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
set TRENDSEG_CONFIG=config.stock.toml

python -X utf8 -B scripts\validate_labels.py data\stock\labelled
python -X utf8 -B scripts\build_stock_manifest.py --config config.stock.toml --plan data\stock\split_v3_plan.json --out data\stock\split_v3.json --version stock_split_v3
python -X utf8 -B scripts\build_segment_dataset.py
set TRENDSEG_ALLOW_TRAIN=1
python -X utf8 -B scripts\train_stock_segment.py --seed 0 --i-know-this-trains
python -X utf8 -B scripts\train_stock_dense.py --seed 0 --i-know-this-trains   :: 需使用 config.stock.toml 的最終特徵/權重設定
python -X utf8 -B scripts\eval_stock_model.py --split dev --out docs\stock_dev_results.json
python -X utf8 -B scripts\eval_stock_model.py --split test --out docs\stock_test_results.json   :: v3 最終只評估一次
python -X utf8 -B scripts\predict_stock.py --csv data\stock\sample.csv
```

## 7. 未完成／後續選項

1. test +0.02 門檻未達；v3 test 已用一次。下一步應新增 split v4（更多/更難符號或時期）並在 dev 上繼續改善，不應再以 v3 test 調參。
2. 分類器 mixed recall 0.608 仍低於 0.7；range/mixed 混淆仍是主要瓶頸。
3. 股票版 GUI：`tools/predict_stock_gui.py`／`predict_stock_gui.bat`；最終模型為單 seed0，GUI 預設路徑會自動只載入 seed0。
