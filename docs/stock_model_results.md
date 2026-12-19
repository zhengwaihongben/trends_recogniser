# 個股專用模型（方案 A：段級分類器＋邊界頭＋混合 DP）結果報告

日期：2026-12-20。設定檔：`config.stock.toml`；資料：`data/stock/`（與統一模型完全隔離）。
計劃書：`stock_trend_plan.md`。

## 1. 資料與 split v1

- `data/stock/labelled`：93 窗／36 檔（A 股 18、美股 18），共 6,408 段、66,998 交易日；
  `validate_labels.py data/stock/labelled`（`TRENDSEG_CONFIG=config.stock.toml`）→ **0 error**、3,617 warn（皆 `short_advice`/`too_many` 提示）。
- split：`scripts/build_stock_manifest.py` → `data/stock/split_v1.json`（symbol-disjoint；A/US 各按 70/15/15 分層，seed 20261218）：

| split | 檔數 | A／US | 窗口 | 段數 | 交易日 |
|---|---:|---|---:|---:|---:|
| train | 24 | 12／12 | 64 | 4,421 | 46,451 |
| dev | 6 | 3／3 | 13 | 845 | 9,332 |
| test | 6 | 3／3 | 16 | 1,142 | 11,215 |

- dev 符號：002415、600309、601899、CRM、TSLA、UNH；test 符號：600030、601088、601318、AAPL、AMZN、PG。

## 2. 實作內容

- 特徵：`trendseg/segment_features.py`（shape_v1，路徑重採樣 32 點＋超額報酬／斜率／波動／回撤／端點位移等，無未來資訊）。
- 段資料集：`trendseg/segment_dataset.py` + `scripts/build_segment_dataset.py` → `data/stock/.cache/segment_dataset_v1.npz`。
  train 24,748 樣本（正樣本 4,382：up 1,274／down 1,158／range 1,950；mixed 負樣本 12,374），只使用 train 符號；dev 4,666 樣本（混入 20% 非 train 符號的候選區間作 mixed；分組為四類）；test 只做最終評估。
- 分類器：HistGradientBoostingClassifier（sklearn），`segment_model.py`，3 seeds 輸出 `artifacts/stock/segment_clf_seed{0,1,2}.pkl`＋metadata。
  溫度校準（dev）：T=1.532，dev accuracy 0.690、macro-F1 0.691、mixed AUC 0.800；class F1：up 0.773、down 0.759、range 0.523、mixed 0.707（`docs/stock_segment_results.json`）。
- dense baseline：股票-only `train_stock_dense.py` 3 seeds（與統一模型同架構，causal zscore、segment 損失），`artifacts/stock/dense_seed{0,1,2}_params.npz`（`docs/stock_dense_baseline.json`）。
- 混合 DP：`trendseg/segment_decode.py`（候選切點＝邊界頭前 K 名＋local maxima＋分位數＋ dense 解碼切點聯集；段內分類器分數×段長、dense 方向頭平均 log 機率、邊界頭、段數先驗、段長 prior、refine、merge_short_span）；`scripts/eval_stock_model.py` 產出 dev/test 報告。
- 獨立推論入口：`scripts/predict_stock.py`（`--code/--start/--end` 或 `--csv`）。

## 3. 最終結果（dev 選參、test 只評估一次；3 seeds 機率集合）

設定（`config.stock.toml [stock_decode]`）：`boundary_weight=1.0`、`class_score_scale=length`、`length_prior_weight=0`、`segment_penalty=-4.0`、`direction_weight=0.5`、`refine_band=4`、`merge_short_span=2`、`candidate_top_k=100`。

| split | 模型 | F1@0 | F1@2 | **F1@5** | macro@5 | 方向一致 | 段數比 | MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev（13 窗） | hybrid（方案 A） | 0.2391 | 0.6464 | **0.7324** | 0.7339 | 0.7420 | 0.923 | 1.140 |
| dev（13 窗） | dense baseline（dir_only） | — | — | **0.7305** | 0.7304 | 0.7362 | 1.137 | 1.199 |
| test（16 窗） | hybrid（方案 A） | 0.2185 | 0.6356 | **0.7249** | 0.7260 | 0.7270 | 0.841 | 1.188 |
| test（16 窗） | dense baseline（dir_only） | — | — | **0.7759** | 0.7734 | 0.7700 | 1.065 | 1.318 |

- 分市場（hybrid F1@5）：dev A 0.7376／US 0.7281；test A 0.7148／US 0.7357。
- 完整 JSON：`docs/stock_dev_results.json`、`docs/stock_test_results.json`、`docs/stock_dense_baseline.json`。

## 4. 是否符合計劃門檻（§7.2）

| 條件 | 結果 |
|---|---|
| test F1@5 ≥ dense baseline +0.02 | **未達**（hybrid 0.7249 vs baseline 0.7759，差 -0.051） |
| test F1@5 ≥ 0.65 | 達到（0.7249） |
| 方向一致率 ≥ baseline | 未達（0.7270 vs 0.7700） |
| 段數比 0.85–1.15 | 邊界外（0.841，比 baseline 更偏少段） |
| 分市場不得退步 >0.05 | 相對 baseline 仍落後（baseline 未分市場輸出，整體差距 -0.05） |

- dev 幾乎打平（+0.002）；**test 比 dense baseline 低 0.051**，方案 A 未證明優於股票-only dense CNN。
- hybrid 的 MAE 較好（test 1.188 vs 1.318），但方向一致率明顯較差（0.727 vs 0.770）；數值上偏少段（ratio 0.841）與 dense baseline（1.065）相反。
- 觀察：seg 分類器特徵（形狀／報酬統計）對 dev（6 檔）擬合尚可，但跨符號與跨市場的 test 泛化不足；稠密方向頭在小樣本股票語料（36 檔／93 窗）上仍較穩健。未在 test 上追調參數。

## 5. 重現指令（conda env machine_learning）

```bat
set PATH=C:\Users\user\anaconda3\envs\machine_learning\Library\bin;%PATH%
set TRENDSEG_CONFIG=config.stock.toml

python -X utf8 -B scripts\validate_labels.py data\stock\labelled
python -X utf8 -B scripts\build_stock_manifest.py
python -X utf8 -B scripts\build_segment_dataset.py
python -X utf8 -B scripts\train_stock_segment.py --seed 0
python -X utf8 -B scripts\train_stock_segment.py --seed 1
python -X utf8 -B scripts\train_stock_segment.py --seed 2
python -X utf8 -B scripts\train_stock_dense.py --seed 0 --i-know-this-trains   :: 需 TRENDSEG_ALLOW_TRAIN=1
python -X utf8 -B scripts\eval_stock_model.py --split dev
python -X utf8 -B scripts\eval_stock_model.py --split test --out docs\stock_test_results.json
python -X utf8 -B scripts\predict_stock.py --csv data\stock\sample.csv
```

## 6. 未完成／後續選項

1. 方案 A 目前**未達**端到端門檻；可選：改用股票-only dense baseline 作為第一版股票模型，或擴充段分類器特徵/訓練資料（目前 dev 只有 6 檔，dev 指標雜訊大）再評估。
2. 尚未做股票版圖形 GUI（目前僅 CLI `predict_stock.py`）；`annotate_stock.bat` 已提供隔離標注入口。
3. 使用者仍在補標注（D2 目標 90–110 窗）；新增窗口凍結後要重建 split v2 並重跑上述流程。
