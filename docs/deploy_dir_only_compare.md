# 「現行部署」vs「新權重 + dir_only」比較（2026-12-14，未部署任何改動）

> **2026-12-14 決定**：使用者選 **B（只改解碼為 dir_only、保留舊權重）**，已把
> `config.toml [decode].boundary_weight` 設為 `0.0`（`decode_segments` weight=0 時
> 完全忽略 boundary_probs 含 refine；`predict_logic.default_boundary_weight` 缺省改 0.0）。
> 新權重 `data/.tmp/rules_asset_seed*` 未部署。下方表格為決定前的對照。

資料均為**規則修正後的新 GT**（206 窗）。兩種權重：

- **舊權重**：目前部署的 `artifacts/stage2_causal_seed{0,1,2}_params.npz`（3 seeds 機率平均）。
- **新權重**：GT 規則修正後以 asset 切分重訓的 `data/.tmp/rules_asset_seed{0,1,2}_params.npz`。

兩種解碼：

- **deployed**：`config.toml [decode]` 現行預設（boundary_weight=0.05、boundary_norm percentile 70/95、
  refine_band 4、refine_score raw、merge_short_span 2），即 GUI/predict 實際在用的解碼。
- **dir_only**：忽略邊界機率，只用方向機率解碼（其餘 decode 設定不變）。

> 註：先前報告的 `dir_boundary_w05`/`w1` 是 `run_stage2.py` 內固定 0.5/1.0 的歷史可比設定，
> 不是部署預設 0.05；本檔另外用 `scripts/deploy_compare.py` 直接跑 config 預設值。

## 全體（asset 切分，ensemble 3 seeds；micro F1 / P / R）

| 權重 + 解碼 | dev F1 | test F1 | test P / R | test 段數比 | test 逐日方向 |
|---|---|---|---|---|---|
| **現在（舊 + deployed）** | 0.6264 | 0.6835 | 0.737 / 0.638 | 0.940 | 0.737 |
| 舊 + dir_only | 0.6520 | 0.6804 | 0.659 / 0.704 | 1.155 | 0.742 |
| 新 + deployed | 0.6219 | 0.6720 | 0.741 / 0.615 | 0.931 | 0.723 |
| **新 + dir_only** | **0.6452** | **0.6840** | 0.688 / 0.680 | 1.126 | 0.728 |
| 參考：舊 + w05(0.5) | 0.5724 | 0.6424 | — | — | — |
| 參考：新 + w05(0.5) | 0.5769 | 0.6251 | — | — | — |

## 分資產（test micro F1，括號 dev）

| 權重 + 解碼 | fund（11 窗 test／3 dev） | index（10／4） | stock（5／4） |
|---|---|---|---|
| 現在（舊 + deployed） | 0.6186（0.5563） | **0.7549**（0.7871） | **0.7099**（0.5798） |
| 舊 + dir_only | 0.6314（0.5897） | 0.7102（0.7204） | 0.7216（0.6433） |
| 新 + deployed | 0.6255（0.5430） | 0.7401（0.8025） | 0.6750（0.5677） |
| 新 + dir_only | **0.6430**（**0.6145**） | 0.7409（0.7191） | 0.6898（0.6213） |

## stock 盲標 10 窗三向（模型 vs GT；人工 vs GT 固定 F1@5=0.7738、段數比 1.255）

| 模型 | F1@0 | F1@1 | F1@2 | F1@3 | **F1@5** | 段數比 | 逐日一致 |
|---|---|---|---|---|---|---|---|
| 現在（舊 + deployed） | 0.2447 | 0.5018 | 0.5995 | 0.6322 | **0.6573** | 0.804 | 0.711 |
| 舊 + dir_only | 0.1192 | 0.4005 | 0.5813 | 0.6515 | **0.6967** | 0.981 | 0.707 |
| 新 + deployed | 0.2243 | 0.4644 | 0.5780 | 0.6179 | **0.6477** | 0.761 | 0.693 |
| 新 + dir_only | 0.1441 | 0.3964 | 0.5662 | 0.6297 | **0.6740** | 0.940 | 0.718 |

（人工 vs 模型 F1@5：舊 deployed 0.6567、舊 dir_only 0.7090、新 deployed 0.6351、新 dir_only 0.6594。）

## 解讀

1. **主要收益來自解碼改 dir_only，不是換權重**：
   - 現行 → 舊+dir_only：test −0.003、dev +0.026、stock 10 窗 @5 +0.039、段數比 0.80→0.98（更接近 1）。
   - 現行 → 新+dir_only：test +0.0005（幾乎持平）、dev +0.019、stock 10 窗 @5 +0.017；段數比 0.76→0.94。
   - 單換新權重（deployed 解碼）：test −0.012、dev −0.005、stock 10 窗 −0.010——新權重在新 GT 上沒有更好。
2. **分資產矛盾**：dir_only 令 fund 大升（test +0.012~+0.024）、但 index 下降（test 0.755→0.710~0.741）；
   現行 deployed 解碼在 index/stock 的 test 反而最好。dev 則 dir_only 全面較好。
3. 三向（10 窗 stock）看，**舊+dir_only 最好（0.6967）**，其次新+dir_only（0.6740），現行 0.6573。
   但 ±0 邊界 F1 在 dir_only 明顯差（0.12–0.14 vs 0.24），即段界位移較多、靠 ±5 日容差救回；
   deployed 段數比偏小（<1，少段）、dir_only 段數比接近 1 或略多。
4. 樣本小（test 26 窗、個股 test 僅 5 窗、盲標 10 窗），差距多落在種子變異內，不能重壓單一數字。

## 選項（尚未部署）

- **A 維持現行**（舊權重 + deployed 解碼）：index/stock test 最好，但 dev 與 stock 盲標最差、偏少段。
- **B 只改解碼成 dir_only（保留舊權重）**：dev +0.026、test 持平、stock 盲標最佳；代價 index test −0.045。
- **C 部署新權重 + dir_only**：fund/dev 改善、stock 盲標比現在好；test 幾乎不變、index test 下降。

工具：`scripts/deploy_compare.py`（新模式比較）、`scripts/stock_ceiling_threeway.py --setting {deployed,dir_only,dir_boundary_w1,dir_boundary_w05}`。
JSON：`docs/deploy_compare_2026-12-14_{old,new}.json`、`docs/threeway_2026-12-14_{old,new}_{deployed,dir_only}.json`。
