# 解碼段數先驗與方向損失權重掃描（2026-12-13）

這一輪針對的誤差型態（`docs/asset_split_eval.md` 的逐資產結果）：

| 症狀 | 數值 | 讀法 |
|---|---|---|
| 個股 precision / recall | 0.74 / **0.50** | 切出來的段大多對，**漏掉一半** GT 段 |
| 段數比 pred/gold | 0.85（stock） | 系統性偏少段，和 recall 低一致 |
| 邊界 MAE / ±1 日 | 1.73 日 / 69.5% | 有切到的邊界大多在 1–2 日內 |
| 方向一致率 | 0.67 | 段內方向約 1/3 日數不一致 |

所以做了兩個**互不依賴**的實驗：(1) 解碼端加「段數先驗」，把段密度往
GT 拉；(2) 訓練端把方向損失從 `boost`（短段加權）改成 `segment`
（每段等權、段內每日 1/L）。兩者都是 dev 選、test 只報。

## 1. 解碼段數先驗（結論：不採用，維持 `seg_prior_weight = 0.0`）

`trendseg/decode.py` 的 DP 目標本來是「逐日機率總和 − 每段固定的
`switch_penalty`」。逐日機率是長度累加的、切點 penalty 是常數，所以天然
偏好長段。新增的項把每段成本再乘上一個由段密度決定的係數：

```
每段額外成本 = seg_prior_weight × log((T+1) / μ)     μ = prior_segments_per_100 × T / 100
T = 窗口交易日數，μ = 該窗長度下「預期段數」
```

`seg_prior_weight = 0` 時 `decode_segments()`／`segment_cost()` 與舊版
**逐位相同**（`tests/test_decode.py::seg_prior_zero_matches_legacy`）。
w=1 約等於在既定密度下取 Poisson 段數後驗；負值則是每段給獎勵（往「多切」
推，沒有目標密度可收斂）。預設目標密度 `4.33 段/100 日`（2026-12-09 從
2,236 段 / 51,631 交易日量的語料常數，見 `config.toml`）。

### 掃描結果（3 種子、boost 權重、`boundary_weight = 0.5`）

`python -X utf8 scripts\sweep_decode.py --seeds 0 1 2 --out docs\stage2_decode_sweep.json`

| seg_prior_weight | dev F1 | test F1 | dev 段數比 | test 段數比 |
|---|---|---|---|---|
| -1.5 | 0.5642 | 0.5656 | 1.413 | 1.125 |
| -1.0 | 0.5685 | 0.5735 | 1.250 | 1.042 |
| -0.5 | 0.5924 | 0.5812 | 1.194 | 1.000 |
| **0.0（現行）** | **0.5987** | **0.5892** | 1.071 | 0.862 |
| 0.5 | 0.5951 | 0.5772 | 0.973 | 0.793 |
| 1.0 | 0.5860 | 0.5683 | 0.877 | 0.759 |
| 1.5 | 0.5815 | 0.5632 | 0.877 | 0.724 |

**結論**：正確方向的先驗（w>0，少切）讓段數比從 0.86 掉到 0.72–0.79，
F1 也掉；往多切拉（w<0）段數比升到 1.0–1.13，但精度掉更多，F1 仍不如
w=0。dev 與 test 一致選 w=0，所以**保留 key、預設關閉**，不做部署。

逐資產（test，w=0）：index 0.648、stock 0.640（只有 600028 一窗）、
fund 0.552；w=-0.5 時 stock 反而降到 0.611——「補回少切的段」不是靠解碼
先驗能解的，瓶頸在模型逐日機率本身（或 GT 漏標）。

## 2. 方向損失權重 boost vs segment（結論：改採 `segment`）

`[model].dir_weight_mode` 是既有實作但沒做過對照：`boost` 對 ≤15 日短段
每日方向 loss ×2.0；`segment` 則是**每段總權重相同**（段內每日 1/L），
長段不會因為天數多而主導，短段也不會被稀釋。

`python -X utf8 scripts\run_stage2.py --dir-weight-mode segment --seed N --out docs\stage2_results.json`
×3 種子（其餘配置與官方相同，早停看 dev loss），部署解碼
`dir_boundary_w05`、容差 ±5 日：

| 權重模式 | dev F1 | test F1 | test P | test R | test 段數比 | 方向一致率 |
|---|---|---|---|---|---|---|
| boost（舊預設） | 0.5987 | 0.5892 | 0.701 | 0.509 | 0.858 | 0.685 |
| **segment（新預設）** | **0.6256** | **0.6019** | 0.698 | **0.529** | **0.905** | 0.689 |

逐種子：segment test 0.6036 / 0.6066 / 0.5954（boost 0.5938 / 0.5749 /
0.5989）。**dev +0.027、test +0.013、召回 +0.020、段數比 0.858→0.905**，
方向一致率不變、精度不變——正是把「段數偏少＋召回低」往正確方向推。
個股（md5 test 只有 600028 一窗）0.640→0.615 是單窗雜訊，不作為決策依據；
真正要看個股得用 `[split].mode="asset"`（見 `docs/asset_split_eval.md`）。

因此 `config.toml` 預設改為 `dir_weight_mode = "segment"`，並用 3 種子
**重訓官方部署權重** `artifacts/stage2_causal_seed{0,1,2}_params.npz`
（2026-12-13）。`boost` 仍可用 `--dir-weight-mode boost` 重現舊版。

## 3. 重現指令

```bat
set PYTHONPATH=%CD%
set TRENDSEG_ALLOW_TRAIN=1
rem 部署權重（segment）
for %s in (0 1 2) do python -X utf8 scripts\run_stage2.py --seed %s --dir-weight-mode segment --out docs\stage2_results.json
rem 段數先驗掃描（不重訓；boost 或 segment 權重都可）
python -X utf8 scripts\sweep_decode.py --seeds 0 1 2 --out docs\stage2_decode_sweep.json
python -X utf8 scripts\sweep_decode.py --seeds 0 1 2 --params-template "data/.tmp/stage2_seg_seed{seed}_params.npz" --out docs\stage2_segment_sweep.json
```

`tests/test_decode.py` 31 checks（含段數先驗 4 個）、
`tests/test_stage2.py` 等全套測試皆綠。

## 4. 下一步（依預期增益排序）

1. **GT 上限估計**：抽 30 窗重標、算 inter-annotator F1，先知道天花板；
   `docs/gt_p1_audit.md` 記的 660 段漏切是語意級上限，不是管線 bug。
2. **成交量特徵**：目前 8 個特徵全由 NAV 推導，完全沒有量能；A 股／美股
   可取 volume（基金沒有 → 用 availability mask），是唯一真正的新資訊。
3. 補標注（港股／近年美股）。
