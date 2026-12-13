# 解碼段數先驗 × index（不重訓，2026-12-14）

問題：GT 上限抽樣顯示 index 的「人工 vs GT」段界 F1 是 **0.698**（±5），模型在 index
test 只有 0.637–0.664。能不能只靠解碼參數（`[decode].seg_prior_weight`）把差距吃掉？

方法：`scripts/sweep_decode.py`（新增 `--asset`、`--boundary-weight`），載入既有 3 個
seed 權重，對每個窗口只算一次逐日機率，再逐權重解碼並用 `evaluate_window` 評分。
dev 選參、test 只報。weights 掃 {-1.5 … 1.5} 與 {0.0, 0.5, 1.0, 1.5} 兩輪。
測資：md5 切分；dev 4 index 窗 / 12 窗；test 10 index 窗 / 25 窗。

## 結果：index dev/test（3 seed 平均，micro F1，±5）

| seg_prior_weight | dev | test | test 段數比 |
|---|---|---|---|
| -1.5 | 0.6651 | 0.6131 | 1.32 |
| -1.0 | 0.6763 | 0.6182 | 1.32 |
| -0.5 | 0.7045 | 0.6426 | 1.20 |
| **0.0（現行）** | **0.7195** | 0.6640 | 1.16 |
| 0.5 | 0.7140 | 0.6643 | 1.02 |
| 1.0 | 0.7193 | **0.6765** | 0.94 |
| 1.5 | 0.7091 | 0.6751 | 0.90 |

dev 在 0.0 與 1.0 幾乎並列（0.7195 / 0.7193，差 0.0002＝噪音）；test 在 1.0 最好，
比 0.0 高 **0.0125**。以 10 個 test 窗來說，這在雜訊範圍內。

## 全域代價：同一個旋鈕會傷 fund

全資產掃描（同 3 seed、w05 解碼、bw=0.5）：

| w | dev micro | test micro | test index | test fund | test stock(=1 窗) |
|---|---|---|---|---|---|
| 0.0 | **0.6256** | **0.6019** | 0.6640 | **0.5671** | 0.6165 |
| 0.5 | 0.6216 | 0.5925 | 0.6643 | 0.5502 | 0.6330 |
| 1.0 | 0.6182 | 0.5916 | **0.6765** | 0.5431 | 0.6323 |
| 1.5 | 0.6142 | 0.5798 | 0.6751 | 0.5289 | 0.6025 |

index 的 +0.0125 是用 fund 的 −0.024 換來的；全域 micro 0.6019 → 0.5916，**淨變差**。
原因是同一個段數先驗對 index 是「補切」，對 fund 是「多切」（fund GT 更粗，段數比
1.16 已偏多）。

## 結論

1. **不要把 `seg_prior_weight` 改離 0.0。** 全域變差，index 的增益在 10 窗上不可信。
2. **index 剩下的 ~0.021（0.677 → 0.698）不是解碼旋鈕能補的**；要動的是特徵或 GT
   粒度。若要硬做 per-asset prior（index=1.0、fund=0.0），需要先有 30 窗以上的 index
   dev 才能選參，現在只有 4 窗，選了就是對 GT 的資產偏差過擬合。
3. 權重版本說明：`artifacts/stage2_causal_seed{0,1,2}_params.npz` 與
   `data/.tmp/stage2_seg_seed{0,1,2}_params.npz` **位元相同**——兩者都是
   `zscore_mode=causal` + `dir_weight_mode=segment`（commit `184e148`），「causal」
   指的是 z-score 模式，不是加權模式。repo 內沒有保留 `dir_weight_mode=boost` 的
   3-seed 權重，因此本輪無法做 boost/segment 的推論對照。

產物：`docs/index_decode_sweep_causal.json`、`docs/index_decode_sweep_segment.json`
（index sweeps，`--asset index`；兩者權重位元相同，僅 `model_template` 標籤不同、數字一致）、
`docs/stage2_decode_sweep_prior4.json`（全資產 4 點）、`scripts/sweep_decode.py`
（`--asset`、`--boundary-weight`）。
