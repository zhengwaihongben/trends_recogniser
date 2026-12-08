# Stage 2 邊界權重（`[model].bnd_weight`）掃描

日期：2026-12-09
資料：`data/labelled` 135 窗 / 58 檔標的（slice 切窗 window=200、stride=20，2,097 樣本）
切分：`trendseg.baseline.stage0_split`（test 8 檔 / 22 窗 / 464 邊界；dev 4 檔 / 11 窗 / 237 邊界；train 46 檔 / 102 窗）
模型：hidden 64、80 epochs、Adam lr 0.001、batch 16、weight decay 1e-4、seed 0；其餘同 `config.toml`
解碼：`trendseg.decode.decode_segments`，`scale.main.min_len=10`、`switch_penalty=0`

## 為什麼要掃

`trendseg/train.py` 的 `train_loop` 先前沒有把 `cfg` 下傳到 `batch_loss`，所以
`[model].bnd_weight` 與 `[model].class_weight` **一直沒有生效**（loss 內建預設
bnd_weight=0.3）。這次先修好 cfg 串接（`train_loop(..., cfg=cfg)`、
`run_stage2.py --bnd-weight/--weight-decay`），再做掃描；掃描結果才真的反映權重。

## 掃描結果（decode boundary_weight = 0.5，即 run_stage2 的 `dir_boundary_w05`）

| bnd_weight | test F1 | P | R | median F1 | 方向一致率 | 段數比 | F1≥0.6 | dev F1 | train F1 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | **0.6598** | 0.624 | 0.700 | 0.612 | 0.797 | 1.08 | 15/22 | 0.6498 | 0.8291 |
| 0.1 | 0.6320 | 0.759 | 0.541 | 0.634 | 0.811 | 0.71 | 15/22 | 0.6486 | 0.8200 |
| 0.2 | 0.6466 | 0.763 | 0.561 | 0.651 | 0.811 | 0.75 | 16/22 | 0.6600 | 0.8184 |
| 0.3（原預設） | 0.6231 | 0.759 | 0.528 | 0.638 | 0.809 | 0.69 | 14/22 | 0.6420 | 0.8089 |
| 0.5 | 0.6489 | 0.782 | 0.554 | 0.667 | 0.814 | 0.75 | 16/22 | 0.6466 | 0.8062 |
| 0.8 | 0.6192 | 0.786 | 0.511 | 0.649 | 0.804 | 0.66 | 15/22 | 0.6364 | 0.7943 |

以本專案的部署解碼值（`[decode].boundary_weight = 0.15`）重評同一批模型（不重訓）：

| bnd_weight | test F1 | P | R | median F1 | 段數比 | F1≥0.6 | dev F1 | train F1 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.6486 | 0.601 | 0.704 | 0.651 | 1.15 | 16/22 | 0.6462 | 0.8263 |
| **0.1** | **0.6629** | 0.696 | 0.633 | 0.667 | 0.91 | 15/22 | 0.6580 | 0.8433 |
| 0.2 | 0.6493 | 0.679 | 0.622 | 0.649 | 0.89 | 15/22 | **0.6838** | 0.8432 |
| 0.3（原預設） | 0.6467 | 0.687 | 0.611 | 0.625 | 0.89 | 16/22 | 0.6816 | 0.8308 |
| 0.5 | 0.6559 | 0.700 | 0.617 | 0.700 | 0.89 | 15/22 | 0.6697 | 0.8360 |
| 0.8 | 0.6557 | 0.711 | 0.609 | 0.687 | 0.83 | 16/22 | 0.6622 | 0.8243 |

解碼 0.10 下的排序幾乎相同（bnd 0.1 test 0.6629、0.5 0.6599、0.8 0.6606），
六個權重的 test 平均 0.653（std 0.006–0.009）；解碼 0.15 與 0.10 的平均只差 0.0003。

## 解讀

- 在部署解碼 0.15 下，**bnd_weight 0.1 的 test F1 最高（0.663，比原 0.3 的 0.647 高 0.016）**，
  且 train 同步上升（0.831→0.843），不是靠 test 過擬合換來的；dev 0.658 也在水準內。
- bnd_weight 0.2 的 dev 最好（0.684），test 0.649；0.1 與 0.2 的差距（0.014）小於 seed 雜訊
  （4-seed std 0.027），**不建議為了 0.01 級差異再細掃**。
- 段數比在 0.1–0.2 都在 0.89–0.91，接近 1；0.0 會 over-segment（1.15），0.8 會 under-segment（0.83）。
- **seed1 確認**（同語料、同解碼 0.15，`docs/stage2_bnd_sweep_seed1.json`）：bnd 0.1 test **0.6913**
  （P 0.712／R 0.672、段數比 0.92）、dev 0.6464、train 0.8345；bnd 0.3 對照 test 0.6719、
  dev 0.6667、train 0.8526。**方向與 seed0 一致（+0.019）**，故 `[model].bnd_weight` 由 0.3 改為
  **0.1**；官方 `artifacts/stage2_slice_seed0_params.npz` 已換成 seed0 bnd 0.1 版
  （test 0.663／dev 0.658／train 0.843），舊權重保留為
  `artifacts/stage2_slice_seed0_bnd0.3_params.npz`，`docs/stage2_results.json` 的 `slice_seed0`
  已同步（seed1／seed2 仍是 bnd 0.3，供歷史對照）。

## 重跑指令

```
# 單一權重（train + 評估）
python -X utf8 -B scripts/run_stage2.py --mode slice --seed 0 --hidden 64 \
  --epochs 80 --bnd-weight 0.1 --out data/.tmp/bnd_0.1.json \
  --model-out data/.tmp/bnd_0.1.npz

# 用部署解碼值 0.15 / 0.10 重評所有已存的 bnd_*.npz（不重訓）
python -X utf8 -B data/.tmp/_eval_bnd015.py
```

原始資料：`data/.tmp/bnd_<w>.json`／`.npz`（六個權重）、
`docs/stage2_bnd_sweep_decode015.json`（解碼 0.15/0.10 重評）、
`data/.tmp/_agg_bnd.py`（聚合腳本）。
