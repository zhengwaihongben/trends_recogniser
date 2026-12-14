# GT 規則化（邊界貼極值）＋重訓：非破壞性實驗

日期：2026-12-14。目的：驗證「先把 GT 邊界對齊極值，再重訓」是否能提升分段品質。

## 做法

`scripts/gt_normalize.py`（新）：

1. 只動邊界：up→down 的交界貼到 ±5 交易日內的 log NAV 高點、down→up 貼低點；
   相鄰含 `range` 的交界不動；貼點不得吃進下一段（保留段數）。
2. 貼完若違反標註規範（up/down 段 < `scale.main.min_len`=5、或端點方向矛盾）→ 該窗整窗回退。
3. 標籤、scale、source、note 全部原樣保留；輸出去 `data/.tmp/labelled_normalized`，
   另外產生 `data/.tmp/config_normalized.toml`（`[data].label_dir` 指到副本）。
   原始 `data/labelled` 不動。

`trendseg/dataio.py` 新增 `TRENDSEG_CONFIG` 環境變數：未給 `path` 時可指定替代設定檔
（`tests/test_dataio_dirs.py` 檢查 15）。

## 結果

190 窗中 128 可處理、123 窗有改動、**653 個邊界被移動**；62 窗因會製造 <5 日段或端點矛盾
整窗回退。段數 3,508 → 3,508（不變）。`validate_labels.py` 對副本：**0 error / 2,922 warn**。

2×2 矩陣（集成 3 seeds，dir_only，原始 GT / 規則化 GT 兩套定義）：

| 模型 \ 評估 GT | 原始 GT dev | 原始 GT test | 規則化 GT dev | 規則化 GT test |
|---|---|---|---|---|
| 原模型（部署權重） | 0.6398 | 0.6534 | 0.6398 | 0.6548 |
| 規則化 GT 重訓 | 0.6328 | 0.6645 | 0.6328 | 0.6645 |

逐窗配對（同一批窗口、只換模型）：
- test 25 窗：**+0.0171**（sd 0.0379；16 改善 / 3 變差 / 6 平手）
- dev 12 窗：−0.0055（sd 0.0457；3 改善 / 9 變差）

## 判讀

- 只把 11% 的邊界挪到極值，對「評估 GT」幾乎沒差（0.6534→0.6548）——因為差的是邊界位置，
  而 F1±5 天容忍本來就吃掉大部分位移。
- 規則化 GT 重訓：**test +0.011（配對 +0.017、16:3）但 dev −0.007（配對 −0.006、3:9）**，
  方向不一致、幅度在雜訊內。**不建議用這份 GT 直接替換現行標註**。
- 過程中量到一個更值得處理的東西：**696 段（約 12%）的 up/down 段，端點方向與自己的標籤相反**
  （up 段終點比起點低）。這是真正的 GT 噪聲，貼邊界救不了，需要人工／規則複核。
  > **2026-12-14 更正：這個數字是錯的。** 用 `trendseg/conflicts.py` 直接量（端點位移符號
  > 與標籤相反）全語料 **0 段**；`gt_normalize.py` 重跑也自報「方向翻正 0 段」。696 應是當時
  > 把「邊界沒貼極值」的段（653 個邊界微調）誤記成方向矛盾。真正可量的越界是「段內高/低點
  > 超過段終點」：>1% 181 段、>2% 76 段、>5% 14 段、>10% 2 段（見 `docs/gt_conflicts.md`）。
- 若要利用這個訊號，比較合理的方向是**訓練增強**（同一窗口同時給原 GT 與抖動後的邊界目標），
  而不是改 GT 定義；那需要改 `boundary_target` 的取樣，另行評估。

重現：

```bash
python scripts/gt_normalize.py                 # 產生副本 GT + 替代 config
TRENDSEG_CONFIG=data/.tmp/config_normalized.toml python scripts/run_stage2.py --seed 0 \
    --model-out data/.tmp/stage2_gtn_seed0_params.npz --out data/.tmp/gtn_results_seed0.json \
    --i-know-this-trains
TRENDSEG_CONFIG=data/.tmp/config_normalized.toml python scripts/eval_ensemble.py \
    --params data/.tmp/stage2_gtn_seed{0,1,2}_params.npz --out data/.tmp/mx_gtn_on_gtn.json
```

實驗輸出（未進版控）：`data/.tmp/labelled_normalized/`、`config_normalized.toml`、
`gt_normalize_report.json`、`gtn_results_seed{0,1,2}.json`、`stage2_gtn_seed{0,1,2}_params.npz`、
`mx_*.json`、`paired_gt.py`。
