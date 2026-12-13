# ML 訓練架構（trendseg 逐日方向 + 邊界）

本文件說明 `trendseg` 這一層「訓練架構」的資料流、五個模組的公開介面、設定鍵、守門機制與已知資料限制。

> **現況聲明（必讀）**
> 這份架構目前**只有骨架，沒有任何訓練被執行過**：
> - 專案內**不存在任何權重檔**（`runs/` 從未被建立，`*.npz` 參數檔沒有被產生）。
> - `python -m trendseg.train` 在沒有 `TRENDSEG_ALLOW_TRAIN=1` 時會直接以 exit code `2` 結束，不會訓練。
> - `train_data.build_dataset()`、`decode.*`、`eval.*` 都只是可執行的程式與測試，不代表模型已可用。
> - 下面所有「用途」描述的都是**設計意圖與已實作的介面**，不是已驗證的效果。

相關程式：`trendseg/train_data.py`、`trendseg/model.py`、`trendseg/train.py`、`trendseg/decode.py`、`trendseg/eval.py`。
標注規則本身見 `labeling_spec.md`；標注工具與資料格式見 `README.md`。

---

## 1. 資料流

```
data/labelled/<fund>_<start>_<end>.csv   ← 人工標注（段：start, end, label, …）
        │
        │  train_data.build_window() / build_dataset()
        │  · 逐日標籤 day_label_array()：段含頭含尾鋪滿，空隙 = -1
        │  · 特徵 features()：8 欄，只用過去、窗內標準化
        │  · 邊界目標 boundary_target()：t 與 t+1 之間不同標籤 → 1
        │  · 方向遮罩 direction_mask()：短段／邊界 ±`[labeling].ignore_band_days`（現為 1）日不進 loss
        │  · 200 日滑窗、stride 20（`[training].window`；早期結果用 250）
        ▼
   ds = {X (N,W,8), y_dir (N,W), y_bnd (N,W-1), mask (N,W), fund, window_key, …}
        │
        │  model.forward() / model.loss_and_grads()   ← 純 numpy 前後向
        ▼
   逐日輸出：dir_logits (B,T,3) ／ bnd_logits (B,T-1)
        │
        │  decode.decode_segments()   ← segment 級 DP，硬約束合法段
        ▼
   pred_segments = [(start, end, label), …]（含頭含尾、鋪滿整個窗口）
        │
        │  eval.boundary_prf1() / direction_agreement() / segment_count_ratio()
        ▼
   邊界 P/R/F1（±5 交易日）、方向一致率（忽略邊界 ±3 日）、段數比
```

一句話：**標注段 → 逐日張量 → 逐日機率 → DP 還原成合法段 → 與金標比對**。中間沒有任何一步要求模型輸出必須合法；合法性是由 `decode` 的 DP 硬約束保證的。

### 1.1 資料集欄位契約

`build_dataset()` 回傳的 dict（也是 `train.train_loop()` / `run_cv()` 唯一接受的輸入形狀）：

| 鍵 | 形狀 / 型別 | 意義 |
|---|---|---|
| `X` | `(N, W, 8)` float32 | 每樣本用自己的窗重新標準化過的 8 個特徵 |
| `y_dir` | `(N, W)` int64 | 逐日標籤 `0=up 1=down 2=range`，無標注為 `-1` |
| `y_bnd` | `(N, W-1)` float32 | 位置 `t` 表示「`t` 與 `t+1` 之間」是否為邊界 |
| `mask` | `(N, W)` float32 | 這一天要不要進方向 loss（`1.0`／`0.0`） |
| `fund` | `(N,)` `<U8` | 基金代碼（LOFO 切分用） |
| `window_key` | `(N,)` `<U64` | 窗口鍵（對回原始窗口診斷用） |
| `start_pos` | `(N,)` int64 | 樣本在該窗口的起始位置 |
| `meta` | dict | `{funds, n_windows, skipped, truncated, window, stride, features}` |

`save_dataset(ds, path)` / `load_dataset(path)` 存成 `.npz`（`meta` 以 JSON 字串 `meta_json` 存放），dtype 會原樣保留。

---

## 2. 五個模組的公開介面

以下簽名照原始碼抄錄；每個函式後面一句話說明用途。形狀中的 `N`=樣本數、`W`=窗長（預設 200）、`T`=天數、`F`=特徵數（8）、`B`=batch。

### 2.1 `trendseg.train_data`（標注 → 張量）

| 介面 | 用途 |
|---|---|
| `window_slices(n_days: int, window: int, stride: int) -> list[tuple[int, int]]` | 回傳 `[(s, s+window), …]`；不足一個窗回 `[]`，剛好一個窗回 `[(0, window)]`，尾端不額外補齊。 |
| `features(nav_df: pd.DataFrame) -> np.ndarray` | 由 NAV 表算 `(T, 8)` float32 特徵，NaN/inf 填 0，滾動只用過去。 |
| `day_label_array(nav_index, labels_df: pd.DataFrame, scale: str = "main") -> np.ndarray` | 標注段 → `(T,)` int64 逐日標籤，含頭含尾、空隙為 `-1`；超出 NAV index 的段忽略。 |
| `boundary_target(day_labels: np.ndarray) -> np.ndarray` | 逐日標籤 → `(max(T-1, 0),)` float32 邊界目標；兩天都有標籤且不同才為 `1.0`。 |
| `direction_mask(day_labels: np.ndarray, min_len: int, band_days: int) -> np.ndarray` | `(T,)` float32 方向 loss 遮罩：剔除短於 `min_len` 的段與邊界 ±`band_days` 的日子。 |
| `boundary_mask(day_labels: np.ndarray) -> np.ndarray` | `(T-1,)` float32 邊界 loss 遮罩：兩天都有標籤的 edge 為 1。**刻意不含**忽略帶與最短段限制——真邊界天生落在方向忽略帶內，沿用 `direction_mask` 會把所有正例濾掉（2026-12-09 修正的 bug）。 |
| `build_window(fund: str, start, end, cfg: dict \| None = None, scale: str = "main") -> dict` | 單一標注窗口 → 逐日特徵與標籤（含 `nav_index`、`truncated` 旗標）；`build_dataset` 用它組樣本。 |
| `build_dataset(windows=None, cfg=None, window=None, stride=None, scale="main") -> dict` | 全部窗口 → 上方契約的 `ds`；讀不到或天數不足的窗口進 `meta["skipped"]`。 |
| `save_dataset(ds: dict, path) -> Path` | 存 `.npz`（自動補副檔名），回傳實際路徑。 |
| `load_dataset(path) -> dict` | 讀回 `ds`，`meta` 反序列化。 |
| `lofo_folds(fund_codes, k: int \| None = None) -> list[dict]` | leave-one-fund-out 折：每折 `{"val_fund", "train_idx", "val_idx"}`，`k` 只取前 k 折。 |

常數：`LABEL_ORDER = ("up", "down", "range")`、`FEATURE_NAMES`（8 欄）。

### 2.2 `trendseg.model`（純 numpy 網路）

| 介面 | 用途 |
|---|---|
| `init_params(rng, in_features, hidden=48, cfg=None) -> dict` | 初始化 11 個參數陣列（3 層 dilated Conv1d＋殘差＋兩個線性頭），回傳 dict。 |
| `forward(params, X) -> tuple[np.ndarray, np.ndarray]` | `X (B,T,F)` → `(dir_logits (B,T,3), bnd_logits (B,T-1))`；`T=1` 時第二個是 `(B,0)`。 |
| `softmax(logits) -> np.ndarray` | 沿最後一軸的數值穩定 softmax。 |
| `loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=None, class_weight=None, bnd_weight=None, bnd_mask=None, dir_weight=None) -> tuple[float, dict]` | 方向 CE（只看 `mask>0`）＋ `bnd_weight`×邊界 BCE，並回傳全部梯度。`bnd_mask` 決定哪些 edge 算邊界 loss（`None` 時回退舊的 `pair_mask` 行為）。`cfg` 會讀四項升級鍵（σ 軟標籤、Tversky、local feats、offset aux），全部預設關＝與舊行為逐位相同。 |
| `soften_boundary_targets(y_bnd, mask, sigma) -> np.ndarray` | 金標邊界換成高斯軟標籤（多邊界取 max 後正規化）；`sigma<=0` 原樣回傳。 |
| `bnd_head_dim(in_features, hidden, cfg=None) -> int` | 邊界頭輸入寬：預設 `2H`，`bnd_local_feats=true` 時 `2H+2F`；train 端用它對齊參數維度。 |
| `param_norm(params) -> float` | 所有參數的 L2 norm（測試／監控用）。 |
| `save_params(params, path) -> Path` / `load_params(path) -> dict` | 參數存讀 `.npz`；`save_params` 另寫 `meta_hidden_dim`／`meta_in_features`／`meta_bnd_in_dim`／`meta_bnd_local_feats`，`load_params` 優先讀檔內維度、舊 npz 缺鍵則由 `c1_w` 推 hidden 並補 `off_w/off_b` 為 0（舊 artifact 照常載入）。 |

常數：`KERNEL = 5`、`DILATIONS = (1, 2, 4)`（即 `[model].dilations` 的預設值）、`N_DIR = 3`、`PARAM_KEYS`（11 個）；`[model].multiscale_span` 預設 `0`（雙解析度支路關閉，見 §3 `[model]`）。

### 2.3 `trendseg.train`（訓練骨架，預設不訓練）

| 介面 | 用途 |
|---|---|
| `TrainConfig`（dataclass）／`TrainConfig.from_cfg(cfg=None) -> TrainConfig` | 訓練超參：`epochs, lr, batch_size, weight_decay, patience, seed, hidden`；`from_cfg()` 從 `config.toml` 讀並驗證。 |
| `Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)` + `.step(params, grads) -> None` | 手寫 Adam（含 weight decay 與 bias correction），in-place 更新。 |
| `batches(n, batch_size, rng) -> list[np.ndarray]` | 打散索引並切 batch（最後一批不丟）。 |
| `batch_loss(params, ds, idx, cfg=None) -> tuple[float, dict]` | 只切片不讀檔的單批 loss／梯度，轉呼 `model.loss_and_grads`。 |
| `train_loop(ds, tcfg, *, allow_training=False, log=print, max_steps=None) -> dict` | 訓練主迴圈；`allow_training` 不為 `True` 直接 `raise RuntimeError`。回傳 `{history, params, best_loss, n_steps, stop_reason}`。 |
| `run_cv(ds, tcfg, k=None, *, allow_training=True, log=print) -> dict` | 用 `lofo_folds` 逐折訓練，回傳每折的 `params`／`best_loss`；**只回報訓練 loss，不算任何評估指標**。 |
| `evaluate_predictions(pred_by_window, windows=None, cfg=None, log=print)` | 把預測交給 `eval.evaluate_all()`；`eval` 匯入失敗時印警告回 `None`。 |
| `main(argv=None) -> int` | CLI 入口（`--dataset`／`--cv`／`--k`／`--out`）；未開守門時回 `2`。 |

常數：`TRAIN_ENV_VAR = "TRENDSEG_ALLOW_TRAIN"`。

### 2.4 `trendseg.decode`（segment 級 DP）

| 介面 | 用途 |
|---|---|
| `labels_from_segments(segments: Iterable[tuple], index) -> np.ndarray` | 段清單 → `(T,)` int64 逐日標籤（`0/1/2`，未覆蓋為 `UNLABELLED=3`）。 |
| `segments_from_labels(labels, index) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]` | 逐日標籤 → 段清單（run-length、含頭含尾；`3` 會切開段）。 |
| `min_len_violations(segments: Iterable[tuple], cfg=None, *, index=None) -> list[dict]` | 找出長度不足的 `up`/`down` 段（`range` 永不檢查）。 |
| `decode_segments(direction_probs, index, cfg=None, boundary_probs=None) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]` | 逐日方向機率 → 合法且鋪滿窗口的最佳分段（`O(T)` DP）。 |
| `decode_labels(direction_probs, index, cfg=None, boundary_probs=None) -> np.ndarray` | 上者的逐日版本，回 `(T,)` int64。 |
| `segment_cost(direction_probs, segments, index, cfg=None, boundary_probs=None) -> float` | 算一組分段的 DP 目標分數；不合法回 `-inf`（可驗證 DP 是否真的最佳）。 |

常數：`LABEL_ORDER`、`IDX_UP=0`、`IDX_DOWN=1`、`IDX_RANGE=2`、`UNLABELLED=3`。

目標函式（越大越好）：

```
Σ_段 [ Σ_t log p[t, label] + range_stay_bonus·(段長，僅 range)
        + boundary_weight·Σ_b 邊界對數似然(bp_norm[b]) ] − switch_penalty·(段數 − 1)

bp_norm = normalize_boundary_probs(boundary_probs, cfg)
        # [decode].boundary_norm="none"：原值；"percentile"：逐窗 q_low~q_high 映射到 0~1
```

轉移限制：相鄰段標籤必須不同；`up`/`down` 段長 ≥ `min_len`（預設 5，2026-12-09 由 10 下修）；`range` 無下限。

### 2.5 `trendseg.eval`（只比對，不產生預測）

| 介面 | 用途 |
|---|---|
| `segments_from_labels(df: pd.DataFrame, scale: str = "main", merge: bool \| None = None) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]` | 標注 CSV → 段清單；預設依 `MERGE_ADJACENT=True` 併掉相接且同標籤的接縫。 |
| `day_labels_from_segments(segments, index) -> np.ndarray` | 段清單 → `(T,)` int64（未覆蓋填 `NA_CODE=3`）。 |
| `boundary_positions(segments, index) -> np.ndarray` | 把所有段「起點」映射成交易日位置（排除位置 0、去重、遞增）。 |
| `match_boundaries(pred_pos, gold_pos, tol_days: int) -> list[dict]` | 一對一貪婪配對，保證 `tp <= min(n_pred, n_gold)`。 |
| `boundary_prf1(pred_segments, gold_segments, index, tol_days=None, cfg=None) -> dict` | 邊界 precision／recall／F1；`tol_days=None` 讀 `[labeling].boundary_tolerance_days`（預設 5）。 |
| `segment_count_ratio(pred_segments, gold_segments) -> float` | 預測段數 ÷ 金標段數。 |
| `direction_agreement(pred_segments, gold_segments, index, band_days=None, gold_df=None, cfg=None) -> dict` | 逐日方向一致率，只算金標邊界 ±`band_days`（預設 3）以外的日子。 |
| `evaluate_window(nav_index, pred_segments, gold_df: pd.DataFrame, cfg=None) -> dict` | 單一窗口總評（邊界＋方向＋段數）。 |
| `aggregate(per_window) -> dict` | 跨窗彙總：`micro`（總 tp/fp/fn）、`macro_boundary_f1`、`median_boundary_f1`、`windows_ge_0_6`、`count_ratio_median`、`direction_rate_mean`、`windows_count_within_30pct`、`merged_pairs`、`windows`。 |
| `evaluate_all(pred_by_window: dict, windows=None, cfg=None) -> dict` | 一次評多窗；`pred_by_window` 的鍵是標注檔 stem `<fund>_<start>_<end>`。 |

約定：**邊界 = 段的起點**，窗口第一段的起點不算預測目標，所以 `T` 日窗口最多 `T-1` 個邊界；容差以交易日位置計，不用日曆日。

還有一條會影響分數的規則：`MERGE_ADJACENT = True`。相接（或重疊）且同標籤的相鄰段會先併成一段再算邊界——這種接縫在逐日標籤上完全看不見，留著只會變成必然的 FN（例如週五收 `up`、週一同樣收 `up`，日曆上不相接但逐日標籤連續）。`boundary_prf1` 會回報 `merged_pairs`（金標側實際併掉的接縫數）與 `merged_pairs_pred`，方便確認分數沒有因為這條規則被美化。需要看原始檔案原樣時，`segments_from_labels(..., merge=False)`。

---

## 3. `config.toml` 相關設定

### 推論粒度：balanced / fine

`merge_short_span` 與 `boundary_weight` 這兩個解碼參數決定「切得多細」。預設（`balanced`）把 span < 2 交易日的碎片段併掉，得到比較乾淨的段數；需要更細時 `tools/predict_logic.py` 提供 `granularity="fine"`：

| 項目 | `balanced`（預設） | `fine` |
| --- | --- | --- |
| `merge_short_span` | 照 `config.toml`（2） | 強制 0（不合併短段） |
| `boundary_weight` | 照使用者輸入／config（0.05） | `max(輸入, 0.08)` |
| 段數（005223 / 001092） | 41 / 34 | 47 / 40 |

入口：`predict_logic.infer(..., granularity="fine")`、`predict_logic.redecode(result, weight, granularity="fine")`、`scripts/predict_stage2.py --fine`、GUI「03 解碼」的勾選框。回傳的 `summary` 會帶 `granularity`／`granularity_text`／`merge_short_span`，GUI 的摘要行在 fine 時追加「細分模式」。`config.toml` 不變——細分只是單次推論的選擇，不會改動預設部署。

### `[training]`

| 鍵 | 預設 | 意義 |
|---|---|---|
| `window` | `200` | 滑窗長度（交易日）。1 年期窗口約 245 日，250 切不出樣本，故 2026-12-08 由 250 改為 200。 |
| `stride` | `20` | 滑窗步幅（交易日）。 |
| `[scale.main].min_len` | `5` | `up`/`down` 最短交易日數；同時是 `direction_mask`、手動標注驗證與 `decode` 的硬約束來源。2026-12-09 由 10 下修到 5（既有語料沒有 5–9 日段，效果見 README「最短段放寬到 5 日」）。 |
| `[scale.main].warn_len` | `20` | 只影響標注工具的警告，不影響訓練。 |
| `[labeling].ignore_band_days` | `1` | 方向 loss 遮罩與方向一致率共同使用的邊界忽略帶（交易日）。2026-12-11 由 3 改為 1：`min_len=5` 之後 5–6 日段在兩端各忽略 3 日就沒有殘餘日數，`direction_mask` 對它們全為 False（實測 518 個 5–9 日段中 65 段零監督、受監督天數 train 598→1,915／dev 68→247／test 217→728）；降到 1 後這些段才有方向監督（`docs/band1_retrain.json`）。 |
| `[labeling].boundary_tolerance_days` | `5` | 邊界配對容差（交易日），`boundary_prf1` 預設值來源。 |

### `[model]`

| 鍵 | 預設 | 意義 |
|---|---|---|
| `hidden` | `64` | 三層卷積的隱藏寬度 `H`（同時決定 `bnd_w` 的輸入寬 `2H`）。2026-12-09 起預設改為與設定 D 一致。 |
| `dilations` | `[1, 2, 4]` | 三層膨脹卷積的膨脹率（決定感受野）。窄感受野 `[1,1,1]`（test 0.5026）與 `[1,2,2]`（0.5598）明顯更差，`[1,2,6]` 的 ensemble 0.5949 也低於預設的 0.6058，故維持 `[1,2,4]`（`docs/band1_retrain.json`）。 |
| `multiscale_span` | `0` | >0 時啟用雙解析度支路（`multiscale_span` 為粗解析度的 block 日數）；`0`＝關閉。實測 `3`／`5` 皆無增益。 |
| `class_weight` | `[1.0, 1.0, 1.0]` | `up`/`down`/`range` 的交叉熵倍率（純倍率，不是類別頻率重加權）；除數仍是未加權有效日數。 |
| `short_boost_max_days` | `15` | 標注段長 ≤ 此交易日數時，整段的每日方向 loss 乘上 `short_boost_weight`；`0` = 關閉。2026-12-11 起預設 15（`train_data.short_segment_weight` 算成 `dir_weight`，經 `build_dataset` → `batch_loss` → `loss_and_grads(dir_weight=...)`）。 |
| `short_boost_weight` | `2.0` | 中短段每日方向 loss 的倍率（與 `class_weight` 同型的純倍率，除數不變）；`<=1.0` = 關閉。3 種子重訓後 test F1 0.6012→0.6259、召回 0.485→0.523、邊界 MAE 1.373→1.247，dev 0.6851→0.6836（`docs/short_boost_results.json`）。 |
| `bnd_weight` | `0.1` | 邊界 BCE 相對方向 CE 的權重。2026-12-09 掃描 0.0–0.8 後由 0.3 改為 0.1（`docs/stage2_bnd_sweep.md`）。 |
| `bnd_target_sigma` | `0.75` | >0 時把金標邊界換成高斯軟標籤（σ 以 edge 索引為單位）。**2026-12-09 起預設 0.75**：3 個官方種子重訓後 test w05 0.637→0.670、bw 0.15 0.654→0.676，train−test gap 0.19→0.15（`docs/bnd_experiment.md`）；**這些 F1 是邊界頭 mask bug 修正前量測的**，修正後重訓見 §7(d) 與 `docs/boundary_fix_results.md`（部署解碼 test 0.650、邊界 MAE 1.85）。`0.0` 可回到舊的硬標籤行為。 |
| `bnd_loss` | `"bce"` | `"bce"`（預設）或 `"tversky"`；Tversky `= 1 - TP/(TP + α·FP + β·FN)`。實驗顯示 `α=0.3/β=0.7` 換到 recall +0.089，但 precision −0.08、F1 雜訊級、段數比 1.09（過切），**預設不用**。 |
| `tversky_alpha`／`tversky_beta` | `0.3`／`0.7` | 只在 `bnd_loss="tversky"` 時有意義（FP／FN 權重；β>α 壓「該切沒切」）。 |
| `bnd_local_feats` | `false` | `true` 時邊界頭多接 `X[t+1]-X[t]` 與 `X[t]-X[t-1]`（`bnd_w` 由 `2H` 變 `2H+2F`）。實驗：單用或配 σ0.75 都只有 +0.004，**預設關**。 |
| `offset_aux_weight`／`offset_max` | `0.0`／`10` | 輔助「到下一個邊界的有號距離」回歸頭（只幫表徵、不改解碼）；`|target|>offset_max` 的 edge 遮罩。實驗：**無效**（F1 −0.0011），預設關。 |
| `dropout` | `0.0` | **目前讀入但未實作**（純 numpy 模型沒有 dropout）；**已決議保留為未來旋鈕**，不要刪。 |

可選的雙解析度支路（`multiscale_span>0` 時啟用，預設 `0` 關閉）：把細解析度的 hidden 序列用 `multiscale_span` 日 block-mean 池化成粗解析度序列，經 2 層粗 conv 後以最近鄰上採樣回原長度、併回 hidden 再進方向頭與邊界頭，讓模型同時看到「日級」與「週級」的形狀。支路已在 `trendseg/model.py` 實作完成，但 2026-12-11 在 173 窗語料上實測 `span=3`／`span=5`（seed0）test F1 **0.5876**／**0.5921**、dev 0.5957／0.5953，都低於預設 `[1,2,4]`（test 0.6058），因此**保留實作、預設關閉**，只作為可重跑的實驗旋鈕（`docs/band1_retrain.json`）。

### `[train]`

| 鍵 | 預設 | 意義 |
|---|---|---|
| `epochs` | `80` | 最大 epoch 數（2026-12-09 起預設改為與設定 D 一致）。 |
| `lr` | `0.001` | Adam 學習率。 |
| `batch_size` | `16` | 每批樣本數。 |
| `weight_decay` | `0.0001` | 直接加在梯度上的 L2 係數。 |
| `patience` | `8` | 連續多少 epoch 沒有改善就早停（`stop_reason="early_stop"`）。 |
| `seed` | `0` | 打散與初始化的隨機種子。 |

### `[decode]`

| 鍵 | 預設 | 意義 |
|---|---|---|
| `switch_penalty` | `0.0` | 每個額外段落的懲罰，越大越傾向少段。 |
| `seg_prior_weight` | `0.0` | 段數先驗（2026-12-13 新增）：每段額外成本 `w × log((T+1)/μ)`，`μ = prior_segments_per_100 × T / 100`。`0`＝關閉（與舊行為逐位相同）；`1` 約等於 Poisson 段數後驗；負值＝每段給獎勵（往多切拉）。3 種子 × 7 權重實測 **w=0 最好**（dev 0.5987、test 0.5892；w>0 更少切、w<0 過切都更差），故維持關閉；實驗見 `docs/decode_calibration_2026-12-13.md`。 |
| `prior_segments_per_100` | `4.33` | 段數先驗的目標密度（段／100 交易日），由語料 2,236 段 / 51,631 交易日常數而來（2026-12-09）。只影響 `seg_prior_weight≠0` 時的成本。 |
| `boundary_weight` | `0.05` | 邊界機率項在 DP 目標裡的權重（只有傳入 `boundary_probs` 時才有效果）。2026-12-09 邊界頭修好後重掃，預設由 0.15 改為 0.05（`boundary_norm="percentile"` 下 test/dev 兼顧 F1 與邊界誤差）。 |
| `boundary_norm` | `"percentile"` | 邊界機率的正規化：`"none"`（原始值、舊行為）或 `"percentile"`（逐窗用 `boundary_norm_low`～`boundary_norm_high` 分位數線性映射到 0–1）。修好邊界頭後機率排序可信（test AUC 0.84）但絕對值偏小，這層讓 `boundary_weight` 真正影響切點。 |
| `boundary_norm_low` / `boundary_norm_high` | `70` / `95` | `"percentile"` 的分位數上下界：只有最突出的 5% edge 吃滿 1、低於 70% 分位數的 edge 歸 0（避免過切）。 |
| `boundary_norm_min_span` | `0.001` | `q_high - q_low` 小於此值時視為「這個窗口沒有可信峰值」，邊界項全關（防雜訊放大）。 |
| `merge_short_span` | `2` | 解碼後把 span 小於此值的段併入較長鄰段（標籤取吸收方）；`0` 關閉。修正邊界頭後短 `range` 碎片是主要誤差來源：3 種子平均 test F1 0.651→0.686、段數比 1.14→0.90、配對 MAE 1.74→1.65（`docs/merge_short_results.json`）。2026-12-11 在 band1 權重上重掃 merge 0/2/3/5：test F1 0.5984／**0.6120**／0.6074／0.6058、dev 0.6445／**0.6649**／0.6667／0.6579、段數比 0.83／**0.67**／0.65／0.64 → 取 **2**（切分更細、F1 最高；見 `docs/band1_retrain.json` 的 `granularity_sweep_20261211`）。 |
| `refine_band` | `4` | >0 時，DP 解出的切點會移到 ±`refine_band` 交易日內的 boundary 機率峰值（`postprocess.refine_boundaries`，在 `decode_segments` 內自動套用）；`0` 關閉。修好邊界頭後才有效：test 邊界 MAE **1.73**、±1 日 **69.5%**（3 種子平均，`refine_score="raw"`；參數掃描見 `docs/boundary_fix_results.md`）。 |
| `refine_score` | `"raw"` | refine 找峰時用哪一組機率：`"norm"`（DP 用的正規化值）或 `"raw"`（`boundary_probs` 原始值）。百分位正規化會壓縮峰值差異，raw 讓切點更貼極值；DP 的邊界項仍用正規化值（test 配對 MAE 1.847→1.726、±1 66%→69.5%）。 |

> 補充：`decode.py` 另外會讀 `[decode].range_stay_bonus`（`range` 每多待一天的加分）。**已決議保留為未來旋鈕**（2026-12-06）：`config.toml` 現在有這個鍵，預設 `0.0`＝關閉；要調這個行為只改設定，程式不用動。

---

## 4. 訓練守門（兩道）

1. **環境變數**：`trendseg/train.py` 的 `main()` 第一件事就檢查 `os.environ["TRENDSEG_ALLOW_TRAIN"] == "1"`，不成立時印出警告區塊並 `return 2`（不訓練、不寫檔）。因此 `python -m trendseg.train --dataset …` 在一般 shell 下**不會**訓練。
2. **函式參數**：`train_loop(ds, tcfg, allow_training=False, …)` 在 `allow_training` 不為 `True` 時直接 `raise RuntimeError`（訊息含 `TRAIN_ENV_VAR` 名稱）。即使有人繞過 CLI，也必須顯式傳 `allow_training=True`。

要真的跑起來（**本專案尚未做過**）：

```powershell
$env:PATH = "C:\Users\user\anaconda3\envs\machine_learning\Library\bin;" + $env:PATH
$env:TRENDSEG_ALLOW_TRAIN = "1"
python -m trendseg.train --dataset data/derived/dataset.npz --out runs/train
```

`data/derived/dataset.npz` 目前不存在——必須先用 `train_data.build_dataset()` 產生並 `save_dataset()` 存檔，`train.py` 才會有事做（它只吃 `--dataset` 指定的檔，不在內部讀 `data/`）。`artifacts/*.npz` 是 Stage 2 權重，不是訓練資料集。

---

## 5. 已知資料限制（照實寫）

| 事實 | 影響 |
|---|---|
| 舊語料 29 窗；現行 **183 窗、5,347 段、84 檔標的**（17 指數＋67 基金；B 組 6 窗後） | 樣本量已明顯變大；test 已由 5 檔擴為 **8 檔（29 窗／796 邊界）**，dev 4 檔，其餘進 train。 |
| 200 日滑窗、stride 20 之後 **2,715 個樣本、183 窗**（舊語料 250 日時只有 425 個樣本） | 逐窗隨機切分的驗證集會嚴重洩漏（相鄰窗口高度重疊）。 |
| `018147_20230317_20231205` 只有 164 個交易日 | 不足一個窗，`build_dataset()` 直接跳過（進 `meta["skipped"]`）。 |
| `012553_20210721_20261204` 淨值只到 **2025-03-05**，但標注延伸到 2026-12-04 | **已決議（2026-12-06）：超出 NAV 的 9 段視為無效**，不參與訓練也不參與評估；不刪原檔，日後補抓到淨值可直接回收。該窗只有 3 段有實際交易日，全語料有效段數為 **499/508**。`build_window` 會標 `truncated=True`，`eval` 與段數比只算 NAV 內看得見的段。 |
| `161725` 一檔佔 **123/5,347 段**（約 2.3%），`SH000001` 226 段（約 4.2%） | 評估**必須**按標的分組（`train_data.lofo_folds`），並分開報 median per-fund；不可用逐窗隨機切分。 |

2026-12-11 新增 B 組 6 窗（326 段），test 由 23 窗增至 29 窗（含 600028），官方 artifacts 未更換，理由見 `docs/b6_corpus_3seed.json`。

因此驗收與報告的最低要求：
- 用 `lofo_folds()` 做 LOFO，**不要**用 `train_test_split` 之類的逐窗隨機切分。
- 除了 micro（總 tp/fp/fn）之外，也要報 `aggregate()` 的 `median_boundary_f1` 與 per-window 分佈，避免被 `161725` 一個窗口主導。
- 段數比、方向一致率同樣要分窗看，不要只看總平均。

---

## 6. 驗證現況（2026-12-08 實測）

四個新測試檔皆為自製 check 收集器（無 pytest）：全部通過時印 `ALL PASS n/n` 並以 exit code 0 結束。執行方式：

```powershell
$env:PATH = "C:\Users\user\anaconda3\envs\machine_learning\Library\bin;" + $env:PATH
python -X utf8 tests/test_train_data.py
python -X utf8 tests/test_train_arch.py
python -X utf8 tests/test_decode.py
python -X utf8 tests/test_eval.py
```

| 測試檔 | checks | 涵蓋重點 |
|---|---|---|
| `tests/test_train_data.py` | **26** | 切窗、8 欄特徵、逐日標籤、邊界目標、方向遮罩、資料集組裝、`.npz` roundtrip、LOFO 折；另有以 `161725` 與全部 29 個窗口跑的真實資料端到端檢查。 |
| `tests/test_train_arch.py` | **41** | 參數形狀、`T=1` 邊界、數值梯度檢查（**最大相對誤差 6.4e-09**）、mask／class_weight／`dir_weight` 語意、兩道訓練守門、Adam 下降、存讀參數、softmax 與 batching。 |
| `tests/test_decode.py` | **27** | 精確還原、全 `range`、短 `up` 不成段、`boundary_probs` 修正偏移、DP 優於貪婪、`switch_penalty` 效果、空／單日邊界、DataFrame 與 ndarray 等價、隨機合法性；T=300 連續解 200 次實測 0.33s（約 1.6–1.7ms／次）。 |
| `tests/test_eval.py` | **23** | 段↔逐日轉換、邊界位置對齊、一對一配對、容差邊界、空集合約定、段數比與 F1 共用同一份「合併＋裁切＋去不可見切點」視圖、方向一致率忽略帶、`evaluate_window`、micro vs macro、`merged_pairs` 統計、相鄰同標籤合併規則（含週五→週一跨週末）、超出 NAV 與零交易日段的裁切、`evaluate_all` 的 oracle 與真實金標檢查。 |

合計 **76 checks**。這些測試證明的是**介面與數學正確性**（包含手寫反向傳播與 DP 最優性），不是模型效果。

---

## 7. 三個刻意設計決策

**(a) 邊界不當模型輸入，而是由方向輸出推導。**
模型同時輸出 `dir_logits (B,T,3)` 與 `bnd_logits (B,T-1)`，但邊界**不是**獨立輸入給解碼器的類別；`decode` 用方向機率決定段落、只用 `boundary_probs` 當額外的似然項（`boundary_weight`）。理由：邊界集合必須跟逐日方向標籤一致（段與段之間才會有邊界），若允許模型自由給邊界，就會出現「邊界在 `range` 中間」或「同標籤之間有邊界」這種自相矛盾的輸出，還得靠後處理硬修。

**(b) `up`/`down` 最短 10 交易日、`range` 無下限，靠 DP 硬約束而非後處理合併。**
`min_len` 是解碼 DP 的**轉移限制**：不可能產生 3 天的 `up` 段，也不需要事後把短段併掉。後處理合併會出現「合併後又違反其他規則」的連鎖問題（合併兩段可能讓新段跨越 `range` 或讓相鄰段變同標籤），而 DP 在一次求解內就保證輸出合法：相鄰標籤不同、`up`/`down` 夠長、鋪滿整個窗口。`range` 不設下限是因為盤整本來就可能很短，硬拉長會扭曲金標。

**(c) 模型用純 numpy 手寫前後向，因為環境沒有 torch，且本階段只要架構。**
`machine_learning` 環境只有 numpy／pandas／scipy／matplotlib／scikit-learn／akshare，沒有 `torch`。與其為此引入新依賴或半殘的 autograd，不如把 forward／backward 寫成可被數值梯度檢查驗證的顯式實作（最大相對誤差 6.4e-09），換來：零外部依賴、可完整單元測試、可精確控制 loss 語意（mask、class_weight、bnd_weight）。代價是沒有 GPU、沒有 dropout／optimizer 生態，模型規模必須維持很小——這在目前 2,715 個樣本的階段不是瓶頸。

**(d) 邊界 loss 的有效性遮罩與方向 loss 的忽略帶必須分開。**
2026-12-09 找到並修正一個沉默的 bug：`loss_and_grads` 舊版用 `0.5·(mask[:-1] + mask[1:])` 當邊界 loss 遮罩，而 `mask` 是 `direction_mask`（真邊界前後 `ignore_band_days=3` 天設 0）。真邊界 edge 的兩天都落在忽略帶內 → 遮罩全 0 → **所有正例被排除**，邊界頭只學到「永遠不是邊界」（實測 test AUC 0.466、預測機率均值 2.4e-4），解碼的邊界項因此形同虛設、邊界只能靠方向機率與視窗切分推出來。修法：`train_data.boundary_mask` 只要求兩天都有標籤，`model.loss_and_grads` 接受可選 `bnd_mask`（`None` 時保留舊行為以相容舊資料集）。修好後 test AUC 0.84、「切點平均機率 0.24 vs 非切點 0.07」。

---

## 8. 下一步（尚未開始，勿宣稱完成）

1. **補齊候選檔**：`data/candidates/` 目前只有 9 個，且尚未轉成標注；先擴充窗口數，樣本數才有機會離開 425 這個量級。
2. **建立 baseline 對照**：在同樣的 LOFO 切分下，用最簡單的 baseline（例如「全 `range`」、HMM 預標器輸出直接當預測、或規則式斜率分段）算出邊界 F1／方向一致率／段數比，之後任何模型都必須贏過它才有意義。README 的驗收門檻是邊界 F1 ≥ 0.6、方向一致率 ≥ 0.8、段數差 ≤ 30%、且至少 4 檔基金。
3. **跑 LOFO 交叉驗證**：`train_data.lofo_folds()` + `train.run_cv()` + 逐折 `decode` + `eval.evaluate_all()`，並分開報 median per-fund。這一步需要先決定「每折的預測怎麼產生」，目前 `run_cv()` 只回報訓練 loss，評估鏈還沒接上。

三件都還沒做：**沒有訓練成果、沒有 baseline 數字、沒有 LOFO 交叉驗證結果**。

> 2026-12-09 更新：以上三件都已完成（baseline 見 `docs/baseline_stage0.json`、Stage 1 見 `docs/stage1_results.json`、Stage 2 見 `docs/stage2_results.json`），本節保留為當時的待辦紀錄；最新狀態以 README §5 與各結果 JSON 為準。

---

## 9. 匯出（把推論結果落地）

推論結果可以寫成檔案，GUI 與命令列共用同一支 `trendseg/predict_logic.py`：

| 介面 | 說明 |
|---|---|
| `EXPORT_KINDS` | `("segments", "daily", "json")`；GUI 另可直接存走勢圖 PNG。 |
| `suggest_export_path(result, out_dir, kind, ...)` | 組出 `<代碼>_<起>_<迄>_predict.<ext>`；逐日 CSV 與分段 CSV 同 stem 時自動加 `_1`。 |
| `segments_dataframe(result)` | 欄位 `segment_id, fund, start_date, end_date, label, span_days, direction_share, mean_boundary_prob`。 |
| `daily_dataframe(result, include_probs=True)` | 欄位 `date, nav, log_nav, label`，`include_probs` 時再加 `p_up, p_down, p_range, p_boundary`。 |
| `export_result(result, out_dir=None, kinds=("segments","daily","json"), include_daily_probs=True, daily_path=None)` | 一次寫多個檔，回實際路徑清單。 |
| `export_png(figure, path)` | 把 matplotlib figure 存成 PNG（GUI 用它匯出走勢圖）。 |

- GUI：footer 的「匯出結果」（`Ctrl+E`）開 `ExportDialog`，四個勾選（分段摘要／逐日資料（可加機率）／JSON／PNG）、可選資料夾、thread 匯出；成功後列出檔名並可開資料夾。
- 命令列：`scripts/predict_stage1.py`／`predict_stage2.py` 的 `--export --out-dir DIR`，另有 `--out-csv`／`--out-daily`／`--no-daily-probs`。
- 測試：`tests/test_export.py`（42 checks）。

## 10. 解碼後處理實驗（結論：不採用）

`trendseg/postprocess.py`＋`scripts/tune_postprocess.py` 實作三個針對「邊界偏移」與「under-segmentation」的後處理，在 seed0 模型（當時 `config` 預設 `boundary_weight=0.15`；邊界頭 bug 修正前的模型）上量測：

| 後處理 | dev micro F1 | test micro F1 | 結論 |
|---|---|---|---|
| baseline（純 DP） | 0.658（段數比 1.000） | 0.663（P 0.696／R 0.633、段數比 0.908、邊界誤差中位 2.00、IoU 0.566） | — |
| `refine_boundaries`（±3 交易日找 boundary 峰值） | 0.625／0.612／0.549（三組參數） | — | 變差，不做 |
| `split_long_segments`（段長 >60 補切） | — | — | 無效：92 個長段中 91 個兩半 `argmax` 相同 |
| `adaptive_boundary_weight`（目標段密度 4.33 段/100 日） | 0.668 | 0.669（P 0.707／R 0.635、段數比 0.897、誤差 2.00、IoU 0.559） | 只 +0.006，且不如直接把 `boundary_weight` 降到 0.10（test 0.675） |

根因：模型的 `boundary_probs` 平均只有 **1.84e-4**、p99 2.69e-3、最大 0.092——切點機率本身接近噪聲，後處理只是在噪聲上做啟發式。**因此不進 `config.toml` 預設、不進推論路徑**；模組保留為可重跑的實驗工具與負面證據（`docs/postprocess_results.json`／`.md`、`tests/test_postprocess.py` 43 checks）。

**2026-12-09 補記（修正 mask bug 之後）**：上表的負面結論前提是邊界頭塌成常數。修好後 boundary 機率有排序資訊（test AUC 0.84），`refine_boundaries` 翻身：

| 設定（seed0、percentile q70/q95 + bw 0.05） | test F1 | test MAE | test ±1 | dev F1 | dev MAE | dev ±1 |
|---|---|---|---|---|---|---|
| 無 refine | 0.666 | 2.22 | 49% | 0.621 | 2.51 | 43% |
| refine band 3（正規化機率找峰） | 0.656 | 1.78 | 66% | 0.621 | 1.90 | 64% |
| **refine band 4 + raw（現行）** | **0.651** | **1.73** | **69.5%** | **0.653** | **1.59** | **69.7%** |

因此 **`refine_band=4`＋`refine_score="raw"` 已寫入 `config.toml` 並進推論路徑**（`decode_segments` 在有 `boundary_probs` 時自動套用；DP 仍用正規化機率，refine 在原始機率上找峰）；`split_long_segments`、`temperature`、adaptive 沒有在修正後重測，維持不採用。三個修正後種子的正式分數：test F1 0.651 ± 0.004、邊界 MAE 1.73、±1 日 69.5%，dev F1 0.653、MAE 1.59（`docs/boundary_fix_results.md`）。再把 <5 交易日的碎片段併入鄰段（`[decode].merge_short_span=5`）後，test F1 **0.686 ± 0.006**、MAE **1.65**、±1 68.5%、段數比 1.14→**0.90**，dev F1 **0.706**、MAE 1.62（`docs/merge_short_results.json`）。

## 11. 多模型平均推論（ensemble）

推論有兩種模式，共用同一套解碼鏈（`decode_segments` → `refine` → `merge_short`）：

| 模式 | 入口 | 模型 | 說明 |
|---|---|---|---|
| 單一模型 | 預設 | `artifacts/stage2_slice_seed0_params.npz` | GUI 權重檔欄位／CLI `--model` |
| 3 種子平均 | GUI 勾「3 種子平均（較準，慢約 2 倍）」／CLI `--ensemble` | `stage2_slice_seed{0,1,2}_params.npz` | `tools/predict_logic.load_ensemble()` |

實作：`predict_logic.window_probs()` 收到 model list 時，對每個模型各跑一次 `run_stage2.window_probs()`，再把**逐日方向 softmax** 與**邊界 sigmoid** 在機率空間算術平均；`infer(..., ensemble=True)` 會忽略傳入的 `model_path`、把結果的 `model_name` 設成 `ensemble(seed0+seed1+seed2)`。Stage 1 GBDT 沒有多種子，`ensemble=True` 會丟 `ValueError`。

量測（143 窗語料、部署解碼 bw 0.05／percentile q70/q95／refine band 4 raw／merge 5，`docs/mixed_corpus_3seed.json` 的 `ensemble_20261210`）：

| 指標 | 單 seed0 | 三種子平均 | ensemble |
|---|---|---|---|
| test F1 | 0.6497 | 0.6392 | **0.6484** |
| 邊界 MAE（日） | 1.706 | — | **1.567** |
| ±1 日命中 | 0.675 | — | **0.706** |
| 短段精確率 | 0.538 | — | **0.586** |
| 段數比 | — | — | 0.905 |

結論：F1 與最好的單一 seed 持平，但**邊界位置、±1 日與短段精確率都明確變好**，因此 GUI 預設提供勾選（預設不勾，維持舊行為與速度）。訓練層的替代方案（hidden 96、epochs 140、bnd_weight 0.2、以及各自的 3 種子版本）都沒有可靠增益——`hidden 96` 單 seed test 0.6433、`epochs 140` 0.6552 但三種子平均僅 0.6400——所以目前最佳推論就是「現行三個模型取平均」。單次 566 交易日推論 0.07 秒 → 0.14 秒（特徵計算共用）。
