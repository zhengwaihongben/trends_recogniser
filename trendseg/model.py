"""模型骨架：純 numpy 的膨脹 1D 卷積 + 雙頭輸出。

架構（固定設計，不要自行更動）
------------------------------
輸入 X (B, T, F)

    → Conv1d(F→H, kernel=5, dilation=1, padding="same") + ReLU
    → Conv1d(H→H, kernel=5, dilation=2, padding="same") + ReLU
    → Conv1d(H→H, kernel=5, dilation=4, padding="same") + ReLU
    → 殘差：hidden = hidden + X @ res_w      # 保留輸入資訊，避免被卷積稀釋
    → dir_head : Linear(H → 3)               → direction_logits (B, T, 3)
    → bnd_head : Linear(2H → 1)              → boundary_logits (B, T-1)

為什麼邊界頭吃相鄰 hidden 的串接
--------------------------------
邊界是「t 與 t+1 之間」的事件，單看 h[t] 無法得知下一日的語境；把 h[t]、h[t+1]
串成 2H 維再投影，模型可以直接比較兩側狀態的差異，比只看 h[t] 好。

數值實作備註
------------
* 卷積以 im2col 實作（`np.lib.stride_tricks.sliding_window_view` + 依 dilation
  取樣），padding 一律補 0；`padding="same"` 由 `pad = (K-1)*d // 2` 保證 T 不變。
* 反向傳播全部解析手寫（conv / linear / CE / BCE），沒有 autograd、沒有 torch。
* 不支援 dropout：`[model].dropout` 由 train.py 讀入但不使用（刻意留白，等真的
  有資料再決定是否加正則）。forward 因此是純定的，方便數值梯度檢查。
* 參數一律 float32；若呼叫端傳入 float64 參數（測試的數值梯度檢查會這樣做），
  全部運算會自動跟著用 float64，梯度也回傳 float64。
* 本模組 import 期只依賴 numpy，不依賴 trendseg 其他 lane。

模組內固定的參數 key
--------------------
``c1_w c1_b c2_w c2_b c3_w c3_b res_w dir_w dir_b bnd_w bnd_b off_w off_b``

``off_w/off_b`` 是「到下一個邊界的有號距離」輔助回歸頭（``[model]
offset_aux_weight``，預設 0.0 = 完全不影響損失與解碼）。它永遠存在於參數 dict
（讓 grads key 固定），舊的 npz 沒有這兩個 key 時 :func:`load_params` 會補 0。

可選升級（全部由 cfg 開關，預設關閉＝與舊行為完全相同）
--------------------------------------------------------
* ``[model] bnd_target_sigma``（預設 0.0）：>0 時把邊界金標換成高斯軟標籤
  （σ 以 edge 索引為單位，多個金標取 max 後峰值仍為 1.0）。
* ``[model] bnd_loss``（``"bce"`` 預設／``"tversky"``）：Tversky loss
  ``1 - TP/(TP + α·FP + β·FN)``，``α=[model].tversky_alpha``（0.3）、
  ``β=[model].tversky_beta``（0.7）；解析梯度見 :func:`loss_and_grads`。
* ``[model] bnd_local_feats``（預設 false）：邊界頭輸入改成
  ``concat(h[t], h[t+1], X[t+1]-X[t], X[t]-X[t-1])``，``bnd_w`` 由 ``(2H,1)``
  變成 ``(2H+2F,1)``。``forward()`` 直接由 ``bnd_w`` 的列數判斷是哪一種，所以
  舊 npz 照樣載得進來。
* ``[model] offset_aux_weight``（預設 0.0）：輔助回歸頭（smooth-L1），只幫表徵
  學習，**不**進入解碼。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "PARAM_KEYS",
    "init_params",
    "forward",
    "softmax",
    "loss_and_grads",
    "param_norm",
    "save_params",
    "load_params",
    "soften_bnd_targets",
    "offset_targets",
    "bnd_in_dim",
]

#: 參數 key 的固定順序（grads 的 key 必須與 params 完全一致）。
PARAM_KEYS: tuple[str, ...] = (
    "c1_w",
    "c1_b",
    "c2_w",
    "c2_b",
    "c3_w",
    "c3_b",
    "res_w",
    "dir_w",
    "dir_b",
    "bnd_w",
    "bnd_b",
    "off_w",
    "off_b",
)

KERNEL = 5
DILATIONS = (1, 2, 4)
N_DIR = 3  # 0=up, 1=down, 2=range


# --------------------------------------------------------------------------- #
# 設定小工具（不 import dataio，保持本模組零內部依賴）
# --------------------------------------------------------------------------- #
def _cfg_val(cfg, *keys, default=None):
    """安全地讀巢狀 dict 設定；cfg 為 None 或缺鍵時回 default。"""
    node = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _as_float_array(value, size, default):
    """把設定值轉成長度 size 的 float 陣列（容忍 list / tuple / ndarray）。"""
    if value is None:
        value = default
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != size:
        raise ValueError(f"class_weight 長度應為 {size}，收到 {arr.size}")
    return arr


# --------------------------------------------------------------------------- #
# 邊界頭的目標 / 輸入佈局（可選升級用；預設路徑行為不變）
# --------------------------------------------------------------------------- #
def bnd_in_dim(hidden, in_features, cfg=None) -> int:
    """邊界頭的輸入維度：``2H``（預設）或 ``2H + 2F``（``bnd_local_feats``）。"""
    hid = int(hidden)
    feats = int(in_features)
    local = bool(_cfg_val(cfg, "model", "bnd_local_feats", default=False))
    return 2 * hid + (2 * feats if local else 0)


def _bnd_layout(params) -> tuple[int, int, bool]:
    """由 ``bnd_w``／``res_w`` 的形狀反推 ``(H, F, 是否用 local feats)``。

    刻意不讀 cfg：``forward()`` 拿到的參數可能是舊 npz（沒有 flag 可讀），
    形狀本身就是唯一可信的來源。兩種合法寬度以外一律報錯，避免靜默算錯。
    """
    bnd_rows = int(np.asarray(params["bnd_w"]).shape[0])
    hid = int(np.asarray(params["res_w"]).shape[1])
    feats = int(np.asarray(params["res_w"]).shape[0])
    if bnd_rows == 2 * hid:
        return hid, feats, False
    if bnd_rows == 2 * hid + 2 * feats:
        return hid, feats, True
    raise ValueError(
        f"bnd_w 的列數 {bnd_rows} 與 hidden={hid}／features={feats} 不相容"
        f"（應為 {2 * hid} 或 {2 * hid + 2 * feats}）"
    )


def soften_bnd_targets(y_bnd, sigma: float) -> np.ndarray:
    """把邊界金標（0/1）換成高斯軟標籤；``sigma<=0`` 時原樣回傳複本。

    σ 以 **edge 索引**為單位（例如 0.75～1.0）。每個金標邊界（``y_bnd >= 0.5``）
    在鄰邊展開 ``exp(-0.5*((e-j)/σ)^2)``，多個邊界取 max（峰值必為 1.0），最後
    與原標籤取 max——金標若是 0/1，結果就是「replace」，若本來就有軟值則不會
    被壓小。沒有金標邊界的樣本維持原樣（不會整條變 0）。
    """
    y = np.asarray(y_bnd)
    if y.ndim != 2:
        raise ValueError(f"y_bnd 必須是 (B,T-1)，收到 shape={y.shape}")
    out = y.copy()
    sig = float(sigma)
    if not np.isfinite(sig) or sig <= 0.0:
        return out
    edges = np.arange(y.shape[1], dtype=np.float64)
    for b in range(y.shape[0]):
        peaks = np.flatnonzero(y[b] >= 0.5)
        if peaks.size == 0:
            continue
        dist = edges[None, :] - peaks[:, None].astype(np.float64)
        gauss = np.exp(-0.5 * (dist / sig) ** 2).max(axis=0)
        out[b] = np.maximum(out[b].astype(np.float64), gauss).astype(y.dtype)
    return out


def offset_targets(y_bnd, max_dist: int) -> tuple[np.ndarray, np.ndarray]:
    """每個 edge 到「最近金標邊界」的有號距離（天數）與有效遮罩。

    正值＝邊界在前方（含腳下這條 edge），負值＝最近的邊界在後方；距離超過
    ``max_dist`` 的 edge 標成無效（``valid=False``，target 填 0）。同一條 edge
    到前後兩個邊界等距時取正值。回傳 ``(target (B,T-1) float64, valid (B,T-1) bool)``。
    """
    y = np.asarray(y_bnd)
    if y.ndim != 2:
        raise ValueError(f"y_bnd 必須是 (B,T-1)，收到 shape={y.shape}")
    batch, n_edges = y.shape
    kmax = max(int(max_dist), 0)
    target = np.zeros((batch, n_edges), dtype=np.float64)
    valid = np.zeros((batch, n_edges), dtype=bool)
    if n_edges == 0 or kmax == 0:
        return target, valid
    edges = np.arange(n_edges, dtype=np.int64)
    big = n_edges + kmax + 1
    for b in range(batch):
        peaks = np.flatnonzero(y[b] >= 0.5).astype(np.int64)
        if peaks.size == 0:
            continue
        # 下一個邊界（含自身）＝ searchsorted(..., "left") 命中的那個
        pos_next = np.searchsorted(peaks, edges, side="left")
        next_gap = np.where(
            pos_next < peaks.size, peaks[np.minimum(pos_next, peaks.size - 1)] - edges, big
        )
        # 上一個邊界（含自身）＝ searchsorted(..., "right") - 1
        pos_prev = np.searchsorted(peaks, edges, side="right") - 1
        prev_gap = np.where(
            pos_prev >= 0, edges - peaks[np.maximum(pos_prev, 0)], big
        )
        signed = np.where(next_gap <= prev_gap, next_gap, -prev_gap)
        ok = np.minimum(next_gap, prev_gap) <= kmax
        target[b] = np.where(ok, signed, 0)
        valid[b] = ok
    return target, valid


# --------------------------------------------------------------------------- #
# 初始化
# --------------------------------------------------------------------------- #
def _he(rng, fan_in, shape):
    """He 初始化（給 ReLU 前的卷積層）。"""
    std = np.sqrt(2.0 / max(1, fan_in))
    return (rng.standard_normal(size=shape) * std).astype(np.float32)


def _xavier(rng, fan_in, fan_out, shape):
    """Xavier 均勻初始化（給線性投影與兩顆頭）。"""
    limit = np.sqrt(6.0 / max(1, fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape).astype(np.float32)


def init_params(rng, in_features, hidden=48, cfg=None) -> dict:
    """建立參數 dict。

    Args:
        rng: ``np.random.Generator``（固定 seed 可重現）。
        in_features: 輸入特徵數 F。
        hidden: 隱藏維度 H；明確參數優先於 cfg。
        cfg: 設定 dict；本版只讀 ``[model].bnd_local_feats``（決定 ``bnd_w``
            的寬度 2H 或 2H+2F）。其餘鍵（dropout 等）不影響初始化。

    Returns:
        dict[str, np.ndarray]，key 見 :data:`PARAM_KEYS`，全部 float32。
    """
    feats = int(in_features)
    hid = int(hidden)
    if feats <= 0:
        raise ValueError(f"in_features 必須 > 0，收到 {in_features}")
    if hid <= 0:
        raise ValueError(f"hidden 必須 > 0，收到 {hidden}")

    k = KERNEL
    bnd_rows = bnd_in_dim(hid, feats, cfg)  # 2H 或 2H+2F（local feats）
    params = {
        # 卷積權重 layout: (out_channels, in_channels, kernel)
        "c1_w": _he(rng, feats * k, (hid, feats, k)),
        "c1_b": np.zeros(hid, dtype=np.float32),
        "c2_w": _he(rng, hid * k, (hid, hid, k)),
        "c2_b": np.zeros(hid, dtype=np.float32),
        "c3_w": _he(rng, hid * k, (hid, hid, k)),
        "c3_b": np.zeros(hid, dtype=np.float32),
        # 殘差投影：X (B,T,F) → (B,T,H)，無 bias（key 清單裡沒有 res_b）
        "res_w": _xavier(rng, feats, hid, (feats, hid)),
        # 方向頭
        "dir_w": _xavier(rng, hid, N_DIR, (hid, N_DIR)),
        "dir_b": np.zeros(N_DIR, dtype=np.float32),
        # 邊界頭：吃 concat(h[t], h[t+1])（+ 可選的局部差分），故輸入維 2H(+2F)
        "bnd_w": _xavier(rng, bnd_rows, 1, (bnd_rows, 1)),
        "bnd_b": np.zeros(1, dtype=np.float32),
        # 輔助回歸頭：concat(h[t], h[t+1]) → 到下一個邊界的有號距離
        "off_w": np.zeros((2 * hid, 1), dtype=np.float32),
        "off_b": np.zeros(1, dtype=np.float32),
    }
    return params


# --------------------------------------------------------------------------- #
# 卷積（im2col）
# --------------------------------------------------------------------------- #
def _conv_forward(x, w, b, dilation):
    """1D 卷積前向（padding="same"、padding 值 0）。

    Args:
        x: (B, T, C_in)
        w: (C_out, C_in, K)
        b: (C_out,)
        dilation: 膨脹率 d（真正的膨脹，不是假裝）

    Returns:
        (out (B,T,C_out), cols (B,T,C_in*K), pad)
    """
    batch, length, channels = x.shape
    out_ch, in_ch, ksize = w.shape
    if in_ch != channels:
        raise ValueError(f"卷積通道不符：x 有 {channels}，w 期待 {in_ch}")

    span = (ksize - 1) * dilation + 1
    pad = (span - 1) // 2  # ksize=5 時 d=1→2, d=2→4, d=4→8
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0))) if pad > 0 else x

    # (B, T+2p-span+1, C, span) → 依 dilation 取樣 → (B, T, C, K)
    windows = np.lib.stride_tricks.sliding_window_view(xp, span, axis=1)
    picked = windows[:, :, :, ::dilation]
    cols = np.ascontiguousarray(picked).reshape(batch, length, in_ch * ksize)

    w_flat = w.reshape(out_ch, in_ch * ksize)
    out = cols @ w_flat.T + b  # (B, T, C_out)
    return out, cols, pad


def _conv_backward(dout, cols, w, pad, dilation):
    """1D 卷積反向；回傳 (dx, dw, db)。"""
    batch, length, _ = dout.shape
    out_ch, in_ch, ksize = w.shape
    span = (ksize - 1) * dilation + 1

    dout_flat = dout.reshape(-1, out_ch)
    dw = (dout_flat.T @ cols.reshape(-1, in_ch * ksize)).reshape(out_ch, in_ch, ksize)
    db = dout.sum(axis=(0, 1))

    dcols = (dout_flat @ w.reshape(out_ch, in_ch * ksize)).reshape(
        batch, length, in_ch, ksize
    )
    dxp = np.zeros(
        (batch, length + 2 * pad, in_ch), dtype=dout.dtype
    )
    for i in range(ksize):
        start = i * dilation
        dxp[:, start : start + length, :] += dcols[:, :, :, i]
    dx = dxp[:, pad : pad + length, :] if pad > 0 else dxp
    return dx, dw, db


# --------------------------------------------------------------------------- #
# 前向
# --------------------------------------------------------------------------- #
def _forward_cache(params, X):
    """前向並保留 backward 需要的所有中間量。"""
    x = np.asarray(X)
    dtype = params["c1_w"].dtype
    x = x.astype(dtype, copy=False)
    if x.ndim != 3:
        raise ValueError(f"X 必須是 (B,T,F)，收到 shape={x.shape}")

    a1, cols1, p1 = _conv_forward(x, params["c1_w"], params["c1_b"], DILATIONS[0])
    m1 = a1 > 0
    h1 = a1 * m1

    a2, cols2, p2 = _conv_forward(h1, params["c2_w"], params["c2_b"], DILATIONS[1])
    m2 = a2 > 0
    h2 = a2 * m2

    a3, cols3, p3 = _conv_forward(h2, params["c3_w"], params["c3_b"], DILATIONS[2])
    m3 = a3 > 0
    h3 = a3 * m3

    hidden = h3 + x @ params["res_w"]  # 殘差：初始資訊不被稀釋

    batch, length, hid = hidden.shape
    dir_logits = hidden @ params["dir_w"] + params["dir_b"]  # (B,T,3)

    # 邊界頭的輸入佈局由 bnd_w 的形狀決定（舊 npz 沒有 flag，形狀是唯一依據）。
    hid_from_w, feats, use_local = _bnd_layout(params)
    if hid_from_w != hid:
        raise ValueError(f"bnd_w 期待 hidden={hid_from_w}，但 hidden 實際是 {hid}")
    bnd_rows = 2 * hid + (2 * feats if use_local else 0)

    if length >= 2:
        base = np.concatenate([hidden[:, :-1], hidden[:, 1:]], axis=-1)  # (B,T-1,2H)
        if use_local:
            diff_next = x[:, 1:] - x[:, :-1]  # (B,T-1,F)
            diff_prev = np.concatenate(
                [np.zeros((batch, 1, feats), dtype=dtype), diff_next[:, :-1]], axis=1
            )
            cat = np.concatenate([base, diff_next, diff_prev], axis=-1)
        else:
            cat = base
    else:
        base = np.zeros((batch, 0, 2 * hid), dtype=dtype)
        cat = np.zeros((batch, 0, bnd_rows), dtype=dtype)
    bnd_logits = (cat @ params["bnd_w"] + params["bnd_b"]).reshape(batch, length - 1)
    # 輔助距離頭：永遠算（成本可忽略），只有 offset_aux_weight>0 才進損失。
    off_logits = (base @ params["off_w"] + params["off_b"]).reshape(batch, length - 1)

    cache = {
        "x": x,
        "cols1": cols1,
        "cols2": cols2,
        "cols3": cols3,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "hidden": hidden,
        "cat": cat,
        "base": base,
        "bnd_local": use_local,
        "p1": p1,
        "p2": p2,
        "p3": p3,
    }
    return dir_logits, bnd_logits, off_logits, cache


def forward(params, X) -> tuple[np.ndarray, np.ndarray]:
    """前向。

    Args:
        params: :func:`init_params` 回傳的 dict（也接受舊 npz 載入的 dict）。
        X: (B, T, F) float32。

    Returns:
        (direction_logits (B,T,3), boundary_logits (B,T-1))，dtype 跟隨參數。
        T=1 時 boundary_logits 形狀為 (B, 0)。
    """
    dir_logits, bnd_logits, _, _ = _forward_cache(params, X)
    return dir_logits, bnd_logits


def _log_softmax(logits):
    """數值穩定的 log-softmax（沿最後一軸）。"""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def softmax(logits) -> np.ndarray:
    """數值穩定的 softmax（沿最後一軸）。"""
    return np.exp(_log_softmax(np.asarray(logits)))


def _sigmoid(z):
    """數值穩定的 sigmoid。"""
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# --------------------------------------------------------------------------- #
# 損失與解析梯度
# --------------------------------------------------------------------------- #
def loss_and_grads(
    params,
    X,
    y_dir,
    y_bnd,
    mask,
    cfg=None,
    class_weight=None,
    bnd_weight=None,
    bnd_mask=None,
) -> tuple[float, dict]:
    """計算損失與全部參數的解析梯度。

    損失定義（固定，不要自行改）
    ----------------------------
    ``loss = dir_ce + bnd_weight * bnd_bce``

    三個由 cfg 開啟的可選項（預設全關，等於上面這條式子）：

    * ``[model].bnd_target_sigma > 0``：``y_bnd`` 先換成高斯軟標籤
      （:func:`soften_bnd_targets`，峰值仍為 1，作用在 batch 內的目標上，
      不改 ``train_data``）。
    * ``[model].bnd_loss = "tversky"``：``bnd_bce`` 換成
      ``bnd_weight * (1 - TP/(TP + α·FP + β·FN))``，α/β 取
      ``tversky_alpha``（0.3）／``tversky_beta``（0.7）；只在有效 edge 上計數，
      梯度亦只落在有效 edge。
    * ``[model].offset_aux_weight > 0``：加一項
      ``offset_aux_weight * smooth_l1(off_logits, 到下一個邊界的有號距離)``，
      smooth-L1 的 β=1、距離上限 ``[model].offset_max``（預設 10）；
      逾界的 edge 以 mask 排除。**只**是輔助表徵學習，解碼完全不看這個頭。

    * **dir_ce**：逐日 3 類 cross entropy，只在 ``mask>0 且 y_dir>=0`` 的日子算；
      每一天的 CE 先乘上 ``mask``（當權重）與 ``class_weight[y]``，最後除以
      **未加權的有效日數** ``sum(mask * valid)``。因為除數不含權重，
      ``class_weight`` 是純倍率：把某類權重加倍，該類對 loss 的貢獻就剛好加倍
      （不會被歸一化抵銷掉）。
    * **bnd_bce**：逐日邊界 BCE（``y_bnd ∈ [0,1]``）。有效性優先看 ``bnd_mask``
      （逐 edge 的 0/1，來自 ``train_data.boundary_mask``：兩天都有標籤的
      edge 才計 loss）；沒給 ``bnd_mask`` 時回退舊行為（相鄰兩天 mask 平均
      > 0）。在有效 edge 上取未加權平均；全域都不合法時 bnd 項為 0。

      **2026-12-09 修正**：舊版一律用 ``pair_mask = 0.5*(mask[t]+mask[t+1])``，
      但 ``mask`` 的忽略帶（``[labeling].ignore_band_days``）把每個真邊界
      兩側的日子都設成 0，於是所有正例 edge 都被排除，邊界頭只學到「永遠
      不是邊界」（test AUC 0.466、機率塌到 2e-4）。傳 ``bnd_mask`` 才是正確
      行為；不傳仍完全保留舊語意（給舊測試／外部呼叫相容）。

    Args:
        params: 參數 dict。
        X: (B,T,F)。
        y_dir: (B,T) int，0=up 1=down 2=range；負值代表忽略。
        y_bnd: (B,T-1) float，邊界機率標籤。
        mask: (B,T) float，>0 才算有效日（方向 loss 用）。
        cfg: 設定 dict；讀 ``[model].class_weight``、``[model].bnd_weight``。
        class_weight: 長度 3 的權重；給了就蓋過 cfg。
        bnd_weight: 邊界損失係數；給了就蓋過 cfg。
        bnd_mask: (B,T-1) float，>0 的 edge 才計邊界 loss；None=舊的
            pair_mask 行為。訓練路徑（``train.batch_loss``）會傳資料集的
            ``bnd_mask``。

    Returns:
        ``(loss: float, grads: dict)``；grads 的 key 與 params 完全一致、dtype 相同。
    """
    dir_logits, bnd_logits, off_logits, cache = _forward_cache(params, X)
    dtype = dir_logits.dtype
    batch, length, _ = dir_logits.shape

    mask = np.asarray(mask, dtype=dtype).reshape(batch, length)
    y_dir = np.asarray(y_dir).reshape(batch, length).astype(np.int64)
    y_bnd_raw = np.asarray(y_bnd, dtype=dtype).reshape(batch, length - 1)
    y_bnd = y_bnd_raw  # sigma>0 時會被換成高斯軟標籤；raw 留給 offset 目標

    cw_cfg = _cfg_val(cfg, "model", "class_weight", default=None)
    weight = _as_float_array(
        class_weight if class_weight is not None else cw_cfg,
        N_DIR,
        default=(1.0, 1.0, 1.0),
    )
    bw_cfg = _cfg_val(cfg, "model", "bnd_weight", default=None)
    bnd_w = float(bnd_weight if bnd_weight is not None else (0.3 if bw_cfg is None else bw_cfg))

    # 可選升級的設定（全部預設關閉 → 與舊行為完全相同）
    sigma = float(_cfg_val(cfg, "model", "bnd_target_sigma", default=0.0) or 0.0)
    bnd_kind = str(_cfg_val(cfg, "model", "bnd_loss", default="bce") or "bce").strip().lower()
    if bnd_kind not in ("bce", "tversky"):
        raise ValueError(f"[model].bnd_loss 只接受 'bce'/'tversky'，收到 {bnd_kind!r}")
    tv_alpha = float(_cfg_val(cfg, "model", "tversky_alpha", default=0.3) or 0.0)
    tv_beta = float(_cfg_val(cfg, "model", "tversky_beta", default=0.7) or 0.0)
    aux_w = float(_cfg_val(cfg, "model", "offset_aux_weight", default=0.0) or 0.0)
    off_max = int(_cfg_val(cfg, "model", "offset_max", default=10) or 0)

    # 高斯軟標籤只改「邊界目標」，不動方向標籤
    if sigma > 0.0:
        y_bnd = soften_bnd_targets(y_bnd, sigma)

    # ---------------- 方向頭：masked CE ----------------
    valid = (mask > 0) & (y_dir >= 0) & (y_dir < N_DIR)
    safe_y = np.where(valid, y_dir, 0)
    logp = _log_softmax(dir_logits)
    picked = np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
    per_token_w = np.where(valid, mask * weight[safe_y], 0.0).astype(dtype)
    # 除數用「未加權的有效日數」，不是 sum(per_token_w)：這樣 class_weight 才是
    # 純倍率（某類權重加倍 → 該類對 loss 的貢獻剛好加倍），而不是被重新歸一化。
    denom = float(np.sum(np.where(valid, mask, 0.0)))
    if denom > 0:
        dir_loss = float(-np.sum(per_token_w * picked) / denom)
        dlogits = np.exp(logp)  # softmax
        b_idx = np.arange(batch)[:, None]
        t_idx = np.arange(length)[None, :]
        dlogits[b_idx, t_idx, safe_y] -= 1.0
        dlogits *= (per_token_w / denom)[..., None]
    else:
        dir_loss = 0.0
        dlogits = np.zeros_like(dir_logits)

    # ---------------- 邊界頭：masked BCE 或 Tversky ----------------
    if length >= 2:
        pair_mask = 0.5 * (mask[:, :-1] + mask[:, 1:])
        if bnd_mask is None:
            bvalid = pair_mask > 0
        else:
            bm = np.asarray(bnd_mask, dtype=dtype)
            if bm.shape != (batch, length - 1):
                raise ValueError(
                    f"bnd_mask 必須是 (B,T-1)={ (batch, length - 1) }，收到 {bm.shape}"
                )
            bvalid = bm > 0
        n_bnd = float(bvalid.sum())
    else:
        bvalid = np.zeros((batch, 0), dtype=bool)
        n_bnd = 0.0

    dz = np.zeros_like(bnd_logits)
    if n_bnd > 0:
        z = bnd_logits
        prob = _sigmoid(z)
        if bnd_kind == "tversky":
            # 只在有效 edge 上累計 TP/FP/FN；支援軟標籤 y∈[0,1]。
            pv = prob[bvalid].astype(np.float64)
            yv = y_bnd[bvalid].astype(np.float64)
            tp = float(np.sum(pv * yv))
            fp = float(np.sum(pv * (1.0 - yv)))
            fn = float(np.sum((1.0 - pv) * yv))
            score = tp + tv_alpha * fp + tv_beta * fn
            if score > 0.0:
                score_safe = score + 1e-7
                bnd_loss = bnd_w * (1.0 - tp / score_safe)
                # dL/dp_i = -(y_i*S - TP*(y_i + α(1-y_i) - β*y_i)) / S²
                dloss = -(
                    yv * score_safe - tp * (yv + tv_alpha * (1.0 - yv) - tv_beta * yv)
                ) / (score_safe * score_safe)
                flat = dz[bvalid]
                dz[bvalid] = (bnd_w * dloss * pv * (1.0 - pv)).astype(flat.dtype)
            else:
                bnd_loss = 0.0  # 沒有任何正負樣本 → Tversky 定義為常數 1，梯度 0
                dz = np.zeros_like(bnd_logits)
        else:
            bce = np.maximum(z, 0.0) - z * y_bnd + np.log1p(np.exp(-np.abs(z)))
            bnd_loss = bnd_w * float(np.sum(bce * bvalid) / n_bnd)
            dz = (bnd_w * (prob - y_bnd) * bvalid / n_bnd).astype(dtype)
    else:
        bnd_loss = 0.0

    # ---------------- 輔助頭：到下一邊界的有號距離（smooth-L1, β=1）--------
    offset_loss = 0.0
    doff = np.zeros_like(off_logits)
    if aux_w > 0.0 and length >= 2:
        off_y, off_ok = offset_targets(y_bnd_raw, off_max)
        off_ok = off_ok & bvalid
        n_off = float(off_ok.sum())
        if n_off > 0:
            diff = off_logits - off_y.astype(dtype)
            adiff = np.abs(diff)
            per = np.where(adiff <= 1.0, 0.5 * diff * diff, adiff - 0.5)
            per = np.where(off_ok, per, 0.0)
            offset_loss = aux_w * float(np.sum(per) / n_off)
            dsl = np.where(adiff <= 1.0, diff, np.sign(diff))
            doff = (aux_w * np.where(off_ok, dsl, 0.0) / n_off).astype(dtype)

    hidden = cache["hidden"]
    hid = hidden.shape[-1]
    grads: dict[str, np.ndarray] = {}
    dh = np.zeros_like(hidden, dtype=dtype)

    # ---------------- 邊界頭 backward ----------------
    if length >= 2:
        cat = cache["cat"]
        grads["bnd_w"] = cat.reshape(-1, cat.shape[-1]).T @ dz.reshape(-1, 1)
        dcat = dz[:, :, None] @ params["bnd_w"].T  # (B,T-1,2H[+2F])
        dh[:, :-1] += dcat[..., :hid]
        dh[:, 1:] += dcat[..., hid : 2 * hid]
        # local feats 的差分欄位來自輸入 X，梯度不回流到 hidden（也不需要）。
    else:
        grads["bnd_w"] = np.zeros_like(params["bnd_w"])
    grads["bnd_b"] = np.asarray([dz.sum()], dtype=dtype)

    # ---------------- 輔助距離頭 backward ----------------
    if length >= 2:
        base = cache["base"]  # (B,T-1,2H)
        grads["off_w"] = base.reshape(-1, base.shape[-1]).T @ doff.reshape(-1, 1)
        dbase = doff[:, :, None] @ params["off_w"].T  # (B,T-1,2H)
        dh[:, :-1] += dbase[..., :hid]
        dh[:, 1:] += dbase[..., hid:]
    else:
        grads["off_w"] = np.zeros_like(params["off_w"])
    grads["off_b"] = np.asarray([doff.sum()], dtype=dtype)

    # ---------------- 方向頭 backward ----------------
    dlogits = dlogits.astype(dtype, copy=False)
    grads["dir_w"] = hidden.reshape(-1, hid).T @ dlogits.reshape(-1, N_DIR)
    grads["dir_b"] = dlogits.sum(axis=(0, 1))
    dh += dlogits @ params["dir_w"].T

    # ---------------- 殘差 ----------------
    feats = cache["x"].shape[-1]
    grads["res_w"] = cache["x"].reshape(-1, feats).T @ dh.reshape(-1, hid)

    # ---------------- 卷積堆疊 backward ----------------
    da3 = dh * cache["m3"]
    dx3, grads["c3_w"], grads["c3_b"] = _conv_backward(
        da3, cache["cols3"], params["c3_w"], cache["p3"], DILATIONS[2]
    )
    da2 = dx3 * cache["m2"]
    dx2, grads["c2_w"], grads["c2_b"] = _conv_backward(
        da2, cache["cols2"], params["c2_w"], cache["p2"], DILATIONS[1]
    )
    da1 = dx2 * cache["m1"]
    _, grads["c1_w"], grads["c1_b"] = _conv_backward(
        da1, cache["cols1"], params["c1_w"], cache["p1"], DILATIONS[0]
    )

    grads = {key: grads[key].astype(dtype, copy=False) for key in PARAM_KEYS}
    return float(dir_loss + bnd_loss + offset_loss), grads


# --------------------------------------------------------------------------- #
# 參數工具
# --------------------------------------------------------------------------- #
def param_norm(params) -> float:
    """參數的 L2 範數（所有參數攤平後）。"""
    total = 0.0
    for value in params.values():
        arr = np.asarray(value, dtype=np.float64)
        total += float(np.dot(arr.reshape(-1), arr.reshape(-1)))
    return float(np.sqrt(total))


def save_params(params, path) -> Path:
    """以 ``np.savez_compressed`` 存參數（附檔名若無 .npz 會自動補）。

    除了 ``PARAM_KEYS``，另外寫入三個 ``meta_*`` 純量陣列（``meta_bnd_in_dim``、
    ``meta_bnd_local_feats``、``meta_hidden``），讓 :func:`load_params` 與人看得懂
    這個檔案的邊界頭佈局；``load_params`` 也會忽略所有 ``meta_`` 前綴的 key，
    所以舊程式讀新檔不會被多出來的欄位影響。
    """
    out = Path(path)
    if out.suffix != ".npz":
        out = out.with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    hid = int(np.asarray(params["res_w"]).shape[1])
    bnd_rows = int(np.asarray(params["bnd_w"]).shape[0])
    payload = {k: np.asarray(v) for k, v in params.items()}
    payload["meta_bnd_in_dim"] = np.asarray([bnd_rows], dtype=np.int64)
    payload["meta_bnd_local_feats"] = np.asarray(
        [1 if bnd_rows > 2 * hid else 0], dtype=np.int64
    )
    payload["meta_hidden"] = np.asarray([hid], dtype=np.int64)
    np.savez_compressed(out, **payload)
    return out


def load_params(path) -> dict:
    """讀回 :func:`save_params` 存的參數；全部轉 float32。

    舊存檔（沒有 ``off_w/off_b``，也沒有 ``meta_*``）照樣載得進來：缺的輔助頭
    用 0 補齊（輸出恆為 0，對損失與解碼都沒有影響）。邊界頭是 2H 還是 2H+2F
    由 ``bnd_w`` 的列數決定，因此舊的 ``(2H,1)`` 檔案與新的
    ``(2H+2F,1)`` 檔案共用同一個載入路徑。
    """
    src = Path(path)
    if src.suffix != ".npz" and src.with_suffix(".npz").exists():
        src = src.with_suffix(".npz")
    with np.load(src) as data:
        params = {
            key: data[key].astype(np.float32)
            for key in data.files
            if not key.startswith("meta_")
        }
    if "off_w" not in params or "off_b" not in params:
        if "res_w" not in params:
            raise ValueError(f"參數檔缺少 res_w，無法推回 hidden 維度（{src}）")
        hid = int(np.asarray(params["res_w"]).shape[1])
        params.setdefault("off_w", np.zeros((2 * hid, 1), dtype=np.float32))
        params.setdefault("off_b", np.zeros(1, dtype=np.float32))
    missing = [k for k in PARAM_KEYS if k not in params]
    if missing:
        raise ValueError(f"參數檔缺少 key：{missing}（{src}）")
    return params
