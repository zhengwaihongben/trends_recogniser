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
``c1_w c1_b c2_w c2_b c3_w c3_b res_w dir_w dir_b bnd_w bnd_b``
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
        hidden: 隱藏維度 H；cfg ``[model].hidden`` 存在時可被覆寫？——不，明確參數
            優先，cfg 只用來讀 dropout 等非結構設定（本版不使用）。
        cfg: 預留的設定 dict（目前不影響初始化）。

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
        # 邊界頭：吃 concat(h[t], h[t+1])，故輸入維 2H
        "bnd_w": _xavier(rng, 2 * hid, 1, (2 * hid, 1)),
        "bnd_b": np.zeros(1, dtype=np.float32),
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

    if length >= 2:
        cat = np.concatenate([hidden[:, :-1], hidden[:, 1:]], axis=-1)  # (B,T-1,2H)
    else:
        cat = np.zeros((batch, 0, 2 * hid), dtype=dtype)
    bnd_logits = (cat @ params["bnd_w"] + params["bnd_b"]).reshape(batch, length - 1)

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
        "p1": p1,
        "p2": p2,
        "p3": p3,
    }
    return dir_logits, bnd_logits, cache


def forward(params, X) -> tuple[np.ndarray, np.ndarray]:
    """前向。

    Args:
        params: :func:`init_params` 回傳的 dict。
        X: (B, T, F) float32。

    Returns:
        (direction_logits (B,T,3), boundary_logits (B,T-1))，dtype 跟隨參數。
        T=1 時 boundary_logits 形狀為 (B, 0)。
    """
    dir_logits, bnd_logits, _ = _forward_cache(params, X)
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
) -> tuple[float, dict]:
    """計算損失與全部參數的解析梯度。

    損失定義（固定，不要自行改）
    ----------------------------
    ``loss = dir_ce + bnd_weight * bnd_bce``

    * **dir_ce**：逐日 3 類 cross entropy，只在 ``mask>0 且 y_dir>=0`` 的日子算；
      每一天的 CE 先乘上 ``mask``（當權重）與 ``class_weight[y]``，最後除以
      **未加權的有效日數** ``sum(mask * valid)``。因為除數不含權重，
      ``class_weight`` 是純倍率：把某類權重加倍，該類對 loss 的貢獻就剛好加倍
      （不會被歸一化抵銷掉）。
    * **bnd_bce**：逐日邊界 BCE（``y_bnd ∈ [0,1]``）。**固定選用「只算相鄰兩天
      mask 平均 > 0 的位置」**，即 ``pair_mask = 0.5*(mask[t] + mask[t+1])``，
      在 ``pair_mask > 0`` 的位置取未加權平均；全域都不合法時 bnd 項為 0。
      （被 mask 掉的日子本身不貢獻方向損失，但仍參與相鄰邊界，因為邊界是
      「兩天之間」的事件，需要隔壁那天的語境才成立。）

    Args:
        params: 參數 dict。
        X: (B,T,F)。
        y_dir: (B,T) int，0=up 1=down 2=range；負值代表忽略。
        y_bnd: (B,T-1) float，邊界機率標籤。
        mask: (B,T) float，>0 才算有效日。
        cfg: 設定 dict；讀 ``[model].class_weight``、``[model].bnd_weight``。
        class_weight: 長度 3 的權重；給了就蓋過 cfg。
        bnd_weight: 邊界損失係數；給了就蓋過 cfg。

    Returns:
        ``(loss: float, grads: dict)``；grads 的 key 與 params 完全一致、dtype 相同。
    """
    dir_logits, bnd_logits, cache = _forward_cache(params, X)
    dtype = dir_logits.dtype
    batch, length, _ = dir_logits.shape

    mask = np.asarray(mask, dtype=dtype).reshape(batch, length)
    y_dir = np.asarray(y_dir).reshape(batch, length).astype(np.int64)
    y_bnd = np.asarray(y_bnd, dtype=dtype).reshape(batch, length - 1)

    cw_cfg = _cfg_val(cfg, "model", "class_weight", default=None)
    weight = _as_float_array(
        class_weight if class_weight is not None else cw_cfg,
        N_DIR,
        default=(1.0, 1.0, 1.0),
    )
    bw_cfg = _cfg_val(cfg, "model", "bnd_weight", default=None)
    bnd_w = float(bnd_weight if bnd_weight is not None else (0.3 if bw_cfg is None else bw_cfg))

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

    # ---------------- 邊界頭：masked BCE ----------------
    if length >= 2:
        pair_mask = 0.5 * (mask[:, :-1] + mask[:, 1:])
        bvalid = pair_mask > 0
        n_bnd = float(bvalid.sum())
    else:
        bvalid = np.zeros((batch, 0), dtype=bool)
        n_bnd = 0.0

    if n_bnd > 0:
        z = bnd_logits
        bce = np.maximum(z, 0.0) - z * y_bnd + np.log1p(np.exp(-np.abs(z)))
        bnd_loss = bnd_w * float(np.sum(bce * bvalid) / n_bnd)
        dz = (bnd_w * (_sigmoid(z) - y_bnd) * bvalid / n_bnd).astype(dtype)
    else:
        bnd_loss = 0.0
        dz = np.zeros_like(bnd_logits)

    hidden = cache["hidden"]
    hid = hidden.shape[-1]
    grads: dict[str, np.ndarray] = {}

    # ---------------- 邊界頭 backward ----------------
    if length >= 2:
        grads["bnd_w"] = cache["cat"].reshape(-1, 2 * hid).T @ dz.reshape(-1, 1)
        dcat = dz[:, :, None] @ params["bnd_w"].T  # (B,T-1,2H)
        dh = np.zeros_like(hidden, dtype=dtype)
        dh[:, :-1] += dcat[..., :hid]
        dh[:, 1:] += dcat[..., hid:]
    else:
        grads["bnd_w"] = np.zeros_like(params["bnd_w"])
        dh = np.zeros_like(hidden, dtype=dtype)
    grads["bnd_b"] = np.asarray([dz.sum()], dtype=dtype)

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
    return float(dir_loss + bnd_loss), grads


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
    """以 ``np.savez_compressed`` 存參數（附檔名若無 .npz 會自動補）。"""
    out = Path(path)
    if out.suffix != ".npz":
        out = out.with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in params.items()})
    return out


def load_params(path) -> dict:
    """讀回 :func:`save_params` 存的參數；全部轉 float32。"""
    src = Path(path)
    if src.suffix != ".npz" and src.with_suffix(".npz").exists():
        src = src.with_suffix(".npz")
    with np.load(src) as data:
        params = {key: data[key].astype(np.float32) for key in data.files}
    missing = [k for k in PARAM_KEYS if k not in params]
    if missing:
        raise ValueError(f"參數檔缺少 key：{missing}（{src}）")
    return params
