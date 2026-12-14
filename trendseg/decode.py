"""趨勢段解碼：把模型輸出的「逐日 3 分類機率」還原成合法趨勢段清單。

模型只給每一天屬於 up / down / range 的機率，但交付物是**段清單**：

    [(start, end, label), …]    # 含頭含尾、鋪滿整個 index、相鄰段標籤不同

這裡用 **segment 級動態規劃**（Viterbi 風格）直接在全部分段空間取全域最優，
而不是「逐日取 argmax 再合併」——後者只會挑到每天各自的最大值，遇到
「換段要付代價」或「up/down 有最短長度」時不會是最優，測試裡拿它當對照組。

目標函式（分數越大越好）::

    score = Σ_seg [ Σ_t log p[t, label]        # 段內逐日對數機率
                  + range_stay_bonus * 段長     # 只在 range 段加
                  + boundary 項 ]               # 可選，見 boundary_probs
          - (switch_penalty + seg_prior) * (段數 - 1)   # 每換一次段扣一次

其中 ``seg_prior``（`[decode].seg_prior_weight`，預設 0＝關閉）是**段數先驗**：
逐日機率是長度累加的，固定 penalty 會讓模型偏好少而長的段；先驗把
「每段成本」定成 ``w * log((T+1) / μ)``，``μ = prior_segments_per_100 * T / 100``
（target 段密度，預設 4.33 段/100 交易日，取自 train gold）。
w=1 近似 Poisson 過程的後驗（段密度 λ=μ/T 的幾何先驗）。w=0 時與舊行為逐位相同。

轉移限制：
    * 相鄰段標籤必須不同（不會出現兩段連續的 up）
    * up / down 段長 >= min_len（交易日數，預設取 config 的 `[scale.main].min_len`
      ＝10）；range 沒有下限（1 天也合法）

複雜度：兩個標籤都用「前綴最大值」維護最佳起點，整體 O(T)（不是 O(T²)），
T=300 連續解 200 次仍在 1 秒內。

座標一律是**交易日索引位置**（`index` 的第幾個元素），不是日曆天：
段長 = 位置差 + 1，絕不用 `Timedelta(days=N)` 之類的日曆換算。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .dataio import cfg_get

__all__ = [
    "LABEL_ORDER",
    "IDX_UP",
    "IDX_DOWN",
    "IDX_RANGE",
    "UNLABELLED",
    "labels_from_segments",
    "segments_from_labels",
    "min_len_violations",
    "decode_segments",
    "decode_labels",
    "segment_cost",
    "normalize_boundary_probs",
]

# 標籤順序是專案契約：0=up, 1=down, 2=range（機率矩陣的欄位順序也是這個）。
LABEL_ORDER = ("up", "down", "range")
IDX_UP, IDX_DOWN, IDX_RANGE = 0, 1, 2
# 逐日標籤裡「沒有標籤」的填值（段外、或 segments_from_labels 遇到 3 的日子）。
UNLABELLED = 3

_LABEL_TO_IDX = {name: i for i, name in enumerate(LABEL_ORDER)}

# prior 缺省值（可由 cfg 覆寫；config.toml 沒有的鍵一律走這裡）
_DEFAULT_MIN_LEN = 10
_DEFAULT_SWITCH_PENALTY = 0.0
_DEFAULT_SEG_PRIOR_WEIGHT = 0.0
_DEFAULT_PRIOR_SEGMENTS_PER_100 = 4.33
_DEFAULT_RANGE_STAY_BONUS = 0.0
_DEFAULT_BOUNDARY_WEIGHT = 1.0
_DEFAULT_BOUNDARY_NORM = "none"
_DEFAULT_REFINE_BAND = 0
_DEFAULT_REFINE_SCORE = "norm"
_DEFAULT_MERGE_SHORT_SPAN = 0

# 機率下限：log(0) 會變 -inf 把整條路徑毀掉，統一 clip 到這個值。
_PROB_FLOOR = 1e-12

_NEG_INF = float("-inf")


# --------------------------------------------------------------------------- #
# 設定
# --------------------------------------------------------------------------- #
def _min_len(cfg: dict | None) -> int:
    """up/down 最短交易日數（`[scale.main].min_len`，預設 10；至少 1）。"""
    try:
        value = int(cfg_get(cfg, "scale", "main", "min_len", default=_DEFAULT_MIN_LEN))
    except (TypeError, ValueError):
        value = _DEFAULT_MIN_LEN
    return max(1, value)


def _switch_penalty(cfg: dict | None) -> float:
    """每次換段扣多少（`[decode].switch_penalty`；正值＝段越少，負值＝獎勵換段）。"""
    try:
        return float(
            cfg_get(cfg, "decode", "switch_penalty", default=_DEFAULT_SWITCH_PENALTY)
        )
    except (TypeError, ValueError):
        return _DEFAULT_SWITCH_PENALTY


def _seg_prior(cfg: dict | None, total: int) -> float:
    """段數先驗換算成「每換一次段」的額外成本（`[decode].seg_prior_weight`）。

    ``cost = w * log((T+1) / μ)``，``μ = prior_segments_per_100 * T / 100``。
    w=0（預設）回 0，解碼結果與未引入本項時完全相同。

    ``w=1`` 時，若某個新段能多拿到超過 ``log((T+1)/μ)`` nats 的逐日對數機率，
    DP 才會加它——這就是「段密度往 μ 靠」的先驗；``μ`` 由 train gold 的
    4.33 段/100 交易日估得（config.toml 有出處）。
    """
    if total <= 0:
        return 0.0
    try:
        weight = float(
            cfg_get(cfg, "decode", "seg_prior_weight", default=_DEFAULT_SEG_PRIOR_WEIGHT)
        )
    except (TypeError, ValueError):
        weight = _DEFAULT_SEG_PRIOR_WEIGHT
    if weight == 0.0:
        return 0.0
    # 負權重 = 每段給獎勵（往「多切」拉）。它沒有目標密度可收斂，只是把
    # switch_penalty 往負值推的等效旋鈕；實測由 dev 選。
    try:
        rate = float(
            cfg_get(
                cfg,
                "decode",
                "prior_segments_per_100",
                default=_DEFAULT_PRIOR_SEGMENTS_PER_100,
            )
        )
    except (TypeError, ValueError):
        rate = _DEFAULT_PRIOR_SEGMENTS_PER_100
    if rate <= 0.0:
        raise ValueError(f"[decode].prior_segments_per_100 必須 > 0，收到 {rate}")
    mu = rate * float(total) / 100.0
    return weight * float(np.log((total + 1) / mu))


def _range_stay_bonus(cfg: dict | None) -> float:
    """range 段每多待一天加多少（`[decode].range_stay_bonus`）。"""
    try:
        return float(
            cfg_get(cfg, "decode", "range_stay_bonus", default=_DEFAULT_RANGE_STAY_BONUS)
        )
    except (TypeError, ValueError):
        return _DEFAULT_RANGE_STAY_BONUS


def _refine_band(cfg: dict | None) -> int:
    """切點微調半徑（`[decode].refine_band`；0＝關閉＝純 DP）。"""
    try:
        value = int(cfg_get(cfg, "decode", "refine_band", default=_DEFAULT_REFINE_BAND))
    except (TypeError, ValueError):
        value = _DEFAULT_REFINE_BAND
    return max(0, value)


def _refine_score(cfg: dict | None) -> str:
    """refine 用哪個分數找峰值（`[decode].refine_score`；"norm" 或 "raw"）。

    ``"norm"``（預設）＝ :func:`normalize_boundary_probs` 的輸出，行為與舊版
    完全相同；``"raw"``＝未正規化的原始機率（只 clip 到 [0, 1]）。只影響
    refine 的定位，DP 那一側永遠用正規化後的 ``bp``。
    """
    value = cfg_get(cfg, "decode", "refine_score", default=_DEFAULT_REFINE_SCORE)
    mode = str(value if value is not None else _DEFAULT_REFINE_SCORE).strip().lower()
    if mode in ("", "norm", "normalized"):
        return "norm"
    if mode in ("raw", "none", "off"):
        return "raw"
    raise ValueError(f"[decode].refine_score 只接受 'norm'/'raw'，收到 {mode!r}")


def _merge_short_span(cfg: dict | None) -> int:
    """短段合併門檻（`[decode].merge_short_span`；0＝關閉）。

    >0 時，交易日數小於此值的段會併入較長的鄰段（`postprocess.merge_short_segments`）。
    """
    try:
        value = int(cfg_get(cfg, "decode", "merge_short_span", default=_DEFAULT_MERGE_SHORT_SPAN))
    except (TypeError, ValueError):
        value = _DEFAULT_MERGE_SHORT_SPAN
    return max(value, 0)


def _boundary_norm(cfg: dict | None) -> str:
    """邊界機率的正規化方式（`[decode].boundary_norm`；"none" 或 "percentile"）。"""
    value = cfg_get(cfg, "decode", "boundary_norm", default=_DEFAULT_BOUNDARY_NORM)
    return str(value if value is not None else _DEFAULT_BOUNDARY_NORM).strip().lower()


def normalize_boundary_probs(boundary_probs, cfg: dict | None = None):
    """依 `[decode].boundary_norm` 轉換邊界機率（回傳 1D float64；None 原樣）。

    ``"none"``（預設）：只 clip 到 [0, 1]，行為與舊版完全相同。
    ``"percentile"``：用該窗口自己的分位數做線性映射
    ``clip((p - q_low) / (q_high - q_low), 0, 1)``，分位數由
    ``[decode].boundary_norm_low``／``boundary_norm_high`` 給（預設 50／90）；
    ``q_high - q_low`` 小於 ``[decode].boundary_norm_min_span``（預設 1e-3）
    時視為「這個窗口沒有可信峰值」，回全 0（避免把雜訊放大成切點）。

    為什麼需要：修正邊界頭的 bug 之後，``boundary_probs`` 的**排序**很有用
    （test AUC 0.84），但絕對值偏小（gold 邊界上平均只有 0.24），直接乘上
    ``boundary_weight`` 等於每個切點都只有一點點加分，DP 幾乎不會因為它改
    切點。逐窗分位數映射把「這個窗口裡相對突出的峰值」拉到 1，讓
    ``boundary_weight`` 變成真正的「切點強度」旋鈕。全部同值（無可信峰值）
    時回全 0，等於忽略邊界項。
    """
    if boundary_probs is None:
        return None
    arr = np.asarray(boundary_probs, dtype=np.float64).ravel()
    arr = np.clip(arr, 0.0, 1.0)
    mode = _boundary_norm(cfg)
    if mode in ("", "none", "off", "raw"):
        return arr
    if mode != "percentile":
        raise ValueError(
            f"[decode].boundary_norm 只接受 'none'/'percentile'，收到 {mode!r}"
        )
    try:
        low = float(cfg_get(cfg, "decode", "boundary_norm_low", default=50))
        high = float(cfg_get(cfg, "decode", "boundary_norm_high", default=90))
        min_span = float(cfg_get(cfg, "decode", "boundary_norm_min_span", default=1e-3))
    except (TypeError, ValueError):
        low, high, min_span = 50.0, 90.0, 1e-3
    if not (0.0 <= low < high <= 100.0):
        raise ValueError(
            f"boundary_norm_low/high 必須 0 <= low < high <= 100，收到 {low}/{high}"
        )
    q_lo, q_hi = np.percentile(arr, [low, high])
    span = float(q_hi - q_lo)
    if not np.isfinite(span) or span <= 0.0 or span < min_span:
        return np.zeros_like(arr)
    return np.clip((arr - q_lo) / span, 0.0, 1.0)


def _boundary_weight(cfg: dict | None) -> float:
    """boundary 項的權重（`[decode].boundary_weight`；0＝完全忽略 boundary_probs）。"""
    try:
        return float(
            cfg_get(cfg, "decode", "boundary_weight", default=_DEFAULT_BOUNDARY_WEIGHT)
        )
    except (TypeError, ValueError):
        return _DEFAULT_BOUNDARY_WEIGHT


# --------------------------------------------------------------------------- #
# 索引與位置
# --------------------------------------------------------------------------- #
def _as_index(index) -> pd.DatetimeIndex:
    """把輸入轉成 `DatetimeIndex`；不是遞增就丟 ValueError（後面的對齊靠它）。"""
    idx = index if isinstance(index, pd.DatetimeIndex) else pd.DatetimeIndex(index)
    if len(idx) >= 2 and not idx.is_monotonic_increasing:
        raise ValueError("index 必須是遞增的交易日索引")
    return idx


def _stamp_ns(ts) -> int | None:
    """`Timestamp` → 自從 epoch 的奈米數（與 `DatetimeIndex.asi8` 同一把尺）。

    `pd.NaT` / 空值回 None（呼叫端略過該段，不要讓一個壞日期炸掉整批）。
    """
    if ts is None:
        return None
    try:
        if pd.isna(ts):
            return None
    except (TypeError, ValueError):
        pass
    return int(pd.Timestamp(ts).value)


def _pos_ge(index: pd.DatetimeIndex, ts) -> int:
    """第一個 >= ts 的 index 位置（找不到＝len(index)）。

    走 `DatetimeIndex.searchsorted()`（不是 `asi8` 的整數比較）：pandas 3 的
    `asi8` 是「索引自己的時間單位」（可能是微秒）而不是奈秒，直接跟
    `Timestamp.value`（奈秒）比會全部對不上。
    """
    if _stamp_ns(ts) is None:
        return len(index)
    try:
        return int(index.searchsorted(pd.Timestamp(ts), side="left"))
    except (TypeError, ValueError):  # 時區不合／不是時間 → 當成落在外面
        return len(index)


def _pos_le(index: pd.DatetimeIndex, ts) -> int:
    """最後一個 <= ts 的 index 位置（找不到＝-1）。"""
    if _stamp_ns(ts) is None:
        return -1
    try:
        return int(index.searchsorted(pd.Timestamp(ts), side="right")) - 1
    except (TypeError, ValueError):
        return -1


def _label_idx(label) -> int:
    """標籤字串 → 0/1/2；不認得就丟 ValueError（不要靜默吃掉錯誤）。"""
    key = str(label).strip().lower()
    if key not in _LABEL_TO_IDX:
        raise ValueError(f"未知標籤 {label!r}（只接受 {LABEL_ORDER}）")
    return _LABEL_TO_IDX[key]


# --------------------------------------------------------------------------- #
# 段 ↔ 逐日標籤
# --------------------------------------------------------------------------- #
def labels_from_segments(segments: Iterable[tuple], index) -> np.ndarray:
    """段清單 → 逐日標籤 `(T,) int64`（0/1/2；段外的日子填 3）。

    對齊規則：段的 `start` 對到**第一個 >= 該日**的 index 位置，`end` 對到
    **第一個 <= 該日**的位置（都在 index 上取最近的有效交易日）。整段落在
    index 之外、或 start > end（沒有任何交易日）就整段略過。

    段彼此重疊時「後寫入的蓋掉先寫入的」——正常輸入（鋪滿、不重疊）不受影響。
    """
    idx = _as_index(index)
    total = len(idx)
    out = np.full(total, UNLABELLED, dtype=np.int64)
    if total == 0:
        return out
    for seg in segments:
        start, end, label = seg
        pos_i = max(_pos_ge(idx, start), 0)
        pos_j = min(_pos_le(idx, end), total - 1)
        if pos_i > pos_j:
            continue
        out[pos_i : pos_j + 1] = _label_idx(label)
    return out


def segments_from_labels(
    labels, index
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """逐日標籤 → 段清單（run-length 編碼，含頭含尾）。

    值 3（無標籤）不是段：它會被**切開**成獨立區塊直接忽略，所以
    `[up, up, 3, up, up]` 會得到兩個 up 段，不會跨過無標籤區連成一段。
    """
    idx = _as_index(index)
    arr = np.asarray(labels).reshape(-1)
    if arr.size != len(idx):
        raise ValueError(f"labels 長度 {arr.size} 與 index 長度 {len(idx)} 不一致")
    try:
        ints = arr.astype(np.int64)
    except (TypeError, ValueError):
        raise ValueError("labels 只能是 0/1/2（up/down/range）或 3（無標籤）") from None
    bad = set(np.unique(ints).tolist()) - {0, 1, 2, UNLABELLED}
    if bad:
        raise ValueError(f"labels 出現不合法值 {sorted(bad)}（只接受 0/1/2/3）")

    out: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    if len(ints) == 0:
        return out

    def _emit(a: int, b: int, value: int) -> None:
        if value == UNLABELLED:
            return
        out.append((pd.Timestamp(idx[a]), pd.Timestamp(idx[b]), LABEL_ORDER[value]))

    run_start = 0
    current = int(ints[0])
    for pos in range(1, len(ints)):
        value = int(ints[pos])
        if value != current:
            _emit(run_start, pos - 1, current)
            run_start, current = pos, value
    _emit(run_start, len(ints) - 1, current)
    return out


# --------------------------------------------------------------------------- #
# 段長檢查
# --------------------------------------------------------------------------- #
def _trading_span(start, end, index: pd.DatetimeIndex | None) -> int:
    """段的交易日長度（含頭含尾）。

    給了 `index` 就數 index 上實際落在 `[start, end]` 的日子（精確）；
    沒給就用 `np.busday_count` 數工作日（不含國定假日，只是近似）。
    """
    if start is None or end is None:
        return 0
    try:
        if pd.isna(start) or pd.isna(end):
            return 0
    except (TypeError, ValueError):
        return 0
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    if lo > hi:
        return 0
    if index is not None:
        idx = _as_index(index)
        return int((idx <= hi).sum() - (idx < lo).sum())
    # 近似：數 [lo, hi] 之間的工作日（busday_count 是半開區間，含頭不含尾，
    # 所以 hi 自己若是工作日要再加 1）。不知道國定假日，只是給「沒 index 時」墊著。
    return int(np.busday_count(lo.date(), hi.date())) + (1 if hi.dayofweek < 5 else 0)


def min_len_violations(
    segments: Iterable[tuple], cfg: dict | None = None, *, index=None
) -> list[dict]:
    """找出 up/down 段長 < `[scale.main].min_len` 的段（range 永遠不檢查）。

    Parameters
    ----------
    segments
        `[(start, end, label), …]`，含頭含尾。
    cfg
        config dict；`min_len` 走 `cfg_get(cfg, "scale", "main", "min_len")`。
    index
        可選。給交易日 `DatetimeIndex` 就用它數段長（精確）；不給則用
        工作日近似（`np.busday_count`，不知道台灣國定假日）。

    Returns
    -------
    list[dict]
        `[{"label": "up", "span": 3, "start": Timestamp, "end": Timestamp}, …]`，
        依輸入順序。
    """
    min_len = _min_len(cfg)
    idx = None if index is None else _as_index(index)
    out: list[dict] = []
    for seg in segments:
        start, end, label = seg
        lab = str(label).strip().lower()
        if lab not in _LABEL_TO_IDX:
            raise ValueError(f"未知標籤 {label!r}（只接受 {LABEL_ORDER}）")
        if lab == "range":
            continue
        span = _trading_span(start, end, idx)
        if span < min_len:
            out.append(
                {
                    "label": lab,
                    "span": span,
                    "start": pd.Timestamp(start),
                    "end": pd.Timestamp(end),
                }
            )
    return out


# --------------------------------------------------------------------------- #
# 機率矩陣
# --------------------------------------------------------------------------- #
def _coerce_probs(direction_probs, total: int) -> np.ndarray:
    """把 DataFrame / ndarray 統一成 `(T, 3) float64`（欄位固定 up/down/range）。

    DataFrame 的欄位名可以是 `up/down/range` 或 `0/1/2`（字串、整數都認），
    順序無關；列順序是位置對應（忽略 DataFrame 自己的 index）。
    """
    if isinstance(direction_probs, pd.DataFrame):
        df = direction_probs
        cols: dict[int, object] = {}
        for col in df.columns:
            key = str(col).strip().lower()
            if key in _LABEL_TO_IDX:
                cols[_LABEL_TO_IDX[key]] = col
            elif key.isdigit() and int(key) in _LABEL_TO_IDX.values():
                cols[int(key)] = col
        missing = [LABEL_ORDER[i] for i in range(3) if i not in cols]
        if missing:
            raise ValueError(
                f"direction_probs 缺少欄位 {missing}（接受 up/down/range 或 0/1/2；"
                f"實際欄位：{list(df.columns)}）"
            )
        arr = np.asarray(
            df[[cols[0], cols[1], cols[2]]].astype(float).to_numpy(), dtype=np.float64
        )
    else:
        arr = np.asarray(direction_probs, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == 3 * total:
                arr = arr.reshape(total, 3)
            elif arr.size == 3:  # 單日被壓平成一維
                arr = arr.reshape(1, 3)
            else:
                raise ValueError(
                    f"direction_probs 一維長度 {arr.size}，無法排成 ({total}, 3)"
                )
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(
                f"direction_probs 形狀應為 (T, 3)，實際 {arr.shape}"
            )
    if arr.shape[0] != total:
        raise ValueError(
            f"direction_probs 有 {arr.shape[0]} 列，但 index 長度是 {total}"
        )
    return arr


def _log_probs(direction_probs, total: int) -> np.ndarray:
    """正規化 + clip 後的逐日對數機率 `(T, 3) float64`。

    每列不要求加總為 1（內部重新正規化）；0（或負值、NaN）一律 clip 到
    1e-12，避免 log(0) = -inf 讓整條路徑失效。
    """
    arr = _coerce_probs(direction_probs, total)
    if arr.size == 0:
        return np.zeros((total, 3), dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, _PROB_FLOOR, None)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return np.log(arr)


def _boundary_terms(boundary_probs, total: int, weight: float):
    """把 boundary_probs 整理成「段的 boundary 項 = cum[j+1] + Aw[i] + rightadj[j]」。

    對段 `(i..j)`（位置座標）::

        term = w * Σ_{b=i-1..j} [ y_b*log bp[b] + (1-y_b)*log(1-bp[b]) ]
               y_b = 1 iff b == i-1 或 b == j     # 這段的左界與右界
               （b 只取 [0, T-2] 內有效的 boundary 位置）

    也就是「段內的每一個 boundary 都應該是 0，只有這段的頭尾該是 1」。
    同一條 boundary（例如段 1 的右界＝段 2 的左界）會被前後兩段各算一次，
    所以真正的切點得到 2*log(bp)，段內的非切點只算 1 次 log(1-bp)。

    規格寫的是 `Σ_{b=i..j-1}`，但那個範圍裡 `b == i-1` 永遠不成立；這裡把
    左右邊界一併納入，才是「邊界該為 1、段內該為 0」的原意（也才修得動
    偏移的邊界）。

    Returns
    -------
    (cum, Aw, rightadj)
        長度分別 `T+1`、`T`、`T`；`boundary_probs` 未給（或權重 0）時全是 0，
        目標函式等於沒有這一項。
    """
    zeros_c = np.zeros(total + 1, dtype=np.float64)
    zeros_t = np.zeros(total, dtype=np.float64)
    if boundary_probs is None or total < 2 or weight == 0.0:
        return zeros_c, zeros_t, zeros_t.copy()

    bp = np.asarray(boundary_probs, dtype=np.float64).reshape(-1)
    if bp.size != total - 1:
        raise ValueError(
            f"boundary_probs 長度應為 T-1={total - 1}，實際 {bp.size}"
        )
    bp = np.nan_to_num(bp, nan=0.5)
    bp = np.clip(bp, _PROB_FLOOR, 1.0 - _PROB_FLOOR)
    log_b = np.log(bp)
    log_nb = np.log1p(-bp)  # log(1 - bp)

    # cum[m] = Σ_{b<m} log(1-bp[b])；b 只到 T-2，所以 cum[T] 沿用 cum[T-1]
    cum = np.zeros(total + 1, dtype=np.float64)
    cum[1:total] = np.cumsum(log_nb)
    cum[total] = cum[total - 1]
    # 左界 b=i-1：把該位置的 log(1-bp) 換成 log(bp)，並扣掉 cum[i-1]
    left_adj = np.zeros(total, dtype=np.float64)
    left_adj[1:] = log_b - log_nb
    cum_before = np.zeros(total, dtype=np.float64)
    cum_before[1:] = cum[: total - 1]  # cum_before[i] = Σ_{b<i-1} log(1-bp[b])
    aw = (left_adj - cum_before) * weight
    # 右界 b=j（j <= T-2）
    right_adj = np.zeros(total, dtype=np.float64)
    right_adj[: total - 1] = (log_b - log_nb) * weight
    return cum * weight, aw, right_adj


# --------------------------------------------------------------------------- #
# 動態規劃
# --------------------------------------------------------------------------- #
def _solve_dp(
    logp: np.ndarray,
    min_len: int,
    penalty: float,
    range_bonus: float,
    cum_b: np.ndarray,
    aw: np.ndarray,
    right_adj: np.ndarray,
) -> list[tuple[int, int, int]]:
    """segment 級 DP；回傳 `[(起位置, 迄位置, 標籤索引), …]`（由前往後）。

    每個標籤維護一個「前綴最大值」的候選起點：

        段 i..k 的得分 = logcum[l][k+1] - logcum[l][i]      # 段內機率
                       + cum_b[k+1] + aw[i] + right_adj[k]  # boundary 項
                       + (range_bonus*(k-i+1) if l==range)
                       + base[l][i]                        # 上一段的最佳前綴
        其中 base[l][i] = 0（i==0，第一段不扣換段）或 max_{l'!=l} best[l'][i-1] - penalty

    把與 i 無關的項拉出來後，對 i 取最大值就只是「前綴最大值」：
    range 的候選起點每到一天就多一個 i=k，up/down 則要到 i=k-min_len+1
    才夠長（長度下限＝最短段的起點最晚），所以整體 O(T)。
    """
    total = logp.shape[0]
    best = [[_NEG_INF] * total for _ in range(3)]
    choice = [[-1] * total for _ in range(3)]

    # 各標籤的逐日累積對數機率（float64；leading 0 方便算區間和）
    cum = [[0.0] * (total + 1) for _ in range(3)]
    for t in range(total):
        cum[0][t + 1] = cum[0][t] + float(logp[t, IDX_UP])
        cum[1][t + 1] = cum[1][t] + float(logp[t, IDX_DOWN])
        cum[2][t + 1] = cum[2][t] + float(logp[t, IDX_RANGE])

    run_val = [_NEG_INF, _NEG_INF, _NEG_INF]  # 前綴最大值（各標籤）
    run_idx = [-1, -1, -1]

    for k in range(total):
        # ---- range：候選起點 i=k（長度 1 起，沒有下限）----------------- #
        if k == 0:
            base_range = 0.0
        else:
            base_range = max(best[IDX_UP][k - 1], best[IDX_DOWN][k - 1]) - penalty
        cand = base_range + aw[k] - cum[2][k] - range_bonus * k + range_bonus
        if cand > run_val[IDX_RANGE]:
            run_val[IDX_RANGE], run_idx[IDX_RANGE] = cand, k
        best[IDX_RANGE][k] = (
            run_val[IDX_RANGE]
            + cum[2][k + 1]
            + cum_b[k + 1]
            + right_adj[k]
            + range_bonus * k
        )
        choice[IDX_RANGE][k] = run_idx[IDX_RANGE]

        # ---- up / down：候選起點 i=k-min_len+1（長度剛好 min_len 起）--- #
        i = k - min_len + 1
        if i >= 0:
            if i == 0:
                base_up = base_down = 0.0
            else:
                base_up = max(best[IDX_DOWN][i - 1], best[IDX_RANGE][i - 1]) - penalty
                base_down = max(best[IDX_UP][i - 1], best[IDX_RANGE][i - 1]) - penalty
            cand = base_up + aw[i] - cum[IDX_UP][i]
            if cand > run_val[IDX_UP]:
                run_val[IDX_UP], run_idx[IDX_UP] = cand, i
            cand = base_down + aw[i] - cum[IDX_DOWN][i]
            if cand > run_val[IDX_DOWN]:
                run_val[IDX_DOWN], run_idx[IDX_DOWN] = cand, i
            for lab in (IDX_UP, IDX_DOWN):
                best[lab][k] = (
                    run_val[lab] + cum[lab][k + 1] + cum_b[k + 1] + right_adj[k]
                )
                choice[lab][k] = run_idx[lab]
        else:
            for lab in (IDX_UP, IDX_DOWN):
                best[lab][k] = _NEG_INF
                choice[lab][k] = -1

    # ---- 回溯 ---------------------------------------------------------- #
    last = 0
    for lab in (1, 2):
        if best[lab][total - 1] > best[last][total - 1]:
            last = lab
    out: list[tuple[int, int, int]] = []
    lab, k = last, total - 1
    while k >= 0:
        start = choice[lab][k]
        if start < 0:  # range 恆可達，走到這裡代表內部狀態壞了
            raise RuntimeError(f"解碼回溯失敗：位置 {k} 的標籤 {LABEL_ORDER[lab]} 沒有可回溯的起點")
        out.append((start, k, lab))
        if start == 0:
            break
        prev = start - 1
        prev_lab = -1
        for cand_lab in range(3):
            if cand_lab == lab:
                continue
            if prev_lab < 0 or best[cand_lab][prev] > best[prev_lab][prev]:
                prev_lab = cand_lab
        if prev_lab < 0:
            raise RuntimeError("解碼回溯失敗：找不到上一段的標籤")
        lab, k = prev_lab, prev
    out.reverse()
    return out


def _score_segments(
    logp, seg_positions, min_len, penalty, range_bonus, cum_b, aw, right_adj
) -> float:
    """把 `(i, j, label)` 分段代進目標函式；不做合法性檢查（呼叫端先驗過）。"""
    cum = [[0.0] * (logp.shape[0] + 1) for _ in range(3)]
    for t in range(logp.shape[0]):
        for lab in range(3):
            cum[lab][t + 1] = cum[lab][t] + float(logp[t, lab])
    score = 0.0
    for i, j, lab in seg_positions:
        score += cum[lab][j + 1] - cum[lab][i]
        score += cum_b[j + 1] + aw[i] + right_adj[j]
        if lab == IDX_RANGE:
            score += range_bonus * (j - i + 1)
    score -= penalty * (len(seg_positions) - 1)
    return float(score)


# --------------------------------------------------------------------------- #
# 對外 API
# --------------------------------------------------------------------------- #
def decode_segments(
    direction_probs,
    index,
    cfg: dict | None = None,
    boundary_probs=None,
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """逐日機率 → 合法趨勢段清單（segment 級 DP，全域最優）。

    Parameters
    ----------
    direction_probs
        `(T, 3)` ndarray 或 DataFrame（欄位 `up/down/range` 或 `0/1/2`）。
        每列不要求加總為 1；0 機率會 clip 到 1e-12。
    index
        交易日 `DatetimeIndex`（遞增）；段長一律以它的位置數計算。
    cfg
        config dict。讀 `scale.main.min_len`（預設 10）、
        `decode.switch_penalty`（預設 0.0）、`decode.seg_prior_weight`
        （預設 0.0＝關閉；>0 加入段數先驗，見模組 docstring 與 :func:`_seg_prior`）、
        `decode.prior_segments_per_100`（段數先驗的目標密度，預設 4.33）、
        `decode.range_stay_bonus`（預設 0.0）、
        `decode.boundary_weight`（預設 1.0）、`decode.boundary_norm`
        （預設 "none"；"percentile" 會先做逐窗分位數映射，見
        :func:`normalize_boundary_probs`）、`decode.refine_band`
        （預設 0＝關閉；>0 會在 DP 之後把切點移到 ±band 內的峰值）與
        `decode.refine_score`（預設 "norm"＝用正規化後的機率找峰值；
        "raw"＝用未正規化的原始機率，DP 不受影響）、
        `decode.merge_short_span`（預設 0＝關閉；>0 時把交易日數小於此值的
        段併入較長的鄰段）。
    boundary_probs
        可選 `(T-1,)`：每一天「是切點」的機率；給了就併入目標函式（見
        `_boundary_terms`）。權重 0 等於忽略。

    Returns
    -------
    list[tuple[Timestamp, Timestamp, str]]
        含頭含尾、鋪滿整個 index、相鄰段標籤一定不同的段清單；T=0 回 `[]`。
    """
    idx = _as_index(index)
    total = len(idx)
    if total == 0:
        return []
    logp = _log_probs(direction_probs, total)
    min_len = _min_len(cfg)
    # 有效換段成本 = 固定的 switch_penalty + 段數先驗（w=0 時後者為 0）
    penalty = _switch_penalty(cfg) + _seg_prior(cfg, total)
    range_bonus = _range_stay_bonus(cfg)
    weight = _boundary_weight(cfg)
    # weight==0 是完全忽略 boundary_probs（不只 DP 邊界項歸零，也不做 refine），
    # 這樣 config 的 dir_only 才與評估腳本 boundary_probs=None 的真 dir_only 等價。
    bp = None if weight == 0.0 else normalize_boundary_probs(boundary_probs, cfg)
    cum_b, aw, right_adj = _boundary_terms(bp, total, weight)
    positions = _solve_dp(logp, min_len, penalty, range_bonus, cum_b, aw, right_adj)

    band = _refine_band(cfg)
    if band > 0 and bp is not None and len(positions) > 1:
        # 延遲 import：postprocess 反過來依賴 decode，模組層 import 會循環。
        from .postprocess import refine_boundaries

        base = [
            (pd.Timestamp(idx[i]), pd.Timestamp(idx[j]), LABEL_ORDER[lab])
            for i, j, lab in positions
        ]
        if _refine_score(cfg) == "raw":
            # DP 仍用正規化後的 bp（上面），只有 refine 換成原始機率。
            # 為什麼：percentile 映射把最突出的 q_high 以上全壓成 1.0，窗內
            # 同分時 refine 只能靠「離原切點最近」決勝，反而蓋掉真正的峰值
            # 順序；原始機率保留窗內的細微高低，定位更準（診斷見 config.toml）。
            refine_scores = np.clip(
                np.asarray(boundary_probs, dtype=np.float64).ravel(), 0.0, 1.0
            )
        else:
            refine_scores = bp
        segments = refine_boundaries(base, idx, refine_scores, cfg, band=band)
    else:
        segments = [
            (pd.Timestamp(idx[i]), pd.Timestamp(idx[j]), LABEL_ORDER[lab])
            for i, j, lab in positions
        ]

    span = _merge_short_span(cfg)
    if span > 0 and len(segments) > 1:
        from .postprocess import merge_short_segments

        segments = merge_short_segments(segments, idx, min_span=span)
    return segments


def decode_labels(
    direction_probs,
    index,
    cfg: dict | None = None,
    boundary_probs=None,
) -> np.ndarray:
    """`decode_segments()` 的逐日版本：回 `(T,) int64` 的 0/1/2。"""
    idx = _as_index(index)
    segs = decode_segments(direction_probs, idx, cfg, boundary_probs)
    return labels_from_segments(segs, idx)


def segment_cost(
    direction_probs,
    segments,
    index,
    cfg: dict | None = None,
    boundary_probs=None,
) -> float:
    """算一組分段在 DP 目標函式下的分數（含所有 prior 項；越大越好）。

    用處是拿來比較「DP 解的 vs 其他（較差／不合法的）分段」。不合法的分段
    直接回 `-inf`，包括：沒有鋪滿 index、段與段之間有空隙或重疊、相鄰兩段
    同標籤、up/down 段長 < `min_len`、段長 <= 0。

    分數與 `decode_segments()` 內部最大化的是同一個式子，所以餵進
    `decode_segments()` 的輸出時，它等於該次解碼的最佳值。
    """
    idx = _as_index(index)
    total = len(idx)
    segs = list(segments)
    if total == 0:
        return 0.0 if not segs else _NEG_INF

    logp = _log_probs(direction_probs, total)
    min_len = _min_len(cfg)
    penalty = _switch_penalty(cfg) + _seg_prior(cfg, total)
    range_bonus = _range_stay_bonus(cfg)
    weight = _boundary_weight(cfg)
    bp = None if weight == 0.0 else normalize_boundary_probs(boundary_probs, cfg)
    cum_b, aw, right_adj = _boundary_terms(bp, total, weight)

    if not segs:
        return _NEG_INF

    vals = idx  # `_pos_ge` / `_pos_le` 吃 DatetimeIndex（單位安全）
    positions: list[tuple[int, int, int]] = []
    for start, end, label in segs:
        lab = _label_idx(label)
        pos_i = _pos_ge(vals, start)
        pos_j = _pos_le(vals, end)
        if pos_i > pos_j or pos_i >= total or pos_j < 0:
            return _NEG_INF
        positions.append((pos_i, pos_j, lab))

    if positions[0][0] != 0 or positions[-1][1] != total - 1:
        return _NEG_INF
    for cur, nxt in zip(positions, positions[1:]):
        if nxt[0] != cur[1] + 1:  # 有缺口或重疊
            return _NEG_INF
        if cur[2] == nxt[2]:  # 相鄰同標籤
            return _NEG_INF
    for i, j, lab in positions:
        span = j - i + 1
        if span < 1:
            return _NEG_INF
        if lab in (IDX_UP, IDX_DOWN) and span < min_len:
            return _NEG_INF

    return _score_segments(
        logp, positions, min_len, penalty, range_bonus, cum_b, aw, right_adj
    )
