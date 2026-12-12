"""預標器：HMM + 變點偵測 + 規則，集成出 `main` 尺度的候選段。

為什麼要三個方法（而不是把一個方法調到最好）
--------------------------------------------
三個方法錯的地方不一樣，集成之後錯的會被平均掉、對的會被保留：

* **HMM**（3 狀態高斯、特徵 `[log_return, 20 日滾動標準差]`）
  看的是「狀態」：報酬與波動的聯合分布改變時才切段。對緩慢滾下來的頂部
  （單日振幅不大、但狀態已從「低波動上漲」變成「高波動下跌」）最敏感；
  缺點是狀態數固定，遇到單日暴動容易抖出一個很短的狀態。
* **變點偵測**（遞迴二元分割、分段常數均值）
  看的是「均值的階梯」。對 −11% / +11% 這種急段最準、可完全重現；
  缺點是只看平均報酬，遇到「同方向但斜率改變」的段會漏切。
* **規則法**（滾動 OLS 斜率 t 值）
  最接近人眼：直接問「這段時間的斜率顯著嗎」。缺點是視窗固定，
  轉折點會延遲約半個視窗。

集成只做兩件事：把三個方法的切點吸附到交易日並合併，再用**端點位移**
決定標籤（`labeling_spec.md` 第 2 節的 `range` 慣例）。最後強制修復
段長與頭尾，保證 `labeling.validate()` 0 error。

所有參數都從 `cfg`（config.toml）取，模組內不硬編碼任何門檻值。
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .dataio import cfg_get
from .labeling import COLUMNS, next_trading_day  # noqa: F401  (next_trading_day 供外部語意對照)

__all__ = ["prelabel", "METHODS"]

# 三個方法在 `method` 欄位中的名字。刻意用短名，因為這欄會被人工標注者看到。
METHODS = ("hmm", "cpt", "rule")

# config.toml 缺檔時的後備值（與 config.toml 一致，僅為容錯，不是第二個參數來源）。
_FALLBACK = {
    "min_len": 10,
    "boundary_tolerance_days": 5,
    "range_tol_log": 0.05,
    "hmm_states": 3,
    "hmm_iters": 200,
    "pelt_penalty": 6.0,
    "rule_windows": (20, 60),
    "rule_slope_t": 2.0,
    "merge_gap_days": 5,
}


# --------------------------------------------------------------------------- #
# 共用小工具
# --------------------------------------------------------------------------- #
def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """數值穩定的 log(sum(exp(a)))。

    HMM 的 forward/backward 機率連乘 600 多次一定下溢，
    所以全程在 log 空間做加減，只在最後 exp 回機率。
    """
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    if axis is None:
        return np.asarray(out).reshape(-1)[0]
    return np.squeeze(out, axis=axis)


def _array_runs(a: np.ndarray) -> list[tuple[int, int, int]]:
    """把類別序列切成等值執行段：[(start, end_exclusive, label), ...]。"""
    n = len(a)
    if n == 0:
        return []
    change = np.flatnonzero(a[1:] != a[:-1]) + 1
    bounds = [0, *change.tolist(), n]
    return [(bounds[i], bounds[i + 1], int(a[bounds[i]])) for i in range(len(bounds) - 1)]


# --------------------------------------------------------------------------- #
# 方法 1：3 狀態高斯 HMM（自寫，不依賴 hmmlearn）
# --------------------------------------------------------------------------- #
def _standardize(x: np.ndarray) -> np.ndarray:
    """特徵標準化。

    為什麼要：`log_return` 的量級約 1e-2、20 日滾動標準差約 1e-2，
    但兩者的**變異數**差一個量級以上；不標準化時 diagonal covariance 的
    EM 會幾乎只聽波動那一維，狀態就退化成「高波動/低波動」而已。
    """
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (x - mu) / sd


def _log_gauss(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """對角高斯 log 密度：(n, k)。"""
    d = x.shape[1]
    out = np.empty((x.shape[0], means.shape[0]), dtype=float)
    for k in range(means.shape[0]):
        v = variances[k]
        out[:, k] = -0.5 * (
            float(np.sum(np.log(2.0 * np.pi * v)))
            + np.sum((x - means[k]) ** 2 / v, axis=1)
        )
    return out


def _kmeans_labels(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 25) -> np.ndarray:
    """固定的 k-means++ 初始化。

    為什麼不用純隨機初始化：EM 對初始值敏感，純隨機在 600 點的序列上
    每次跑出來的段數可能差 2 倍；k-means++ 加上固定種子可完全重現。
    """
    n = x.shape[0]
    centers = [x[int(rng.integers(n))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = float(d2.sum())
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(x[int(rng.choice(n, p=probs))])
    centers_arr = np.asarray(centers, dtype=float)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d2 = ((x[:, None, :] - centers_arr[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(axis=1)
        new = centers_arr.copy()
        for j in range(k):
            if np.any(labels == j):
                new[j] = x[labels == j].mean(axis=0)
        if np.allclose(new, centers_arr):
            break
        centers_arr = new
    return labels


def _hmm_cutpoints(
    features: np.ndarray,
    n_states: int,
    max_iters: int,
    min_len: int,
    seed: int = 0,
) -> list[int]:
    """Baum-Welch 訓練 + Viterbi 解碼，回傳狀態改變的位置（切片點）。

    狀態編號最後會依「平均報酬」重排：0=down、1=range、2=up，
    所以呼叫端不需要知道 EM 內部怎麼編號。
    """
    n, d = features.shape
    if n < 3 * n_states or n_states < 2:
        return []

    rng = np.random.default_rng(seed)
    fx = _standardize(features)

    # ---- 初始化：k-means（固定種子）→ 依平均報酬排序 ---------------------- #
    labels = _kmeans_labels(fx, n_states, rng)
    means = np.empty((n_states, d))
    variances = np.empty((n_states, d))
    pi = np.empty(n_states)
    for j in range(n_states):
        sel = labels == j
        if int(sel.sum()) <= 1:
            means[j] = fx[int(rng.integers(n))]
            variances[j] = 1.0
        else:
            means[j] = fx[sel].mean(axis=0)
            variances[j] = fx[sel].var(axis=0)
        pi[j] = max(int(sel.sum()), 1) / n
    # 變異數地板：某一狀態若把點全吃進去，變異數會趨近 0，log 密度爆炸。
    variances = np.maximum(variances, 1e-3)

    order = np.argsort(means[:, 0])  # 平均 log_return 由低到高 = down, range, up
    means = means[order]
    variances = variances[order]
    pi = pi[order] / pi.sum()

    # 轉移矩陣：對角為主（趨勢有持續性），但留足夠的離開機率避免鎖死。
    A = np.full((n_states, n_states), 0.05)
    np.fill_diagonal(A, 0.9)
    A /= A.sum(axis=1, keepdims=True)

    logA = np.log(A)
    logB = _log_gauss(fx, means, variances)
    logpi = np.log(np.maximum(pi, 1e-12))

    # ---- EM ---------------------------------------------------------------- #
    prev_ll = -np.inf
    for it in range(max_iters):
        # forward（log 空間）
        la = np.empty((n, n_states))
        la[0] = logpi + logB[0]
        for t in range(1, n):
            la[t] = _logsumexp(la[t - 1][:, None] + logA, axis=0) + logB[t]
        ll = float(_logsumexp(la[-1]))

        # backward
        lb = np.zeros((n, n_states))
        for t in range(n - 2, -1, -1):
            lb[t] = _logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)

        gamma = np.exp(la + lb - ll)  # (n, k) 後驗狀態機率

        # xi 一次算完：tmp[t, i, j] = alpha_i(t) + logA_ij + logB_j(t+1) + beta_j(t+1)
        tmp = (
            la[:-1, :, None]
            + logA[None, :, :]
            + (logB[1:] + lb[1:])[:, None, :]
            - ll
        )
        A_num = np.exp(tmp).sum(axis=0)
        A = A_num / np.maximum(gamma[:-1].sum(axis=0)[:, None], 1e-12)
        A = np.maximum(A, 1e-12)
        A /= A.sum(axis=1, keepdims=True)

        w = gamma.sum(axis=0)
        w = np.maximum(w, 1e-12)
        # 用 einsum 而不是 `gamma.T @ fx`：本機 numpy 的 BLAS matmul 會讓
        # 直譯器直接死掉（exit 0xC06D007F，無 traceback），einsum 走純 C 迴圈
        # 不受影響。數值等價，別「順手」改回 @。
        means = np.einsum("tk,td->kd", gamma, fx) / w[:, None]
        for j in range(n_states):
            diff = fx - means[j]
            variances[j] = (gamma[:, j][:, None] * diff ** 2).sum(axis=0) / w[j]
        variances = np.maximum(variances, 1e-3)
        pi = np.maximum(gamma[0] / max(gamma[0].sum(), 1e-12), 1e-12)
        pi /= pi.sum()

        logA = np.log(A)
        logB = _log_gauss(fx, means, variances)
        logpi = np.log(pi)

        # 收斂就早停：200 次全跑完對 600 點序列只多花時間、不改結果。
        if it >= 5 and ll - prev_ll < 1e-6:
            break
        prev_ll = ll

    # ---- Viterbi 解碼 ------------------------------------------------------ #
    delta = logpi + logB[0]
    psi = np.zeros((n, n_states), dtype=int)
    for t in range(1, n):
        cand = delta[:, None] + logA
        psi[t] = cand.argmax(axis=0)
        delta = cand.max(axis=0) + logB[t]
    path = np.empty(n, dtype=int)
    path[-1] = int(delta.argmax())
    for t in range(n - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]

    # 狀態持續不到 min_len 天的一定不會成為一段（規格下限），先併掉。
    # 不併的話 Viterbi 在轉折附近會抖出 2~5 天的假狀態，
    # 每個抖動都會貢獻一個切點，最後要靠合併去收拾。
    path = _absorb_short_runs(path, min_len)
    return [int(p) for p in np.flatnonzero(path[1:] != path[:-1]) + 1]


# --------------------------------------------------------------------------- #
# 方法 2：變點偵測（遞迴二元分割、分段常數均值）
# --------------------------------------------------------------------------- #
def _segment_gain(cs: np.ndarray, lo: int, hi: int, min_size: int) -> tuple[int | None, float]:
    """在 [lo, hi) 內找最佳切點，回傳 (切點, 增益)。

    分段常數均值的 SSE 減少量，用累積和算成 O(hi-lo)：
        gain(k) = S_L^2/n_L + S_R^2/n_R - S^2/n
    這是「把一段拆成兩段常數」能解釋掉多少平方和。
    """
    ks = np.arange(lo + min_size, hi - min_size + 1)
    if ks.size == 0:
        return None, 0.0
    s_left = cs[ks] - cs[lo]
    n_left = ks - lo
    s_right = cs[hi] - cs[ks]
    n_right = hi - ks
    s_all = cs[hi] - cs[lo]
    n_all = hi - lo
    gains = s_left ** 2 / n_left + s_right ** 2 / n_right - s_all ** 2 / n_all
    j = int(np.argmax(gains))
    return int(ks[j]), float(gains[j])


def _binseg_cutpoints(logret: np.ndarray, min_size: int, penalty: float) -> list[int]:
    """遞迴二元分割：每輪挑「增益最大」的段切成兩半，直到增益低於門檻。

    為什麼門檻要乘上序列變異數：log return 的絕對尺度隨基金而異
    （低波動債基 vs 高波動科技基金），固定門檻會讓一隻基金切 40 段、
    另一隻切 0 段。用 `pelt_penalty * var(logret)` 歸一化後，
    同一個參數在不同基金上有相同的統計意義（近似 BIC 的懲罰項）。
    """
    n = len(logret)
    if n < 2 * min_size:
        return []
    var = float(np.var(logret))
    if not np.isfinite(var) or var <= 0.0:
        return []
    threshold = penalty * var
    cs = np.concatenate(([0.0], np.cumsum(logret)))

    segments: list[tuple[int, int]] = [(0, n)]
    cuts: list[int] = []
    while segments:
        best: tuple[float, int, int, int] | None = None
        for lo, hi in segments:
            k, gain = _segment_gain(cs, lo, hi, min_size)
            if k is None or gain <= threshold:
                continue
            if best is None or gain > best[0]:
                best = (gain, lo, hi, k)
        if best is None:
            break
        _, lo, hi, k = best
        cuts.append(k)
        segments.remove((lo, hi))
        segments.extend([(lo, k), (k, hi)])
    return sorted(cuts)


# --------------------------------------------------------------------------- #
# 方法 3：規則法（滾動 OLS 斜率 t 值）
# --------------------------------------------------------------------------- #
def _causal_rolling_std(series: pd.Series, window: int = 20, min_periods: int = 5) -> np.ndarray:
    """只往左看的滾動標準差（review #14b）。

    舊版用 ``.bfill()`` 補開頭的空值——開頭那幾天拿到的是**未來**視窗的
    標準差，等於把未來資訊餵進 HMM 特徵。這裡改成：
    - 視窗不足 ``min_periods`` 的位置，用 ``expanding(min_periods=1)`` 的
      標準差補（只用當日及以前，首日單點無變異 → 0）；
    - 再 ``ffill``（理論上不需要）與 ``fillna(0.0)`` 收尾。
    """
    out = series.rolling(window, min_periods=min_periods).std()
    if bool(out.isna().any()):
        causal_seed = series.expanding(min_periods=1).std()
        out = out.fillna(causal_seed)
    return out.ffill().fillna(0.0).to_numpy(dtype=float)


def _rolling_slope_t(y: np.ndarray, window: int) -> np.ndarray:
    """滾動 OLS 斜率 t 值，前 window-1 點為 NaN。

    用累積和算，O(n)：視窗內的 x 永遠是 0..w-1 的固定斜坡，
    所以 sum(x_i*y_i) 可以用「sum(y) 與 sum(i*y) 的滾動和」組合出來，
    不需要對每個視窗真跑一次 polyfit（650 點 × 2 視窗也很快，
    但累積和版本讓同一支程式能直接吃 10 年的日資料）。
    """
    n = len(y)
    out = np.full(n, np.nan, dtype=float)
    if window < 3 or n < window:
        return out

    i = np.arange(n, dtype=float)
    cs_y = np.concatenate(([0.0], np.cumsum(y)))
    cs_iy = np.concatenate(([0.0], np.cumsum(i * y)))
    cs_yy = np.concatenate(([0.0], np.cumsum(y * y)))

    ends = np.arange(window - 1, n)          # 視窗最後一點
    starts = ends - window + 1               # 視窗第一點
    s_y = cs_y[ends + 1] - cs_y[starts]
    s_iy = cs_iy[ends + 1] - cs_iy[starts]
    s_yy = cs_yy[ends + 1] - cs_yy[starts]

    mean_x = (window - 1) / 2.0
    sxx = float(np.sum((np.arange(window) - mean_x) ** 2))  # 常數
    sxy = s_iy - starts * s_y            # sum (i-start) * y_i
    sxy_c = sxy - mean_x * s_y           # 置中後的交叉乘積
    slope = sxy_c / sxx

    mean_y = s_y / window
    sse = np.maximum(s_yy - s_y * mean_y - slope * sxy_c, 0.0)
    dof = window - 2
    s2 = np.maximum(sse / dof, 1e-18)
    out[ends] = slope / np.sqrt(s2 / sxx)
    return out


def _absorb_short_runs(cls: np.ndarray, min_size: int) -> np.ndarray:
    """把短於 min_size 的執行段併進鄰段（規則法的平滑步驟）。

    為什麼要：t 值在門檻附近會抖，產生 3~5 天的假切換；
    人眼不會把「漲三天又跌回去」當成一段趨勢。
    """
    cls = cls.copy()
    while True:
        runs = _array_runs(cls)
        if len(runs) <= 1:
            return cls
        idx = min(range(len(runs)), key=lambda j: runs[j][1] - runs[j][0])
        start, end, _label = runs[idx]
        if end - start >= min_size:
            return cls
        left = runs[idx - 1] if idx > 0 else None
        right = runs[idx + 1] if idx + 1 < len(runs) else None
        if left is not None and right is not None:
            # 兩邊類別一定都跟本段不同（執行段是極大的），併進較長的一邊，
            # 這樣保留的是資訊量較多的那一側。
            target = left[2] if (left[1] - left[0]) >= (right[1] - right[0]) else right[2]
        elif left is not None:
            target = left[2]
        elif right is not None:
            target = right[2]
        else:
            return cls
        cls[start:end] = target


def _rule_cutpoints(
    logn: np.ndarray,
    windows: list[int],
    slope_t: float,
    min_size: int,
) -> list[int]:
    """多視窗斜率檢定的切點。

    多視窗怎麼合併：**長視窗先寫、短視窗只補「區間」的空位**。
    長視窗代表「月尺度趨勢」，短視窗代表「週尺度趨勢」；
    當兩者衝突（60 日仍向上、20 日已轉下）時以長視窗為準，
    短視窗只在長視窗判不出方向時提供意見——這樣才不會把
    主段切成兩半。
    """
    n = len(logn)
    ws = sorted({int(w) for w in windows if int(w) >= 3})
    if not ws or n < 3:
        return []

    tvals = {w: _rolling_slope_t(logn, w) for w in ws}
    # review #14a：舊版用 0 當「還沒填」，但 0 同時是合法的「range」判定，
    # 於是短視窗的 0 會被當成空位、被更短的視窗覆蓋，長視窗的 range 判決
    # 也就會被短視窗改掉。改用哨兵 2 ＝「未填」。
    _UNFILLED = 2
    cls = np.full(n, _UNFILLED, dtype=int)
    for w in sorted(ws, reverse=True):
        t = tvals[w]
        sig = np.where(np.isnan(t), 0, np.where(t >= slope_t, 1, np.where(t <= -slope_t, -1, 0)))
        cls = np.where(cls == _UNFILLED, sig, cls)
    cls[cls == _UNFILLED] = 0  # 理論上不會剩（最長視窗一定填滿），保險起見

    cls = _absorb_short_runs(cls, min_size)
    runs = _array_runs(cls)
    return [start for start, _end, _lab in runs][1:]


# --------------------------------------------------------------------------- #
# 集成
# --------------------------------------------------------------------------- #
def _cluster_cutpoints(
    cut_sets: dict[str, list[int]],
    merge_gap: int,
    n: int,
) -> list[tuple[int, set[str]]]:
    """把三個方法的切點吸附、合併成最終切點。

    `merge_gap` 天內的切點視為同一個轉折（三個方法對「哪一天」本來就會
    差幾天）。代表點取「最多方法贊成的那一天」，並列時取中位數。

    review #14c：舊版是單連結（只跟**上一個點**比距離），密集小切點會一路
    串成一條長鏈，把兩個真的不同的轉折併掉。現在改成：
    - 跟「目前叢集的中心（成員中位數）」比距離，而不是跟最後一個成員比；
    - 叢集寬度上限 ``2 * merge_gap``，免得鏈式吸附無限延伸。
    """
    pts: list[tuple[int, str]] = []
    for name, cuts in cut_sets.items():
        for c in cuts:
            if 0 < int(c) < n:
                pts.append((int(c), name))
    pts.sort()

    clusters: list[list[tuple[int, str]]] = []
    for pos, name in pts:
        if clusters:
            last = clusters[-1]
            centre = float(np.median([p for p, _name in last]))
            if pos - centre <= merge_gap and pos - last[0][0] <= 2 * merge_gap:
                last.append((pos, name))
                continue
        clusters.append([(pos, name)])

    out: list[tuple[int, set[str]]] = []
    for cl in clusters:
        names = {name for _pos, name in cl}
        counts = Counter(pos for pos, _name in cl)
        top = max(counts.values())
        cands = [pos for pos, cnt in counts.items() if cnt == top]
        rep = int(np.median(cands))
        rep = max(1, min(n - 1, rep))
        out.append((rep, names))
    return out


def _refine_and_gate(
    clusters: list[tuple[int, set[str]]],
    logret: np.ndarray,
    radius: int,
    min_size: int,
    penalty: float,
) -> list[tuple[int, set[str]]]:
    """把每個集成切點吸附到「附近似然最優的變點」，並淘汰沒有統計支撐的孤點。

    為什麼要這一步（實測動機）：HMM 與規則法常常比真正的轉折早幾天喊，
    例如真值在 230、HMM 喊 218；只取「最多方法贊成的那一天」會把邊界留在
    218，端點位移算出來就變成兩段都失真。三方法裡只有變點法對「分段常數
    均值」是最大似然估計，所以拿它做校正器：在 pos±radius 內找增益最大的
    切點，若增益超過 `penalty * var(logret)`（跟變點法同一個門檻）就吸附過去。

    沒有通過門檻的切點：
    - 有 >=2 個方法支持 → 保留原位置（多方法互證的「緩慢體制轉換」是
      變點法看不到的型態，不該砍）；
    - 只有 1 個方法 → 丟掉。單一方法在附近找不到任何顯著變點，通常只是
      滾動視窗或狀態機的抖動，留下來只會製造 flip_flop 警告。
    """
    n = len(logret)
    var = float(np.var(logret)) if n else 0.0
    if not np.isfinite(var) or var <= 0.0:
        return clusters
    threshold = penalty * var
    cs = np.concatenate(([0.0], np.cumsum(logret)))

    snapped: list[tuple[int, set[str]]] = []
    for pos, names in clusters:
        lo = max(0, pos - radius)
        hi = min(n, pos + radius)
        if hi - lo < 2 * min_size:
            snapped.append((pos, names))
            continue
        best, gain = _segment_gain(cs, lo, hi, min_size)
        if best is not None and gain >= threshold:
            snapped.append((int(best), names))
        elif len(names) >= 2:
            snapped.append((pos, names))
        # else: 單方法孤點，丟棄

    # 吸附後可能有兩個切點落到同一天，合併它們的方法名
    snapped.sort(key=lambda t: t[0])
    out: list[tuple[int, set[str]]] = []
    for pos, names in snapped:
        if out and out[-1][0] == pos:
            out[-1] = (pos, out[-1][1] | names)
        else:
            out.append((pos, set(names)))
    return out


def _segment_labels(bounds: list[int], values: np.ndarray, range_tol: float) -> list[str]:
    """每段的標籤 = 端點位移（`labeling_spec.md` 第 2 節）。

    `|log(NAV_end/NAV_start)| <= range_tol_log` → range，否則看正負。
    用端點位移而不用段內迴歸斜率：規格就是這樣定義 range 的，
    而且端點位移對「整段淨賺/淨賠」的語意最直白。
    """
    labels: list[str] = []
    for i in range(len(bounds) - 1):
        v0 = float(values[bounds[i]])
        v1 = float(values[bounds[i + 1] - 1])
        move = float(np.log(v1 / v0))
        if abs(move) <= range_tol:
            labels.append("range")
        elif move > 0:
            labels.append("up")
        else:
            labels.append("down")
    return labels


def _merge_same_label(
    bounds: list[int],
    values: np.ndarray,
    range_tol: float,
) -> tuple[list[int], list[str]]:
    """合併相鄰且同標籤的段，直到穩定。

    「只在不改變標籤時合併」是刻意的：`up`+`up` 的合併後位移一定還是正的、
    一定還是 `up`（可加性），所以安全；`range`+`range` 只有在合併後仍在
    `range_tol_log` 內才併。若允許「盤整+盤整→漲」再跟鄰段併，會一路
    串成 500 天的巨型段（實測 016452 就是這樣），那已經不是分段而是吞段。

    這一步同時消掉 `validate()` 的 `flip_flop` 警告：規格說同標籤相鄰段
    「應考慮合併」，預標器不該把這種東西丟給人。
    """
    bounds = list(bounds)
    while len(bounds) > 2:
        labels = _segment_labels(bounds, values, range_tol)
        merged = False
        for i in range(len(labels) - 1):
            if labels[i] != labels[i + 1]:
                continue
            v0 = float(values[bounds[i]])
            v1 = float(values[bounds[i + 2] - 1])
            move = float(np.log(v1 / v0))
            merged_label = "range" if abs(move) <= range_tol else ("up" if move > 0 else "down")
            if merged_label != labels[i]:
                continue
            bounds = bounds[: i + 1] + bounds[i + 2 :]
            merged = True
            break
        if not merged:
            break
    return bounds, _segment_labels(bounds, values, range_tol)


def _repair_bounds(bounds: list[int], n: int, min_len: int) -> list[int]:
    """強制修復切點：合併過短的段。

    為什麼一定要做：`labeling.validate()` 把 `too_short` 當 error，
    而三個方法都可能單獨在轉折附近留下一小段；候選檔必須 0 error
    才進得去人工標注流程。合併原則是「併進較短的鄰段」——
    短段若是雜訊，通常緊鄰的也是雜訊段。
    """
    b = sorted({int(x) for x in bounds if 0 <= int(x) <= n})
    if not b or b[0] != 0:
        b.insert(0, 0)
    if b[-1] != n:
        b.append(n)

    while len(b) > 2:
        lens = [(b[i + 1] - b[i], i) for i in range(len(b) - 1)]
        length, i = min(lens)
        if length >= min_len:
            break
        if i == 0:                       # 首段太短 → 只能丟掉它的結束切點
            drop = 1
        elif i + 1 == len(b) - 1:        # 末段太短 → 只能丟掉它的起始切點
            drop = len(b) - 2
        else:
            left_len = b[i] - b[i - 1]
            right_len = b[i + 2] - b[i + 1]
            drop = i if left_len <= right_len else i + 1
        b.pop(drop)
    return b


def _boundary_confidence(pos: int, n: int, cut_sets: dict[str, list[int]], tol: int) -> float:
    """某個切點的可信度 = 有多少比例的方法在 ±tol 天內也有切點。

    頭尾（0 與 n）是規格強制的邊界（`incomplete` 要求鋪滿），
    一定正確，所以直接給 1.0——不這樣做的話第一段與最後一段的
    confidence 會永遠偏低，人工標注時反而看不到真正的可疑處。
    """
    if pos <= 0 or pos >= n:
        return 1.0
    total = len(cut_sets)
    if total == 0:
        return 0.0
    hits = sum(1 for cuts in cut_sets.values() if any(abs(int(c) - pos) <= tol for c in cuts))
    return hits / total


# --------------------------------------------------------------------------- #
# 對外 API
# --------------------------------------------------------------------------- #
def prelabel(nav: pd.DataFrame, fund: str, cfg: dict) -> pd.DataFrame:
    """對一檔基金產生 `main` 尺度的預標候選段。

    Parameters
    ----------
    nav : DataFrame
        `dataio.load_nav()` 的回傳值（index = 交易日 DatetimeIndex，欄位 nav / ret）。
    fund : str
        基金代碼，原樣寫進 `fund` 欄。
    cfg : dict
        `dataio.load_config()` 的回傳值。

    Returns
    -------
    DataFrame
        `labeling.COLUMNS` + `confidence`（0–1）+ `method`（"hmm"/"cpt"/"rule"
        以 "+" 連接）。保證 `next.start == next_trading_day(prev.end)`、
        首段從 `nav.index[0]` 起、末段到 `nav.index[-1]` 止、每段 >= min_len。
    """
    cfg = cfg or {}
    min_len = int(cfg_get(cfg, "scale", "main", "min_len", default=_FALLBACK["min_len"]))
    tol_days = int(
        cfg_get(cfg, "labeling", "boundary_tolerance_days", default=_FALLBACK["boundary_tolerance_days"])
    )
    range_tol = float(cfg_get(cfg, "labeling", "range_tol_log", default=_FALLBACK["range_tol_log"]))
    n_states = int(cfg_get(cfg, "prelabel", "hmm_states", default=_FALLBACK["hmm_states"]))
    hmm_iters = int(cfg_get(cfg, "prelabel", "hmm_iters", default=_FALLBACK["hmm_iters"]))
    penalty = float(cfg_get(cfg, "prelabel", "pelt_penalty", default=_FALLBACK["pelt_penalty"]))
    windows = list(cfg_get(cfg, "prelabel", "rule_windows", default=list(_FALLBACK["rule_windows"])))
    slope_t = float(cfg_get(cfg, "prelabel", "rule_slope_t", default=_FALLBACK["rule_slope_t"]))
    merge_gap = int(cfg_get(cfg, "prelabel", "merge_gap_days", default=_FALLBACK["merge_gap_days"]))

    if "nav" not in nav.columns:
        raise ValueError("nav 缺少 nav 欄位")
    idx = pd.DatetimeIndex(nav.index)
    values = np.asarray(nav["nav"], dtype=float)
    n = len(values)
    if n == 0:
        raise ValueError(f"{fund}: 淨值序列為空")

    # 用 log 淨值的差分而不是 CSV 的 DailyReturn：DailyReturn 是四捨五入到
    # 小數兩位的百分比，累積誤差會讓「端點位移」的 range 判定不穩。
    logn = np.log(values)
    logret = np.diff(logn, prepend=logn[0])
    logret[0] = 0.0

    # ---- 三個方法各自的切點 ------------------------------------------------- #
    std20 = _causal_rolling_std(pd.Series(logret), window=20, min_periods=5)
    features = np.column_stack([logret, std20])

    cut_sets: dict[str, list[int]] = {
        "hmm": _hmm_cutpoints(features, n_states, hmm_iters, min_len),
        "cpt": _binseg_cutpoints(logret, min_len, penalty),
        "rule": _rule_cutpoints(logn, windows, slope_t, min_len),
    }

    # ---- 集成：合併切點 → 修復段長 → 合併同標籤 → 決定標籤 ----------------- #
    clusters = _cluster_cutpoints(cut_sets, merge_gap, n)
    raw_bounds = [0, *[pos for pos, _names in clusters], n]
    bounds = _repair_bounds(raw_bounds, n, min_len)
    bounds, labels = _merge_same_label(bounds, values, range_tol)

    # 修復後哪些切點還活著（用來標 method）
    bound_set = set(bounds)
    alive = {b: names for b, names in clusters if b in bound_set}

    rows: list[dict] = []
    for i in range(len(bounds) - 1):
        b0, b1 = bounds[i], bounds[i + 1]
        start, end = idx[b0], idx[b1 - 1]

        c0 = _boundary_confidence(b0, n, cut_sets, tol_days)
        c1 = _boundary_confidence(b1, n, cut_sets, tol_days)
        confidence = float((c0 + c1) / 2.0)

        names: set[str] = set()
        for b in (b0, b1):
            if b in alive:
                names |= alive[b]
        method = "+".join(sorted(names)) if names else "none"

        rows.append(
            {
                "fund": str(fund),
                "start_date": start,
                "end_date": end,
                "label": labels[i],
                "scale": "main",
                "source": "model",
                "note": "",
                "confidence": round(confidence, 4),
                "method": method,
            }
        )

    out = pd.DataFrame(rows)
    # 欄位順序固定，方便人工用 Excel 看：規格欄位在前，候選附加欄位在後。
    return out[COLUMNS + ["confidence", "method"]]
