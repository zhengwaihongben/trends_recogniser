"""Stage 0 baseline 對照組：三個「不用 ML」的預測器 + 決定性資料切分。

這個模組只回答一個問題：**不做任何學習，最笨的方法能拿到多少分？**
三個 baseline 由弱到強：

1. ``all_range_predict``  全段 range（單一段）——邊界 F1 的下限。
2. ``rule_slope_predict`` 純 rolling 斜率 t 值切段——傳統技術分析路線。
3. ``hmm_predict``        呼叫既有 ``prelabel(method="hmm")``——無監督分段路線。

三者都回傳**逐日 3 類標籤**（numpy int 陣列），再由 ``labels_to_segments``
統一轉成 ``(start, end, label)`` 段列表，避免三段各自轉段而產生不一致。

標籤編碼沿用專案既有順序（``labeling.LABELS`` == ``eval.LABEL_ORDER``）::

    0 = up, 1 = down, 2 = range

（注意：這個順序是 up/down/range，不是字母序，也不是 down/range/up。）

只依賴 numpy / pandas，不引入任何新套件，也不修改既有模組。
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .assets import ASSET_CLASSES, group_codes
from .dataio import cfg_get, load_config
from .eval import NA_CODE, day_labels_from_segments, segments_from_labels
from .prelabel import prelabel

# --------------------------------------------------------------------------- #
# 標籤編碼
# --------------------------------------------------------------------------- #

#: 逐日整數編碼的順序，必須與 ``labeling.LABELS`` / ``eval.LABEL_ORDER`` 一致。
LABEL_ORDER = ("up", "down", "range")

#: 標籤字串 → 逐日整數編碼。
CODE_OF = {label: idx for idx, label in enumerate(LABEL_ORDER)}

RANGE_CODE = CODE_OF["range"]

#: 指數代碼前綴（陸股：滬 / 深 / 北）。
INDEX_PREFIXES = ("SH", "SZ", "BJ")


def is_index_code(code: str) -> bool:
    """指數代碼判定：SH/SZ/BJ 開頭即視為指數（標的其餘視為基金）。"""
    return str(code).strip().upper().startswith(INDEX_PREFIXES)


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #


def _as_index(nav_index) -> pd.DatetimeIndex:
    """把任何可當索引的東西轉成排序後的 DatetimeIndex。"""
    idx = pd.DatetimeIndex(pd.to_datetime(list(nav_index)))
    if not idx.is_monotonic_increasing:
        raise ValueError("nav_index 必須遞增排序")
    return idx


def _runs(codes) -> list[tuple[int, int, int]]:
    """連續同值區塊 → ``[(start, end_excl, code), ...]``。"""
    arr = np.asarray(codes)
    if arr.size == 0:
        return []
    change = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [arr.size]])
    return [(int(s), int(e), int(arr[s])) for s, e in zip(starts, ends)]


def labels_to_segments(labels, nav_index) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """逐日 3 類標籤 → ``[(start, end, label), ...]``（相鄰同標籤自動合併）。

    這是三個 predictor 共用的唯一轉段入口：段的第一天取 ``index[start]``、
    最後一天取 ``index[end - 1]``（``end`` 為不含端點），因此單一段一定
    覆蓋 ``index[0]`` 到 ``index[-1]``，不會出現 off-by-one。

    長度為 1 的段也會保留（baseline 不做最小段長過濾，交由評估端判定）。
    """
    idx = _as_index(nav_index)
    arr = np.asarray(labels)
    if arr.shape[0] != idx.shape[0]:
        raise ValueError(f"labels 長度 {arr.shape[0]} 與 nav_index 長度 {idx.shape[0]} 不符")
    arr = arr.astype(int, copy=False)

    out: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for start, end, code in _runs(arr):
        if code < 0 or code >= len(LABEL_ORDER):
            raise ValueError(f"非法標籤編碼 {code}（合法值 0..2）")
        out.append((idx[start], idx[end - 1], LABEL_ORDER[code]))
    return out


def _nav_values(nav_df: pd.DataFrame) -> np.ndarray:
    """取 NAV 水準值；優先直接用既有的 ``log_nav`` / ``nav`` 欄位。"""
    for col in ("log_nav", "nav"):
        if col in nav_df.columns:
            values = pd.to_numeric(nav_df[col], errors="coerce").to_numpy(dtype=float)
            if col == "nav":
                with np.errstate(invalid="ignore", divide="ignore"):
                    values = np.log(np.where(values > 0, values, np.nan))
            return values
    raise KeyError(f"nav_df 缺少 'log_nav' 或 'nav' 欄位（現有欄位：{list(nav_df.columns)}）")


# --------------------------------------------------------------------------- #
# Baseline 1：全段 range
# --------------------------------------------------------------------------- #


def all_range_predict(nav_index) -> np.ndarray:
    """最笨的下限：整段都是 range，回傳全為 ``RANGE_CODE`` 的逐日標籤。"""
    idx = _as_index(nav_index)
    return np.full(idx.shape[0], RANGE_CODE, dtype=np.int64)


def all_range_segments(nav_index) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """全段 range 的段列表形式：``[(index[0], index[-1], "range")]``。"""
    idx = _as_index(nav_index)
    if idx.shape[0] == 0:
        return []
    return [(idx[0], idx[-1], "range")]


# --------------------------------------------------------------------------- #
# Baseline 2：rolling 斜率 t 值
# --------------------------------------------------------------------------- #


def _rolling_slope_t(values: np.ndarray, window: int) -> np.ndarray:
    """滾動 OLS 斜率的 t 統計量（前 ``window - 1`` 點為 NaN）。

    對每個長度 ``window`` 的窗口做 ``y ~ a + b x``，回傳 ``b / SE(b)``。
    全程向量化（cumsum），單次 O(n)；與 ``prelabel._rolling_slope_t`` 同式。
    """
    y = np.asarray(values, dtype=float)
    n = y.size
    w = int(window)
    if w < 3 or n < w:
        return np.full(n, np.nan, dtype=float)

    i = np.arange(n, dtype=float)
    cs_y = np.concatenate([[0.0], np.cumsum(y)])
    cs_iy = np.concatenate([[0.0], np.cumsum(i * y)])
    cs_yy = np.concatenate([[0.0], np.cumsum(y * y)])

    starts = np.arange(0, n - w + 1, dtype=float)
    ends = starts + w
    sy = cs_y[ends.astype(int)] - cs_y[starts.astype(int)]
    siy = cs_iy[ends.astype(int)] - cs_iy[starts.astype(int)]
    syy = cs_yy[ends.astype(int)] - cs_yy[starts.astype(int)]

    mean_x = (w - 1) / 2.0
    sxx = w * (w * w - 1) / 12.0
    sxy = (siy - starts * sy) - mean_x * sy  # 中心化後的 sum((x - x̄) y)
    slope = sxy / sxx

    mean_y = sy / w
    sse = syy - sy * mean_y - slope * sxy
    sse = np.clip(sse, 0.0, None)
    var_b = (sse / (w - 2)) / sxx
    with np.errstate(invalid="ignore", divide="ignore"):
        t = slope / np.sqrt(np.maximum(var_b, 1e-18))

    out = np.full(n, np.nan, dtype=float)
    out[w - 1:] = t
    return out


def _absorb_short_runs(codes: np.ndarray, min_len: int) -> np.ndarray:
    """把長度 < ``min_len`` 的連續段併回較長的鄰段（等長則併回前段）。"""
    arr = np.array(codes, dtype=np.int64, copy=True)
    if min_len <= 1:
        return arr
    while True:
        runs = _runs(arr)
        if len(runs) <= 1:
            break
        short = [(k, s, e) for k, (s, e, _) in enumerate(runs) if (e - s) < min_len]
        if not short:
            break
        k, s, e = min(short, key=lambda r: (r[2] - r[1], r[0]))
        if k == 0:
            target = 1
        elif k == len(runs) - 1:
            target = k - 1
        else:
            prev_len = runs[k - 1][1] - runs[k - 1][0]
            next_len = runs[k + 1][1] - runs[k + 1][0]
            target = k - 1 if prev_len >= next_len else k + 1
        arr[s:e] = arr[runs[target][0]]
    return arr


def rule_slope_predict(nav_df, cfg: dict | None = None, scale: str = "main",
                       window: int | None = None, slope_t: float | None = None) -> np.ndarray:
    """純規則 baseline：rolling 斜率的 t 值過門檻才給 up/down，否則 range。

    規則（全部來自 ``config.toml``，不在這裡硬編碼魔術數字）：

    * 斜率窗 ``[prelabel].rule_windows`` 的最小值（預設 20 日）。
    * ``t >= +rule_slope_t`` → up；``t <= -rule_slope_t`` → down；其餘 → range。
    * 前 ``window - 1`` 天沒有 t 值，直接沿用「第一個有值那天」的判斷，
      避免開頭多出一段假的 range。
    * 段長 < ``[scale.<scale>].min_len``（main = 10）就併回較長的鄰段。
    """
    cfg = cfg or load_config()

    windows_cfg = cfg_get(cfg, "prelabel", "rule_windows", default=[20, 60]) or [20]
    if window is None:
        window = int(min(windows_cfg))
    if slope_t is None:
        slope_t = float(cfg_get(cfg, "prelabel", "rule_slope_t", default=2.0))
    min_len = int(cfg_get(cfg, "scale", scale, "min_len", default=10))

    y = _nav_values(nav_df)
    n = y.shape[0]
    codes = np.full(n, RANGE_CODE, dtype=np.int64)

    t_values = _rolling_slope_t(y, int(window))
    valid = ~np.isnan(t_values)
    if valid.any():
        codes[t_values >= slope_t] = CODE_OF["up"]
        codes[t_values <= -slope_t] = CODE_OF["down"]
        first = int(np.argmax(valid))
        codes[:first] = codes[first]

    return _absorb_short_runs(codes, min_len)


# --------------------------------------------------------------------------- #
# Baseline 3：既有 prelabel 的 HMM 路線
# --------------------------------------------------------------------------- #


def hmm_predict(nav_df, cfg: dict | None = None, fund: str | None = None,
                scale: str = "main") -> np.ndarray:
    """無監督 baseline：呼叫既有 ``prelabel``，再把段展開成逐日標籤。

    注意（API 陷阱）：``prelabel`` 的簽名是 ``prelabel(nav, fund, cfg)``，
    **沒有** ``method=`` 參數（任務規格寫的 ``method="hmm"`` 並不存在）。
    它是 HMM + 變點 + 規則的整合輸出，逐段以 ``method`` 欄位記錄誰貢獻的
    切點。因此在不能改 ``prelabel.py`` 的前提下，這裡就是「prelabel 預設
    整合輸出」當作無監督對照組——這仍是不需要訓練的 baseline。

    ``prelabel`` 保證輸出完整覆蓋、標籤合法；這裡仍把「未覆蓋」的 NA 碼
    收斂成 range，確保回傳值必定落在 0..2。
    """
    cfg = cfg or load_config()
    if fund is None:
        fund = nav_df.attrs.get("fund") or nav_df.attrs.get("code") or "NAV"

    index = _as_index(nav_df.index)
    labels_df = prelabel(nav_df, str(fund), cfg)
    segs = segments_from_labels(labels_df, scale=scale)
    codes = day_labels_from_segments(segs, index)
    codes = np.where(codes == NA_CODE, RANGE_CODE, codes)
    return codes.astype(np.int64)


# --------------------------------------------------------------------------- #
# Stage 0 資料切分（決定性）
# --------------------------------------------------------------------------- #

_SPLIT_INDEX_TEST = 3
_SPLIT_INDEX_DEV = 2
_SPLIT_FUND_TEST = 5
_SPLIT_FUND_DEV = 2


def _md5_key(code: str) -> tuple[str, str]:
    return (hashlib.md5(code.encode("utf-8")).hexdigest(), code)


def stage0_split(codes) -> dict[str, list[str]]:
    """把標的代碼切成 train / dev / test，**完全決定性**（不看資料、不看時間）。

    規則
    ----
    1. 去重、去空白、轉大寫後排序。
    2. ``code.startswith(("SH", "SZ", "BJ"))`` 判為指數，其餘判為基金。
    3. 兩組各自用 ``(md5(code).hexdigest(), code)`` 升冪排序（md5 讓切分與
       代碼本身的命名/上市順序無關，但仍可重現；同時以 code 破平手）。
    4. ``test`` = 指數排序前 3 + 基金排序前 5（共 8 檔）。
       ``dev``  = 指數下 2 檔 + 基金下 2 檔（共 4 檔）。
       其餘全部 ``train``。
    5. assert：三組兩兩互斥、聯集等於輸入全集、test 同時含指數與基金。

    參數
    ----
    codes : 可迭代的標的代碼（允許重複）。

    回傳
    ----
    ``{"train": [...], "dev": [...], "test": [...]}``，三組內各自排序。

    註：正式資料的 58 檔（13 指數 + 45 基金）→ test 8 / dev 4 / train 46。
    """
    uniq = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
    if not uniq:
        raise ValueError("stage0_split 收到空的 codes")

    indices = sorted([c for c in uniq if is_index_code(c)], key=_md5_key)
    funds = sorted([c for c in uniq if not is_index_code(c)], key=_md5_key)

    assert len(indices) >= _SPLIT_INDEX_TEST + _SPLIT_INDEX_DEV, (
        f"指數檔數不足：需要 {_SPLIT_INDEX_TEST + _SPLIT_INDEX_DEV} 檔，實際 {len(indices)} 檔"
    )
    assert len(funds) >= _SPLIT_FUND_TEST + _SPLIT_FUND_DEV, (
        f"基金檔數不足：需要 {_SPLIT_FUND_TEST + _SPLIT_FUND_DEV} 檔，實際 {len(funds)} 檔"
    )

    test = indices[:_SPLIT_INDEX_TEST] + funds[:_SPLIT_FUND_TEST]
    dev = indices[_SPLIT_INDEX_TEST:_SPLIT_INDEX_TEST + _SPLIT_INDEX_DEV] + \
        funds[_SPLIT_FUND_TEST:_SPLIT_FUND_TEST + _SPLIT_FUND_DEV]

    test_set, dev_set = set(test), set(dev)
    train = [c for c in uniq if c not in test_set and c not in dev_set]

    # ---- 不變量 ----
    assert not (test_set & dev_set), "test 與 dev 有交集"
    assert not (test_set & set(train)), "test 與 train 有交集"
    assert not (dev_set & set(train)), "dev 與 train 有交集"
    assert test_set | dev_set | set(train) == set(uniq), "切分未覆蓋全部代碼"
    assert any(is_index_code(c) for c in test), "test 缺少指數"
    assert any(not is_index_code(c) for c in test), "test 缺少基金"

    return {"train": sorted(train), "dev": sorted(dev), "test": sorted(test)}


# --------------------------------------------------------------------------- #
# Stage 0 資料切分（資產分池；**opt-in**，預設仍是上面的 md5 切分）
# --------------------------------------------------------------------------- #

#: 資產分池配額 `(test, dev)`；合計 10 / 5。
_ASSET_QUOTAS: dict[str, tuple[int, int]] = {
    "index": (3, 2),
    # 個股標注量已到 32 窗（19 檔），test 收 4 窗、dev 2 窗，讓結論不靠 3 檔在撐。
    "stock": (4, 2),
    "fund": (3, 1),
}

#: 可選的切分模式。`[split].mode` 或 `split_for_codes(mode=...)` 指定。
SPLIT_MODES = ("md5", "asset")

#: 配額不足時的最小 train 檔數（每類至少留 1 檔給訓練）。
_MIN_TRAIN_PER_CLASS = 1


def _asset_quota(name: str, available: int, quotas) -> tuple[int, int]:
    """單一資產類別實際可切的 `(test, dev)` 數。

    配額不足時先砍 dev、再砍 test，且每類至少留 `_MIN_TRAIN_PER_CLASS` 檔
    給 train——小樣本（例如只有 2 檔個股）不會把整類抽乾。
    """
    test_q, dev_q = quotas.get(name, (0, 0))
    test_n = min(int(test_q), available)
    dev_n = min(int(dev_q), available - test_n)
    while test_n + dev_n > available - _MIN_TRAIN_PER_CLASS:
        if dev_n > 0:
            dev_n -= 1
        elif test_n > 0:
            test_n -= 1
        else:
            break
    return max(test_n, 0), max(dev_n, 0)


def stage0_split_by_asset(codes, cfg: dict | None = None, quotas=None) -> dict[str, list[str]]:
    """按資產類別分池的切分：test/dev 一定含指數、個股、基金（資料允許時）。

    與 `stage0_split()` 的差別只有「分池方式」：

    1. 每類標的先按 `assets.asset_class()` 分類（index / stock / fund）。
    2. 每類內部用 `(md5(code), code)` 升冪排序——與 md5 切分同樣決定性、
       與輸入順序無關。
    3. 每類取前 `test` 檔進 test、接著 `dev` 檔進 dev（預設 index 3/2、
       stock 4/2、fund 3/1），其餘全進 train。
    4. assert：三組互斥、聯集完整、test 非空、每個「有 2 檔以上」的資產類別
       都至少有一檔落在 test 或 dev（這就是「個股要有 test 覆蓋」的保證）。

    Parameters
    ----------
    codes
        可迭代的標的代碼（允許重複）。
    cfg
        config dict；用來讀 `[assets].stocks`（見 `trendseg.assets`）。
    quotas
        `{類別: (test 數, dev 數)}`；`None` 用 `_ASSET_QUOTAS`。

    Returns
    -------
    dict
        與 `stage0_split()` 同結構的 `{"train": [...], "dev": [...], "test": [...]}`。
    """
    uniq = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
    if not uniq:
        raise ValueError("stage0_split_by_asset 收到空的 codes")

    groups = group_codes(uniq, cfg)
    q = dict(_ASSET_QUOTAS if quotas is None else quotas)

    test: list[str] = []
    dev: list[str] = []
    for name in ASSET_CLASSES:
        ordered = sorted(groups.get(name, []), key=_md5_key)
        test_n, dev_n = _asset_quota(name, len(ordered), q)
        test.extend(ordered[:test_n])
        dev.extend(ordered[test_n:test_n + dev_n])

    test_set, dev_set = set(test), set(dev)
    train = [c for c in uniq if c not in test_set and c not in dev_set]

    # ---- 不變量 ----
    assert not (test_set & dev_set), "test 與 dev 有交集"
    assert not (test_set & set(train)), "test 與 train 有交集"
    assert not (dev_set & set(train)), "dev 與 train 有交集"
    assert test_set | dev_set | set(train) == set(uniq), "切分未覆蓋全部代碼"
    assert test, "test 是空的（配額或資料不足）"
    for name in ASSET_CLASSES:
        if len(groups.get(name, [])) >= 2:
            covered = [c for c in groups[name] if c in test_set or c in dev_set]
            assert covered, f"{name} 類沒有任何 test/dev 覆蓋"

    return {"train": sorted(train), "dev": sorted(dev), "test": sorted(test)}


def split_for_codes(codes, cfg: dict | None = None, mode: str | None = None) -> dict[str, list[str]]:
    """依 `[split].mode`（或 `mode` 參數）選切分器。

    * ``"md5"``（預設，既有行為）→ `stage0_split()`
    * ``"asset"`` → `stage0_split_by_asset()`（個股/指數/基金都進 test）

    Raises
    ------
    ValueError
        模式不是 `SPLIT_MODES` 之一。
    """
    chosen = mode if mode is not None else cfg_get(cfg, "split", "mode", default="md5")
    chosen = str(chosen).strip().lower()
    if chosen not in SPLIT_MODES:
        raise ValueError(f"未知的切分模式 {chosen!r}（可用：{', '.join(SPLIT_MODES)}）")
    if chosen == "asset":
        return stage0_split_by_asset(codes, cfg)
    return stage0_split(codes)
