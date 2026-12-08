"""評估：把「預測的分段邊界」與「人工金標邊界」對照，產出邊界與方向指標。

本模組只做「比對」，不訓練模型、不產生預測。所有邊界運算一律以**交易日位置**
（`DatetimeIndex` 的 0..T-1）為單位，不用 `Timedelta(days=N)` 的日曆日比較：
窗口裡有週末與假日，日曆日差 5 天可能只是 3 個交易日，兩者混用會讓指標失去
意義（也讓跨基金、跨窗口的結果不可比）。

主要概念
--------
段（segment）
    `(start, end, label)`，`start` / `end` 都是交易日（含頭含尾），`label` 是
    `LABEL_ORDER` 其中之一。
邊界（boundary）
    段的**起點**。窗口第一段的起點是「第一天」，不是預測目標，一律排除；
    所以 `T` 個交易日的窗口最多有 `T-1` 個邊界。
容差（tolerance）
    以**交易日位置**計的距離；`|pred - gold| <= tol_days` 才算命中。
忽略帶（band）
    金標邊界兩側 `band_days` 個交易日內，模型的方向判斷本來就沒有意義
    （切點差一兩天就會翻面），逐日方向一致率只在帶外計算。

用法
----
    from trendseg.eval import evaluate_all

    pred_by_window = {"161725_20240901_20261204": pred_segments}
    result = evaluate_all(pred_by_window)
    result["summary"]["micro"]["f1"]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dataio import cfg_get, list_label_entries, load_config, load_window_nav
from .labeling import load_labels

__all__ = [
    "LABEL_ORDER",
    "MERGE_ADJACENT",
    "segments_from_labels",
    "day_labels_from_segments",
    "boundary_positions",
    "match_boundaries",
    "boundary_prf1",
    "segment_count_ratio",
    "direction_agreement",
    "evaluate_window",
    "aggregate",
    "evaluate_all",
]

# 逐日標籤的整數編碼順序；未覆蓋（不在任何段內）填 NA_CODE。
LABEL_ORDER = ("up", "down", "range")
NA_CODE = 3

# 相鄰且同標籤的段（使用者編輯留下的 flip-flop）在逐日標籤上**完全不可區分**：
# 中間那個「切點」模型永遠命中不了，留著只會製造必然的 FN（例：002910 的
# 兩段相鄰 range）。所以預設在 `segments_from_labels()` 就把這種接縫併掉。
MERGE_ADJACENT = True

_DEFAULT_TOL_DAYS = 5
_DEFAULT_BAND_DAYS = 3


# --------------------------------------------------------------------------- #
# 內部工具
# --------------------------------------------------------------------------- #
def _as_index(index) -> pd.DatetimeIndex:
    """把任意索引寫法轉成 `DatetimeIndex`（不複製已在用同一個物件）。"""
    return index if isinstance(index, pd.DatetimeIndex) else pd.DatetimeIndex(index)


def _stamp(ts) -> np.datetime64:
    """`Timestamp` / 字串 / `datetime` → `datetime64[ns]`（給 `searchsorted` 用）。"""
    return np.datetime64(pd.Timestamp(ts), "ns")


def _aligned_positions(
    segments, index: pd.DatetimeIndex, *, drop_first: bool
) -> list[int]:
    """把每個段的起點對齊到交易日位置。

    起點不是交易日時對齊到**第一個 >= 該日**的交易日（週末 → 下一個交易日）；
    對齊後落在窗口外（< 0 或 >= T）者丟掉；`drop_first=True` 時再排除位置 0。
    回傳遞增且去重的 list（多段對齊到同一天只算一個邊界）。
    """
    n_days = len(index)
    if n_days == 0 or not segments:
        return []
    values = index.values
    seen: set[int] = set()
    for start, _end, _label in segments:
        pos = int(np.searchsorted(values, _stamp(start), side="left"))
        if pos >= n_days:
            continue
        if drop_first and pos == 0:
            continue
        seen.add(pos)
    return sorted(seen)


def _finite(value) -> bool:
    """是不是可用的有限數值（None / NaN / inf 都算不可用）。"""
    if value is None or isinstance(value, bool):
        return False
    try:
        out = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(out))


def _safe_div(num: float, den: float) -> float:
    """除數為 0 時回 nan（指標「無從定義」比硬給 0 誠實）。"""
    return float(num) / float(den) if den else float("nan")


def _merge_adjacent(
    segments, merge: bool = True
) -> tuple[list[tuple[pd.Timestamp, pd.Timestamp, str]], int]:
    """合併「相接或重疊且同標籤」的相鄰段，回 `(段清單, 合併接縫數)`。

    呼叫端要先依 `(start, end)` 排序。判定條件是
    `start <= prev_end + 1 day` 且 `label` 相同（重疊時 `end` 取較大者）；
    同標籤但中間有 gap 的兩段**不**合併——那段 gap 在逐日標籤上是真的缺口，
    邊界是有意義的。

    回傳的第二個值是「實際併掉的接縫數」（段數減少的量）：三段連鎖同標籤
    → 2。這個數字要能一路傳到 `aggregate()`，才看得出某個窗口的分數被
    flip-flop 影響了多少。
    """
    rows = list(segments or [])
    if not merge or len(rows) < 2:
        return rows, 0

    out: list[tuple[pd.Timestamp, pd.Timestamp, str]] = [rows[0]]
    merged = 0
    for start, end, label in rows[1:]:
        prev_start, prev_end, prev_label = out[-1]
        if label == prev_label and start <= prev_end + pd.Timedelta(days=1):
            out[-1] = (prev_start, max(prev_end, end), prev_label)
            merged += 1
        else:
            out.append((start, end, label))
    return out, merged


def _drop_invisible_boundaries(segments, positions, index) -> tuple[np.ndarray, int]:
    """丟掉「逐日標籤在那一天沒有變化」的邊界，回 `(新位置陣列, 丟掉的數量)`。

    週五收在 `range`、週一又從 `range` 開始（中間只隔週末）時，兩段在日曆上
    不算相接，但在逐日標籤上完全看不出切點——模型永遠命中不了，留著就是必然
    的 FN。這裡用 `day_labels_from_segments()` 的結果做最後一道守門：邊界只有
    在「當天標籤 != 前一天標籤」時才是有意義的。

    空隙（NA）兩側的段不受影響：`NA != up`，所以跨空隙的邊界照樣保留。
    """
    pos = np.asarray(positions, dtype=np.int64).ravel()
    if len(pos) == 0 or len(segments) < 2:
        return pos, 0
    idx = _as_index(index)
    day = day_labels_from_segments(segments, idx)
    keep = [int(p) for p in pos if 0 < p < len(idx) and day[p] != day[p - 1]]
    return np.array(keep, dtype=np.int64), int(len(pos) - len(keep))


def _clip_to_index(segments, index) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """只留「在 `index` 內至少有一個交易日」的段，並把起訖裁到首尾交易日。

    標注檔可能延伸到 NAV 之後（例如 `012553_20210721_20261204` 標到
    2026-12-04、淨值只到 2025-03-05）：那段區間模型根本沒東西可評，裁掉；
    整段落在 `index` 之外、或起訖恰好只蓋到週末（一個交易日都沒有）的段
    直接丟掉，免得它偷偷幫分母加 1。
    """
    idx = _as_index(index)
    if len(idx) == 0:
        return []
    out: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for start, end, label in list(segments or []):
        p0 = int(np.searchsorted(idx.values, _stamp(start), side="left"))
        p1 = int(np.searchsorted(idx.values, _stamp(end), side="right")) - 1
        if p0 > p1:  # 一個交易日都沒蓋到（含整段在窗口外）
            continue
        out.append((idx[p0], idx[p1], label))
    return out


def _evaluable(segments, index) -> tuple[list, np.ndarray, int, int]:
    """把段清單整理成「可評分視圖」，回 `(視圖段, 可見切點位置, 不可見切點數, 合併接縫數)`。

    這是 F1 與段數比**共用**的那一份東西，所以兩者的分母不會各說各話：
    先合併相鄰同標籤（`_merge_adjacent`），再裁到 `index`（`_clip_to_index`），
    最後剔掉逐日標籤看不出變化的切點（`_drop_invisible_boundaries`）。

    「可評分視圖的段數」= `len(視圖段) - 不可見切點數`：每個不可見切點代表
    相鄰兩段在逐日標籤上其實是同一段，段數要跟著少 1。
    """
    idx = _as_index(index)
    merged, merged_pairs = _merge_adjacent(segments)
    view = _clip_to_index(merged, idx)
    pos, invisible = _drop_invisible_boundaries(
        view, boundary_positions(view, idx), idx
    )
    return view, pos, invisible, merged_pairs


# --------------------------------------------------------------------------- #
# 段與逐日標籤
# --------------------------------------------------------------------------- #
def segments_from_labels(
    df: pd.DataFrame, scale: str = "main", merge: bool | None = None
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """把 7 欄標注表轉成 `(start, end, label)` 清單。

    只取 `scale` 相符的列（沒有 `scale` 欄時視為全部），丟掉日期無法解析或
    起日晚於迄日的壞列，最後依 `(start, end)` 排序。

    `merge`（預設 `MERGE_ADJACENT`）開啟時，相接或重疊且同標籤的相鄰段會併成
    一段（end 取較大者）。理由見 `MERGE_ADJACENT`：那種接縫在逐日標籤上不可
    區分，留著只會變成必然的 FN。`merge=False` 回傳檔案原樣（診斷/統計用）。
    """
    if df is None or len(df) == 0:
        return []
    if merge is None:
        merge = MERGE_ADJACENT
    sub = df if "scale" not in df.columns else df[df["scale"] == scale]

    rows: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for _, rec in sub.iterrows():
        start = pd.to_datetime(rec.get("start_date"), errors="coerce")
        end = pd.to_datetime(rec.get("end_date"), errors="coerce")
        if pd.isna(start) or pd.isna(end):
            continue
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        if start > end:
            continue
        rows.append((start, end, str(rec.get("label", "")).strip()))
    rows.sort(key=lambda r: (r[0], r[1]))
    merged_rows, _n_merged = _merge_adjacent(rows, merge=bool(merge))
    return merged_rows


def day_labels_from_segments(segments, index) -> np.ndarray:
    """把段展開成逐日標籤（`(T,) int64`，值為 `LABEL_ORDER` 的索引，未覆蓋填 3）。

    段之間的空隙就是 3：這裡不會幫你補段，空隙代表「這幾天沒有分類」。
    重疊時後面的段覆蓋前面的段（呼叫端本來就該給出無重疊的段）。
    """
    idx = _as_index(index)
    out = np.full(len(idx), NA_CODE, dtype=np.int64)
    if len(idx) == 0 or not segments:
        return out

    values = idx.values
    for start, end, label in segments:
        if label not in LABEL_ORDER:
            continue
        code = LABEL_ORDER.index(label)
        lo = int(np.searchsorted(values, _stamp(start), side="left"))
        hi = int(np.searchsorted(values, _stamp(end), side="right"))
        if hi > lo:
            out[lo:hi] = code
    return out


# --------------------------------------------------------------------------- #
# 邊界
# --------------------------------------------------------------------------- #
def boundary_positions(segments, index) -> np.ndarray:
    """段起點在 `index` 上的位置（`(K,) int64`，遞增、去重）。

    規則：
      * 位置 0（窗口第一個交易日）不是預測目標，一律排除；
      * 起點不是交易日（例如週末）→ 對齊到第一個 >= 該日的交易日；
      * 對齊後重複（多段落在同一天）只留一個；對齊後超出窗口的丟掉。
    """
    return np.array(
        _aligned_positions(segments, _as_index(index), drop_first=True), dtype=np.int64
    )


def match_boundaries(pred_pos, gold_pos, tol_days: int) -> list[dict]:
    """一對一邊界匹配（貪婪）：回傳 `[{"pred", "gold", "dist"}, ...]`。

    把所有 `|pred - gold| <= tol_days` 的候選依 `(dist, pred, gold)` 升冪排序，
    再依序取用；每個 pred 與每個 gold 最多用一次。回傳結果依 `pred` 排序。

    刻意**不**用「每個 pred 各自找最近的 gold」：那會讓多個 pred 搶同一個
    gold（或反之），tp 被重複計算，F1 會虛高。這裡的貪婪策略保證
    `tp <= min(n_pred, n_gold)`。
    """
    preds = sorted({int(p) for p in np.asarray(pred_pos, dtype=np.int64).ravel()})
    golds = sorted({int(g) for g in np.asarray(gold_pos, dtype=np.int64).ravel()})
    if not preds or not golds:
        return []

    tol = max(int(tol_days), 0)
    candidates: list[tuple[int, int, int]] = []
    for p in preds:
        for g in golds:
            dist = abs(p - g)
            if dist <= tol:
                candidates.append((dist, p, g))
    candidates.sort()

    used_pred: set[int] = set()
    used_gold: set[int] = set()
    matches: list[dict] = []
    for dist, p, g in candidates:
        if p in used_pred or g in used_gold:
            continue
        used_pred.add(p)
        used_gold.add(g)
        matches.append({"pred": p, "gold": g, "dist": dist})
    matches.sort(key=lambda m: (m["pred"], m["gold"]))
    return matches


def boundary_prf1(
    pred_segments, gold_segments, index, tol_days: int | None = None, cfg: dict | None = None
) -> dict:
    """邊界 precision / recall / F1（容差以交易日位置計）。

    Parameters
    ----------
    pred_segments, gold_segments
        兩邊的段清單，格式同 `segments_from_labels()` 的回傳值。
    index
        該窗口的交易日索引（`DatetimeIndex`）。
    tol_days
        容差（交易日位置）；None → `config.toml` 的
        `[labeling] boundary_tolerance_days`（沒有就 5）。
    cfg
        `config.toml` 載入後的 dict；None → 現讀。

    Returns
    -------
    dict
        `tp` / `fp` / `fn` / `precision` / `recall` / `f1` /
        `n_pred` / `n_gold` / `n_pred_segments` / `n_gold_segments` /
        `matches` / `tol_days` / `merged_pairs` / `merged_pairs_pred`。

    `n_pred_segments` / `n_gold_segments` 是「可評分視圖」的**段數**（已合併、
    已裁到 `index`、已剔除不可見切點），與 `n_pred` / `n_gold`（切點數）不同；
    `segment_count_ratio()` 與 `evaluate_window()["count_ratio"]` 用的就是這兩個
    數，所以段數比不會再拿未合併的段數當分母製造假警報。

    兩邊的段都會先做相鄰同標籤合併（見 `MERGE_ADJACENT`），並丟掉「逐日標籤
    在那一天沒有變化」的邊界（例如週五→週一同標籤）：這種接縫在逐日標籤上
    看不見，算成邊界只會製造必然的 FN。`merged_pairs` 是金標這側實際處理掉的
    接縫數（`boundary_prf1` 收到已合併且無不可見邊界的段時就是 0）；
    `merged_pairs_pred` 是預測那側的。

    空集合的約定（不丟例外）：
      * 兩邊都空 → 三個比率都是 `nan`（無從比較）；
      * 只有一邊空 → 有預測的那邊算 0.0，另一邊 `nan`，`f1` 為 0.0；
      * 其餘照定義算。
    """
    cfg = load_config() if cfg is None else cfg
    if tol_days is None:
        tol_days = int(
            cfg_get(
                cfg, "labeling", "boundary_tolerance_days", default=_DEFAULT_TOL_DAYS
            )
        )
    tol = max(int(tol_days), 0)

    idx = _as_index(index)
    pred_view, pred_pos, pred_invisible, merged_pred = _evaluable(pred_segments, idx)
    gold_view, gold_pos, gold_invisible, merged_gold = _evaluable(gold_segments, idx)
    merged_pred += pred_invisible
    merged_gold += gold_invisible
    matches = match_boundaries(pred_pos, gold_pos, tol)

    tp = len(matches)
    n_pred = int(len(pred_pos))
    n_gold = int(len(gold_pos))
    # 與上面同一份視圖的段數：供 count_ratio / 段數診斷使用，分母不再另外算。
    n_pred_segments = max(len(pred_view) - pred_invisible, 0)
    n_gold_segments = max(len(gold_view) - gold_invisible, 0)
    fp = n_pred - tp
    fn = n_gold - tp

    if n_pred == 0 and n_gold == 0:
        precision = recall = f1 = float("nan")
    elif n_pred == 0:  # 只有金標有邊界：一個都沒抓到
        precision, recall, f1 = float("nan"), 0.0, 0.0
    elif n_gold == 0:  # 金標沒有邊界（例如全 range）：全是誤報
        precision, recall, f1 = 0.0, float("nan"), 0.0
    else:
        precision = _safe_div(tp, n_pred)
        recall = _safe_div(tp, n_gold)
        denom = 2 * tp + fp + fn
        f1 = _safe_div(2 * tp, denom)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_pred": n_pred,
        "n_gold": n_gold,
        "n_pred_segments": n_pred_segments,
        "n_gold_segments": n_gold_segments,
        "matches": matches,
        "tol_days": tol,
        "merged_pairs": merged_gold,
        "merged_pairs_pred": merged_pred,
    }


def _segment_count(segments, index) -> int:
    """可評分視圖的段數；`index` 給 None 時只做相鄰同標籤合併（不裁切）。

    `segments` 可以是 `(start, end, label)` 清單，也可以是 7 欄金標 DataFrame
    （直接吃 DataFrame 時會先轉成段，並套用合併規則）。
    """
    if segments is None:
        return 0
    if isinstance(segments, pd.DataFrame):
        segments = segments_from_labels(segments)
    if index is None:
        return int(len(_merge_adjacent(segments)[0]))
    view, _pos, invisible, _merged = _evaluable(segments, index)
    return max(len(view) - invisible, 0)


def segment_count_ratio(pred_segments, gold_segments, index=None) -> float:
    """段數比 `n_pred / n_gold`；金標 0 段時回 `nan`。

    只看段數，不看切在哪裡：1.0 代表「數量抓對了」，偏大代表過度切段。

    分母與 `boundary_prf1()` 用**同一份**金標視圖：相鄰同標籤先合併、裁到
    `index` 內有交易日的部分、再剔除逐日標籤看不出變化的切點。理由：拿未合併
    的原始段數當分母，一個 12 段被併成 6 段的窗口會回 0.5，明明 F1=1.0 卻被
    記成段數失控。`012553` 那種「金標超出 NAV」的窗口也只有 NAV 蓋得到
    的段進分母；`pred_segments` 同樣裁到 `index`，兩邊比較的是同一段區間。

    `index` 沒給時只做合併（無從判斷週末接縫是否可見），要精確對齊 F1 請傳。
    """
    n_pred = _segment_count(pred_segments, index)
    n_gold = _segment_count(gold_segments, index)
    if n_gold == 0:
        return float("nan")
    return float(n_pred) / float(n_gold)


# --------------------------------------------------------------------------- #
# 方向
# --------------------------------------------------------------------------- #
def direction_agreement(
    pred_segments,
    gold_segments,
    index,
    band_days: int | None = None,
    gold_df: pd.DataFrame | None = None,
    cfg: dict | None = None,
) -> dict:
    """逐日方向一致率，**只算金標邊界 ±`band_days` 以外**的日子。

    為什麼要排除忽略帶：切點差一兩天就足以讓某一天從 up 變 down，帶內那幾天
    的方向沒有資訊量；把它算進一致率只會懲罰「切點很接近但方向對」的模型。

    Parameters
    ----------
    pred_segments
        預測段（`(start, end, label)`）。
    gold_segments
        金標段；`gold_df` 給了就以它為準（見下）。
    index
        窗口的交易日索引。
    band_days
        忽略帶半徑（交易日位置）；None → `[labeling] ignore_band_days`（沒有就 3）。
        帶涵蓋「金標段起點 ± band_days」；窗口第一段的起點不算邊界（那裡沒有
        切點可言），所以窗口開頭幾天照常計分。`band_days=0` 表示完全不做
        忽略帶（當天也照算），不是「只忽略切點當天」。
    gold_df
        7 欄金標表；提供時用它算 `gold_segments`（呼叫端不必先轉一次）。
    cfg
        `config.toml` 載入後的 dict；None → 現讀。

    Returns
    -------
    dict
        `agree` / `disagree` / `total` / `rate` / `band_days`。
        `total == 0`（全部都落在帶內）時 `rate` 為 `nan`；預測沒有覆蓋到的日子
        算 `disagree`（漏掉方向也是一種錯）。
    """
    cfg = load_config() if cfg is None else cfg
    if gold_df is not None:
        gold_segments = segments_from_labels(gold_df)
    if band_days is None:
        band_days = int(
            cfg_get(cfg, "labeling", "ignore_band_days", default=_DEFAULT_BAND_DAYS)
        )
    band = max(int(band_days), 0)

    idx = _as_index(index)
    n_days = len(idx)
    if n_days == 0:
        return {"agree": 0, "disagree": 0, "total": 0, "rate": float("nan"), "band_days": band}

    pred_day = day_labels_from_segments(pred_segments, idx)
    gold_day = day_labels_from_segments(gold_segments, idx)

    keep = gold_day != NA_CODE  # 金標自己有空隙的日子無從判斷
    if band > 0:  # band=0 代表不做忽略帶（不是「只忽略切點當天」）
        for pos in _aligned_positions(gold_segments, idx, drop_first=True):
            lo = max(pos - band, 0)
            hi = min(pos + band + 1, n_days)
            keep[lo:hi] = False

    agree = int(np.sum(keep & (pred_day == gold_day)))
    disagree = int(np.sum(keep & (pred_day != gold_day)))
    total = agree + disagree
    return {
        "agree": agree,
        "disagree": disagree,
        "total": total,
        "rate": float(agree) / float(total) if total else float("nan"),
        "band_days": band,
    }


# --------------------------------------------------------------------------- #
# 單窗 / 全資料集
# --------------------------------------------------------------------------- #
def evaluate_window(
    nav_index, pred_segments, gold_df: pd.DataFrame, cfg: dict | None = None
) -> dict:
    """單一窗口的總評：邊界 P/R/F1 + 段數比 + 逐日方向。

    `gold_df` 是該窗口的 7 欄金標表（`labeling.load_labels()` 的回傳值），
    只取 `scale="main"` 的列。

    `count_ratio` 是 `n_pred_segments / n_gold_segments`，分子分母都取自
    `boundary_prf1()` 的同一份可評分視圖（已合併相鄰同標籤、已裁到 NAV
    覆蓋範圍、已剔除不可見切點），所以「12 段被併成 6 段」的窗口不會回 0.5。
    """
    cfg = load_config() if cfg is None else cfg
    idx = _as_index(nav_index)
    gold_segments = segments_from_labels(gold_df)
    # 給 boundary_prf1 的是「未合併」的原始段：它自己會併，並回報併了幾處。
    raw_gold = segments_from_labels(gold_df, merge=False)

    prf = boundary_prf1(pred_segments, raw_gold, idx, cfg=cfg)
    direction = direction_agreement(pred_segments, gold_segments, idx, cfg=cfg)

    out = dict(prf)
    out.update(
        {
            "count_ratio": _safe_div(
                prf["n_pred_segments"], prf["n_gold_segments"]
            ),
            "pred_segments_count": int(len(pred_segments or [])),
            "gold_segments_count": int(len(gold_segments)),
            "direction": direction,
            "n_days": int(len(idx)),
        }
    )
    return out


def aggregate(per_window) -> dict:
    """把多個窗口的 `evaluate_window()` 結果彙總。

    `micro` 與 `macro` 的差別是本函式存在的理由：micro 用總 tp/fp/fn 算，
    大窗口（段多）自然主導；macro 是每窗 F1 的平均，小窗口與大窗口等重。
    兩者差距大 → 模型在不同窗口的表現不平均。

    Parameters
    ----------
    per_window
        `list[dict]`，每個 dict 至少要有 `f1` / `precision` / `recall` /
        `tp` / `fp` / `fn` / `count_ratio` / `direction.rate`。

    Returns
    -------
    dict
        `micro`（`precision` / `recall` / `f1` / `tp` / `fp` / `fn`）、
        `macro_boundary_f1`、`median_boundary_f1`、`windows_ge_0_6`、
        `windows`、`count_ratio_median`、`windows_count_within_30pct`、
        `direction_rate_mean`、`merged_pairs`（各窗相鄰同標籤接縫的總合併數）。
        任何 nan 都略過（沒有可算的樣本就回 nan）。
    """
    rows = list(per_window or [])

    tp = sum(int(r.get("tp") or 0) for r in rows)
    fp = sum(int(r.get("fp") or 0) for r in rows)
    fn = sum(int(r.get("fn") or 0) for r in rows)
    denom = 2 * tp + fp + fn
    micro = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, denom),
    }

    f1s = [float(r["f1"]) for r in rows if _finite(r.get("f1"))]
    ratios = [float(r["count_ratio"]) for r in rows if _finite(r.get("count_ratio"))]
    rates = [
        float(r["direction"]["rate"])
        for r in rows
        if isinstance(r.get("direction"), dict) and _finite(r["direction"].get("rate"))
    ]

    return {
        "micro": micro,
        "macro_boundary_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "median_boundary_f1": float(np.median(f1s)) if f1s else float("nan"),
        "windows_ge_0_6": int(sum(1 for v in f1s if v >= 0.6)),
        "windows": len(rows),
        "count_ratio_median": float(np.median(ratios)) if ratios else float("nan"),
        "windows_count_within_30pct": int(sum(1 for v in ratios if abs(v - 1.0) <= 0.3)),
        "direction_rate_mean": float(np.mean(rates)) if rates else float("nan"),
        "merged_pairs": int(sum(int(r.get("merged_pairs") or 0) for r in rows)),
    }


def evaluate_all(pred_by_window: dict, windows=None, cfg: dict | None = None) -> dict:
    """對多個窗口跑 `evaluate_window()`，再彙總。

    這個函式是「給定預測對金標」用的：**不產生預測**，預測由呼叫端提供。

    Parameters
    ----------
    pred_by_window
        `{label 檔 stem: pred_segments}`，key 就是 `<fund>_<start>_<end>`
        （`data/labelled/` 的檔名去掉 `.csv`）。
    windows
        要評估的窗口；None → `dataio.list_label_entries()`。沒有對應預測的
        窗口直接略過（不會被當成「0 分」而拉低平均）。
    cfg
        `config.toml` 載入後的 dict；None → 現讀。

    Returns
    -------
    dict
        `{"windows": [每窗結果 + fund/window/start/end], "summary": aggregate(...),
        "skipped": [...]}`。`skipped` 記錄有預測但找不到淨值的窗口。
    """
    cfg = load_config() if cfg is None else cfg
    pred_by_window = pred_by_window or {}
    entries = list_label_entries(cfg) if windows is None else list(windows)

    per_window: list[dict] = []
    skipped: list[dict] = []
    for entry in entries:
        key = entry.path.stem
        if key not in pred_by_window:
            continue
        try:
            nav = load_window_nav(entry.fund, entry.start, entry.end, cfg)
        except FileNotFoundError as exc:  # 淨值被歸檔又沒有快取：略過，不硬失敗
            skipped.append({"window": key, "reason": str(exc)})
            continue

        gold_df = load_labels(entry.path)
        row = evaluate_window(nav.index, pred_by_window[key], gold_df, cfg)
        row["fund"] = entry.fund
        row["window"] = key
        row["start"] = str(entry.start)
        row["end"] = str(entry.end)
        per_window.append(row)

    return {
        "windows": per_window,
        "summary": aggregate(per_window),
        "skipped": skipped,
    }
