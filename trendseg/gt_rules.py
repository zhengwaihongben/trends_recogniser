"""GT 粒度規則：可執行的標註規格稽核（唯讀）。

規則（可由價格機械判定的部分，門檻一律取自 config.toml [labeling]/[scale]）：

R1 endpoint    up 段終點須高於起點、down 反之（error，validate() 已保證）。
R2 min_len     up/down 段至少 ``min_len``（5）交易日（error）。
R3 range_width range 段 |Δlog| <= ``range_tol_log``（0.05，validate() 是 warn）。
R4 reversal    任一段（up/down/range）內部不得有 >= ``reversal_tol_log``（0.05）
               的反向擺動（5% zigzag）；有就應切開。
R5 length_cap  任一段長度不得超過 ``max_segment_days``（180 交易日，規格建議）。
R6 flip_flop   相鄰同標籤應合併（validate() 是 warn）。

每個 finding 帶「建議修法」：R4 用 5% zigzag 轉折點切段、每片依淨位移
（>= ``min_move_log`` 2% → up / <= -2% → down / 其餘 range）重標、相鄰同標籤
合併；若任一片 up/down < min_len 或無法合法切出，標成需人工（auto=False）。
R3 建議改標 up/down（需符合 min_len）。R6 建議合併（合併後不得違反 R3）。

本模組只做計算，不寫任何標註檔；套用工具另行實作。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MAX_SEGMENT_DAYS = 180
DEFAULT_REVERSAL_TOL = 0.05

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]


def rules_from_config(cfg: dict) -> dict:
    def get(*keys, default):
        cur = cfg
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    return {
        "min_len": int(get("labeling", "min_len", default=5)),
        "range_tol": float(get("labeling", "range_tol_log", default=0.05)),
        "min_move": float(get("labeling", "min_move_log", default=0.02)),
        "reversal_tol": float(get("labeling", "reversal_tol_log", default=DEFAULT_REVERSAL_TOL)),
        "max_days": int(get("labeling", "max_segment_days", default=DEFAULT_MAX_SEGMENT_DAYS)),
        "flip_flop": True,
    }


def zigzag_turns(logp: np.ndarray, thr: float = 0.05) -> list[int]:
    """回傳反轉點位置（不含首尾、相對索引）。"""
    turns: list[int] = []
    n = len(logp)
    if n < 3:
        return turns
    direction, ext = 0, 0
    for k in range(1, n):
        if direction == 0:
            if logp[k] - logp[0] >= thr:
                direction, ext = 1, k
            elif logp[k] - logp[0] <= -thr:
                direction, ext = -1, k
        elif direction == 1:
            if logp[k] > logp[ext]:
                ext = k
            elif logp[ext] - logp[k] >= thr:
                turns.append(ext)
                direction, ext = -1, k
        else:
            if logp[k] < logp[ext]:
                ext = k
            elif logp[k] - logp[ext] >= thr:
                turns.append(ext)
                direction, ext = 1, k
    return turns


def _label_of(move: float, min_move: float) -> str:
    if move >= min_move:
        return "up"
    if move <= -min_move:
        return "down"
    return "range"


def split_segment(logp: np.ndarray, s: int, e: int, turns: list[int],
                  min_move: float, min_len: int) -> list[tuple[int, int, str]] | None:
    """依相對轉折點切段並重標；不合法（up/down < min_len 或無切點）回 None。"""
    cuts = sorted(set(t for t in turns if 0 < t < e - s))
    if not cuts:
        return None
    bounds = [0] + cuts + [e - s]
    pieces: list[list[int]] = []
    for k in range(len(bounds) - 1):
        s0 = bounds[k]
        e0 = bounds[k + 1]
        if k > 0:
            s0 += 1  # 轉折日歸前一段
        if e0 < s0:
            return None
        pieces.append([s + s0, s + e0])
    # 合併相鄰同標籤（合併後用整段淨位移重標，直到穩定）
    merged: list[list[int]] = []
    for p in pieces:
        merged.append(p)
        while len(merged) >= 2:
            prev, cur = merged[-2], merged[-1]
            lb0 = _label_of(float(logp[prev[1]] - logp[prev[0]]), min_move)
            lb1 = _label_of(float(logp[cur[1]] - logp[cur[0]]), min_move)
            if lb0 != lb1:
                break
            prev[1] = cur[1]
            merged.pop()
    out = []
    for s0, e0 in merged:
        lb = _label_of(float(logp[e0] - logp[s0]), min_move)
        if lb in ("up", "down") and e0 - s0 + 1 < min_len:
            return None
        out.append((s0, e0, lb))
    return out if len(out) >= 2 else None


def audit_window(fund: str, window: str, df: pd.DataFrame, nav: pd.DataFrame,
                 rules: dict) -> list[dict]:
    """回傳此窗口的規則違反清單；df 需為 load_labels() 的內容（main scale）。"""
    idx = nav.index
    logn = np.log(pd.to_numeric(nav["nav"], errors="coerce").to_numpy(dtype=float))
    findings: list[dict] = []
    rows = list(df.itertuples(index=False))
    pos = []
    for r in rows:
        s = int(idx.searchsorted(pd.Timestamp(r.start_date), side="left"))
        e = int(idx.searchsorted(pd.Timestamp(r.end_date), side="right")) - 1
        pos.append((s, e))

    min_len = rules["min_len"]
    range_tol = rules["range_tol"]
    min_move = rules["min_move"]
    rev_tol = rules["reversal_tol"]
    max_days = rules["max_days"]

    for i, r in enumerate(rows):
        s, e = pos[i]
        if s < 0 or e < s or e >= len(logn):
            continue
        lab = str(r.label)
        days = e - s + 1
        mv = float(logn[e] - logn[s])
        base = {
            "fund": fund, "window": window, "row": i + 1,
            "label": lab, "start": str(pd.Timestamp(r.start_date).date()),
            "end": str(pd.Timestamp(r.end_date).date()), "days": int(days),
            "source": str(getattr(r, "source", "") or ""),
        }
        rv = {"R1_endpoint": False, "R2_min_len": False, "R3_range_width": False,
              "R4_reversal": False, "R5_length_cap": False}
        if lab == "up" and mv <= 0 or lab == "down" and mv >= 0:
            rv["R1_endpoint"] = True
        if lab in ("up", "down") and days < min_len:
            rv["R2_min_len"] = True
        if lab == "range" and abs(mv) > range_tol:
            rv["R3_range_width"] = True
        if days > max_days:
            rv["R5_length_cap"] = True
        seg = logn[s : e + 1]
        turns = zigzag_turns(seg, rev_tol)
        if turns:
            rv["R4_reversal"] = True
        violated = [k for k, v in rv.items() if v]
        if not violated:
            continue
        fix = None
        auto = False
        reason = ""
        if rv["R4_reversal"]:
            pieces = split_segment(logn, s, e, turns, min_move, min_len)
            if pieces:
                fix = {"action": "split", "pieces": [
                    {"start": str(idx[a].date()), "end": str(idx[b].date()),
                     "label": lb, "days": int(b - a + 1),
                     "move_pct": round(float(logn[b] - logn[a]) * 100.0, 2)}
                    for a, b, lb in pieces]}
                auto = True
            else:
                reason = "5% 回轉切出的 up/down 段不足 min_len，需人工"
        elif rv["R3_range_width"]:
            new_lb = "up" if mv > 0 else "down"
            if days >= min_len:
                fix = {"action": "relabel", "to": new_lb}
                auto = True
            else:
                reason = f"段長 {days} 日 < min_len，改 {new_lb} 會 too_short"
        elif rv["R5_length_cap"]:
            reason = "段內無 5% 轉折可切，需人工定切點"
        findings.append({
            **base,
            "move_pct": round(mv * 100.0, 2),
            "turns": len(turns),
            "rules": violated,
            "auto": auto,
            "fix": fix,
            "reason": reason,
        })

    # R6 flip_flop：相鄰同標籤
    if rules.get("flip_flop", True):
        for i in range(1, len(rows)):
            a, b = rows[i - 1], rows[i]
            if str(a.label) != str(b.label):
                continue
            if str(a.scale) != str(b.scale):
                continue
            s0, e0 = pos[i - 1]
            s1, e1 = pos[i]
            if s0 < 0 or e1 >= len(logn) or e1 < s1:
                continue
            merged_move = float(logn[e1] - logn[s0])
            lab = str(a.label)
            ok = True
            if lab == "range" and abs(merged_move) > range_tol:
                ok = False
            if lab == "up" and merged_move <= 0 or lab == "down" and merged_move >= 0:
                ok = False
            findings.append({
                "fund": fund, "window": window, "row": i + 1,
                "label": lab, "start": str(pd.Timestamp(a.start_date).date()),
                "end": str(pd.Timestamp(b.end_date).date()),
                "source": str(getattr(a, "source", "") or ""),
                "days": int(e1 - s0 + 1),
                "move_pct": round(merged_move * 100.0, 2),
                "turns": 0,
                "rules": ["R6_flip_flop"],
                "auto": ok,
                "fix": {"action": "merge", "rows": [i, i + 1]} if ok else None,
                "reason": "" if ok else "合併後違反 range 寬度或方向規則，需人工",
                "merge_row": i + 1,
            })
    return findings


def summarize(findings: list[dict]) -> dict:
    rules = ("R1_endpoint", "R2_min_len", "R3_range_width", "R4_reversal",
             "R5_length_cap", "R6_flip_flop")
    counts = {k: 0 for k in rules}
    auto = {k: 0 for k in rules}
    for f in findings:
        for r in f["rules"]:
            counts[r] = counts.get(r, 0) + 1
            if f.get("auto"):
                auto[r] = auto.get(r, 0) + 1
    return {
        "findings": len(findings),
        "auto_fixable": sum(1 for f in findings if f.get("auto")),
        "needs_human": sum(1 for f in findings if not f.get("auto")),
        "by_rule": counts,
        "auto_by_rule": auto,
    }
