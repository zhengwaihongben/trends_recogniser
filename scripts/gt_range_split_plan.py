#!/usr/bin/env python
"""產出 range_wide B 類（段內有 >=2% 來回）的切段建議（唯讀）。

對每個 B 段，用 2% zigzag 找出轉折點，切成交替的 leg，每個 leg 依淨位移
標 up / down / range（|move| < pivot_min_move → range）。短於 min_len 的 leg
會併入相鄰 leg（優先併入前一個），避免製造 too_short。

輸出 docs/gt_range_split_plan.json，供人工逐段過目後再套用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

PLAN = ROOT / "docs" / "gt_range_wide_plan.json"


def zigzag(logv: np.ndarray, thr: float) -> list[int]:
    """回傳轉折點索引（不含頭尾）。"""
    turns: list[int] = []
    n = len(logv)
    if n < 3:
        return turns
    i = 0
    direction = 0
    ext = 0
    for k in range(1, n):
        if direction == 0:
            if logv[k] - logv[i] >= thr:
                direction, ext = 1, k
            elif logv[k] - logv[i] <= -thr:
                direction, ext = -1, k
        elif direction == 1:
            if logv[k] > logv[ext]:
                ext = k
            elif logv[ext] - logv[k] >= thr:
                turns.append(ext)
                direction, ext = -1, k
        else:
            if logv[k] < logv[ext]:
                ext = k
            elif logv[k] - logv[ext] >= thr:
                turns.append(ext)
                direction, ext = 1, k
    return turns


def leg_label(move: float, thr: float, days: int, min_len: int) -> str:
    if days < min_len:
        return "short"
    if move >= thr:
        return "up"
    if move <= -thr:
        return "down"
    return "range"


def build_legs(nav: np.ndarray, idx: pd.DatetimeIndex, a, b, thr: float,
               min_len: int) -> list[dict]:
    lo = int(idx.searchsorted(a, side="left"))
    hi = int(idx.searchsorted(b, side="right"))
    seg = np.log(np.maximum(nav[lo:hi], 1e-9))
    cuts = [0] + zigzag(seg, thr) + [len(seg) - 1]
    cuts = sorted(set(cuts))
    legs = []
    for k in range(len(cuts) - 1):
        p, q = cuts[k], cuts[k + 1]
        if k > 0:
            p += 1  # 轉折日只歸前一段，避免日期重疊
        if q <= p:
            # 轉折日已無空間：把這一天併回前一段
            if legs:
                legs[-1]["i1"] = q
                days = legs[-1]["i1"] - legs[-1]["i0"]
                mv = float(np.exp(seg[legs[-1]["i1"]] - seg[legs[-1]["i0"]]) - 1.0)
                legs[-1].update(days=int(days), move=round(mv, 6),
                                label=leg_label(mv, thr, days, min_len))
            continue
        days = q - p
        mv = float(np.exp(seg[q] - seg[p]) - 1.0)
        legs.append({
            "i0": p, "i1": q, "days": int(days), "move": round(mv, 6),
            "label": leg_label(mv, thr, days, min_len),
        })
    # 短 leg 併入前一個（沒有前一個就併入後一個）
    changed = True
    while changed and len(legs) > 1:
        changed = False
        for k, leg in enumerate(legs):
            if leg["label"] != "short":
                continue
            tgt = k - 1 if k > 0 else k + 1
            if tgt < 0 or tgt >= len(legs):
                break
            last, first = (tgt, k) if tgt < k else (k, tgt)
            p, q = legs[last]["i0"], legs[first]["i1"]
            days = q - p
            mv = float(np.exp(seg[q] - seg[p]) - 1.0)
            legs[last:first + 1] = [{
                "i0": p, "i1": q, "days": int(days), "move": round(mv, 6),
                "label": leg_label(mv, thr, days, min_len),
            }]
            changed = True
            break
    # 合併相鄰同標籤（短段併入後可能出現）
    coalesced = True
    while coalesced and len(legs) > 1:
        coalesced = False
        for k in range(len(legs) - 1):
            if legs[k]["label"] == legs[k + 1]["label"]:
                p, q = legs[k]["i0"], legs[k + 1]["i1"]
                days = q - p
                mv = float(np.exp(seg[q] - seg[p]) - 1.0)
                legs[k:k + 2] = [{
                    "i0": p, "i1": q, "days": int(days), "move": round(mv, 6),
                    "label": leg_label(mv, thr, days, min_len),
                }]
                coalesced = True
                break

    for leg in legs:
        leg["start"] = str(idx[lo + leg["i0"]].date())
        leg["end"] = str(idx[lo + leg["i1"]].date())
    return [leg for leg in legs if leg["i1"] > leg["i0"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/gt_range_split_plan.json")
    args = ap.parse_args()
    cfg = D.load_config()
    lcfg = cfg.get("labeling", {})
    thr = float(lcfg.get("pivot_min_move", 0.02))
    min_len = int(lcfg.get("min_len", 5))
    entries = {e.path.name: e for e in D.list_label_entries(cfg)}
    plan = json.loads(PLAN.read_text(encoding="utf-8"))

    out_files, n_seg, n_legs = [], 0, 0
    for f in plan["files"]:
        items = [it for it in f["items"] if it["kind"] == "B_split"]
        if not items:
            continue
        e = entries[f["window"]]
        df = load_labels(e.path)
        nav = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        idx = nav.index
        navarr = nav.to_numpy(dtype=float)
        keep = []
        for it in items:
            a = pd.Timestamp(it["start"])
            b = pd.Timestamp(it["end"])
            legs = build_legs(navarr, idx, a, b, thr, min_len)
            legs = [leg for leg in legs if leg["label"] != "short"]
            if legs:
                legs[0]["start"] = it["start"]   # 對齊原段起訖，避免 gap/incomplete
                legs[-1]["end"] = it["end"]
            if len(legs) < 2:
                legs = [{"start": it["start"], "end": it["end"], "days": it["days"],
                         "move": it["move"],
                         "label": "up" if it["move"] > 0 else "down"}]
            keep.append({"row": it["row"], "start": it["start"], "end": it["end"],
                         "move": it["move"], "legs": legs})
            n_legs += len(legs)
        n_seg += len(keep)
        out_files.append({"fund": f["fund"], "window": f["window"],
                          "path": f["path"], "items": keep})

    payload = {
        "source": "range_wide B_split → zigzag 2% 切段建議（未套用）",
        "totals": {"files": len(out_files), "segments": n_seg, "legs": n_legs},
        "files": out_files,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"B 類 {n_seg} 段（{len(out_files)} 檔）→ 建議切成 {n_legs} 段")
    print(f"輸出 → {out}")
    by_legs: dict[int, int] = {}
    for f in out_files:
        for it in f["items"]:
            by_legs[len(it["legs"])] = by_legs.get(len(it["legs"]), 0) + 1
    print("切段數分布（原段 → 幾段）：", dict(sorted(by_legs.items())))
    biggest = sorted(((f["fund"], it) for f in out_files for it in f["items"]),
                     key=lambda x: -abs(x[1]["move"]))[:8]
    for fund, it in biggest:
        labs = " / ".join(l["label"] for l in it["legs"])
        print(f"  {fund:<9} row {it['row']:>3} {it['move']*100:+6.1f}% → {labs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
