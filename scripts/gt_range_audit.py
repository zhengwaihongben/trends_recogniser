# -*- coding: utf-8 -*-
"""GT range 段規則化稽核（唯讀，不改任何標注檔）。

規則候選：range 的定義應以**段內擺幅**為準，而不是只看首尾淨變。段內若出現
>=5% 的回撤/反彈，就代表有一次真轉折，該段應切開。

輸出：
  * 每段：內部最大擺幅、建議切點（5% zigzag 的反轉日）、切完的估計段數與標籤、
    無法自動處理的原因（B 類）。
  * 總結：多少段/多少檔會被改、估計新增多少段、其中多少碎片 < min_len。

用法::

    python scripts/gt_range_audit.py                    # 印摘要
    python scripts/gt_range_audit.py --out docs/gt_range_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

THRESH = 0.05  # 5% 回轉門檻（與 [label].range_threshold 一致）


def zigzag_turns(logp: np.ndarray, thresh: float = THRESH) -> list[int]:
    """回傳反轉點位置（不含首尾），用 5% 回撤/反彈切 zigzag。"""
    if len(logp) < 2:
        return []
    turns: list[int] = []
    direction = 0  # 1=上升腿, -1=下降腿
    extreme = 0
    for i in range(1, len(logp)):
        if direction >= 0 and logp[i] > logp[extreme]:
            if direction == 0:
                direction = 1
            extreme = i
        if direction <= 0 and logp[i] < logp[extreme]:
            if direction == 0:
                direction = -1
            extreme = i
        if direction == 1 and logp[i] <= logp[extreme] - thresh:
            turns.append(extreme)
            direction = -1
            extreme = i
        elif direction == -1 and logp[i] >= logp[extreme] + thresh:
            turns.append(extreme)
            direction = 1
            extreme = i
    return turns


def audit_segment(nav: pd.DataFrame, logn: np.ndarray, start, end) -> dict:
    pos = np.flatnonzero((nav.index >= start) & (nav.index <= end))
    if len(pos) < 2:
        return {"days": int(len(pos)), "amp": None, "turns": [], "pieces": []}
    seg = logn[pos[0] : pos[-1] + 1]
    amp = float(np.expm1(seg.max() - seg.min()))
    turns = zigzag_turns(seg)
    bounds = [0] + turns + [len(seg) - 1]
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        d = float(seg[b] - seg[a])
        pieces.append(
            {
                "start": str(nav.index[pos[a]].date()),
                "end": str(nav.index[pos[b]].date()),
                "days": int(b - a + 1),
                "net": round(float(np.expm1(d)), 4),
                "label": "up" if d > 0 else ("down" if d < 0 else "range"),
            }
        )
    return {
        "days": int(len(pos)),
        "amp": round(amp, 4),
        "turns": [str(nav.index[pos[t]].date()) for t in turns],
        "pieces": pieces,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "gt_range_audit.json"))
    ap.add_argument("--min-len", type=int, default=5)
    args = ap.parse_args()

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    rows = []
    n_range = 0
    n_hit = 0
    files = set()
    for e in entries:
        try:
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except FileNotFoundError:
            continue
        logn = np.log(nav["nav"].to_numpy(dtype=float))
        gold = load_labels(e.path)
        for _f, start, end, label, _s, _src, _n in gold.itertuples(index=False):
            if label != "range":
                continue
            n_range += 1
            info = audit_segment(nav, logn, start, end)
            if info["amp"] is None or info["amp"] <= THRESH:
                continue
            n_hit += 1
            files.add(e.fund)
            short = [p for p in info["pieces"] if p["days"] < args.min_len]
            rows.append(
                {
                    "fund": e.fund,
                    "window": f"{e.start}~{e.end}",
                    "start": str(pd.Timestamp(start).date()),
                    "end": str(pd.Timestamp(end).date()),
                    "days": info["days"],
                    "amp": info["amp"],
                    "n_turns": len(info["turns"]),
                    "turns": info["turns"],
                    "n_pieces": len(info["pieces"]),
                    "pieces": info["pieces"],
                    "short_pieces": [p["start"] for p in short],
                    "class": "B" if short else "A",
                }
            )

    rows.sort(key=lambda r: -(r["amp"] or 0))
    total_new = sum(r["n_pieces"] - 1 for r in rows)
    summary = {
        "rule": f"range 段內部擺幅 > {THRESH:.0%} 即應切開（5% zigzag）",
        "range_segments": n_range,
        "violating_segments": n_hit,
        "share": round(n_hit / n_range, 3) if n_range else None,
        "files_affected": len(files),
        "class_A": sum(1 for r in rows if r["class"] == "A"),
        "class_B": sum(1 for r in rows if r["class"] == "B"),
        "segments_added_if_applied": total_new,
        "new_total_segments": n_range + total_new,
        "top": rows[:15],
        "all": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "all"}, ensure_ascii=False, indent=1))
    out = Path(args.out)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
