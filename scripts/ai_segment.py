#!/usr/bin/env python
"""AI 盲標（規則型）：對 GT 上限抽樣的同一批窗口切段，輸出到獨立目錄供對照。

重要定位：這不是「人類天花板」。它是一支**固定的演算法**（directional-change，
DC）套用文件寫的規則，量的是「GT 是否符合文字規則」；跟人類直覺標注比，它更機械、
邊界更鋸齒。三方對照（你 vs GT / AI vs GT / 你 vs AI）才是有意義的讀法。

演算法：
1. 取 log(NAV)，用 DC(θ=5%) 找轉折點：上漲腿中，從高點回撤 ≥θ 即確認轉折在
   高點；下跌腿中，從低點反彈 ≥θ 即確認轉折在低點。θ=0.05 與 range 判定
   （|Δlog| ≤ 0.05）一致，參數是先驗、沒有對 GT 調過。
2. 相鄰同向腿合併；|Δlog| ≤ 0.05 的腿標 range。
3. 段長 < 5 個交易日併入相鄰段（合併後淨變化小的一側優先）。
4. 端點對齊：第一段起點=窗口第 0 天、最後一段終點=最後一天。

用法：
    python scripts/ai_segment.py            # 只標 data/gt_ceiling/labels 裡已完成的窗
    python scripts/ai_segment.py --all      # 30 窗全標
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trendseg import dataio  # noqa: E402

CEILING_DIR = ROOT / "data" / "gt_ceiling"
INBOX_DIR = CEILING_DIR / "inbox"
USER_LABELS = CEILING_DIR / "labels"
AI_LABELS = CEILING_DIR / "ai_labels"
MANIFEST = CEILING_DIR / "manifest.json"

THETA = 0.05
MIN_LEN = 5
RANGE_EPS = 0.05


def dc_turning_points(logp: np.ndarray, theta: float) -> list[int]:
    """DC 轉折點（回傳 index 清單，不含 0 與最後一天）。"""
    n = len(logp)
    if n < 2:
        return []
    turns: list[int] = []
    direction = 0
    anchor = 0
    last_ext = 0
    for i in range(1, n):
        if direction >= 0:
            if logp[i] >= logp[last_ext]:
                last_ext = i
                direction = 1
            elif logp[last_ext] - logp[i] >= theta and last_ext > anchor:
                turns.append(last_ext)
                anchor = last_ext
                last_ext = i
                direction = -1
        if direction < 0:
            if logp[i] <= logp[last_ext]:
                last_ext = i
                direction = -1
            elif logp[i] - logp[last_ext] >= theta and last_ext > anchor:
                turns.append(last_ext)
                anchor = last_ext
                last_ext = i
                direction = 1
    return [t for t in turns if 0 < t < n - 1]


def _merge_same_label(segs: list[list], n: int) -> list[list]:
    out: list[list] = []
    for s, e, lab in segs:
        if out and out[-1][2] == lab:
            out[-1][1] = e
        else:
            out.append([s, e, lab])
    return out


def _enforce_min_len(segs: list[list], logp: np.ndarray, min_len: int) -> list[list]:
    segs = [list(s) for s in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (s, e, lab) in enumerate(segs):
            if e - s + 1 >= min_len:
                continue
            cand = []
            if i > 0:
                prev = segs[i - 1]
                cand.append((abs(logp[e] - logp[prev[0]]), i - 1))
            if i + 1 < len(segs):
                nxt = segs[i + 1]
                cand.append((abs(logp[nxt[1]] - logp[s]), i + 1))
            if not cand:
                break
            _delta, j = min(cand)
            if j == i - 1:
                segs[i - 1][1] = e
            else:
                segs[i + 1][0] = s
            segs.pop(i)
            changed = True
            break
    return _merge_same_label(segs, len(logp))


def label_window(nav: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    idx = pd.DatetimeIndex(pd.to_datetime(nav.index))
    logp = np.log(nav["nav"].to_numpy(dtype=float))
    n = len(logp)
    turns = [0] + dc_turning_points(logp, THETA) + [n - 1]
    raw: list[list] = []
    for a, b in zip(turns[:-1], turns[1:]):
        d = logp[b] - logp[a]
        lab = "up" if d > RANGE_EPS else ("down" if d < -RANGE_EPS else "range")
        raw.append([a, b, lab])
    segs = _enforce_min_len(raw, logp, MIN_LEN)
    return [(idx[s], idx[e], lab) for s, e, lab in segs]


def write_labels(path: Path, fund: str, segs, note: str) -> None:
    rows = [
        {
            "fund": fund,
            "start_date": s.strftime("%Y-%m-%d"),
            "end_date": e.strftime("%Y-%m-%d"),
            "label": lab,
            "scale": "main",
            "source": "model",
            "note": note,
        }
        for s, e, lab in segs
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=["fund", "start_date", "end_date", "label", "scale", "source", "note"],
    ).to_csv(path, index=False, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AI 盲標（DC 5%）→ data/gt_ceiling/ai_labels")
    ap.add_argument("--all", action="store_true", help="30 窗全標（預設只標使用者已完成的那批）")
    args = ap.parse_args(argv)

    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    done = 0
    for w in data["windows"]:
        blind = ROOT / w["blind_nav_file"]
        name = blind.name
        if not args.all and not (USER_LABELS / name).exists():
            continue
        df = pd.read_csv(blind, encoding="utf-8-sig", parse_dates=["Date"]).set_index("Date")
        segs = label_window(df)
        write_labels(AI_LABELS / name, w["fund"], segs, "ai-dc5")
        done += 1
        print(f"[ai] {w['asset']:<5} {w['fund']:<10} {name}  {len(segs)} 段")
    print(f"完成 {done} 窗 → {AI_LABELS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
