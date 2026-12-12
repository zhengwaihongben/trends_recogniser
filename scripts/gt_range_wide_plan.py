#!/usr/bin/env python
"""產出 range_wide 處理清單（唯讀，不改標注檔）。

`range_wide` = 標 `range` 但段內淨位移超過 `[labeling].range_tol_log`（0.05）。
規格上 range 是震盪，位移 >5% 就該是 up / down；但如果段內有 >`min_move_log`
的來回，單純改方向會把一段震盪誤標成單向，所以本腳本分兩類：

  A 單調（段內沒有反向 >=min_move_log 的回檔）→ 可直接 relabel 成 up/down
  B 有來回（段內至少一次 >=min_move_log 反向）→ 建議切段，列出手動處理

門檻一律讀 `[labeling].min_move_log`（不再硬編碼 2%）；`range_tol_log` 只用在
「range 多寬才算 range_wide」這個警告。

用法：
    python scripts/gt_range_wide_plan.py
    python scripts/gt_range_wide_plan.py --out docs/x.json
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


def reversals(logv: np.ndarray, min_move: float, min_days: int) -> list[tuple[int, int, float]]:
    """回傳段內「反向 >= min_move 且持續 >= min_days」的 (i, j, move)。"""
    out = []
    n = len(logv)
    if n < 2:
        return out
    i = 0
    while i < n - 1:
        # 從 i 往後找方向確立點
        j = i + 1
        while j < n and abs(logv[j] - logv[i]) < min_move:
            j += 1
        if j >= n:
            break
        sgn = 1 if logv[j] > logv[i] else -1
        peak = j
        k = j
        while k < n:
            if abs(logv[k] - logv[peak]) >= min_move:
                # 反向且持續 >= min_days
                if (logv[k] - logv[peak]) * sgn < 0 and k - peak >= min_days:
                    out.append((peak, k, float(logv[k] - logv[peak])))
                    i = peak
                    break
            if (logv[k] - logv[peak]) * sgn > 0:
                peak = k
            k += 1
        else:
            break
        i = peak if i == peak else peak
        if peak >= n - 1:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/gt_range_wide_plan.json")
    args = ap.parse_args()

    cfg = D.load_config()
    tol = float(D.cfg_get(cfg, "labeling", "range_tol_log", default=0.05))
    min_move = float(D.cfg_get(cfg, "labeling", "min_move_log", default=0.02))
    min_len = int(D.cfg_get(cfg, "labeling", "min_len", default=5))

    entries = D.list_label_entries(cfg)
    files, n_a, n_b = [], 0, 0
    for e in entries:
        try:
            df = load_labels(e.path)
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        except Exception:  # noqa: BLE001
            continue
        idx = nav.index
        items = []
        for r in range(len(df)):
            if str(df.at[r, "label"]).strip() != "range":
                continue
            a = pd.Timestamp(df.at[r, "start_date"])
            b = pd.Timestamp(df.at[r, "end_date"])
            v0, v1 = float(nav.asof(a)), float(nav.asof(b))
            if not v0:
                continue
            mv = float(np.log(v1 / v0))  # 與 validate() 一致：用對數位移；方向/來回門檻用 min_move_log
            if abs(mv) <= tol:
                continue
            lo = int(idx.searchsorted(a, side="left"))
            hi = int(idx.searchsorted(b, side="right"))
            seg = np.log(np.maximum(nav.to_numpy(dtype=float)[lo:hi], 1e-9))
            rv = reversals(seg, min_move, 5)
            days = hi - lo
            kind = "A_relabel" if not rv else "B_split"
            if kind == "A_relabel":
                n_a += 1
            else:
                n_b += 1
            items.append({
                "row": r + 2,
                "start": str(a.date()),
                "end": str(b.date()),
                "days": int(days),
                "move": round(mv, 6),
                "target_label": ("up" if mv > 0 else "down") if days >= min_len else "needs_merge",
                "kind": kind,
                "reversals": len(rv),
                "reversal_moves": [round(x[2], 4) for x in rv],
            })
        if items:
            files.append({
                "fund": e.fund,
                "window": e.path.name,
                "path": str(e.path),
                "items": items,
            })

    files.sort(key=lambda f: (-len(f["items"]), f["fund"]))
    payload = {
        "source": "range_wide / range_tol_log",
        "totals": {
            "files": len(files),
            "segments": n_a + n_b,
            "A_relabel": n_a,
            "B_split": n_b,
        },
        "files": files,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"區間 {len(files)} 檔｜range_wide 段 {n_a + n_b}：可直接 relabel {n_a}、需切段 {n_b}")
    print(f"輸出 → {out}")
    print("\n位移最大的 12 段：")
    allitems = [(f["fund"], f["window"], it) for f in files for it in f["items"]]
    for fund, win, it in sorted(allitems, key=lambda x: -abs(x[2]["move"]))[:12]:
        print(f"  {fund:<10} {win[:-4]:<26} row {it['row']:>3} {it['days']:>3}d "
              f"move={it['move']*100:+6.1f}% {it['kind']}({it['reversals']} rev)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
