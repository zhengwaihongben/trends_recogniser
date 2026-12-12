#!/usr/bin/env python
"""產出 flip_flop 合併清單（唯讀，不改任何標注檔）。

`flip_flop` 是 `labeling.validate()` 的 warn：相鄰兩段同標籤。decoder 的契約
是「相鄰必不同」(`tests/test_decode.py` 有守)，所以這些同標籤的相鄰對在
訓練/eval 的 `segments_from_labels()` 會被合併、在 decode 出來的結果卻不會
──GT 宣告的段數與模型看到的段數不一致。

本腳本把每個「連續同標籤 >= 2 段」的 run 列出來，給出合併後的一段（rows、
起迄、交易日數、位移），以及要刪掉的分界列。只產清單。

用法：
    python scripts/gt_flipflop_plan.py                 # 全量
    python scripts/gt_flipflop_plan.py --limit 5       # 只看前 5 檔（除錯）
    python scripts/gt_flipflop_plan.py --out docs/x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402


def _span(nav: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> int:
    idx = nav.index
    lo = int(idx.searchsorted(a, side="left"))
    hi = int(idx.searchsorted(b, side="right"))
    return max(hi - lo, 0)


def plan_one(entry, cfg: dict, min_move: float, range_tol: float) -> dict | None:
    try:
        df = load_labels(entry.path)
        nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg)["nav"]
    except Exception as exc:  # noqa: BLE001
        return {"fund": entry.fund, "window": entry.path.name, "error": str(exc)}
    if nav is None or len(nav) < 2:
        return {"fund": entry.fund, "window": entry.path.name, "error": "無原始淨值"}

    n_days = len(nav)
    runs: list[dict] = []
    i = 0
    n = len(df)
    while i < n:
        label = str(df.at[i, "label"]).strip()
        j = i
        while j + 1 < n and str(df.at[j + 1, "label"]).strip() == label:
            j += 1
        if j > i:  # 連續同標籤 >= 2 段
            rows = list(range(i, j + 1))
            a = pd.Timestamp(df.at[i, "start_date"])
            b = pd.Timestamp(df.at[j, "end_date"])
            span = _span(nav, a, b)
            v0 = float(nav.asof(a))
            v1 = float(nav.asof(b))
            move = v1 / v0 - 1.0 if v0 else 0.0
            rec = {
                "label": label,
                "scale": str(df.at[i, "scale"]).strip(),
                "rows": [int(r) + 2 for r in rows],  # +2: CSV 表頭 + 從 1 起算，給人看的列號
                "start": str(a.date()),
                "end": str(b.date()),
                "days": int(span),
                "move": round(move, 6),
                "n_segments": len(rows),
                "delete_boundaries": [int(r) + 2 for r in rows[1:]],
            }
            # 合併後才可能觸發的規格問題，先標出來
            notes = []
            if span > 0.5 * n_days:
                notes.append("merge 後超過窗口一半（segment_long）")
            if label == "range" and abs(move) > range_tol:
                notes.append("range 且 |move|>5%（range_wide）")
            if notes:
                rec["notes"] = notes
            # 內部每個分界的位移：> min_move_log 代表這個「合併」可能抹掉一個真轉折
            moves = []
            for k in rows[1:]:
                ba = pd.Timestamp(df.at[k, "start_date"])
                bp = pd.Timestamp(df.at[k - 1, "end_date"])
                m = float(nav.asof(ba)) / float(nav.asof(bp)) - 1.0
                moves.append(round(m, 6))
            rec["interior_moves"] = moves
            rec["risk"] = "high" if any(abs(m) > min_move for m in moves) else "low"
            runs.append(rec)
        i = j + 1

    if not runs:
        return None
    return {
        "fund": entry.fund,
        "window": entry.path.name,
        "path": str(entry.path),
        "n_segments": n,
        "n_days": n_days,
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="docs/gt_flipflop_plan.json")
    args = ap.parse_args()

    cfg = D.load_config()
    min_move = float(D.cfg_get(cfg, "labeling", "min_move_log", default=0.02))
    range_tol = float(D.cfg_get(cfg, "labeling", "range_tol_log", default=0.05))
    entries = D.list_label_entries(cfg)
    if args.limit:
        entries = entries[: args.limit]

    files = []
    for e in entries:
        r = plan_one(e, cfg, min_move, range_tol)
        if r is not None:
            files.append(r)

    n_runs = sum(len(f.get("runs", [])) for f in files)
    n_del = sum(len(x.get("delete_boundaries", [])) for f in files for x in f.get("runs", []))
    by_label: dict[str, int] = {}
    for f in files:
        for run in f.get("runs") or []:
            by_label[run["label"]] = by_label.get(run["label"], 0) + 1

    files.sort(key=lambda f: (-len(f.get("runs") or []), f["fund"]))
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "labeling.validate() flip_flop / 相鄰同標籤 run",
        "totals": {
            "entries": len(entries),
            "files_with_flipflop": len(files),
            "runs": n_runs,
            "delete_boundaries": n_del,
            "by_label": by_label,
        },
        "files": files,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"檔案 {len(entries)}｜有 flip_flop 的檔 {len(files)}｜run 數 {n_runs}｜需刪分界 {n_del}")
    print(f"依標籤：{by_label}｜輸出 → {out}")
    print("\n前 15 個最該先看的檔（run 數 → 檔名）：")
    for f in files[:15]:
        first = f["runs"][0]
        print(
            f"  {len(f['runs']):>2} run  {f['fund']:<10} {f['window'][:-4]}"
            f"  首筆 row {first['rows'][0]}…{first['rows'][-1]} {first['label']}"
            f" {first['start']}~{first['end']} ({first['days']}d)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
