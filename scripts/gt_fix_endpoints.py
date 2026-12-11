#!/usr/bin/env python
"""修正端點方向矛盾：標 up 但淨跌（或 down 但淨漲）→ 依實際位移改標。

位移用 log(結束/起始) 與 `[labeling].range_tol_log` 比較（與 validate() 一致）：
- |move| > tol → 改成實際方向
- 否則 → range
之後合併相鄰同標籤（同 scale、日期相接）。
"""

from __future__ import annotations

import argparse
import csv
import io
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

LOG = ROOT / "docs" / "gt_fix_endpoints_log.json"
COLS = ["start_date", "end_date", "label", "scale"]


def read_csv(path: Path):
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    return [c.strip() for c in rows[0]], rows[1:]


def write_csv(path: Path, header, rows) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    w.writerows(rows)
    path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    cfg = D.load_config()
    tol = float(cfg.get("labeling", {}).get("range_tol_log", 0.05))
    changed_total = merged_total = 0
    log = []
    for e in D.list_label_entries(cfg):
        try:
            df = load_labels(e.path)
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        except Exception:  # noqa: BLE001
            continue
        header, rows = read_csv(e.path)
        idx = {c: header.index(c) for c in COLS}
        fixes = []
        for r in range(len(rows)):
            lab = rows[r][idx["label"]].strip()
            if lab not in ("up", "down"):
                continue
            a = pd.Timestamp(rows[r][idx["start_date"]])
            b = pd.Timestamp(rows[r][idx["end_date"]])
            v0, v1 = nav.get(a), nav.get(b)
            if v0 is None or v1 is None or pd.isna(v0) or pd.isna(v1):
                continue
            mv = float(np.log(float(v1) / float(v0)))
            new = lab
            if lab == "up" and mv <= 0:
                new = "down" if abs(mv) > tol else "range"
            elif lab == "down" and mv >= 0:
                new = "up" if abs(mv) > tol else "range"
            if new != lab:
                rows[r][idx["label"]] = new
                fixes.append({"row": r + 2, "from": lab, "to": new, "move": round(mv, 5)})
        merged = 0
        pos = len(rows) - 1
        while pos > 0:
            a, b = rows[pos - 1], rows[pos]
            if (a[idx["label"]] == b[idx["label"]]
                    and a[idx["scale"]] == b[idx["scale"]]
                    and a[idx["end_date"]] <= b[idx["start_date"]]):
                a[idx["end_date"]] = b[idx["end_date"]]
                del rows[pos]
                merged += 1
            pos -= 1
        if fixes or merged:
            changed_total += len(fixes)
            merged_total += merged
            log.append({"path": str(e.path), "fixes": fixes, "merged": merged})
            if args.apply:
                bak = e.path.with_suffix(e.path.suffix + ".endpointbak")
                if not bak.exists():
                    import shutil
                    shutil.copy2(e.path, bak)
                write_csv(e.path, header, rows)
    payload = {"mode": "apply" if args.apply else "dry-run",
               "files": log,
               "totals": {"files": len(log), "fixed": changed_total, "merged": merged_total}}
    if args.apply:
        LOG.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'[dry-run] ' if not args.apply else ''}方向修正 {changed_total} 段、合併 {merged_total} 列（{len(log)} 檔）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
