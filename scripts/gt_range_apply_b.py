#!/usr/bin/env python
"""套用 range_wide B 類清單。

1) 切完只剩 1 個 leg（段內回檔都 < min_len）→ 視為單調，relabel 成 up/down。
2) 有 >=2 個 leg → 依清單換成多段（start/end/label 取自 legs）。
最後把相鄰同標籤（同 scale、日期相接）合併，維持「相鄰不同」契約。

用法：
    python scripts/gt_range_apply_b.py --apply
    python scripts/gt_range_apply_b.py --apply --files-only
    python scripts/gt_range_apply_b.py --restore
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "gt_range_split_plan.json"
LOG = ROOT / "docs" / "gt_range_apply_b_log.json"

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ValueError(f"{path} 空檔")
    return [c.strip() for c in rows[0]], rows[1:]


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    w.writerows(rows)
    path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()
    if not (args.apply or args.dry_run or args.restore):
        ap.print_help()
        return 2

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if args.restore:
        n = 0
        for f in plan["files"]:
            p = Path(f["path"])
            bak = p.with_suffix(p.suffix + ".bapplybak")
            if bak.exists():
                shutil.copy2(bak, p)
                n += 1
        print(f"已還原 {n} 檔（.bapplybak → 原檔）")
        return 0

    n_relabel = n_split = n_new = n_merge = 0
    log = []
    for f in plan["files"]:
        path = Path(f["path"])
        header, rows = read_csv(path)
        idx = {c: header.index(c) for c in COLS}
        changes = []
        for it in sorted(f["items"], key=lambda x: -x["row"]):
            p = it["row"] - 2
            if rows[p][idx["label"]].strip() != "range":
                continue
            legs = it["legs"]
            if len(legs) < 2:
                mv = it["move"]
                rows[p][idx["label"]] = "up" if mv > 0 else "down"
                n_relabel += 1
                changes.append({"row": it["row"], "mode": "relabel",
                                "to": rows[p][idx["label"]]})
                continue
            base = list(rows[p])
            new_rows = []
            for leg in legs:
                r = list(base)
                r[idx["start_date"]] = leg["start"]
                r[idx["end_date"]] = leg["end"]
                r[idx["label"]] = leg["label"]
                new_rows.append(r)
            rows[p:p + 1] = new_rows
            n_split += 1
            n_new += len(new_rows) - 1
            changes.append({"row": it["row"], "mode": "split",
                            "legs": [lg["label"] for lg in legs]})
        if not changes:
            continue
        # 合併相鄰同標籤
        pos = len(rows) - 1
        while pos > 0:
            a, b = rows[pos - 1], rows[pos]
            if (a[idx["label"]] == b[idx["label"]]
                    and a[idx["scale"]] == b[idx["scale"]]
                    and a[idx["end_date"]] <= b[idx["start_date"]]):
                a[idx["end_date"]] = b[idx["end_date"]]
                del rows[pos]
                n_merge += 1
            pos -= 1
        log.append({"path": str(path), "changes": changes})
        if args.apply:
            bak = path.with_suffix(path.suffix + ".bapplybak")
            if not bak.exists():
                shutil.copy2(path, bak)
            write_csv(path, header, rows)

    payload = {
        "mode": "dry-run" if args.dry_run else "apply",
        "files": log,
        "totals": {"files": len(log), "relabelled_1leg": n_relabel,
                   "split": n_split, "new_rows": n_new, "merged_neighbors": n_merge},
    }
    if args.apply:
        LOG.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'[dry-run] ' if args.dry_run else ''}{len(log)} 檔：relabel {n_relabel} 段、"
          f"切段 {n_split} 段（新增 {n_new} 列）、鄰段合併 {n_merge} 列")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
