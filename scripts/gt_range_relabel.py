#!/usr/bin/env python
"""套用 range_wide 清單裡 A 類（段內無 >=2% 反向）的 relabel。

把 `range` 改成該段淨位移的方向（up / down）。B 類（有來回）不動。
relabel 後若與相鄰段同標籤，會合併成一段（維持「相鄰不同」契約）。

用法：
    python scripts/gt_range_relabel.py --dry-run
    python scripts/gt_range_relabel.py --apply
    python scripts/gt_range_relabel.py --restore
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
PLAN = ROOT / "docs" / "gt_range_wide_plan.json"
LOG = ROOT / "docs" / "gt_relabel_log.json"

COLS = ["fund", "start_date", "end_date", "label", "scale"]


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


def apply_file(entry: dict) -> dict:
    path = Path(entry["path"])
    header, rows = read_csv(path)
    idx = {c: header.index(c) for c in COLS}

    relabelled, skipped, merged = [], [], []
    items = sorted(entry["items"], key=lambda it: -(it["row"] - 2))
    for it in items:
        p = it["row"] - 2
        if rows[p][idx["label"]].strip() != "range":
            skipped.append({"row": it["row"], "why": "not range"})
            continue
        if it["target_label"] == "needs_merge":
            # 短於 min_len 的 range：併入前一段（沒有前一段就併入後一段）
            if p > 0 and rows[p - 1][idx["scale"]] == rows[p][idx["scale"]]:
                rows[p - 1][idx["end_date"]] = rows[p][idx["end_date"]]
                merged.append({"row": it["row"] + 1, "mode": "absorb_prev",
                               "into_row": it["row"] - 1})
                del rows[p]
            elif p + 1 < len(rows):
                rows[p + 1][idx["start_date"]] = rows[p][idx["start_date"]]
                merged.append({"row": it["row"] + 1, "mode": "absorb_next",
                               "into_row": it["row"] + 1})
                del rows[p]
            else:
                skipped.append({"row": it["row"], "why": "no neighbour"})
            continue
        rows[p][idx["label"]] = it["target_label"]
        relabelled.append({"row": it["row"], "to": it["target_label"],
                           "start": it["start"], "end": it["end"],
                           "days": it["days"], "move": it["move"]})

    # 合併相鄰同標籤（同 scale、日期相接）
    pos = len(rows) - 1
    while pos > 0:
        a, b = rows[pos - 1], rows[pos]
        if (a[idx["label"]] == b[idx["label"]]
                and a[idx["scale"]] == b[idx["scale"]]
                and a[idx["end_date"]] <= b[idx["start_date"]]):
            a[idx["end_date"]] = b[idx["end_date"]]
            merged.append({"row": pos + 2, "label": b[idx["label"]],
                           "dropped_start": b[idx["start_date"]],
                           "dropped_end": b[idx["end_date"]]})
            del rows[pos]
        pos -= 1

    bak = path.with_suffix(path.suffix + ".relabelbak")
    if not bak.exists():
        shutil.copy2(path, bak)
    write_csv(path, header, rows)
    return {"path": str(path), "relabelled": relabelled,
            "skipped": skipped, "merged": merged}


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
    targets = [f for f in plan["files"] if any(
        it["kind"] == "A_relabel" for it in f["items"])]

    if args.restore:
        n = 0
        for f in targets:
            bak = Path(f["path"]).with_suffix(Path(f["path"]).suffix + ".relabelbak")
            if bak.exists():
                shutil.copy2(bak, Path(f["path"]))
                n += 1
        print(f"已還原 {n} 檔（.relabelbak → 原檔）")
        return 0

    total_seg = total_skip = total_merge = 0
    log = []
    for f in targets:
        items = [it for it in f["items"] if it["kind"] == "A_relabel"]
        entry = {"path": f["path"], "items": items}
        if args.dry_run:
            n = len(items)
            todo = 0
            for it in items:
                pass
            log.append({"path": f["path"], "n": n, "written": False})
            total_seg += n
            need_merge = sum(1 for it in f["items"]
                             if it["kind"] == "A_relabel" and it["target_label"] == "needs_merge")
            total_skip += need_merge
            continue
        res = apply_file(entry)
        log.append({"path": res["path"], "relabelled": len(res["relabelled"]),
                    "merged": len(res["merged"]), "skipped": res["skipped"],
                    "written": True})
        total_seg += len(res["relabelled"])
        total_merge += len(res["merged"])
        total_skip += len(res["skipped"])
        if not res["relabelled"]:
            print(f"  ! {Path(f['path']).name}: 0 段")

    log_payload = {
        "plan": str(PLAN),
        "mode": "dry-run" if args.dry_run else "apply",
        "files": log,
        "totals": {"files": len(targets), "relabelled": total_seg,
                   "merged_neighbors": total_merge, "skipped": total_skip},
    }
    if not args.dry_run:
        LOG.write_text(json.dumps(log_payload, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    print(f"{'[dry-run] ' if args.dry_run else ''}A 類：{len(targets)} 檔、"
          f"{total_seg} 段 relabel、鄰段合併 {total_merge} 列、跳過 {total_skip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
