#!/usr/bin/env python
"""套用 range_wide 清單裡 A 類（段內無 >=min_move_log 反向）的 relabel。

把 `range` 改成該段淨位移的方向（up / down）。B 類（有來回）不動。
relabel 後若與相鄰段同標籤，會合併成一段（維持「相鄰不同」契約）。

寫檔走 `trendseg.fileio`：先 `backup_with_stamp()`（`<檔名>.<UTC stamp>.bak`），
再 `atomic_write_bytes()`；備份路徑與寫入後 size/mtime 記進
`docs/gt_relabel_log.json`。`--restore` 只認這份記錄（沒有記錄就拒絕，
不做目錄掃描）。

exit code：0 = 成功；1 = 有檔案讀寫失敗（錯誤印到 stderr）。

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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg.fileio import atomic_write_bytes, backup_with_stamp  # noqa: E402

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
    atomic_write_bytes(path, b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def file_sig(path: Path) -> dict | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def apply_file(entry: dict, dry: bool) -> dict:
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

    rec = {"path": str(path), "relabelled": relabelled,
           "skipped": skipped, "merged": merged, "written": False}
    if not dry:
        bak = backup_with_stamp(path)
        write_csv(path, header, rows)
        rec["backup"] = str(bak) if bak else None
        rec["after"] = file_sig(path)
        rec["written"] = True
    return rec


def restore(log_path: Path, force: bool) -> int:
    if not log_path.exists():
        print(
            f"拒絕還原：找不到套用記錄 {log_path}。"
            f"（只還原記錄過的備份，不做全目錄掃描）",
            file=sys.stderr,
        )
        return 2
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    recs = [f for f in payload.get("files", []) if f.get("backup")]
    if not recs:
        print("拒絕還原：套用記錄裡沒有任何備份路徑（沒有記錄就分不出哪個備份是哪一輪的）。",
              file=sys.stderr)
        return 2
    n = skipped = 0
    for rec in recs:
        target = Path(rec["path"])
        bak = Path(rec["backup"])
        if not bak.exists():
            print(f"  [skip] {target.name}: 備份不存在（{bak.name}）", file=sys.stderr)
            skipped += 1
            continue
        cur = file_sig(target)
        if cur is not None and rec.get("after") and cur != rec["after"] and not force:
            print(f"  [skip] {target.name}: 套用後又被改過（size/mtime 不符），"
                  f"要覆蓋請加 --force", file=sys.stderr)
            skipped += 1
            continue
        atomic_write_bytes(target, bak.read_bytes())
        n += 1
    print(f"已還原 {n} 檔（記錄中的 .bak → 原檔）" + (f"；跳過 {skipped}" if skipped else ""))
    return 0 if skipped == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="套用 range_wide A 類 relabel")
    ap.add_argument("--apply", action="store_true", help="真的寫檔（含帶戳備份）")
    ap.add_argument("--dry-run", action="store_true", help="只算變更，不寫檔")
    ap.add_argument("--restore", action="store_true", help="依套用記錄的備份還原")
    ap.add_argument("--plan", default=str(PLAN), help="range_wide 計畫路徑")
    ap.add_argument("--log", default=str(LOG), help="套用記錄路徑（還原只認這裡記的備份）")
    ap.add_argument("--force", action="store_true", help="還原時忽略 size/mtime 不符")
    args = ap.parse_args()
    if not (args.apply or args.dry_run or args.restore):
        ap.print_help()
        return 2

    if args.restore:
        return restore(Path(args.log), args.force)

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    targets = [f for f in plan["files"] if any(
        it["kind"] == "A_relabel" for it in f["items"])]

    total_seg = total_skip = total_merge = 0
    log = []
    errors: list[str] = []
    for f in targets:
        items = [it for it in f["items"] if it["kind"] == "A_relabel"]
        entry = {"path": f["path"], "items": items}
        if args.dry_run:
            need_merge = sum(1 for it in items if it["target_label"] == "needs_merge")
            log.append({"path": f["path"], "n": len(items),
                        "needs_merge": need_merge, "written": False})
            total_seg += len(items)
            total_skip += need_merge
            continue
        try:
            res = apply_file(entry, dry=False)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{Path(f['path']).name}: {exc}")
            continue
        log.append({"path": res["path"], "relabelled": len(res["relabelled"]),
                    "merged": len(res["merged"]), "skipped": res["skipped"],
                    "backup": res.get("backup"), "after": res.get("after"),
                    "written": res["written"]})
        total_seg += len(res["relabelled"])
        total_merge += len(res["merged"])
        total_skip += len(res["skipped"])
        if not res["relabelled"]:
            print(f"  ! {Path(f['path']).name}: 0 段")

    log_payload = {
        "plan": str(args.plan),
        "mode": "dry-run" if args.dry_run else "apply",
        "files": log,
        "errors": errors,
        "totals": {"files": len(targets), "relabelled": total_seg,
                   "merged_neighbors": total_merge, "skipped": total_skip},
    }
    if not args.dry_run:
        Path(args.log).write_text(json.dumps(log_payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    print(f"{'[dry-run] ' if args.dry_run else ''}A 類：{len(targets)} 檔、"
          f"{total_seg} 段 relabel、鄰段合併 {total_merge} 列、跳過 {total_skip}")
    if errors:
        for err in errors:
            print(f"  [error] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
