#!/usr/bin/env python
"""套用 range_wide B 類清單。

1) 切完只剩 1 個 leg（段內回檔都 < min_len）→ 視為單調，relabel 成 up/down。
2) 有 >=2 個 leg → 依清單換成多段（start/end/label 取自 legs）。
最後把相鄰同標籤（同 scale、日期相接）合併，維持「相鄰不同」契約。

寫檔走 `trendseg.fileio`：先 `backup_with_stamp()`（`<檔名>.<UTC stamp>.bak`），
再 `atomic_write_bytes()`；備份路徑與寫入後 size/mtime 記進
`docs/gt_range_apply_b_log.json`。`--restore` 只認這份記錄（沒有記錄就拒絕，
不做目錄掃描）。

exit code：0 = 成功；1 = 有檔案讀寫失敗（錯誤印到 stderr）。

用法：
    python scripts/gt_range_apply_b.py --apply
    python scripts/gt_range_apply_b.py --apply --files-only
    python scripts/gt_range_apply_b.py --dry-run
    python scripts/gt_range_apply_b.py --restore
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
    atomic_write_bytes(path, b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def file_sig(path: Path) -> dict | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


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
    ap = argparse.ArgumentParser(description="套用 range_wide B 類（切段）清單")
    ap.add_argument("--apply", action="store_true", help="真的寫檔（含帶戳備份）")
    ap.add_argument("--dry-run", action="store_true", help="只算變更，不寫檔")
    ap.add_argument("--restore", action="store_true", help="依套用記錄的備份還原")
    ap.add_argument("--plan", default=str(PLAN), help="切段計畫路徑（預設 docs/gt_range_split_plan.json）")
    ap.add_argument("--log", default=str(LOG), help="套用記錄路徑（還原只認這裡記的備份）")
    ap.add_argument("--force", action="store_true", help="還原時忽略 size/mtime 不符")
    ap.add_argument("--files-only", action="store_true", help="（相容保留；目前無作用）")
    args = ap.parse_args()
    if not (args.apply or args.dry_run or args.restore):
        ap.print_help()
        return 2

    if args.restore:
        return restore(Path(args.log), args.force)

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))

    n_relabel = n_split = n_new = n_merge = 0
    log = []
    errors: list[str] = []
    for f in plan["files"]:
        path = Path(f["path"])
        try:
            header, rows = read_csv(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: 讀取失敗 {exc}")
            continue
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
        rec = {"path": str(path), "changes": changes}
        if args.apply:
            try:
                bak = backup_with_stamp(path)
                write_csv(path, header, rows)
            except OSError as exc:
                errors.append(f"{path.name}: 寫檔失敗（原檔未變動）{exc}")
                continue
            rec["backup"] = str(bak) if bak else None
            rec["after"] = file_sig(path)
        log.append(rec)

    payload = {
        "mode": "dry-run" if args.dry_run else "apply",
        "plan": str(args.plan),
        "files": log,
        "errors": errors,
        "totals": {"files": len(log), "relabelled_1leg": n_relabel,
                   "split": n_split, "new_rows": n_new, "merged_neighbors": n_merge},
    }
    if args.apply:
        Path(args.log).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    print(f"{'[dry-run] ' if args.dry_run else ''}{len(log)} 檔：relabel {n_relabel} 段、"
          f"切段 {n_split} 段（新增 {n_new} 列）、鄰段合併 {n_merge} 列")
    if errors:
        for err in errors:
            print(f"  [error] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
