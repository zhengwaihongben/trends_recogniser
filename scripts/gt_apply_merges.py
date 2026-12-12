#!/usr/bin/env python
"""把 flip_flop 清單中 risk=low 的 run 合併（預設 dry-run）。

只處理 `docs/gt_flipflop_plan.json` 裡 `risk == "low"`（run 內每個分界的
位移都 <= `[labeling].min_move_log`）的 run：
  - 保留 run 第一列，end_date 改成 run 最後一列的 end_date
  - 刪掉 run 其餘列（= 刪掉內部分界）
  - 不動任何端點日期、不動別的分界 → 不影響 recall

寫檔一律走 `trendseg.fileio`：先 `backup_with_stamp()` 產生
`<檔名>.<UTC stamp>.bak`（累積、保留最近 10 份），再 `atomic_write_bytes()`
（同目錄暫存 → fsync → os.replace），中斷時原檔仍是最後一次成功寫入的內容。
每檔的備份路徑與寫入後的 size/mtime 都記進 `docs/gt_apply_log.json`；
`--restore` 只認這份記錄，檔案在套用後又改過就拒絕覆蓋（`--force` 才蓋）。

用法：
    python scripts/gt_apply_merges.py                    # dry-run，只印計畫
    python scripts/gt_apply_merges.py --apply            # 真的寫檔（含帶戳備份）
    python scripts/gt_apply_merges.py --restore          # 依 docs/gt_apply_log.json 還原
    python scripts/gt_apply_merges.py --restore --force  # 還原時忽略 mtime/size 不符
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg.fileio import atomic_write_bytes, backup_with_stamp  # noqa: E402

PLAN = ROOT / "docs" / "gt_flipflop_plan.json"
LOG = ROOT / "docs" / "gt_apply_log.json"

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ValueError(f"{path} 空檔")
    header = [c.strip() for c in rows[0]]
    return header, rows[1:]


def csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    w.writerows(rows)
    return b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    atomic_write_bytes(path, csv_bytes(header, rows))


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
    dropped: list[dict] = []
    merged: list[dict] = []

    # 由後往前處理，避免列號位移
    runs = sorted(entry["runs"], key=lambda r: -r["rows"][0])
    for run in runs:
        pos = [r - 2 for r in run["rows"]]  # CSV 行號 → data 索引
        if pos != list(range(pos[0], pos[-1] + 1)):
            raise ValueError(f"{path.name}: run 列號不連續 {pos}")
        labels = {rows[p][idx["label"]].strip() for p in pos}
        scales = {rows[p][idx["scale"]].strip() for p in pos}
        if len(labels) != 1 or len(scales) != 1:
            raise ValueError(f"{path.name}: run 內 label/scale 不一致 row {pos[0] + 2}")
        first = pos[0]
        old_end = rows[first][idx["end_date"]]
        new_end = rows[pos[-1]][idx["end_date"]]
        rows[first][idx["end_date"]] = new_end
        for p in pos[1:]:
            dropped.append(
                {
                    "row": p + 2,
                    "label": rows[p][idx["label"]],
                    "start": rows[p][idx["start_date"]],
                    "end": rows[p][idx["end_date"]],
                    "source": rows[p][idx["source"]],
                    "note": rows[p][idx["note"]],
                }
            )
        for p in reversed(pos[1:]):
            del rows[p]
        merged.append(
            {
                "row": first + 2,
                "label": run["label"],
                "start": rows[first][idx["start_date"]],
                "old_end": old_end,
                "new_end": new_end,
            }
        )

    rec = {"path": str(path), "merged": merged, "dropped": dropped, "written": False}
    if not dry:
        bak = backup_with_stamp(path)  # 先備份，再原子覆寫
        write_csv(path, header, rows)
        rec["backup"] = str(bak) if bak else None
        rec["after"] = file_sig(path)
        rec["written"] = True
    return rec


def restore(log: dict, force: bool) -> int:
    recs = [f for f in log.get("files", []) if f.get("backup")]
    if not recs:
        print(
            "拒絕還原：套用記錄裡沒有任何備份路徑（沒有記錄就分不出哪個備份是哪一輪的），"
            "不會去掃目錄猜。",
            file=sys.stderr,
        )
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
            print(
                f"  [skip] {target.name}: 套用後檔案又被改過（size/mtime 不符），"
                f"要覆蓋請加 --force",
                file=sys.stderr,
            )
            skipped += 1
            continue
        atomic_write_bytes(target, bak.read_bytes())
        n += 1
    print(f"已還原 {n} 檔（記錄中的 .bak → 原檔）" + (f"；跳過 {skipped}" if skipped else ""))
    return 0 if skipped == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="合併 risk=low 的 flip_flop run（預設 dry-run）")
    ap.add_argument("--apply", action="store_true", help="真的寫檔（預設 dry-run）")
    ap.add_argument("--restore", action="store_true", help="依套用記錄的備份還原")
    ap.add_argument("--log", default=str(LOG),
                    help="套用記錄路徑（--restore 只認這裡記的備份；預設 docs/gt_apply_log.json）")
    ap.add_argument("--force", action="store_true",
                    help="還原時忽略檔案 size/mtime 與記錄不符")
    ap.add_argument("--plan", default=str(PLAN), help="flip_flop 計畫路徑")
    args = ap.parse_args()

    if args.restore:
        log_path = Path(args.log)
        if not log_path.exists():
            print(
                f"拒絕還原：找不到套用記錄 {log_path}。"
                f"（只還原記錄過的備份，不做全目錄掃描）",
                file=sys.stderr,
            )
            return 2
        return restore(json.loads(log_path.read_text(encoding="utf-8")), args.force)

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    results: list[dict] = []
    errors: list[str] = []
    for f in plan["files"]:
        f = dict(f)
        f["runs"] = [r for r in f["runs"] if r.get("risk") == "low" and not r.get("notes")]
        if not f["runs"]:
            continue
        try:
            results.append(apply_file(f, dry=not args.apply))
        except Exception as exc:  # noqa: BLE001 - 逐檔記錄，最後以 rc 反映
            errors.append(f"{Path(f['path']).name}: {exc}")

    n_merge = sum(len(r["merged"]) for r in results)
    n_drop = sum(len(r["dropped"]) for r in results)
    print(f"{'已套用' if args.apply else 'DRY-RUN'}：{len(results)} 檔｜合併 {n_merge} 個 run｜刪 {n_drop} 列")

    if args.apply:
        # 還原表 + 稽核（備份路徑與寫入後 size/mtime 都在裡面）
        payload = {
            "applied_at": datetime.now().isoformat(timespec="seconds"),
            "files": results,
            "errors": errors,
        }
        Path(args.log).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"稽核記錄 → {args.log}")

    for r in results[:10]:
        m = r["merged"][0]
        print(
            f"  {Path(r['path']).name[:-4]:<34} row {m['row']:>3} {m['label']:<5} "
            f"{m['start']}~{m['new_end']}（原迄 {m['old_end']}）"
        )

    if errors:
        for err in errors:
            print(f"  [error] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
