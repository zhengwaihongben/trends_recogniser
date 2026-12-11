#!/usr/bin/env python
"""把 flip_flop 清單中 risk=low 的 run 合併（預設 dry-run）。

只處理 `docs/gt_flipflop_plan.json` 裡 `risk == "low"`（run 內每個分界的
位移都 <= 2%）的 run：
  - 保留 run 第一列，end_date 改成 run 最後一列的 end_date
  - 刪掉 run 其餘列（= 刪掉內部分界）
  - 不動任何端點日期、不動別的分界 → 不影響 recall
每檔先存 `<檔名>.bak`，並把被刪掉的列與 note 記進 `docs/gt_apply_log.json`。

用法：
    python scripts/gt_apply_merges.py            # dry-run，只印計畫
    python scripts/gt_apply_merges.py --apply    # 真的寫檔
    python scripts/gt_apply_merges.py --apply --restore   # 用 .bak 還原
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    w.writerows(rows)
    path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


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

    move = False
    if not dry:
        bak = path.with_suffix(path.suffix + ".bak")
        if not bak.exists():
            shutil.copy2(path, bak)
        write_csv(path, header, rows)
        move = True
    return {"path": str(path), "merged": merged, "dropped": dropped, "written": move}


def restore(plan: dict) -> int:
    n = 0
    for f in plan["files"]:
        path = Path(f["path"])
        bak = path.with_suffix(path.suffix + ".bak")
        if bak.exists():
            shutil.copy2(bak, path)
            n += 1
    print(f"已還原 {n} 檔（.bak → 原檔）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的寫檔（預設 dry-run）")
    ap.add_argument("--restore", action="store_true", help="用 .bak 還原")
    args = ap.parse_args()

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if args.restore:
        return restore(plan)

    results = []
    for f in plan["files"]:
        f = dict(f)
        f["runs"] = [r for r in f["runs"] if r.get("risk") == "low" and not r.get("notes")]
        if not f["runs"]:
            continue
        results.append(apply_file(f, dry=not args.apply))

    n_merge = sum(len(r["merged"]) for r in results)
    n_drop = sum(len(r["dropped"]) for r in results)
    print(f"{'已套用' if args.apply else 'DRY-RUN'}：{len(results)} 檔｜合併 {n_merge} 個 run｜刪 {n_drop} 列")

    if args.apply:
        # 還原表 + 稽核
        payload = {
            "applied_at": datetime.now().isoformat(timespec="seconds"),
            "files": results,
        }
        LOG.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"稽核記錄 → {LOG}")

    for r in results[:10]:
        m = r["merged"][0]
        print(
            f"  {Path(r['path']).name[:-4]:<34} row {m['row']:>3} {m['label']:<5} "
            f"{m['start']}~{m['new_end']}（原迄 {m['old_end']}）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
