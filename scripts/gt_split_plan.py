#!/usr/bin/env python
"""處理 flip_flop 的 high-risk run：拆段並重新判標（預設 dry-run）。

high-risk 的定義（見 `docs/gt_flipflop_plan.json`）：run 內某個分界前後位移
> `[labeling].min_move_log`。這種「同標籤卻夾著真反向」在
`eval.segments_from_labels()` 會整段被併成一個標籤，等於把一段真實反向行情
強制標成單一方向 —— 這是逐日標籤噪音。

本腳本對每個 high-risk run 的**既有段落**重新指派方向（不移動任何分界日期）：
取該段自己的起迄淨值位移，>= +min_move_log → up、<= -min_move_log → down、
否則 range；若新標籤與相鄰段（含 run 外）相同就合併（刪列、延長 end_date）。

門檻只有一個：`[labeling].min_move_log`（不再各自硬編碼 2%／5%）。
寫檔走 `trendseg.fileio`：先 `backup_with_stamp()`（`<檔名>.<UTC stamp>.bak`），
再 `atomic_write_bytes()`；備份路徑與寫入後 size/mtime 記進
`docs/gt_split_log.json`。`--restore` 只認這份記錄（沒有記錄就拒絕）。

exit code：0 = 成功；1 = 有檔案讀寫失敗（錯誤印到 stderr）。

用法：
    python scripts/gt_split_plan.py            # dry-run
    python scripts/gt_split_plan.py --apply
    python scripts/gt_split_plan.py --restore
"""

from __future__ import annotations

import pandas as pd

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

import trendseg.dataio as D  # noqa: E402
from trendseg.fileio import atomic_write_bytes, backup_with_stamp  # noqa: E402

PLAN = ROOT / "docs" / "gt_flipflop_plan.json"
LOG = ROOT / "docs" / "gt_split_log.json"

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]
UP, DOWN, RANGE = "up", "down", "range"


def read_csv(path: Path):
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    return [c.strip() for c in rows[0]], rows[1:]


def write_csv(path: Path, header, rows) -> None:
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


def _days(nav, a, b) -> int:
    idx = nav.index
    lo = int(idx.searchsorted(pd.Timestamp(a), side="left"))
    hi = int(idx.searchsorted(pd.Timestamp(b), side="right"))
    return max(hi - lo, 0)


def label_from_move(move: float, min_move: float, days: int = 99, min_len: int = 5) -> str:
    if days < min_len:
        return RANGE
    if move >= min_move:
        return UP
    if move <= -min_move:
        return DOWN
    return RANGE


def process_file(entry: dict, nav_of, min_move: float, min_len: int, dry: bool) -> dict:
    path = Path(entry["path"])
    header, rows = read_csv(path)
    ix = {c: header.index(c) for c in COLS}
    nav = nav_of(entry)

    changes: list[dict] = []
    deleted: list[dict] = []

    # 由後往前套用：先處理列號大的 run，刪列才不會讓後續 run 的列號位移
    for run in sorted(entry["runs"], key=lambda r: -r["rows"][0]):
        pos = [r - 2 for r in run["rows"]]
        pieces = []
        for p in pos:
            a, b = rows[p][ix["start_date"]], rows[p][ix["end_date"]]
            v0 = float(nav.asof(a))
            v1 = float(nav.asof(b))
            mv = v1 / v0 - 1.0 if v0 else 0.0
            pieces.append({
                "lab": label_from_move(mv, min_move, _days(nav, a, b), min_len),
                "mv": mv,
                "pos": p,
            })

        # run 內：相鄰同標籤 → 併（留前面的列，延長 end_date）
        groups: list[dict] = []
        for pc in pieces:
            if groups and groups[-1]["lab"] == pc["lab"]:
                groups[-1]["pos"].append(pc["pos"])
                groups[-1]["end"] = rows[pc["pos"]][ix["end_date"]]
            else:
                groups.append({
                    "lab": pc["lab"],
                    "mv": pc["mv"],
                    "pos": [pc["pos"]],
                    "start": rows[pc["pos"]][ix["start_date"]],
                    "end": rows[pc["pos"]][ix["end_date"]],
                })

        merged_idx: list[int] = []
        for g in groups:
            first = g["pos"][0]
            old = rows[first][ix["label"]].strip()
            if g["lab"] != old:
                changes.append({
                    "row": first + 2,
                    "old": old,
                    "new": g["lab"],
                    "start": g["start"],
                    "end": g["end"],
                    "move": round(g["mv"], 6),
                })
            rows[first][ix["label"]] = g["lab"]
            for m in g["pos"][1:]:
                deleted.append({
                    "row": m + 2,
                    "label": rows[m][ix["label"]],
                    "start": rows[m][ix["start_date"]],
                    "end": rows[m][ix["end_date"]],
                })
                rows[first][ix["end_date"]] = rows[m][ix["end_date"]]
                merged_idx.append(m)

        for m in sorted(set(merged_idx), reverse=True):
            if m < len(rows):
                del rows[m]

    # 重判標後仍相鄰同標籤 → 併（兩段方向相同，合併安全），確保 decoder 契約
    i = 0
    while i < len(rows) - 1:
        if rows[i][ix["label"]] == rows[i + 1][ix["label"]]:
            prev_end = rows[i][ix["end_date"]]
            nxt_start = rows[i + 1][ix["start_date"]]
            try:
                mv = float(nav.asof(nxt_start)) / float(nav.asof(prev_end)) - 1.0
            except Exception:  # noqa: BLE001
                mv = 0.0
            lab = rows[i][ix["label"]]
            new_lab = lab
            if (lab == RANGE and abs(mv) > min_move
                    and _days(nav, rows[i][ix["start_date"]], rows[i + 1][ix["end_date"]]) >= min_len):
                # 兩段 range 併起來位移 > min_move_log：合併後不該再是 range
                new_lab = UP if mv > 0 else DOWN
            deleted.append({
                "row": i + 2,
                "label": rows[i + 1][ix["label"]],
                "start": rows[i + 1][ix["start_date"]],
                "end": rows[i + 1][ix["end_date"]],
                "interior_move": round(mv, 6),
            })
            rows[i][ix["end_date"]] = rows[i + 1][ix["end_date"]]
            if new_lab != lab:
                changes.append({
                    "row": i + 1, "old": lab, "new": new_lab,
                    "start": rows[i][ix["start_date"]],
                    "end": rows[i][ix["end_date"]], "move": round(mv, 6),
                })
                rows[i][ix["label"]] = new_lab
            del rows[i + 1]
        else:
            i += 1

    rec = {"path": str(path), "changes": changes, "deleted": deleted, "written": False}
    if not dry:
        bak = backup_with_stamp(path)  # 先備份，再原子覆寫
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
    ap = argparse.ArgumentParser(description="high-risk flip_flop run 重新判標（預設 dry-run）")
    ap.add_argument("--apply", action="store_true", help="真的寫檔（含帶戳備份）")
    ap.add_argument("--restore", action="store_true", help="依套用記錄的備份還原")
    ap.add_argument("--plan", default=str(PLAN), help="flip_flop 計畫路徑")
    ap.add_argument("--log", default=str(LOG), help="套用記錄路徑（還原只認這裡記的備份）")
    ap.add_argument("--force", action="store_true", help="還原時忽略 size/mtime 不符")
    args = ap.parse_args()

    cfg = D.load_config()
    min_move = float(D.cfg_get(cfg, "labeling", "min_move_log", default=0.02))
    min_len = int(D.cfg_get(cfg, "labeling", "min_len", default=5))

    if args.restore:
        return restore(Path(args.log), args.force)

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    by_name = {e.path.name: e for e in D.list_label_entries(cfg)}
    cache: dict[str, object] = {}

    def nav_of(entry):
        if entry["window"] not in cache:
            e = by_name[entry["window"]]
            cache[entry["window"]] = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        return cache[entry["window"]]

    out = []
    errors: list[str] = []
    for f in plan["files"]:
        if not f["runs"]:
            continue
        try:
            out.append(process_file(f, nav_of, min_move, min_len, dry=not args.apply))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{Path(f['path']).name}: {exc}")

    n_ch = sum(len(r["changes"]) for r in out)
    n_del = sum(len(r["deleted"]) for r in out)
    print(f"{'已套用' if args.apply else 'DRY-RUN'}：{len(out)} 檔｜改標籤 {n_ch} 列｜併掉 {n_del} 列")
    for r in out[:8]:
        c = r["changes"][0] if r["changes"] else None
        if c:
            print(f"  {Path(r['path']).name[:-4]:<32} row {c['row']:>3} {c['old']}→{c['new']} "
                  f"{c['start']}~{c['end']} move={c['move']*100:+.1f}%")

    if args.apply:
        Path(args.log).write_text(
            json.dumps({"applied_at": datetime.now().isoformat(timespec="seconds"),
                        "threshold": {"min_move_log": min_move, "min_len": min_len},
                        "files": out, "errors": errors},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"稽核 → {args.log}")
    if errors:
        for err in errors:
            print(f"  [error] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
