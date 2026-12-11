#!/usr/bin/env python
"""處理 flip_flop 的 high-risk run：拆段並重新判標（預設 dry-run）。

high-risk 的定義（見 `docs/gt_flipflop_plan.json`）：run 內某個分界前後位移
> 2%。這種「同標籤卻夾著真反向」在 `eval.segments_from_labels()` 會整段被
併成一個標籤，等於把一段真實反向行情強制標成單一方向 —— 這是逐日標籤噪音。

本腳本對每個 high-risk run 的**既有段落**重新指派方向（不移動任何分界日期）：
取該段自己的起迄淨值位移，>= +2% → up、<= -2% → down、否則 range；若新標籤
與相鄰段（含 run 外）相同就合併（刪列、延長 end_date）。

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
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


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

    for run in sorted(entry["runs"], key=lambda r: -r["rows"][0]):
        pass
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
            a = pd.Timestamp(rows[i]["end_date"]) if "end_date" in rows[i] else None
            prev_end = rows[i][ix["end_date"]]
            nxt_start = rows[i + 1][ix["start_date"]]
            try:
                mv = float(nav.asof(nxt_start)) / float(nav.asof(prev_end)) - 1.0
            except Exception:  # noqa: BLE001
                mv = 0.0
            lab = rows[i][ix["label"]]
            new_lab = lab
            if lab == RANGE and abs(mv) > 0.05 and _days(nav, rows[i][ix["start_date"]], rows[i + 1][ix["end_date"]]) >= min_len:
                # 兩段 range 併起來位移 >5%：合併後不該再是 range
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

    if not dry:
        bak = path.with_suffix(path.suffix + ".splitbak")
        if not bak.exists():
            shutil.copy2(path, bak)
        write_csv(path, header, rows)
    return {"path": str(path), "changes": changes, "deleted": deleted}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    import trendseg.dataio as D  # noqa: E402

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    cfg = D.load_config()
    min_move = float(cfg.get("labeling", {}).get("pivot_min_move", 0.02))
    min_len = int(cfg.get("labeling", {}).get("min_len", 5))

    if args.restore:
        n = 0
        for f in plan["files"]:
            p = Path(f["path"])
            bak = p.with_suffix(p.suffix + ".splitbak")
            if bak.exists():
                shutil.copy2(bak, p)
                n += 1
        print(f"已還原 {n} 檔（.splitbak）")
        return 0

    by_name = {e.path.name: e for e in D.list_label_entries(cfg)}
    cache: dict[str, object] = {}

    def nav_of(entry):
        if entry["window"] not in cache:
            e = by_name[entry["window"]]
            cache[entry["window"]] = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        return cache[entry["window"]]

    out = []
    for f in plan["files"]:
        if not f["runs"]:
            continue
        out.append(process_file(f, nav_of, min_move, min_len, dry=not args.apply))

    n_ch = sum(len(r["changes"]) for r in out)
    n_del = sum(len(r["deleted"]) for r in out)
    print(f"{'已套用' if args.apply else 'DRY-RUN'}：{len(out)} 檔｜改標籤 {n_ch} 列｜併掉 {n_del} 列")
    for r in out[:8]:
        c = r["changes"][0] if r["changes"] else None
        if c:
            print(f"  {Path(r['path']).name[:-4]:<32} row {c['row']:>3} {c['old']}→{c['new']} "
                  f"{c['start']}~{c['end']} move={c['move']*100:+.1f}%")

    if args.apply:
        LOG.write_text(
            json.dumps({"applied_at": datetime.now().isoformat(timespec="seconds"), "files": out},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"稽核 → {LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
