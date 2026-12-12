#!/usr/bin/env python
"""修正端點方向矛盾：標 up 但淨跌（或 down 但淨漲）→ 依實際位移改標。

位移用 log(結束/起始) 與 `[labeling].min_move_log`（唯一的「有方向」門檻）比較：
- |move| > min_move_log → 改成實際方向
- 否則 → range
之後合併相鄰同標籤（同 scale、日期相接）。

寫檔走 `trendseg.fileio`：先 `backup_with_stamp()`（`<檔名>.<UTC stamp>.bak`），
再 `atomic_write_bytes()`；備份路徑與寫入後的 size/mtime 記進
`docs/gt_fix_endpoints_log.json`，供人工還原時核對。

exit code：0 = 全部處理完；1 = 有檔案處理／寫入失敗（錯誤印到 stderr）。

用法：
    python scripts/gt_fix_endpoints.py            # dry-run（預設）
    python scripts/gt_fix_endpoints.py --apply    # 真的寫檔（含帶戳備份）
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
from trendseg.fileio import atomic_write_bytes, backup_with_stamp  # noqa: E402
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
    atomic_write_bytes(path, b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def file_sig(path: Path) -> dict | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def main() -> int:
    ap = argparse.ArgumentParser(description="修正端點方向矛盾（預設 dry-run）")
    ap.add_argument("--apply", action="store_true", help="真的寫檔（預設 dry-run）")
    args = ap.parse_args()
    cfg = D.load_config()
    tol = float(D.cfg_get(cfg, "labeling", "min_move_log", default=0.02))
    changed_total = merged_total = 0
    log = []
    errors: list[str] = []
    for e in D.list_label_entries(cfg):
        try:
            df = load_labels(e.path)
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)["nav"]
        except FileNotFoundError:
            continue  # 沒有原始淨值 → 無法判斷位移，跳過
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{Path(e.path).name}: 讀取失敗 {exc}")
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
            rec = {"path": str(e.path), "fixes": fixes, "merged": merged}
            if args.apply:
                try:
                    bak = backup_with_stamp(e.path)
                    write_csv(e.path, header, rows)
                except OSError as exc:
                    errors.append(f"{Path(e.path).name}: 寫檔失敗（原檔未變動）{exc}")
                    continue
                rec["backup"] = str(bak) if bak else None
                rec["after"] = file_sig(e.path)
            log.append(rec)
    payload = {"mode": "apply" if args.apply else "dry-run",
               "threshold": {"min_move_log": tol},
               "files": log,
               "errors": errors,
               "totals": {"files": len(log), "fixed": changed_total, "merged": merged_total}}
    if args.apply:
        LOG.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'[dry-run] ' if not args.apply else ''}方向修正 {changed_total} 段、合併 {merged_total} 列"
          f"（{len(log)} 檔）")
    if errors:
        for err in errors:
            print(f"  [error] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
