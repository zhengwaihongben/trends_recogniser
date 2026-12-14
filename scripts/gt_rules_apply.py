#!/usr/bin/env python
"""套用 GT 粒度規則稽核的「可自動修」findings（--apply 會改 data/labelled 的檔案）。

用法：
    python -X utf8 scripts/gt_rules_apply.py                 # 預設 dry-run，只印計畫
    python -X utf8 scripts/gt_rules_apply.py --apply         # 備份後寫回
    python -X utf8 scripts/gt_rules_apply.py --restore <備份資料夾>

行為：
- 只處理 audit JSON 裡 auto=true 的 findings。
- merge（R6）優先於同一行的 relabel（R3）：被合併的列改為一列，範圍/端點依原列；
  若合併群組內有 split（R4）則該群組合併整組放棄（避免互相打架）。
- 連續 merge（如 A+B、B+C）會合併成一個群組。
- 每個改動後的窗口都會先通過 `labeling.validate()`（0 error）與覆蓋範圍不變才寫入；
  任何一窗驗證不過 → 整窗跳過不寫。
- 寫入前先把原檔複製到備份資料夾並產生 manifest.json；可由 --restore 還原。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from trendseg import dataio as D  # noqa: E402
from trendseg import labeling as L  # noqa: E402


def _components(n: int, merges: list[dict]) -> list[list[int]]:
    """merge findings（fix.rows 為 1-based 列號）→ 相連列集合（0-based）。"""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = set()
    for f in merges:
        a, b = f["fix"]["rows"]
        a, b = int(a) - 1, int(b) - 1
        if not (0 <= a < n and 0 <= b < n) or abs(a - b) != 1:
            continue
        edges.add((min(a, b), max(a, b)))
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups = defaultdict(list)
    for a, b in edges:
        # 確保兩個端點都進群組（連鎖合併）
        groups[find(a)].append(a)
        groups[find(b)].append(b)
    out = []
    for members in groups.values():
        out.append(sorted(set(members)))
    return out


def plan_window(df: pd.DataFrame, findings: list[dict], nav_df: pd.DataFrame,
                cfg: dict) -> dict:
    """由 audit findings 產生單一窗口的新標註列，並做安全檢查。

    回傳 {"rows": list[dict] | None, "errors": [...], "applied": Counter,
          "dropped": [(row, rule, reason)], "merges": [...]}
    """
    recs = df.reset_index(drop=True).to_dict("records")
    n = len(recs)
    applied = Counter()
    dropped: list[tuple] = []
    merges = [f for f in findings if (f.get("fix") or {}).get("action") == "merge"]
    others = [f for f in findings if (f.get("fix") or {}).get("action") != "merge"]
    by_row: dict[int, list[dict]] = defaultdict(list)
    for f in others:
        by_row[int(f["row"]) - 1].append(f)

    # --- 決定哪些 merge 群組生效 ------------------------------------------------
    active_groups: list[list[int]] = []
    for g in _components(n, merges):
        labels = {str(recs[i]["label"]) for i in g}
        if len(labels) != 1:
            dropped.append((g[0] + 1, "R6_merge", "merged rows not same label"))
            continue
        if any(by_row.get(i) for i in g):
            kinds = {f["fix"]["action"] for i in g for f in by_row.get(i, [])}
            if "split" in kinds:
                dropped.append((g[0] + 1, "R6_merge", "conflict with split"))
                continue
            # relabel 與 merge 同時命中：merge 優先，relabel 放棄
            for i in g:
                for f in by_row.get(i, []):
                    dropped.append((f["row"], f["rules"][-1], "superseded by merge"))
                by_row.pop(i, None)
        active_groups.append(g)
    merged_member = {}
    for g in active_groups:
        for i in g:
            merged_member[i] = g
    if active_groups:
        applied["merge"] = sum(len(g) - 1 for g in active_groups)
    # 未生效的 merge findings 記 dropped
    active_member = {i for g in active_groups for i in g}
    for f in merges:
        try:
            a, b = sorted((int(f["fix"]["rows"][0]) - 1, int(f["fix"]["rows"][1]) - 1))
        except Exception:  # noqa: BLE001
            dropped.append((f.get("row", 0), "R6_merge", "bad rows"))
            continue
        if not (a in active_member and b in active_member
                and merged_member.get(a) is merged_member.get(b)):
            dropped.append((f["row"], "R6_merge", "skipped"))

    # --- 逐列產生新列 ------------------------------------------------------------
    new_rows: list[dict] = []
    for i, rec in enumerate(recs):
        if i in merged_member:
            g = merged_member[i]
            if i != g[0]:
                continue
            first, last = recs[g[0]], recs[g[-1]]
            new_rows.append({**first, "start_date": first["start_date"],
                             "end_date": last["end_date"], "note": first.get("note", "")})
            continue
        fs = by_row.get(i, [])
        if not fs:
            new_rows.append(dict(rec))
            continue
        split = [f for f in fs if f["fix"]["action"] == "split"]
        relabel = [f for f in fs if f["fix"]["action"] == "relabel"]
        if len(fs) > 1:
            # 同一列多個非 merge findings（正常不會發生）；全部放棄以求安全
            for f in fs:
                dropped.append((f["row"], f["rules"][-1], "multiple findings on same row"))
            new_rows.append(dict(rec))
            continue
        f = fs[0]
        if split:
            for p in f["fix"]["pieces"]:
                new_rows.append({
                    **rec,
                    "start_date": pd.Timestamp(p["start"]),
                    "end_date": pd.Timestamp(p["end"]),
                    "label": p["label"],
                    "note": str(rec.get("note", "") or ""),
                })
            applied["split"] += 1
        elif relabel:
            new_rows.append({**rec, "label": f["fix"]["to"]})
            applied["relabel"] += 1
        else:
            new_rows.append(dict(rec))

    # --- 安全檢查 ----------------------------------------------------------------
    errors: list[str] = []
    out_errors = 0
    out_df = pd.DataFrame(new_rows)
    for col in ("start_date", "end_date"):
        out_df[col] = pd.to_datetime(out_df[col])
    for col in ("fund", "label", "scale", "source", "note"):
        out_df[col] = out_df[col].fillna("").astype(str)
    out_df = out_df[["fund", "start_date", "end_date", "label", "scale", "source", "note"]]
    if len(out_df) == 0:
        errors.append("empty after edits")
    elif len(new_rows) and not (
        pd.Timestamp(out_df.iloc[0]["start_date"]) == pd.Timestamp(recs[0]["start_date"])
        and pd.Timestamp(out_df.iloc[-1]["end_date"]) == pd.Timestamp(recs[-1]["end_date"])
    ):
        errors.append("coverage endpoints changed")
    idx = pd.DatetimeIndex(nav_df.index)
    nav_series = nav_df["nav"] if "nav" in nav_df.columns else None
    try:
        issues = L.validate(out_df, idx, cfg, nav=nav_series)
        errs = [x for x in issues if getattr(x, "level", "") == "error"]
        out_errors = len(errs)
        if errs:
            errors.extend(f"{getattr(x, 'code', '')}: {getattr(x, 'message', x)}" for x in errs[:5])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"validate failed: {exc}")
    return {"rows": None if errors else new_rows, "errors": errors,
            "applied": dict(applied), "dropped": dropped,
            "before": len(recs), "after": len(new_rows)}


def rows_to_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(L.COLUMNS)
    for rec in df.to_dict("records"):
        w.writerow([
            str(rec.get("fund", "")),
            pd.Timestamp(rec["start_date"]).strftime("%Y-%m-%d"),
            pd.Timestamp(rec["end_date"]).strftime("%Y-%m-%d"),
            str(rec.get("label", "")),
            str(rec.get("scale", "")),
            str(rec.get("source", "")),
            str(rec.get("note", "") or ""),
        ])
    return b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="套用 GT 規則稽核的可自動修 findings")
    ap.add_argument("--audit", default="docs/gt_rules_audit.json")
    ap.add_argument("--apply", action="store_true", help="真的寫回（預設只 dry-run）")
    ap.add_argument("--restore", default=None, help="從備份資料夾還原檔名")
    ap.add_argument("--out-dir", default=None, help="備份資料夾（預設 data/.tmp/gt_rules_backup_<UTC>）")
    ap.add_argument("--audit-out", default=None, help="--apply 後再跑一次稽核的輸出路徑（可省略）")
    args = ap.parse_args(argv)

    if args.restore:
        bdir = Path(args.restore)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        n = 0
        for rec in manifest.get("files", []):
            target = ROOT / rec["file"]
            bak = bdir / rec["backup_name"]
            if bak.exists():
                shutil.copy2(bak, target)
                n += 1
        print(f"還原 {n} 個檔案自 {bdir}")
        return 0

    cfg = D.load_config()
    audit_path = ROOT / args.audit
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    auto = [f for f in payload["findings"] if f.get("auto")]
    by_window: dict[str, list[dict]] = defaultdict(list)
    for f in auto:
        by_window[f["window"]].append(f)

    entries = {e.path.name: e for e in D.list_label_entries(cfg)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / ".tmp" / f"gt_rules_backup_{stamp}"
    plans: list[dict] = []
    all_dropped: list[dict] = []
    skipped: list[dict] = []
    applied = Counter()
    new_bytes: dict[str, bytes] = {}

    for window, fs in sorted(by_window.items()):
        e = entries.get(window)
        if e is None:
            skipped.append({"window": window, "reason": "label file not found"})
            continue
        try:
            df = L.load_labels(e.path)
            nav_df = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"window": window, "reason": str(exc)})
            continue
        res = plan_window(df, fs, nav_df, cfg)
        if res["rows"] is None:
            skipped.append({"window": window, "errors": res["errors"]})
            continue
        out_df = pd.DataFrame(res["rows"])
        new_bytes[window] = rows_to_bytes(out_df)
        for k, v in res["applied"].items():
            applied[k] += v
        for (row, rule, reason) in res["dropped"]:
            all_dropped.append({"window": window, "row": row, "rule": rule, "reason": reason})
        plans.append({"window": window, "file": str(e.path.relative_to(ROOT)).replace("\\", "/"),
                      "before": res["before"], "after": res["after"],
                      "applied": res["applied"], "auto_findings": len(fs),
                      "dropped": len(res["dropped"])})

    total_before = sum(p["before"] for p in plans)
    total_after = sum(p["after"] for p in plans)
    print(f"auto findings {len(auto)}｜可寫窗口 {len(plans)}｜跳過 {len(skipped)}")
    print(f"套用：{dict(applied)}｜放棄 {len(all_dropped)} 條")
    print(f"rows {total_before} → {total_after}（{total_after - total_before:+d}）")
    for s in skipped[:10]:
        print("skip:", s)
    for d in all_dropped[:10]:
        print("dropped:", d)
    if not args.apply:
        print("（dry-run，未寫入；加 --apply 才寫回）")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_files = []
    for p in plans:
        target = ROOT / p["file"]
        bak_name = Path(p["file"]).name
        shutil.copy2(target, out_dir / bak_name)
        target.write_bytes(new_bytes[p["window"]])
        manifest_files.append({"window": p["window"], "file": p["file"],
                               "backup_name": bak_name, "before": p["before"],
                               "after": p["after"], "applied": p["applied"]})
    manifest = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_audit": args.audit,
        "files": manifest_files,
        "dropped": all_dropped,
        "skipped": skipped,
        "counts": dict(applied),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(f"已套用 {len(plans)} 窗，備份與 manifest：{out_dir}")

    if args.audit_out:
        from importlib import util as _util  # noqa: F401
        print("請自行重跑 scripts/gt_rules_audit.py 產生新稽核。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
