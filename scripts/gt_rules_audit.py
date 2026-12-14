#!/usr/bin/env python
"""GT 粒度規則稽核（唯讀）：掃全語料，輸出 JSON／MD／CSV 違反清單。

用法：
    python -X utf8 scripts/gt_rules_audit.py [--out docs/gt_rules_audit.json]
        [--md docs/gt_rules_audit.md] [--csv docs/gt_rules_findings.csv]
        [--max-days 180] [--reversal-tol 0.05]

規則見 trendseg/gt_rules.py：R1 端點方向（error）、R2 最短長度（error）、
R3 range 端點位移、R4 段內 5% 回轉、R5 單段上限 180 日、R6 相鄰同標籤。
不修改任何標註檔。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from trendseg import dataio as D  # noqa: E402
from trendseg import gt_rules as GR  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GT 粒度規則稽核（唯讀）")
    ap.add_argument("--out", default="docs/gt_rules_audit.json")
    ap.add_argument("--md", default="docs/gt_rules_audit.md")
    ap.add_argument("--csv", default="docs/gt_rules_findings.csv")
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--reversal-tol", type=float, default=None)
    ap.add_argument("--limit-md", type=int, default=25)
    args = ap.parse_args(argv)

    cfg = D.load_config()
    rules = GR.rules_from_config(cfg)
    if args.max_days is not None:
        rules["max_days"] = args.max_days
    if args.reversal_tol is not None:
        rules["reversal_tol"] = args.reversal_tol

    entries = D.list_label_entries(cfg)
    findings: list[dict] = []
    window_stats = []
    skipped = []
    for e in entries:
        try:
            df = load_labels(e.path)
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"window": e.path.name, "reason": str(exc)})
            continue
        rows = GR.audit_window(e.fund, e.path.name, df, nav, rules)
        if rows:
            findings.extend(rows)
            window_stats.append({"window": e.path.name, "findings": len(rows),
                                 "auto": sum(1 for x in rows if x.get("auto"))})
        else:
            window_stats.append({"window": e.path.name, "findings": 0, "auto": 0})

    summary = GR.summarize(findings)
    payload = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "rules": rules,
        "thresholds": {
            "min_len": rules["min_len"], "range_tol_log": rules["range_tol"],
            "min_move_log": rules["min_move"], "reversal_tol_log": rules["reversal_tol"],
            "max_segment_days": rules["max_days"],
        },
        "summary": summary,
        "windows": len(entries),
        "windows_with_findings": sum(1 for w in window_stats if w["findings"]),
        "skipped": skipped,
        "findings": findings,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # CSV：Excel 可看（UTF-8 BOM）
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["rule", "auto", "fund", "window", "row", "label", "start", "end",
                "days", "move_pct", "turns", "fix", "reason"])
    for f in findings:
        fix = ""
        if f.get("fix"):
            fx = f["fix"]
            if fx["action"] == "split":
                fix = "split into: " + " | ".join(
                    f"{p['start']}~{p['end']} {p['label']} ({p['move_pct']}%)"
                    for p in fx["pieces"])
            elif fx["action"] == "relabel":
                fix = f"relabel {f['label']}->{fx['to']}"
            elif fx["action"] == "merge":
                fix = "merge with row %d" % fx["rows"][0]
        w.writerow([",".join(f["rules"]), "yes" if f.get("auto") else "no",
                    f["fund"], f["window"], f["row"], f["label"], f["start"], f["end"],
                    f["days"], f["move_pct"], f["turns"], fix, f.get("reason", "")])
    (ROOT / args.csv).write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))

    # Markdown 摘要
    lines = [
        "# GT 粒度規則稽核（唯讀）",
        "",
        f"生成：{payload['date']}｜窗口 {len(entries)}（無 NAV 跳過 {len(skipped)}）｜"
        f"有違反的窗口 {payload['windows_with_findings']}",
        "",
        "## 規則與門檻",
        "",
        f"- R1 端點方向（up 必漲 / down 必跌，error）；R2 up/down ≥ {rules['min_len']} 交易日（error）",
        f"- R3 range |Δlog| ≤ {rules['range_tol']}；R4 段內 ≥ {rules['reversal_tol']:.0%} 回轉必切（5% zigzag）",
        f"- R5 單段 ≤ {rules['max_days']} 交易日；R6 相鄰同標籤應合併",
        "",
        "## 違反總覽",
        "",
        "| 規則 | 違反數 | 可自動修 |",
        "|---|---|---|",
    ]
    names = {"R1_endpoint": "端點方向", "R2_min_len": "最短長度", "R3_range_width": "range 過寬",
             "R4_reversal": "段內 5% 回轉", "R5_length_cap": "單段過長", "R6_flip_flop": "相鄰同標籤"}
    for k, label in names.items():
        lines.append(f"| {k} {label} | {summary['by_rule'][k]} | {summary['auto_by_rule'][k]} |")
    lines += [
        "",
        f"findings 合計 **{summary['findings']}**（可自動修 {summary['auto_fixable']}／需人工 {summary['needs_human']}）；"
        f"完整清單見 `{args.csv}`、`{args.out}`。",
        "",
        "## 違反最集中的窗口（top 20）",
        "",
        "| 窗口 | findings | 可自動修 |",
        "|---|---|---|",
    ]
    for w in sorted(window_stats, key=lambda x: (-x["findings"], x["window"]))[:20]:
        if w["findings"]:
            lines.append(f"| {w['window']} | {w['findings']} | {w['auto']} |")
    lines += ["", f"## 段內 5% 回轉（R4）範例（依幅度排序，前 {args.limit_md} 筆）", "",
              "| 窗口 | label | 起 | 迄 | 日數 | 位移% | R4 轉折 | 自動 |", "|---|---|---|---|---|---|---|---|"]
    rev = [f for f in findings if "R4_reversal" in f["rules"]]
    rev.sort(key=lambda x: (-abs(x["move_pct"]), -x["days"]))
    for f in rev[:args.limit_md]:
        fix = ""
        if f.get("fix") and f["fix"]["action"] == "split":
            fix = " → ".join(p["label"] for p in f["fix"]["pieces"])
        lines.append(f"| {f['window']} | {f['label']} | {f['start']} | {f['end']} | {f['days']} | "
                     f"{f['move_pct']:+.1f}% | {f['turns']} | {fix if f.get('auto') else '需人工'} |")
    lines += ["", f"## 其他規則範例（前 {args.limit_md} 筆）", "",
              "| 規則 | 窗口 | label | 起 | 迄 | 日數 | 位移% | 建議 | 自動 |", "|---|---|---|---|---|---|---|---|---|"]
    others = [f for f in findings if any(r != "R4_reversal" for r in f["rules"])]
    for f in others[:args.limit_md]:
        fix = ""
        fx = f.get("fix")
        if fx:
            if fx["action"] == "relabel":
                fix = f"改 {fx['to']}"
            elif fx["action"] == "merge":
                fix = "與前行合併"
            elif fx["action"] == "split":
                fix = "切 " + "/".join(p["label"] for p in fx["pieces"])
        lines.append(f"| {','.join(f['rules'])} | {f['window']} | {f['label']} | {f['start']} | {f['end']} | "
                     f"{f['days']} | {f['move_pct']:+.1f}% | {fix or '-'} | {'是' if f.get('auto') else '否'} |")
    md = ROOT / args.md
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"窗口 {len(entries)}｜違反 {summary['findings']}｜可自動修 {summary['auto_fixable']}｜"
          f"需人工 {summary['needs_human']}")
    print("by_rule:", summary["by_rule"])
    print("auto_by_rule:", summary["auto_by_rule"])
    print(f"→ {out}｜{ROOT / args.csv}｜{md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
