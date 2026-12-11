# -*- coding: utf-8 -*-
"""GT 健檢（唯讀）：掃 `data/labelled/`、用 `labeling.validate()` 出清單，不改任何標注檔。

用法::

    python -X utf8 scripts/gt_lint.py                 # 全量，印摘要 + 前 20 件
    python -X utf8 scripts/gt_lint.py --out X.json    # 指定輸出檔
    python -X utf8 scripts/gt_lint.py --limit 5       # 只看前 5 個檔（除錯用）

輸出 `docs/gt_lint_v1.json`：逐檔的 issue 清單 + 全量統計 + 「建議處理順序」。
`validate()` 是規格的唯一權威；本 script 只負責把 NAV 對上去、加一項
「漏切候選」（up/down 段內藏 ≥5 日且 ≥2% 的反向位移），以及把結果彙總成
人能逐批確認的形狀。

exit code：有 error 級 issue → 1，否則 0（warn 不影響）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels, validate  # noqa: E402

REVERSAL_MIN_DAYS = 5
REVERSAL_MIN_MOVE = 0.02


def _nav_series(nav: pd.DataFrame) -> pd.Series | None:
    for col in ("nav", "log_nav"):
        if col in nav.columns:
            v = pd.to_numeric(nav[col], errors="coerce")
            if col == "log_nav":
                v = np.exp(v)
            return pd.Series(v.to_numpy(dtype=float), index=nav.index)
    return None


def _leaks(nav: pd.DataFrame, df: pd.DataFrame) -> list[dict]:
    """up/down 段內部的反向位移候選（漏切）。"""
    if "nav" not in nav.columns:
        return []
    values = pd.to_numeric(nav["nav"], errors="coerce").to_numpy(dtype=float)
    logv = np.log(np.where(values > 0, values, 1.0))
    idx = nav.index
    out = []
    for _, rec in df.iterrows():
        if str(rec.get("label")) not in ("up", "down"):
            continue
        try:
            i = int(idx.searchsorted(pd.Timestamp(rec["start_date"]), side="left"))
            j = int(idx.searchsorted(pd.Timestamp(rec["end_date"]), side="right")) - 1
        except Exception:  # noqa: BLE001 - 日期壞掉的列交給 validate 報
            continue
        if not (0 <= i < j < len(logv)):
            continue
        seg = logv[i : j + 1]
        worst = 0.0
        worst_at = None
        for a in range(len(seg) - REVERSAL_MIN_DAYS):
            for b in range(a + REVERSAL_MIN_DAYS, len(seg)):
                move = seg[b] - seg[a]
                if rec["label"] == "up" and move < -REVERSAL_MIN_MOVE:
                    if -move > worst:
                        worst, worst_at = -move, (a, b)
                elif rec["label"] == "down" and move > REVERSAL_MIN_MOVE:
                    if move > worst:
                        worst, worst_at = move, (a, b)
        if worst > 0:
            out.append(
                {
                    "start": str(pd.Timestamp(rec["start_date"]).date()),
                    "end": str(pd.Timestamp(rec["end_date"]).date()),
                    "label": str(rec["label"]),
                    "internal_days": int(j - i + 1),
                    "reversal_move": round(float(worst), 4),
                    "reversal_from": str(pd.Timestamp(idx[i + worst_at[0]]).date()),
                    "reversal_to": str(pd.Timestamp(idx[i + worst_at[1]]).date()),
                }
            )
    return out


def lint_one(entry, cfg) -> dict:
    rec: dict = {
        "fund": entry.fund,
        "window": f"{entry.start}_{entry.end}",
        "file": str(Path(entry.path)),
        "segments": 0,
        "issues": [],
        "leaks": [],
        "error": None,
    }
    try:
        df = load_labels(entry.path)
    except Exception as exc:  # noqa: BLE001 - 壞檔本身就是一種發現
        rec["error"] = f"load_labels 失敗：{exc}"
        return rec
    rec["segments"] = int(len(df))
    try:
        nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg)
    except FileNotFoundError:
        rec["error"] = "找不到原始淨值（無法驗證幅度）"
        return rec
    idx = nav.index
    issues = validate(df, idx, cfg, nav=_nav_series(nav))
    rec["issues"] = [
        {"level": i.level, "code": i.code, "message": i.msg, "row": (int(i.row) if i.row is not None else -1)}
        for i in issues
    ]
    rec["leaks"] = _leaks(nav, df)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "gt_lint_v1.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    if args.limit:
        entries = entries[: args.limit]

    rows = [lint_one(e, cfg) for e in entries]
    codes: Counter = Counter()
    sev: Counter = Counter()
    for r in rows:
        for i in r["issues"]:
            codes[i["code"]] += 1
            sev[i["level"]] += 1

    totals = {
        "files": len(rows),
        "files_with_error": sum(1 for r in rows if any(i["level"] == "error" for i in r["issues"])),
        "files_with_warn": sum(1 for r in rows if any(i["level"] == "warn" for i in r["issues"])),
        "segments": sum(r["segments"] for r in rows),
        "no_nav": sum(1 for r in rows if r["error"] and "淨值" in str(r["error"])),
        "leak_segments": sum(len(r["leaks"]) for r in rows),
        "severity": dict(sev),
        "by_code": dict(codes.most_common()),
    }

    # 建議處理順序：error 多 → 漏切多 → warn 多
    def _weight(r):
        e = sum(1 for i in r["issues"] if i["level"] == "error")
        w = sum(1 for i in r["issues"] if i["level"] == "warn")
        return (-e, -len(r["leaks"]), -w)

    ranked = sorted(rows, key=_weight)

    payload = {
        "date": "2026-12-11",
        "rules": "trendseg.labeling.validate()（config.toml [labeling]/[scale.main]）+ 漏切候選",
        "thresholds": {"reversal_min_days": REVERSAL_MIN_DAYS, "reversal_min_move": REVERSAL_MIN_MOVE},
        "totals": totals,
        "files": ranked,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"檔案 {totals['files']}｜標注段 {totals['segments']}｜有 error 的檔 {totals['files_with_error']}")
    print(f"issue 總數 {sum(sev.values())}：{dict(sev)}｜無原始淨值 {totals['no_nav']}｜漏切候選段 {totals['leak_segments']}")
    print("issue 代碼：" + "、".join(f"{k}×{v}" for k, v in codes.most_common()))
    print(f"\n前 20 個該先看的檔（輸出 → {out}）：")
    for r in ranked[:20]:
        e = sum(1 for i in r["issues"] if i["level"] == "error")
        w = sum(1 for i in r["issues"] if i["level"] == "warn")
        flag = "ERR" if e else ("warn" if w else "ok")
        print(f"  [{flag:>4}] {r['fund']:>8} {r['window']:<20} error={e:<3} warn={w:<3} leak={len(r['leaks'])}")
    has_error = totals["files_with_error"] > 0
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
