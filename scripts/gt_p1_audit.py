# -*- coding: utf-8 -*-
"""P1 GT 稽核：漏切候選分級 + 抽樣清單 + `short_advice` 統計（唯讀，不改任何標注）。

用法::

    python -X utf8 scripts/gt_p1_audit.py                  # 全量，寫 docs/gt_p1_audit.json + docs/gt_leak_sample.csv
    python -X utf8 scripts/gt_p1_audit.py --sample 60      # 抽樣數（預設 48，分級平均）

漏切判定沿用 `scripts/gt_lint.py::_leaks` 的定義（up/down 段內 ≥5 日、≥2% 的反向
位移），但多了：

- 分級 A/B/C（反向幅度 ≥5% / 3–5% / 2–3%）；
- 反向持續天數（worst pair 的天數），供人工判斷「是漏切還是雜訊」；
- 每檔漏切數排名，用來挑「檔案層級重複犯錯」的窗口。

`short_advice` 是 `validate()` 對 1–4 日段的 warn（規格 `min_len=5`），不是錯，
本 script 只統計它的大小與方向，為「是否放寬規格」提供數字。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

REVERSAL_MIN_DAYS = 5
REVERSAL_MIN_MOVE = 0.02
SEVERITIES = (("A", 0.05), ("B", 0.03), ("C", 0.02))
SAMPLE_SEED = 20261212
OUT_JSON = REPO_ROOT / "docs" / "gt_p1_audit.json"
OUT_CSV = REPO_ROOT / "docs" / "gt_leak_sample.csv"


def _logv(nav: pd.DataFrame) -> np.ndarray | None:
    for col in ("nav", "log_nav"):
        if col in nav.columns:
            v = pd.to_numeric(nav[col], errors="coerce").to_numpy(dtype=float)
            if col == "log_nav":
                return np.nan_to_num(v, nan=0.0)
            return np.nan_to_num(np.log(np.where(v > 0, v, 1.0)), nan=0.0)
    return None


def _leaks_of(nav: pd.DataFrame, df: pd.DataFrame, fund: str, window: str) -> list[dict]:
    logv = _logv(nav)
    if logv is None:
        return []
    idx = nav.index
    out = []
    for row, rec in enumerate(df.itertuples(index=False), start=2):  # row = 檔內顯示行號
        label = str(getattr(rec, "label", ""))
        if label not in ("up", "down"):
            continue
        try:
            i = int(idx.searchsorted(pd.Timestamp(getattr(rec, "start_date")), side="left"))
            j = int(idx.searchsorted(pd.Timestamp(getattr(rec, "end_date")), side="right")) - 1
        except Exception:  # noqa: BLE001 - 交給 validate
            continue
        if not (0 <= i < j < len(logv)):
            continue
        seg = logv[i : j + 1]
        worst, worst_at = 0.0, None
        for a in range(len(seg) - REVERSAL_MIN_DAYS):
            for b in range(a + REVERSAL_MIN_DAYS, len(seg)):
                move = seg[b] - seg[a]
                if label == "up" and move < -REVERSAL_MIN_MOVE and -move > worst:
                    worst, worst_at = -move, (a, b)
                elif label == "down" and move > REVERSAL_MIN_MOVE and move > worst:
                    worst, worst_at = move, (a, b)
        if worst <= 0:
            continue
        a, b = worst_at
        path_len = float(np.abs(np.diff(seg[a : b + 1])).sum())
        eff = float(worst / path_len) if path_len > 0 else 0.0
        out.append(
            {
                "fund": fund,
                "window": window,
                "row": row,
                "label": label,
                "start": str(pd.Timestamp(getattr(rec, "start_date")).date()),
                "end": str(pd.Timestamp(getattr(rec, "end_date")).date()),
                "internal_days": int(j - i + 1),
                "reversal_move_pct": round(float(worst) * 100.0, 2),
                "reversal_days": int(worst_at[1] - worst_at[0]),
                "reversal_from": str(pd.Timestamp(idx[i + worst_at[0]]).date()),
                "reversal_to": str(pd.Timestamp(idx[i + worst_at[1]]).date()),
                # 反向走的「直線度」：淨位移 / 期間每日 |Δ| 總和；接近 1 = 乾淨反向
                # （真漏切），明顯 <1 = 來回震盪（可能只是雜訊）。
                "reversal_efficiency": round(eff, 3),
            }
        )
    return out


def _severity(move_pct: float) -> str:
    for name, floor in SEVERITIES:
        if move_pct >= floor * 100.0:
            return name
    return "C"


def _short_of(nav: pd.DataFrame, df: pd.DataFrame) -> list[tuple[int, str, float]]:
    """`short_advice` 的對象：5–19 個交易日的 up/down 段（warn_len=20）。

    回 ``(span, label, move_pct)``；span 與 `labeling._span` 同義（含頭尾交易日）。
    """
    logv = _logv(nav)
    if logv is None:
        return []
    idx = nav.index
    out = []
    for rec in df.itertuples(index=False):
        label = str(getattr(rec, "label", ""))
        if label not in ("up", "down"):
            continue
        try:
            i = int(idx.searchsorted(pd.Timestamp(getattr(rec, "start_date")), side="left"))
            j = int(idx.searchsorted(pd.Timestamp(getattr(rec, "end_date")), side="right")) - 1
            span = int(j - i + 1)
        except Exception:  # noqa: BLE001
            continue
        if not (1 <= span < 20 and 0 <= i <= j < len(logv)):
            continue
        out.append((span, label, abs(float(logv[j] - logv[i])) * 100.0))
    return out


def _short_stats(rows: list[tuple[int, str, float]]) -> dict:
    spans = Counter(r[0] for r in rows)
    labels = Counter(r[1] for r in rows)
    mag_by_span: dict[int, list[float]] = {}
    for span, _label, move in rows:
        mag_by_span.setdefault(span, []).append(move)
    return {
        "n": len(rows),
        "by_span_days": {str(k): spans[k] for k in sorted(spans)},
        "by_label": dict(labels),
        "median_move_pct_by_span": {
            str(span): round(float(np.median(vals)), 2)
            for span, vals in sorted(mag_by_span.items())
            if vals
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P1 GT 稽核：漏切分級抽樣 + short_advice 統計")
    ap.add_argument("--sample", type=int, default=48, help="抽樣總數（分級平均，預設 48）")
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--out-csv", default=str(OUT_CSV))
    args = ap.parse_args(argv)

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)

    all_leaks: list[dict] = []
    short_rows: list[tuple[int, str, float]] = []
    per_fund = Counter()
    for entry in entries:
        try:
            df = load_labels(entry.path)
            nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg)
        except Exception:  # noqa: BLE001 - 讀不到就跳過，lint 會報
            continue
        leaks = _leaks_of(nav, df, entry.fund, f"{entry.start}_{entry.end}")
        for lk in leaks:
            lk["severity"] = _severity(lk["reversal_move_pct"])
        all_leaks.extend(leaks)
        per_fund[entry.fund] += len(leaks)
        short_rows.extend(_short_of(nav, df))

    by_sev = Counter(lk["severity"] for lk in all_leaks)
    rng = random.Random(SAMPLE_SEED)
    per_sev_n = max(1, args.sample // len(SEVERITIES))
    sample: list[dict] = []
    for sev, _ in SEVERITIES:
        pool = sorted(
            (lk for lk in all_leaks if lk["severity"] == sev),
            key=lambda lk: (lk["fund"], lk["window"], lk["row"]),
        )
        sample.extend(rng.sample(pool, min(per_sev_n, len(pool))))
    sample.sort(key=lambda lk: (lk["severity"], -lk["reversal_move_pct"]))

    csv_path = Path(args.out_csv)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "severity", "fund", "window", "row", "label", "start", "end",
                "internal_days", "reversal_move_pct", "reversal_days",
                "reversal_from", "reversal_to", "reversal_efficiency",
                "verdict", "note",
            ],
        )
        writer.writeheader()
        for lk in sample:
            writer.writerow({**lk, "verdict": "", "note": ""})

    short = _short_stats(short_rows)
    sev_stats = {}
    for sev, _floor in SEVERITIES:
        pool = [lk for lk in all_leaks if lk["severity"] == sev]
        if not pool:
            continue
        sev_stats[sev] = {
            "n": len(pool),
            "median_move_pct": round(float(np.median([lk["reversal_move_pct"] for lk in pool])), 2),
            "median_days": int(np.median([lk["reversal_days"] for lk in pool])),
            "median_efficiency": round(float(np.median([lk["reversal_efficiency"] for lk in pool])), 3),
            "share_efficiency_ge_0_5": round(
                float(np.mean([lk["reversal_efficiency"] >= 0.5 for lk in pool])), 3
            ),
        }
    payload = {
        "n_files": len(entries),
        "leak_candidates": len(all_leaks),
        "leaks_by_severity": dict(by_sev),
        "leaks_by_severity_stats": sev_stats,
        "leaks_by_fund_top": per_fund.most_common(10),
        "sample": {
            "n": len(sample),
            "seed": SAMPLE_SEED,
            "csv": csv_path.name,
            "by_severity": dict(Counter(lk["severity"] for lk in sample)),
        },
        "short_advice": short,
    }
    out = Path(args.out_json)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"檔案 {len(entries)}｜漏切候選 {len(all_leaks)}｜分級 {dict(by_sev)}")
    print("漏切最多的檔：" + "  ".join(f"{f}={n}" for f, n in per_fund.most_common(5)))
    print(f"抽樣 {len(sample)} → {csv_path.relative_to(REPO_ROOT)}（verdict/note 留空給人工）")
    print(f"short_advice：{short['n']} 段｜日數 {short['by_span_days']}｜方向 {short['by_label']}")
    print(f"short_advice 中位幅度（%）：{short['median_move_pct_by_span']}")
    print(f"written: {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
