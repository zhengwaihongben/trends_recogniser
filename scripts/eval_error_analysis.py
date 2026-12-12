# -*- coding: utf-8 -*-
"""P2 段級錯誤分析：目前線上解碼器（Stage2 ensemble、融合關閉）的 F1 損失來源。

用法::

    python scripts/eval_error_analysis.py                 # 分析 dev + test
    python scripts/eval_error_analysis.py --out docs/error_analysis.json

輸出兩份東西：
  * JSON：逐窗指標 + 錯誤分類（FP/FN 距離直方圖、標籤錯配、金標長段被切碎）
  * MD：給人看的摘要（自動從 JSON 生成同目錄 .md）

錯誤分類：
  * FP（多切）：預測切點對不到容差內金標，記它到最近金標切點的距離
  * FN（漏切）：金標切點對不到容差內預測，記它到最近預測切點的距離
  * 標籤錯配：配對成功的切點，兩側段標籤不同
  * split_long：金標長段（>= `LONG_SEG_DAYS`）內部被預測切點切成多段的比例
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tools.predict_logic as PL  # noqa: E402
import trendseg.dataio as D  # noqa: E402
import trendseg.eval as E  # noqa: E402
from trendseg.baseline import stage0_split  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

LONG_SEG_DAYS = 20
BUCKETS = [(0, 1), (2, 2), (3, 5), (6, 10), (11, 10**9)]


def _bucket_name(lo: int, hi: int) -> str:
    return f"{lo}-{hi}" if hi < 10**9 else f">={lo}"


def _hist(dists: list[int]) -> dict:
    out = {_bucket_name(lo, hi): 0 for lo, hi in BUCKETS}
    for d in dists:
        for lo, hi in BUCKETS:
            if lo <= d <= hi:
                out[_bucket_name(lo, hi)] += 1
                break
    return out


def _nearest(pos: int, others) -> int | None:
    if not len(others):
        return None
    return int(min(abs(pos - int(g)) for g in others))


def _label_at(segments, idx, ts) -> str:
    for start, end, label in segments:
        if start <= ts <= end:
            return str(label)
    return "?"


def load_pool(entries, funds: set[str], cfg) -> list[dict]:
    pool = []
    for e in entries:
        if e.fund not in funds:
            continue
        try:
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except FileNotFoundError:
            continue
        pool.append(
            {
                "fund": e.fund,
                "window": f"{e.start}~{e.end}",
                "nav": nav,
                "gold": load_labels(e.path),
            }
        )
    return pool


def analyze_window(item: dict, cfg: dict) -> dict:
    idx = item["nav"].index
    pred = PL.infer(item["nav"], "stage2", None, cfg, ensemble=True)["segments"]
    metrics = E.evaluate_window(idx, pred, item["gold"], cfg)
    gold_segs = E.segments_from_labels(item["gold"])

    pred_pos = E.boundary_positions(pred, idx)
    gold_pos = E.boundary_positions(gold_segs, idx)
    matches = metrics["matches"]
    matched_pred = {int(m["pred"]) for m in matches}
    matched_gold = {int(m["gold"]) for m in matches}

    fp = [int(p) for p in pred_pos if int(p) not in matched_pred]
    fn = [int(g) for g in gold_pos if int(g) not in matched_gold]
    fp_dists = [d for p in fp if (d := _nearest(p, gold_pos)) is not None]
    fn_dists = [d for g in fn if (d := _nearest(g, pred_pos)) is not None]

    label_mismatch = 0
    for m in matches:
        ts_pred = idx[int(m["pred"])]
        ts_gold = idx[int(m["gold"])]
        if _label_at(pred, idx, ts_pred) != _label_at(gold_segs, idx, ts_gold):
            label_mismatch += 1

    split_long = 0
    long_segs = 0
    pred_set = {int(p) for p in pred_pos}
    for g0, g1, _lab in gold_segs:
        if g0 not in idx or g1 not in idx:
            continue
        i0, i1 = idx.get_loc(g0), idx.get_loc(g1)
        if i1 - i0 < LONG_SEG_DAYS:
            continue
        long_segs += 1
        if any(i0 < p < i1 for p in pred_set):
            split_long += 1

    return {
        "fund": item["fund"],
        "window": item["window"],
        "n_days": int(metrics["n_days"]),
        "n_gold_segments": int(metrics["n_gold_segments"]),
        "n_pred_segments": int(metrics["n_pred_segments"]),
        "count_ratio": float(metrics["count_ratio"]) if metrics["count_ratio"] == metrics["count_ratio"] else None,
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "direction_rate": float(metrics["direction"]["rate"]),
        "label_mismatch": int(label_mismatch),
        "fp_dist_hist": _hist(fp_dists),
        "fn_dist_hist": _hist(fn_dists),
        "long_segments": int(long_segs),
        "split_long": int(split_long),
    }


def _corr(xs, ys) -> float | None:
    xs = [x for x in xs if x == x]
    if len(xs) < 3 or len(set(ys)) < 2:
        return None
    return float(np.corrcoef(np.asarray(xs, float), np.asarray(ys, float))[0, 1])


def summarize(rows: list[dict]) -> dict:
    agg = E.aggregate(
        [
            {
                "f1": r["f1"],
                "precision": r["precision"],
                "recall": r["recall"],
                "tp": r["tp"],
                "fp": r["fp"],
                "fn": r["fn"],
                "count_ratio": r["count_ratio"] if r["count_ratio"] is not None else float("nan"),
                "direction": {"rate": r["direction_rate"]},
            }
            for r in rows
        ]
    )
    fp_hist = {k: sum(r["fp_dist_hist"][k] for r in rows) for k in rows[0]["fp_dist_hist"]}
    fn_hist = {k: sum(r["fn_dist_hist"][k] for r in rows) for k in rows[0]["fn_dist_hist"]}
    tp_total = sum(r["tp"] for r in rows)
    return {
        "windows": agg["windows"],
        "micro": agg["micro"],
        "macro_boundary_f1": agg["macro_boundary_f1"],
        "median_boundary_f1": agg["median_boundary_f1"],
        "count_ratio_median": agg["count_ratio_median"],
        "windows_count_within_30pct": agg["windows_count_within_30pct"],
        "direction_rate_mean": agg["direction_rate_mean"],
        "fp_dist_hist": fp_hist,
        "fn_dist_hist": fn_hist,
        "label_mismatch": sum(r["label_mismatch"] for r in rows),
        "label_mismatch_rate": _safe(sum(r["label_mismatch"] for r in rows), tp_total),
        "long_segment_split_rate": _safe(sum(r["split_long"] for r in rows), sum(r["long_segments"] for r in rows)),
        "over_segmented_windows": sum(1 for r in rows if r["count_ratio"] and r["count_ratio"] > 1.2),
        "under_segmented_windows": sum(1 for r in rows if r["count_ratio"] and r["count_ratio"] < 0.8),
        "corr_f1_vs_count_ratio": _corr(
            [r["f1"] for r in rows],
            [r["count_ratio"] for r in rows],
        ),
        "worst": sorted(rows, key=lambda r: r["f1"])[:10],
    }


def _safe(a, b) -> float:
    return float(a) / float(b) if b else float("nan")


def _fmt_hist(h: dict) -> str:
    total = sum(h.values()) or 1
    return " / ".join(f"{k}:{v}({v / total:.0%})" for k, v in h.items())


def _md(summary: dict) -> str:
    lines = ["# 段級錯誤分析（P2）", ""]
    lines.append(f"生成時間：{summary['generated_at']}；模型：Stage2 ensemble（融合關閉）；容差：{summary['tol_days']} 交易日。")
    lines.append("")
    for split in ("dev", "test"):
        s = summary["splits"][split]
        m = s["micro"]
        lines += [
            f"## {split}（{s['windows']} 窗）",
            "",
            f"- 邊界 micro F1 **{m['f1']:.4f}**（P {m['precision']:.4f} / R {m['recall']:.4f}；tp {m['tp']} / fp {m['fp']} / fn {m['fn']}）",
            f"- macro F1 {s['macro_boundary_f1']:.4f}；中位數 {s['median_boundary_f1']:.4f}；段數比中位 {s['count_ratio_median']:.3f}（±30% 內 {s['windows_count_within_30pct']}/{s['windows']} 窗）",
            f"- 方向一致率 {s['direction_rate_mean']:.3f}；標籤錯配 {s['label_mismatch']} / {m['tp']} 個配對（{s['label_mismatch_rate']:.1%}）",
            f"- 過度切碎窗（段數比>1.2）{s['over_segmented_windows']} 窗；切太少（<0.8）{s['under_segmented_windows']} 窗",
            f"- 金標長段（≥{LONG_SEG_DAYS} 交易日）被切碎比例 {s['long_segment_split_rate']:.1%}",
            f"- FP 到最近金標距離 {_fmt_hist(s['fp_dist_hist'])}",
            f"- FN 到最近預測距離 {_fmt_hist(s['fn_dist_hist'])}",
            f"- F1 與段數比相關性 {s['corr_f1_vs_count_ratio']:+.3f}" if s["corr_f1_vs_count_ratio"] is not None else "- F1 與段數比相關性 n/a",
            "",
            "| 窗口 | 金標段 | 預測段 | 段數比 | P | R | F1 | 方向率 | 標籤錯配 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(s["all_windows"], key=lambda r: r["f1"])[:8]:
            cr = f"{r['count_ratio']:.2f}" if r["count_ratio"] is not None else "-"
            lines.append(
                f"| {r['fund']} {r['window']} | {r['n_gold_segments']} | {r['n_pred_segments']} | {cr} | "
                f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['direction_rate']:.3f} | {r['label_mismatch']} |"
            )
        lines.append("")
    lines.append("## 解讀")
    lines.append("")
    lines.append("- FP/FN 集中在 2-5 日距離 = 邊界定位抖動；集中在 >10 日 = 結構性漏切/多切。")
    lines.append("- 過度切碎窗多 → 提高 switch_penalty 或做擬合門檻式融合；切太少窗多 → 降 penalty 或補召回。")
    lines.append("- 標籤錯配率高的窗 → 方向分類（up/down/range）本身而非切點位置是瓶頸。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "error_analysis.json"))
    args = ap.parse_args()

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    split = stage0_split(sorted({e.fund for e in entries}))
    tol = int(D.cfg_get(cfg, "labeling", "boundary_tolerance_days", default=5))

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "stage2 ensemble (3 seeds), fitseg disabled",
        "tol_days": tol,
        "splits": {},
    }
    for name in ("dev", "test"):
        pool = load_pool(entries, set(split[name]), cfg)
        rows = [analyze_window(item, cfg) for item in pool]
        s = summarize(rows)
        s["all_windows"] = rows
        result["splits"][name] = s
        m = s["micro"]
        print(
            f"{name}: {s['windows']} 窗 F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} "
            f"段數比中位={s['count_ratio_median']:.3f} 方向={s['direction_rate_mean']:.3f} "
            f"標籤錯配={s['label_mismatch']}/{m['tp']} 過碎窗={s['over_segmented_windows']} 切少窗={s['under_segmented_windows']}"
        )

    out = Path(args.out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(_md(result), encoding="utf-8")
    print(f"寫入 {out}\n寫入 {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
