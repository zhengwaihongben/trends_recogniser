# -*- coding: utf-8 -*-
"""探測 Stage2 方向頭（dir head）的 range 機率與門檻（唯讀，不改模型）。

問題：錯誤分析顯示配對切點的標籤混淆幾乎全是 range↔up/down，且方向錯日
``range->up/down`` 佔絕大多數。這裡看兩件事：

1. 逐日層面：金標 range 日的 ``p_range`` 分佈、argmax 混淆矩陣（排除金標邊界
   ±ignore_band_days）。
2. 門檻層面：把「argmax 三類」換成「``p_range >= t`` 就判 range，否則在 up/down
   取大」，掃 t 看 macro F1 與 up/down 準確率；回報 dev 最佳 t 在 test 的表現。

用法::

    python scripts/probe_range_prob.py
    python scripts/probe_range_prob.py --out docs/range_prob_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import tools.predict_logic as PL  # noqa: E402
import trendseg.dataio as D  # noqa: E402
import trendseg.eval as E  # noqa: E402
from trendseg.assets import asset_class  # noqa: E402
from trendseg.baseline import stage0_split  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

LABELS = ("up", "down", "range")


def _collect(entries, funds: set[str], cfg, models=None) -> list[dict]:
    rows = []
    band = int(D.cfg_get(cfg, "labeling", "ignore_band_days", default=3))
    for e in entries:
        if e.fund not in funds:
            continue
        try:
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except FileNotFoundError:
            continue
        gold = load_labels(e.path)
        try:
            if models:
                import predict_stage2 as P2

                r = P2.predict_window(models, nav, cfg)
            else:
                r = PL.infer(nav, "stage2", None, cfg, ensemble=True)
        except Exception:  # noqa: BLE001 - 壞窗跳過，統計為主
            continue
        idx = r["index"]
        probs = np.asarray(r["dir_probs"], dtype=float)
        gold_day = E.day_labels_from_segments(E.segments_from_labels(gold), idx)
        keep = gold_day != E.NA_CODE
        for pos in E.boundary_positions(E.segments_from_labels(gold), idx):
            lo, hi = max(int(pos) - band, 0), min(int(pos) + band + 1, len(idx))
            keep[lo:hi] = False
        rows.append(
            {
                "fund": e.fund,
                "asset": asset_class(e.fund, cfg),
                "probs": probs[keep],
                "gold": gold_day[keep],
            }
        )
    return rows


def _stats(rows: list[dict], t: float) -> dict:
    probs = np.concatenate([r["probs"] for r in rows]) if rows else np.zeros((0, 3))
    gold = np.concatenate([r["gold"] for r in rows]) if rows else np.zeros(0, dtype=int)
    if len(gold) == 0:
        return {"n_days": 0}

    pred = np.argmax(probs, axis=1)
    if t is not None:
        pred = np.where(probs[:, 2] >= t, 2, np.argmax(probs[:, :2], axis=1))

    n = len(gold)
    per_class = {}
    for c, name in enumerate(LABELS):
        m = gold == c
        per_class[name] = {
            "gold_days": int(m.sum()),
            "p_range_mean": float(probs[m, 2].mean()) if m.sum() else None,
            "p_range_p25": float(np.percentile(probs[m, 2], 25)) if m.sum() else None,
            "p_range_p75": float(np.percentile(probs[m, 2], 75)) if m.sum() else None,
            "recall": float((pred[m] == c).mean()) if m.sum() else None,
        }
    confusion = {}
    for g, gname in enumerate(LABELS):
        for p, pname in enumerate(LABELS):
            confusion[f"{gname}->{pname}"] = int(((gold == g) & (pred == p)).sum())

    f1s = []
    for c in range(3):
        tp = int(((gold == c) & (pred == c)).sum())
        fp = int(((gold != c) & (pred == c)).sum())
        fn = int(((gold == c) & (pred != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    trend = (gold != 2) & (pred != 2)
    return {
        "n_days": int(n),
        "macro_f1_3class": float(np.mean(f1s)),
        "class_f1": dict(zip(LABELS, f1s)),
        "trend_accuracy": float((gold[trend] == pred[trend]).mean()) if trend.sum() else None,
        "trend_days": int(trend.sum()),
        "per_class": per_class,
        "confusion": confusion,
        "t": t,
    }


def _by_asset(rows: list[dict], t: float | None) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["asset"], []).append(r)
    return {k: _stats(v, t) for k, v in sorted(groups.items())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "range_prob_probe.json"))
    ap.add_argument(
        "--params",
        nargs="+",
        default=None,
        help="改用這組 npz 權重做集成（預設用部署 artifacts 的 3 檔）",
    )
    args = ap.parse_args()

    models = None
    if args.params:
        from trendseg.model import load_params

        models = []
        for raw in args.params:
            path = Path(raw)
            if not path.is_absolute():
                path = ROOT / path
            models.append(load_params(path))

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    split = stage0_split(sorted({e.fund for e in entries}))

    result = {"splits": {}}
    for name in ("dev", "test"):
        rows = _collect(entries, set(split[name]), cfg, models)
        argmax = _stats(rows, None)
        sweep = {f"{t:.2f}": _stats(rows, t) for t in np.arange(0.20, 0.66, 0.05)}
        best_t = max(sweep, key=lambda k: sweep[k]["macro_f1_3class"])
        result["splits"][name] = {
            "windows": len(rows),
            "argmax": argmax,
            "threshold_sweep": sweep,
            "best_t": best_t,
            "best": sweep[best_t],
            "by_asset": _by_asset(rows, float(best_t)),
        }
        a, b = argmax, sweep[best_t]
        print(
            f"{name}: {len(rows)} 窗 {a['n_days']} 日 | argmax macroF1={a['macro_f1_3class']:.4f} "
            f"trendAcc={a['trend_accuracy']:.4f} | best t={best_t} macroF1={b['macro_f1_3class']:.4f} "
            f"trendAcc={b['trend_accuracy']:.4f}"
        )
        print(
            "  p_range 均值（金標 up/down/range）= "
            f"{a['per_class']['up']['p_range_mean']:.3f} / {a['per_class']['down']['p_range_mean']:.3f} / "
            f"{a['per_class']['range']['p_range_mean']:.3f}"
        )

    out = Path(args.out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
