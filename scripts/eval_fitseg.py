# -*- coding: utf-8 -*-
"""A 方案驗證：擬合分段（無訓練）能否打贏/補強 CNN 解碼器。

用法::

    python scripts/eval_fitseg.py            # test + dev，dev 選參
    python scripts/eval_fitseg.py --grid     # 印 penalty/min_move 敏感度

輸出每個窗口的 `evaluate_window` 指標，再用 `eval.aggregate` 匯總。
與 `scripts/run_stage2.py` 吃的資料/評估完全同一套，數字可直接對比。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tools.predict_logic as PL  # noqa: E402
import trendseg.dataio as D  # noqa: E402
import trendseg.eval as E  # noqa: E402
import trendseg.fitseg as F  # noqa: E402
from trendseg.baseline import stage0_split  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402


def _log_values(nav: pd.DataFrame) -> np.ndarray:
    for col in ("log_nav", "nav"):
        if col in nav.columns:
            v = pd.to_numeric(nav[col], errors="coerce").to_numpy(dtype=float)
            if col == "log_nav":
                return np.nan_to_num(v, nan=0.0)
            return np.nan_to_num(np.log(np.where(v > 0, v, 1.0)), nan=0.0)
    raise KeyError(f"NAV 缺 log_nav/nav 欄位：{list(nav.columns)}")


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
                "key": e.path.stem,
                "nav": nav,
                "values": _log_values(nav),
                "gold": load_labels(e.path),
            }
        )
    return pool


def _score(pool, seg_fn) -> dict:
    rows = []
    for item in pool:
        rows.append(E.evaluate_window(item["nav"].index, seg_fn(item), item["gold"], CFG))
    return E.aggregate(rows)


def _fmt(name: str, agg: dict) -> str:
    m = agg["micro"]
    return (
        f"{name:<22} F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} "
        f"段數比={agg['count_ratio_median']:.3f} 方向率={agg['direction_rate_mean']:.3f}"
    )


def main() -> int:
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true", help="印 penalty × min_move 敏感度")
    args = ap.parse_args()

    CFG = D.load_config()
    entries = D.list_label_entries(CFG)
    split = stage0_split(sorted({e.fund for e in entries}))
    test = load_pool(entries, set(split["test"]), CFG)
    dev = load_pool(entries, set(split["dev"]), CFG)

    print(f"test {len(test)} 窗 / dev {len(dev)} 窗")
    print(_fmt("CNN ensemble", _score(test, lambda it: PL.infer(it["nav"], "stage2", None, CFG, ensemble=True)["segments"])))

    best = None
    for penalty in (0.0005, 0.001, 0.002):
        for min_move in (0.01, 0.02, 0.03):
            agg = _score(dev, lambda it, p=penalty, m=min_move: F.decode_fit(it["values"], it["nav"].index, {"penalty": p, "min_move": m}))
            f1 = agg["micro"]["f1"]
            if best is None or f1 > best[0]:
                best = (f1, penalty, min_move)
    print(f"dev 選參：penalty={best[1]} min_move={best[2]}（dev F1={best[0]:.4f}）")

    p, m = best[1], best[2]
    fit_cfg = {"penalty": p, "min_move": m}
    print(_fmt("FIT（無訓練）", _score(test, lambda it: F.decode_fit(it["values"], it["nav"].index, fit_cfg))))
    print(_fmt("FUSED", _score(test, lambda it: F.decode_fused(it["values"], it["nav"].index, PL.infer(it["nav"], "stage2", None, CFG, ensemble=True)["segments"], fit_cfg))))
    print("dev：")
    print(_fmt("CNN ensemble", _score(dev, lambda it: PL.infer(it["nav"], "stage2", None, CFG, ensemble=True)["segments"])))
    print(_fmt("FIT（無訓練）", _score(dev, lambda it: F.decode_fit(it["values"], it["nav"].index, fit_cfg))))
    print(_fmt("FUSED", _score(dev, lambda it: F.decode_fused(it["values"], it["nav"].index, PL.infer(it["nav"], "stage2", None, CFG, ensemble=True)["segments"], fit_cfg))))

    if args.grid:
        print("\npenalty × min_move → test F1（FIT）")
        print("      " + "  ".join(f"{x:>6.3f}" for x in (0.01, 0.02, 0.03)))
        for penalty in (0.0005, 0.001, 0.002):
            cells = []
            for min_move in (0.01, 0.02, 0.03):
                agg = _score(test, lambda it, pp=penalty, mm=min_move: F.decode_fit(it["values"], it["nav"].index, {"penalty": pp, "min_move": mm}))
                cells.append(f"{agg['micro']['f1']:>6.4f}")
            print(f"{penalty:<6.4f}" + "  ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
