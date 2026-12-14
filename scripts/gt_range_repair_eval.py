# -*- coding: utf-8 -*-
"""用「range 內部 5% zigzag 切開」的修補版金標，重評目前模型（唯讀，不寫標注檔）。

目的：驗證 GT range 規則化到底是修正錯誤，還是換一種定義。做法是只在記憶體裡
把 dev/test 窗的 range 段依 5% zigzag 切開、標籤按切後方向，然後拿**同一個**
已訓練模型（Stage2 ensemble）的分段去評分，與原 GT 對照。

用法::

    python scripts/gt_range_repair_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tools.predict_logic as PL  # noqa: E402
import trendseg.dataio as D  # noqa: E402
import trendseg.eval as E  # noqa: E402
from gt_range_audit import audit_segment  # noqa: E402
from trendseg.baseline import stage0_split  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]


def repair(nav: pd.DataFrame, logn: np.ndarray, gold: pd.DataFrame, min_len: int = 5) -> pd.DataFrame:
    rows = []
    for fund, start, end, label, scale, source, note in gold.itertuples(index=False):
        if label != "range":
            rows.append([fund, start, end, label, scale, source, note])
            continue
        info = audit_segment(nav, logn, start, end)
        if info["amp"] is None or info["amp"] <= 0.05:
            rows.append([fund, start, end, label, scale, source, note])
            continue
        if any(p["days"] < min_len for p in info["pieces"]):
            rows.append([fund, start, end, label, scale, source, note])
            continue
        for p in info["pieces"]:
            rows.append(
                [
                    fund,
                    pd.Timestamp(p["start"]),
                    pd.Timestamp(p["end"]),
                    p["label"],
                    scale,
                    "range-repair",
                    "range 內擺幅>5% 依 zigzag 切開",
                ]
            )
    return pd.DataFrame(rows, columns=COLS)


def main() -> int:
    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    split = stage0_split(sorted({e.fund for e in entries}))
    out = {}
    for name in ("dev", "test"):
        base_rows, rep_rows = [], []
        for e in entries:
            if e.fund not in set(split[name]):
                continue
            try:
                nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
            except FileNotFoundError:
                continue
            r = PL.infer(nav, "stage2", None, cfg, ensemble=True)
            gold = load_labels(e.path)
            b = E.evaluate_window(nav.index, r["segments"], gold, cfg)
            repaired = repair(nav, np.log(nav["nav"].to_numpy(dtype=float)), gold)
            a = E.evaluate_window(nav.index, r["segments"], repaired, cfg)
            for src, m in ((base_rows, b), (rep_rows, a)):
                src.append(
                    {
                        "f1": m["f1"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "count_ratio": m["count_ratio"],
                        "direction": m["direction"],
                    }
                )
        b_agg, a_agg = E.aggregate(base_rows), E.aggregate(rep_rows)
        out[name] = {
            "base": {k: b_agg[k] for k in ("windows", "micro", "macro_boundary_f1", "count_ratio_median", "direction_rate_mean")},
            "repaired": {k: a_agg[k] for k in ("windows", "micro", "macro_boundary_f1", "count_ratio_median", "direction_rate_mean")},
        }
        print(
            f"{name}: base F1={b_agg['micro']['f1']:.4f} P={b_agg['micro']['precision']:.4f} R={b_agg['micro']['recall']:.4f} "
            f"方向={b_agg['direction_rate_mean']:.3f} 段數比={b_agg['count_ratio_median']:.3f}"
        )
        print(
            f"      repair F1={a_agg['micro']['f1']:.4f} P={a_agg['micro']['precision']:.4f} R={a_agg['micro']['recall']:.4f} "
            f"方向={a_agg['direction_rate_mean']:.3f} 段數比={a_agg['count_ratio_median']:.3f}"
        )
    import json

    path = ROOT / "docs" / "gt_range_repair_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
