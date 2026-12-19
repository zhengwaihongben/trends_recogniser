"""tests/test_stock_eval.py — 股票評估（多容忍度/聚合/overrides）自檢。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import stock_eval as SE  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def _gold(idx, segs):
    rows = []
    for s, e, lab in segs:
        rows.append(
            {
                "fund": "TEST",
                "start_date": idx[s].date(),
                "end_date": idx[e - 1].date(),
                "label": lab,
                "scale": "main",
                "source": "human",
                "note": "",
            }
        )
    return pd.DataFrame(rows)


def _pred(idx, segs):
    return [(idx[s], idx[e - 1], lab) for s, e, lab in segs]


def main() -> int:
    cfg = {"labeling": {"boundary_tolerance_days": 5, "ignore_band_days": 1}}
    idx = pd.bdate_range("2024-01-01", periods=20)
    gold_segs = [(0, 6, "up"), (6, 13, "down"), (13, 20, "range")]
    gdf = _gold(idx, gold_segs)

    check(SE.market_of("600519") == "A" and SE.market_of("AAPL") == "US", "market_of")
    # apply_decode_overrides 不改原 cfg
    cfg2 = SE.apply_decode_overrides({"stock_decode": {"boundary_weight": 0.1}, "x": {"y": 1}}, {"boundary_weight": 0.5, "foo": 2})
    check(cfg2["stock_decode"]["boundary_weight"] == 0.5 and cfg2["stock_decode"]["foo"] == 2, "overrides 合併")
    check(cfg2["x"] == {"y": 1}, "其他設定不動")
    check("boundary_weight" not in cfg, "原 cfg 未被修改")
    check(SE._rs is not None, "module import 正常")

    # 完全一致
    row = SE.evaluate_window_multitol(idx, _pred(idx, gold_segs), gdf, cfg=cfg)
    check(row["n_days"] == 20 and row["n_pred_segments"] == 3 and row["n_gold_segments"] == 3, "段數")
    check(abs(row["count_ratio"] - 1.0) < 1e-12, "count_ratio=1")
    check(abs(row["direction_rate"] - 1.0) < 1e-12, "方向一致率=1")
    check(abs(row["boundary_mae"]) < 1e-12, "MAE=0")
    for tol in ("0", "1", "2", "5"):
        check(row["tols"][tol]["tp"] == 2 and row["tols"][tol]["fp"] == 0 and row["tols"][tol]["fn"] == 0, f"tol {tol} 完美")
        check(abs(row["tols"][tol]["f1"] - 1.0) < 1e-12, f"tol {tol} f1=1")
    check(set(row["tols"]) == {"0", "1", "2", "5"}, "tol keys 0/1/2/5")

    # 邊界差 1 天
    row1 = SE.evaluate_window_multitol(
        idx, _pred(idx, [(0, 7, "up"), (7, 13, "down"), (13, 20, "range")]), gdf, cfg=cfg
    )
    check(row1["tols"]["0"]["tp"] == 1 and row1["tols"]["0"]["fp"] == 1 and row1["tols"]["0"]["fn"] == 1, "差 1 天 tol0 不匹配")
    check(abs(row1["tols"]["0"]["f1"] - 0.5) < 1e-12, "tol0 f1=0.5")
    check(row1["tols"]["1"]["tp"] == 2 and row1["tols"]["1"]["fp"] == 0 and row1["tols"]["1"]["fn"] == 0, "差 1 天 tol1 全中")
    check(abs(row1["tols"]["5"]["f1"] - 1.0) < 1e-12, "差 1 天 tol5 f1=1")
    check(abs(row1["boundary_mae"] - 0.5) < 1e-12, "MAE=0.5")
    check(row1["n_pred_segments"] == 3, "差 1 天段數不變")

    # 邊界差 2 天
    row2 = SE.evaluate_window_multitol(
        idx, _pred(idx, [(0, 8, "up"), (8, 13, "down"), (13, 20, "range")]), gdf, cfg=cfg
    )
    check(row2["tols"]["1"]["tp"] == 1 and row2["tols"]["1"]["fp"] == 1 and row2["tols"]["1"]["fn"] == 1, "差 2 天 tol1 只中第二切點")
    check(row2["tols"]["2"]["tp"] == 2, "差 2 天 tol2 全中")
    check(abs(row2["tols"]["1"]["f1"] - 0.5) < 1e-12, "差 2 天 tol1 f1=.5")
    check(row2["boundary_mae"] > 0, "MAE > 0")

    # 少段
    row3 = SE.evaluate_window_multitol(idx, _pred(idx, [(0, 10, "up"), (10, 20, "range")]), gdf, cfg=cfg)
    check(row3["n_pred_segments"] == 2 and row3["n_gold_segments"] == 3, "少一段段數")
    check(abs(row3["count_ratio"] - 2.0 / 3.0) < 1e-12, "count_ratio=2/3")
    check(row3["tols"]["0"]["fn"] == 2 and row3["tols"]["0"]["fp"] == 1, "少段 tol0")

    # 聚合：兩窗
    agg = SE.aggregate_rows([row, row1])
    check(agg["n_windows"] == 2, "聚合 n_windows")
    check(agg["tp_t0"] == 3 and agg["fp_t0"] == 1 and agg["fn_t0"] == 1, "tol0 合計 tp/fp/fn")
    check(abs(agg["micro_f1_t0"] - (2 * 3 / (2 * 3 + 1 + 1))) < 1e-12, "tol0 micro F1")
    check(abs(agg["macro_f1_t0"] - 0.75) < 1e-12, "tol0 macro F1")
    check(abs(agg["median_f1_t0"] - 0.75) < 1e-12, "tol0 median F1")
    check(abs(agg["micro_f1_t5"] - 1.0) < 1e-12, "tol5 micro F1 = 1")
    check(abs(agg["direction_rate_mean"] - 1.0) < 1e-12, "方向平均")
    check(abs(agg["count_ratio_mean"] - 1.0) < 1e-12, "段數比平均")
    check(abs(agg["boundary_mae_mean"] - 0.25) < 1e-12, "MAE 平均")
    check(agg["n_pred_segments"] == 6 and agg["n_gold_segments"] == 6, "聚合段數")
    check(all(k in agg for k in ("micro_precision_t0", "micro_recall_t0", "boundary_mae_median", "count_ratio_median")), "聚合欄位")

    # 空與 NaN
    empty = SE.aggregate_rows([])
    check(empty["n_windows"] == 0, "空聚合不炸")
    check(pd.isna(empty["micro_f1_t5"]) and pd.isna(empty["direction_rate_mean"]), "空聚合為 NaN")
    nanrow = dict(row)
    nanrow["direction_rate"] = float("nan")
    nanrow["boundary_mae"] = float("nan")
    agg2 = SE.aggregate_rows([nanrow, row1])
    check(abs(agg2["direction_rate_mean"] - 1.0) < 1e-12, "NaN 方向不污染平均")
    check(abs(agg2["boundary_mae_mean"] - 0.5) < 1e-12, "NaN MAE 不污染平均")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
