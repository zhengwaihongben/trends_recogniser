# -*- coding: utf-8 -*-
"""股票專用模型：逐窗推論與評估（方案 A 混合解碼 + dense baseline 同窗比較）。

重用 `trendseg/eval.py` 的邊界/方向指標；額外提供多容忍度（0/1/2/5）匯總。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

from . import eval as E
from . import model as M
from . import segment_decode as SD
from . import stock_common as SC  # noqa: F401 - 確保 scripts/ 在 sys.path
from .dataio import cfg_get
from .labeling import load_labels

TOLERANCES = (0, 1, 2, 5)
DENSE_SETTING_NAMES = ("dir_only", "dir_boundary_w1", "dir_boundary_w05")


def market_of(code: str) -> str:
    """A 股代碼為純數字；其餘（美股字母 ticker）視為 US。"""
    return "A" if str(code).isdigit() else "US"


def _rs():
    import run_stage2  # type: ignore

    return run_stage2


def load_dense_params(paths) -> list[dict]:
    out = []
    for p in paths or []:
        out.append(M.load_params(p) if not isinstance(p, dict) else p)
    return out


def dense_window_probs(params_list, nav_df, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """多顆 dense 模型的逐日方向/邊界機率平均。"""
    rs = _rs()
    if not params_list:
        raise ValueError("需要至少一個 dense 參數檔")
    dir_sum = None
    bnd_sum = None
    for params in params_list:
        d, b = rs.window_probs(params, nav_df, cfg)
        d = np.asarray(d, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if dir_sum is None:
            dir_sum = d.copy()
            bnd_sum = b.copy()
        else:
            dir_sum += d
            bnd_sum += b
    n = float(len(params_list))
    return dir_sum / n, bnd_sum / n


def apply_decode_overrides(cfg: dict, overrides: dict | None) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        out.setdefault("stock_decode", {})[k] = v
    return out


def evaluate_window_multitol(
    index, pred_segments, gold_df, tol_days=TOLERANCES, cfg: dict | None = None
) -> dict:
    """單窗多容忍度指標（邊界 P/R/F1@tol、方向一致率、段數比、MAE）。"""
    idx = E._as_index(index)
    gold_merged = E.segments_from_labels(gold_df)
    raw_gold = E.segments_from_labels(gold_df, merge=False)
    per_tol = {}
    for tol in tol_days:
        prf = E.boundary_prf1(pred_segments, raw_gold, idx, tol_days=int(tol), cfg=cfg)
        per_tol[str(int(tol))] = {
            "tp": int(prf["tp"]),
            "fp": int(prf["fp"]),
            "fn": int(prf["fn"]),
            "precision": float(prf["precision"]),
            "recall": float(prf["recall"]),
            "f1": float(prf["f1"]),
        }
    direction = E.direction_agreement(pred_segments, gold_merged, idx, cfg=cfg)
    pred_pos = E.boundary_positions(pred_segments, idx)
    gold_pos = E.boundary_positions(gold_merged, idx)
    matches5 = E.match_boundaries(pred_pos, gold_pos, 5)
    mae = float(np.mean([m["dist"] for m in matches5])) if matches5 else float("nan")
    prf5 = per_tol.get("5") or next(iter(per_tol.values()))
    return {
        "n_days": int(len(idx)),
        "n_pred_segments": int(len(pred_segments)),
        "n_gold_segments": int(len(gold_merged)),
        "count_ratio": (
            float(len(pred_segments)) / float(len(gold_merged)) if len(gold_merged) else float("nan")
        ),
        "direction_rate": float(direction.get("rate", float("nan"))),
        "direction_total": int(direction.get("total", 0)),
        "boundary_mae": mae,
        "n_pred_boundaries": int(len(pred_pos)),
        "n_gold_boundaries": int(len(gold_pos)),
        "tols": per_tol,
    }


def _safe_mean(vals):
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def _safe_median(vals):
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(clean)) if clean else float("nan")


def aggregate_rows(rows: list[dict], tol_days=TOLERANCES) -> dict:
    """逐窗 rows → 聚合（micro/macro/median、direction、count ratio、MAE）。"""
    n = len(rows)
    out: dict = {"n_windows": int(n)}
    for tol in tol_days:
        key = str(int(tol))
        tp = sum(int(r["tols"][key]["tp"]) for r in rows)
        fp = sum(int(r["tols"][key]["fp"]) for r in rows)
        fn = sum(int(r["tols"][key]["fn"]) for r in rows)
        denom = 2 * tp + fp + fn
        micro_f1 = (2.0 * tp / denom) if denom > 0 else float("nan")
        micro_p = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        micro_r = (tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        f1s = [r["tols"][key]["f1"] for r in rows]
        out[f"tp_t{tol}"] = int(tp)
        out[f"fp_t{tol}"] = int(fp)
        out[f"fn_t{tol}"] = int(fn)
        out[f"micro_precision_t{tol}"] = float(micro_p)
        out[f"micro_recall_t{tol}"] = float(micro_r)
        out[f"micro_f1_t{tol}"] = float(micro_f1)
        out[f"macro_f1_t{tol}"] = _safe_mean(f1s)
        out[f"median_f1_t{tol}"] = _safe_median(f1s)
    rates = [r["direction_rate"] for r in rows]
    out["direction_rate_mean"] = _safe_mean(rates)
    out["direction_rate_median"] = _safe_median(rates)
    out["count_ratio_mean"] = _safe_mean([r["count_ratio"] for r in rows])
    out["count_ratio_median"] = _safe_median([r["count_ratio"] for r in rows])
    out["boundary_mae_mean"] = _safe_mean([r["boundary_mae"] for r in rows])
    out["boundary_mae_median"] = _safe_median([r["boundary_mae"] for r in rows])
    out["n_pred_segments"] = int(sum(int(r["n_pred_segments"]) for r in rows))
    out["n_gold_segments"] = int(sum(int(r["n_gold_segments"]) for r in rows))
    return out


def evaluate_entries(
    entries,
    cfg: dict,
    dense_params,
    classifier,
    *,
    tol_days=TOLERANCES,
    decode_overrides: dict | None = None,
) -> dict:
    """對一組窗口跑混合解碼與 dense baseline；回傳逐窗 rows 與聚合。"""
    rs = _rs()
    ecfg = apply_decode_overrides(cfg, decode_overrides)
    dense_cfg = cfg
    rows: list[dict] = []
    dense_rows: dict[str, list[dict]] = {name: [] for name in DENSE_SETTING_NAMES}
    failed: list[dict] = []
    for entry in entries:
        try:
            nav_df, idx, log_nav = SC.load_window_parts(ecfg, entry)
            gold_df = load_labels(entry.path)
            dir_p, bnd_p = dense_window_probs(dense_params, nav_df, ecfg)
            dense_segs = rs.decode_all(dir_p, bnd_p, idx, dense_cfg)
            extra_positions: set[int] = set()
            for pred_s in dense_segs.values():
                extra_positions.update(int(p) for p in E.boundary_positions(pred_s, idx))
            res = SD.decode_segments(
                log_nav,
                classifier,
                n_days=len(idx),
                boundary_raw=bnd_p,
                cfg=ecfg,
                direction_probs=dir_p,
                extra_positions=sorted(extra_positions),
            )
            pred_segs = SD.segments_to_labels(res["segments"], idx)
            row = evaluate_window_multitol(idx, pred_segs, gold_df, tol_days=tol_days, cfg=ecfg)
            row.update(
                {
                    "fund": entry.fund,
                    "market": market_of(entry.fund),
                    "window": entry.path.stem,
                }
            )
            rows.append(row)
            # dense baseline 同窗、同 cfg（decode 設定同 config）
            for name, pred in dense_segs.items():
                drow = evaluate_window_multitol(
                    idx, pred, gold_df, tol_days=tol_days, cfg=dense_cfg
                )
                drow.update(
                    {
                        "fund": entry.fund,
                        "market": market_of(entry.fund),
                        "window": entry.path.stem,
                    }
                )
                dense_rows[name].append(drow)
        except Exception as exc:  # noqa: BLE001 - 單窗失敗記錄後繼續
            failed.append(
                {
                    "window": entry.path.stem,
                    "fund": entry.fund,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  [skip] {entry.path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
    markets = sorted({r["market"] for r in rows})
    by_market = {
        m: aggregate_rows([r for r in rows if r["market"] == m], tol_days=tol_days)
        for m in markets
    }
    by_fund = {
        code: aggregate_rows([r for r in rows if r["fund"] == code], tol_days=tol_days)
        for code in sorted({r["fund"] for r in rows})
    }
    dense_summary = {
        name: aggregate_rows(dense_rows[name], tol_days=tol_days)
        for name in DENSE_SETTING_NAMES
    }
    return {
        "n_windows": len(rows),
        "summary": aggregate_rows(rows, tol_days=tol_days),
        "by_market": by_market,
        "by_fund": by_fund,
        "rows": rows,
        "dense_summary": dense_summary,
        "dense_rows": dense_rows,
        "failed": failed,
    }
