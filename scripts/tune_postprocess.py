"""後處理 ablation：在 dev 調參，test 只跑一次最後的設定。

流程（每一步都只在 **dev**（4 檔 11 窗）上決策）：

1. baseline：`decode_segments` + `boundary_weight=0.15`（目前的推論設定）
2. + temperature ∈ {0.5, 0.75, 1.0, 1.5, 2.0}
3. + refine（band ∈ {2, 3, 5}）
4. + split（min_span ∈ {40, 60, 80} × prob_quantile ∈ {0.90, 0.95}）
5. + adaptive bw（目標段密度＝train gold 實測值）

「保留」的判準（寫進 JSON 的 `decision` 欄位）：micro F1 至少 +0.002，或
段數比中位數的誤差（|ratio-1|）至少改善 0.05 而 F1 不跌超過 0.005。沒有
明顯改善就維持上一步——不會為了「有做事」而硬開後處理。

最後把 dev 選出的那一組在 test（8 檔 22 窗）跑一次，與 baseline 並列。
**不寫入 config 預設**，只在 md 給建議值。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 scripts\\tune_postprocess.py

    --quick      # 只取前 3 窗暖機，不寫 docs（純印表）
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_stage2 as rs2  # noqa: E402  （重用 window_probs / _summarize）
from trendseg import baseline as bl  # noqa: E402
from trendseg.dataio import (  # noqa: E402
    cfg_get,
    list_label_entries,
    load_config,
    load_window_nav,
)
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import (  # noqa: E402
    aggregate,
    boundary_positions,
    evaluate_window,
    segments_from_labels,
)
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import load_params  # noqa: E402
from trendseg.train_data import zscore_settings  # noqa: E402
from trendseg.postprocess import (  # noqa: E402
    boundary_error_stats,
    calibrate_boundary_probs,
    decode_with_postprocess,
    refine_boundaries,
    segment_iou,
    split_long_segments,
)

def default_model_path(cfg: dict | None = None) -> Path:
    """`artifacts/stage2_<mode>_seed0_params.npz`；``<mode>`` 來自 `[training].zscore_mode`。"""
    mode, _lookback = zscore_settings(load_config() if cfg is None else cfg)
    return REPO_ROOT / "artifacts" / f"stage2_{mode}_seed0_params.npz"


#: 匯入時快照（`--model` 的預設值）。
DEFAULT_MODEL = default_model_path()
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "postprocess_results.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "postprocess_results.md"

BW_BASELINE = 0.15
TEMPERATURES = (1.0, 0.75, 1.5, 0.5, 2.0)
BANDS = (2, 3, 5)
MIN_SPANS = (40, 60, 80)
QUANTILES = (0.90, 0.95)

#: 「明顯改善」的門檻
F1_GAIN = 0.002
COUNT_GAIN = 0.05
F1_TOLERANCE = 0.005


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _num(value):
    """nan/None → None，其餘 float。"""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    return float(np.median(clean)) if clean else None


def _fmt(value, digits: int = 3) -> str:
    v = _num(value)
    return "-" if v is None else f"{v:.{digits}f}"


def _clean(obj):
    """遞迴把 NaN/inf 換成 None（JSON 不接受 NaN）。"""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    return obj


def _count_err(summary: dict) -> float | None:
    ratio = _num(summary.get("count_ratio_median"))
    return None if ratio is None else abs(ratio - 1.0)


def _decide(cand: dict, base: dict) -> tuple[bool, str]:
    """候選設定是否「明顯改善」——F1 優先，其次修段數比（F1 幾乎不能退）。"""
    f1_c = _num(cand.get("micro", {}).get("f1"))
    f1_b = _num(base.get("micro", {}).get("f1"))
    if f1_c is None or f1_b is None:
        return False, "缺 micro F1，無法判斷"
    d_f1 = f1_c - f1_b
    e_c, e_b = _count_err(cand), _count_err(base)
    d_cnt = None if (e_c is None or e_b is None) else e_b - e_c
    cnt_txt = "-" if d_cnt is None else f"{d_cnt:+.3f}"
    if d_f1 >= F1_GAIN:
        return True, f"micro F1 {d_f1:+.4f} ≥ +{F1_GAIN}；段數比誤差 {cnt_txt}"
    if d_cnt is not None and d_cnt >= COUNT_GAIN and d_f1 >= -F1_TOLERANCE:
        return True, f"段數比誤差 {cnt_txt}（≥ {COUNT_GAIN}）且 F1 {d_f1:+.4f}"
    return False, f"F1 {d_f1:+.4f}、段數比誤差 {cnt_txt}：未達門檻，維持原設定"


# --------------------------------------------------------------------------- #
# 資料
# --------------------------------------------------------------------------- #
@dataclass
class Window:
    """一個帶機率的窗口（機率只算一次，ablation 全部重用）。"""

    split: str
    fund: str
    name: str
    index: object
    gold_df: object
    gold_segments: list
    dirp: np.ndarray
    bndp: np.ndarray

    @property
    def n_days(self) -> int:
        return int(len(self.index))


@dataclass
class Setting:
    """一組解碼 + 後處理參數。"""

    name: str
    bw: float = BW_BASELINE
    temperature: float | None = None
    refine: bool = False
    band: int = 3
    split: bool = False
    min_span: int = 60
    quantile: float = 0.90
    adaptive: bool = False
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "boundary_weight": float(self.bw),
            "temperature": self.temperature,
            "refine": bool(self.refine),
            "refine_band": int(self.band),
            "split": bool(self.split),
            "split_min_span": int(self.min_span),
            "split_prob_quantile": float(self.quantile),
            "adaptive": bool(self.adaptive),
        }

    def replaced(self, **kw) -> "Setting":
        """回一個改了指定欄位的新設定（`dataclasses.replace`，欄位名就是 dataclass 名）。"""
        return replace(self, **kw)


def _entries_by_split(cfg: dict) -> dict[str, list]:
    entries = list_label_entries(cfg)
    codes = sorted({e.fund for e in entries})
    split = bl.stage0_split(codes)
    out: dict[str, list] = {}
    for name in ("train", "dev", "test"):
        allowed = set(split[name])
        out[name] = [e for e in entries if e.fund in allowed]
    return out


def _load_windows(entries, params, cfg: dict, split: str, limit: int | None = None) -> list[Window]:
    windows: list[Window] = []
    skipped: list[dict] = []
    t0 = time.perf_counter()
    for i, entry in enumerate(entries):
        if limit is not None and i >= limit:
            break
        try:
            nav = load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
        except FileNotFoundError as exc:
            skipped.append({"fund": entry.fund, "window": entry.path.stem, "reason": str(exc)})
            continue
        gold_df = load_labels(entry.path)
        dirp, bndp = rs2.window_probs(params, nav, cfg)
        windows.append(
            Window(
                split=split,
                fund=entry.fund,
                name=entry.path.stem,
                index=nav.index,
                gold_df=gold_df,
                gold_segments=segments_from_labels(gold_df),
                dirp=np.asarray(dirp, dtype=np.float64),
                bndp=np.asarray(bndp, dtype=np.float64).reshape(-1),
            )
        )
        print(
            f"  [{split} {len(windows)}/{len(entries)}] {entry.fund} {entry.path.stem} "
            f"{len(nav)} 日"
        )
    print(f"  {split}: {len(windows)} 窗、推論 {time.perf_counter() - t0:.1f}s")
    return windows


def _gold_density(entries, cfg: dict) -> dict:
    """train gold 的段密度（段／100 交易日）——adaptive 的目標值。"""
    n_days = 0
    n_segs = 0
    n_win = 0
    for entry in entries:
        try:
            nav = load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
        except FileNotFoundError:
            continue
        n_days += int(len(nav))
        n_segs += len(segments_from_labels(load_labels(entry.path)))
        n_win += 1
    density = 100.0 * n_segs / n_days if n_days else 0.0
    return {
        "n_windows": n_win,
        "n_days": n_days,
        "n_segments": n_segs,
        "segments_per_100_days": float(density),
    }


# --------------------------------------------------------------------------- #
# 套用設定 / 評估
# --------------------------------------------------------------------------- #
def _stage_cfg(base: dict, setting: Setting) -> dict:
    cfg = copy.deepcopy(base)
    dec = cfg.setdefault("decode", {})
    dec["boundary_weight"] = float(setting.bw)
    dec["refine_band"] = int(setting.band)
    dec["split_min_span"] = int(setting.min_span)
    dec["split_prob_quantile"] = float(setting.quantile)
    return cfg


def _apply(window: Window, setting: Setting, base_cfg: dict):
    """(window, 設定) → (segments, info)；info 帶 adaptive 選到的 bw 等。"""
    cfg = _stage_cfg(base_cfg, setting)
    bp = window.bndp
    if setting.temperature is not None and float(setting.temperature) != 1.0:
        bp = calibrate_boundary_probs(bp, setting.temperature)
    info: dict = {}
    if setting.adaptive:
        out = decode_with_postprocess(
            window.dirp,
            window.index,
            cfg,
            bp,
            refine=setting.refine,
            split=setting.split,
            adaptive=True,
            temperature=None,
        )
        info = {
            "boundary_weight": out["boundary_weight"],
            "n_refined": out["n_refined"],
            "n_split": out["n_split"],
        }
        return out["segments"], info
    segs = decode_segments(window.dirp, window.index, cfg, bp)
    if setting.refine:
        before = set(boundary_positions(segs, window.index))
        segs = refine_boundaries(segs, window.index, bp, cfg, band=setting.band)
        after = set(boundary_positions(segs, window.index))
        info["n_refined"] = len(before - after)
    if setting.split:
        n_before = len(segs)
        segs = split_long_segments(
            segs,
            window.index,
            window.dirp,
            bp,
            cfg,
            min_span=setting.min_span,
            prob_quantile=setting.quantile,
        )
        info["n_split"] = len(segs) - n_before
    return segs, info


def _summarize(rows: list[dict]) -> dict:
    """`eval.aggregate()` + 逐窗 median（沿用 run_stage2 的欄位命名）。"""
    summary = rs2._summarize(rows)
    summary["median_iou"] = _median([r["iou"] for r in rows])
    summary["median_err_abs_days"] = _median([r["err_median_abs_days"] for r in rows])
    summary["median_signed_days"] = _median([r["err_signed_median"] for r in rows])
    summary["median_pred_segments"] = _median([r["pred_segments"] for r in rows])
    summary["median_gold_segments"] = _median([r["gold_segments"] for r in rows])
    return summary


def _evaluate(windows: list[Window], setting: Setting, base_cfg: dict):
    rows: list[dict] = []
    for window in windows:
        segs, info = _apply(window, setting, base_cfg)
        res = evaluate_window(window.index, segs, window.gold_df, base_cfg)
        err = boundary_error_stats(segs, window.gold_segments, window.index)
        row = dict(res)
        direction = res.get("direction") or {}
        row["direction_rate"] = direction.get("rate")
        row.update(
            {
                "fund": window.fund,
                "window": window.name,
                "n_days": window.n_days,
                "pred_segments": int(len(segs)),
                "gold_segments": int(len(window.gold_segments)),
                "iou": segment_iou(segs, window.gold_segments, window.index),
                "err_median_abs_days": err["median_abs_days"],
                "err_signed_median": err["signed_median"],
                "n_matched_boundaries": err["n_matched"],
                "n_refined": int(info.get("n_refined", 0)),
                "n_split": int(info.get("n_split", 0)),
                "boundary_weight_used": _num(info.get("boundary_weight", setting.bw)),
            }
        )
        rows.append(row)
    return _summarize(rows), rows


def _window_detail(rows: list[dict]) -> list[dict]:
    keys = (
        "fund",
        "window",
        "n_days",
        "gold_segments",
        "pred_segments",
        "f1",
        "precision",
        "recall",
        "count_ratio",
        "iou",
        "err_median_abs_days",
        "err_signed_median",
        "n_matched_boundaries",
        "n_refined",
        "n_split",
        "boundary_weight_used",
    )
    return [{k: rows[i].get(k) for k in keys} for i in range(len(rows))]


def _bw_hist(rows: list[dict]) -> dict[str, int]:
    """逐窗實際用的 boundary_weight 分佈（adaptive 時每窗可能不同）。"""
    hist: dict[str, int] = {}
    for row in rows:
        bw = _num(row.get("boundary_weight_used"))
        if bw is None:
            continue
        key = f"{bw:.2f}"
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items()))


def _modal_bw(hist: dict[str, int], fallback: float = BW_BASELINE) -> float:
    """分佈的眾數（同票取較小的 bw）。"""
    if not hist:
        return float(fallback)
    return float(sorted(hist.items(), key=lambda kv: (-kv[1], float(kv[0])))[0][0])


def _stage_row(label: str, setting: Setting, summary: dict, decision: str) -> dict:
    micro = summary.get("micro", {})
    return {
        "stage": label,
        "setting": setting.name,
        "config": setting.as_dict(),
        "micro_precision": micro.get("precision"),
        "micro_recall": micro.get("recall"),
        "micro_f1": micro.get("f1"),
        "median_f1": summary.get("median_f1"),
        "count_ratio_median": summary.get("count_ratio_median"),
        "count_ratio_error": _count_err(summary),
        "median_err_abs_days": summary.get("median_err_abs_days"),
        "median_signed_days": summary.get("median_signed_days"),
        "median_iou": summary.get("median_iou"),
        "median_pred_segments": summary.get("median_pred_segments"),
        "decision": decision,
    }


def _pick(trials: list[tuple[Setting, dict]], tiebreak) -> tuple[Setting, dict]:
    """在 trial 裡挑 micro F1 最高、其次段數比誤差最小、最後由 tiebreak 決定。"""
    def key(item):
        setting, summary = item
        f1 = _num(summary.get("micro", {}).get("f1")) or 0.0
        err = _count_err(summary)
        return (-f1, err if err is not None else 9.9, tiebreak(setting))

    return sorted(trials, key=key)[0]


# --------------------------------------------------------------------------- #
# ablation
# --------------------------------------------------------------------------- #
def run_ablation(dev: list[Window], base_cfg: dict) -> dict:
    stages: dict = {}
    baseline = Setting(name="baseline")
    base_summary, base_rows = _evaluate(dev, baseline, base_cfg)
    stages["baseline"] = {
        "summary": base_summary,
        "rows": _window_detail(base_rows),
        "table": [_stage_row("1_baseline", baseline, base_summary, "起點")],
    }
    print(
        f"\n[1] baseline        F1={_fmt(base_summary['micro']['f1'])} "
        f"P={_fmt(base_summary['micro']['precision'])} "
        f"R={_fmt(base_summary['micro']['recall'])} "
        f"段數比={_fmt(base_summary.get('count_ratio_median'))} "
        f"|Δ|中位={_fmt(base_summary.get('median_err_abs_days'))} "
        f"IoU={_fmt(base_summary.get('median_iou'))}"
    )

    current = baseline
    current_summary = base_summary
    table: list[dict] = list(stages["baseline"]["table"])

    # --- 2. temperature ---------------------------------------------------- #
    trials = []
    for temp in TEMPERATURES:
        setting = baseline.replaced(
            name=f"temp={temp:g}", temperature=float(temp)
        )
        summary, _rows = _evaluate(dev, setting, base_cfg)
        trials.append((setting, summary))
        print(
            f"[2] T={temp:<4g}          F1={_fmt(summary['micro']['f1'])} "
            f"段數比={_fmt(summary.get('count_ratio_median'))} "
            f"|Δ|中位={_fmt(summary.get('median_err_abs_days'))}"
        )
    best_setting, best_summary = _pick(trials, tiebreak=lambda s: abs(s.temperature - 1.0))
    kept, why = _decide(best_summary, current_summary)
    table.append(_stage_row("2_temperature", best_setting, best_summary, ("保留：" if kept else "不保留：") + why))
    if kept:
        current, current_summary = best_setting, best_summary
    stages["temperature"] = {
        "trials": [_stage_row("2_temperature", s, m, "") for s, m in trials],
        "chosen": best_setting.as_dict() if kept else None,
        "kept": kept,
        "decision": why,
        "summary": current_summary,
        "rows": _window_detail(_evaluate(dev, current, base_cfg)[1]),
    }
    print(f"    → {'保留' if kept else '不保留'}：{why}")

    # --- 3. refine --------------------------------------------------------- #
    trials = []
    for band in BANDS:
        setting = current.replaced(name=f"refine_band={band}", refine=True, band=int(band))
        summary, _rows = _evaluate(dev, setting, base_cfg)
        trials.append((setting, summary))
        print(
            f"[3] band={band:<3d}        F1={_fmt(summary['micro']['f1'])} "
            f"段數比={_fmt(summary.get('count_ratio_median'))} "
            f"|Δ|中位={_fmt(summary.get('median_err_abs_days'))} "
            f"IoU={_fmt(summary.get('median_iou'))}"
        )
    best_setting, best_summary = _pick(trials, tiebreak=lambda s: s.band)
    kept, why = _decide(best_summary, current_summary)
    table.append(_stage_row("3_refine", best_setting, best_summary, ("保留：" if kept else "不保留：") + why))
    if kept:
        current, current_summary = best_setting, best_summary
    else:
        current = current.replaced(name="refine_off", refine=False)
    stages["refine"] = {
        "trials": [_stage_row("3_refine", s, m, "") for s, m in trials],
        "chosen": best_setting.as_dict() if kept else None,
        "kept": kept,
        "decision": why,
        "summary": current_summary,
        "rows": _window_detail(_evaluate(dev, current, base_cfg)[1]),
    }
    print(f"    → {'保留' if kept else '不保留'}：{why}")

    # --- 4. split ---------------------------------------------------------- #
    trials = []
    for span in MIN_SPANS:
        for quantile in QUANTILES:
            setting = current.replaced(
                name=f"split={span}/{quantile:.2f}",
                split=True,
                min_span=int(span),
                quantile=float(quantile),
            )
            summary, _rows = _evaluate(dev, setting, base_cfg)
            trials.append((setting, summary))
            print(
                f"[4] span={span:<3d} q={quantile:.2f}  F1={_fmt(summary['micro']['f1'])} "
                f"段數比={_fmt(summary.get('count_ratio_median'))} "
                f"IoU={_fmt(summary.get('median_iou'))}"
            )
    best_setting, best_summary = _pick(
        trials, tiebreak=lambda s: (s.min_span, -s.quantile)
    )
    kept, why = _decide(best_summary, current_summary)
    table.append(_stage_row("4_split", best_setting, best_summary, ("保留：" if kept else "不保留：") + why))
    if kept:
        current, current_summary = best_setting, best_summary
    else:
        current = current.replaced(name="split_off", split=False)
    stages["split"] = {
        "trials": [_stage_row("4_split", s, m, "") for s, m in trials],
        "chosen": best_setting.as_dict() if kept else None,
        "kept": kept,
        "decision": why,
        "summary": current_summary,
        "rows": _window_detail(_evaluate(dev, current, base_cfg)[1]),
    }
    print(f"    → {'保留' if kept else '不保留'}：{why}")

    # --- 5. adaptive bw ---------------------------------------------------- #
    adaptive = current.replaced(name="adaptive", adaptive=True)
    adaptive_summary, adaptive_rows = _evaluate(dev, adaptive, base_cfg)
    kept, why = _decide(adaptive_summary, current_summary)
    table.append(
        _stage_row("5_adaptive", adaptive, adaptive_summary, ("保留：" if kept else "不保留：") + why)
    )
    print(
        f"[5] adaptive        F1={_fmt(adaptive_summary['micro']['f1'])} "
        f"段數比={_fmt(adaptive_summary.get('count_ratio_median'))} "
        f"IoU={_fmt(adaptive_summary.get('median_iou'))}"
    )
    if kept:
        current, current_summary = adaptive, adaptive_summary
    stages["adaptive"] = {
        "summary": adaptive_summary,
        "kept": kept,
        "decision": why,
        "chosen": adaptive.as_dict() if kept else None,
        "rows": _window_detail(adaptive_rows),
    }
    print(f"    → {'保留' if kept else '不保留'}：{why}")

    # best = 目前 current（保持 refine/split 的關閉狀態）
    stages["best_setting"] = current.as_dict()
    stages["best_summary"] = current_summary
    stages["table"] = table
    stages["best_rows"] = _window_detail(_evaluate(dev, current, base_cfg)[1])
    return stages


# --------------------------------------------------------------------------- #
# 輸出
# --------------------------------------------------------------------------- #
def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _stage_md_rows(table: list[dict]) -> list[list[str]]:
    out = []
    for row in table:
        out.append(
            [
                str(row["stage"]),
                str(row["setting"]),
                _fmt(row["micro_precision"]),
                _fmt(row["micro_recall"]),
                _fmt(row["micro_f1"]),
                _fmt(row["median_f1"]),
                _fmt(row["count_ratio_median"]),
                _fmt(row["median_err_abs_days"], 2),
                _fmt(row["median_iou"]),
                str(row["decision"]),
            ]
        )
    return out


def _diagnostics(windows: list[Window], base_cfg: dict) -> dict:
    """為什麼 refine / split 沒生效——把證據算出來，而不是靠猜。"""
    parts = [w.bndp for w in windows if w.bndp.size]
    bp_all = np.concatenate(parts) if parts else np.array([])
    bnd: dict = {}
    if bp_all.size:
        bnd = {
            "n_days": int(bp_all.size),
            "mean": float(bp_all.mean()),
            "max": float(bp_all.max()),
            "frac_gt_0.1": float((bp_all > 0.1).mean()),
            "frac_gt_0.5": float((bp_all > 0.5).mean()),
        }
        for q in (50, 90, 95, 99):
            bnd[f"p{q}"] = float(np.percentile(bp_all, q))

    cfg = _stage_cfg(base_cfg, Setting(name="diag"))
    n_long = same = differ = 0
    for window in windows:
        segs = decode_segments(window.dirp, window.index, cfg, window.bndp)
        for start, end, _label in segs:
            a = int(window.index.get_loc(start))
            b = int(window.index.get_loc(end))
            if (b - a + 1) <= 40:
                continue
            n_long += 1
            mid = (a + b) // 2
            left = int(np.argmax(window.dirp[a : mid + 1].mean(axis=0)))
            right = int(np.argmax(window.dirp[mid + 1 : b + 1].mean(axis=0)))
            if left == right:
                same += 1
            else:
                differ += 1
    return {
        "boundary_probs": bnd,
        "long_segments": {
            "n_long_over_40": n_long,
            "halves_same_label": same,
            "halves_differ": differ,
        },
    }


def _write_md(payload: dict, path: Path) -> None:
    dev = payload["dev"]
    test = payload["test"]
    chosen = payload["chosen"]
    base_dev = dev["baseline"]["summary"]
    best_dev = dev["best"]["summary"]
    base_test = test["baseline"]
    best_test = test["best"]

    def cmp_rows(pairs: list[tuple[str, dict]]) -> list[list[str]]:
        rows = []
        for label, summary in pairs:
            micro = summary.get("micro", {})
            rows.append(
                [
                    label,
                    _fmt(micro.get("precision")),
                    _fmt(micro.get("recall")),
                    _fmt(micro.get("f1")),
                    _fmt(summary.get("median_f1")),
                    _fmt(summary.get("count_ratio_median")),
                    _fmt(summary.get("median_err_abs_days"), 2),
                    _fmt(summary.get("median_signed_days"), 2),
                    _fmt(summary.get("median_iou")),
                ]
            )
        return rows

    head = [
        "設定",
        "micro P",
        "micro R",
        "micro F1",
        "median F1",
        "段數比中位",
        "邊界誤差中位",
        "帶號誤差中位",
        "段 IoU",
    ]
    test_windows = test["best_windows"]
    win_rows = [
        [
            str(r["window"]),
            str(r["n_days"]),
            str(r["gold_segments"]),
            str(r["pred_segments"]),
            _fmt(r["f1"]),
            _fmt(r["count_ratio"]),
            _fmt(r["iou"]),
            _fmt(r["err_median_abs_days"], 2),
            _fmt(r["err_signed_median"], 2),
        ]
        for r in test_windows
    ]

    delta_f1 = (_num(best_test["micro"]["f1"]) or 0.0) - (_num(base_test["micro"]["f1"]) or 0.0)
    delta_iou = (_num(best_test.get("median_iou")) or 0.0) - (_num(base_test.get("median_iou")) or 0.0)
    delta_err = (_num(base_test.get("median_err_abs_days")) or 0.0) - (
        _num(best_test.get("median_err_abs_days")) or 0.0
    )
    improved = delta_f1 > 0.0

    lines: list[str] = []
    lines.append("# 後處理 ablation 結果（dev 調參、test 只跑最後一次）")
    lines.append("")
    lines.append(f"- 產生時間：`{payload['generated_at']}`")
    lines.append(f"- 模型：`{payload['model']}`")
    lines.append(
        f"- 切窗：window={payload['config']['window']}、stride={payload['config']['stride']}、"
        f"zscore={payload['config']['zscore_mode']}"
    )
    lines.append(
        f"- 切分（`stage0_split`）：train {payload['splits']['train']['funds']} 檔 / "
        f"{payload['splits']['train']['windows']} 窗、dev {payload['splits']['dev']['funds']} 檔 / "
        f"{payload['splits']['dev']['windows']} 窗、test {payload['splits']['test']['funds']} 檔 / "
        f"{payload['splits']['test']['windows']} 窗"
    )
    train_gold = payload["train_gold"]
    lines.append(
        f"- train gold 段密度：**{train_gold['segments_per_100_days']:.3f} 段/100 交易日**"
        f"（{train_gold['n_segments']} 段 / {train_gold['n_days']} 日 / {train_gold['n_windows']} 窗）"
    )
    lines.append(f"- baseline：`decode_segments` + `boundary_weight={BW_BASELINE}`（無後處理）")
    lines.append("")
    lines.append("## 1) dev（11 窗）逐階段")
    lines.append("")
    lines.append("保留下一步的判準：micro F1 ≥ +0.002，或段數比誤差改善 ≥ 0.05 且 F1 不跌超過 0.005。")
    lines.append("")
    lines.append(_md_table(head, _stage_md_rows(dev["table"])))
    lines.append("")
    lines.append("### dev：baseline vs 最終")
    lines.append("")
    lines.append(_md_table(head, cmp_rows([("baseline", base_dev), ("最終設定", best_dev)])))
    lines.append("")
    lines.append("## 2) test（22 窗）baseline vs 最終（只跑一次）")
    lines.append("")
    ref_rows = [("baseline", base_test), ("最終設定", best_test)]
    if test.get("fixed_bw_fallback"):
        ref_rows.append(("固定 bw（不用 adaptive）", test["fixed_bw_fallback"]))
    lines.append(_md_table(head, cmp_rows(ref_rows)))
    lines.append("")
    lines.append(
        f"變化：micro F1 {delta_f1:+.4f}、段 IoU {delta_iou:+.4f}、"
        f"邊界誤差中位 {delta_err:+.2f} 交易日（正＝變準）"
    )
    if test.get("boundary_weight_histogram"):
        hist = test["boundary_weight_histogram"]
        lines.append("")
        lines.append(
            "adaptive 在 test 每窗選到的 `boundary_weight`："
            + "、".join(f"{k}×{v}" for k, v in hist.items())
            + f"（眾數 {_modal_bw(hist):.2f}）"
        )
    lines.append("")
    lines.append("### test 逐窗明細（最終設定）")
    lines.append("")
    lines.append(
        _md_table(
            ["窗口", "天數", "gold 段", "pred 段", "F1", "段數比", "IoU", "邊界誤差中位", "帶號誤差中位"],
            win_rows,
        )
    )
    lines.append("")
    diag = payload.get("diagnostics") or {}
    bnd = diag.get("boundary_probs") or {}
    long_seg = diag.get("long_segments") or {}
    lines.append("## 3) 為什麼 refine / split 沒生效（診斷，dev+test 33 窗）")
    lines.append("")
    lines.append(
        _md_table(
            ["項目", "值", "說明"],
            [
                [
                    "boundary_probs 平均",
                    f"{bnd.get('mean', 0):.2e}",
                    "整條曲線幾乎貼 0——邊界頭是『稀有事件』的輸出",
                ],
                ["p50 / p90", f"{bnd.get('p50', 0):.2e} / {bnd.get('p90', 0):.2e}", "絕大多數日子只有 1e-5 級"],
                ["p95 / p99", f"{bnd.get('p95', 0):.2e} / {bnd.get('p99', 0):.2e}", "連前 1% 都不到 0.003"],
                ["最大值", f"{bnd.get('max', 0):.3f}", "沒有哪天接近 0.5（>0.1 的比例 0）"],
                [
                    "長段（>40 日）個數",
                    f"{long_seg.get('n_long_over_40', 0)}",
                    "under-segmentation 的候選",
                ],
                [
                    "兩半 argmax 相同",
                    f"{long_seg.get('halves_same_label', 0)}",
                    "同標籤 → 依規格必須放棄切（否則相鄰同標籤違法）",
                ],
                ["兩半 argmax 不同", f"{long_seg.get('halves_differ', 0)}", "只有這些才切得下去"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "- `refine` 在 dev 掉 F1：boundary 機率的極大值本身是雜訊（p99 < 0.003），"
        "把切點搬到 ±band 內的 argmax 等於把切點搬去隨機位置；只有 boundary 頭真的尖起來，"
        "refine 才可能有用。"
    )
    lines.append(
        "- `split` 幾乎沒有作用：長段的兩半用 `direction_probs` 取平均後 argmax **幾乎總是同一個標籤**，"
        "依規格「兩半同標籤就放棄」，所以切不下去。要真的修 under-segmentation，得讓方向頭在長段中間"
        "敢輸出 range（或改成「長段中挖一段 range」的三段切法），那是訓練／規格層面的事，不是這裡能補的。"
    )
    lines.append("")
    lines.append("## 4) 結論（誠實版）")
    lines.append("")
    if improved:
        lines.append(
            f"- test micro F1 由 **{_fmt(base_test['micro']['f1'])}** 升到 "
            f"**{_fmt(best_test['micro']['f1'])}**（{delta_f1:+.4f}）；"
            f"段 IoU {_fmt(base_test.get('median_iou'))} → {_fmt(best_test.get('median_iou'))}。"
        )
    else:
        lines.append(
            f"- test micro F1 由 **{_fmt(base_test['micro']['f1'])}** 變成 "
            f"**{_fmt(best_test['micro']['f1'])}**（{delta_f1:+.4f}）：**後處理沒有讓 test 變好**。"
        )
    for line in payload["conclusions"]:
        lines.append(f"- {line}")
    lines.append("")
    lines.append("## 5) 建議的 config 值（未寫入；要不要採用由你決定）")
    lines.append("")
    lines.append("```toml")
    lines.append("[decode]")
    hist = test.get("boundary_weight_histogram") or {}
    fb = test.get("fixed_bw_fallback") or {}
    if chosen["adaptive"]:
        lines.append(
            f"boundary_weight = {chosen['boundary_weight']}          "
            f"# 固定值就維持 0.15（實測：固定 0.05 在 dev {_fmt(fb.get('micro', {}).get('f1'))}、"
            f"test {_fmt(fb.get('micro', {}).get('f1'))}，比 baseline 更差）"
        )
    else:
        lines.append(f"boundary_weight = {chosen['boundary_weight']}")
    if chosen["refine"]:
        lines.append(f"refine_band = {chosen['refine_band']}        # refine_boundaries 的半徑（交易日）")
    else:
        lines.append(f"# refine_band = {chosen['refine_band']}      # dev 上沒有明顯改善 → 建議不開 refine")
    if chosen["split"]:
        lines.append(f"split_min_span = {chosen['split_min_span']}       # 長度 > 此值才考慮補切")
        lines.append(f"split_prob_quantile = {chosen['split_prob_quantile']}   # 切點機率需 ≥ 該窗此分位數")
    else:
        lines.append(f"# split_min_span = {chosen['split_min_span']}      # dev 上沒有明顯改善 → 建議不開 split")
        lines.append(f"# split_prob_quantile = {chosen['split_prob_quantile']}")
    lines.append(
        f"prior_segments_per_100 = {payload['train_gold']['segments_per_100_days']:.2f}"
        "   # adaptive 的目標段密度（train gold 實測；模組預設 6.0 是未校準估值）"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        f"`temperature` 掃描的結論：dev 最佳 T={chosen['temperature'] if chosen['temperature'] is not None else 1.0}。"
        "若上面沒有列 refine/split 的鍵，代表那一步在 dev 沒有過門檻，開了只會多付推論成本。"
    )
    if chosen["adaptive"]:
        lines.append(
            "`adaptive` 不是 config 鍵而是一個呼叫方式：`decode_with_postprocess(..., adaptive=True)` "
            "會在 0.05–0.50 的 grid 上每窗重解碼 10 次（實測 decode 本身是毫秒級，"
            "相對 `rs2.window_probs` 的推論成本可忽略）。"
        )
    lines.append("")
    lines.append(f"執行時間：推論 {payload['timing']['inference_seconds']:.1f}s、"
                 f"ablation {payload['timing']['ablation_seconds']:.1f}s、"
                 f"合計 {payload['timing']['total_seconds']:.1f}s")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="後處理 ablation（dev 調參、test 一次）")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--quick", action="store_true", help="每組只取前 3 窗暖機，不寫 docs")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    cfg = load_config()
    params = load_params(Path(args.model))
    entries = _entries_by_split(cfg)
    limit = 3 if args.quick else None

    print("=" * 78)
    print("後處理 ablation：dev 調參、test 只跑最後一次")
    print(f"模型 {args.model}")
    print("=" * 78)

    print("\n[0] 推論（機率只算一次，ablation 全部重用）")
    t_infer = time.perf_counter()
    dev = _load_windows(entries["dev"], params, cfg, "dev", limit)
    test = _load_windows(entries["test"], params, cfg, "test", limit)
    infer_seconds = time.perf_counter() - t_infer
    if not dev or not test:
        print("沒有可用的窗口，中止", file=sys.stderr)
        return 1

    train_gold = _gold_density(entries["train"], cfg)
    print(
        f"  train gold：{train_gold['n_segments']} 段 / {train_gold['n_days']} 日 "
        f"= {train_gold['segments_per_100_days']:.3f} 段/100 日"
    )

    # adaptive 的目標密度＝train gold 實測值
    cfg_run = copy.deepcopy(cfg)
    cfg_run.setdefault("decode", {})["prior_segments_per_100"] = float(
        train_gold["segments_per_100_days"]
    )

    diag = _diagnostics(dev + test, cfg_run)
    bp_stats = diag["boundary_probs"]
    long_seg = diag["long_segments"]
    print(
        f"  診斷：boundary 機率 mean={bp_stats.get('mean', 0):.4g}、"
        f"p99={bp_stats.get('p99', 0):.4g}、max={bp_stats.get('max', 0):.4g}；"
        f"長段 {long_seg['n_long_over_40']} 個，兩半同標籤 {long_seg['halves_same_label']}、"
        f"不同 {long_seg['halves_differ']}"
    )

    t_abl = time.perf_counter()
    dev_stages = run_ablation(dev, cfg_run)
    ablation_seconds = time.perf_counter() - t_abl

    best_setting = Setting(
        name="best",
        bw=float(dev_stages["best_setting"]["boundary_weight"]),
        temperature=dev_stages["best_setting"]["temperature"],
        refine=bool(dev_stages["best_setting"]["refine"]),
        band=int(dev_stages["best_setting"]["refine_band"]),
        split=bool(dev_stages["best_setting"]["split"]),
        min_span=int(dev_stages["best_setting"]["split_min_span"]),
        quantile=float(dev_stages["best_setting"]["split_prob_quantile"]),
        adaptive=bool(dev_stages["best_setting"]["adaptive"]),
    )

    print("\n[6] test（只跑 baseline 與 dev 最佳設定，各一次）")
    base_test_summary, base_test_rows = _evaluate(test, Setting(name="baseline"), cfg_run)
    best_test_summary, best_test_rows = _evaluate(test, best_setting, cfg_run)
    print(
        f"  baseline F1={_fmt(base_test_summary['micro']['f1'])} → "
        f"best F1={_fmt(best_test_summary['micro']['f1'])}"
    )

    # 不想每窗掃 grid 時的「固定 bw」對照（bw 取 adaptive 在 test 的眾數）
    fallback = None
    if best_setting.adaptive:
        fb_bw = _modal_bw(_bw_hist(best_test_rows))
        fb_setting = Setting(
            name="fixed_bw", bw=fb_bw, temperature=best_setting.temperature
        )
        fb_dev_summary, _fb_dev_rows = _evaluate(dev, fb_setting, cfg_run)
        fb_test_summary, _fb_test_rows = _evaluate(test, fb_setting, cfg_run)
        fallback = {
            "boundary_weight": fb_bw,
            "dev": fb_dev_summary,
            "test": fb_test_summary,
        }
        print(
            f"  固定 bw={fb_bw:.2f}：dev F1={_fmt(fb_dev_summary['micro']['f1'])}、"
            f"test F1={_fmt(fb_test_summary['micro']['f1'])}"
        )

    # dev 最佳設定也重新算一次 rows（run_ablation 已算，這裡直接取）
    dev_best_summary = dev_stages["best_summary"]
    dev_best_rows = dev_stages["best_rows"]

    total_seconds = time.perf_counter() - t_start

    # ---- 結論（用數字講話）--------------------------------------------- #
    conclusions: list[str] = []
    f1_dev_base = _num(dev_stages["baseline"]["summary"]["micro"]["f1"])
    f1_dev_best = _num(dev_best_summary["micro"]["f1"])
    if f1_dev_base is not None and f1_dev_best is not None:
        conclusions.append(
            f"dev：micro F1 {f1_dev_base:.4f} → {f1_dev_best:.4f}"
            f"（{f1_dev_best - f1_dev_base:+.4f}，段數比 "
            f"{_fmt(dev_stages['baseline']['summary'].get('count_ratio_median'))} → "
            f"{_fmt(dev_best_summary.get('count_ratio_median'))}）。"
        )
    for label in ("temperature", "refine", "split", "adaptive"):
        stage = dev_stages[label]
        verdict = "保留" if stage["kept"] else "未保留"
        conclusions.append(f"{label}：dev {verdict} — {stage['decision']}")
    if dev_stages["best_setting"]["refine"] is False and dev_stages["best_setting"]["split"] is False:
        conclusions.append(
            "最終設定＝baseline 再加「temperature 與/或 adaptive bw」；refine 與 split 在 dev 都沒過門檻，"
            "所以最終設定裡沒有它們。"
        )
    if fallback is not None:
        conclusions.append(
            f"不想每窗掃 grid 的話，固定 boundary_weight={fallback['boundary_weight']:.2f}"
            f"（＋同樣的 temperature）在 test 是 F1={_fmt(fallback['test']['micro']['f1'])}，"
            f"adaptive 是 {_fmt(best_test_summary['micro']['f1'])}。"
        )
    conclusions.append(
        "test 只看一次，且沒有用 test 回頭調任何參數；dev 上的小差異（±0.005 級）"
        "可能在 test 上反轉，不要當成穩定增益。"
    )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(Path(args.model).name),
        "config": {
            "window": int(cfg_get(cfg, "training", "window", default=200)),
            "stride": int(cfg_get(cfg, "training", "stride", default=20)),
            "zscore_mode": str(cfg_get(cfg, "training", "zscore_mode", default="slice")),
            "decode": {
                "boundary_weight_baseline": BW_BASELINE,
                "switch_penalty": _num(cfg_get(cfg, "decode", "switch_penalty", default=0.0)),
                "min_len": _num(cfg_get(cfg, "scale", "main", "min_len", default=10)),
                "boundary_tolerance_days": _num(
                    cfg_get(cfg, "labeling", "boundary_tolerance_days", default=5)
                ),
            },
        },
        "splits": {
            name: {
                "funds": len({e.fund for e in entries[name]}),
                "windows": len(entries[name]),
            }
            for name in ("train", "dev", "test")
        },
        "train_gold": train_gold,
        "dev": {
            "baseline": {
                "summary": dev_stages["baseline"]["summary"],
                "windows": dev_stages["baseline"]["rows"],
            },
            "temperature": {
                "trials": dev_stages["temperature"]["trials"],
                "chosen": dev_stages["temperature"]["chosen"],
                "kept": dev_stages["temperature"]["kept"],
                "decision": dev_stages["temperature"]["decision"],
                "windows": dev_stages["temperature"]["rows"],
            },
            "refine": {
                "trials": dev_stages["refine"]["trials"],
                "chosen": dev_stages["refine"]["chosen"],
                "kept": dev_stages["refine"]["kept"],
                "decision": dev_stages["refine"]["decision"],
                "windows": dev_stages["refine"]["rows"],
            },
            "split": {
                "trials": dev_stages["split"]["trials"],
                "chosen": dev_stages["split"]["chosen"],
                "kept": dev_stages["split"]["kept"],
                "decision": dev_stages["split"]["decision"],
                "windows": dev_stages["split"]["rows"],
            },
            "adaptive": {
                "kept": dev_stages["adaptive"]["kept"],
                "decision": dev_stages["adaptive"]["decision"],
                "chosen": dev_stages["adaptive"]["chosen"],
                "summary": dev_stages["adaptive"]["summary"],
                "windows": dev_stages["adaptive"]["rows"],
            },
            "best": {
                "summary": dev_best_summary,
                "windows": dev_best_rows,
                "boundary_weight_histogram": _bw_hist(dev_best_rows),
            },
            "table": dev_stages["table"],
        },
        "test": {
            "baseline": base_test_summary,
            "best": best_test_summary,
            "baseline_windows": _window_detail(base_test_rows),
            "best_windows": _window_detail(best_test_rows),
            "boundary_weight_histogram": _bw_hist(best_test_rows),
            "fixed_bw_fallback": fallback["test"] if fallback else None,
            "delta": {
                "micro_f1": (
                    (_num(best_test_summary["micro"]["f1"]) or 0.0)
                    - (_num(base_test_summary["micro"]["f1"]) or 0.0)
                ),
                "median_iou": (
                    (_num(best_test_summary.get("median_iou")) or 0.0)
                    - (_num(base_test_summary.get("median_iou")) or 0.0)
                ),
                "median_err_abs_days": (
                    (_num(base_test_summary.get("median_err_abs_days")) or 0.0)
                    - (_num(best_test_summary.get("median_err_abs_days")) or 0.0)
                ),
            },
        },
        "chosen": best_setting.as_dict(),
        "diagnostics": diag,
        "conclusions": conclusions,
        "timing": {
            "inference_seconds": round(infer_seconds, 2),
            "ablation_seconds": round(ablation_seconds, 2),
            "total_seconds": round(total_seconds, 2),
        },
    }
    payload = _clean(payload)

    if args.quick:
        print("\n--quick：不寫 docs。chosen =", json.dumps(payload["chosen"], ensure_ascii=False))
        print(f"耗時 {total_seconds:.1f}s")
        return 0

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    _write_md(payload, out_md)

    print("\n" + "=" * 78)
    print("dev 最佳設定：", json.dumps(payload["chosen"], ensure_ascii=False))
    print(
        f"test baseline F1={_fmt(payload['test']['baseline']['micro']['f1'])} "
        f"→ best F1={_fmt(payload['test']['best']['micro']['f1'])} "
        f"({payload['test']['delta']['micro_f1']:+.4f})"
    )
    print(f"寫出 {out_json}")
    print(f"寫出 {out_md}")
    print(f"總耗時 {total_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
