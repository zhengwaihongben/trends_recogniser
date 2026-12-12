"""邊界頭四項升級的對照實驗（訓練層，切分固定、解碼固定）。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 scripts\\experiment_bnd.py

    # 常用參數
    --groups baseline,sigma075        # 只跑指定組（逗號分隔）
    --seeds 0,1                       # 多個種子（每組每種子各重訓一次）
    --epochs 80                       # 正式表用 80（預設）
    --max-steps 200                   # 快速試跑用；正式表不要給
    --skip-train-eval                 # 不對 train 切分解碼（省時間，train F1 留空）
    --out docs/bnd_experiment.json    # JSON 位置（.md 同名）

設計原則（誠實量測）
--------------------
* 切分、資料、解碼全部固定：``stage0_split`` 的 train/dev/test、``build_dataset``
  的 window/stride/zscore、``decode.boundary_weight=0.15``。
* 每組都**從頭重訓**；dev 只用來看方向，test 每組只跑一次，不做任何 test 選型。
* 只有 ``[model]`` 的四項開關（``bnd_target_sigma`` / ``bnd_loss`` /
  ``bnd_local_feats`` / ``offset_aux_weight``）在組間不同，其餘超參數一致。
* 對照組（baseline）就是現行預設；「雜訊級」的判準寫在輸出的 md 裡，不美化。

量測欄位
--------
dev/test/train 各切分都給：micro P/R/F1、median（逐窗）F1、段數比中位、
配對後邊界誤差（``eval.match_boundaries``，正＝預測偏晚）、段 IoU
（``postprocess.segment_iou``，逐類逐日 IoU 平均）、tp/fp/fn、n_matched。
另外記訓練秒數、參數量、optimizer 步數、stop_reason。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import baseline as bl  # noqa: E402
from trendseg.dataio import (  # noqa: E402
    cfg_get,
    load_config,
    load_window_nav,
)
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import (  # noqa: E402
    aggregate,
    boundary_positions,
    evaluate_window,
    match_boundaries,
    segments_from_labels,
)
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import PARAM_KEYS  # noqa: E402
from trendseg.postprocess import segment_iou  # noqa: E402
from trendseg.train import TRAIN_ENV_VAR, TrainConfig, train_loop  # noqa: E402
from trendseg.train_data import build_dataset  # noqa: E402

import scripts.run_stage2 as rs2  # noqa: E402  （重用同一套切片/推論/彙總）

SPLITS = ("dev", "test", "train")

#: 固定超參數（與官方 run 相同；組間只動 [model] 的四項開關）。
FIXED = {
    "hidden": 64,
    "epochs": 80,
    "lr": 0.001,
    "batch_size": 16,
    "weight_decay": 1e-4,
    "patience": 8,
    "bnd_weight": 0.1,
    "boundary_weight": 0.15,
    "min_len": 10,
}

#: 實驗組：key → (顯示名稱, 寫進 [model] 的覆寫)。
GROUPS: list[dict] = [
    {
        "key": "baseline",
        "label": "baseline（全預設＝現行）",
        "model": {},
    },
    {
        "key": "sigma075",
        "label": "軟標籤 σ=0.75",
        "model": {"bnd_target_sigma": 0.75},
    },
    {
        "key": "sigma10",
        "label": "軟標籤 σ=1.0",
        "model": {"bnd_target_sigma": 1.0},
    },
    {
        "key": "tversky",
        "label": "Tversky α=0.3/β=0.7",
        "model": {"bnd_loss": "tversky", "tversky_alpha": 0.3, "tversky_beta": 0.7},
    },
    {
        "key": "local075",
        "label": "local feats + σ=0.75",
        "model": {"bnd_local_feats": True, "bnd_target_sigma": 0.75},
    },
    {
        "key": "local075_off",
        "label": "local feats + σ=0.75 + offset aux 0.1",
        "model": {
            "bnd_local_feats": True,
            "bnd_target_sigma": 0.75,
            "offset_aux_weight": 0.1,
        },
    },
]
GROUP_BY_KEY = {g["key"]: g for g in GROUPS}

#: 判讀門檻（寫進 md，選型與結論都用同一套）。
NOISE_F1 = 0.010  # |Δtest F1| < 0.010 → 雜訊級
USEFUL_F1 = 0.015  # Δtest F1 >= 0.015 才算有用（單邊）


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _num(value):
    """nan/None/inf → None，其餘 float（JSON 友善）。"""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    return statistics.median(clean) if clean else None


def _fmt(value, digits: int = 3, width: int = 7) -> str:
    v = _num(value)
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.{digits}f}"


def _delta(new, old):
    a, b = _num(new), _num(old)
    return None if a is None or b is None else a - b


def _n_params(params) -> int:
    return int(sum(int(np.asarray(params[key]).size) for key in params))


# --------------------------------------------------------------------------- #
# 解碼 + 評估（固定 boundary_weight，另外算邊界誤差與段 IoU）
# --------------------------------------------------------------------------- #
def _row(entry, index, res: dict, pred_segs, gold_df) -> dict:
    """一窗一列；在 ``rs2._row`` 之上補邊界誤差與段 IoU。"""
    row = rs2._row("dir_boundary_w015", entry, index, res)
    gold_segs = segments_from_labels(gold_df)
    tol = 5
    pred_pos = boundary_positions(pred_segs, index) if len(index) else np.array([], np.int64)
    gold_pos = boundary_positions(gold_segs, index) if len(index) else np.array([], np.int64)
    matches = match_boundaries(pred_pos, gold_pos, tol)
    dists = [int(m["dist"]) for m in matches]
    signed = [int(m["pred"]) - int(m["gold"]) for m in matches]
    row["bnd_tol_days"] = tol
    row["n_matched"] = int(len(matches))
    row["n_pred_bnd"] = int(len(pred_pos))
    row["n_gold_bnd"] = int(len(gold_pos))
    row["bnd_err_median"] = _median(dists)
    row["bnd_err_mean"] = float(np.mean(dists)) if dists else None
    row["bnd_err_p90"] = float(np.percentile(dists, 90)) if dists else None
    row["bnd_signed_median"] = _median(signed)
    row["iou"] = _num(segment_iou(pred_segs, gold_segs, index))
    return row


def evaluate_split(params, entries, cfg: dict) -> dict:
    """跑一個切分的所有窗口，回 ``{"summary": {...}, "rows": [...], "failed": [...]}``。"""
    rows: list[dict] = []
    failed: list[dict] = []
    for entry in entries:
        try:
            nav_df = load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
            index = nav_df.index
            gold_df = load_labels(entry.path)
            dir_probs, bnd_probs = rs2.window_probs(params, nav_df, cfg)
            pred = decode_segments(dir_probs, index, cfg, bnd_probs)
            res = evaluate_window(index, pred, gold_df, cfg)
            rows.append(_row(entry, index, res, pred, gold_df))
        except Exception as exc:  # noqa: BLE001 - 單窗失敗不該炸掉整批
            failed.append(
                {
                    "window": entry.path.stem,
                    "fund": entry.fund,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  [skip] {entry.path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)

    summary = rs2._summarize(rows)
    summary["windows"] = int(len(rows))
    summary["failed"] = int(len(failed))
    summary["n_boundaries"] = int(sum(r.get("n_gold_bnd") or 0 for r in rows))
    summary["bnd_err_median"] = _median([r["bnd_err_median"] for r in rows])
    summary["bnd_err_mean"] = _median([r["bnd_err_mean"] for r in rows])
    summary["bnd_signed_median"] = _median([r["bnd_signed_median"] for r in rows])
    summary["iou_median"] = _median([r["iou"] for r in rows])
    summary["iou_mean"] = (
        float(np.mean([r["iou"] for r in rows if _num(r["iou"]) is not None]))
        if any(_num(r["iou"]) is not None for r in rows)
        else None
    )
    summary["n_matched"] = int(sum(r.get("n_matched") or 0 for r in rows))
    return {"summary": summary, "rows": rows, "failed": failed}


# --------------------------------------------------------------------------- #
# 單組 × 單種子
# --------------------------------------------------------------------------- #
def group_cfg(base_cfg: dict, group: dict, seed: int, epochs: int) -> dict:
    """把固定超參 + 這組的 [model] 覆寫套到一份深拷貝設定上。"""
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("model", {})
    cfg["model"].update(
        {
            "hidden": FIXED["hidden"],
            "bnd_weight": FIXED["bnd_weight"],
        }
    )
    cfg["model"].update(group["model"])
    cfg.setdefault("train", {}).update(
        {
            "epochs": int(epochs),
            "lr": FIXED["lr"],
            "batch_size": FIXED["batch_size"],
            "weight_decay": FIXED["weight_decay"],
            "patience": FIXED["patience"],
            "seed": int(seed),
        }
    )
    cfg.setdefault("decode", {})["boundary_weight"] = FIXED["boundary_weight"]
    cfg.setdefault("scale", {}).setdefault("main", {})["min_len"] = FIXED["min_len"]
    return cfg


def run_one(
    group: dict,
    seed: int,
    *,
    ds: dict,
    split: dict,
    by_split: dict,
    base_cfg: dict,
    epochs: int,
    max_steps,
    skip_train_eval: bool,
    quiet: bool,
) -> dict:
    """跑「一組 × 一種子」：重訓 → 存檔（不寫檔）→ dev/test/train 解碼。"""
    cfg = group_cfg(base_cfg, group, seed, epochs)
    train_ds = rs2.subset_by_funds(ds, split["train"])
    tcfg = TrainConfig.from_cfg(cfg)
    tcfg.seed = int(seed)
    tcfg.hidden = int(FIXED["hidden"])
    tcfg.epochs = int(epochs)

    log = (lambda *_a, **_k: None) if quiet else print
    t0 = time.perf_counter()
    result = train_loop(
        train_ds,
        tcfg,
        allow_training=True,
        log=log,
        max_steps=max_steps,
        cfg=cfg,
    )
    train_seconds = time.perf_counter() - t0
    params = result["params"]

    per_split = {}
    for name in SPLITS:
        if name == "train" and skip_train_eval:
            per_split[name] = None
            continue
        per_split[name] = evaluate_split(params, by_split[name], cfg)

    return {
        "seed": int(seed),
        "model_cfg": dict(group["model"]),
        "model_config": {
            "hidden": int(FIXED["hidden"]),
            "epochs": int(epochs),
            "lr": FIXED["lr"],
            "batch_size": FIXED["batch_size"],
            "weight_decay": FIXED["weight_decay"],
            "bnd_weight": FIXED["bnd_weight"],
            "patience": FIXED["patience"],
            "hidden_bnd_in": int(np.asarray(params["bnd_w"]).shape[0]),
            "boundary_weight": FIXED["boundary_weight"],
            "n_params": _n_params(params),
            "param_keys": list(PARAM_KEYS),
        },
        "n_train_samples": int(np.asarray(train_ds["X"]).shape[0]),
        "train_seconds": round(float(train_seconds), 2),
        "n_steps": int(result["n_steps"]),
        "best_loss": _num(result["best_loss"]),
        "stop_reason": result["stop_reason"],
        "history_tail": result["history"][-3:],
        "splits": per_split,
    }


# --------------------------------------------------------------------------- #
# 跨種子彙總與判讀
# --------------------------------------------------------------------------- #
_METRIC_KEYS = (
    "f1",
    "precision",
    "recall",
    "count_ratio",
    "bnd_err_median",
    "bnd_signed_median",
    "iou_median",
)


def _micro(summary: dict, key: str):
    micro = summary.get("micro") or {}
    return _num(micro.get(key))


def _avg_split(runs: list[dict], split: str) -> dict:
    """把同一組的多個種子在同一 split 上取平均（micro P/R/F1 + 各中位數）。"""
    picked = [r["splits"][split]["summary"] for r in runs if r["splits"].get(split)]
    if not picked:
        return {}
    out = {
        "seeds": len(picked),
        "micro_precision": _median([_micro(s, "precision") for s in picked]),
        "micro_recall": _median([_micro(s, "recall") for s in picked]),
        "micro_f1": _median([_micro(s, "f1") for s in picked]),
        "median_f1": _median([s.get("median_f1") for s in picked]),
        "count_ratio": _median([s.get("median_count_ratio") for s in picked]),
        "bnd_err_median": _median([s.get("bnd_err_median") for s in picked]),
        "bnd_signed_median": _median([s.get("bnd_signed_median") for s in picked]),
        "iou_median": _median([s.get("iou_median") for s in picked]),
        "merge_error": _median([s.get("median_direction_rate") for s in picked]),
        "windows": int(picked[0].get("windows") or 0),
        "n_boundaries": int(picked[0].get("n_boundaries") or 0),
        "n_matched": int(picked[0].get("n_matched") or 0),
        "tp": int(sum((s.get("micro") or {}).get("tp") or 0 for s in picked)),
        "fp": int(sum((s.get("micro") or {}).get("fp") or 0 for s in picked)),
        "fn": int(sum((s.get("micro") or {}).get("fn") or 0 for s in picked)),
    }
    # 跨種子離散度：micro F1 的極差（只有一個種子時為 None）
    f1s = [_micro(s, "f1") for s in picked]
    f1s = [v for v in f1s if v is not None]
    out["micro_f1_spread"] = (max(f1s) - min(f1s)) if len(f1s) > 1 else None
    return out


def _verdict(delta_test_f1, delta_test_recall, delta_err):
    """單組判讀：只看 test 相對 baseline 的變化，配上明確門檻。"""
    f1 = _num(delta_test_f1)
    if f1 is None:
        return "無效（test 沒有可比數據）", "no_data"
    if f1 <= -NOISE_F1:
        return f"無效（test F1 {f1:+.4f}，低於雜訊下限 {NOISE_F1:.3f}）", "worse"
    if abs(f1) < NOISE_F1:
        extra = ""
        rec = _num(delta_test_recall)
        err = _num(delta_err)
        if rec is not None and rec >= 0.02:
            extra += f"，但 recall {rec:+.4f}（少漏切）"
        if err is not None and err <= -0.25:
            extra += f"，邊界誤差中位 {err:+.2f} 日（更準）"
        return f"雜訊級（test F1 {f1:+.4f}，|Δ| < {NOISE_F1:.3f}）{extra}", "noise"
    if f1 >= USEFUL_F1:
        return f"有效（test F1 {f1:+.4f} ≥ {USEFUL_F1:.3f}）", "useful"
    return f"弱正向（test F1 {f1:+.4f}，介於雜訊與有效門檻之間）", "weak"


def summarize_group(key: str, runs: list[dict], base_test: dict, base_dev: dict) -> dict:
    label = GROUP_BY_KEY[key]["label"]
    avg = {}
    for split in SPLITS:
        block = _avg_split(runs, split)
        if block:
            if split == "dev" and base_dev:
                block["delta_vs_baseline"] = {
                    "micro_f1": _delta(block["micro_f1"], base_dev.get("micro_f1")),
                    "micro_recall": _delta(
                        block["micro_recall"], base_dev.get("micro_recall")
                    ),
                }
            if split == "test" and base_test:
                block["delta_vs_baseline"] = {
                    "micro_f1": _delta(block["micro_f1"], base_test.get("micro_f1")),
                    "micro_precision": _delta(
                        block["micro_precision"], base_test.get("micro_precision")
                    ),
                    "micro_recall": _delta(
                        block["micro_recall"], base_test.get("micro_recall")
                    ),
                    "count_ratio": _delta(block["count_ratio"], base_test.get("count_ratio")),
                    "bnd_err_median": _delta(
                        block["bnd_err_median"], base_test.get("bnd_err_median")
                    ),
                    "iou_median": _delta(block["iou_median"], base_test.get("iou_median")),
                }
        avg[split] = block

    test = avg.get("test") or {}
    delta = (test.get("delta_vs_baseline") or {}) if test else {}
    if key == "baseline":
        verdict, kind = "對照組（基準）", "baseline"
    else:
        verdict, kind = _verdict(
            delta.get("micro_f1"),
            delta.get("micro_recall"),
            delta.get("bnd_err_median"),
        )
    return {
        "key": key,
        "label": label,
        "model_cfg": dict(GROUP_BY_KEY[key]["model"]),
        "avg": avg,
        "verdict": verdict,
        "kind": kind,
        "train_seconds": _median([r["train_seconds"] for r in runs]),
        "n_steps": int(_median([r["n_steps"] for r in runs]) or 0),
        "n_params": int(runs[0]["model_config"]["n_params"]),
        "runs": runs,
    }


# --------------------------------------------------------------------------- #
# 輸出
# --------------------------------------------------------------------------- #
def _recommendation(groups: list[dict]) -> dict:
    """依 test micro F1 選最佳組；跟雜訊分不開就誠實建議維持現狀。"""
    base = next((g for g in groups if g["key"] == "baseline"), None)
    base_test = (base["avg"].get("test") or {}) if base else {}
    base_f1 = _num(base_test.get("micro_f1"))
    if base is None:
        # 並行跑實驗時，單一組的行程沒有 baseline 可比 —— 只做絕對排名，不下結論。
        scored = [
            (g, _num((g["avg"].get("test") or {}).get("micro_f1"))) for g in groups
        ]
        scored = [(g, f1) for g, f1 in scored if f1 is not None]
        scored.sort(key=lambda item: item[1], reverse=True)
        return {
            "choice": "n/a（本次沒有 baseline，無法計算 delta）",
            "model_cfg": {},
            "rationale": "這是單組或缺少 baseline 的行程；delta 與建議要等合併後的完整表。",
            "ranking": [
                {
                    "key": g["key"],
                    "label": g["label"],
                    "delta_test_f1": None,
                    "test_f1": _num(f1),
                    "verdict": g["verdict"],
                }
                for g, f1 in scored
            ],
        }
    scored = []
    for g in groups:
        if g["key"] == "baseline":
            continue
        t = g["avg"].get("test") or {}
        f1 = _num(t.get("micro_f1"))
        d = _num((t.get("delta_vs_baseline") or {}).get("micro_f1"))
        if f1 is None or d is None:
            continue
        scored.append((d, g["key"], f1))
    scored.sort(reverse=True)
    if not scored:
        return {
            "choice": "維持現行（無可比數據）",
            "model_cfg": {},
            "rationale": "test 沒有可用數據，不做任何建議。",
            "ranking": [],
        }
    best_d, best_key, best_f1 = scored[0]
    ranking = [
        {
            "key": k,
            "label": GROUP_BY_KEY[k]["label"],
            "delta_test_f1": round(d, 4),
            "test_f1": _num(f1),
            "verdict": next(g["verdict"] for g in groups if g["key"] == k),
        }
        for d, k, f1 in scored
    ]
    if best_d >= NOISE_F1:
        return {
            "choice": f"{GROUP_BY_KEY[best_key]['label']}（{best_key}）",
            "model_cfg": dict(GROUP_BY_KEY[best_key]["model"]),
            "rationale": (
                f"test micro F1 {best_f1:.4f}（baseline {base_f1:.4f}，Δ {best_d:+.4f}），"
                f"超過雜訊門檻 {NOISE_F1:.3f}；dev 方向見 dev 表。"
            ),
            "ranking": ranking,
        }
    return {
        "choice": "維持現行（不加任何訓練層開關）",
        "model_cfg": {},
        "rationale": (
            f"最佳組別只 {best_d:+.4f}（test F1 {best_f1:.4f} vs baseline {base_f1:.4f}），"
            f"未超過雜訊門檻 {NOISE_F1:.3f}；這些改動無法證明比現行更好，因此不建議改預設。"
        ),
        "ranking": ranking,
    }


def _md_table(groups: list[dict], split: str, title: str) -> list[str]:
    lines = [f"### {title}", ""]
    lines.append(
        "| 組別 | micro P | micro R | micro F1 | ΔF1 | median F1 | 段數比 | "
        "邊界誤差中位 | 帶號誤差中位 | 段 IoU | 窗數 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for g in groups:
        s = g["avg"].get(split) or {}
        d = (s.get("delta_vs_baseline") or {}).get("micro_f1")
        lines.append(
            f"| {g['label']} | {_fmt(s.get('micro_precision'))} | "
            f"{_fmt(s.get('micro_recall'))} | {_fmt(s.get('micro_f1'))} | "
            f"{_fmt(d, 4)} | {_fmt(s.get('median_f1'))} | "
            f"{_fmt(s.get('count_ratio'), 2)} | {_fmt(s.get('bnd_err_median'), 2)} | "
            f"{_fmt(s.get('bnd_signed_median'), 2)} | {_fmt(s.get('iou_median'))} | "
            f"{s.get('windows', 0)} |"
        )
    lines.append("")
    return lines


def write_md(doc: dict, path: Path) -> None:
    """把 JSON 的內容整理成人看得懂的 md（表格 + 結論 + 建議 config）。"""
    groups = doc["groups"]
    base = next(g for g in groups if g["key"] == "baseline")["avg"].get("test") or {}
    rcfg = doc["recommendation"]
    lines = [
        "# 邊界頭訓練層升級實驗（dev/test 對照）",
        "",
        f"產生時間：{doc['generated_at']}　種子：{', '.join(str(s) for s in doc['seeds'])}　"
        f"epochs：{doc['fixed']['epochs']}　max_steps：{doc['fixed'].get('max_steps')}",
        "",
        "資料與切分完全固定（`build_dataset` window/stride/zscore 照 `config.toml`；"
        "`stage0_split` 的 train/dev/test），解碼固定 `boundary_weight="
        f"{FIXED['boundary_weight']}`。每組都從頭重訓，**test 不參與任何選型**。",
        "",
        f"- train：{doc['dataset']['n_train_samples']} 個樣本、"
        f"{len(doc['split']['train'])} 檔基金",
        f"- dev：{doc['dataset']['n_dev_windows']} 窗、{len(doc['split']['dev'])} 檔",
        f"- test：{doc['dataset']['n_test_windows']} 窗、{len(doc['split']['test'])} 檔、"
        f"{doc['dataset']['n_test_boundaries']} 個內部邊界",
        "",
        "判讀門檻（先寫下來，避免事後改標準）：",
        f"- |Δtest micro F1| < {NOISE_F1:.3f} → **雜訊級**（單一 seed 分不出真假）",
        f"- Δtest micro F1 ≤ -{NOISE_F1:.3f} → **無效**（明確變差）",
        f"- Δtest micro F1 ≥ {USEFUL_F1:.3f} → **有效**；介於兩者 → 弱正向",
        "- 邊界誤差中位與段 IoU 是輔助證據：F1 持平但誤差變小仍值得記錄，反之亦然。",
        "",
        "## 訓練成本",
        "",
        "| 組別 | 參數量 | 訓練秒數 | steps | 最佳訓練 loss | stop | 判讀 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in groups:
        lines.append(
            f"| {g['label']} | {g['n_params']} | {_fmt(g.get('train_seconds'), 1)} | "
            f"{g.get('n_steps')} | "
            f"{_fmt((g['runs'][0].get('best_loss') if g['runs'] else None), 4)} | "
            f"{g['runs'][0].get('stop_reason') if g['runs'] else '-'} | {g['verdict']} |"
        )
    lines.append("")
    lines += _md_table(groups, "dev", "dev（只用來看方向，不選型）")
    lines += _md_table(groups, "test", "test（每組只跑一次，唯一決策依據）")
    if "train" in SPLITS:
        lines += _md_table(groups, "train", "train（看拟合，不看泛化）")
    lines += [
        "## 結論",
        "",
        f"**建議：{rcfg['choice']}**",
        "",
        f"{rcfg['rationale']}",
        "",
    ]
    if rcfg.get("ranking"):
        lines.append("| 排名 | 組別 | Δtest F1 | test F1 | 判讀 |")
        lines.append("|---|---|---|---|---|")
        for i, row in enumerate(rcfg["ranking"], 1):
            lines.append(
                f"| {i} | {row['label']} | {_fmt(row['delta_test_f1'], 4)} | "
                f"{_fmt(row['test_f1'])} | {row['verdict']} |"
            )
        lines.append("")
    lines += [
        "## 建議 config",
        "",
        "```toml",
        "[model]",
    ]
    if rcfg["model_cfg"]:
        for key, value in rcfg["model_cfg"].items():
            lines.append(f"{key} = {json.dumps(value)}")
    else:
        lines.append("# 全部維持預設（本次實驗沒有可證明的改善）")
    lines += [
        "```",
        "",
        "其餘超參數照舊：`hidden=64、epochs=80、lr=0.001、batch_size=16、"
        "weight_decay=1e-4、bnd_weight=0.1、patience=8`；解碼 "
        "`boundary_weight=0.15`。",
        "",
        "## 風險與限制",
        "",
    ]
    lines += [f"- {n}" for n in doc["notes"]]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="邊界頭訓練層升級：dev/test 對照實驗")
    parser.add_argument(
        "--groups",
        default=",".join(g["key"] for g in GROUPS),
        help="要跑的組別（逗號分隔；預設全部）",
    )
    parser.add_argument("--seeds", default="0", help="種子清單，例如 0,1（預設 0）")
    parser.add_argument("--epochs", type=int, default=FIXED["epochs"])
    parser.add_argument("--max-steps", type=int, default=None, help="快速試跑用步數上限")
    parser.add_argument(
        "--skip-train-eval", action="store_true", help="不對 train 切分解碼（省時間）"
    )
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "bnd_experiment.json"))
    parser.add_argument(
        "--merge-from",
        default=None,
        help="逗號分隔的既有 JSON；把本次沒跑的組別從那裡補進來後再算 delta/建議"
        "（配合 --groups '' 可只做合併與出表）",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--i-know-this-trains",
        action="store_true",
        help=(
            "確認「這支腳本會真的訓練模型」（每組 × 每個 seed 都訓練）；"
            "未設 TRENDSEG_ALLOW_TRAIN=1 時必填"
        ),
    )
    args = parser.parse_args(argv)

    keys = [k.strip() for k in args.groups.split(",") if k.strip()]
    if keys == ["none"]:  # PowerShell 傳不進空字串時的特例：只合併
        keys = []
    unknown = [k for k in keys if k not in GROUP_BY_KEY]
    if unknown:
        print(f"未知組別：{unknown}（可用：{list(GROUP_BY_KEY)}）", file=sys.stderr)
        return 2
    if not keys and not args.merge_from:
        print("--groups 為空時必須給 --merge-from", file=sys.stderr)
        return 2

    # review #18：不再自己 os.environ.setdefault("TRENDSEG_ALLOW_TRAIN","1")，
    # 訓練必須由使用者明確同意（旗標或環境變數），只合併既有結果則不需同意。
    if keys and args.i_know_this_trains and os.environ.get(TRAIN_ENV_VAR) != "1":
        os.environ[TRAIN_ENV_VAR] = "1"
    if keys and os.environ.get(TRAIN_ENV_VAR) != "1":
        print(
            "拒絕執行：這支腳本會真的訓練 Stage 2 模型（每組 × 每個 seed 都訓練）。\n"
            '  確認要跑：加 --i-know-this-trains，或設 $env:TRENDSEG_ALLOW_TRAIN="1"。\n'
            '  只合併既有結果：--groups "" --merge-from docs/bnd_experiment.json'
            "（不訓練、不需旗標）。",
            file=sys.stderr,
        )
        return 2
    try:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    except ValueError:
        print(f"--seeds 解析失敗：{args.seeds!r}", file=sys.stderr)
        return 2
    if not seeds:
        seeds = [0]

    started = time.perf_counter()
    base_cfg = load_config()
    print(
        f"experiment_bnd：groups={keys} seeds={seeds} epochs={args.epochs} "
        f"max_steps={args.max_steps} hidden={FIXED['hidden']} "
        f"boundary_weight={FIXED['boundary_weight']}",
        flush=True,
    )

    entries = rs2.list_label_entries(base_cfg)
    if not entries:
        print("找不到任何標注窗口（data/labelled/ 為空？）")
        return 1
    codes = sorted({e.fund for e in entries})
    split = bl.stage0_split(codes)
    by_split = {name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS}
    overlap = set(split["train"]) & set(split["test"])
    if overlap:
        print(f"FATAL: train/test 標的有交集 {sorted(overlap)}", file=sys.stderr)
        return 2

    print("building dataset ...", flush=True)
    t0 = time.perf_counter()
    ds = build_dataset(cfg=base_cfg)
    print(
        f"  samples={ds['X'].shape[0]} x {ds['X'].shape[1]} x {ds['X'].shape[2]}  "
        f"instruments={len(ds['meta']['funds'])}  ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    if not by_split["train"]:
        print("train 切分為空，無法訓練")
        return 1

    doc_groups: dict[str, dict] = {}
    for key in keys:
        group = GROUP_BY_KEY[key]
        runs = []
        for seed in seeds:
            print(f"\n=== {key} / seed {seed} ===", flush=True)
            run = run_one(
                group,
                seed,
                ds=ds,
                split=split,
                by_split=by_split,
                base_cfg=base_cfg,
                epochs=args.epochs,
                max_steps=args.max_steps,
                skip_train_eval=args.skip_train_eval,
                quiet=args.quiet,
            )
            for name in SPLITS:
                s = (run["splits"].get(name) or {}).get("summary")
                if not s:
                    continue
                print(
                    f"  {name:5s} microF1={_fmt(_micro(s, 'f1'), 4)} "
                    f"P={_fmt(_micro(s, 'precision'), 3)} R={_fmt(_micro(s, 'recall'), 3)} "
                    f"cnt={_fmt(s.get('median_count_ratio'), 2)} "
                    f"err={_fmt(s.get('bnd_err_median'), 2)} "
                    f"iou={_fmt(s.get('iou_median'), 3)} "
                    f"windows={s.get('windows')}",
                    flush=True,
                )
            print(
                f"  train {run['train_seconds']:.1f}s steps={run['n_steps']} "
                f"best_loss={run['best_loss']:.6f} ({run['stop_reason']}) "
                f"params={run['model_config']['n_params']}",
                flush=True,
            )
            runs.append(run)
        doc_groups[key] = {"key": key, "runs": runs}

    # --merge-from：把別的行程跑好的組別補進來（並行跑實驗用），最後統一算 delta。
    if args.merge_from:
        for raw in args.merge_from.split(","):
            src = Path(raw.strip())
            if not src.is_absolute():
                src = REPO_ROOT / src
            if not src.exists():
                print(f"merge-from 找不到 {src}", file=sys.stderr)
                return 2
            other = json.loads(src.read_text(encoding="utf-8"))
            other_epochs = int((other.get("fixed") or {}).get("epochs") or 0)
            if other_epochs != int(args.epochs):
                print(
                    f"警告：{src.name} 的 epochs={other_epochs} 與本次 {args.epochs} 不同",
                    file=sys.stderr,
                )
            for block in other.get("groups") or []:
                k = block.get("key")
                if not k or k in doc_groups or k not in GROUP_BY_KEY:
                    continue
                doc_groups[k] = {"key": k, "runs": block.get("runs") or [], "merged": True}
                print(f"  [merge] {k} ← {src.name}（{len(block.get('runs') or [])} runs）")

    # 依 GROUPS 的順序輸出（baseline 一定排第一，delta 才有意義）
    order = {g["key"]: i for i, g in enumerate(GROUPS)}
    doc_groups = dict(sorted(doc_groups.items(), key=lambda kv: order.get(kv[0], 99)))

    # baseline 一定要在，才能算 delta（沒跑就補一個空殼，delta 全為 None）
    base_dev: dict = {}
    base_test: dict = {}
    if "baseline" in doc_groups:
        base_dev = _avg_split(doc_groups["baseline"]["runs"], "dev")
        base_test = _avg_split(doc_groups["baseline"]["runs"], "test")

    groups_out = [
        summarize_group(k, v["runs"], base_test, base_dev) for k, v in doc_groups.items()
    ]

    dataset_info = {
        "n_samples": int(ds["X"].shape[0]),
        "window": int(ds["X"].shape[1]),
        "n_features": int(ds["X"].shape[2]),
        "features": list(ds["meta"]["features"]),
        "n_instruments": len(ds["meta"]["funds"]),
        "n_windows": int(ds["meta"]["n_windows"]),
        "zscore_mode": ds["meta"]["zscore_mode"],
        "n_train_samples": int(
            np.asarray(rs2.subset_by_funds(ds, split["train"])["X"]).shape[0]
        ),
        "n_dev_windows": int(len(by_split["dev"])),
        "n_test_windows": int(len(by_split["test"])),
        "n_test_boundaries": 0,
    }
    # test 邊界數：從 baseline 的 test summary 取（沒有 baseline 就用第一組）
    first = groups_out[0] if groups_out else None
    if first and (first["avg"].get("test") or {}).get("n_boundaries") is not None:
        dataset_info["n_test_boundaries"] = int(first["avg"]["test"]["n_boundaries"])

    notes = [
        "單一 seed 的 test F1 變動約在 ±0.01 量級；本表的「雜訊級」判準就是為此設的。"
        "要用 --seeds 0,1,2 才能把種子雜訊與真實改善分開。",
        "test 只在最後量一次、每組一次；沒有任何用 test 調參的步驟（dev 也不選型，"
        "只驗證方向），因此 delta 不會被選型樂觀偏誤膨脹。",
        "dev 只有 11 個窗口（4 檔基金），統計力很低；dev 與 test 方向不一致時以 test 為準，"
        "但這也代表結論本身對資料切分敏感。",
        "邊界誤差中位只統計「配對成功」的邊界（容差 5 交易日）；n_matched 必須與誤差一起看，"
        "漏切多時誤差中位反而可能看起來更小。",
        "段 IoU 是逐標籤逐日 IoU 的平均（postprocess.segment_iou），段數與長度都對才高。",
        "train F1 只用來看拟合是否正常（80 epochs 的模型對 train 也未必到 0.8），"
        "不是泛化證據。",
    ]

    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO_ROOT)).replace("\\", "/"),
        "fixed": {
            "hidden": FIXED["hidden"],
            "epochs": int(args.epochs),
            "lr": FIXED["lr"],
            "batch_size": FIXED["batch_size"],
            "weight_decay": FIXED["weight_decay"],
            "bnd_weight": FIXED["bnd_weight"],
            "patience": FIXED["patience"],
            "decode_boundary_weight": FIXED["boundary_weight"],
            "max_steps": args.max_steps,
            "skip_train_eval": bool(args.skip_train_eval),
        },
        "seeds": seeds,
        "thresholds": {"noise_f1": NOISE_F1, "useful_f1": USEFUL_F1},
        "split": {name: list(split[name]) for name in ("train", "dev", "test")},
        "dataset": dataset_info,
        "groups": groups_out,
        "recommendation": _recommendation(groups_out),
        "notes": notes,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    write_md(doc, md_path)

    print("\n" + "=" * 78)
    for split_name in ("dev", "test"):
        print(f"[{split_name}]")
        print(
            f"  {'group':<20}{'P':>7}{'R':>7}{'F1':>7}{'dF1':>8}"
            f"{'cnt':>6}{'err':>6}{'iou':>7}"
        )
        for g in groups_out:
            s = g["avg"].get(split_name) or {}
            d = (s.get("delta_vs_baseline") or {}).get("micro_f1")
            print(
                f"  {g['key']:<20}{_fmt(s.get('micro_precision'))}"
                f"{_fmt(s.get('micro_recall'))}{_fmt(s.get('micro_f1'))}"
                f"{_fmt(d, 4)}{_fmt(s.get('count_ratio'), 2)}"
                f"{_fmt(s.get('bnd_err_median'), 2)}{_fmt(s.get('iou_median'), 3)}"
            )
        print()
    print(f"建議：{doc['recommendation']['choice']}")
    print(f"  {doc['recommendation']['rationale']}")
    print(f"JSON → {out_path}")
    print(f"MD   → {md_path}")
    print(f"總耗時 {doc['elapsed_s']:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - 失敗要完整 traceback
        traceback.print_exc()
        raise
