"""Stage 2「純 numpy CNN」實測：訓練 → 解碼 → 與 Stage 1 特徵模型並列比較。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B scripts\\run_stage2.py ^
        --mode slice --seed 0

    # 常用參數
    --mode slice|causal   # 切片標準化模式（預設 slice，覆寫 [training].zscore_mode）
    --seed 0              # 隨機種子（預設 0）
    --epochs 40           # 訓練 epoch 數（預設照 config.toml [train].epochs）
    --hidden 32           # 隱藏維度（預設 32，覆寫 [model].hidden）
    --lr 0.001            # 學習率（預設照 config.toml [train].lr）
    --bnd-weight 0.3      # 邊界損失係數（預設照 config.toml [model].bnd_weight）
--bnd-sigma 0.75      # 邊界目標高斯軟化 σ（預設照 [model].bnd_target_sigma）
    --weight-decay 0.0001 # weight decay（預設照 config.toml [train].weight_decay）
    --out docs/stage2_results.json
    --model-out artifacts/stage2_<mode>_seed<n>_params.npz
    --skip-train-eval     # 不對 train 切分解碼（省時間）

流程與 ``scripts/run_stage1.py`` 完全平行，只把「特徵模型」換成
``trendseg.model.forward()``：

1. ``build_dataset(cfg)`` 一次拿到全部窗口樣本；依 ``stage0_split`` 的
   train 基金代碼篩樣本（切分與 Stage 0/1 相同，test 固定 5 檔）。
2. ``train_loop(train_ds, tcfg, allow_training=True, cfg=cfg)`` 真的訓練（含 weight decay、
   早停；``cfg`` 往下傳，讓 ``[model].bnd_weight`` 生效）。
3. 對 test / dev / train 的每個窗口，用與 Stage 1 相同的重疊切片（窗長由 config 決定，現 200/20）、
   每片自身 mean/std（或 causal）標準化、尾端補一片貼齊尾端、重疊日平均，
   得到逐日 dir/bnd 機率。
4. 三種解碼設定（dir_only / dir_boundary_w1 / dir_boundary_w05）各自
   ``decode.decode_segments`` + ``eval.evaluate_window``。
5. 寫 JSON（``--out`` 已存在時以 ``key = "<mode>_seed<n>"`` 合併／覆蓋，
   所以六個 run 可以累積在同一個檔案）。
"""

from __future__ import annotations

import argparse
import copy
import json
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
from trendseg import provenance  # noqa: E402
from trendseg.dataio import (  # noqa: E402
    cfg_get,
    list_label_entries,
    load_config,
    load_window_nav,
)
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import aggregate, evaluate_window  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import forward, load_params, save_params, softmax  # noqa: E402
from trendseg.train import TrainConfig, train_loop  # noqa: E402
from trendseg.train_data import (  # noqa: E402
    build_dataset,
    causal_zscore,
    features,
    window_slices,
    zscore_settings,
)

DEFAULT_OUT = REPO_ROOT / "docs" / "stage2_results.json"
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts"
STAGE1_SLICE_F1 = 0.568
STAGE1_CAUSAL_F1 = 0.548

#: 三個要報的解碼設定（與 Stage 1 同名同義）。
SETTINGS = (
    {"name": "dir_only", "use_boundary": False, "boundary_weight": 0.0},
    {"name": "dir_boundary_w1", "use_boundary": True, "boundary_weight": 1.0},
    {"name": "dir_boundary_w05", "use_boundary": True, "boundary_weight": 0.5},
)
SETTING_NAMES = tuple(s["name"] for s in SETTINGS)
SPLITS = ("test", "dev", "train")


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _num(value):
    """nan/None → None，其餘轉 float（JSON 友善）。"""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    return f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    return statistics.median(clean) if clean else None


def _fmt(value, digits: int = 3, width: int = 6) -> str:
    v = _num(value)
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.{digits}f}"


def _sigmoid(z):
    """數值穩定的 sigmoid（model.py 沒有公開，這裡自己寫一份）。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _summarize(rows: list[dict]) -> dict:
    """``eval.aggregate()`` + 逐窗 median（欄位與 Stage 1 JSON 相同）。"""
    summary = aggregate(rows)
    summary["median_f1"] = _num(summary.pop("median_boundary_f1", None))
    rates = [_num(r["direction_rate"]) for r in rows]
    rates = [v for v in rates if v is not None]
    summary["median_direction_rate"] = _median(rates)
    summary["direction_rate_mean"] = float(np.mean(rates)) if rates else None
    summary["median_count_ratio"] = _median([r["count_ratio"] for r in rows])
    return summary


# --------------------------------------------------------------------------- #
# 推論切片（與 run_stage1.window_probs 同一套）
# --------------------------------------------------------------------------- #
def inference_slices(n_days: int, win: int, stride: int) -> list[tuple[int, int]]:
    """推論用的切片：``window_slices`` + 尾端補一片貼齊 ``n_days``。

    `window_slices()` 只按 stride 產生切片，尾端可能留下沒有切片覆蓋的日子；
    機率會停在 0 而被 DP 當成均勻分布。這裡補一片 ``(n_days-win, n_days)``，
    讓每一天都有機率（只影響推論，不動 build_dataset 的取樣）。
    """
    n_days = int(n_days)
    if n_days <= 0:
        return []
    slices = window_slices(n_days, int(win), int(stride))
    if not slices:
        return [(0, n_days)]  # 窗口短於一個 W：整窗一片
    if n_days > int(win) and slices[-1][1] < n_days:
        tail_start = n_days - int(win)
        if tail_start > slices[-1][0]:
            slices = slices + [(tail_start, n_days)]
    return slices


def window_probs(params, nav_df, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """一個窗口的逐日 (方向, 邊界) 機率，走 Stage 1 的切片路徑。

    每片先用該片自己的 mean/std 標準化（``zscore_mode="slice"``），或先用
    ``causal_zscore`` 對整窗因果標準化再切片（``"causal"``）；然後
    ``model.forward()`` → ``softmax(dir_logits)`` / ``sigmoid(bnd_logits)``，
    重疊的日子取平均。

    Returns:
        ``(dir_probs (T,3), bnd_probs (T-1,))``；沒有任何切片覆蓋時，
        方向回均勻分布、邊界回 0.5（與 Stage 1 一致）。
    """
    feats = np.asarray(features(nav_df), dtype=np.float32)
    n_days = int(feats.shape[0])
    dir_sum = np.zeros((n_days, 3), dtype=np.float64)
    dir_cnt = np.zeros(n_days, dtype=np.float64)
    bnd_sum = np.zeros(max(n_days - 1, 0), dtype=np.float64)
    bnd_cnt = np.zeros(max(n_days - 1, 0), dtype=np.float64)
    if n_days == 0:
        return dir_sum, bnd_sum

    win = int(cfg_get(cfg, "training", "window", default=250))
    stride = int(cfg_get(cfg, "training", "stride", default=20))
    zscore_mode, causal_lookback = zscore_settings(cfg)
    slices = inference_slices(n_days, win, stride)
    if not slices:
        return np.full((n_days, 3), 1.0 / 3.0), np.full(max(n_days - 1, 0), 0.5)

    if zscore_mode == "causal":
        feats = causal_zscore(feats, causal_lookback)

    for a, b in slices:
        if zscore_mode == "causal":
            z = np.ascontiguousarray(feats[a:b], dtype=np.float32)
        else:
            chunk = np.asarray(feats[a:b], dtype=np.float64)
            mu = chunk.mean(axis=0)
            sd = chunk.std(axis=0)
            sd = np.where(np.isfinite(sd) & (sd >= 1e-9), sd, 1.0)
            z = ((chunk - mu) / sd).astype(np.float32)

        d_logits, b_logits = forward(params, z[None], cfg=cfg)
        d_probs = softmax(d_logits[0])
        b_probs = _sigmoid(b_logits[0]).reshape(-1)
        dir_sum[a:b] += d_probs
        dir_cnt[a:b] += 1.0
        if b_probs.size:
            bnd_sum[a : a + b_probs.size] += b_probs
            bnd_cnt[a : a + b_probs.size] += 1.0

    dir_probs = dir_sum / np.maximum(dir_cnt, 1.0)[:, None]
    safe = np.maximum(bnd_cnt, 1.0)
    bnd_probs = np.where(bnd_cnt > 0, bnd_sum / safe, 0.5)
    return dir_probs, bnd_probs


# --------------------------------------------------------------------------- #
# 解碼 + 評估
# --------------------------------------------------------------------------- #
def _setting_cfg(base: dict, setting: dict) -> dict:
    out = copy.deepcopy(base)
    out.setdefault("decode", {})["boundary_weight"] = float(setting["boundary_weight"])
    return out


def decode_all(dir_probs, bnd_probs, index, base_cfg: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for setting in SETTINGS:
        cfg = _setting_cfg(base_cfg, setting)
        boundary = bnd_probs if setting["use_boundary"] else None
        out[setting["name"]] = decode_segments(dir_probs, index, cfg, boundary)
    return out


def _row(setting: str, entry, nav_index, res: dict) -> dict:
    direction = res.get("direction") or {}
    return {
        "setting": setting,
        "fund": entry.fund,
        "window": entry.path.stem,
        "n_days": int(res.get("n_days") or len(nav_index)),
        "f1": _num(res.get("f1")),
        "precision": _num(res.get("precision")),
        "recall": _num(res.get("recall")),
        "tp": int(res.get("tp") or 0),
        "fp": int(res.get("fp") or 0),
        "fn": int(res.get("fn") or 0),
        "direction_rate": _num(direction.get("rate")),
        "direction_total": int(direction.get("total") or 0),
        "count_ratio": _num(res.get("count_ratio")),
        "n_pred_segments": int(res.get("pred_segments_count") or 0),
        "n_gold_segments": int(res.get("gold_segments_count") or 0),
    }


def evaluate_split(params, entries, cfg: dict) -> dict:
    """跑一個切分的所有窗口；單窗失敗只記錄，不帶走整批。"""
    rows: dict[str, list[dict]] = {name: [] for name in SETTING_NAMES}
    failed: list[dict] = []

    for entry in entries:
        try:
            nav_df = load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
            index = nav_df.index
            gold_df = load_labels(entry.path)
            dir_probs, bnd_probs = window_probs(params, nav_df, cfg)
            segments = decode_all(dir_probs, bnd_probs, index, cfg)
            for name, segs in segments.items():
                res = evaluate_window(index, segs, gold_df, cfg)
                rows[name].append(_row(name, entry, index, res))
        except Exception as exc:  # noqa: BLE001 - 單窗失敗不該炸掉整批
            failed.append(
                {
                    "window": entry.path.stem,
                    "fund": entry.fund,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  [skip] {entry.path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)

    return {
        name: {"summary": _summarize(rows[name]), "rows": rows[name], "failed": failed}
        for name in SETTING_NAMES
    }


def split_block(data: dict, codes: list[str]) -> dict:
    """把 ``evaluate_split()`` 的結果整理成 JSON 的單一切分區塊。

    ``n_boundaries`` = 所有窗口的金標段數總和 − 窗口數（每窗第一段的起點不算
    內部邊界），取第一個設定（段數與設定無關，同一份金標）。
    ``per_fund`` 逐檔再彙總一次，方便看「5 檔 test 各自多少 micro F1」。
    """
    rows = (data.get(SETTING_NAMES[0]) or {}).get("rows") or []
    n_gold = sum(int(r.get("n_gold_segments") or 0) for r in rows)
    per_fund = {}
    for code in codes:
        per_fund[code] = {
            name: _summarize([r for r in data[name]["rows"] if r.get("fund") == code])
            for name in SETTING_NAMES
        }
    return {
        "funds": list(codes),
        "windows": len(rows),
        "n_boundaries": int(max(n_gold - len(rows), 0)),
        "settings": {
            name: {"summary": _summarize(data[name]["rows"])} for name in SETTING_NAMES
        },
        "per_fund": per_fund,
        "failed": (data.get(SETTING_NAMES[0]) or {}).get("failed") or [],
    }


# --------------------------------------------------------------------------- #
# 資料集切分
# --------------------------------------------------------------------------- #
def subset_by_funds(ds: dict, funds) -> dict:
    """只留 ``fund`` 在 ``funds`` 裡的樣本（meta 原樣傳下去）。"""
    keep = set(str(f) for f in funds)
    mask = np.asarray([str(f) in keep for f in np.asarray(ds["fund"])], dtype=bool)
    n = int(np.asarray(ds["X"]).shape[0])
    out: dict = {}
    for key, value in ds.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            out[key] = value[mask]
        else:
            out[key] = value
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_payload(
    *,
    mode: str,
    seed: int,
    tcfg: TrainConfig,
    hidden: int,
    cfg: dict,
    dataset_info: dict,
    train_ds: dict,
    split: dict[str, list[str]],
    per_split: dict[str, dict],
    model_path,
    elapsed_s: float,
    stop_reason: str,
    best_loss: float,
    n_steps: int,
    history: list[dict],
    prov: dict | None = None,
) -> dict:
    """組出單一 run 的 JSON payload（測試會直接呼叫這個函式驗 schema）。"""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": dict(prov or {}),
        "key": f"{mode}_seed{int(seed)}",
        "mode": mode,
        "seed": int(seed),
        "config": {
            "epochs": int(tcfg.epochs),
            "lr": float(tcfg.lr),
            "batch_size": int(tcfg.batch_size),
            "weight_decay": float(tcfg.weight_decay),
            "patience": int(tcfg.patience),
            "hidden": int(hidden),
            "window": int(cfg_get(cfg, "training", "window", default=250)),
            "stride": int(cfg_get(cfg, "training", "stride", default=20)),
            "zscore_mode": mode,
            "causal_lookback": int(zscore_settings(cfg)[1]),
            "raw": {
                "train": cfg.get("train", {}),
                "model": cfg.get("model", {}),
                "training": cfg.get("training", {}),
                "decode": cfg.get("decode", {}),
            },
        },
        "hidden": int(hidden),
        "epochs": int(tcfg.epochs),
        "n_train_samples": int(np.asarray(train_ds["X"]).shape[0]),
        "n_train_windows": int(len(set(str(k) for k in np.asarray(train_ds["window_key"]))))
        if "window_key" in train_ds
        else int(dataset_info.get("n_windows", 0)),
        "train_instruments": list(split["train"]),
        "test": per_split.get("test"),
        "dev": per_split.get("dev"),
        "train": per_split.get("train"),
        "dataset": dataset_info,
        "model_file": (
            None
            if model_path is None
            else {
                "path": str(Path(model_path).relative_to(REPO_ROOT))
                if Path(model_path).is_relative_to(REPO_ROOT)
                else str(model_path),
                "bytes": int(Path(model_path).stat().st_size)
                if Path(model_path).exists()
                else 0,
            }
        ),
        "training": {
            "stop_reason": stop_reason,
            "best_loss": _num(best_loss),
            "n_steps": int(n_steps),
            "history": history,
        },
        "elapsed_s": round(float(elapsed_s), 2),
        "decode_settings": [dict(s) for s in SETTINGS],
    }


def merge_runs(out_path: Path, payload: dict) -> dict:
    """讀既有 JSON（若有），以 ``key`` 覆蓋／新增這個 run，回寫。"""
    existing: dict = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            existing = {}
    runs = [r for r in (existing.get("runs") or []) if r.get("key") != payload["key"]]
    runs.append(payload)
    runs.sort(key=lambda r: (str(r.get("mode")), int(r.get("seed") or 0)))
    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": 2,
        "n_runs": len(runs),
        "runs": runs,
        "runs_by_key": {r["key"]: r for r in runs},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def print_split(split: str, block: dict | None) -> None:
    if not block:
        print(f"  {split}: (skipped)")
        return
    print(f"  == {split} ({block['windows']} windows, {len(block['funds'])} funds) ==")
    print(
        f"  {'setting':<18}{'microP':>8}{'microR':>8}{'microF1':>9}"
        f"{'medF1':>8}{'dirRate':>9}{'cntRatio':>10}"
    )
    for name in SETTING_NAMES:
        s = block["settings"][name]["summary"]
        micro = s.get("micro") or {}
        print(
            f"  {name:<18}{_fmt(micro.get('precision'), 3, 8)}"
            f"{_fmt(micro.get('recall'), 3, 8)}{_fmt(micro.get('f1'), 3, 9)}"
            f"{_fmt(s.get('median_f1'), 3, 8)}"
            f"{_fmt(s.get('median_direction_rate'), 3, 9)}"
            f"{_fmt(s.get('median_count_ratio'), 2, 10)}"
        )


def test_line(block: dict | None) -> str:
    """每個 seed 的一行摘要（dir_boundary_w05 為主，與 Stage 1 報告一致）。"""
    if not block:
        return "test: (skipped)"
    s = block["settings"]["dir_boundary_w05"]["summary"]
    micro = s.get("micro") or {}
    return (
        f"test microF1={_fmt(micro.get('f1'), 3, 6).strip()} "
        f"median={_fmt(s.get('median_f1'), 3, 6).strip()} "
        f"dir={_fmt(s.get('median_direction_rate'), 3, 6).strip()} "
        f"cnt={_fmt(s.get('median_count_ratio'), 2, 6).strip()}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 純 numpy CNN 實測")
    parser.add_argument("--mode", choices=("slice", "causal"), default="slice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None, help="預設照 [train].epochs")
    parser.add_argument("--hidden", type=int, default=32, help="隱藏維度（預設 32）")
    parser.add_argument("--lr", type=float, default=None, help="預設照 [train].lr")
    parser.add_argument(
        "--bnd-weight",
        type=float,
        default=None,
        help="邊界損失係數；預設照 [model].bnd_weight",
    )
    parser.add_argument(
        "--bnd-sigma",
        type=float,
        default=None,
        help="邊界目標高斯軟化 σ；預設照 [model].bnd_target_sigma",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="weight decay；預設照 [train].weight_decay",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--model-out", default=None)
    parser.add_argument(
        "--scale", default="main", help="標注尺度（預設 main）"
    )
    parser.add_argument("--skip-train-eval", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    cfg = load_config()
    cfg.setdefault("training", {})["zscore_mode"] = args.mode
    if args.bnd_weight is not None:
        cfg.setdefault("model", {})["bnd_weight"] = float(args.bnd_weight)
    if args.bnd_sigma is not None:
        cfg.setdefault("model", {})["bnd_target_sigma"] = float(args.bnd_sigma)
    if args.weight_decay is not None:
        cfg.setdefault("train", {})["weight_decay"] = float(args.weight_decay)
    mode, causal_lookback = zscore_settings(cfg)

    tcfg = TrainConfig.from_cfg(cfg)
    if args.epochs is not None:
        tcfg.epochs = int(args.epochs)
    if args.lr is not None:
        tcfg.lr = float(args.lr)
    if args.weight_decay is not None:
        tcfg.weight_decay = float(args.weight_decay)
    tcfg.hidden = int(args.hidden)
    tcfg.seed = int(args.seed)
    hidden = int(tcfg.hidden)
    bnd_weight = float(cfg_get(cfg, "model", "bnd_weight", default=0.3))
    bnd_sigma = float(cfg_get(cfg, "model", "bnd_target_sigma", default=0.0))

    print(
        f"stage2 mode={mode} seed={tcfg.seed} epochs={tcfg.epochs} hidden={hidden} "
        f"lr={tcfg.lr} batch={tcfg.batch_size} wd={tcfg.weight_decay} "
        f"bnd_weight={bnd_weight} bnd_sigma={bnd_sigma} patience={tcfg.patience} "
        f"causal_lookback={causal_lookback}",
        flush=True,
    )

    entries = list_label_entries(cfg)
    if not entries:
        print("找不到任何標注窗口（data/labelled/ 為空？）")
        return 1

    # ---- 1. 資料集 -------------------------------------------------------- #
    print("building dataset ...", flush=True)
    t0 = time.perf_counter()
    ds = build_dataset(cfg=cfg, scale=args.scale)
    print(
        f"  samples={ds['X'].shape[0]} x {ds['X'].shape[1]} x {ds['X'].shape[2]}  "
        f"instruments={len(ds['meta']['funds'])}  skipped={len(ds['meta']['skipped'])}  "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # ---- 2. 切分（與 Stage 0/1 相同）------------------------------------- #
    codes = sorted({e.fund for e in entries})
    split = bl.stage0_split(codes)
    by_split = {
        name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS
    }
    print(
        f"instruments={len(codes)}  train={len(split['train'])} "
        f"dev={len(split['dev'])} test={len(split['test'])}"
    )
    overlap = set(split["train"]) & set(split["test"])
    if overlap:
        print(f"FATAL: train/test 標的有交集 {sorted(overlap)}", file=sys.stderr)
        return 2

    # ---- 3. 只用 train 基金訓練 ------------------------------------------ #
    train_ds = subset_by_funds(ds, split["train"])
    print(
        f"fitting on train instruments only: samples={train_ds['X'].shape[0]} "
        f"funds={len(set(str(f) for f in train_ds['fund']))}",
        flush=True,
    )
    t_train = time.perf_counter()
    result = train_loop(train_ds, tcfg, allow_training=True, cfg=cfg)
    train_elapsed = time.perf_counter() - t_train
    print(
        f"  trained {result['n_steps']} steps in {train_elapsed:.1f}s  "
        f"best_loss={result['best_loss']:.6f} ({result['stop_reason']})"
    )
    params = result["params"]

    # ---- 4. 存模型 -------------------------------------------------------- #
    if args.model_out:
        model_path = Path(args.model_out)
        if not model_path.is_absolute():
            model_path = REPO_ROOT / model_path
    else:
        model_path = DEFAULT_ARTIFACT_DIR / f"stage2_{mode}_seed{int(tcfg.seed)}_params.npz"
    model_path = save_params(params, model_path)
    print(f"模型已存：{model_path}（{model_path.stat().st_size / 1024.0:.1f} KB）", flush=True)

    # ---- 5. 逐切分解碼 ---------------------------------------------------- #
    per_split: dict[str, dict] = {}
    for name in SPLITS:
        if name == "train" and args.skip_train_eval:
            per_split[name] = None
            continue
        print(f"decoding {name} ({len(by_split[name])} windows) ...", flush=True)
        t1 = time.perf_counter()
        per_split[name] = evaluate_split(params, by_split[name], cfg)
        print(f"  {time.perf_counter() - t1:.1f}s", flush=True)

    # ---- 6. 落檔 ---------------------------------------------------------- #
    dataset_info = {
        "n_samples": int(ds["X"].shape[0]),
        "window": int(ds["X"].shape[1]),
        "n_features": int(ds["X"].shape[2]),
        "features": list(ds["meta"]["features"]),
        "n_instruments": len(ds["meta"]["funds"]),
        "n_windows": int(ds["meta"]["n_windows"]),
        "skipped": ds["meta"]["skipped"],
        "truncated": ds["meta"]["truncated"],
        "zscore_mode": ds["meta"]["zscore_mode"],
        "causal_lookback": int(ds["meta"]["causal_lookback"]),
    }
    payload = build_payload(
        mode=mode,
        seed=tcfg.seed,
        tcfg=tcfg,
        hidden=hidden,
        cfg=cfg,
        dataset_info=dataset_info,
        train_ds=train_ds,
        split=split,
        per_split={
            name: (split_block(per_split[name], split[name]) if per_split.get(name) else None)
            for name in SPLITS
        },
        model_path=model_path,
        elapsed_s=time.perf_counter() - started,
        stop_reason=result["stop_reason"],
        best_loss=result["best_loss"],
        n_steps=result["n_steps"],
        history=result["history"],
        prov=provenance.collect(REPO_ROOT, ds=ds, cfg=cfg),
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    doc = merge_runs(out_path, payload)

    # ---- 7. 印表 ---------------------------------------------------------- #
    for name in SPLITS:
        print_split(name, payload.get(name))
    print()
    target = STAGE1_SLICE_F1 if mode == "slice" else STAGE1_CAUSAL_F1
    s = (payload.get("test") or {}).get("settings", {}).get("dir_boundary_w05", {}).get(
        "summary", {}
    )
    f1 = _num((s.get("micro") or {}).get("f1"))
    print(
        f"[stage2 {mode} seed{tcfg.seed}] {test_line(payload.get('test'))}  "
        f"| stage1 {mode} test microF1={target:.3f}  "
        f"delta={'n/a' if f1 is None else f'{f1 - target:+.3f}'}"
    )
    print(
        f"總耗時：訓練 {train_elapsed:.1f}s / 總計 {time.perf_counter() - started:.1f}s  "
        f"| JSON 內累積 {doc['n_runs']} 個 run → {out_path}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - 失敗要完整 traceback
        traceback.print_exc()
        raise
