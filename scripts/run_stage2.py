"""Stage 2「純 numpy CNN」實測：訓練 → 解碼 → 與 Stage 1 特徵模型並列比較。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B scripts\\run_stage2.py ^
        --mode slice --seed 0

    # 常用參數
    --mode slice|causal   # 切片標準化模式（預設照 [training].zscore_mode，現 slice）
    --seed 0              # 隨機種子（預設照 config.toml [train].seed）
    --epochs 40           # 訓練 epoch 數（預設照 config.toml [train].epochs）
    --hidden 32           # 隱藏維度（預設照 config.toml [model].hidden；只在給值時覆寫）
    --lr 0.001            # 學習率（預設照 config.toml [train].lr）
    --bnd-weight 0.3      # 邊界損失係數（預設照 config.toml [model].bnd_weight）
    --bnd-sigma 0.75      # 邊界目標高斯軟化 σ（預設照 [model].bnd_target_sigma）
    --weight-decay 0.0001 # weight decay（預設照 config.toml [train].weight_decay）
    --out docs/stage2_results.json
    --model-out artifacts/stage2_<mode>_seed<n>_params.npz
    --skip-train-eval     # 不對 train 切分解碼（省時間）
    --i-know-this-trains  # 沒有 TRENDSEG_ALLOW_TRAIN=1 時必須明示才會真的訓練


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
5. 寫 JSON（``--out`` 已存在時以 ``key = "<mode>_seed<n>_<cfg hash 8 碼>"`` 合併，
   所以同 mode/seed 換 config 重跑會**多一筆**而不是覆蓋舊數字；寫檔走
   ``trendseg.fileio.atomic_write_text``）。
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

from trendseg import assets as asset_mod  # noqa: E402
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
from trendseg.fileio import atomic_write_text  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import forward, load_params, save_params, softmax  # noqa: E402
from trendseg.train import TrainConfig, train_loop  # noqa: E402
from trendseg.train_data import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_NAMES_AMP,
    FEATURE_NAMES_EXT,
    FEATURE_NAMES_EXT2,
    build_dataset,
    causal_zscore,
    features,
    window_slices,
    zscore_settings,
)

DEFAULT_OUT = REPO_ROOT / "docs" / "stage2_results.json"
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts"
#: **歷史參考值**（不是本次的目標線）：Stage 1 在 test 上的 micro F1。
#: review #12：這兩個數字本身是 test 選參的結果（``tuned_on = "test"``），只當刻度用；
#: JSON 的 ``reference`` 區塊會帶 ``"tuned_on": "test"`` 標記。
STAGE1_SLICE_F1 = 0.568
STAGE1_CAUSAL_F1 = 0.548
STAGE1_REF_TUNED_ON = "test"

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


def require_cfg(cfg: dict, section: str, key: str, *, owner: str):
    """取一個**必要**的 config 值；缺鍵就丟 ``KeyError``（review #12）。

    以前這些地方是 ``cfg_get(..., default=0.3)``：config 少一個鍵時靜默套硬編碼
    預設，跑出來的模型與 ``config.toml`` 不符卻沒有任何提示。現在缺鍵會明確失敗。
    """
    node = cfg.get(section)
    if not isinstance(node, dict) or key not in node:
        raise KeyError(
            f"config.toml 缺少 [{section}].{key}（{owner} 必須由 config 提供；"
            "不再用硬編碼預設值）"
        )
    return node[key]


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



def param_feature_names(params) -> tuple[str, ...]:
    """由 ``c1_w`` 的輸入通道數回推訓練時的特徵欄位。

    舊權重（8 通道）、ext（12 通道）與 ext2（20 通道）權重共用同一條推論路徑；
    通道數落在特徵清單前綴之外就視為不相容。
    """
    try:
        ch = int(np.asarray(params["c1_w"]).shape[1])
    except Exception:  # pragma: no cover - 缺 c1_w 會更早在 forward 炸
        return FEATURE_NAMES
    if 1 <= ch <= len(FEATURE_NAMES_EXT2):
        return FEATURE_NAMES_EXT2[:ch]
    raise ValueError(
        f"參數檔的輸入通道數 {ch} 超出可用特徵（{len(FEATURE_NAMES_EXT2)} 個）"
    )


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
    feats = np.asarray(
        features(nav_df, names=param_feature_names(params)), dtype=np.float32
    )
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
    """組出單一 run 的 JSON payload（測試會直接呼叫這個函式驗 schema）。

    每個 run 區塊都帶版本資訊（review #13）：``key`` 含 config hash 前 8 碼、
    ``config_hash`` / ``dataset_hash`` / ``git_head`` / ``epochs``。config 不同
    就一定是不同的 key，舊數字不會被無聲蓋掉。
    """
    cfg_hash = provenance.config_fingerprint(cfg)
    ds_hash = provenance.dataset_fingerprint(train_ds)
    prov = dict(prov or {})
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": prov,
        "key": f"{mode}_seed{int(seed)}_{cfg_hash[:8]}",
        "mode": mode,
        "seed": int(seed),
        "git_head": prov.get("git_head") or "",
        "config_hash": cfg_hash,
        "dataset_hash": ds_hash,
        "epochs": int(tcfg.epochs),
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
        # review #12：Stage 1 的 F1 只是歷史刻度（該數字在 test 上選參過），不是目標。
        "reference": {
            "stage1_test_micro_f1": (
                STAGE1_SLICE_F1 if mode == "slice" else STAGE1_CAUSAL_F1
            ),
            "tuned_on": STAGE1_REF_TUNED_ON,
            "note": (
                "stage1_test_micro_f1 是 Stage 1 的歷史 test 數字（tuned_on=test），"
                "只作同一切分下的對照刻度，不是本次的目標線。"
            ),
        },
    }


def merge_runs(out_path: Path, payload: dict) -> dict:
    """讀既有 JSON（若有），以 ``key`` 覆蓋／新增這個 run，原子回寫。

    ``key`` 帶 config hash 前 8 碼（``<mode>_seed<n>_<hash8>``）：同 mode/seed 換
    config 重跑會**多一筆**，舊數字保留（review #13）。只有 config 完全相同才是覆蓋。
    """
    existing: dict = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            existing = {}
    key = str(
        payload.get("key")
        or f"{payload.get('mode')}_seed{int(payload.get('seed') or 0)}"
    )
    runs = [r for r in (existing.get("runs") or []) if r.get("key") != key]
    runs.append(dict(payload, key=key))
    runs.sort(
        key=lambda r: (str(r.get("mode")), int(r.get("seed") or 0), str(r.get("key")))
    )
    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": 2,
        "n_runs": len(runs),
        "runs": runs,
        "runs_by_key": {r["key"]: r for r in runs},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_path, json.dumps(doc, ensure_ascii=False, indent=2))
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
    # review #12：所有對應 config 的選項預設 None，只有真的給了才覆寫 config。
    parser.add_argument(
        "--mode",
        choices=("slice", "causal"),
        default=None,
        help="切片標準化模式（覆寫 [training].zscore_mode；預設照 config）",
    )
    parser.add_argument("--seed", type=int, default=None, help="預設照 [train].seed")
    parser.add_argument("--epochs", type=int, default=None, help="預設照 [train].epochs")
    parser.add_argument(
        "--hidden", type=int, default=None, help="隱藏維度；預設照 [model].hidden"
    )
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
    parser.add_argument(
        "--split-mode",
        choices=("md5", "asset"),
        default=None,
        help="切分模式（覆寫 [split].mode；asset＝指數/個股/基金分池）",
    )
    parser.add_argument(
        "--train-asset",
        choices=("all", "index", "stock", "fund"),
        default="all",
        help="實驗用：只用某一資產類別的窗口訓練（dev 同步過濾；test 不變）",
    )
    parser.add_argument(
        "--dir-weight-mode",
        choices=("boost", "segment"),
        default=None,
        help="方向損失權重模式（覆寫 [model].dir_weight_mode）",
    )
    parser.add_argument(
        "--seg-prior-weight",
        type=float,
        default=None,
        help="解碼段數先驗權重（覆寫 [decode].seg_prior_weight；0＝關閉）",
    )
    parser.add_argument(
        "--prior-segments-per-100",
        type=float,
        default=None,
        help="段數先驗的目標密度（覆寫 [decode].prior_segments_per_100）",
    )
    parser.add_argument(
        "--feature-set",
        choices=("base", "amp", "ext"),
        default=None,
        help="特徵欄位組（base＝既有 8 欄；amp＝另加 amp20；ext＝另加振幅/位置 4 欄，實驗用）",
    )
    parser.add_argument(
        "--params",
        default=None,
        help="eval-only：載入既有 npz 權重，只解碼評估、不訓練（搭配上面的解碼旋鈕做掃描）",
    )
    # 訓練意圖守門（review #18）：沒有環境變數時必須明示。
    parser.add_argument(
        "--i-know-this-trains",
        action="store_true",
        help="確認要真的訓練（或改設環境變數 TRENDSEG_ALLOW_TRAIN=1）",
    )
    args = parser.parse_args(argv)

    if not (
        args.params
        or args.i_know_this_trains
        or os.environ.get("TRENDSEG_ALLOW_TRAIN") == "1"
    ):
        print(
            "拒絕執行：這支腳本會真的訓練 Stage 2 模型（會寫 artifacts/、docs/）。\n"
            "  要訓練請加 --i-know-this-trains，或先設環境變數 TRENDSEG_ALLOW_TRAIN=1。",
            file=sys.stderr,
        )
        return 2

    started = time.perf_counter()
    cfg = load_config()
    if args.mode is not None:
        cfg.setdefault("training", {})["zscore_mode"] = args.mode
    if args.bnd_weight is not None:
        cfg.setdefault("model", {})["bnd_weight"] = float(args.bnd_weight)
    if args.bnd_sigma is not None:
        cfg.setdefault("model", {})["bnd_target_sigma"] = float(args.bnd_sigma)
    if args.weight_decay is not None:
        cfg.setdefault("train", {})["weight_decay"] = float(args.weight_decay)
    if args.dir_weight_mode is not None:
        cfg.setdefault("model", {})["dir_weight_mode"] = str(args.dir_weight_mode)
    if args.seg_prior_weight is not None:
        cfg.setdefault("decode", {})["seg_prior_weight"] = float(args.seg_prior_weight)
    if args.prior_segments_per_100 is not None:
        cfg.setdefault("decode", {})["prior_segments_per_100"] = float(
            args.prior_segments_per_100
        )
    if args.feature_set == "base":
        cfg.setdefault("features", {})["names"] = list(FEATURE_NAMES)
    elif args.feature_set == "amp":
        cfg.setdefault("features", {})["names"] = list(FEATURE_NAMES_AMP)
    elif args.feature_set == "ext":
        cfg.setdefault("features", {})["names"] = list(FEATURE_NAMES_EXT)
    mode, causal_lookback = zscore_settings(cfg)

    tcfg = TrainConfig.from_cfg(cfg)
    if args.epochs is not None:
        tcfg.epochs = int(args.epochs)
    if args.lr is not None:
        tcfg.lr = float(args.lr)
    if args.weight_decay is not None:
        tcfg.weight_decay = float(args.weight_decay)
    if args.hidden is not None:
        tcfg.hidden = int(args.hidden)
    if args.seed is not None:
        tcfg.seed = int(args.seed)
    hidden = int(tcfg.hidden)
    try:
        bnd_weight = float(require_cfg(cfg, "model", "bnd_weight", owner="邊界損失"))
        bnd_sigma = float(
            require_cfg(cfg, "model", "bnd_target_sigma", owner="邊界軟標籤")
        )
    except KeyError as exc:
        print(f"設定錯誤：{exc}", file=sys.stderr)
        return 2

    print(
        f"stage2 mode={mode} seed={tcfg.seed} epochs={tcfg.epochs} hidden={hidden} "
        f"lr={tcfg.lr} batch={tcfg.batch_size} wd={tcfg.weight_decay} "
        f"bnd_weight={bnd_weight} bnd_sigma={bnd_sigma} patience={tcfg.patience} "
        f"causal_lookback={causal_lookback} "
        f"dir_weight_mode={cfg_get(cfg, 'model', 'dir_weight_mode', default='boost')} "
        f"seg_prior_w={cfg_get(cfg, 'decode', 'seg_prior_weight', default=0.0)}",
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
    split_mode = (args.split_mode or cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split = bl.split_for_codes(codes, cfg=cfg, mode=split_mode)
    if args.train_asset != "all":
        keep = {c for c in split["train"] if asset_mod.asset_class(c, cfg) == args.train_asset}
        split = {
            **split,
            "train": sorted(keep),
            "dev": sorted(
                c for c in split["dev"] if asset_mod.asset_class(c, cfg) == args.train_asset
            ),
        }
        print(
            f"train_asset={args.train_asset}: train={len(split['train'])} "
            f"dev={len(split['dev'])} test={len(split['test'])}"
        )
    by_split = {
        name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS
    }
    print(
        f"instruments={len(codes)}  split_mode={split_mode}  train={len(split['train'])} "
        f"dev={len(split['dev'])} test={len(split['test'])}"
    )
    overlap = set(split["train"]) & set(split["test"])
    if overlap:
        print(f"FATAL: train/test 標的有交集 {sorted(overlap)}", file=sys.stderr)
        return 2

    # ---- 3. 只用 train 基金訓練 ------------------------------------------ #
    train_ds = subset_by_funds(ds, split["train"])
    # review #8：provenance 要記「真正訓練的那份」子集，切分交集也要實算。
    test_ds = subset_by_funds(ds, split["test"])
    dev_ds = subset_by_funds(ds, split["dev"])
    overlap_train_test = provenance.split_overlap(train_ds, test_ds)
    overlap_train_dev = provenance.split_overlap(train_ds, dev_ds)
    print(
        f"fitting on train instruments only: samples={train_ds['X'].shape[0]} "
        f"funds={len(set(str(f) for f in train_ds['fund']))}  "
        f"split_overlap(train∩test)={len(overlap_train_test or [])} "
        f"split_overlap(train∩dev)={len(overlap_train_dev or [])}",
        flush=True,
    )
    t_train = time.perf_counter()
    if args.params:
        params_path = Path(args.params)
        if not params_path.is_absolute():
            params_path = REPO_ROOT / params_path
        params = load_params(params_path)
        train_elapsed = 0.0
        result = {
            "params": params,
            "n_steps": 0,
            "best_loss": float("nan"),
            "stop_reason": "eval_only",
            "history": [],
        }
        print(f"eval-only：載入既有權重 {params_path}（不訓練）", flush=True)
    else:
        # review #9：早停／best epoch 改看 dev loss（不再看訓練 loss；test 不參與）
        result = train_loop(train_ds, tcfg, allow_training=True, cfg=cfg, val_ds=dev_ds)
        train_elapsed = time.perf_counter() - t_train
        print(
            f"  trained {result['n_steps']} steps in {train_elapsed:.1f}s  "
            f"best_loss={result['best_loss']:.6f} ({result['stop_reason']})"
        )
        params = result["params"]

    # ---- 4. 存模型 -------------------------------------------------------- #
    if args.params:
        model_path = Path(args.params)
        if not model_path.is_absolute():
            model_path = REPO_ROOT / model_path
        print(f"eval-only：不寫入模型檔（沿用 {model_path}）", flush=True)
    elif args.model_out:
        model_path = Path(args.model_out)
        if not model_path.is_absolute():
            model_path = REPO_ROOT / model_path
        model_path = save_params(params, model_path)
        print(f"模型已存：{model_path}（{model_path.stat().st_size / 1024.0:.1f} KB）", flush=True)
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
        prov=provenance.collect(
            REPO_ROOT,
            ds=ds,
            cfg=cfg,
            train_ds=train_ds,
            test_ds=test_ds,
            split_overlap_value=overlap_train_test,
        ),
    )
    payload["split_overlap_train_test"] = overlap_train_test
    payload["split_overlap_train_dev"] = overlap_train_dev
    payload["split_mode"] = split_mode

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
        f"| stage1 {mode} test microF1={target:.3f} "
        f"(historical ref, tuned_on={STAGE1_REF_TUNED_ON})  "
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
