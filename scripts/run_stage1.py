"""Stage 1「特徵模型」實測：訓練 → 在固定切分上解碼 → 與 Stage 0 並列比較。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B scripts\\run_stage1.py

    # 可選參數
    --scale main       # 標注尺度（預設 main）
    --out PATH         # JSON 輸出路徑（預設 docs/stage1_results.json）
    --zscore-mode MODE # 切片標準化："slice"（預設）/"causal"（覆寫 [training].zscore_mode）
    --skip-train-eval  # 不對 train 切分解碼（省時間；JSON 的 per_split.train 會是 null）
    --model-out PATH   # 模型輸出路徑（預設 artifacts/stage1_model.pkl）
    --no-save          # 不寫模型檔

流程：

1. ``train_data.build_dataset(cfg)`` 組出 2,097 × 200 × 8 的資料集（現行語料）。
2. ``baseline.stage0_split(codes)`` 取**完全相同**的 train / dev / test 切分
   （codes 直接來自 ``dataio.list_label_entries``，與 Stage 0 同一來源）。
3. ``stage1.subset_dataset`` 只留 train 標的 → ``stage1.train_stage1`` fit。
4. 對每個切分的每個窗口：``dataio.load_window_nav`` 取 NAV → 逐窗特徵 →
   以訓練時同樣的切片標準化（窗長由 config 決定，現 200/20） → 逐切片預測 → 重疊日取平均 →
   ``decode.decode_segments`` 解碼 → ``eval.evaluate_window`` 評分。
5. 三個解碼設定全部報出來（不在 dev/test 上挑參數）：
   ``dir_only``（無 boundary）、``dir_boundary_w1``、``dir_boundary_w05``；
   另外附一個 ``oracle_argmax``（逐日 argmax 直接合併，不做 DP）當上限參考。
6. 寫 ``docs/stage1_results.json`` 並印出與 Stage 0 的並列比較。

注意：``build_dataset`` 只回 ``index``（沒有 nav），要 NAV 得另外走
``dataio.load_window_nav``；``eval.evaluate_window`` 的段數 key 是
``gold_segments_count`` / ``pred_segments_count``。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import baseline as bl  # noqa: E402
from trendseg import provenance  # noqa: E402
from trendseg import stage1  # noqa: E402
from trendseg.dataio import (  # noqa: E402
    cfg_get,
    list_label_entries,
    load_config,
    load_window_nav,
)
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import aggregate, evaluate_window  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.train_data import (  # noqa: E402
    build_dataset,
    causal_zscore,
    features,
    window_slices,
    zscore_settings,
)

DEFAULT_OUT = REPO_ROOT / "docs" / "stage1_results.json"
STAGE0_PATH = REPO_ROOT / "docs" / "baseline_stage0.json"

#: 三個要報的解碼設定。全部照報，不在 dev/test 上挑。
SETTINGS = (
    {"name": "dir_only", "use_boundary": False, "boundary_weight": 0.0},
    {"name": "dir_boundary_w1", "use_boundary": True, "boundary_weight": 1.0},
    {"name": "dir_boundary_w05", "use_boundary": True, "boundary_weight": 0.5},
)
ORACLE = "oracle_argmax"
SETTING_NAMES = tuple(s["name"] for s in SETTINGS) + (ORACLE,)

#: **歷史參考值**（不是本腳本追求的目標）：Stage 0 在 test 上的 micro F1。
#:
#: review #12：這個數字本身是在 test 上挑出來的（``tuned_on = "test"``），拿它當
#: 「目標線」等於把選型樂觀偏差寫進報告。這裡只保留成輸出上的對照刻度，JSON 的
#: 對應區塊都帶 ``"tuned_on": "test"`` 標記；真正該看的仍是各切分自己的數字。
STAGE0_REF_F1 = 0.311
STAGE0_REF_TUNED_ON = "test"
#: 舊名稱保留給外部引用（同一數值），語意已改為「歷史參考」。
STAGE0_TARGET = STAGE0_REF_F1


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
    if f != f:  # NaN
        return None
    return f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    return statistics.median(clean) if clean else None


def _fmt(value, digits: int = 3, width: int = 6) -> str:
    v = _num(value)
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.{digits}f}"


def _summarize(rows: list[dict]) -> dict:
    """`eval.aggregate()` + 逐窗 median（median F1 / 方向 / 段數比）。

    `aggregate()` 只認 `direction.rate` 這個巢狀 key，而 Stage 1 的列是攤平的
    `direction_rate`；這裡補上 median，並把 `direction_rate_mean` 改成實際平均，
    免得 JSON 裡留一個永遠是 nan 的空欄位。
    """
    summary = aggregate(rows)
    summary["median_f1"] = _num(summary.pop("median_boundary_f1", None))
    rates = [_num(r["direction_rate"]) for r in rows]
    rates = [v for v in rates if v is not None]
    summary["median_direction_rate"] = _median(rates)
    summary["direction_rate_mean"] = float(np.mean(rates)) if rates else None
    summary["median_count_ratio"] = _median([r["count_ratio"] for r in rows])
    return summary


# --------------------------------------------------------------------------- #
# 逐窗機率
# --------------------------------------------------------------------------- #
def window_probs(models: dict, nav_df, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """一個窗口的逐日 (方向, 邊界) 機率；與訓練時的切片方式一致。

    訓練樣本是「W 天切片 + 每個切片重新標準化」，所以推論也照同樣的切片走
    （``[training].window`` / ``[training].stride``）：每個切片先標準化，再由
    模型預測，最後把重疊的日子取平均。這樣模型看到的每一列都跟訓練時的分布
    一樣，而不是「拿整段 700 天去標準化」的另一種東西。

    標準化方式跟著 ``[training].zscore_mode``：

    - ``"slice"``（預設）：每片用自己的 mean/std（既有行為）。
    - ``"causal"``：先對整窗算 `causal_zscore(feats, causal_lookback)`，切片
      後直接預測（切片內不再重算統計量）。重疊平均邏輯兩者相同。

    窗口短於一個 W 時，退化成「整窗一片」。
    """
    feats = np.asarray(features(nav_df), dtype=np.float32)  # (T, F)，整窗標準化
    n_days = int(feats.shape[0])
    dir_sum = np.zeros((n_days, stage1.N_DIR_CLASSES), dtype=np.float64)
    dir_cnt = np.zeros(n_days, dtype=np.float64)
    bnd_sum = np.zeros(max(n_days - 1, 0), dtype=np.float64)
    bnd_cnt = np.zeros(max(n_days - 1, 0), dtype=np.float64)
    if n_days == 0:
        return dir_sum, bnd_sum

    win = int(cfg_get(cfg, "training", "window", default=250))
    stride = int(cfg_get(cfg, "training", "stride", default=20))
    zscore_mode, causal_lookback = zscore_settings(cfg)
    slices = window_slices(n_days, win, stride) or [(0, n_days)]

    # `window_slices()` 只按 stride 產生切片，不把尾端對齊到 n_days：
    # 例如 n_days=566、W=250、S=20 時最後一片是 (300, 550)，第 550..565 天
    # 沒有任何切片覆蓋，機率會停在 0 而被 DP 當成均勻分布。推論時補一片
    # 「貼齊尾端」的完整窗（(n-W, n)），讓每一天都有機率；這只影響推論，
    # 不動 build_dataset 的取樣（訓練端維持既有 stride 語義）。
    if n_days > win and slices[-1][1] < n_days:
        tail_start = n_days - win
        if tail_start > slices[-1][0]:
            slices = slices + [(tail_start, n_days)]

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

        d_probs, b_probs = stage1.predict_window_probs(models, z)
        dir_sum[a:b] += d_probs
        dir_cnt[a:b] += 1.0
        if b_probs.size:
            bnd_sum[a : a + b_probs.size] += b_probs
            bnd_cnt[a : a + b_probs.size] += 1.0

    dir_probs = dir_sum / np.maximum(dir_cnt, 1.0)[:, None]
    safe = np.maximum(bnd_cnt, 1.0)
    bnd_probs = np.where(bnd_cnt > 0, bnd_sum / safe, 0.5)
    return dir_probs, bnd_probs


def _setting_cfg(base: dict, setting: dict) -> dict:
    """複製 config 並蓋上該設定的 ``decode.boundary_weight``（不動原 dict）。"""
    out = copy.deepcopy(base)
    out.setdefault("decode", {})["boundary_weight"] = float(setting["boundary_weight"])
    return out


def _decode_all(dir_probs, bnd_probs, index, base_cfg: dict) -> dict[str, list]:
    """三個設定 + oracle 的段清單（同一份機率只解一次）。"""
    out: dict[str, list] = {}
    for setting in SETTINGS:
        cfg = _setting_cfg(base_cfg, setting)
        boundary = bnd_probs if setting["use_boundary"] else None
        out[setting["name"]] = decode_segments(dir_probs, index, cfg, boundary)
    # oracle：逐日 argmax 直接合併（不做 DP、不管 min_len），當上限參考。
    labels = np.argmax(np.asarray(dir_probs, dtype=np.float64), axis=1)
    out[ORACLE] = bl.labels_to_segments(labels, index)
    return out


def _row(setting: str, entry, nav_index, res: dict) -> dict:
    """`evaluate_window()` 的結果 → 精簡的一列（只留報告要用的欄位）。"""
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


def evaluate_split(models: dict, entries, base_cfg: dict, scale: str) -> dict:
    """跑一個切分的所有窗口；回 ``{setting: {"summary":…, "rows":[…]}}``。

    單一窗口失敗（淨值讀不到、標注壞掉）只記進 ``failed``，不帶走整個切分。
    """
    rows: dict[str, list[dict]] = {name: [] for name in SETTING_NAMES}
    failed: list[dict] = []

    for entry in entries:
        try:
            nav_df = load_window_nav(entry.fund, entry.start, entry.end, cfg=base_cfg)
            index = nav_df.index
            gold_df = load_labels(entry.path)
            dir_probs, bnd_probs = window_probs(models, nav_df, base_cfg)
            segments = _decode_all(dir_probs, bnd_probs, index, base_cfg)
            for name, segs in segments.items():
                res = evaluate_window(index, segs, gold_df, base_cfg)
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

    out = {}
    for name in SETTING_NAMES:
        out[name] = {
            "summary": _summarize(rows[name]),
            "rows": rows[name],
            "failed": failed,
        }
    return out


# --------------------------------------------------------------------------- #
# Stage 0 對照
# --------------------------------------------------------------------------- #
def load_stage0() -> dict:
    """讀 Stage 0 的 JSON；讀不到就回空 dict（比較表會顯示 '-'）。"""
    try:
        return json.loads(STAGE0_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def stage0_test_f1(stage0: dict) -> dict[str, float | None]:
    """取 Stage 0 在 test 的 micro F1（hmm / rule_slope / all_range）。"""
    summary = ((stage0.get("per_split") or {}).get("test") or {}).get("summary") or {}
    out = {}
    for name in ("hmm", "rule_slope", "all_range"):
        micro = (summary.get(name) or {}).get("micro") or {}
        out[name] = _num(micro.get("f1"))
    return out


# --------------------------------------------------------------------------- #
# 印表
# --------------------------------------------------------------------------- #
def print_split(split: str, data: dict, baseline_f1: dict[str, float | None]) -> None:
    """印一個切分的三設定 + oracle 表（test 額外印與 Stage 0 的差距）。"""
    print()
    print(f"== split = {split} ==")
    print(
        f"{'setting':<18}{'microP':>8}{'microR':>8}{'microF1':>9}"
        f"{'dRef':>9}{'medF1':>8}{'dirRate':>9}{'cntRatio':>10}{'wins':>6}"
    )
    for name in SETTING_NAMES:
        s = data[name]["summary"]
        micro = s.get("micro") or {}
        delta = None
        if name != ORACLE and split == "test":
            f1 = _num(micro.get("f1"))
            delta = None if f1 is None else f1 - STAGE0_REF_F1
        print(
            f"{name:<18}{_fmt(micro.get('precision'), 3, 8)}"
            f"{_fmt(micro.get('recall'), 3, 8)}{_fmt(micro.get('f1'), 3, 9)}"
            f"{_fmt(delta, 3, 9)}{_fmt(s.get('median_f1'), 3, 8)}"
            f"{_fmt(s.get('median_direction_rate'), 3, 9)}"
            f"{_fmt(s.get('median_count_ratio'), 2, 10)}{s.get('windows', 0):>6}"
        )
    if data[SETTING_NAMES[0]]["failed"]:
        print(f"  ! failed windows: {len(data[SETTING_NAMES[0]]['failed'])}")
    if split == "test":
        bits = "  ".join(
            f"{k}={_fmt(v, 3, 5)}" for k, v in baseline_f1.items() if v is not None
        )
        if bits:
            print(f"  stage0 test microF1: {bits}")
        print(
            f"  dRef / 比較基準 = Stage 0 test microF1 {STAGE0_REF_F1:.3f}"
            f"（歷史參考值，tuned_on={STAGE0_REF_TUNED_ON}；不是本次的目標線）"
        )


def _split_metrics(payload: dict, split: str, setting: str) -> dict:
    """從一份 results JSON 取某切分／設定的 microF1、方向率、段數比。"""
    node = ((payload.get("per_split") or {}).get(split) or {}).get("settings") or {}
    summary = (node.get(setting) or {}).get("summary") or {}
    micro = summary.get("micro") or {}
    return {
        "f1": _num(micro.get("f1")),
        "dir": _num(summary.get("median_direction_rate")),
        "count_ratio": _num(summary.get("median_count_ratio")),
    }


def print_mode_comparison(current: dict, slice_path: Path) -> None:
    """causal 執行結束後，與 slice 模式的既有結果並列（test/dev/train）。

    對照基準是 ``--out`` 預設的 ``docs/stage1_results.json``（slice 模式的
    既有基準）。檔案不存在或它自己也是 causal 就跳過，只印一行說明。
    """
    try:
        base = json.loads(Path(slice_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        print(f"\n(找不到 slice 模式基準 {slice_path}，跳過兩模式對照)")
        return
    base_mode = ((base.get("zscore") or {}).get("mode")) or (
        (base.get("dataset") or {}).get("zscore_mode")
    )
    if base_mode == "causal":
        print(f"\n({slice_path} 也是 causal 模式，跳過兩模式對照)")
        return

    print()
    print(f"== 兩模式對照（slice={Path(slice_path).name} → "
          f"causal lookback={((current.get('zscore') or {}).get('causal_lookback'))}）==")
    print(
        f"{'split':<7}{'setting':<18}{'sliceF1':>9}{'causalF1':>10}{'delta':>8}"
        f"{'sliceCnt':>10}{'causalCnt':>11}"
    )
    for split in ("test", "dev", "train"):
        for setting in ("dir_boundary_w05", "dir_only"):
            s = _split_metrics(base, split, setting)
            c = _split_metrics(current, split, setting)
            delta = (
                None
                if s["f1"] is None or c["f1"] is None
                else c["f1"] - s["f1"]
            )
            print(
                f"{split:<7}{setting:<18}{_fmt(s['f1'], 3, 9)}"
                f"{_fmt(c['f1'], 3, 10)}{_fmt(delta, 3, 8)}"
                f"{_fmt(s['count_ratio'], 2, 10)}{_fmt(c['count_ratio'], 2, 11)}"
            )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 特徵模型實測")
    parser.add_argument("--scale", default="main", help="標注尺度（預設 main）")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="JSON 輸出路徑")
    parser.add_argument(
        "--zscore-mode",
        choices=("slice", "causal"),
        default=None,
        help="切片標準化模式（覆寫 [training].zscore_mode；預設照 config）",
    )
    parser.add_argument(
        "--skip-train-eval", action="store_true", help="不對 train 切分解碼（省時間）"
    )
    parser.add_argument(
        "--model-out",
        default=None,
        help=f"模型輸出路徑（預設 {stage1.DEFAULT_MODEL_PATH}）",
    )
    parser.add_argument("--no-save", action="store_true", help="不存模型檔")
    parser.add_argument(
        "--split-mode",
        choices=("md5", "asset"),
        default=None,
        help="切分模式（覆寫 [split].mode；預設照 config。asset＝指數/個股/基金分池）",
    )
    # 訓練意圖守門（review #18）：這支腳本會真的 fit 模型，必須明示。
    parser.add_argument(
        "--i-know-this-trains",
        action="store_true",
        help="確認要真的訓練（或改設環境變數 TRENDSEG_ALLOW_TRAIN=1）",
    )
    args = parser.parse_args(argv)

    if not (args.i_know_this_trains or os.environ.get("TRENDSEG_ALLOW_TRAIN") == "1"):
        print(
            "拒絕執行：這支腳本會真的訓練 Stage 1 模型（不是架構展示）。\n"
            "  要訓練請加 --i-know-this-trains，或先設環境變數 TRENDSEG_ALLOW_TRAIN=1。",
            file=sys.stderr,
        )
        return 2

    cfg = load_config()
    if args.zscore_mode:
        cfg.setdefault("training", {})["zscore_mode"] = args.zscore_mode
    zscore_mode, causal_lookback = zscore_settings(cfg)
    entries = list_label_entries(cfg)
    if not entries:
        print("找不到任何標注窗口（data/labelled/ 為空？）")
        return 1

    print(
        f"scale={args.scale}  windows={len(entries)}  "
        f"min_len={cfg_get(cfg, 'scale', args.scale, 'min_len', default='?')}  "
        f"window={cfg_get(cfg, 'training', 'window', default='?')}  "
        f"stride={cfg_get(cfg, 'training', 'stride', default='?')}  "
        f"zscore_mode={zscore_mode}  causal_lookback={causal_lookback}"
    )

    # ---- 1. 資料集 -------------------------------------------------------- #
    print("building dataset ...", flush=True)
    ds = build_dataset(cfg=cfg, scale=args.scale)
    print(
        f"  samples={ds['X'].shape[0]} x {ds['X'].shape[1]} x {ds['X'].shape[2]}  "
        f"instruments={len(ds['meta']['funds'])}  skipped={len(ds['meta']['skipped'])}"
    )

    # ---- 2. 切分（必須與 Stage 0 完全相同）-------------------------------- #
    codes = sorted({e.fund for e in entries})
    split_mode = (args.split_mode or cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split = bl.split_for_codes(codes, cfg=cfg, mode=split_mode)
    by_split = {
        name: [e for e in entries if e.fund in set(split[name])]
        for name in ("train", "dev", "test")
    }
    print(
        f"instruments={len(codes)}  split_mode={split_mode}  train={len(split['train'])} "
        f"dev={len(split['dev'])} test={len(split['test'])}"
    )

    overlap = set(split["train"]) & set(split["test"])
    if overlap:  # 不該發生；train 已經被污染，直接停
        print(f"FATAL: train/test 標的有交集 {sorted(overlap)}", file=sys.stderr)
        return 2

    # ---- 3. 只用 train 標的 fit ------------------------------------------ #
    train_ds = stage1.subset_dataset(ds, split["train"])
    # review #8：provenance 要記「真正訓練用的那份」，不是全量 ds；切分交集也要實算。
    test_ds = stage1.subset_dataset(ds, split["test"])
    dev_ds = stage1.subset_dataset(ds, split["dev"])
    overlap_train_test = provenance.split_overlap(train_ds, test_ds)
    overlap_train_dev = provenance.split_overlap(train_ds, dev_ds)
    print(
        f"fitting on train instruments only: samples={train_ds['X'].shape[0]} "
        f"funds={len(train_ds['meta']['funds'])}",
        flush=True,
    )
    print(
        f"  split_overlap: train∩test={len(overlap_train_test or [])} "
        f"train∩dev={len(overlap_train_dev or [])}（window_key 實算）"
    )
    models = stage1.train_stage1(train_ds, cfg)
    print(
        f"  model rows dir={models['n_rows']['direction']} "
        f"bnd={models['n_rows']['boundary']}  params={models['params']}"
    )
    if any(models["degenerate"].values()):
        print(f"  ! degenerate model(s): {models['degenerate']}", file=sys.stderr)

    # ---- 3b. 存模型（predict_stage1.py 會直接吃這個檔）-------------------- #
    model_path = None
    model_bytes = 0
    if args.no_save:
        print("  (--no-save：不寫模型檔)")
    else:
        model_path = stage1.save_model(
            models,
            args.model_out or stage1.DEFAULT_MODEL_PATH,
            window=int(cfg_get(cfg, "training", "window", default=250)),
            stride=int(cfg_get(cfg, "training", "stride", default=20)),
            train_instruments=split["train"],
            n_train_samples=int(train_ds["X"].shape[0]),
        )
        model_bytes = int(model_path.stat().st_size)
        print(
            f"模型已存：{model_path}（{model_bytes / 1024.0:.1f} KB，"
            f"{model_bytes} bytes）",
            flush=True,
        )

    # ---- 4. 逐切分解碼 ---------------------------------------------------- #
    per_split: dict[str, dict] = {}
    per_window: list[dict] = []
    for name in ("test", "dev", "train"):
        if name == "train" and args.skip_train_eval:
            per_split[name] = None
            continue
        print(f"decoding {name} ({len(by_split[name])} windows) ...", flush=True)
        data = evaluate_split(models, by_split[name], cfg, args.scale)
        per_split[name] = {
            "codes": split[name],
            "windows": len(by_split[name]),
            "settings": {
                key: {"summary": val["summary"], "failed": val["failed"]}
                for key, val in data.items()
            },
        }
        for key, val in data.items():
            per_window.extend(val["rows"])

    # ---- 5. 整體（所有解碼過的窗口）-------------------------------------- #
    rows_by_setting = {
        name: [r for r in per_window if r["setting"] == name] for name in SETTING_NAMES
    }
    overall = {name: _summarize(rows_by_setting[name]) for name in SETTING_NAMES}

    stage0 = load_stage0()
    baseline_f1 = stage0_test_f1(stage0)
    for name in ("test", "dev", "train"):
        if per_split.get(name):
            print_split(name, per_split[name]["settings"], baseline_f1)

    # ---- 6. 落檔 ---------------------------------------------------------- #
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": provenance.collect(
            REPO_ROOT,
            ds=ds,
            cfg=cfg,
            train_ds=train_ds,
            test_ds=test_ds,
            split_overlap_value=overlap_train_test,
        ),
        "stage": 1,
        "scale": args.scale,
        "split_mode": split_mode,
        "n_windows": len(entries),
        "train_instruments": split["train"],
        "dev_instruments": split["dev"],
        "test_instruments": split["test"],
        # review #8：以前寫死 []，「test 沒被訓練過」無法證明；現在是實算的交集。
        "split_overlap_train_test": overlap_train_test,
        "split_overlap_train_dev": overlap_train_dev,
        "dataset": {
            "n_samples": int(ds["X"].shape[0]),
            "window": int(ds["X"].shape[1]),
            "n_features": int(ds["X"].shape[2]),
            "features": list(ds["meta"]["features"]),
            "n_instruments": len(ds["meta"]["funds"]),
            "skipped": ds["meta"]["skipped"],
            "truncated": ds["meta"]["truncated"],
            "zscore_mode": ds["meta"]["zscore_mode"],
            "causal_lookback": ds["meta"]["causal_lookback"],
        },
        "zscore": {
            "mode": zscore_mode,
            "causal_lookback": int(causal_lookback),
        },
        "model": {
            "type": "HistGradientBoostingClassifier",
            "params": models["params"],
            "train_rows": models["n_rows"],
            "degenerate": models["degenerate"],
            "features": models["features"],
        },
        "model_file": (
            None
            if model_path is None
            else {
                "path": (
                    str(model_path.relative_to(REPO_ROOT))
                    if model_path.is_relative_to(REPO_ROOT)
                    else str(model_path)
                ),
                "bytes": model_bytes,
            }
        ),
        "decode_settings": [
            dict(s, decode_cfg={"min_len": cfg_get(cfg, "scale", args.scale, "min_len", default=None)})
            for s in SETTINGS
        ],
        "overall": overall,
        "per_split": per_split,
        "per_window": per_window,
        "comparison": {
            "stage0_test_micro_f1": baseline_f1,
            "tuned_on": STAGE0_REF_TUNED_ON,
            "stage1_target": STAGE0_REF_F1,
            "note": (
                "stage1_target 只是 Stage 0 的歷史 test microF1 對照刻度，"
                "該值本身是在 test 上挑出來的（tuned_on=test），不是本次的目標線。"
            ),
            "stage0_json": str(STAGE0_PATH.relative_to(REPO_ROOT)),
        },
        "config": {
            "training": cfg.get("training", {}),
            "scale": cfg.get("scale", {}).get(args.scale, {}),
            "labeling": cfg.get("labeling", {}),
            "decode": cfg.get("decode", {}),
            "stage1": cfg.get("stage1", {}),
        },
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    test_summary = (per_split.get("test") or {}).get("settings") or {}
    best = None
    for name in SETTING_NAMES:
        if name == ORACLE:
            continue
        f1 = _num(((test_summary.get(name) or {}).get("summary") or {}).get("micro", {}).get("f1"))
        if f1 is not None and (best is None or f1 > best[1]):
            best = (name, f1)
    print()
    if best:
        print(
            f"stage1 best test microF1: {best[1]:.3f} ({best[0]})  "
            f"| dRef vs historical Stage0 {STAGE0_REF_F1:.3f} "
            f"(tuned_on={STAGE0_REF_TUNED_ON}) = {best[1] - STAGE0_REF_F1:+.3f}"
        )
    print(f"written: {out_path}")
    if zscore_mode == "causal":
        print_mode_comparison(payload, DEFAULT_OUT)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - 讓失敗有完整 traceback 而不是靜靜結束
        traceback.print_exc()
        raise
