"""Stage 0 baseline 對照組：跑三個不用 ML 的預測器並印表 + 落 JSON。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B scripts\\run_baseline.py

    # 可選參數
    --scale main     # 標注尺度（預設 main）
    --limit N        # 只跑前 N 個窗口（除錯用）
    --out PATH       # JSON 輸出路徑（預設 docs/baseline_stage0.json）

流程：``dataio.list_label_entries`` → 每個窗口 ``train_data.build_window`` 取
``nav_index``、金標段由該窗口標注 CSV 經 ``eval.segments_from_labels`` 取得 →
三個 baseline 各產生逐日標籤 → ``baseline.labels_to_segments`` 統一轉段 →
``eval.evaluate_window`` 評分 → 依 ``baseline.stage0_split`` 分組彙總。

只印表與寫檔，不訓練任何模型、不改任何既有檔案。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import traceback
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import baseline as bl  # noqa: E402
from trendseg.dataio import (  # noqa: E402
    cfg_get,
    list_label_entries,
    load_config,
    load_window_nav,
)
from trendseg.eval import (  # noqa: E402
    boundary_positions,
    evaluate_window,
    segments_from_labels,
)
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.train_data import build_window  # noqa: E402

BASELINES = ("all_range", "hmm", "rule_slope")

DEFAULT_OUT = REPO_ROOT / "docs" / "baseline_stage0.json"


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #


def _num(value, default=None):
    """把 nan/None 統一成 None，其餘轉 float（JSON 友善）。"""
    if value is None:
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    if not clean:
        return None
    return statistics.median(clean)


def _fmt(value, digits: int = 3, width: int = 5) -> str:
    v = _num(value)
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.{digits}f}"


# --------------------------------------------------------------------------- #
# 單一窗口的評估
# --------------------------------------------------------------------------- #


def evaluate_one(entry, cfg: dict, scale: str) -> dict:
    """跑一個窗口的三個 baseline，回傳已含評分結果的一列。"""
    fund, start, end = entry.fund, entry.start, entry.end

    win = build_window(fund, start, end, cfg, scale=scale)
    nav_index = win["index"]

    # hmm / rule 需要 NAV 序列；build_window 不回傳 nav，這裡另外載入。
    nav_df = load_window_nav(fund, start, end, cfg)
    if nav_df.index.shape[0] != nav_index.shape[0]:
        raise ValueError(
            f"NAV 長度 {nav_df.index.shape[0]} != build_window index {nav_index.shape[0]}"
        )

    gold_df = load_labels(entry.path)
    gold_segs = segments_from_labels(gold_df, scale=scale)

    row = {
        "fund": fund,
        "window": entry.path.stem,
        "n_days": int(nav_index.shape[0]),
        "n_gold_segments": len(gold_segs),
        "n_gold_boundaries": int(boundary_positions(gold_segs, nav_index).shape[0]),
        "results": {},
    }

    predictors = {
        "all_range": lambda: bl.all_range_predict(nav_index),
        "hmm": lambda: bl.hmm_predict(nav_df, cfg, fund=fund, scale=scale),
        "rule_slope": lambda: bl.rule_slope_predict(nav_df, cfg, scale=scale),
    }

    for name in BASELINES:
        try:
            labels = predictors[name]()
            segs = bl.labels_to_segments(labels, nav_index)
            res = evaluate_window(nav_index, segs, gold_df, cfg)
            row["results"][name] = {
                "f1": _num(res.get("f1")),
                "precision": _num(res.get("precision")),
                "recall": _num(res.get("recall")),
                "tp": int(res.get("tp") or 0),
                "fp": int(res.get("fp") or 0),
                "fn": int(res.get("fn") or 0),
                "direction_rate": _num((res.get("direction") or {}).get("rate")),
                "direction_total": int((res.get("direction") or {}).get("total") or 0),
                "count_ratio": _num(res.get("count_ratio")),
                "n_pred_segments": int(res.get("pred_segments_count") or 0),
                "n_gold_segments": int(res.get("gold_segments_count") or 0),
                "error": None,
            }
        except Exception as exc:  # 單一 baseline 掛掉不該帶走整個窗口
            row["results"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            traceback.print_exc()

    return row


# --------------------------------------------------------------------------- #
# 彙總
# --------------------------------------------------------------------------- #


def summarize(rows: list[dict]) -> dict:
    """一群窗口 → micro / median 指標。"""
    out: dict = {"windows": len(rows), "n_gold_boundaries": 0}
    if not rows:
        return out

    instruments = sorted({r["fund"] for r in rows})
    out["instruments"] = instruments
    out["n_gold_boundaries"] = int(sum(r["n_gold_boundaries"] for r in rows))

    for name in BASELINES:
        res = [r["results"].get(name) or {} for r in rows]
        ok = [x for x in res if not x.get("error")]
        tp = sum(int(x.get("tp") or 0) for x in ok)
        fp = sum(int(x.get("fp") or 0) for x in ok)
        fn = sum(int(x.get("fn") or 0) for x in ok)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        # 2tp/(2tp+fp+fn) 在 tp=0 時明確給 0.0（全 range baseline 就是這種情形），
        # 避免 precision 無定義害 micro F1 變成 None。
        micro_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
        blocked = [x for x in res if x.get("error")]

        out[name] = {
            "windows": len(rows),
            "windows_ok": len(ok),
            "windows_error": len(blocked),
            "errors": sorted({x["error"] for x in blocked}),
            "micro": {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": _num(precision),
                "recall": _num(recall),
                "f1": _num(micro_f1),
            },
            "median_f1": _median([x.get("f1") for x in ok]),
            "median_direction_rate": _median([x.get("direction_rate") for x in ok]),
            "median_count_ratio": _median([x.get("count_ratio") for x in ok]),
        }
    return out


def per_instrument(rows: list[dict]) -> list[dict]:
    """每個 instrument 一列（同一檔的多個窗口合併成 micro + median）。"""
    by_fund: dict[str, list[dict]] = {}
    for row in rows:
        by_fund.setdefault(row["fund"], []).append(row)

    out = []
    for fund in sorted(by_fund):
        sub = by_fund[fund]
        item = {
            "fund": fund,
            "is_index": bl.is_index_code(fund),
            "windows": len(sub),
            "n_gold_boundaries": int(sum(r["n_gold_boundaries"] for r in sub)),
            "n_gold_segments": int(sum(r["n_gold_segments"] for r in sub)),
            "baselines": {},
        }
        for name in BASELINES:
            res = [r["results"].get(name) or {} for r in sub]
            ok = [x for x in res if not x.get("error")]
            tp = sum(int(x.get("tp") or 0) for x in ok)
            fp = sum(int(x.get("fp") or 0) for x in ok)
            fn = sum(int(x.get("fn") or 0) for x in ok)
            p = tp / (tp + fp) if (tp + fp) else None
            r = tp / (tp + fn) if (tp + fn) else None
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
            item["baselines"][name] = {
                "f1": _num(f1),
                "tp": tp, "fp": fp, "fn": fn,
                "median_direction_rate": _median([x.get("direction_rate") for x in ok]),
                "median_count_ratio": _median([x.get("count_ratio") for x in ok]),
                "n_pred_segments": int(sum(int(x.get("n_pred_segments") or 0) for x in ok)),
                "error": None if len(ok) == len(res) else "partial",
            }
        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# 印表
# --------------------------------------------------------------------------- #


HEADER = (
    f"{'code':<10}{'wins':>4}{'bnds':>5}  "
    f"{'all_range f1':>12}{'dir':>6}{'cnt':>6}  "
    f"{'hmm f1':>7}{'dir':>6}{'cnt':>6}  "
    f"{'rule f1':>8}{'dir':>6}{'cnt':>6}"
)


def print_split_table(split: str, stats: dict, rows: list[dict]) -> None:
    print()
    print(f"== split = {split} ==  "
          f"{stats['windows']} 窗口 / {len(stats['instruments'])} 檔 / "
          f"{stats['n_gold_boundaries']} 條金標邊界")
    print(HEADER)
    for item in rows:
        cells = f"{item['fund']:<10}{item['windows']:>4}{item['n_gold_boundaries']:>5}  "
        for name in BASELINES:
            b = item["baselines"][name]
            cells += f"{_fmt(b['f1'], 3, 12)}{_fmt(b['median_direction_rate'], 3, 6)}" \
                     f"{_fmt(b['median_count_ratio'], 2, 6)}  "
        print(cells)
    print("-- micro / median --")
    for name in BASELINES:
        b = stats[name]
        print(
            f"  {name:<10} windows={b['windows_ok']}/{b['windows']:<3} "
            f"microF1={_fmt(b['micro']['f1'], 3, 6)} "
            f"(P={_fmt(b['micro']['precision'], 3, 5)} R={_fmt(b['micro']['recall'], 3, 5)}) "
            f"medianF1={_fmt(b['median_f1'], 3, 6)} "
            f"medianDir={_fmt(b['median_direction_rate'], 3, 6)} "
            f"medianCnt={_fmt(b['median_count_ratio'], 2, 6)}"
        )
        if b["errors"]:
            for err in b["errors"]:
                print(f"    ! {err}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 0 baseline 對照組")
    parser.add_argument("--scale", default="main", help="標注尺度（預設 main）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 個窗口")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="JSON 輸出路徑")
    args = parser.parse_args(argv)

    cfg = load_config()
    entries = list_label_entries(cfg)
    if args.limit:
        entries = entries[: args.limit]
    if not entries:
        print("找不到任何標注窗口（data/labelled/ 為空？）")
        return 1

    print(f"scale={args.scale}  windows={len(entries)}  min_len="
          f"{cfg_get(cfg, 'scale', args.scale, 'min_len', default='?')}")

    codes = sorted({e.fund for e in entries})
    split = bl.stage0_split(codes)
    print(f"instruments={len(codes)}  "
          f"train={len(split['train'])} dev={len(split['dev'])} test={len(split['test'])}")

    results: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    failed: list[str] = []
    for i, entry in enumerate(entries, 1):
        try:
            row = evaluate_one(entry, cfg, args.scale)
        except Exception as exc:
            failed.append(f"{entry.fund} {entry.path.stem}: {type(exc).__name__}: {exc}")
            print(f"  [skip] {entry.path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        where = "test" if entry.fund in split["test"] else \
                "dev" if entry.fund in split["dev"] else "train"
        results[where].append(row)
        if i % 20 == 0:
            print(f"  ... {i}/{len(entries)}", file=sys.stderr)

    per_split: dict[str, dict] = {}
    for where in ("train", "dev", "test"):
        per_split[where] = {
            "codes": split[where],
            "summary": summarize(results[where]),
            "by_instrument": per_instrument(results[where]),
        }
        print_split_table(where, per_split[where]["summary"], per_split[where]["by_instrument"])

    overall = summarize(results["train"] + results["dev"] + results["test"])

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scale": args.scale,
        "limit": args.limit,
        "n_windows": len(entries),
        "n_windows_ok": len(results["train"]) + len(results["dev"]) + len(results["test"]),
        "failed_windows": failed,
        "label_order": list(bl.LABEL_ORDER),
        "baselines": list(BASELINES),
        "split": split,
        "split_sizes": {k: {"instruments": len(v)} for k, v in split.items()},
        "overall": overall,
        "per_split": per_split,
        "config": {
            "prelabel": cfg.get("prelabel", {}),
            "scale": cfg.get("scale", {}).get(args.scale, {}),
            "labeling": cfg.get("labeling", {}),
        },
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(f"written: {out_path}")
    print(f"failed windows: {len(failed)}")
    return 0  # 個別窗口失敗不改變 exit code（JSON 的 failed_windows 已記錄）


if __name__ == "__main__":
    sys.exit(main())
