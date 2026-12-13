# -*- coding: utf-8 -*-
"""把既有實驗結果（stage 1 / stage 2 JSON）按資產類別彙總。

用途
----
`docs/stage1_results.json` / `docs/stage2_results.json` 的指標是「所有標的混在
一起」的 micro-F1。個股在舊切分裡幾乎全在 train（test 只有 600028 一檔），
所以那些數字對個股沒有意義。這支腳本把結果按 `trendseg.assets` 的類別
（index / stock / fund）重新彙總，讓「統一的模型對個股到底行不行」有數字可看。

用法::

    python scripts/report_by_asset.py                          # stage2 test，全部種子平均
    python scripts/report_by_asset.py --split dev --runs all
    python scripts/report_by_asset.py --results docs/stage1_results.json --per-symbol

只讀 JSON，不讀 NAV、不重訓。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import assets, dataio  # noqa: E402

DEFAULT_STAGE2 = ROOT / "docs" / "stage2_results.json"
DEFAULT_STAGE1 = ROOT / "docs" / "stage1_results.json"
SPLITS = ("train", "dev", "test")


def _micro(rows: list[dict]) -> dict:
    """列集合（每列有 tp/fp/fn）→ micro P/R/F1。"""
    tp = sum(int(r.get("tp") or 0) for r in rows)
    fp = sum(int(r.get("fp") or 0) for r in rows)
    fn = sum(int(r.get("fn") or 0) for r in rows)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _rows_stage1(payload: dict, split: str, setting: str) -> list[dict]:
    """stage1：`per_window` 每列是一個 (窗口, setting)，挑出指定切分與 setting。"""
    rows = []
    for row in payload.get("per_window") or []:
        if str(row.get("setting")) != setting:
            continue
        fund = str(row.get("fund") or "")
        # per_window 沒有 split 欄位：用 manifest/切分清單反查，呼叫端已篩過 fund。
        rows.append(
            {
                "fund": fund,
                "window": row.get("window"),
                "tp": row.get("tp"),
                "fp": row.get("fp"),
                "fn": row.get("fn"),
                "f1": row.get("f1"),
            }
        )
    return rows


def _rows_stage2(payload: dict, split: str, setting: str, runs: str) -> tuple[list[list[dict]], list[str]]:
    """stage2：回傳「每個 run 一組列」與 run 鍵清單。

    `per_fund[fund][setting]` 是該標的在該切分的聚合（含 windows 數與 micro）。
    """
    wanted = [
        r for r in (payload.get("runs") or [])
        if isinstance(r, dict) and (split in r)
    ]
    if runs != "all":
        wanted = [r for r in wanted if str(r.get("key")) == runs]
    per_run: list[list[dict]] = []
    keys: list[str] = []
    for run in wanted:
        keys.append(str(run.get("key")))
        block = run.get(split) or {}
        rows = []
        for fund, by_setting in (block.get("per_fund") or {}).items():
            stats = (by_setting or {}).get(setting) or {}
            rows.append(
                {
                    "fund": str(fund),
                    "tp": stats.get("micro", {}).get("tp"),
                    "fp": stats.get("micro", {}).get("fp"),
                    "fn": stats.get("micro", {}).get("fn"),
                    "f1": stats.get("median_f1"),
                    "windows": stats.get("windows"),
                }
            )
        per_run.append(rows)
    return per_run, keys


def _fmt_row(name: str, rows: list[dict], windows: int | None = None) -> str:
    micro = _micro(rows)
    n = windows if windows is not None else len(rows)
    return (
        f"{name:<6} {n:>7} {micro['tp']:>7} {micro['fp']:>6} {micro['fn']:>6} "
        f"{micro['precision']:>7.3f} {micro['recall']:>6.3f} {micro['f1']:>8.3f}"
    )


def _header() -> list[str]:
    return [
        f"{'class':<6} {'windows':>7} {'TP':>7} {'FP':>6} {'FN':>6} "
        f"{'prec':>7} {'rec':>6} {'F1':>8}",
        "-" * 58,
    ]


def report_stage2(payload: dict, args, cfg) -> int:
    per_run, keys = _rows_stage2(payload, args.split, args.setting, args.runs)
    if not per_run:
        print(f"找不到符合的 run（split={args.split} runs={args.runs}）", file=sys.stderr)
        return 1

    all_rows = [r for rows in per_run for r in rows]
    groups = assets.group_codes({r["fund"] for r in all_rows}, cfg)

    print(f"來源: {args.results}")
    print(f"stage=2  split={args.split}  setting={args.setting}  runs={len(per_run)}")
    print("（micro 由各 run 的 tp/fp/fn 先加總再算；F1 為跨 run 平均）")
    lines = _header()
    for name in assets.ASSET_CLASSES:
        wanted = set(groups[name])
        if not wanted:
            continue
        micro_rows = []
        f1s = []
        for rows in per_run:
            picked = [r for r in rows if r["fund"] in wanted]
            micro_rows.append(_micro(picked))
            f1s.extend(float(r["f1"]) for r in picked if r.get("f1") is not None)
        tp = sum(m["tp"] for m in micro_rows)
        fp = sum(m["fp"] for m in micro_rows)
        fn = sum(m["fn"] for m in micro_rows)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        n = len([r for r in per_run[0] if r["fund"] in wanted])
        lines.append(
            f"{name:<6} {n:>7} {tp:>7} {fp:>6} {fn:>6} {prec:>7.3f} {rec:>6.3f} {f1:>8.3f}"
        )
        if args.per_symbol:
            for fund in sorted(wanted):
                rows_flat = [r for rows in per_run for r in rows if r["fund"] == fund]
                lines.append("    " + _fmt_row(fund, rows_flat, windows=len(rows_flat)))
    print("\n".join(lines))

    _warn_leak(payload, all_rows, args.split)
    return 0


def _warn_leak(payload: dict, rows: list[dict], split: str) -> None:
    """stage2 的 run 帶 train_instruments：個股若同時在 train，指標就是洩漏值。"""
    runs = [r for r in (payload.get("runs") or []) if isinstance(r, dict)]
    if not runs:
        return
    train = {str(x).strip().upper() for x in (runs[0].get("train_instruments") or [])}
    if not train:
        return
    funds = {str(r.get("fund") or "").strip().upper() for r in rows}
    overlap = sorted(funds & train)
    if overlap:
        print(
            f"\n注意：{len(overlap)} 個 {split} 標的同時出現在 train_instruments"
            f"（{overlap[:6]}{'…' if len(overlap) > 6 else ''}）→ 這不是乾淨的 held-out 指標。"
        )


def report_stage1(payload: dict, args, cfg) -> int:
    rows = _rows_stage1(payload, args.split, args.setting)
    if not rows:
        print(f"找不到 setting={args.setting} 的 per_window 列", file=sys.stderr)
        return 1
    # stage1 的 per_window 沒有切分欄位，用該份 JSON 自己的 split 清單篩。
    split_funds = set(payload.get("per_split", {}).get(args.split, {}).get("funds") or [])
    if not split_funds:
        split_funds = {
            str(f).strip().upper()
            for f in (payload.get(f"{args.split}_instruments") or [])
        }
    picked = [r for r in rows if not split_funds or r["fund"].upper() in split_funds]
    groups = assets.group_codes({r["fund"] for r in picked}, cfg)

    print(f"來源: {args.results}")
    print(f"stage=1  split={args.split}  setting={args.setting}")
    lines = _header()
    for name in assets.ASSET_CLASSES:
        wanted = set(groups[name])
        if not wanted:
            continue
        part = [r for r in picked if r["fund"].upper() in wanted]
        lines.append(_fmt_row(name, part))
        if args.per_symbol:
            for fund in sorted(wanted):
                lines.append("    " + _fmt_row(fund, [r for r in part if r["fund"].upper() == fund]))
    print("\n".join(lines))
    _warn_leak(payload, picked, args.split)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按資產類別彙總 stage1/stage2 結果")
    ap.add_argument("--results", default=None, help="結果 JSON（預設自動挑 stage2，再退回 stage1）")
    ap.add_argument("--split", default="test", choices=SPLITS, help="切分（預設 test）")
    ap.add_argument("--setting", default="dir_boundary_w1", help="解碼設定名（stage1 預設值請用 dir_only）")
    ap.add_argument("--runs", default="all", help='stage2："all"（預設）或單一 run key')
    ap.add_argument("--per-symbol", action="store_true", help="再印每個標的一列")
    args = ap.parse_args(argv)

    path = Path(args.results) if args.results else (
        DEFAULT_STAGE2 if DEFAULT_STAGE2.exists() else DEFAULT_STAGE1
    )
    if not path.exists():
        print(f"找不到 {path}", file=sys.stderr)
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    args.results = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    cfg = dataio.load_config()

    if "runs" in payload:
        if args.setting == "dir_boundary_w1" and "dir_boundary_w1" not in (
            (payload["runs"][0].get(args.split) or {}).get("settings") or {}
        ):
            args.setting = next(iter((payload["runs"][0].get(args.split) or {}).get("settings") or {"dir_only": 1}))
        return report_stage2(payload, args, cfg)
    if args.setting == "dir_boundary_w1":
        args.setting = "dir_only"
    return report_stage1(payload, args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
