# -*- coding: utf-8 -*-
"""把新的股票代號／時間段批次抓進 `data/stock/non_labelled` 並產生 split 計畫。

批次設定檔（預設 ``data/stock/annotation_batch_v4.json``）列出新 symbol、標注前
固定的 split 指派，以及每個 symbol 的窗口；本腳本：

1. 讀批次設定 ``base_split``（或 ``[stock_split].base_file``）的凍結
   ``by_symbol``，用 :func:`trendseg.stock_split.extend_split` 加入新 symbol，
   舊 symbol 分組不動。
2. 逐窗用 ``stockfetch.get_range`` 取資料，寫成
   ``data/stock/non_labelled/<代碼>_<實際起>_<實際迄>.csv``，並記錄到
   ``data/stock_record.csv``；不改動 labelled。
3. 把實際日期、檔名、列數寫回批次設定檔，並寫出
   ``data/stock/split_v4_plan.json``（尚未啟用；等全部標注完成才凍結新版本）。

用法::

    python -X utf8 scripts/prepare_stock_batch.py
    python -X utf8 scripts/prepare_stock_batch.py --dry-run
    python -X utf8 scripts/prepare_stock_batch.py --refresh --force

dry-run 只驗證計畫與 split 指派、列出預定窗口，不連網也不寫檔。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import fetch  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402
from trendseg import stockfetch  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402

DEFAULT_SPEC = ROOT / "data" / "stock" / "annotation_batch_v4.json"
DEFAULT_PLAN = ROOT / "data" / "stock" / "split_v4_plan.json"


def _rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _rooted(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def load_batch_spec(path: str | Path) -> dict:
    return json.loads(_rooted(path).read_text(encoding="utf-8"))


def validate_batch_spec(spec: dict, base_doc: dict) -> dict[str, str]:
    """驗證批次並回傳 symbol → split 指派（只允許新 symbol）。"""
    if not isinstance(spec, dict) or not isinstance(spec.get("symbols"), list):
        raise ValueError("批次設定缺少 symbols 清單")
    if not spec["symbols"]:
        raise ValueError("批次設定沒有任何 symbol")
    base = base_doc.get("by_symbol") or {}
    seen: set[str] = set()
    assignments: dict[str, str] = {}
    for item in spec["symbols"]:
        symbol = str(item.get("symbol", "")).strip()
        split = str(item.get("split", "")).strip()
        if not symbol:
            raise ValueError("symbol 不可為空")
        if symbol in seen:
            raise ValueError(f"symbol {symbol} 在批次中重複")
        seen.add(symbol)
        if split not in SS.SPLITS:
            raise ValueError(f"{symbol} 的 split 必須是 {SS.SPLITS} 之一，收到 {split!r}")
        if symbol in base:
            raise ValueError(
                f"{symbol} 已在凍結的 base split（{base[symbol]}）；"
                "此流程只加入新 symbol，不重分舊 symbol"
            )
        expected_market = "A" if symbol.isdigit() else "US"
        declared = str(item.get("market") or expected_market).strip().upper()
        if declared != expected_market:
            raise ValueError(f"{symbol} 的 market={declared} 與代碼不符（應為 {expected_market}）")
        windows = item.get("windows")
        if not isinstance(windows, list) or not windows:
            raise ValueError(f"{symbol} 沒有任何窗口")
        prev_end = None
        seen_ranges: set[tuple[str, str]] = set()
        for win in windows:
            start = D.as_day(str(win.get("requested_start") or win.get("start")))
            end = D.as_day(str(win.get("requested_end") or win.get("end")))
            if start >= end:
                raise ValueError(f"{symbol} 窗口 {start}..{end} 不合法")
            key = (start.isoformat(), end.isoformat())
            if key in seen_ranges:
                raise ValueError(f"{symbol} 窗口重複：{key}")
            seen_ranges.add(key)
            if prev_end is not None and start <= prev_end:
                raise ValueError(
                    f"{symbol} 窗口重疊：{start} 不晚於前一個窗口結束日 {prev_end}"
                )
            prev_end = end
        assignments[symbol] = split
    return assignments


def build_split_plan(
    base_doc: dict,
    assignments: dict[str, str],
    *,
    base_split: str,
    batch: str,
    pending_windows: list[dict],
    version: str = "stock_split_v3_plan",
    status: str = "awaiting_labels",
) -> dict:
    extended = SS.extend_split(base_doc, assignments)
    return {
        "version": version,
        "status": status,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "base_split": base_split,
        "batch": batch,
        "seed": extended.get("seed"),
        "ratios": extended.get("ratios"),
        "stratify_by": "market",
        "split": {name: extended[name] for name in SS.SPLITS},
        "by_symbol": extended["by_symbol"],
        "markets": extended["markets"],
        "pending_windows": pending_windows,
    }


def _existing_rows(path: Path, fallback: int) -> int:
    try:
        return max(0, sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1)
    except OSError:
        return fallback


def prepare_batch(
    spec_path: str | Path,
    cfg: dict,
    *,
    dry_run: bool = False,
    force: bool = False,
    refresh: bool = False,
) -> tuple[dict, dict]:
    spec_path = _rooted(spec_path)
    spec = load_batch_spec(spec_path)
    base_split_raw = spec.get("base_split") or D.cfg_get(
        cfg, "stock_split", "base_file", default="data/stock/split_v2.json"
    )
    base_path = _rooted(str(base_split_raw))
    base_doc = json.loads(base_path.read_text(encoding="utf-8"))
    assignments = validate_batch_spec(spec, base_doc)
    adjust = str(spec.get("adjust") or "hfq").strip().lower()
    raw_dir = D.get_raw_dir(cfg)
    label_dir = D.get_label_dir(cfg)
    out_spec = copy.deepcopy(spec)
    out_spec["base_split"] = _rel(base_path)
    pending_windows: list[dict] = []
    records: list[stockfetch.StockRecord] = []
    planned = 0

    for item in out_spec["symbols"]:
        symbol = str(item["symbol"]).strip()
        item["market"] = "A" if symbol.isdigit() else "US"
        resolved: list[dict] = []
        prev_last = None
        for win in item["windows"]:
            start = D.as_day(str(win.get("requested_start") or win.get("start")))
            end = D.as_day(str(win.get("requested_end") or win.get("end")))
            if dry_run:
                target = raw_dir / D.raw_filename(
                    stockfetch.file_code(symbol), start, end
                )
                print(
                    f"{symbol}  {item['split']:5s}  {start.isoformat()}..{end.isoformat()}"
                    f"  → {_rel(target)}（dry-run）"
                )
                resolved.append(
                    {
                        "requested_start": start.isoformat(),
                        "requested_end": end.isoformat(),
                        "status": "planned",
                    }
                )
                pending_windows.append(
                    {
                        "key": f"{symbol}_{start:%Y%m%d}_{end:%Y%m%d}",
                        "symbol": symbol,
                        "market": item["market"],
                        "split": item["split"],
                        "start": start.isoformat(),
                        "end": end.isoformat(),
                        "file": "",
                        "status": "planned",
                    }
                )
                planned += 1
                continue

            frame = stockfetch.get_range(
                symbol,
                start.isoformat(),
                end.isoformat(),
                adjust=adjust,
                refresh=refresh,
            )
            first = D.as_day(str(frame["Date"].iloc[0]))
            last = D.as_day(str(frame["Date"].iloc[-1]))
            if prev_last is not None and first <= prev_last:
                raise ValueError(
                    f"{symbol} 實際窗口重疊：{first} 不晚於前一個窗口結束日 {prev_last}"
                )
            prev_last = last
            target = raw_dir / D.raw_filename(
                stockfetch.file_code(symbol), first, last
            )
            label_hit = label_dir / target.name
            if label_hit.exists():
                raise ValueError(
                    f"{symbol} 的窗口 {target.name} 已存在於 labelled：{_rel(label_hit)}"
                )
            existed = target.exists()
            if existed and not force:
                status = "existing"
            else:
                fetch.write_nav_csv(frame, target)
                status = "overwritten" if existed else "fetched"
            rows = _existing_rows(target, len(frame))
            source = stockfetch.source_for(symbol)
            normalized = stockfetch.normalize_code(symbol)
            records.append(
                stockfetch.StockRecord(
                    code=normalized,
                    name=str(item.get("name") or ""),
                    adjust=adjust,
                    start=first,
                    end=last,
                    rows=rows,
                    first_date=first,
                    last_date=last,
                    source=source,
                    file=str(target),
                )
            )
            resolved.append(
                {
                    "requested_start": start.isoformat(),
                    "requested_end": end.isoformat(),
                    "start": first.isoformat(),
                    "end": last.isoformat(),
                    "file": _rel(target),
                    "rows": rows,
                    "source": source,
                    "status": status,
                }
            )
            pending_windows.append(
                {
                    "key": f"{symbol}_{first:%Y%m%d}_{last:%Y%m%d}",
                    "symbol": symbol,
                    "market": item["market"],
                    "split": item["split"],
                    "start": first.isoformat(),
                    "end": last.isoformat(),
                    "file": _rel(target),
                    "rows": rows,
                    "source": source,
                    "status": status,
                }
            )
            planned += 1
        item["windows"] = resolved

    if dry_run:
        print(f"\n[dry-run] {len(out_spec['symbols'])} 個新 symbol、{planned} 個窗口；未寫檔")
        return out_spec, {}

    if records:
        stockfetch.append_records(records)
    out_spec["status"] = "ready_to_label"
    out_spec["updated_at"] = datetime.now().isoformat(timespec="seconds")
    plan_path_raw = spec.get("planned_split") or _rel(DEFAULT_PLAN)
    planned_version = str(spec.get("planned_version") or "stock_split_v3_plan")
    plan = build_split_plan(
        base_doc,
        assignments,
        base_split=_rel(base_path),
        batch=_rel(spec_path),
        pending_windows=pending_windows,
        version=planned_version,
    )
    plan["generated_at"] = datetime.now().isoformat(timespec="seconds")
    if spec.get("planned_split"):
        plan_path = _rooted(str(spec["planned_split"]))
    else:
        plan_path = DEFAULT_PLAN
    atomic_write_text(spec_path, json.dumps(out_spec, ensure_ascii=False, indent=2) + "\n")
    atomic_write_text(plan_path, json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(
        f"寫出 {_rel(spec_path)} 與 {_rel(plan_path)}；"
        f"新 symbol {len(assignments)}、窗口 {planned}；records {len(records)}"
    )
    return out_spec, plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="抓取新股票代號批次並產生 split 計畫")
    parser.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    parser.add_argument("--spec", default=str(DEFAULT_SPEC), help="批次設定 JSON")
    parser.add_argument("--dry-run", action="store_true", help="只驗證/列印，不連網、不寫檔")
    parser.add_argument("--force", action="store_true", help="同名 non_labelled 檔已存在時覆寫")
    parser.add_argument("--refresh", action="store_true", help="忽略全歷史快取重新抓取")
    args = parser.parse_args(argv)

    cfg = D.load_config(args.config)
    if not cfg:
        print(f"[ERROR] 讀不到設定：{args.config}", file=sys.stderr)
        return 2
    try:
        prepare_batch(
            args.spec,
            cfg,
            dry_run=args.dry_run,
            force=args.force,
            refresh=args.refresh,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
