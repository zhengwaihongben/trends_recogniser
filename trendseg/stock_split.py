# -*- coding: utf-8 -*-
"""股票專用 split（symbol-disjoint、A/US 分層）與 manifest。

設計（`stock_trend_plan.md` §3.2）：
- 以 symbol 為單位；同一股票的所有窗口都在同一個 split。
- 先按市場分層（A 股：純數字；美股：字母），再用 ``hash(seed:symbol)`` 排序決定
  dev/test；test 符號一經凍結不可改動（split 檔記錄 by_symbol）。
- 新版本（v2）以 ``[stock_split].base_file`` 沿用上一版凍結的 ``by_symbol``，
  只刷新補標後的新窗口；``freeze_file`` 指向新版本檔，不覆寫舊 manifest。
- manifest 記錄每個標注窗口的 split、段數、交易日數、檔名與 sha256。

這個模組只做切分與 manifest 讀寫，不訓練模型；完全獨立於統一模型的
`baseline.split_for_codes()`。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

from . import dataio as D
from .fileio import atomic_write_text
from .labeling import load_labels

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "dev", "test")
MANIFEST_VERSION = "stock_split_v2"


# --------------------------------------------------------------------------- #
# 設定與路徑
# --------------------------------------------------------------------------- #
def _split_settings(cfg: dict | None) -> tuple[int, list[float], str]:
    block = (cfg or {}).get("stock_split") or {}
    seed = int(block.get("seed", 20261218))
    ratios = block.get("ratios", [0.70, 0.15, 0.15])
    ratios = [float(r) for r in ratios]
    if len(ratios) != 3 or sum(ratios) <= 0:
        raise ValueError(f"[stock_split].ratios 必須是三個正數，收到 {ratios!r}")
    stratify = str(block.get("stratify_by", "market")).strip().lower()
    if stratify != "market":
        raise ValueError(
            f"[stock_split].stratify_by 只支援 'market'，收到 {stratify!r}"
        )
    return seed, ratios, stratify


def manifest_path(cfg: dict | None = None, path: Path | str | None = None) -> Path:
    """split manifest 路徑（顯式 path > config freeze_file）。"""
    if path is not None:
        p = Path(path)
    else:
        raw = D.cfg_get(
            cfg, "stock_split", "freeze_file", default="data/stock/split_v2.json"
        )
        p = Path(str(raw))
    if not p.is_absolute():
        p = ROOT / p
    return p


def market_of(symbol: str) -> str:
    """A 股（純數字 6 位）→ 'A'；其餘（美股字母 ticker）→ 'US'。"""
    s = str(symbol).strip()
    return "A" if s.isdigit() else "US"


# --------------------------------------------------------------------------- #
# 切分
# --------------------------------------------------------------------------- #
def _allocate(n: int, ratios: list[float]) -> tuple[int, int]:
    """回傳 (n_dev, n_test)；其餘 n - dev - test 當 train。"""
    total = sum(ratios)
    r_dev, r_test = ratios[1] / total, ratios[2] / total
    if n < 3:
        return 0, 0
    n_dev = max(1, int(round(n * r_dev)))
    n_test = max(1, int(round(n * r_test)))
    while n_dev + n_test > n - 1:
        if n_dev >= n_test and n_dev > 1:
            n_dev -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    return n_dev, n_test


def _hash_key(seed: int, symbol: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{symbol}".encode("utf-8")).hexdigest()


def make_split(
    symbols,
    cfg: dict | None = None,
    *,
    seed: int | None = None,
    ratios: list[float] | None = None,
) -> dict:
    """建立 symbol-disjoint、按市場分層的 split（純函式、決定性）。

    Returns:
        dict: ``{"train": [...], "dev": [...], "test": [...],
        "by_symbol": {...}, "markets": {"A": {...}, "US": {...}}}``
    """
    cfg_seed, cfg_ratios, _strat = _split_settings(cfg)
    seed = cfg_seed if seed is None else int(seed)
    ratios = cfg_ratios if ratios is None else [float(r) for r in ratios]
    uniq = sorted({str(s).strip() for s in symbols if str(s).strip()})
    out = {name: [] for name in SPLITS}
    by_symbol: dict[str, str] = {}
    markets: dict[str, dict] = {}
    groups: dict[str, list[str]] = {}
    for sym in uniq:
        groups.setdefault(market_of(sym), []).append(sym)
    for market in sorted(groups):
        syms = sorted(groups[market], key=lambda s: (_hash_key(seed, s), s))
        n_dev, n_test = _allocate(len(syms), ratios)
        test = syms[:n_test]
        dev = syms[n_test : n_test + n_dev]
        train = syms[n_test + n_dev :]
        for name, part in (("test", test), ("dev", dev), ("train", train)):
            out[name].extend(part)
            for s in part:
                by_symbol[s] = name
        markets[market] = {
            "n_symbols": len(syms),
            "train": sorted(train),
            "dev": sorted(dev),
            "test": sorted(test),
        }
    for name in SPLITS:
        out[name].sort()
    out["by_symbol"] = by_symbol
    out["markets"] = markets
    out["seed"] = seed
    out["ratios"] = ratios
    return out


def extend_split(base_doc: dict, assignments: dict[str, str]) -> dict:
    """以顯式指派把新 symbol 加入既有凍結 split，舊 symbol 分組不動。

    v3 補標新代號時使用：先以 v2 凍結的 ``by_symbol`` 為底，再由人工在批次
    計畫中給定新 symbol 的 split（可在標注前固定，避免看過 GT 後才挑選）。
    同一 symbol 若已在舊 split 且指派不同會拒絕；指派相同則視為幂等。

    Returns:
        dict: 與 :func:`make_split` 相同形狀（train/dev/test 清單、by_symbol、
        markets、seed、ratios）。
    """
    if not isinstance(base_doc, dict) or not isinstance(base_doc.get("by_symbol"), dict):
        raise ValueError("base split 缺少 by_symbol")
    base = {str(k): str(v) for k, v in base_doc["by_symbol"].items()}
    for sym, split in base.items():
        if split not in SPLITS:
            raise ValueError(f"base split 的 {sym} 有非法 split {split!r}")
    out = dict(base)
    for raw_symbol, raw_split in (assignments or {}).items():
        symbol = str(raw_symbol).strip()
        split = str(raw_split).strip()
        if not symbol:
            raise ValueError("symbol 不可為空")
        if split not in SPLITS:
            raise ValueError(f"split 必須是 {SPLITS} 之一，收到 {split!r}")
        if symbol in out:
            if out[symbol] != split:
                raise ValueError(
                    f"symbol {symbol} 已凍結在 {out[symbol]}，不可改成 {split}"
                )
            continue
        out[symbol] = split
    split_lists = {name: sorted(s for s, v in out.items() if v == name) for name in SPLITS}
    markets: dict[str, dict] = {}
    for name in SPLITS:
        for symbol in split_lists[name]:
            block = markets.setdefault(market_of(symbol), {"n_symbols": 0})
            block.setdefault(name, []).append(symbol)
    for block in markets.values():
        block["n_symbols"] = sum(len(block.get(n, [])) for n in SPLITS)
        for name in SPLITS:
            block[name] = sorted(block.get(name, []))
    result = {name: split_lists[name] for name in SPLITS}
    result.update(
        {
            "by_symbol": out,
            "markets": {m: markets[m] for m in sorted(markets)},
            "seed": base_doc.get("seed"),
            "ratios": base_doc.get("ratios"),
        }
    )
    return result


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _window_key(entry) -> str:
    return f"{entry.fund}_{entry.start:%Y%m%d}_{entry.end:%Y%m%d}"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_manifest_rows(cfg: dict, by_symbol: dict[str, str]) -> list[dict]:
    """掃 `data/stock/labelled` 全部窗口，依 ``by_symbol`` 指派 split。"""
    entries = D.list_label_entries(cfg)
    rows: list[dict] = []
    unknown: list[str] = []
    for entry in entries:
        split = by_symbol.get(entry.fund)
        if split is None:
            unknown.append(entry.fund)
            continue
        nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
        labels_df = load_labels(entry.path)
        main = labels_df[labels_df["scale"] == "main"] if "scale" in labels_df else labels_df
        rows.append(
            {
                "key": _window_key(entry),
                "symbol": entry.fund,
                "market": market_of(entry.fund),
                "file": _rel(entry.path),
                "sha256": _file_sha256(entry.path),
                "split": split,
                "start": entry.start.isoformat(),
                "end": entry.end.isoformat(),
                "trading_days": int(len(nav)),
                "segments": int(len(main)),
            }
        )
    if unknown:
        raise ValueError(
            "下列符號不在凍結的 split by_symbol 裡（新增符號必須重新產生 split 版本）："
            f"{sorted(set(unknown))}"
        )
    rows.sort(key=lambda r: (r["symbol"], r["start"], r["end"]))
    return rows


def build_manifest(cfg: dict, *, force: bool = False) -> dict:
    """產生 manifest；沿用 freeze 檔（沒有時沿用 base_file）的 split 只刷新窗口列。

    新版本補標流程：在 config 設定新的 ``freeze_file`` 並把 ``base_file`` 指向上一版
    凍結 manifest，即可保留同一批 symbol 分組、只加入新標注窗口。``force`` 會重新
    計算 split（可能改變 test 符號，僅在開發初期使用）。
    """
    path = manifest_path(cfg)
    existing = None
    if path.exists() and not force:
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
    base = None
    if existing is None and not force:
        base_raw = D.cfg_get(cfg, "stock_split", "base_file", default=None)
        if base_raw:
            base_path = Path(str(base_raw))
            if not base_path.is_absolute():
                base_path = ROOT / base_path
            if base_path.exists():
                try:
                    base = json.loads(base_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    base = None
    source = existing if (existing and isinstance(existing.get("by_symbol"), dict)) else base
    configured_version = str(
        D.cfg_get(cfg, "stock_split", "version", default=MANIFEST_VERSION)
    )
    labels_symbols = sorted({e.fund for e in D.list_label_entries(cfg)})
    if source and isinstance(source.get("by_symbol"), dict):
        split = {
            "by_symbol": dict(source["by_symbol"]),
            "seed": source.get("seed"),
            "ratios": source.get("ratios"),
        }
        # 用既有 by_symbol 重建 split 清單；不重算 hash 以免動到凍結的 test
        split.update({name: sorted([s for s, v in split["by_symbol"].items() if v == name]) for name in SPLITS})
        missing = [s for s in labels_symbols if s not in split["by_symbol"]]
        if missing:
            raise ValueError(
                f"凍結的 split 不含新符號 {missing}；請以 --force 重新產生 split 版本"
            )
        stale = [s for s in split["by_symbol"] if s not in labels_symbols]
        if stale:
            raise ValueError(f"split 紀錄含已不在標注目錄的符號 {stale}")
        markets: dict[str, dict] = {}
        for name in SPLITS:
            for s in split[name]:
                markets.setdefault(market_of(s), {"n_symbols": 0}).setdefault(name, []).append(s)
        for market, block in markets.items():
            block["n_symbols"] = sum(len(block.get(n, [])) for n in SPLITS)
        split["markets"] = markets
        if existing:
            version = existing.get("version") or configured_version
            generated_at = existing.get("generated_at") or datetime.now().isoformat(timespec="seconds")
        else:
            version = configured_version
            generated_at = datetime.now().isoformat(timespec="seconds")
    else:
        seed, ratios, _ = _split_settings(cfg)
        split = make_split(labels_symbols, cfg)
        version = configured_version
        generated_at = datetime.now().isoformat(timespec="seconds")
    rows = build_manifest_rows(cfg, split["by_symbol"])

    # ---- 不變量 ----
    for name in SPLITS:
        overlap = set(split["train"]) & set(split[name]) if name != "train" else set()
        if name != "train" and overlap:
            raise AssertionError(f"split 洩漏：train ∩ {name} = {sorted(overlap)}")
    for row in rows:
        if split["by_symbol"][row["symbol"]] != row["split"]:
            raise AssertionError(f"split 不一致：{row['key']}")

    return {
        "version": version,
        "generated_at": generated_at,
        "seed": split.get("seed"),
        "ratios": split.get("ratios"),
        "stratify_by": "market",
        "split": {name: list(split[name]) for name in SPLITS},
        "by_symbol": dict(split["by_symbol"]),
        "markets": {
            m: {
                "n_symbols": d.get("n_symbols", len(d.get("train", [])) + len(d.get("dev", [])) + len(d.get("test", []))),
                **{k: sorted(v) for k, v in d.items() if isinstance(v, list)},
            }
            for m, d in split.get("markets", {}).items()
        },
        "windows": rows,
    }


def write_manifest(doc: dict, path: Path | str | None = None) -> Path:
    p = Path(path) if path is not None else manifest_path({})
    if not p.is_absolute():
        p = ROOT / p
    atomic_write_text(p, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    return p


def load_manifest(path: Path | str | None = None, cfg: dict | None = None) -> dict:
    p = manifest_path(cfg, path)
    if not p.exists():
        raise FileNotFoundError(
            f"找不到股票 split manifest：{p}（先跑 scripts/build_stock_manifest.py）"
        )
    return json.loads(p.read_text(encoding="utf-8"))
