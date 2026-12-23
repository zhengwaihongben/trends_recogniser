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


# --------------------------------------------------------------------------- #
# test 封存（freeze）
# --------------------------------------------------------------------------- #
FREEZE_VERSION = "stock_test_freeze_v1"
TEST_ROW_FIELDS = (
    "key",
    "symbol",
    "market",
    "file",
    "sha256",
    "split",
    "start",
    "end",
    "trading_days",
    "segments",
)
FREEZE_RULES = (
    "封存 test 的窗口、標籤檔與原始淨值檔不可修改或刪除；任何改動都必須建立新的 split 版本與新的 test。",
    "封存 test 不得用於訓練、特徵、模型、解碼、超參數、早停或模型選擇，只用於一次最終報告或事後稽核。",
    "後續 split 版本必須保留已封存 test 符號的既有分組；不得把封存 test 資料併入 train/dev。乾淨評估必須使用新指派、從未參與模型決策的 test 子集。",
)


def _canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def test_windows_digest(rows: list[dict]) -> str:
    """test 窗口列的 canonical sha256（含原始淨值檔資訊，若 freeze 有記錄）。"""
    normalized = [
        {
            k: row.get(k)
            for k in (*TEST_ROW_FIELDS, "nav_file", "nav_sha256")
        }
        for row in rows
    ]
    normalized.sort(key=lambda r: str(r.get("key", "")))
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def window_nav_path(
    cfg: dict | None, symbol: str, start, end
) -> Path | None:
    """找出 `load_window_nav` 會使用的原始淨值檔（不連網、不建檔）。"""
    code = str(symbol).strip()
    lo, hi = D.as_day(start), D.as_day(end)
    exact = D.get_raw_dir(cfg) / D.raw_filename(code, lo, hi)
    if exact.is_file():
        return exact
    archived = D.retired_path(code, lo, hi, cfg)
    if archived.is_file():
        return archived
    cached = D.cached_nav_path(code)
    if cached is not None:
        return Path(cached)
    stock_cached = D.cached_stock_nav_path(code)
    if stock_cached is not None:
        return Path(stock_cached)
    return None


def _rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def freeze_test_doc(
    manifest_doc: dict,
    *,
    manifest_path: Path | str | None = None,
    cfg: dict | None = None,
    nav_paths: dict[str, Path | str | None] | None = None,
    frozen_at: str | None = None,
    reason: str = "",
    name: str | None = None,
    rules: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """建立 test 封存紀錄。

    逐列抄錄 manifest 的 test 窗口（含標籤檔 sha256），再用 ``window_nav_path``
    找出原始淨值檔並記錄其 sha256。``nav_paths`` 可讓測試注入指定原始檔；
    ``cfg`` 為 None 且未給 ``nav_paths`` 時只封存標籤與窗口，不記錄原始淨值。
    """
    if not isinstance(manifest_doc, dict):
        raise ValueError("manifest 必須是 dict")
    version = str(manifest_doc.get("version") or "")
    rows = [
        row for row in (manifest_doc.get("windows") or []) if row.get("split") == "test"
    ]
    if not rows:
        raise ValueError("manifest 沒有 test 窗口，無法封存")
    split = manifest_doc.get("split") or {}
    test_symbols = sorted(str(s) for s in (split.get("test") or []))
    row_symbols = sorted({str(r.get("symbol")) for r in rows})
    if not test_symbols:
        test_symbols = row_symbols
    if test_symbols != row_symbols:
        raise ValueError(
            f"manifest test 符號與 test 窗口列不一致：symbols={test_symbols} rows={row_symbols}"
        )
    leaked = sorted(
        set(test_symbols)
        & (set(split.get("train") or []) | set(split.get("dev") or []))
    )
    if leaked:
        raise ValueError(f"test 符號與 train/dev 重疊：{leaked}")

    frozen_rows: list[dict] = []
    for raw in rows:
        row = {k: raw.get(k) for k in TEST_ROW_FIELDS}
        if row.get("split") != "test":
            raise ValueError(f"窗口 {row.get('key')} 不是 test")
        nav_file = None
        nav_hash = None
        source = None
        if nav_paths is not None:
            source = nav_paths.get(str(row.get("key")))
        elif cfg is not None:
            source = window_nav_path(cfg, row["symbol"], row["start"], row["end"])
        if source is not None:
            p = Path(source)
            if not p.is_absolute():
                p = ROOT / p
            if not p.is_file():
                raise FileNotFoundError(
                    f"窗口 {row['key']} 的原始淨值檔不存在：{p}"
                )
            nav_file = _rel_to_root(p)
            nav_hash = _file_sha256(p)
        row["nav_file"] = nav_file
        row["nav_sha256"] = nav_hash
        frozen_rows.append(row)
    frozen_rows.sort(key=lambda r: str(r.get("key")))

    manifest_rel = None
    manifest_sha = None
    if manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_absolute():
            mp = ROOT / mp
        manifest_rel = _rel_to_root(mp)
        if mp.is_file():
            manifest_sha = _file_sha256(mp)

    return {
        "freeze_version": FREEZE_VERSION,
        "name": name or f"{version}_test",
        "manifest_version": version,
        "manifest_file": manifest_rel,
        "manifest_file_sha256": manifest_sha,
        "frozen_at": frozen_at or datetime.now().isoformat(timespec="seconds"),
        "reason": reason,
        "test_symbols": test_symbols,
        "n_test_symbols": len(test_symbols),
        "n_test_windows": len(frozen_rows),
        "n_test_segments": sum(int(r.get("segments") or 0) for r in frozen_rows),
        "n_test_trading_days": sum(int(r.get("trading_days") or 0) for r in frozen_rows),
        "test_windows_sha256": test_windows_digest(frozen_rows),
        "test_windows": frozen_rows,
        "rules": list(rules) if rules is not None else list(FREEZE_RULES),
    }


def verify_test_freeze(
    freeze_doc: dict,
    manifest_doc: dict,
    *,
    root: Path | str | None = ROOT,
    check_files: bool = True,
) -> dict:
    """驗證 test 封存紀錄未被改動、manifest test 列仍一致、檔案 hash 仍一致。"""
    if not isinstance(freeze_doc, dict):
        raise ValueError("freeze 紀錄必須是 dict")
    if freeze_doc.get("freeze_version") != FREEZE_VERSION:
        raise ValueError(
            f"不支援的 freeze_version：{freeze_doc.get('freeze_version')!r}"
        )
    frozen = freeze_doc.get("test_windows")
    if not isinstance(frozen, list) or not frozen:
        raise ValueError("freeze 紀錄缺少 test_windows")
    if test_windows_digest(frozen) != freeze_doc.get("test_windows_sha256"):
        raise ValueError("freeze 紀錄的 test_windows_sha256 不一致（封存檔可能被改動）")

    manifest_rows = [
        row for row in (manifest_doc.get("windows") or []) if row.get("split") == "test"
    ]
    if not manifest_rows:
        raise ValueError("目前 manifest 沒有 test 窗口")
    frozen_keys = sorted(str(r.get("key")) for r in frozen)
    current_keys = sorted(str(r.get("key")) for r in manifest_rows)
    if frozen_keys != current_keys:
        raise ValueError("目前 manifest 的 test 窗口集合與封存紀錄不一致")
    by_key = {str(r.get("key")): r for r in manifest_rows}
    for row in frozen:
        cur = by_key[str(row.get("key"))]
        for field in TEST_ROW_FIELDS:
            if cur.get(field) != row.get(field):
                raise ValueError(
                    f"窗口 {row.get('key')} 的 {field} 與封存紀錄不一致："
                    f"{cur.get(field)!r} != {row.get(field)!r}"
                )

    version = str(manifest_doc.get("version") or "")
    if freeze_doc.get("manifest_version") and version != freeze_doc.get("manifest_version"):
        raise ValueError(
            f"manifest version {version!r} 與封存紀錄 "
            f"{freeze_doc.get('manifest_version')!r} 不一致"
        )
    split = manifest_doc.get("split") or {}
    current_symbols = sorted(str(s) for s in (split.get("test") or []))
    if current_symbols != sorted(str(s) for s in freeze_doc.get("test_symbols") or []):
        raise ValueError("目前 manifest 的 test 符號清單與封存紀錄不一致")
    for other in ("train", "dev"):
        overlap = sorted(
            set(current_symbols) & {str(s) for s in (split.get(other) or [])}
        )
        if overlap:
            raise ValueError(f"test 符號與 {other} 重疊：{overlap}")

    if check_files:
        base = Path(root) if root is not None else ROOT
        for row in frozen:
            for kind, file_field, hash_field in (
                ("標籤檔", "file", "sha256"),
                ("原始淨值檔", "nav_file", "nav_sha256"),
            ):
                raw = row.get(file_field)
                if not raw:
                    continue
                p = Path(str(raw))
                if not p.is_absolute():
                    p = base / p
                if not p.is_file():
                    raise ValueError(f"封存的{kind}不存在：{p}")
                if _file_sha256(p) != row.get(hash_field):
                    raise ValueError(f"封存的{kind} hash 不一致：{p}")

    return {
        "ok": True,
        "test_symbols": sorted(str(s) for s in freeze_doc.get("test_symbols") or []),
        "n_test_windows": len(frozen),
        "n_test_segments": sum(int(r.get("segments") or 0) for r in frozen),
        "n_test_trading_days": sum(int(r.get("trading_days") or 0) for r in frozen),
        "test_windows_sha256": freeze_doc.get("test_windows_sha256"),
    }
