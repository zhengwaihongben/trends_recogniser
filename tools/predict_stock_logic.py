#!/usr/bin/env python
"""股票 v3 趨勢推論的共用邏輯（不碰介面）。

模型由「dense 邊界/方向網路」與「段分類器」組成，設定全部讀
``config.stock.toml``；模型檔案放在 ``artifacts/stock``：

* ``dense_seed{n}_params.npz``
* ``segment_clf_seed{n}.pkl`` / ``.json``

流程：
    股價 → dense 方向/邊界機率 → dense 切段（提供候選邊界位置）
         → 段分類器 → 股票解碼器（DP）→ 個別片段標籤

對外主要函式：
    load_window_with_info : 依代碼/日期載入股價（可用快取，可選擇抓網路）
    infer_stock           : 完整推論
    redecode_stock        : 只換 boundary_weight 重新解碼
    validate_boundary_weight / default_boundary_weight
    resolve_model_dir / resolve_model_paths / load_stock_bundle
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for path in (str(ROOT), str(TOOLS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import predict_logic as L  # noqa: E402
from trendseg import dataio  # noqa: E402
from trendseg import eval as E  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_eval as SE  # noqa: E402
from trendseg import segment_decode as SD  # noqa: E402
from trendseg import segment_model as SM  # noqa: E402

ENGINE_STOCK = "stock"
ENGINE_STOCK_LABEL = "股票 v3 混合模型（dense＋段分類器）"
# 本檔可能被 `python tools/...`（頂層模組）或 `from tools import ...` 兩種方式
# 匯入；兩種情況的 predict_logic 會是不同 module 物件，兩邊都註冊才不會漏。
L.ENGINE_LABELS.setdefault(ENGINE_STOCK, ENGINE_STOCK_LABEL)
try:
    from tools import predict_logic as _PACKAGE_LOGIC

    _PACKAGE_LOGIC.ENGINE_LABELS.setdefault(ENGINE_STOCK, ENGINE_STOCK_LABEL)
except Exception:  # noqa: BLE001 - 只在套件匯入路徑存在時補登
    pass
ENGINE_LABELS = {**L.ENGINE_LABELS, ENGINE_STOCK: ENGINE_STOCK_LABEL}
DEFAULT_MODEL_DIR = ROOT / "artifacts" / "stock"
MIN_BOUNDARY_WEIGHT = 0.0
MAX_BOUNDARY_WEIGHT = 10.0
MODEL_DIR_HINT = "artifacts/stock"

_DENSE_RE = re.compile(r"^dense_seed(\d+)_params\.npz$")
_CLF_RE = re.compile(r"^segment_clf_seed(\d+)\.pkl$")


# ---------------------------------------------------------------------------
# 顯示 / 驗證
# ---------------------------------------------------------------------------


def current_cfg() -> dict:
    """讀取股票設定（``config.stock.toml``）。"""
    return SC.load_stock_config()


def default_boundary_weight(cfg: dict | None = None) -> float:
    """設定檔 ``[stock_decode].boundary_weight`` 的預設值。"""
    cfg = cfg if cfg is not None else current_cfg()
    value = dataio.cfg_get(cfg, "stock_decode", "boundary_weight", default=0.0)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(number):
        return 0.0
    return number


def validate_boundary_weight(value) -> float:
    """檢查 λ_b；合法範圍 0–10（含端點）。"""
    if value is None or isinstance(value, bool):
        raise ValueError("邊界權重必須是 0–10 的數字")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("邊界權重必須是 0–10 的數字") from exc
    if not np.isfinite(number):
        raise ValueError("邊界權重必須是有限數字")
    if number < MIN_BOUNDARY_WEIGHT or number > MAX_BOUNDARY_WEIGHT:
        raise ValueError(
            f"邊界權重必須在 {MIN_BOUNDARY_WEIGHT:g}–{MAX_BOUNDARY_WEIGHT:g} 之間"
        )
    return number


def resolve_model_dir(path: Path | str | None = None) -> Path:
    """把模型目錄解析成絕對路徑；空白 = 預設 ``artifacts/stock``。"""
    text = str(path).strip() if path is not None else ""
    if not text:
        return DEFAULT_MODEL_DIR
    target = Path(text).expanduser()
    if not target.is_absolute():
        target = ROOT / target
    return target


def display_model_dir(path: Path | str | None = None) -> str:
    """盡量用專案相對路徑顯示模型目錄。"""
    target = resolve_model_dir(path)
    try:
        return target.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(target)


def _seed_of(pattern: re.Pattern, name: str) -> int | None:
    match = pattern.match(name)
    return int(match.group(1)) if match else None


def resolve_model_paths(
    model_dir: Path | str | None = None, ensemble: bool = True
) -> tuple[list[Path], list[Path]]:
    """找出一組可用的 (dense, segment) 種子模型。

    資料夾內的 `dense_seed{n}_params.npz` 必須和 `segment_clf_seed{n}.pkl`
    成對；``ensemble=False`` 時只取最小的那個種子。回傳
    ``(dense_paths, clf_paths)``，兩者順序一致。
    """
    directory = resolve_model_dir(model_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"找不到模型目錄：{directory}")

    dense: dict[int, Path] = {}
    for path in directory.iterdir():
        if path.is_file():
            seed = _seed_of(_DENSE_RE, path.name)
            if seed is not None:
                dense[seed] = path

    clf: dict[int, Path] = {}
    for path in directory.iterdir():
        if path.is_file():
            seed = _seed_of(_CLF_RE, path.name)
            if seed is not None:
                clf[seed] = path

    if not dense:
        raise FileNotFoundError(
            f"模型目錄 {directory} 裡找不到 dense_seed*_params.npz"
        )
    if not clf:
        raise FileNotFoundError(
            f"模型目錄 {directory} 裡找不到 segment_clf_seed*.pkl"
        )

    dense_seeds = set(dense)
    clf_seeds = set(clf)
    missing_clf = sorted(dense_seeds - clf_seeds)
    missing_dense = sorted(clf_seeds - dense_seeds)
    if missing_clf or missing_dense:
        parts = []
        if missing_clf:
            parts.append(
                "dense 有但 segment 缺少種子 " + ", ".join(map(str, missing_clf))
            )
        if missing_dense:
            parts.append(
                "segment 有但 dense 缺少種子 " + ", ".join(map(str, missing_dense))
            )
        raise ValueError(
            f"模型種子不成對（{directory}）：" + "；".join(parts)
        )

    seeds = sorted(dense_seeds)
    if not ensemble:
        seeds = seeds[:1]
    return [dense[s] for s in seeds], [clf[s] for s in seeds]


def describe_model_dir(
    model_dir: Path | str | None = None, ensemble: bool = True
) -> str:
    """給介面用的模型摘要文字（不載入模型）。"""
    try:
        dense, clf = resolve_model_paths(model_dir, ensemble=ensemble)
    except (FileNotFoundError, ValueError) as exc:
        return f"模型：{exc}"
    seeds = [(_seed_of(_DENSE_RE, p.name) or p.name) for p in dense]
    files = (
        f"dense_seed{s}_params.npz ＋ segment_clf_seed{s}.pkl"
        if len(seeds) == 1
        else f"{len(seeds)} 個種子（種子 {', '.join(map(str, seeds))}）"
    )
    return f"{display_model_dir(model_dir)}　·　{files}"


def model_name_for(seed_count: int, ensemble: bool) -> str:
    """結果摘要裡顯示的模型名稱。"""
    if ensemble and seed_count > 1:
        return f"stock_v3_hybrid({seed_count} seeds)"
    return "stock_v3_hybrid(seed0)"


def load_stock_bundle(
    model_dir: Path | str | None = None, ensemble: bool = True
) -> dict:
    """載入 dense 參數與段分類器 ensemble。"""
    dense_paths, clf_paths = resolve_model_paths(model_dir, ensemble=ensemble)
    dense_params = SE.load_dense_params(dense_paths)
    classifier = SM.load_ensemble(clf_paths)
    return {
        "dense_params": dense_params,
        "classifier": classifier,
        "dense_paths": dense_paths,
        "clf_paths": clf_paths,
        "model_dir": resolve_model_dir(model_dir),
        "ensemble": bool(ensemble),
        "model_name": model_name_for(len(dense_paths), ensemble),
    }


# ---------------------------------------------------------------------------
# 資料載入
# ---------------------------------------------------------------------------


def resolve_fund_code(
    fund: str,
    cfg: dict | None = None,
    start: str | None = None,
    end: str | None = None,
) -> str:
    """把使用者輸入的代碼轉成資料/標註檔使用的裸代碼。

    * ``US.AAPL`` → ``AAPL``（標註檔用裸代碼）
    * ``SH600519`` / ``SZ000001`` 若該窗口有裸代碼標註，回裸代碼
    * 指數代碼（SH000001、SZ399001…）保留原樣，避免抓成個股
    * 已標註的窗口以實際標註檔為準
    """
    cfg = cfg if cfg is not None else current_cfg()
    raw = str(fund).strip().upper()
    if not raw:
        raise ValueError("請輸入股票代碼")

    candidates: list[str] = []
    if raw.startswith("US."):
        candidates.append(raw[3:])
    candidates.append(raw)
    if re.fullmatch(r"(SH|SZ)\d{6}", raw):
        candidates.append(raw[2:])
    candidates = list(dict.fromkeys(c for c in candidates if c))

    if start and end:
        for code in candidates:
            try:
                if dataio.label_path_for(code, start, end, cfg).exists():
                    return code
            except Exception:
                continue

    if raw.startswith("US."):
        return raw[3:]
    if re.fullmatch(r"(SH|SZ)\d{6}", raw) and not (
        raw.startswith("SH000") or raw.startswith("SZ399")
    ):
        return raw[2:]
    return raw


def load_stock_window(
    fund: str,
    start: str,
    end: str,
    cfg: dict | None = None,
    *,
    allow_fetch: bool = True,
    timeout: float = 15.0,
    on_fetch=None,
    code: str | None = None,
):
    """載入股票窗口，回傳 ``(nav_df, actual_code, fetch_info)``。

    加入 ``allow_fetch`` 的本地模式；錯誤訊息裡的「基金」改成「股票」，
    讓使用者知道抓的是股價。
    """
    cfg = cfg if cfg is not None else current_cfg()
    actual = code or resolve_fund_code(fund, cfg, start, end)
    try:
        frame, info = L.load_window_with_fetch(
            actual,
            start,
            end,
            cfg=cfg,
            allow_fetch=allow_fetch,
            timeout=timeout,
            on_fetch=on_fetch,
        )
    except FileNotFoundError as exc:
        message = str(exc).replace("基金", "股票")
        raise FileNotFoundError(message) from exc
    return frame, actual, info


# ---------------------------------------------------------------------------
# 推論
# ---------------------------------------------------------------------------


def _decode_overrides(cfg: dict, boundary_weight: float) -> dict:
    return SE.apply_decode_overrides(
        cfg, {"boundary_weight": float(boundary_weight)}
    )


def _extra_positions(dense_segments: dict, index) -> list[int]:
    positions: set[int] = set()
    for pred_segments in dense_segments.values():
        positions.update(int(p) for p in E.boundary_positions(pred_segments, index))
    return sorted(positions)


def _stock_result_from_segments(
    *,
    nav_df,
    segments,
    dir_probs,
    bnd_probs,
    index,
    cfg: dict,
    boundary_weight: float,
    gold_df,
    gold_note,
    model_name: str,
    model_dir: Path,
    classifier,
    extra_positions: list[int],
    n_model_seeds: int,
) -> dict:
    ecfg = _decode_overrides(cfg, boundary_weight)
    merge_span = dataio.cfg_get(
        ecfg, "stock_decode", "merge_short_span", default=None
    )
    try:
        merge_span = int(merge_span) if merge_span is not None else None
    except (TypeError, ValueError):
        merge_span = None
    result = L._finish_result(
        nav_df=nav_df,
        segments=segments,
        dir_probs=dir_probs,
        bnd_probs=bnd_probs,
        index=index,
        cfg=cfg,
        engine=ENGINE_STOCK,
        model_name=model_name,
        boundary_weight=float(boundary_weight),
        gold_df=gold_df,
        gold_note=gold_note,
        granularity=L.GRANULARITY_BALANCED,
        merge_short_span=merge_span,
    )
    result["stock_model_dir"] = str(model_dir)
    result["_classifier"] = classifier
    result["_extra_positions"] = list(extra_positions)
    summary = result.setdefault("summary", {})
    summary["engine"] = ENGINE_STOCK
    summary["engine_text"] = ENGINE_STOCK_LABEL
    summary["stock_model_dir"] = str(model_dir)
    summary["n_model_seeds"] = int(n_model_seeds)
    return result


def infer_stock(
    nav_df,
    model_dir: Path | str | None = None,
    cfg: dict | None = None,
    *,
    boundary_weight: float | None = None,
    gold_df=None,
    gold_note: str | None = None,
    ensemble: bool = True,
    model_name: str | None = None,
) -> dict:
    """用股票 v3 模型做一次完整推論。

    回傳的結果格式和 :func:`predict_logic.infer` 相同（nav_df/index/
    dir_probs/bnd_probs/segments/cfg/engine/model_name/boundary_weight/
    summary），另外帶私有欄位供 ``redecode_stock`` 重用。
    """
    cfg = cfg if cfg is not None else current_cfg()
    frame = L.normalize_nav_dataframe(nav_df)
    if len(frame) < 2:
        raise ValueError("至少需要 2 個交易日才能切段")

    weight = (
        default_boundary_weight(cfg)
        if boundary_weight is None
        else boundary_weight
    )
    weight = validate_boundary_weight(weight)

    bundle = load_stock_bundle(model_dir, ensemble=ensemble)
    dir_probs, bnd_probs = SE.dense_window_probs(
        bundle["dense_params"], frame, cfg
    )
    index = frame.index
    rs = SE._rs()
    dense_segments = rs.decode_all(dir_probs, bnd_probs, index, cfg)
    extra = _extra_positions(dense_segments, index)
    ecfg = _decode_overrides(cfg, weight)
    decoded = SD.decode_segments(
        frame["log_nav"].to_numpy(dtype=float),
        bundle["classifier"],
        n_days=len(index),
        boundary_raw=bnd_probs,
        cfg=ecfg,
        direction_probs=dir_probs,
        extra_positions=extra,
    )
    segments = SD.segments_to_labels(decoded["segments"], index)
    name = model_name or bundle["model_name"]
    return _stock_result_from_segments(
        nav_df=frame,
        segments=segments,
        dir_probs=dir_probs,
        bnd_probs=bnd_probs,
        index=index,
        cfg=cfg,
        boundary_weight=weight,
        gold_df=gold_df,
        gold_note=gold_note,
        model_name=name,
        model_dir=bundle["model_dir"],
        classifier=bundle["classifier"],
        extra_positions=extra,
        n_model_seeds=len(bundle["dense_params"]),
    )


def redecode_stock(
    result: dict,
    boundary_weight: float | None = None,
    cfg: dict | None = None,
) -> dict:
    """只改 ``[stock_decode].boundary_weight`` 重新解碼，不重跑網路。"""
    cfg = cfg if cfg is not None else (result.get("cfg") or current_cfg())
    weight = (
        default_boundary_weight(cfg)
        if boundary_weight is None
        else boundary_weight
    )
    weight = validate_boundary_weight(weight)

    classifier = result.get("_classifier")
    if classifier is None:
        mid = result.get("stock_model_dir")
        bundle = load_stock_bundle(mid, ensemble=True)
        classifier = bundle["classifier"]
        result["_classifier"] = classifier
        result["stock_model_dir"] = str(bundle["model_dir"])

    index = result["index"]
    ecfg = _decode_overrides(cfg, weight)
    extra = result.get("_extra_positions")
    if extra is None:
        rs = SE._rs()
        dense_segments = rs.decode_all(
            result["dir_probs"], result["bnd_probs"], index, cfg
        )
        extra = _extra_positions(dense_segments, index)
    decoded = SD.decode_segments(
        result["nav_df"]["log_nav"].to_numpy(dtype=float),
        classifier,
        n_days=len(index),
        boundary_raw=result["bnd_probs"],
        cfg=ecfg,
        direction_probs=result["dir_probs"],
        extra_positions=list(extra),
    )
    segments = SD.segments_to_labels(decoded["segments"], index)
    return _stock_result_from_segments(
        nav_df=result["nav_df"],
        segments=segments,
        dir_probs=result["dir_probs"],
        bnd_probs=result["bnd_probs"],
        index=index,
        cfg=cfg,
        boundary_weight=weight,
        gold_df=result.get("gold_df"),
        gold_note=result.get("gold_note"),
        model_name=result.get("model_name") or "stock_v3_hybrid",
        model_dir=Path(result.get("stock_model_dir") or DEFAULT_MODEL_DIR),
        classifier=classifier,
        extra_positions=list(extra),
        n_model_seeds=int(
            (result.get("summary") or {}).get("n_model_seeds")
            or len(resolve_model_paths(result.get("stock_model_dir"), ensemble=True)[0])
        ),
    )


__all__ = [
    "ENGINE_STOCK",
    "ENGINE_STOCK_LABEL",
    "ENGINE_LABELS",
    "DEFAULT_MODEL_DIR",
    "MODEL_DIR_HINT",
    "current_cfg",
    "default_boundary_weight",
    "validate_boundary_weight",
    "resolve_model_dir",
    "display_model_dir",
    "resolve_model_paths",
    "describe_model_dir",
    "load_stock_bundle",
    "resolve_fund_code",
    "load_stock_window",
    "infer_stock",
    "redecode_stock",
]
