"""把**已訓練**的 Stage 2（純 numpy CNN）模型套到未標注窗口，印出趨勢段清單。

與 `predict_stage1.py` 對標：同樣不需要標注檔，只要窗口有淨值就能出段；差別只在
推論引擎是 `run_stage2.window_probs()`（`model.forward()` → softmax(dir) /
sigmoid(bnd)），而不是 Stage 1 的手工特徵模型。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 scripts\\predict_stage2.py ^
        --window 001092_20191201_20220331

    # 等價寫法（自己拆）
    ... scripts\\predict_stage2.py --fund 001092 --start 20191201 --end 20220331

    # 可選參數
    --window ...            # 可重複；格式 <code>_<YYYYMMDD>_<YYYYMMDD>
    --model PATH            # 參數檔（預設 artifacts/stage2_<mode>_seed0_params.npz，
                            #   <mode> 由 config 的 [training].zscore_mode 決定）
    --mode {slice,causal}   # 切片標準化方式（預設由參數檔名推斷；要與模型訓練時一致）
    --out-json PATH         # 另存 JSON
    --boundary-weight 0.5   # 覆寫 config 的 decode.boundary_weight

推論**完全重用** `run_stage2.window_probs()`：`dataio.load_window_nav()` 取 NAV →
`[training].window` / `[training].stride` 切片（現為 200/20，尾端補一片貼齊尾端）→
每片用該片自身的 mean/std（``slice``）或整窗因果標準化（``causal``）→
`model.forward()` → 重疊日平均 → `decode.decode_segments()`。窗口短於一個切片時
沿用 `run_stage2.inference_slices()` 的「整窗一片」規則，不另寫第二套。

`parse_window()` / `decode_thresholds()` / 印表函式直接從 `predict_stage1` import，
兩支 CLI 的參數錯誤訊息與輸出格式因此保證一致。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import traceback
from datetime import date, datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
#: run_stage2.py / predict_stage1.py 與本檔同在 scripts/，直接 import 共用同一條路徑。
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from trendseg.dataio import cfg_get, load_config, load_window_nav  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.model import load_params  # noqa: E402
from predict_stage1 import (  # noqa: E402
    decode_thresholds,
    export_cli,
    export_payload,
    parse_window,
    print_thresholds,
    print_window,
    segment_rows,
)
from run_stage2 import window_probs  # noqa: E402
from trendseg.train_data import zscore_settings  # noqa: E402

LABELS = ("up", "down", "range")
MODES = ("slice", "causal")


def default_model_path(cfg: dict | None = None) -> Path:
    """內建參數檔：``artifacts/stage2_<mode>_seed0_params.npz``。

    ``<mode>`` 來自 `[training].zscore_mode`（`run_stage2.py` 就是照這個模式
    命名與訓練的）。寫死 ``slice`` 會讓 causal 模型被另一種標準化推論，是
    review #20/#11 的隱性 train/infer 不一致。
    """
    mode, _lookback = zscore_settings(load_config() if cfg is None else cfg)
    return Path("artifacts") / f"stage2_{mode}_seed0_params.npz"


#: 匯入時快照（`--help` 文案用）；實際解析一律走 `default_model_path()`。
DEFAULT_MODEL_PATH = default_model_path()


# --------------------------------------------------------------------------- #
# config 覆寫
# --------------------------------------------------------------------------- #
def inference_cfg(
    base: dict,
    mode: str | None = None,
    boundary_weight=None,
    fine: bool = False,
) -> dict:
    """複製 config 並選擇性覆寫切片模式／解碼邊界權重（不動原 dict）。

    Parameters
    ----------
    base
        `dataio.load_config()` 的回傳值。
    mode
        ``"slice"`` / ``"causal"``；``None`` 代表照 config。
    boundary_weight
        覆寫 ``decode.boundary_weight``；``None`` 代表照 config。
    fine
        ``True`` = 細分模式：不併短段（``merge_short_span=0``）、邊界權重至少 0.08。
    """
    out = copy.deepcopy(base)
    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"未知的切片模式：{mode!r}（可用 {list(MODES)}）")
        out.setdefault("training", {})["zscore_mode"] = mode
    if fine:
        out.setdefault("decode", {})["merge_short_span"] = 0
        current = float((out.get("decode") or {}).get("boundary_weight", 0.05) or 0.0)
        out["decode"]["boundary_weight"] = max(current, 0.08)
    if boundary_weight is not None:
        out.setdefault("decode", {})["boundary_weight"] = float(boundary_weight)
    return out


# --------------------------------------------------------------------------- #
# 推論
# --------------------------------------------------------------------------- #
def direction_share(dir_probs) -> dict:
    """逐日 argmax 的比例（不做 DP、不管 min_len，只是給人看的分布）。"""
    arr = np.asarray(dir_probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return {name: 0.0 for name in LABELS}
    labels = np.argmax(arr, axis=1)
    total = float(len(labels))
    return {name: float((labels == i).sum()) / total for i, name in enumerate(LABELS)}


def predict_window(params, nav_df, cfg: dict, decode_cfg: dict | None = None) -> dict:
    """一個未標注窗口 → 逐日機率 + 解碼段清單（Stage 2 引擎）。

    Parameters
    ----------
    params
        `trendseg.model.load_params()` 的回傳值（`npz`）。
    nav_df
        `dataio.load_window_nav()` 的回傳值（index=交易日，含 ``nav``）。
    cfg
        切片用 config（``[training].window`` / ``stride`` / ``zscore_mode``）。
    decode_cfg
        解碼用 config；``None`` 代表與 ``cfg`` 相同。

    Returns
    -------
    dict
        ``{"index", "dir_probs", "bnd_probs", "segments", "rows",
        "thresholds", "direction_share", "n_uncovered", "uncovered_from"}``。
    """
    index = nav_df.index
    if isinstance(params, (list, tuple)):
        parts = [window_probs(m, nav_df, cfg) for m in params]
        dir_probs = np.mean([np.asarray(p[0], dtype=np.float64) for p in parts], axis=0)
        bnd_probs = np.mean([np.asarray(p[1], dtype=np.float64) for p in parts], axis=0)
    else:
        dir_probs, bnd_probs = window_probs(params, nav_df, cfg)
    used_cfg = cfg if decode_cfg is None else decode_cfg
    segments = decode_segments(dir_probs, index, used_cfg, bnd_probs)

    row_sums = (
        np.asarray(dir_probs, dtype=np.float64).sum(axis=1)
        if len(dir_probs)
        else np.zeros(0)
    )
    uncovered = np.flatnonzero(row_sums < 1e-9)
    return {
        "index": index,
        "dir_probs": dir_probs,
        "bnd_probs": bnd_probs,
        "segments": segments,
        "rows": segment_rows(segments, index),
        "thresholds": decode_thresholds(used_cfg),
        "direction_share": direction_share(dir_probs),
        "n_uncovered": int(uncovered.size),
        "uncovered_from": (
            None if uncovered.size == 0 else str(index[int(uncovered[0])].date())
        ),
    }


def resolve_path(path) -> Path:
    """相對路徑一律以專案根目錄為基準（與其他 CLI 一致）。"""
    out = Path(path)
    return out if out.is_absolute() else REPO_ROOT / out


# --------------------------------------------------------------------------- #
# 參數檔自我描述（review #20）
# --------------------------------------------------------------------------- #
def params_meta(path) -> dict:
    """讀 npz 內的 ``meta_*`` 純量（``load_params`` 會刻意把它們濾掉）。

    舊檔沒有 ``meta_*`` 時回空 dict，呼叫端要能接受「未知」而不是假裝知道。
    """
    src = Path(path)
    if src.suffix != ".npz" and src.with_suffix(".npz").exists():
        src = src.with_suffix(".npz")
    meta: dict = {}
    try:
        with np.load(src) as data:
            for key in data.files:
                if not key.startswith("meta_"):
                    continue
                arr = np.asarray(data[key]).reshape(-1)
                meta[key[len("meta_"):]] = int(arr[0]) if arr.size else None
    except (OSError, ValueError):
        return {}
    return meta


def params_hidden(params: dict) -> int | None:
    """由參數本身推回 hidden 維度（``res_w`` 的欄數）；缺 ``res_w`` 回 None。"""
    res = params.get("res_w")
    if res is None:
        return None
    arr = np.asarray(res)
    return int(arr.shape[1]) if arr.ndim == 2 else None


def model_hidden(params: dict, meta: dict, path) -> int:
    """模型檔的 hidden 維度；檔案內部自相矛盾時丟 ``ValueError``。"""
    from_res = params_hidden(params)
    if from_res is None:
        raise ValueError(f"參數檔缺少 res_w，無法判斷 hidden 維度（{path}）")
    meta_hidden = meta.get("hidden")
    if meta_hidden is not None and int(meta_hidden) != from_res:
        raise ValueError(
            f"參數檔內部不一致：meta_hidden={meta_hidden} 但 res_w 推回 hidden={from_res}（{path}）"
        )
    return from_res


def infer_mode_from_name(path) -> str | None:
    """從檔名推斷 zscore 模式（``stage2_causal_seed1_params.npz`` → ``causal``）。"""
    stem = Path(path).stem.lower()
    hits = [mode for mode in MODES if mode in stem]
    if len(hits) == 1:
        return hits[0]
    return None


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="用已訓練的 Stage 2（numpy CNN）模型對未標注窗口出段（不需要標注檔）"
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"參數檔路徑（預設 {DEFAULT_MODEL_PATH}）；"
            "檔名含 slice/causal 時可據此推斷 --mode"
        ),
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="用官方 3 個種子（seed0/1/2）平均機率推論（預設關閉；需 artifacts 內三個 npz）",
    )
    parser.add_argument(
        "--fine",
        action="store_true",
        help="細分模式：不併短段（merge_short_span=0）且 boundary_weight 至少 0.08，段數更多",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default=None,
        help=(
            "切片標準化方式（預設：從參數檔檔名推斷，推斷不到才用 "
            "[training].zscore_mode；必須與模型訓練時一致）"
        ),
    )
    parser.add_argument(
        "--window",
        action="append",
        default=None,
        metavar="CODE_YYYYMMDD_YYYYMMDD",
        help="窗口（可重複），例如 001092_20191201_20220331",
    )
    parser.add_argument("--fund", default=None, help="基金代碼（搭配 --start/--end）")
    parser.add_argument("--start", default=None, help="起日 YYYYMMDD")
    parser.add_argument("--end", default=None, help="迄日 YYYYMMDD")
    parser.add_argument("--out-json", default=None, help="另存 JSON（選填）")
    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=None,
        help="覆寫 config 的 decode.boundary_weight（預設照 config）",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="匯出目錄（預設 outputs；相對路徑以專案根目錄為基準）",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="一次匯出 segments CSV + 逐日 CSV + JSON 到 --out-dir",
    )
    parser.add_argument(
        "--out-csv", default=None, metavar="PATH", help="另存分段 CSV（可給目錄）"
    )
    parser.add_argument(
        "--out-daily", default=None, metavar="PATH", help="另存逐日 CSV（可給目錄）"
    )
    parser.add_argument(
        "--no-daily-probs",
        action="store_true",
        help="逐日 CSV 只輸出 date/nav/log_nav/label（不含機率）",
    )
    args = parser.parse_args(argv)

    # ---- 窗口清單 --------------------------------------------------------- #
    windows: list[tuple[str, date, date]] = []
    try:
        for text in args.window or []:
            windows.append(parse_window(text))
        trio = (args.fund, args.start, args.end)
        if any(trio):
            if not all(trio):
                print(
                    "參數錯誤：--fund / --start / --end 必須三個一起給"
                    "（或改用 --window CODE_YYYYMMDD_YYYYMMDD）",
                    file=sys.stderr,
                )
                return 2
            windows.append(
                parse_window(
                    f"{args.fund.strip()}_{args.start.strip()}_{args.end.strip()}"
                )
            )
    except ValueError as exc:
        print(f"參數錯誤：{exc}", file=sys.stderr)
        return 2

    if not windows:
        print(
            "沒有指定窗口。用法：\n"
            "  python -X utf8 scripts\\predict_stage2.py --window 001092_20191201_20220331\n"
            "  python -X utf8 scripts\\predict_stage2.py --fund 001092 --start 20191201 --end 20220331",
            file=sys.stderr,
        )
        return 2

    # ---- 參數檔 + 模式解析（review #20）----------------------------------- #
    # 內建路徑依 config 的模式解析（causal → stage2_causal_seed0...），
    # 所以「預設模型」與「預設標準化」永遠是同一套；--model 仍可覆寫。
    builtin_path = default_model_path()
    model_path = resolve_path(args.model or builtin_path)
    ensemble_root = resolve_path(builtin_path.parent)

    base_cfg = load_config()
    cfg_mode = cfg_get(base_cfg, "training", "zscore_mode", default=None)

    # 模式來源優先序：--mode > 參數檔檔名 > ensemble 預設檔名 > config。
    # 檔名是最可靠的證據：run_stage2.py 一律存成 stage2_<mode>_seed<n>_params.npz。
    if args.mode is not None:
        mode, mode_source = args.mode, "--mode"
    else:
        mode, mode_source = infer_mode_from_name(model_path), f"檔名 {model_path.name}"
        if mode is None and args.ensemble:
            mode = infer_mode_from_name(builtin_path)
            mode_source = f"檔名 {builtin_path.name}"
        if mode is None:
            mode_source = ""
    if mode is None and cfg_mode in MODES:
        mode, mode_source = cfg_mode, "[training].zscore_mode"
    if mode is None:
        print(
            f"參數錯誤：無法從參數檔名推斷 --mode（{model_path.name}），"
            f"請明確指定 --mode {'|'.join(MODES)}",
            file=sys.stderr,
        )
        return 2
    if args.mode is not None and not args.ensemble:
        inferred = infer_mode_from_name(model_path)
        if inferred is not None and inferred != mode:
            print(
                f"  ! 警告：--mode={mode} 與參數檔名推斷的 {inferred} 不一致；"
                "若模型是以另一種標準化訓練的，推論結果會失真。"
            )

    ensemble_paths = [
        ensemble_root / f"stage2_{mode}_seed{seed}_params.npz" for seed in (0, 1, 2)
    ]
    if args.ensemble:
        missing = [p for p in ensemble_paths if not p.is_file()]
        if missing:
            print(
                f"讀取模型失敗：找不到 ensemble 參數檔 {missing[0]}"
                f"（mode={mode}；請先跑 scripts/run_stage2.py 產生三個種子）",
                file=sys.stderr,
            )
            return 1
        for path in ensemble_paths:
            file_mode = infer_mode_from_name(path)
            if file_mode is not None and file_mode != mode:
                print(
                    f"參數錯誤：ensemble 參數檔 {path.name} 的模式是 {file_mode}，"
                    f"與解析出的 mode={mode} 不一致（用 --mode 指定正確的模式）",
                    file=sys.stderr,
                )
                return 2
        paths = ensemble_paths
    else:
        if not model_path.is_file():
            print(
                f"讀取模型失敗：找不到參數檔 {model_path}"
                "（先用 scripts/run_stage2.py 訓練，或改用 --model PATH）",
                file=sys.stderr,
            )
            return 1
        paths = [model_path]

    metas = [params_meta(p) for p in paths]
    try:
        loaded = [load_params(p) for p in paths]
        hidden_dims = [
            model_hidden(params=one, meta=meta, path=path)
            for one, meta, path in zip(loaded, metas, paths)
        ]
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"讀取模型失敗：{exc}", file=sys.stderr)
        return 1
    if args.ensemble and len(set(hidden_dims)) > 1:
        print(
            f"參數錯誤：ensemble 參數檔的 hidden 維度不一致 {hidden_dims}"
            f"（{', '.join(p.name for p in paths)}）",
            file=sys.stderr,
        )
        return 2
    params = loaded if args.ensemble else loaded[0]
    hidden = int(hidden_dims[0])

    # config 不是這個模型的訓練設定時要大聲說出來（review #12：hidden 被覆寫過）。
    cfg_hidden = cfg_get(base_cfg, "model", "hidden", default=None)
    if cfg_hidden is not None and int(cfg_hidden) != hidden:
        print(
            f"  ! 警告：config [model].hidden={cfg_hidden} 與參數檔 hidden={hidden} 不符；"
            "推論一律以參數檔為準（config 不是這個模型的訓練設定）。"
        )

    try:
        cfg = inference_cfg(base_cfg, mode, args.boundary_weight, fine=args.fine)
    except ValueError as exc:
        print(f"參數錯誤：{exc}", file=sys.stderr)
        return 2
    thresholds = decode_thresholds(cfg)

    if args.ensemble:
        print(
            f"模型：ensemble seed0+seed1+seed2"
            f"（mode={mode}，來源 {mode_source}，hidden={hidden}）"
        )
    else:
        print(
            f"模型：{model_path}"
            f"（mode={mode}，來源 {mode_source}，hidden={hidden}）"
        )
    if args.fine:
        print(
            "  ! 細分模式：merge_short_span=0、"
            f"boundary_weight={cfg_get(cfg, 'decode', 'boundary_weight', default='?')}"
        )
    if args.boundary_weight is not None:
        print(f"  ! boundary_weight 被覆寫為 {args.boundary_weight:g}")
    print(
        f"切片：window={cfg_get(cfg, 'training', 'window', default='?')}  "
        f"stride={cfg_get(cfg, 'training', 'stride', default='?')}  "
        f"zscore_mode={cfg_get(cfg, 'training', 'zscore_mode', default='?')}"
    )
    print_thresholds(thresholds)

    # ---- 逐窗推論 --------------------------------------------------------- #
    payload: list[dict] = []
    export_items: list[tuple[str, dict]] = []
    failed = 0
    for fund, start, end in windows:
        title = f"{fund}_{start:%Y%m%d}_{end:%Y%m%d}"
        try:
            nav_df = load_window_nav(fund, start, end, cfg=cfg)
            if nav_df is None or len(nav_df) == 0:
                raise FileNotFoundError(f"窗口 {title} 的淨值檔是空的")
            result = predict_window(params, nav_df, cfg)
        except Exception as exc:  # noqa: BLE001 - 單窗失敗不該炸掉整批
            failed += 1
            print(
                f"\n[失敗] {title}：{type(exc).__name__}: {exc}\n"
                f"  （淨值應放在 data/non_labelled/ 或 data/retired_raw/，"
                f"檔名 {title}.csv）",
                file=sys.stderr,
            )
            continue

        print_window(title, nav_df, result)
        payload.append(
            {
                "fund": fund,
                "start": f"{start:%Y-%m-%d}",
                "end": f"{end:%Y-%m-%d}",
                "window": title,
                "mode": mode,
                "n_days": int(len(result["index"])),
                "n_segments": len(result["rows"]),
                "n_uncovered": result.get("n_uncovered", 0),
                "segments": result["rows"],
                "direction_share": result["direction_share"],
                "decode": result["thresholds"],
            }
        )
        if args.export or args.out_csv or args.out_daily:
            export_items.append(
                (
                    title,
                    export_payload(
                        result,
                        nav_df,
                        fund=fund,
                        engine="stage2",
                        model_name=model_path.name,
                        boundary_weight=thresholds["boundary_weight"],
                        cfg=cfg,
                    ),
                )
            )

    print()
    total_segments = sum(item["n_segments"] for item in payload)
    print(
        f"合計：{len(payload)} 個窗口（失敗 {failed} 個）、"
        f"{total_segments} 段"
    )
    if not payload:
        print("沒有任何窗口成功推論（見上方錯誤訊息）", file=sys.stderr)
        return 1

    # ---- 落檔 ------------------------------------------------------------- #
    if args.out_json:
        out_path = resolve_path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": {
                "path": str(model_path),
                "mode": mode,
                "mode_source": mode_source,
                "hidden": hidden,
                "n_params": int(len(params)),
            },
            "config": {
                "training": cfg.get("training", {}),
                "scale": cfg.get("scale", {}),
                "decode": cfg.get("decode", {}),
            },
            "decode_thresholds": thresholds,
            "windows": payload,
        }
        out_path.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"written: {out_path}")

    # ---- 匯出（segments / daily / json） ---------------------------------- #
    export_failed = False
    for title, item in export_items:
        try:
            report = export_cli(
                item,
                out_dir=args.out_dir,
                export_all=bool(args.export),
                out_csv=args.out_csv,
                out_daily=args.out_daily,
                include_daily_probs=not args.no_daily_probs,
            )
        except Exception as exc:  # noqa: BLE001 - 單窗匯出失敗不該炸掉整批
            export_failed = True
            print(f"[匯出失敗] {title}：{type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for path in report["written"]:
            print(f"written: {path}")
        for note in report["skipped"]:
            print(f"skipped: {note}")
    return 1 if export_failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - 讓失敗有完整 traceback 而不是靜靜結束
        traceback.print_exc()
        raise
