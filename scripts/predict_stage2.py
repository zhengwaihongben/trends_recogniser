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
    --model PATH            # 參數檔（預設 artifacts/stage2_slice_seed0_params.npz）
    --mode {slice,causal}   # 切片標準化方式（預設 slice；要與模型訓練時一致）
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

LABELS = ("up", "down", "range")
DEFAULT_MODEL_PATH = Path("artifacts") / "stage2_slice_seed0_params.npz"
MODES = ("slice", "causal")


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
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="用已訓練的 Stage 2（numpy CNN）模型對未標注窗口出段（不需要標注檔）"
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help=f"參數檔路徑（預設 {DEFAULT_MODEL_PATH}）",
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
        default="slice",
        help="切片標準化方式（預設 slice；要與模型訓練時一致）",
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

    # ---- 參數檔 ----------------------------------------------------------- #
    model_path = resolve_path(args.model)
    if not model_path.is_file():
        print(
            f"讀取模型失敗：找不到參數檔 {model_path}"
            "（先用 scripts/run_stage2.py 訓練，或改用 --model PATH）",
            file=sys.stderr,
        )
        return 1
    if args.ensemble:
        paths = [
            DEFAULT_MODEL_PATH.with_name(f"stage2_slice_seed{s}_params.npz")
            for s in (0, 1, 2)
        ]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            print(
                f"讀取模型失敗：找不到 ensemble 參數檔 {missing[0]}"
                "（請先跑 scripts/run_stage2.py 產生三個種子）",
                file=sys.stderr,
            )
            return 1
        try:
            params = [load_params(p) for p in paths]
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"讀取模型失敗：{exc}", file=sys.stderr)
            return 1
    else:
        try:
            params = load_params(model_path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"讀取模型失敗：{exc}", file=sys.stderr)
            return 1

    base_cfg = load_config()
    try:
        cfg = inference_cfg(base_cfg, args.mode, args.boundary_weight, fine=args.fine)
    except ValueError as exc:
        print(f"參數錯誤：{exc}", file=sys.stderr)
        return 2
    thresholds = decode_thresholds(cfg)

    if args.ensemble:
        print(f"模型：ensemble seed0+seed1+seed2（mode={args.mode}）")
    else:
        print(f"模型：{model_path}（mode={args.mode}）")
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
                "mode": args.mode,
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
                "mode": args.mode,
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
