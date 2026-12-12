"""把**已訓練**的 Stage 1 模型套到未標注窗口，印出趨勢段清單。

不需要標注檔（``data/labelled/`` 不必有這個窗口），只要有淨值就能跑；因此
它適合「模型訓練完 → 對新窗口出段」的日常用途，也可以拿來肉眼檢查模型。

用法（Windows，專案根目錄）::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 scripts\\predict_stage1.py ^
        --window 001092_20191201_20220331

    # 等價寫法（自己拆）
    ... scripts\\predict_stage1.py --fund 001092 --start 20191201 --end 20220331

    # 可選參數
    --window ...            # 可重複；格式 <code>_<YYYYMMDD>_<YYYYMMDD>
    --model PATH            # 模型檔（預設 artifacts/stage1_model.pkl）
    --out-json PATH         # 另存 JSON（既有格式，內容不變）
    --boundary-weight 0.5   # 覆寫 config 的 decode.boundary_weight
    --export                # 一次匯出 segments + 逐日 + JSON 到 --out-dir
    --out-csv PATH          # 另存分段 CSV（也可給目錄）
    --out-daily PATH        # 另存逐日 CSV（也可給目錄）
    --out-dir DIR           # 匯出目錄（預設 outputs）
    --no-daily-probs        # 逐日 CSV 只留 date/nav/log_nav/label

推論**完全重用** `scripts/run_stage1.py` 的 `window_probs()`：整窗特徵 →
``[training].window`` / ``[training].stride`` 切片（現為 200/20）→ 每片用該片
自己的均值／標準差標準化 → `stage1.predict_window_probs()` → 重疊日取平均。
窗口短於一個切片時，既有程式碼就是「整窗一片」（不補值、不發明新規則），
這裡照走，不另寫第二套。

解碼走既有的 `decode.decode_segments()`（segment 級 DP），段長以交易日位置
計算，因此 ``span_days`` 是**交易日數**，不是日曆天。
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import traceback
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
#: run_stage1.py 與本檔同在 scripts/，直接 import 以共用同一條推論路徑。
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from trendseg import dataio  # noqa: E402
from trendseg import decode as decode_mod  # noqa: E402
from trendseg import stage1  # noqa: E402
from trendseg.dataio import cfg_get, load_config, load_window_nav  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from run_stage1 import window_probs  # noqa: E402

LABELS = ("up", "down", "range")

#: 基金代碼白名單（review #17）：與 `trendseg.dataio` 的檔名解析規則同一條。
#: `dataio.validate_fund` 由另一 lane 補上；還沒合併時退回這裡的同一條 regex，
#: 重點是**絕不**讓 `..\..\x` 這種字串流進檔名／路徑。
_FUND_FALLBACK_RE = re.compile(r"^(?:\d+|[A-Za-z]{2}\d{6}|[A-Za-z]{1,6})$")


def validate_fund(code, *, where: str = "基金代碼") -> str:
    """驗證基金代碼；合法回正規化後的字串，非法丟 ``ValueError``。

    有 ``trendseg.dataio.validate_fund`` 就用它（單一真相），沒有時用本檔等價的
    regex，錯誤訊息一律是中文且帶原值。
    """
    fn = getattr(dataio, "validate_fund", None)
    if callable(fn):
        try:
            return str(fn(code))
        except ValueError as exc:
            raise ValueError(f"{where}不合法：{code!r}（{exc}）") from exc
    text = str(code).strip()
    if not text or not _FUND_FALLBACK_RE.match(text):
        raise ValueError(
            f"{where}不合法：{code!r}（只接受數字代碼、6 位股票代碼或 1-6 個英文字母；"
            "不可含路徑分隔符號）"
        )
    return text



# --------------------------------------------------------------------------- #
# 參數解析
# --------------------------------------------------------------------------- #
def parse_window(text: str) -> tuple[str, date, date]:
    """``"001092_20191201_20220331"`` → ``(代碼, 起日, 迄日)``。

    格式不對、日期不存在、起日晚於迄日都丟 ValueError（中文訊息）。
    """
    raw = str(text).strip()
    parts = raw.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"窗口格式錯誤：{raw!r}（應為 <代碼>_<YYYYMMDD>_<YYYYMMDD>，"
            "例如 001092_20191201_20220331）"
        )
    fund, start_s, end_s = (p.strip() for p in parts)
    if not fund:
        raise ValueError(f"窗口格式錯誤：{raw!r} 的基金代碼是空的")
    try:
        fund = validate_fund(fund)
    except ValueError as exc:
        raise ValueError(f"窗口格式錯誤：{raw!r} 的基金代碼不合法（{exc}）") from exc
    days = []
    for value in (start_s, end_s):
        if len(value) != 8 or not value.isdigit():
            raise ValueError(f"窗口格式錯誤：{raw!r} 的日期 {value!r} 應為 8 位數字 YYYYMMDD")
        try:
            days.append(date(int(value[:4]), int(value[4:6]), int(value[6:])))
        except ValueError as exc:
            raise ValueError(f"窗口格式錯誤：{raw!r} 的日期 {value!r} 不存在（{exc}）") from exc
    if days[0] > days[1]:
        raise ValueError(f"窗口格式錯誤：{raw!r} 的起日晚於迄日")
    return fund, days[0], days[1]


def _decode_cfg(base: dict, boundary_weight) -> dict:
    """複製 config（可選覆寫 ``decode.boundary_weight``），不動原 dict。"""
    out = copy.deepcopy(base)
    if boundary_weight is not None:
        out.setdefault("decode", {})["boundary_weight"] = float(boundary_weight)
    return out


def decode_thresholds(cfg: dict) -> dict:
    """解碼實際用到的四個數值（直接問 `decode` 自己，避免預設值漂移）。"""
    return {
        "min_len": int(decode_mod._min_len(cfg)),
        "switch_penalty": float(decode_mod._switch_penalty(cfg)),
        "range_stay_bonus": float(decode_mod._range_stay_bonus(cfg)),
        "boundary_weight": float(decode_mod._boundary_weight(cfg)),
    }


# --------------------------------------------------------------------------- #
# 推論
# --------------------------------------------------------------------------- #
def _trading_span(start, end, index) -> int:
    """段內交易日數（含頭含尾；與 `decode.min_len_violations` 同一把尺）。"""
    return int((index <= end).sum() - (index < start).sum())


def segment_rows(segments, index) -> list[dict]:
    """`decode_segments()` 的段清單 → 可印可存的 dict 列。"""
    return [
        {
            "start": str(start.date()),
            "end": str(end.date()),
            "label": str(label),
            "span_days": _trading_span(start, end, index),
        }
        for start, end, label in segments
    ]


# --------------------------------------------------------------------------- #
# 匯出（CSV / JSON；實作在 tools.predict_logic，兩支 CLI 共用）
# --------------------------------------------------------------------------- #
def export_payload(
    result: dict,
    nav_df,
    *,
    fund: str,
    engine: str,
    model_name: str,
    boundary_weight: float,
    cfg: dict,
) -> dict:
    """CLI 的推論結果 → `tools.predict_logic.export_result()` 吃的結果 dict。

    只補匯出需要的鍵（`nav_df` / `summary` / `engine` / `model_name` /
    `boundary_weight` / `cfg`），不改動傳入的 `result`。
    """
    index = result["index"]
    return {
        "index": index,
        "dir_probs": result["dir_probs"],
        "bnd_probs": result["bnd_probs"],
        "segments": result["segments"],
        "nav_df": nav_df,
        "summary": {
            "fund": str(fund),
            "start": pd.Timestamp(index[0]),
            "end": pd.Timestamp(index[-1]),
            "n_days": int(len(index)),
            "n_segments": len(result.get("segments") or []),
        },
        "engine": engine,
        "model_name": str(model_name),
        "boundary_weight": float(boundary_weight),
        "cfg": cfg,
    }


def _export_roots(out_dir=None) -> tuple[Path, ...]:
    """匯出允許落在哪些目錄底下（review #17）。

    ``REPO_ROOT/outputs``、目前工作目錄，以及使用者明確給的 ``--out-dir``。
    其他位置（例如 ``--out-csv ../../x.csv``）一律拒絕，避免把檔案寫到專案外。
    """
    roots = [REPO_ROOT / "outputs", Path.cwd()]
    if out_dir is not None:
        p = Path(str(out_dir)).expanduser()
        roots.append(p if p.is_absolute() else REPO_ROOT / p)
    return tuple(roots)


def _inside_any(target: Path, roots) -> bool:
    """``target``（已 resolve）是否落在 ``roots`` 任一個目錄底下。"""
    for root in roots:
        try:
            root_r = Path(root).resolve()
        except OSError:  # 路徑不存在時 resolve 仍可用；保險起見跳過壞路徑
            continue
        if target == root_r or root_r in target.parents:
            return True
    return False


def _checked_target(path: Path, roots, *, flag: str) -> Path:
    """把候選輸出路徑 resolve 後檢查必須在允許範圍內，否則丟 ``ValueError``。"""
    target = Path(path).expanduser().resolve()
    if not _inside_any(target, roots):
        allowed = "、".join(str(Path(r).resolve()) for r in roots)
        raise ValueError(
            f"{flag} 指向專案外：{target}（只允許寫在 {allowed} 底下）"
        )
    return target


def _csv_target(value, payload: dict, kind: str, out_dir=None, *, flag: str = "輸出"):
    """`--out-csv` / `--out-daily` 的值 → 實際檔案路徑。

    以 ``.csv`` 結尾視為檔案路徑（相對路徑以專案根目錄為基準）；否則視為目錄，
    交給 `suggest_export_path()` 命名（同名不覆寫）。resolve 後必須落在
    ``REPO_ROOT/outputs``、目前工作目錄或 ``--out-dir`` 之內（review #17）。
    """
    from tools.predict_logic import suggest_export_path

    roots = _export_roots(out_dir)
    path = Path(value).expanduser()
    if path.suffix.lower() != ".csv":
        target_dir = _checked_target(
            path if path.is_absolute() else REPO_ROOT / path, roots, flag=flag
        )
        return suggest_export_path(payload, kind, target_dir)
    target = _checked_target(
        path if path.is_absolute() else REPO_ROOT / path, roots, flag=flag
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def export_cli(
    payload: dict,
    *,
    out_dir=None,
    export_all: bool = False,
    out_csv=None,
    out_daily=None,
    include_daily_probs: bool = True,
) -> dict:
    """依 CLI 參數匯出一個窗口；回 ``{"written": [Path, ...], "skipped": [...]}``。"""
    from tools.predict_logic import daily_dataframe, export_result, segments_dataframe

    written: list[Path] = []
    skipped: list[str] = []
    if export_all:
        report = export_result(
            payload,
            out_dir=out_dir,
            kinds=("segments", "daily", "json"),
            include_daily_probs=include_daily_probs,
        )
        written.extend(report["written"])
        skipped.extend(report["skipped"])
    if out_csv:
        path = _csv_target(out_csv, payload, "segments", out_dir, flag="--out-csv")
        segments_dataframe(payload).to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)
    if out_daily:
        path = _csv_target(out_daily, payload, "daily", out_dir, flag="--out-daily")
        daily_dataframe(payload, include_probs=include_daily_probs).to_csv(
            path, index=False, encoding="utf-8-sig"
        )
        written.append(path)
    return {"written": written, "skipped": skipped}


def predict_window(models: dict, nav_df, cfg: dict, decode_cfg: dict | None = None) -> dict:
    """一個未標注窗口 → 逐日機率 + 解碼段清單。

    Parameters
    ----------
    models
        `stage1.load_model()`（或 `train_stage1()`）的回傳值。
    nav_df
        `dataio.load_window_nav()` 的回傳值（index=交易日，含 ``nav``）。
    cfg
        config dict（切片參數 ``[training].window`` / ``stride``）。
    decode_cfg
        解碼用 config；``None`` 代表與 ``cfg`` 相同。

    Returns
    -------
    dict
        ``{"index", "dir_probs", "bnd_probs", "segments", "rows",
        "thresholds"}``；``rows`` 是 `segment_rows()` 的結果，
        ``thresholds`` 是 `decode_thresholds()`。
    """
    index = nav_df.index
    dir_probs, bnd_probs = window_probs(models, nav_df, cfg)
    used_cfg = cfg if decode_cfg is None else decode_cfg
    segments = decode_segments(dir_probs, index, used_cfg, bnd_probs)

    # `run_stage1.window_probs()` 會在尾端補一片貼齊 window 的切片，所以正常
    # 情況下每天都有機率；這裡仍用「機率和為 0」當防呆，若模型或切片邏輯
    # 之後改壞，至少能讓使用者看到尾端那幾天不是模型的判斷。
    row_sums = np.asarray(dir_probs, dtype=np.float64).sum(axis=1) if len(dir_probs) else np.zeros(0)
    uncovered = np.flatnonzero(row_sums < 1e-9)
    return {
        "index": index,
        "dir_probs": dir_probs,
        "bnd_probs": bnd_probs,
        "segments": segments,
        "rows": segment_rows(segments, index),
        "thresholds": decode_thresholds(used_cfg),
        "n_uncovered": int(uncovered.size),
        "uncovered_from": (
            None if uncovered.size == 0 else str(index[int(uncovered[0])].date())
        ),
    }


# --------------------------------------------------------------------------- #
# 印表
# --------------------------------------------------------------------------- #
def _mean_probs(dir_probs, index, start, end) -> tuple[float, float, float]:
    """段內逐日平均機率（up/down/range）。"""
    mask = (index >= start) & (index <= end)
    if not mask.any():
        return 0.0, 0.0, 0.0
    mean = np.asarray(dir_probs, dtype=np.float64)[np.asarray(mask)].mean(axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def print_window(title: str, nav_df, result: dict) -> None:
    """印一個窗口的段表 + 方向輸出 + 段數。"""
    index = result["index"]
    rows = result["rows"]
    dir_probs = result["dir_probs"]

    print()
    print(f"== {title} ==")
    print(
        f"  交易日 {len(index)}  "
        f"{str(index[0].date()) if len(index) else '-'} ~ "
        f"{str(index[-1].date()) if len(index) else '-'}  "
        f"段數 {len(rows)}"
    )
    if not rows:
        print("  （沒有任何段：窗口為空）")
        return

    print(
        f"  {'#':>3}  {'start':<10}  {'end':<10}  {'label':<5}"
        f"  {'span_days':>9}  {'p_up':>6}  {'p_down':>6}  {'p_range':>7}"
    )
    segs = result["segments"]
    for i, (row, (start, end, _label)) in enumerate(zip(rows, segs), start=1):
        p_up, p_down, p_range = _mean_probs(dir_probs, index, start, end)
        print(
            f"  {i:>3}  {row['start']:<10}  {row['end']:<10}  {row['label']:<5}"
            f"  {row['span_days']:>9}  {p_up:>6.3f}  {p_down:>6.3f}  {p_range:>7.3f}"
        )

    # 方向輸出：逐日 argmax 的佔比（不做 DP、不管 min_len，只是給人看的分布）。
    labels = np.argmax(np.asarray(dir_probs, dtype=np.float64), axis=1)
    total = max(len(labels), 1)
    share = "  ".join(
        f"{name} {100.0 * float((labels == i).sum()) / total:5.1f}%" for i, name in enumerate(LABELS)
    )
    print(f"  方向輸出（逐日 argmax）：{share}")
    print(f"  段數：{len(rows)}（合計 {sum(r['span_days'] for r in rows)} 交易日）")
    if result.get("n_uncovered"):
        print(
            f"  ! 尾端 {result['n_uncovered']} 天（自 {result['uncovered_from']} 起）"
            "沒有被任何切片覆蓋（沿用 run_stage1 的切窗規則（窗長由 config 決定，現 200/20）），"
            "那些天解碼時視為均勻機率。"
        )


def print_thresholds(thresholds: dict) -> None:
    """印 decode 實際使用的門檻值。"""
    print(
        "  解碼參數："
        f"min_len={thresholds['min_len']}  "
        f"switch_penalty={thresholds['switch_penalty']:g}  "
        f"range_stay_bonus={thresholds['range_stay_bonus']:g}  "
        f"boundary_weight={thresholds['boundary_weight']:g}"
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="用已訓練的 Stage 1 模型對未標注窗口出段（不需要標注檔）"
    )
    parser.add_argument(
        "--model",
        default=stage1.DEFAULT_MODEL_PATH,
        help=f"模型檔路徑（預設 {stage1.DEFAULT_MODEL_PATH}）",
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
                parse_window(f"{args.fund.strip()}_{args.start.strip()}_{args.end.strip()}")
            )
    except ValueError as exc:
        print(f"參數錯誤：{exc}", file=sys.stderr)
        return 2

    if not windows:
        print(
            "沒有指定窗口。用法：\n"
            "  python -X utf8 scripts\\predict_stage1.py --window 001092_20191201_20220331\n"
            "  python -X utf8 scripts\\predict_stage1.py --fund 001092 --start 20191201 --end 20220331",
            file=sys.stderr,
        )
        return 2

    # ---- 模型 ------------------------------------------------------------- #
    try:
        models = stage1.load_model(args.model)
    except (FileNotFoundError, ValueError) as exc:
        print(f"讀取模型失敗：{exc}", file=sys.stderr)
        return 1

    meta = models.get("meta") or {}
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    print(
        f"模型：{model_path}（version={models.get('version')}  "
        f"window={meta.get('window')}  stride={meta.get('stride')}  "
        f"trained_at={meta.get('trained_at')}  "
        f"訓練標的 {len(meta.get('train_instruments') or [])} 檔 / "
        f"{meta.get('n_train_samples')} 列）"
    )
    if args.boundary_weight is not None:
        print(f"  ! boundary_weight 被覆寫為 {args.boundary_weight:g}")

    cfg = load_config()
    used_cfg = _decode_cfg(cfg, args.boundary_weight)
    thresholds = decode_thresholds(used_cfg)
    print(
        f"切片：window={cfg_get(cfg, 'training', 'window', default='?')}  "
        f"stride={cfg_get(cfg, 'training', 'stride', default='?')}"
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
            result = predict_window(models, nav_df, cfg, used_cfg)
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
                "n_days": int(len(result["index"])),
                "n_segments": len(result["rows"]),
                "n_uncovered": result.get("n_uncovered", 0),
                "segments": result["rows"],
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
                        engine="stage1",
                        model_name=model_path.name,
                        boundary_weight=thresholds["boundary_weight"],
                        cfg=used_cfg,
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
        out_path = Path(args.out_json)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": {
                "path": str(model_path),
                "version": models.get("version"),
                "meta": meta,
            },
            "config": {
                "training": cfg.get("training", {}),
                "scale": cfg.get("scale", {}),
                "decode": cfg.get("decode", {}),
            },
            "decode_thresholds": thresholds,
            "windows": payload,
        }
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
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
