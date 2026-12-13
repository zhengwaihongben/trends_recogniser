"""標注器入口：`python -X utf8 annotate.py [--list | --next | --fund CODE | --fetch CODE]
                              [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--refetch]
                              [--no-launch] [--force]`

這是「專案自己的標注入口」：不經過 fund_analyzer 也能直接開標注器。
真正的 GUI 在 `tools/labeler.py`，本檔只負責流程與 I/O：

1. `--list`  列出每檔基金的標注狀態（純文字，不建任何 Tk 物件）；
2. `--next`  挑出第一檔尚未審核的基金；
3. 缺候選檔時先跑 `scripts/make_candidates.py --funds <code>`；
4. 開 `tools/labeler.py --fund <code> --start ... --end ...`，關窗後跑
   `scripts/validate_labels.py data/labelled/<code>.csv --start ... --end ...`
   並彙總結果。
5. 一律先抓再標：互動模式選定（或直接輸入）任一基金代碼後，先問抓取區間
   （開始＝該檔現有資料首日，沒有就用 `DEFAULT_START`；結束＝今天），再走
   `trendseg/fetch.py`（東財累計淨值、akshare 備援）抓取並覆寫該檔淨值檔
   `<code>_daily_nav.csv`（既有檔先備份到
   `data/.tmp/backup_raw/<code>_<YYYYmmdd_HHMMSS>.csv`）。標注窗口＝**實際抓到
   的**首尾交易日，不是使用者輸入的原始字串。
   抓取失敗：互動模式若該檔已有淨值就問是否沿用（y 沿用、N/Enter 回清單），
   `--refetch` 則直接沿用並印警告；沒有既有資料就回清單（非互動 exit 1）。
   `--fetch <code>` 仍只抓檔不開 GUI（批次用）。

標注窗口（`--start` / `--end`，皆可省略，`end` 含當日）：只標這個區間內的段，
尾端沒給時 labeler / validate 兩種行為不同——labeler 標到該檔最新交易日，
validate 則驗到該檔最後一天；兩者都用 `trendseg.window` 的同一套裁切規則。
互動模式選完基金後依序問抓取區間，直接 Enter 用預設（該檔首日與今天）。

狀態語意（與 `tools/labeler.py` 的 `review_state()` 一致）：
    已審核      `data/labelled/<code>.csv` 存在且沒有任何一列 `source == "model"`
    已開啟      檔案存在，但仍含 `source == "model"` 的種子列
    只有候選    `data/candidates/<code>.csv` 存在，尚無 labelled 檔
    未取得      兩者都沒有

不給任何參數時是互動模式：先印狀態表，再問要標哪一檔。

exit code：validate 有 error → 2；非法代碼／日期（未過 `trendseg.dataio.validate_fund`
或 `trendseg.window.parse_day`）→ 2；找不到基金 / 產生候選失敗 → 1；其餘 0。
非法輸入一律在組任何路徑、開任何子行程之前就擋掉。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path
from typing import Literal

# 讓「從別的工作目錄呼叫 python <絕對路徑>/annotate.py」也 import 得到 trendseg
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 必須先 import trendseg：它會 bootstrap conda env 的 BLAS DLL 路徑，
# 早於任何 numpy / pandas 匯入；反過來順序會讓行程無聲消失（見 trendseg/_env.py）。
import trendseg  # noqa: E402,F401
import pandas as pd  # noqa: E402,F401  （順序不能顛倒，見上面說明）
from trendseg import dataio  # noqa: E402
from trendseg import fetch as navfetch
from trendseg import navsource  # noqa: E402
from trendseg.window import (  # noqa: E402
    DEFAULT_START,
    fmt_window,
    parse_day,
    suggest_window,
    window_bounds,
)

import annotate_common as common  # noqa: E402

ROOT = dataio.PROJECT_ROOT

# 互動模式問窗口最多重問幾次（格式錯或 start>end 都算一次），超過就中止。
MAX_WINDOW_TRIES = 3

# 抓取前把既有淨值檔備份到這裡（目錄不存在會建立；檔名 <code>_<YYYYmmdd_HHMMSS>.csv）
BACKUP_DIR = ROOT / "data" / ".tmp" / "backup_raw"

# 四種狀態（字串直接當表格輸出，語意見檔頭）
REVIEWED = "已審核"
SEEDED = "已開啟"
CANDIDATE_ONLY = "只有候選"
MISSING = "未取得"

# `--next` 的優先序：先候選、再已開啟、最後未取得（已審核一律跳過）
_STATUS_PRIORITY = {CANDIDATE_ONLY: 0, SEEDED: 1, MISSING: 2}

# 共用 predicate（`annotate_common.label_state_of()`）的結果 → CLI 四種顯示字樣。
_STATE_TEXT = {
    common.REVIEWED: REVIEWED,
    common.SEEDED: SEEDED,
    common.CANDIDATE: CANDIDATE_ONLY,
    common.NO_LABEL: MISSING,
}

# 表格欄寬（以終端顯示寬度計，中文算 2）；倒數第二欄是「建議窗口」
_WIDTHS = (8, 10, 23, 10, 24, 4)


def _utf8_stdout() -> None:
    """把 stdout / stderr 轉成 UTF-8，避免 Windows 主控台把中文變成亂碼。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass


def _dwidth(text: object) -> int:
    """字串的終端顯示寬度（全形 / 寬字元算 2）。"""
    return sum(
        2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
        for ch in str(text)
    )


def _pad(text: object, width: int, *, right: bool = False) -> str:
    """依顯示寬度補空白；right=True 時靠右對齊。"""
    s = str(text)
    gap = " " * max(0, width - _dwidth(s))
    return gap + s if right else s + gap


def label_state(label_csv: Path | str, candidate_csv: Path | str) -> str:
    """依 labelled / candidates 檔判定四種狀態之一。

    判定本身在 `annotate_common.label_state_of()`（GUI 清單用的同一份）；
    這裡只把 `reviewed/seeded/candidate/none` 轉成 CLI 的顯示字樣。
    壞檔一律當「已開啟」：不能算審核過，也不能讓進度統計爆掉。
    """
    return _STATE_TEXT[common.label_state_of(label_csv, candidate_csv)]


def segment_count(label_csv: Path | str, candidate_csv: Path | str) -> int | None:
    """段數：優先用 labelled 檔，其次候選檔；兩者都沒有（或讀不到）回傳 None。"""
    for path in (Path(label_csv), Path(candidate_csv)):
        if path.exists():
            return common.label_segment_count(path)
    return None


def _window_paths(
    fund: str,
    cfg: dict | None,
    *,
    raw_dir: Path | str | None = None,
    label_dir: Path | str | None = None,
    candidate_dir: Path | str | None = None,
) -> tuple:
    """回 `(entry, label_path, candidate_path)`；entry 是該檔最新的窗口（可能 None）。

    有多個窗口時，label / candidate 一律指到**最新窗口**的那一份（`--list` 一列一檔）；
    該檔還沒有對應窗口檔時退回舊命名 `<code>.csv`。
    """
    entry = dataio.find_entry(fund, cfg=cfg, raw_dir=raw_dir)
    label_root = (
        dataio.get_label_dir(cfg) if label_dir is None else _abs_dir(label_dir)
    )
    cand_root = (
        dataio.get_candidate_dir(cfg) if candidate_dir is None else _abs_dir(candidate_dir)
    )
    if entry is None:
        return (
            None,
            dataio.label_path(fund, label_dir, cfg),
            dataio.candidate_path(fund, candidate_dir, cfg),
        )
    lp = label_root / dataio.label_filename(fund, entry.start, entry.end)
    cp = cand_root / dataio.candidate_filename(fund, entry.start, entry.end)
    if not lp.exists():
        lp = dataio.label_path(fund, label_dir, cfg)
    if not cp.exists():
        cp = dataio.candidate_path(fund, candidate_dir, cfg)
    return entry, lp, cp


def _abs_dir(value: Path | str) -> Path:
    """相對路徑以專案根目錄解析（與 dataio 的目錄慣例一致）。"""
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def fund_info(
    fund: str,
    cfg: dict | None = None,
    *,
    raw_dir: Path | str | None = None,
    label_dir: Path | str | None = None,
    candidate_dir: Path | str | None = None,
) -> dict:
    """收集單一基金的一列報表資料（狀態、起訖日、交易日數、段數）。

    一檔可能有多個窗口：這裡只看**最新窗口**（`--list` 是「一成一列」的總覽，
    逐窗口清單在 `annotate_gui.py`）。
    """
    entry, lp, cp = _window_paths(
        fund,
        cfg,
        raw_dir=raw_dir,
        label_dir=label_dir,
        candidate_dir=candidate_dir,
    )
    state = label_state(lp, cp)

    bars: int | str = "-"
    dates = "-"
    suggested = "-"
    try:
        nav = dataio.load_raw(
            fund,
            raw_dir,
            cfg,
            start=None if entry is None else entry.start,
            end=None if entry is None else entry.end,
        )
        if len(nav):
            bars = len(nav)
            dates = f"{nav.index[0].date()}..{nav.index[-1].date()}"
            # 建議窗口跟 labeler --start/--end 的裁切規則同一套（trendseg.window）
            suggested = fmt_window(*suggest_window(pd.DatetimeIndex(nav.index)))
    except Exception:  # noqa: BLE001 - 單檔壞掉不該讓整張表中斷
        pass

    n_seg = segment_count(lp, cp)
    return {
        "fund": fund,
        "state": state,
        "dates": dates,
        "window": suggested,
        "bars": bars,
        "segments": "-" if n_seg is None else n_seg,
        "label_path": lp,
        "candidate_path": cp,
    }


def collect_infos(
    cfg: dict | None = None,
    *,
    raw_dir: Path | str | None = None,
    label_dir: Path | str | None = None,
    candidate_dir: Path | str | None = None,
) -> list[dict]:
    """依 `list_raw_funds()` 的順序收集所有基金的報表資料。"""
    funds = dataio.list_raw_funds(raw_dir, cfg)
    return [
        fund_info(
            fund,
            cfg,
            raw_dir=raw_dir,
            label_dir=label_dir,
            candidate_dir=candidate_dir,
        )
        for fund in funds
    ]


def render_list(infos: list[dict]) -> str:
    """把報表資料排成文字表（含最後一行統計）。"""
    lines = [
        " | ".join(
            [
                _pad("代碼", _WIDTHS[0]),
                _pad("狀態", _WIDTHS[1]),
                _pad("起訖日", _WIDTHS[2]),
                _pad("交易日數", _WIDTHS[3], right=True),
                _pad("建議窗口", _WIDTHS[4]),
                _pad("段數", _WIDTHS[5], right=True),
            ]
        )
    ]
    lines.append("-+-".join("-" * w for w in _WIDTHS))
    n_reviewed = 0
    n_seeded = 0
    for info in infos:
        n_reviewed += int(info["state"] == REVIEWED)
        n_seeded += int(info["state"] == SEEDED)
        lines.append(
            " | ".join(
                [
                    _pad(info["fund"], _WIDTHS[0]),
                    _pad(info["state"], _WIDTHS[1]),
                    _pad(info["dates"], _WIDTHS[2]),
                    _pad(info["bars"], _WIDTHS[3], right=True),
                    _pad(info["window"], _WIDTHS[4]),
                    _pad(info["segments"], _WIDTHS[5], right=True),
                ]
            )
        )
    total = len(infos)
    if total == 0:
        lines.append(f"data/non_labelled 下沒有任何淨值檔（{dataio.get_raw_dir()}）")
    else:
        lines.append(
            f"已審核 {n_reviewed} / 共 {total} 檔（另 {n_seeded} 檔已開啟）"
        )
    lines.append(
        f"預設窗口：{DEFAULT_START}..<該檔最新交易日>（--start/--end 未給時的建議）"
    )
    return "\n".join(lines)


def pick_next(infos: list[dict]) -> str | None:
    """第一檔尚未審核的基金：先候選、再已開啟、最後未取得；全部審核完回傳 None。

    同一個優先序內維持 `list_raw_funds()` 的順序（sort 是穩定排序）。
    """
    pending = [info for info in infos if info["state"] != REVIEWED]
    if not pending:
        return None
    pending.sort(key=lambda info: _STATUS_PRIORITY.get(info["state"], 3))
    return pending[0]["fund"]


def prepare_cmd(fund: str) -> list[str]:
    """產生候選標注的命令（候選檔不存在時才跑）。"""
    return common.python_cmd(common.MAKE_CANDIDATES, "--funds", fund)


def validate_fund(code) -> str:
    """基金代碼先過共用白名單（`trendseg.dataio.validate_fund`）；不合法丟 ValueError。

    review：代碼會被接進檔名／路徑，`..\\..\\x`、`a/b` 這種輸入必須在**組任何
    路徑之前**擋掉，不能等到 `load_raw()` 才炸或安靜降級。
    """
    return dataio.validate_fund(code)


def validate_dates(start, end) -> tuple[str | None, str | None]:
    """`--start` / `--end` 先過 `trendseg.window.parse_day()`；格式錯丟 ValueError。

    回傳正規化後的 ISO 字串（`YYYY-MM-DD`）或 None；組路徑、開 GUI 之前就把
    壞日期擋掉，避免 `label_path_for()` 在建檔名時才炸。
    """
    lo = parse_day(start, name="開始日期")
    hi = parse_day(end, name="結束日期")
    return (
        None if lo is None else lo.date().isoformat(),
        None if hi is None else hi.date().isoformat(),
    )


def _window_args(start: str | None, end: str | None) -> list[str]:
    """把標注窗口轉成命令列旗標；None / 空白＝不指定（維持全歷史）。"""
    out: list[str] = []
    lo = parse_day(start, name="開始日期")
    hi = parse_day(end, name="結束日期")
    if lo is not None:
        out += ["--start", lo.date().isoformat()]
    if hi is not None:
        out += ["--end", hi.date().isoformat()]
    return out


def labeler_cmd(
    fund: str, start: str | None = None, end: str | None = None
) -> list[str]:
    """開啟標注器 GUI 的命令（帶標注窗口）。"""
    return common.python_cmd(common.LABELER, "--fund", fund) + _window_args(
        start, end
    )


def validate_cmd(
    label_path: Path | str, start: str | None = None, end: str | None = None
) -> list[str]:
    """驗證單一 labelled 檔的命令（帶標注窗口）。"""
    return common.python_cmd(common.VALIDATE, str(label_path)) + _window_args(
        start, end
    )


def plan_actions(
    fund: str,
    cfg: dict | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """純函式：決定這檔基金要做哪些事（測試與 `--no-launch` 共用）。

    有給窗口時，標注檔 / 候選檔一律指到**同一窗口**的那一份
    （`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`），一檔多窗口才不會互相蓋掉。

    代碼與日期在組任何路徑之前先驗（不合法丟 `ValueError`）：這裡是唯一會把
    使用者輸入接進檔名的地方，擋在這裡就不會有路徑穿越。
    """
    code = validate_fund(fund)
    start, end = validate_dates(start, end)
    if start is not None and end is not None:
        lp = dataio.label_path_for(code, start, end, cfg=cfg)
        cp = dataio.candidate_path_for(code, start, end, cfg=cfg)
        # 還沒改名成新命名的舊資料（<code>.csv）也要用得到，不然會誤判「沒有候選檔」
        if not cp.exists():
            legacy_cp = dataio.candidate_path(code, cfg=cfg)
            if legacy_cp.exists():
                cp = legacy_cp
        if not lp.exists():
            legacy_lp = dataio.label_path(code, cfg=cfg)
            if legacy_lp.exists():
                lp = legacy_lp
    else:
        lp = dataio.label_path(code, cfg=cfg)
        cp = dataio.candidate_path(code, cfg=cfg)
    need = not cp.exists()
    return {
        "fund": code,
        "need_candidates": need,
        "prepare": prepare_cmd(code) if need else None,
        "labeler": labeler_cmd(code, start, end),
        "validate": validate_cmd(lp, start, end),
        "label_path": lp,
        "candidate_path": cp,
    }


def ensure_candidates(cmd: list[str]) -> bool:
    """跑 make_candidates；失敗時把 stderr 原樣印出並回傳 False。"""
    print(f"沒有候選檔，先產生候選：{' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        print(f"產生候選失敗：{type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    if proc.stdout.strip():
        print(proc.stdout.rstrip())
    if proc.returncode != 0:
        if proc.stderr.strip():
            print(proc.stderr.rstrip(), file=sys.stderr)
        print(f"產生候選失敗（exit {proc.returncode}）", file=sys.stderr)
        return False
    return True


def parse_validate(text: str) -> tuple[int | None, int, int] | None:
    """從 validate 輸出解析 (段數, error, warn)。

    實作在 `annotate_common.parse_validate_summary()`，與 GUI 共用同一份。
    """
    return common.parse_validate_summary(text)


def _print_process_output(proc: subprocess.CompletedProcess[str]) -> None:
    """把 validate 的 stdout / stderr 原樣印出。"""
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.stderr:
        print(
            proc.stderr,
            end="",
            file=sys.stderr,
        )
        if not proc.stderr.endswith("\n"):
            print(file=sys.stderr)


def run_validate(
    label_path: Path | str, start: str | None = None, end: str | None = None
) -> subprocess.CompletedProcess[str]:
    """跑 validate_labels.py 並原樣印出輸出。"""
    return common.run_capture(validate_cmd(label_path, start, end), cwd=ROOT)


def print_available(funds: list[str]) -> None:
    """找不到基金時把可用清單印到 stderr。"""
    if not funds:
        print(
            f"data/non_labelled 下沒有任何淨值檔（{dataio.get_raw_dir()}）",
            file=sys.stderr,
        )
        return
    print(f"可用基金 {len(funds)} 檔：{' '.join(funds)}", file=sys.stderr)


def resolve_window(
    fund: str, start: str | None = None, end: str | None = None, cfg: dict | None = None
) -> tuple[dict, str]:
    """驗證使用者給的窗口，順便算出實際會被標注的範圍。

    回傳 `(data, 錯誤訊息)`。data 的 key：
        start / end      要傳給 labeler / validate 的字串（None＝不給旗標）
        first / last     實際窗口首尾（讀不到 NAV 時為 None）
        days             窗口內交易日數

    讀不到 NAV 不算錯誤：labeler 自己會報「找不到基金」，這裡不重複擋。
    """
    data: dict = {"start": None, "end": None, "first": None, "last": None, "days": 0}
    try:
        lo = parse_day(start, name="開始日期")
        hi = parse_day(end, name="結束日期")
    except ValueError as exc:
        return data, str(exc)
    if lo is not None and hi is not None and lo > hi:
        return data, f"開始日期 {lo.date()} 晚於結束日期 {hi.date()}"
    data["start"] = None if lo is None else lo.date().isoformat()
    data["end"] = None if hi is None else hi.date().isoformat()
    try:
        nav = dataio.load_raw(fund, cfg=cfg)
    except Exception:  # noqa: BLE001 - 交給 labeler 回報
        return data, ""
    idx, err = window_bounds(pd.DatetimeIndex(nav.index), lo, hi)
    if err:
        return data, err
    data["first"], data["last"], data["days"] = idx[0], idx[-1], len(idx)
    return data, ""


def _newer_draft(
    fund: str, start: str, end: str, label_path: Path | str, cfg: dict | None = None
) -> Path | None:
    """同窗口的 `data/in_progress/` 草稿若比標注檔新，回草稿路徑（否則 None）。

    review：完成流程會把 non_labelled 的原始檔歸檔；若使用者在存檔後又按過
    Ctrl+S（草稿更新），原始檔一被搬走，較新的草稿就再也開不起來。這裡先看
    mtime，草稿較新就**不**回收原始檔，等使用者自己處理。
    """
    lp = Path(label_path)
    if not lp.is_file():
        return None
    draft = dataio.in_progress_path(fund, start, end, cfg, create=False)
    if not draft.is_file():
        return None
    try:
        if draft.stat().st_mtime > lp.stat().st_mtime:
            return draft
    except OSError:  # 讀不到 mtime 時不擋（維持原本行為）
        return None
    return None


def annotate_fund(
    fund: str,
    cfg: dict | None = None,
    *,
    no_launch: bool = False,
    start: str | None = None,
    end: str | None = None,
) -> int:
    """準備 → 開標注器 → 驗證，回傳本程式的 exit code。"""
    cfg = dataio.load_config() if cfg is None else cfg
    try:
        fund = validate_fund(fund)
        start, end = validate_dates(start, end)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2
    available = dataio.list_raw_funds(cfg=cfg)
    if fund not in available:
        print(
            f"錯誤：找不到基金 {fund}（data/non_labelled 下沒有淨值檔）",
            file=sys.stderr,
        )
        print_available(available)
        return 1

    # 窗口先驗再動任何東西：格式錯 / start>end / 窗口內沒交易日都在這裡 exit 1，
    # 不會先產候選或開 GUI 才失敗。
    window, win_err = resolve_window(fund, start, end, cfg)
    if win_err:
        span = _fund_span(fund, cfg)
        extra = ""
        if span is not None:
            extra = f"（該檔可用區間 {span[0].isoformat()}..{span[1].isoformat()}）"
        print(f"錯誤：{win_err}{extra}", file=sys.stderr)
        return 1

    plan = plan_actions(fund, cfg, window["start"], window["end"])
    if plan["need_candidates"]:
        if not ensure_candidates(plan["prepare"]):
            return 1

    print(f"基金：{fund}")
    if window["days"]:
        print(f"窗口：{fmt_window(window['first'], window['last'])}（{window['days']} 交易日）")
    else:
        print(f"窗口：{fmt_window(window['start'], window['end'])}")
    print(f"標注檔：{plan['label_path']}")
    if no_launch:
        print("--no-launch：不開 GUI，接下來會執行：")
        print(f"  {' '.join(plan['labeler'])}")
        print(f"  {' '.join(plan['validate'])}")
        return 0

    rc = subprocess.call(plan["labeler"], cwd=ROOT)
    print(f"標注器結束（exit {rc}），驗證標注檔 ...")
    proc = run_validate(plan["label_path"], window["start"], window["end"])
    _print_process_output(proc)

    parsed = parse_validate(proc.stdout)
    errors: int | None
    if parsed is not None:
        segments, errors, warns = parsed
        if segments is not None:
            print(
                f"已存檔：{plan['label_path']}（{segments} 段，"
                f"error {errors} / warn {warns}）"
            )
        exit_code = 2 if errors else 0
    else:
        # 格式沒得解析：validate 的原始輸出已經印了，只依回傳碼決定成敗
        errors = 0 if proc.returncode == 0 else None
        exit_code = 2 if proc.returncode != 0 else 0

    # 驗證通過才回收 non_labelled 的那個窗口檔（0 error 且標注檔存在）。
    # 有 error 就留著，方便原窗口直接重標；有較新的進行中草稿也留著（見 `_newer_draft`）。
    start_text, end_text = _window_text(window)
    draft = (
        None
        if start_text is None or end_text is None
        else _newer_draft(fund, start_text, end_text, plan["label_path"], cfg)
    )
    if start_text is None or end_text is None:
        print("沒有明確窗口，保留 non_labelled 檔")
    elif draft is not None:
        print(f"保留 non_labelled 檔：有較新的進行中草稿 {draft}")
    else:
        _deleted, message = common.post_label_retire(
            fund, start_text, end_text, plan["label_path"], errors, cfg
        )
        print(message)
    return exit_code


def _ask(prompt: str) -> str | None:
    """讀一行輸入；EOF（管線結束）回 None，讓呼叫端安靜中止。

    順手去掉開頭的 BOM：Windows 上把輸入用管線（PowerShell 預設 UTF-8 with BOM）
    餵進來時，第一行會帶 `\\ufeff`，不處理的話 `n` 會變成不是 `n`。
    """
    try:
        return input(prompt).strip().lstrip("\ufeff").strip()
    except EOFError:
        return None


def _fund_span(fund: str, cfg: dict | None = None) -> tuple[date, date] | None:
    """該檔淨值的實際首尾交易日；讀不到回 None（不報錯）。"""
    try:
        nav = dataio.load_raw(fund, cfg=cfg)
    except Exception:  # noqa: BLE001 - 只是提示用
        return None
    if nav is None or len(nav) == 0:
        return None
    idx = pd.DatetimeIndex(nav.index)
    return idx[0].date(), idx[-1].date()


def _ask_fetch_code() -> str | None:
    """問基金代碼（`[n]` 之後；新舊檔都可）；空白 / EOF / 非純數字都回 None。"""
    code = _ask("基金代碼: ")
    if code is None:
        return None
    code = code.strip()
    if not code:
        print("沒有輸入代碼，取消。")
        return None
    try:
        return validate_fund(code)
    except ValueError as exc:
        print(f"{exc}，取消。")
        return None


def ask_fetch_window(
    fund: str | None = None, cfg: dict | None = None
) -> tuple[str, str] | None:
    """問抓取區間（開始＝該檔現有首日或 `DEFAULT_START`、結束＝今天）。

    Enter 用預設值；格式錯或 start>end 就兩個一起重問，最多 `MAX_WINDOW_TRIES`
    次，用盡回 None。這裡只決定「要抓哪一段」，標注窗口一律以抓回來的實際
    首尾為準。
    """
    span = _fund_span(fund, cfg) if fund else None
    default_start = DEFAULT_START if span is None else span[0].isoformat()
    default_end = date.today().isoformat()
    for attempt in range(MAX_WINDOW_TRIES):
        raw_start = _ask(f"開始日期 [預設 {default_start}]: ")
        if raw_start is None:
            return None
        raw_end = _ask(f"結束日期 [預設 {default_end}]: ")
        if raw_end is None:
            return None
        try:
            lo = parse_day(raw_start or default_start, name="開始日期")
            hi = parse_day(raw_end or default_end, name="結束日期")
        except ValueError as exc:
            print(f"{exc}；請重新輸入（{attempt + 1}/{MAX_WINDOW_TRIES}）")
            continue
        if lo is not None and hi is not None and lo > hi:
            print(
                f"開始日期 {lo.date()} 晚於結束日期 {hi.date()}；"
                f"請重新輸入（{attempt + 1}/{MAX_WINDOW_TRIES}）"
            )
            continue
        start = (lo or pd.Timestamp(DEFAULT_START)).date().isoformat()
        end = (hi or pd.Timestamp(default_end)).date().isoformat()
        return start, end
    print(f"已連續 {MAX_WINDOW_TRIES} 次輸入無效，中止。")
    return None


def _window_text(window: dict) -> tuple[str | None, str | None]:
    """把 resolve_window 的結果轉成 `(start, end)` ISO 字串（缺值時用實際首尾）。"""
    start = window.get("start")
    end = window.get("end")
    if start is None and window.get("first") is not None:
        start = pd.Timestamp(window["first"]).date().isoformat()
    if end is None and window.get("last") is not None:
        end = pd.Timestamp(window["last"]).date().isoformat()
    return start, end


def raw_write_path(
    code: str,
    start: str | date | None = None,
    end: str | date | None = None,
    cfg: dict | None = None,
) -> Path:
    """本次抓取要寫的淨值檔：`<raw_dir>/<code>_<YYYYMMDD>_<YYYYMMDD>.csv`。

    一檔多窗口就是多個檔並存，所以檔名一定帶窗口。沒給窗口時退回該檔最新的
    窗口；該檔一個窗口都沒有時才用舊命名 `<code>_daily_nav.csv`。

    代碼先過白名單：這支會把 `code` 直接接進檔名，不能讓 `..\\x` 過關。
    """
    code = dataio.validate_fund(code)
    if isinstance(start, dict) and cfg is None:  # 舊呼叫端：raw_write_path(code, cfg)
        start, cfg = None, start
    if start is None or end is None:
        entry = dataio.find_entry(code, cfg=cfg)
        if entry is None:
            return dataio.get_raw_dir(cfg) / f"{code}{dataio.NAV_SUFFIX}.csv"
        start, end = entry.start, entry.end
    return dataio.get_raw_dir(cfg) / dataio.raw_filename(code, start, end)


def backup_path(path: Path) -> Path | None:
    """把某個既有淨值檔複製到 `data/.tmp/backup_raw/<檔名>_<YYYYmmdd_HHMMSS>.csv`。

    實作在 `annotate_common.backup_raw_file()`，與 GUI 共用；`BACKUP_DIR` 仍由
    本模組提供，測試可以照舊覆寫它。
    """
    return common.backup_raw_file(path, BACKUP_DIR)


def backup_raw_csv(
    code: str, cfg: dict | None = None, *, path: Path | None = None
) -> Path | None:
    """備份該檔既有淨值檔。

    `path` 給定時就備份那一個檔（多窗口時指定要覆寫的窗口）；不給則備份
    `dataio.raw_csv_path()`（該檔最新窗口）。沒有既有檔回 None。
    """
    src = dataio.raw_csv_path(code, cfg=cfg) if path is None else Path(path)
    return backup_path(src)


def _frame_span(frame: pd.DataFrame) -> tuple[str, str]:
    """淨值表首尾日期（ISO 字串）；抓回來的首尾就是標注窗口。"""
    first = pd.Timestamp(frame["Date"].iloc[0]).date().isoformat()
    last = pd.Timestamp(frame["Date"].iloc[-1]).date().isoformat()
    return first, last


def write_raw_from_fetch(
    code: str,
    start: str,
    end: str,
    cfg: dict | None = None,
    *,
    source: str = "auto",
) -> tuple[Literal["ok", "error"], pd.DataFrame | None]:
    """抓 `[start, end]` 並覆寫該檔淨值檔；失敗只印訊息、不丟例外。

    成功回 `("ok", frame)`（frame 的 `Date` 首尾＝實際抓到的區間）；失敗回
    `("error", None)`，由呼叫端決定要不要沿用既有資料。寫檔前會先把既有檔
    備份到 `data/.tmp/backup_raw/`。
    """
    print(f"抓取 {code} {start}..{end} ...")
    try:
        frame = navsource.fetch_range_any(code, start, end, source=source)
    except Exception as exc:  # noqa: BLE001 - FetchError 或任何來源例外都算抓取失敗
        print(f"抓取失敗：{exc}")
        return "error", None
    # 檔名用「實際抓到的窗口」：來源常常把區間往後延長，用請求區間會名不符實
    first, last = _frame_span(frame)
    target = raw_write_path(code, first, last, cfg)
    try:
        backup = backup_path(target)
    except OSError as exc:
        print(f"抓取失敗：備份既有檔失敗：{exc}")
        return "error", None
    if backup is not None:
        print(f"已備份既有檔 → {backup}")
    try:
        path = navfetch.write_nav_csv(frame, target)
    except Exception as exc:  # noqa: BLE001 - 寫檔失敗同樣不算成功
        print(f"抓取失敗：{exc}")
        return "error", None
    used = frame.attrs.get(navfetch.SOURCE_USED_KEY)
    source_note = "" if not used else f"，來源 {used}"
    print(f"已寫入 {path}（{len(frame)} 筆，{first}..{last}{source_note}）")
    return "ok", frame


def fetch_fund_csv(
    code: str,
    start: str | None,
    end: str | None,
    *,
    force: bool = False,
    source: str = "auto",
    cfg: dict | None = None,
) -> tuple[Literal["ok", "skip", "error"], pd.DataFrame | None]:
    """抓累計淨值並寫進 `data/non_labelled/<code>.csv`。

    回傳 `(狀態, DataFrame)`：`"ok"` 已寫入、`"skip"` 檔已存在且沒給 force、
    `"error"` 抓取或寫檔失敗（訊息已印到 stderr / stdout）。失敗不丟例外，
    讓互動模式能回清單、`--fetch` 能回 exit code。
    """
    cfg = dataio.load_config() if cfg is None else cfg
    try:
        code = validate_fund(code)
        start, end = validate_dates(start, end)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return "error", None
    today = date.today()
    try:
        lo = parse_day(start or DEFAULT_START, name="開始日期")
        hi = parse_day(end or today.isoformat(), name="結束日期")
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return "error", None
    lo = lo or pd.Timestamp(DEFAULT_START)
    hi = hi or pd.Timestamp(today)
    if hi.date() > today:
        print(f"結束日期 {hi.date()} 晚於今天，已調整為 {today}")
        hi = pd.Timestamp(today)
    if lo > hi:
        print(f"錯誤：開始日期 {lo.date()} 晚於結束日期 {hi.date()}", file=sys.stderr)
        return "error", None

    target = raw_write_path(code, lo.date(), hi.date(), cfg)
    # 同一個請求區間已經有窗口檔（含精確命中或被更寬的窗口蓋住）就略過
    existing = dataio.find_raw(code, lo.date(), hi.date(), cfg)
    if existing is not None and not force:
        print(f"{code}: 已存在，略過（--force 覆寫）  {existing}")
        return "skip", None
    try:
        frame = navsource.fetch_range_any(code, lo.date(), hi.date(), source=source)
        first, last = _frame_span(frame)
        target = raw_write_path(code, first, last, cfg)
        path = navfetch.write_nav_csv(frame, target)
    except navfetch.FetchError as exc:
        print(f"抓取失敗：{exc}", file=sys.stderr)
        return "error", None
    except OSError as exc:
        print(f"寫入 {target} 失敗：{exc}", file=sys.stderr)
        return "error", None
    print(
        f"已寫入 {path}（{len(frame)} 筆，"
        f"{frame['Date'].iloc[0]}..{frame['Date'].iloc[-1]}）"
    )
    return "ok", frame


def fetch_only(
    code: str,
    start: str | None,
    end: str | None,
    *,
    force: bool = False,
    source: str = "auto",
    cfg: dict | None = None,
) -> int:
    """非互動抓取（`--fetch <code>`）：只寫檔、不開 GUI；成功 / 略過 exit 0。"""
    try:
        code = validate_fund(code)
        start, end = validate_dates(start, end)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2
    status, _frame = fetch_fund_csv(
        code, start, end, force=force, source=source, cfg=cfg
    )
    return 0 if status in {"ok", "skip"} else 1


def refetch_and_annotate(
    fund: str,
    start: str | None = None,
    end: str | None = None,
    cfg: dict | None = None,
    *,
    no_launch: bool = False,
    interactive: bool = False,
    source: str = "auto",
) -> int | None:
    """先抓再標：抓取 → 備份 → 寫檔 → 用實際抓到的首尾日開標注流程。

    起迄沒給時：開始＝該檔現有首日（沒有就用 `DEFAULT_START`）、結束＝今天。
    抓取失敗時，該檔已有淨值就沿用（`interactive` 會問 y/N，非互動直接警告
    並沿用）；沒有既有資料就回 `None`（互動：回清單）或 1（非互動）。
    """
    cfg = dataio.load_config() if cfg is None else cfg
    try:
        code = validate_fund(fund)
        start, end = validate_dates(start, end)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2
    span = _fund_span(code, cfg)
    default_start = DEFAULT_START if span is None else span[0].isoformat()
    default_end = date.today().isoformat()
    try:
        lo = parse_day(start or default_start, name="開始日期")
        hi = parse_day(end or default_end, name="結束日期")
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    lo = lo or pd.Timestamp(DEFAULT_START)
    hi = hi or pd.Timestamp(default_end)
    if lo > hi:
        print(f"錯誤：開始日期 {lo.date()} 晚於結束日期 {hi.date()}", file=sys.stderr)
        return 1

    status, frame = write_raw_from_fetch(
        code, lo.date().isoformat(), hi.date().isoformat(), cfg, source=source
    )
    if status == "ok" and frame is not None:
        start_iso, end_iso = _frame_span(frame)
    else:
        existing = _fund_span(code, cfg)
        if existing is None:
            # 沒有既有資料可沿用：互動模式回清單，非互動回 exit 1
            return None if interactive else 1
        span_text = f"{existing[0].isoformat()}..{existing[1].isoformat()}"
        if interactive:
            answer = _ask(f"要沿用現有資料（{span_text}）繼續標注嗎? [y/N]: ")
            if answer is None or answer.strip().lower() not in {"y", "yes"}:
                print("已取消。")
                return None
        else:
            print(f"警告：抓取失敗，沿用現有資料（{span_text}）繼續標注。")
        start_iso, end_iso = existing[0].isoformat(), existing[1].isoformat()

    return annotate_fund(code, cfg, no_launch=no_launch, start=start_iso, end=end_iso)


def fetch_then_annotate(
    fund: str, cfg: dict | None = None, *, no_launch: bool = False
) -> int | None:
    """互動模式：選定代碼後先問抓取區間，再走「先抓再標」。

    回傳 `None`＝回清單（取消，或抓取失敗且沒有既有資料可沿用）；整數＝標注
    流程的 exit code（沿用 `annotate_fund()`）。
    """
    window = ask_fetch_window(fund, cfg)
    if window is None:
        return 1
    start, end = window
    return refetch_and_annotate(
        fund, start, end, cfg, no_launch=no_launch, interactive=True
    )


def interactive(cfg: dict | None = None, *, no_launch: bool = False) -> int:
    """互動模式：印狀態表 → 問代碼（Enter=下一檔未審核，[n]=輸入任意代碼）→ 先抓再標。"""
    cfg = dataio.load_config() if cfg is None else cfg
    infos = collect_infos(cfg)
    print(render_list(infos))
    answer = _ask("要標注哪一檔（代碼；Enter=下一檔未審核，[q] 離開）: ")
    if answer is None:
        return 0
    lowered = answer.lower()
    if lowered in {"q", "quit", "exit"}:
        return 0
    if lowered == "n":
        # [n] 保留：語意＝自己輸入任意代碼（新舊檔都走同一條「先抓再標」）
        fund = _ask_fetch_code()
        if fund is None:
            return 0
    elif not answer:
        fund = pick_next(infos)
        if fund is None:
            print("全部基金都已審核，沒有下一檔。")
            return 0
        print(f"下一檔未審核：{fund}")
    else:
        fund = answer
    rc = fetch_then_annotate(fund, cfg, no_launch=no_launch)
    return 0 if rc is None else rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="annotate.py",
        description="標注器入口：列狀態、挑下一檔、先抓淨值再開 GUI（GUI 在 tools/labeler.py）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "不給參數＝互動模式：先印狀態表，再問要標哪一檔；選定後先問抓取區間，\n"
            "抓完淨值才開標注器（標注窗口＝實際抓到的首尾日）。\n"
            "範例：annotate.py --list / annotate.py --next / annotate.py --fund 000369\n"
            f"      annotate.py --fund 000369 --start {DEFAULT_START} --end 2026-12-02\n"
            "      annotate.py --fund 000369 --start 2024-01-01 --end 2026-12-02 --refetch"
        ),
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--list",
        action="store_true",
        help="列出每檔的標注狀態（代碼 / 狀態 / 起訖日 / 交易日數 / 建議窗口 / 段數）後結束",
    )
    group.add_argument(
        "--next",
        action="store_true",
        help="挑第一檔尚未審核的基金（先候選、再已開啟、最後未取得）",
    )
    group.add_argument("--fund", metavar="CODE", help="直接指定基金代碼")
    group.add_argument(
        "--fetch",
        metavar="CODE",
        help="只抓該檔累計淨值寫入 data/non_labelled/ 後結束（不開 GUI）",
    )
    ap.add_argument(
        "--start",
        metavar="YYYY-MM-DD",
        default=None,
        help=(
            "標注窗口起日（含當日）；不給則沿用該檔全歷史，"
            f"互動模式／--refetch 預設該檔現有首日或 {DEFAULT_START}"
        ),
    )
    ap.add_argument(
        "--end",
        metavar="YYYY-MM-DD",
        default=None,
        help="標注窗口迄日（含當日）；不給則用到該檔最後一個交易日",
    )
    ap.add_argument(
        "--no-launch",
        action="store_true",
        help="只做準備（必要時產候選）並印出接下來會執行的命令，不開 GUI",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="配合 --fetch：同名淨值檔已存在時仍覆寫（預設略過）",
    )
    ap.add_argument(
        "--refetch",
        action="store_true",
        help=(
            "配合 --fund：先抓 --start/--end（預設該檔首日..今天）再標注；"
            "抓取失敗時沿用既有資料並印警告"
        ),
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = build_parser().parse_args(argv)
    cfg = dataio.load_config()

    if args.list:
        print(render_list(collect_infos(cfg)))
        return 0

    if args.next:
        infos = collect_infos(cfg)
        fund = pick_next(infos)
        if fund is None:
            print("全部基金都已審核，沒有下一檔。")
            return 0
        print(f"下一檔未審核：{fund}")
        return annotate_fund(
            fund, cfg, no_launch=args.no_launch, start=args.start, end=args.end
        )

    if args.fund:
        if args.refetch:
            return refetch_and_annotate(
                args.fund.strip(),
                args.start,
                args.end,
                cfg,
                no_launch=args.no_launch,
                interactive=False,
            )
        return annotate_fund(
            args.fund, cfg, no_launch=args.no_launch, start=args.start, end=args.end
        )

    if args.fetch:
        return fetch_only(
            args.fetch.strip(),
            args.start,
            args.end,
            force=args.force,
            cfg=cfg,
        )

    return interactive(cfg, no_launch=args.no_launch)


if __name__ == "__main__":
    sys.exit(main())
