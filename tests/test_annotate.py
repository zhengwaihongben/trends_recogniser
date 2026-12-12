"""annotate.py 的測試：`python -X utf8 tests/test_annotate.py`

為什麼不用 pytest：這個環境沒有（也不准）安裝 pytest，比照
`tests/test_core.py` 用最原始的 `assert` + `check()` 計數，結尾印
`ALL PASS` 並 exit 0。

檢查範圍：
1. 四種標注狀態的分類（用 tmp 目錄建 labelled / candidates 檔）；
2. `--next` 的優先序（先候選、再已開啟、最後未取得）與「跳過已審核」；
3. `--list` 的文字含狀態字樣與統計行；
4. `--no-launch` 只印命令、不呼叫會開 GUI 的 subprocess；
5. validate 輸出的解析（段數 / error / warn）；
6. 產生候選失敗時會印 stderr 並回傳 False。

清理只用自己建的 `.tmp_annotate_*` 目錄，刪之前 assert 它就在專案根目錄下；
不用 `shutil.rmtree`（逐檔 unlink、逐層 rmdir）。
"""

from __future__ import annotations

import contextlib
import csv
import errno
import io
import os
import subprocess
import sys
from pathlib import Path

# `python tests/test_annotate.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import annotate  # noqa: E402  （會先 import trendseg，bootstrap 掉 BLAS DLL 問題）
import annotate_gui_logic as gui_logic  # noqa: E402  （純邏輯，不拉 pandas）
import pandas as pd  # noqa: E402

CHECKS = 0

LABEL_HEADER = [
    "fund",
    "start_date",
    "end_date",
    "label",
    "scale",
    "source",
    "note",
]


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止（純 assert，沒有 pytest 可用）。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def check_eq(actual, expected, msg: str) -> None:
    check(actual == expected, f"{msg}：實際 {actual!r}，預期 {expected!r}")


def write_nav(path: Path, code: str, rows: int = 30) -> None:
    """造一個最簡單的淨值 CSV（Date / NAV / DailyReturn），讓 load_raw 讀得到。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    index = pd.bdate_range("2024-01-02", periods=rows)
    df = pd.DataFrame(
        {
            "Date": index.strftime("%Y-%m-%d"),
            "NAV": [1.0 + i * 0.01 for i in range(rows)],
            "DailyReturn": [1.0] * rows,
        }
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_labels(path: Path, code: str, sources: list[str]) -> None:
    """造 7 欄標注 CSV；sources 決定每列的 source（model = 未審核種子）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABEL_HEADER)
        writer.writeheader()
        for source in sources:
            writer.writerow(
                {
                    "fund": code,
                    "start_date": "2024-01-02",
                    "end_date": "2024-01-31",
                    "label": "up",
                    "scale": "main",
                    "source": source,
                    "note": "",
                }
            )


def make_fixture(tmp: Path) -> dict:
    """四檔基金各代表一種狀態，回傳 collect_infos 的目錄設定。"""
    raw_dir = tmp / "raw"
    label_dir = tmp / "labelled"
    candidate_dir = tmp / "candidates"
    for code in ("000001", "000002", "000003", "000004"):
        write_nav(raw_dir / f"{code}.csv", code)
    # 已審核：labelled 有檔、沒有任何 source=model
    write_labels(label_dir / "000001.csv", "000001", ["human", "human_edited"])
    # 已開啟：labelled 有檔但仍含 source=model 的種子列
    write_labels(label_dir / "000002.csv", "000002", ["model", "human"])
    write_labels(candidate_dir / "000002.csv", "000002", ["model"])
    # 只有候選：沒有 labelled，只有 candidates
    write_labels(candidate_dir / "000003.csv", "000003", ["model", "model"])
    # 未取得：兩者都沒有（000004）
    return {
        "raw_dir": raw_dir,
        "label_dir": label_dir,
        "candidate_dir": candidate_dir,
    }


def window_fixture(root: Path, code: str = "000901") -> tuple[dict, str, pd.DatetimeIndex]:
    """在 `.tmp_annotate_*` 造 raw＋候選＋labelled 三份同窗口資料，回 `(cfg, code, 交易日)`。

    真 `data/` 目前沒有「raw 與候選檔同檔」的基金（raw 基金與候選基金兩個集合
    沒有交集），需要 cfg 注入的測試一律用這份 fixture，不依賴真資料。
    """
    cfg = make_cfg(root)
    start, end = "2024-01-02", "2024-01-12"
    idx = pd.bdate_range(start, end)  # 9 個交易日
    name = f"{code}_{start.replace('-', '')}_{end.replace('-', '')}.csv"
    raw_path = root / "raw" / name
    write_nav(raw_path, code, rows=len(idx))
    write_labels(root / "candidates" / name, code, ["model"])
    write_two_segment_labels(
        root / "labelled" / name,
        code,
        [
            ("2024-01-02", "2024-01-05", "up", "main"),
            ("2024-01-08", "2024-01-12", "down", "main"),
        ],
    )
    return cfg, code, pd.DatetimeIndex(idx)


def make_cfg(tmp: Path) -> dict:
    """造一份跟 config.toml 同 shape 的 cfg（目錄全在 tmp 下，不碰真資料）。"""
    return {
        "data": {
            "raw_dir": str(tmp / "raw"),
            "label_dir": str(tmp / "labelled"),
            "candidate_dir": str(tmp / "candidates"),
            "retired_dir": str(tmp / "retired_raw"),
        }
    }


def fake_frame(dates: list[str]) -> pd.DataFrame:
    """造一份 `fetch_range()` 會回來的表（Date / NAV / DailyReturn + 來源 attrs）。"""
    df = pd.DataFrame(
        {
            "Date": dates,
            "NAV": [1.0 + i * 0.01 for i in range(len(dates))],
            "DailyReturn": [0.0] + [1.0] * (len(dates) - 1),
        }
    )
    df.attrs[annotate.navfetch.SOURCE_USED_KEY] = "eastmoney"
    return df


def test_four_states(tmp: Path) -> None:
    dirs = make_fixture(tmp)
    infos = annotate.collect_infos(
        cfg=None,
        raw_dir=dirs["raw_dir"],
        label_dir=dirs["label_dir"],
        candidate_dir=dirs["candidate_dir"],
    )
    check_eq([i["fund"] for i in infos], ["000001", "000002", "000003", "000004"],
             "collect_infos 應照 list_raw_funds 排序")
    states = {i["fund"]: i["state"] for i in infos}
    check_eq(states["000001"], annotate.REVIEWED, "000001 應是已審核")
    check_eq(states["000002"], annotate.SEEDED, "000002 應是已開啟（含 model 列）")
    check_eq(states["000003"], annotate.CANDIDATE_ONLY, "000003 應是只有候選")
    check_eq(states["000004"], annotate.MISSING, "000004 應是未取得")

    segs = {i["fund"]: i["segments"] for i in infos}
    check_eq(segs["000001"], 2, "已審核的段數應取 labelled 檔")
    check_eq(segs["000003"], 2, "只有候選的段數應取 candidates 檔")
    check_eq(segs["000004"], "-", "未取得的段數應是 -")

    by_fund = {i["fund"]: i for i in infos}
    check_eq(by_fund["000001"]["bars"], 30, "交易日數應是 30")
    check_eq(by_fund["000001"]["dates"], "2024-01-02..2024-02-12",
             "起訖日格式應是 YYYY-MM-DD..YYYY-MM-DD")
    print("[1] 四種狀態分類正確（已審核 / 已開啟 / 只有候選 / 未取得）")


def test_next(tmp: Path) -> None:
    dirs = make_fixture(tmp / "a")
    infos = annotate.collect_infos(
        cfg=None,
        raw_dir=dirs["raw_dir"],
        label_dir=dirs["label_dir"],
        candidate_dir=dirs["candidate_dir"],
    )
    check_eq(annotate.pick_next(infos), "000003",
             "--next 應先挑只有候選、且跳過已審核的 000001")

    # 沒有候選時：已開啟優先於未取得；已審核仍要跳過
    dirs2 = make_fixture(tmp / "b")
    (dirs2["candidate_dir"] / "000003.csv").unlink()
    infos2 = annotate.collect_infos(
        cfg=None,
        raw_dir=dirs2["raw_dir"],
        label_dir=dirs2["label_dir"],
        candidate_dir=dirs2["candidate_dir"],
    )
    check_eq(annotate.pick_next(infos2), "000002",
             "沒有候選時應先挑已開啟（000002），不是未取得（000004）")

    # 全部審核完 → None
    only_reviewed = [i for i in infos if i["fund"] == "000001"]
    check_eq(annotate.pick_next(only_reviewed), None, "全部已審核時 --next 應回 None")
    print("[2] --next 優先序與跳過已審核正確")


def test_list_text(tmp: Path) -> None:
    dirs = make_fixture(tmp)
    infos = annotate.collect_infos(
        cfg=None,
        raw_dir=dirs["raw_dir"],
        label_dir=dirs["label_dir"],
        candidate_dir=dirs["candidate_dir"],
    )
    text = annotate.render_list(infos)
    check("已審核" in text, "--list 文字應含「已審核」")
    check("已開啟" in text, "--list 文字應含「已開啟」")
    check("只有候選" in text, "--list 文字應含「只有候選」")
    check("未取得" in text, "--list 文字應含「未取得」")
    check("代碼" in text and "起訖日" in text and "交易日數" in text,
          "--list 表頭應含 代碼 / 起訖日 / 交易日數")
    check("已審核 1 / 共 4 檔" in text, "--list 應印「已審核 1 / 共 4 檔」統計")
    check("另 1 檔已開啟" in text, "--list 統計應含「另 1 檔已開啟」")
    print("[3] --list 文字含四種狀態與統計行")


def test_parse_validate() -> None:
    sample = (
        "驗證目標：data/labelled/000369.csv\n"
        "OK   data/labelled/000369.csv [000369]: 12 段, 0 error, 2 warn\n"
        "\n合計 1 檔：0 error, 2 warn\nOK: 全部通過\n"
    )
    parsed = annotate.parse_validate(sample)
    check(parsed is not None, "parse_validate 應解析出合計行")
    check_eq(parsed[0], 12, "段數應是 12")
    check_eq(parsed[1], 0, "error 應是 0")
    check_eq(parsed[2], 2, "warn 應是 2")
    check(annotate.parse_validate("完全沒有合計行") is None,
          "解析不到合計行時應回 None")
    print("[4] validate 輸出解析正確")


def test_fund_code_forms() -> None:
    """代碼格式：純數字、`SH000001`、美股 ticker（`USO`）都要收；亂碼要擋。

    2026-12-10 的真實 bug：`_ask_fetch_code` 與 GUI 的輸入檢查寫成
    `code.isdigit()`，指數碼與美股 ticker 一律被拒（連 `SH000001` 都不行），
    而 dataio 的窗口檔名也認不出 `USO_...`，清單看不到檔。
    """
    valid = ["024973", "SH000001", "SZ399006", "USO", "KWEB", "AAPL", "uso"]
    for code in valid:
        check(
            annotate.common.is_valid_fund_code(code),
            f"代碼 {code!r} 應被接受",
        )
    for code in ["", "US-O", "US O", "TOOLONG7", "000001_2010", None, "USO!"]:
        check(
            not annotate.common.is_valid_fund_code(code),
            f"代碼 {code!r} 不該被接受",
        )

    original_ask = annotate._ask
    try:
        for typed, expected in (("USO", "USO"), ("sh000001", "sh000001"), (" 024973 ", "024973")):
            annotate._ask = lambda prompt, _v=typed: _v
            with contextlib.redirect_stdout(io.StringIO()):
                got = annotate._ask_fetch_code()
            check_eq(got, expected, f"輸入 {typed!r} 應原樣回 {expected!r}")

        for typed in ("", "US-O", "USO 2020"):
            annotate._ask = lambda prompt, _v=typed: _v
            with contextlib.redirect_stdout(io.StringIO()):
                got = annotate._ask_fetch_code()
            check(got is None, f"輸入 {typed!r} 應取消（回 None）")

        annotate._ask = lambda prompt: None
        with contextlib.redirect_stdout(io.StringIO()):
            check(annotate._ask_fetch_code() is None, "EOF 應取消（回 None）")
    finally:
        annotate._ask = original_ask
    print("[4b] 基金代碼格式（含美股 ticker）正確")


def test_no_launch() -> None:
    """--no-launch 只能印命令：subprocess.call（開 GUI 的路徑）必須 0 次呼叫。

    在 `.tmp_annotate_*` 自建 raw＋候選＋labelled 最小 fixture 並注入 cfg，
    不依賴真 `data/`（真資料目前沒有 raw 與候選檔同檔的基金）。
    """
    code = "000900"
    root = make_tmp_dir()
    try:
        cfg = make_cfg(root)
        raw_path = root / "raw" / f"{code}_20240102_20240112.csv"
        write_nav(raw_path, code, rows=9)
        cand_path = root / "candidates" / raw_path.name
        write_labels(cand_path, code, ["model"])
        write_two_segment_labels(
            root / "labelled" / raw_path.name,
            code,
            [
                ("2024-01-02", "2024-01-05", "up", "main"),
                ("2024-01-08", "2024-01-12", "down", "main"),
            ],
        )
        check(raw_path.exists(), "fixture：raw 窗口檔應存在")
        check(cand_path.exists(), "fixture：候選檔應存在（need_candidates 才會是 False）")

        plan = annotate.plan_actions(code, cfg)
        check(plan["need_candidates"] is False, "已有候選時 need_candidates 應是 False")
        check(any("labeler.py" in str(part) for part in plan["labeler"]),
              "labeler 命令應指向 tools/labeler.py")
        check(any("validate_labels.py" in str(part) for part in plan["validate"]),
              "validate 命令應指向 scripts/validate_labels.py")

        calls: list[tuple] = []
        original_call = annotate.subprocess.call

        def fake_call(*args, **kwargs):
            calls.append((args, kwargs))
            return 0

        annotate.subprocess.call = fake_call
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                rc = annotate.annotate_fund(code, cfg, no_launch=True)
        finally:
            annotate.subprocess.call = original_call
    finally:
        remove_tmp_dir(root)

    out = buffer.getvalue()
    check_eq(rc, 0, "--no-launch 應 exit 0")
    check_eq(calls, [], "--no-launch 不該呼叫 subprocess.call（會開 GUI）")
    check("--no-launch" in out and "接下來會執行" in out,
          "--no-launch 應印出接下來會執行的命令")
    check("tools/labeler.py" in out, "--no-launch 輸出應含 labeler 命令")
    print(f"[5] --no-launch（{code}，tmp fixture）不開 GUI，只印命令")


def test_ensure_candidates_failure() -> None:
    """make_candidates 失敗時要把 stderr 印出來並回傳 False（不碰任何資料檔）。"""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        ok = annotate.ensure_candidates(
            [sys.executable, "-c", "import sys; sys.stderr.write('模擬失敗'); sys.exit(3)"]
        )
    check(ok is False, "make_candidates 失敗時 ensure_candidates 應回傳 False")
    check("模擬失敗" in err.getvalue(), "失敗時應把子行程 stderr 印出來")
    print("[6] 產生候選失敗時會印 stderr 並中止")


def test_window_no_launch() -> None:
    """--start/--end 要一路傳到 labeler 與 validate，並印出窗口（tmp fixture + cfg 注入）。"""
    root = make_tmp_dir()
    calls: list[tuple] = []
    original_call = annotate.subprocess.call

    def fake_call(*args, **kwargs):
        calls.append((args, kwargs))
        return 0

    annotate.subprocess.call = fake_call
    buffer = io.StringIO()
    try:
        cfg, fund, idx = window_fixture(root)
        lo, hi = idx[0].date().isoformat(), idx[-1].date().isoformat()
        with contextlib.redirect_stdout(buffer):
            rc = annotate.annotate_fund(fund, cfg, no_launch=True, start=lo, end=hi)
    finally:
        annotate.subprocess.call = original_call
        remove_tmp_dir(root)

    out = buffer.getvalue()
    want = f"窗口：{idx[0].date()}..{idx[-1].date()}（{len(idx)} 交易日）"
    check_eq(rc, 0, "--no-launch 應 exit 0")
    check_eq(calls, [], "--no-launch 不該呼叫 subprocess.call")
    check(want in out, f"應印出窗口「{want}」，實際輸出：\n{out}")
    check(f"--start {lo}" in out and f"--end {hi}" in out,
          "labeler / validate 命令都應帶 --start/--end")
    check(out.count(f"--start {lo}") == 2,
          "labeler 與 validate 兩條命令都要帶窗口（各一次）")
    print(f"[7] --start/--end 傳到 labeler 與 validate，並印出窗口（{fund}，tmp fixture）")


def test_window_rejects() -> None:
    """start>end 與空窗口 exit 1；日期格式錯（共用 validator）exit 2；都不開子行程。"""
    root = make_tmp_dir()
    calls: list[tuple] = []
    original_call = annotate.subprocess.call

    def fake_call(*args, **kwargs):
        calls.append((args, kwargs))
        return 0

    annotate.subprocess.call = fake_call
    try:
        cfg, fund, _idx = window_fixture(root)
        for lo, hi, expected_rc, needle in (
            ("2025-01-01", "2024-01-01", 1, "晚於"),
            # 格式錯會在組路徑前就被 validate_dates() 擋掉（非法輸入 → rc 2）
            ("2024/01/01", None, 2, "格式錯誤"),
            ("2035-01-01", None, 1, "沒有交易日"),
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(
                io.StringIO()
            ):
                rc = annotate.annotate_fund(fund, cfg, no_launch=True, start=lo, end=hi)
            check_eq(rc, expected_rc, f"非法窗口 {lo}..{hi} 應 exit {expected_rc}")
            check(needle in err.getvalue(),
                  f"錯誤訊息應含「{needle}」，實際：{err.getvalue()!r}")
    finally:
        annotate.subprocess.call = original_call
        remove_tmp_dir(root)
    check_eq(calls, [], "非法窗口不該開 GUI 或產候選")
    print("[8] start>end / 空窗口 exit 1、日期格式錯 exit 2，都不開 GUI")


def test_fetch_window_defaults() -> None:
    """互動抓取區間：Enter ＝ 該檔現有首日 + 今天；沒有既有檔用 DEFAULT_START。"""
    root = make_tmp_dir()
    cfg, fund, idx = window_fixture(root)
    first = idx[0]
    today = annotate.date.today().isoformat()
    prompts: list[str] = []
    original_ask = annotate._ask

    def blank_ask(prompt: str) -> str:
        prompts.append(prompt)
        return ""

    annotate._ask = blank_ask
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            window = annotate.ask_fetch_window(fund, cfg)
    finally:
        annotate._ask = original_ask
    check(window is not None, "Enter 兩次應得到預設抓取區間")
    check_eq(window[0], first.date().isoformat(), "開始日期預設應是該檔現有首日")
    check_eq(window[1], today, "結束日期預設應是今天")
    check_eq(
        prompts[0],
        f"開始日期 [預設 {first.date().isoformat()}]: ",
        "開始日期提示應帶該檔首日",
    )
    check_eq(prompts[1], f"結束日期 [預設 {today}]: ", "結束日期提示應帶今天")

    # 沒有既有淨值檔的基金：開始日期預設回 DEFAULT_START
    prompts.clear()
    annotate._ask = blank_ask
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            window = annotate.ask_fetch_window("777777", cfg)
    finally:
        annotate._ask = original_ask
    check_eq(
        window[0],
        annotate.DEFAULT_START,
        "沒有既有檔時開始日期預設應是 DEFAULT_START",
    )

    # 使用者自己填的日期要原樣變成 ISO 字串
    answers = iter(["2024-03-04", "2025-05-06"])
    annotate._ask = lambda prompt: next(answers)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            window = annotate.ask_fetch_window(fund, cfg)
    finally:
        annotate._ask = original_ask
        remove_tmp_dir(root)
    check_eq(window, ("2024-03-04", "2025-05-06"), "自填日期應原樣保留")
    print("[9] ask_fetch_window 預設值（該檔首日 / 今天 / DEFAULT_START）與自填日期正確")


def test_fetch_window_retry_then_abort() -> None:
    """start>end 要重問；3 次都錯就中止（回 None）；格式錯重問一次後可成功。"""
    root = make_tmp_dir()
    cfg, fund, _idx = window_fixture(root)
    prompts: list[str] = []
    original_ask = annotate._ask

    def bad_ask(prompt: str) -> str:
        prompts.append(prompt)
        return "2025-01-01" if "開始" in prompt else "2024-01-01"

    annotate._ask = bad_ask
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            window = annotate.ask_fetch_window(fund, cfg)
    finally:
        annotate._ask = original_ask
    check_eq(window, None, "3 次 start>end 應回 None")
    check(len(prompts) == 2 * annotate.MAX_WINDOW_TRIES,
          f"應問 {2 * annotate.MAX_WINDOW_TRIES} 次，實際 {len(prompts)} 次")
    check("晚於" in buffer.getvalue(), "重問時應說明是開始晚於結束")
    check("中止" in buffer.getvalue(), "用盡重試後應印「中止」")

    # 格式錯：兩個一起重問，第二次給對就成功
    seq = iter(["2024/01/01", "2024-02-01", "2024-01-01", "2024-02-01"])
    annotate._ask = lambda prompt: next(seq)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            window = annotate.ask_fetch_window(fund, cfg)
    finally:
        annotate._ask = original_ask
        remove_tmp_dir(root)
    check_eq(window, ("2024-01-01", "2024-02-01"), "格式錯後重問應可成功")
    check("格式錯誤" in buffer.getvalue(), "格式錯應印「格式錯誤」")
    print("[10] ask_fetch_window start>end 重問 3 次後中止、格式錯可重問成功")


def test_refetch_writes_backup_and_actual_window(tmp: Path) -> None:
    """先抓再標：抓取→備份→寫檔，標注窗口＝抓到的實際首尾（非輸入字串）。"""
    cfg = make_cfg(tmp)
    code = "999999"
    # 新命名：檔名要與「抓回來的實際區間」一致，才會備份 / 覆寫同一個檔
    raw_file = tmp / "raw" / f"{code}_20240228_20240306.csv"
    write_nav(raw_file, code, rows=6)
    before = raw_file.read_bytes()
    dates = ["2024-02-28", "2024-03-01", "2024-03-06"]
    seen: dict = {}
    original_fetch = annotate.navfetch.fetch_range
    original_annotate = annotate.annotate_fund
    original_backup = annotate.BACKUP_DIR
    annotate.BACKUP_DIR = tmp / "backup"

    def fake_fetch(fund, start, end, **kwargs):
        seen["fetch"] = (fund, start, end)
        return fake_frame(dates)

    def fake_annotate(fund, cfg=None, *, no_launch=False, start=None, end=None):
        seen["annotate"] = (fund, start, end, no_launch)
        return 0

    annotate.navfetch.fetch_range = fake_fetch
    annotate.annotate_fund = fake_annotate
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(code, "2024-03-01", "2024-03-05", cfg)
    finally:
        annotate.navfetch.fetch_range = original_fetch
        annotate.annotate_fund = original_annotate
        annotate.BACKUP_DIR = original_backup

    out = buffer.getvalue()
    check_eq(rc, 0, "抓取成功時應 exit 0")
    check_eq(seen.get("fetch"), (code, "2024-03-01", "2024-03-05"),
             "應把使用者輸入的區間傳給 fetch_range")
    check_eq(seen.get("annotate"), (code, "2024-02-28", "2024-03-06", False),
             "標注窗口應是抓到的實際首尾，不是輸入字串")
    check(raw_file.read_bytes() != before, "抓取後應覆寫同窗口的既有淨值檔")
    written = pd.read_csv(raw_file, dtype=str)
    check_eq(len(written), 3, f"寫入的淨值檔應有 3 筆（實際 {len(written)}）")
    check(f"{code}_20240228_20240306.csv" in out,
          f"寫入路徑應是 <code>_<實際起>_<實際迄>.csv，實際輸出：\n{out}")
    backups = sorted((tmp / "backup").glob(f"{code}_20240228_20240306_*.csv"))
    check_eq(len(backups), 1, "抓取前應備份同名舊檔（<原檔名>_<YYYYmmdd_HHMMSS>.csv）")
    check_eq(backups[0].read_bytes(), before, "備份內容應與抓取前的既有檔相同")
    check(f"抓取 {code} 2024-03-01..2024-03-05 ..." in out,
          "應印「抓取 <code> <start>..<end> ...」")
    check("已備份既有檔 → " in out, "應印備份路徑")
    check("（3 筆，2024-02-28..2024-03-06，來源 eastmoney）" in out,
          f"「已寫入」那行應含筆數 / 實際首尾 / 來源，實際輸出：\n{out}")
    print("[12] 抓取→備份→寫檔，標注窗口＝抓取到的實際首尾")


def test_refetch_failure_reuse_existing(tmp: Path) -> None:
    """抓取失敗但該檔已有淨值：y 用現有首尾、N/Enter 回清單、非互動警告後沿用。"""
    base = tmp / "f1"
    cfg = make_cfg(base)
    code = "000777"
    write_nav(base / "raw" / f"{code}_daily_nav.csv", code, rows=6)
    original_fetch = annotate.navfetch.fetch_range
    original_annotate = annotate.annotate_fund
    original_backup = annotate.BACKUP_DIR
    original_ask = annotate._ask
    annotate.BACKUP_DIR = base / "backup"

    def failing_fetch(*args, **kwargs):
        raise annotate.navfetch.FetchError("模擬抓取失敗")

    seen: dict = {}

    def fake_annotate(fund, cfg=None, *, no_launch=False, start=None, end=None):
        seen["annotate"] = (start, end)
        return 0

    def restore() -> None:
        annotate.navfetch.fetch_range = original_fetch
        annotate.annotate_fund = original_annotate
        annotate.BACKUP_DIR = original_backup
        annotate._ask = original_ask

    # y：用現有資料的首尾繼續標注
    prompts: list[str] = []

    def yes_ask(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    annotate.navfetch.fetch_range = failing_fetch
    annotate.annotate_fund = fake_annotate
    annotate._ask = yes_ask
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(
                code, "2024-03-01", "2024-03-05", cfg, interactive=True
            )
    finally:
        restore()
    out = buffer.getvalue()
    check_eq(rc, 0, "答 y 沿用既有資料後應 exit 0")
    check("抓取失敗：模擬抓取失敗" in out, "抓取失敗應印「抓取失敗：<訊息>」")
    check(
        "要沿用現有資料（2024-01-02..2024-01-09）繼續標注嗎? [y/N]: " in prompts,
        f"應問沿用確認，實際 prompt：{prompts}",
    )
    check_eq(seen.get("annotate"), ("2024-01-02", "2024-01-09"),
             "沿用時窗口應是既有資料的首尾")
    check(not (base / "backup").exists(), "抓取失敗時不該產生備份")

    # N / 空字串：回清單
    annotate.navfetch.fetch_range = failing_fetch
    annotate.annotate_fund = fake_annotate
    annotate._ask = lambda prompt: ""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(
                code, "2024-03-01", "2024-03-05", cfg, interactive=True
            )
    finally:
        restore()
    check_eq(rc, None, "沿用確認答 N/Enter 應回清單（None）")
    check("已取消。" in buffer.getvalue(), "應印「已取消。」")

    # 非互動（--refetch）：不問，直接沿用並印警告
    annotate.navfetch.fetch_range = failing_fetch
    annotate.annotate_fund = fake_annotate
    seen.clear()
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(code, None, None, cfg)
    finally:
        restore()
    out = buffer.getvalue()
    check_eq(rc, 0, "非互動抓取失敗但可沿用時應 exit 0")
    check("警告：抓取失敗，沿用現有資料（2024-01-02..2024-01-09）" in out,
          f"非互動應印警告後沿用，實際輸出：\n{out}")
    check_eq(seen.get("annotate"), ("2024-01-02", "2024-01-09"),
             "非互動沿用時窗口應是既有資料首尾")
    print("[13] 抓取失敗：y 沿用現有首尾、N 取消、非互動警告後沿用")


def test_refetch_failure_without_existing(tmp: Path) -> None:
    """抓取失敗且該檔沒有既有淨值：互動回清單（None）、非互動 exit 1。"""
    base = tmp / "f2"
    cfg = make_cfg(base)
    code = "888888"
    original_fetch = annotate.navfetch.fetch_range
    original_annotate = annotate.annotate_fund
    original_backup = annotate.BACKUP_DIR
    annotate.BACKUP_DIR = base / "backup"

    def failing_fetch(*args, **kwargs):
        raise annotate.navfetch.FetchError("來源掛了")

    def must_not_annotate(*args, **kwargs):
        raise AssertionError("抓取失敗且無既有資料時不該進標注流程")

    annotate.navfetch.fetch_range = failing_fetch
    annotate.annotate_fund = must_not_annotate
    try:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(
                code, "2024-01-01", "2024-02-01", cfg, interactive=True
            )
        check_eq(rc, None, "互動模式抓取失敗且無既有資料應回清單（None）")
        check("抓取失敗：來源掛了" in buffer.getvalue(), "應印抓取失敗訊息")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = annotate.refetch_and_annotate(
                code, "2024-01-01", "2024-02-01", cfg, interactive=False
            )
        check_eq(rc, 1, "非互動抓取失敗且無既有資料應 exit 1")
    finally:
        annotate.navfetch.fetch_range = original_fetch
        annotate.annotate_fund = original_annotate
        annotate.BACKUP_DIR = original_backup
    print("[14] 抓取失敗且無既有資料：互動回清單、非互動 exit 1")


def test_cli_refetch(tmp: Path) -> None:
    """`--fund … --refetch`：先抓再標，labeler / validate 都帶抓到的實際窗口。"""
    base = tmp / "cli"
    cfg = make_cfg(base)
    code = "000555"
    # 已存在的窗口檔名要與抓回來的實際區間一致，才會「備份同名檔 → 覆寫」
    write_nav(base / "raw" / f"{code}_20240202_20240206.csv", code, rows=8)
    write_labels(base / "candidates" / f"{code}.csv", code, ["model"])
    dates = ["2024-02-02", "2024-02-05", "2024-02-06"]
    original_load_config = annotate.dataio.load_config
    original_fetch = annotate.navfetch.fetch_range
    original_backup = annotate.BACKUP_DIR
    original_call = annotate.subprocess.call
    calls: list[tuple] = []
    annotate.dataio.load_config = lambda: cfg
    annotate.navfetch.fetch_range = lambda *args, **kwargs: fake_frame(dates)
    annotate.BACKUP_DIR = base / "backup"
    annotate.subprocess.call = lambda *args, **kwargs: calls.append(args) or 0
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = annotate.main(
                [
                    "--fund",
                    code,
                    "--start",
                    "2024-02-02",
                    "--end",
                    "2024-02-06",
                    "--refetch",
                    "--no-launch",
                ]
            )
    finally:
        annotate.dataio.load_config = original_load_config
        annotate.navfetch.fetch_range = original_fetch
        annotate.BACKUP_DIR = original_backup
        annotate.subprocess.call = original_call
    out = buffer.getvalue()
    check_eq(rc, 0, "--refetch --no-launch 應 exit 0")
    check_eq(calls, [], "--no-launch 不該呼叫 subprocess.call（會開 GUI）")
    check("窗口：2024-02-02..2024-02-06（3 交易日）" in out,
          f"窗口應是抓取結果，實際輸出：\n{out}")
    check_eq(out.count("--start 2024-02-02"), 2,
             "labeler 與 validate 都應帶抓取窗口起日")
    check_eq(out.count("--end 2024-02-06"), 2,
             "labeler 與 validate 都應帶抓取窗口迄日")
    check("已備份既有檔 → " in out and "已寫入" in out, "應印備份與寫入")
    check((base / "backup").is_dir(), "備份目錄應存在")
    print("[15] --fund --refetch 先抓再標，命令帶實際抓到的窗口")


def test_list_shows_suggested_window(tmp: Path) -> None:
    """--list 要有「建議窗口」欄與專案預設窗口那一行。"""
    dirs = make_fixture(tmp)
    infos = annotate.collect_infos(
        cfg=None,
        raw_dir=dirs["raw_dir"],
        label_dir=dirs["label_dir"],
        candidate_dir=dirs["candidate_dir"],
    )
    text = annotate.render_list(infos)
    check("建議窗口" in text, "--list 表頭應含「建議窗口」")
    check_eq(infos[0]["window"], "2024-01-02..2024-02-12",
             "建議窗口應是 max(首日, DEFAULT_START)..末日")
    check(f"預設窗口：{annotate.DEFAULT_START}" in text,
          "統計行下應印全專案預設窗口")
    print("[11] --list 顯示建議窗口與預設窗口")


def write_two_segment_labels(
    path: Path, code: str, segments: list[tuple[str, str, str, str]]
) -> None:
    """造多段標注檔；segments = [(start_date, end_date, label, scale), ...]。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABEL_HEADER)
        writer.writeheader()
        for start, end, label, scale in segments:
            writer.writerow(
                {
                    "fund": code,
                    "start_date": start,
                    "end_date": end,
                    "label": label,
                    "scale": scale,
                    "source": "human",
                    "note": "",
                }
            )


def test_annotate_fund_retires_raw(tmp: Path) -> None:
    """標注存檔後：驗證 0 error → 把 non_labelled 檔歸檔到 retired_raw/；有 error → 保留。"""
    from trendseg import dataio

    code = "000777"
    cfg = make_cfg(tmp)
    raw_dir, label_dir, cand_dir = tmp / "raw", tmp / "labelled", tmp / "candidates"
    raw_path = raw_dir / f"{code}_20240102_20240112.csv"
    write_nav(raw_path, code, rows=9)  # 2024-01-02 .. 2024-01-12
    label_path = label_dir / raw_path.name
    write_two_segment_labels(
        label_path,
        code,
        [
            ("2024-01-02", "2024-01-05", "up", "main"),
            ("2024-01-08", "2024-01-12", "down", "main"),
        ],
    )
    write_labels(cand_dir / raw_path.name, code, ["model"])

    def fake_validate(label, start, end):
        return subprocess.CompletedProcess(
            args=["validate", label, "--start", start, "--end", end],
            returncode=0,
            stdout="合計 1 檔：0 error, 0 warn\n  共 2 段\n",
            stderr="",
        )

    def fake_validate_errors(label, start, end):
        return subprocess.CompletedProcess(
            args=["validate", label, "--start", start, "--end", end],
            returncode=1,
            stdout="合計 1 檔：2 error, 0 warn\n  共 2 段\n",
            stderr="",
        )

    original_validate = annotate.run_validate
    original_call = annotate.subprocess.call
    annotate.subprocess.call = lambda *args, **kwargs: 0
    buffer = io.StringIO()
    try:
        annotate.run_validate = fake_validate
        with contextlib.redirect_stdout(buffer):
            rc = annotate.annotate_fund(code, cfg, no_launch=False, start="2024-01-02",
                                        end="2024-01-12")
    finally:
        annotate.run_validate = original_validate
        annotate.subprocess.call = original_call
    out = buffer.getvalue()
    check_eq(rc, 0, "驗證 0 error 應 exit 0")
    check("已歸檔" in out and "retired_raw" in out,
          f"驗證通過後應把同名 non_labelled 檔歸檔到 retired_raw，實際輸出：\n{out}")
    check(not raw_path.exists(), "驗證通過後 non_labelled 檔應已移出（歸檔）")
    archived = dataio.retired_path(code, "2024-01-02", "2024-01-12", cfg)
    check(archived.exists(), f"歸檔後檔案應出現在 retired_raw：{archived}")
    check(len(dataio.read_nav_csv(archived)) == 9, "歸檔後的淨值檔內容應完整（9 筆）")
    check(label_path.exists(), "標注檔本身不該被刪")

    # 有 error：保留 non_labelled 檔以便重標
    write_nav(raw_path, code, rows=9)
    buffer = io.StringIO()
    original_validate = annotate.run_validate
    original_call = annotate.subprocess.call
    annotate.subprocess.call = lambda *args, **kwargs: 0
    try:
        annotate.run_validate = fake_validate_errors
        with contextlib.redirect_stdout(buffer):
            rc = annotate.annotate_fund(code, cfg, no_launch=False, start="2024-01-02",
                                        end="2024-01-12")
    finally:
        annotate.run_validate = original_validate
        annotate.subprocess.call = original_call
    out = buffer.getvalue()
    check_eq(rc, 2, "驗證有 error 應 exit 2")
    check("驗證有 2 個 error，保留 non_labelled 檔以便重標" in out,
          f"有 error 時應說明保留原因，實際輸出：\n{out}")
    check(raw_path.exists(), "驗證有 error 時 non_labelled 檔必須保留")
    check(len(list(archived.parent.glob("*.csv"))) == 1,
          "驗證有 error 時不該再歸檔，retired_raw 仍只該有前一次那 1 檔")

    # 有比標注檔更新的進行中草稿：不可回收原始檔（草稿少了原始淨值就開不起來）
    draft_cfg = dict(cfg)
    draft_cfg["data"] = dict(cfg["data"], in_progress_dir=str(tmp / "in_progress"))
    draft = dataio.in_progress_path(code, "2024-01-02", "2024-01-12", draft_cfg)
    draft.write_text(
        "fund,start_date,end_date,label,scale,source,note\n"
        f"{code},2024-01-02,2024-01-12,up,main,human,\n",
        encoding="utf-8",
    )
    newer = label_path.stat().st_mtime + 5
    os.utime(draft, (newer, newer))
    buffer = io.StringIO()
    original_validate = annotate.run_validate
    original_call = annotate.subprocess.call
    annotate.subprocess.call = lambda *args, **kwargs: 0
    try:
        annotate.run_validate = fake_validate
        with contextlib.redirect_stdout(buffer):
            rc = annotate.annotate_fund(code, draft_cfg, no_launch=False,
                                        start="2024-01-02", end="2024-01-12")
    finally:
        annotate.run_validate = original_validate
        annotate.subprocess.call = original_call
    out = buffer.getvalue()
    check_eq(rc, 0, "草稿較新時仍算標注成功（rc 0）")
    check("較新的進行中草稿" in out, f"應說明保留原因，實際輸出：\n{out}")
    check(raw_path.exists(), "有較新的進行中草稿時 non_labelled 檔必須保留")
    print("[16b] 較新的進行中草稿不會讓 non_labelled 原始檔被回收")
    print("[16] 標注存檔後驗證通過才歸檔 non_labelled、有 error 則保留")


def test_list_state_uses_gui_predicate(root: Path) -> None:
    """`--list/--next` 的「已審核」必須與 GUI 清單同一份 predicate。

    回歸點：舊版 CLI 自己讀 csv、GUI 自己讀 pandas，空 labelled 檔 CLI 算
    「已審核」（`--next` 因此跳過）、GUI 算「未標注」。現在兩邊都走
    `annotate_common.review_state_of()`，這裡逐種檔案比對「是否已審核」。
    """
    label_dir = root / "labelled"
    cand_dir = root / "candidates"
    label_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    # 同一份判定函式：GUI 與 CLI 拿的是同一個物件（不是各抄一份）
    check(
        gui_logic.review_state_of is annotate.common.review_state_of,
        "GUI 與 CLI 必須共用同一個 review_state_of()",
    )

    cases = {
        # 代碼: (sources 或 None＝壞檔, 預期的 CLI 狀態)
        "000010": (["human", "human_edited"], annotate.REVIEWED),
        "000011": (["model", "human"], annotate.SEEDED),
        "000012": ([], annotate.CANDIDATE_ONLY),  # 空 labelled + 有候選
    }
    for code, (sources, expected) in cases.items():
        lp = label_dir / f"{code}.csv"
        cp = cand_dir / f"{code}.csv"
        if sources is None:
            lp.write_bytes(b"\x00\x01not a csv\xff")
        else:
            write_labels(lp, code, sources)
        write_labels(cp, code, ["model"])
        state = annotate.label_state(lp, cp)
        segments = annotate.common.label_segment_count(lp)
        has_model = annotate.common.label_has_model(lp)
        gui_text = gui_logic.row_status(
            {
                "label_segments": segments,
                "label_has_model": has_model,
                "candidate_path": cp,
                "raw_path": Path("raw.csv"),
            }
        )
        check_eq(state, expected, f"{code} 的 CLI 狀態")
        check_eq(
            state == annotate.REVIEWED,
            gui_text.startswith("已標注"),
            f"{code} 的「已審核」判定 CLI 與 GUI 必須一致（CLI={state}，GUI={gui_text}）",
        )
    # 空 labelled 檔：兩種前端都不可以說已審核（舊版 CLI 的 bug）
    empty_lp = label_dir / "000012.csv"
    check(
        annotate.label_state(empty_lp, cand_dir / "000012.csv") != annotate.REVIEWED,
        "空 labelled 檔不得算已審核",
    )
    check(
        not gui_logic.row_status({"label_segments": 0, "label_has_model": False})
        .startswith("已標注"),
        "0 段的 GUI 列不得顯示已標注",
    )
    # `--next` 會挑到「只有候選」而不是跳過（與 GUI 一致的未審核）
    infos = [
        {
            "fund": "000010",
            "state": annotate.label_state(label_dir / "000010.csv", cand_dir / "000010.csv"),
        },
        {
            "fund": "000012",
            "state": annotate.label_state(label_dir / "000012.csv", cand_dir / "000012.csv"),
        },
    ]
    check_eq(annotate.pick_next(infos), "000012", "--next 應挑到未審核的空 labelled 檔")
    print("[17] --list/--next 的已審核判定與 GUI 共用同一份 predicate")


def test_invalid_fund_and_date_rejected(root: Path) -> None:
    """非法代碼／日期：rc=2、訊息清楚、且在被接進路徑之前就擋掉。"""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = annotate.main(["--fund", "..\\..\\evil", "--no-launch"])
    check_eq(rc, 2, "路徑穿越式代碼應 exit 2")
    check("非法基金代碼" in err.getvalue(), f"錯誤訊息應說明代碼非法，實際：{err.getvalue()!r}")

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = annotate.main(["--fetch", "a/b", "--no-launch"])
    check_eq(rc, 2, "--fetch 收到非法代碼也應 exit 2")

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = annotate.main(["--fund", "000901", "--start", "2024/01/02", "--no-launch"])
    check_eq(rc, 2, "非法日期格式應 exit 2")
    check("開始日期" in err.getvalue(), "錯誤訊息應指出是哪一欄日期")

    # 純函式層：壞輸入丟 ValueError，絕不產生路徑
    for bad in ("..\\..\\evil", "a/b", "", "基金"):
        try:
            annotate.raw_write_path(bad)
        except ValueError:
            pass
        else:
            check(False, f"raw_write_path({bad!r}) 應丟 ValueError")
        try:
            annotate.plan_actions(bad)
        except ValueError:
            pass
        else:
            check(False, f"plan_actions({bad!r}) 應丟 ValueError")
    try:
        annotate.plan_actions("000901", start="2024-13-01", end="2024-12-31")
    except ValueError:
        pass
    else:
        check(False, "plan_actions() 收到不存在的日期應丟 ValueError")
    check(
        not (REPO_ROOT / "evil").exists() and not (REPO_ROOT.parent / "evil").exists(),
        "非法代碼不得在任何目錄留下檔案",
    )
    print("[18] 非法代碼／日期 rc=2，且不組任何路徑")


class _FakeOs:
    """把 `annotate_gui_logic.os` 換成「replace 一定丟 EXDEV」的替身。"""

    def __init__(self, real, replace):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "replace", replace)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)


def test_move_file_cross_volume(root: Path) -> None:
    """`os.replace` 跨磁碟（EXDEV）時要複製＋fsync＋unlink，不可默默失敗。"""
    real_os = gui_logic.os
    root.mkdir(parents=True, exist_ok=True)

    def exdev(_src, _target):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    src = root / "move_src.csv"
    target = root / "moved" / "move_dst.csv"
    src.write_text("a,b\n1,2\n", encoding="utf-8")
    gui_logic.os = _FakeOs(real_os, exdev)
    try:
        moved = gui_logic._move_file(src, target)
        check_eq(moved, target, "跨磁碟搬移應回目標路徑")
        check(target.read_text(encoding="utf-8") == "a,b\n1,2\n", "內容要完整搬過去")
        check(not src.exists(), "來源檔應在複製完成後才刪除")

        raw = root / "raw" / "000901_20240102_20240112.csv"
        raw_text = "Date,NAV\n2024-01-02,1.0\n"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(raw_text, encoding="utf-8")
        result = gui_logic.delete_raw_files(raw, None, backup_root=root / "deleted_raw")
        check(result["raw_removed"] is True, f"刪除應成功：{result['messages']}")
        check(result["raw_backup"] is not None and result["raw_backup"].exists(),
              "跨磁碟時仍要把檔案搬到備份目錄")
        check(result["raw_backup"].read_text(encoding="utf-8") == raw_text,
              "備份內容要與原檔一致")
        check(not raw.exists(), "刪除後原始檔不該還在")

        # 非 EXDEV 的錯誤照樣往上丟，呼叫端才會印「搬移失敗」
        def denied(_src, _target):
            raise OSError(errno.EACCES, "Permission denied")

        gui_logic.os = _FakeOs(real_os, denied)
        victim = root / "denied_src.csv"
        victim.write_text("x", encoding="utf-8")
        try:
            gui_logic._move_file(victim, root / "denied_dst.csv")
        except OSError as exc:
            check_eq(exc.errno, errno.EACCES, "非 EXDEV 的 OSError 要原樣往外丟")
        else:
            check(False, "非 EXDEV 的失敗不可以被吞掉")
        check(victim.exists(), "搬移失敗時來源檔必須留著")
    finally:
        gui_logic.os = real_os
    print("[19] os.replace 跨磁碟 EXDEV 走複製＋fsync＋unlink，失敗不吞")


def make_tmp_dir() -> Path:
    """在專案根目錄開一個 `.tmp_annotate_*` 測試目錄。

    不用 `tempfile.mkdtemp()`：它建立目錄時帶 0o700，在這個 Windows 沙箱裡
    會變成「自己建、自己進不去」的 ACL，連 chmod 都被拒。改用一般 mkdir，
    清理由 `remove_tmp_dir()` 負責。
    """
    path = REPO_ROOT / f".tmp_annotate_{os.urandom(6).hex()}"
    path.mkdir()
    return path


def remove_tmp_dir(path: Path) -> None:
    """只刪自己建的 `.tmp_annotate_*` 目錄：逐檔 unlink、逐層 rmdir。"""
    assert path.parent == REPO_ROOT, f"拒絕刪除專案根目錄以外的路徑：{path}"
    assert path.name.startswith(".tmp_annotate_"), f"拒絕刪除非測試 tmp 目錄：{path}"
    children = sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True)
    for child in children:
        if child.is_dir():
            child.rmdir()
        else:
            child.unlink()
    path.rmdir()


def main() -> int:
    root = make_tmp_dir()
    try:
        test_four_states(root)
        test_next(root)
        test_list_text(root)
        test_list_shows_suggested_window(root / "c")
        test_refetch_writes_backup_and_actual_window(root / "d")
        test_refetch_failure_reuse_existing(root / "e")
        test_refetch_failure_without_existing(root / "f")
        test_cli_refetch(root / "g")
        test_annotate_fund_retires_raw(root / "h")
        test_list_state_uses_gui_predicate(root / "i")
        test_invalid_fund_and_date_rejected(root / "j")
        test_move_file_cross_volume(root / "k")
    finally:
        remove_tmp_dir(root)
    test_parse_validate()
    test_fund_code_forms()
    test_no_launch()
    test_ensure_candidates_failure()
    test_window_no_launch()
    test_window_rejects()
    test_fetch_window_defaults()
    test_fetch_window_retry_then_abort()
    print(f"ALL PASS ({CHECKS} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

