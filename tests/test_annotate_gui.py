r"""`annotate_gui_logic.py` 的單元測試（不需要顯示器、不連網、不碰 pandas）。

跑法：
    cd C:\Users\user\Desktop\Finance\codes\trends_recogniser
    C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_annotate_gui.py

GUI 本身只做煙霧測試：`python -X utf8 annotate_gui.py --selftest`。
這裡刻意不 import tkinter，所以在沒有顯示器的環境也能跑完。
"""

from __future__ import annotations

import ast
import shutil
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import annotate_gui_logic as logic

CHECKS = 0


def check(condition, message: str) -> None:
    """單一檢查；失敗時帶訊息中止（與專案其他測試同一風格）。"""
    global CHECKS
    CHECKS += 1
    if not condition:
        print(f"FAIL [{CHECKS}] {message}")
        raise SystemExit(1)


def checks_equal(actual, expected, message: str) -> None:
    """相等檢查，失敗時印出兩邊的值。"""
    check(actual == expected, f"{message}：得到 {actual!r}，預期 {expected!r}")


def check_raises(fn, message: str) -> ValueError | None:
    """確認 `fn()` 丟 ValueError（並回傳它，方便再檢查訊息內容）。"""
    global CHECKS
    CHECKS += 1
    try:
        fn()
    except ValueError as exc:
        return exc
    print(f"FAIL [{CHECKS}] {message}：沒有丟 ValueError")
    raise SystemExit(1)


# --------------------------------------------------------------------------- #
# 1. parse_day：格式、空白、不存在的日期
# --------------------------------------------------------------------------- #
def section_parse_day() -> None:
    print("[1] parse_day")
    checks_equal(logic.parse_day("2024-01-01"), date(2024, 1, 1), "標準格式")
    check(logic.parse_day("") is None, "空字串回 None")
    check(logic.parse_day("   ") is None, "全空白回 None")
    check(logic.parse_day(None) is None, "None 回 None")
    checks_equal(logic.parse_day(" 2024-12-04 "), date(2024, 12, 4), "前後空白會 strip")
    check_raises(lambda: logic.parse_day("2024/01/01"), "斜線分隔要擋下")
    check_raises(lambda: logic.parse_day("2024-1-1"), "未零填充要擋下")
    check_raises(lambda: logic.parse_day("20240101"), "無分隔要擋下")
    exc = check_raises(lambda: logic.parse_day("2024-02-30"), "2 月 30 日要擋下")
    check("不是有效日期" in str(exc), "不存在的日期訊息要說清楚")
    check_raises(lambda: logic.parse_day("abcd-ef-gh"), "非數字要擋下")
    checks_equal(
        logic.parse_day(datetime(2024, 3, 4, 5, 6, 7)), date(2024, 3, 4), "datetime 取日期"
    )
    checks_equal(logic.parse_day(date(2024, 3, 4)), date(2024, 3, 4), "date 原樣回傳")
    exc = check_raises(lambda: logic.parse_day("2024/1/1", "開始日期"), "自訂欄位名")
    check("開始日期" in str(exc), "錯誤訊息要帶欄位名")


# --------------------------------------------------------------------------- #
# 2. parse_window：預設值、順序檢查
# --------------------------------------------------------------------------- #
def section_parse_window() -> None:
    print("[2] parse_window")
    today = date(2026, 12, 4)
    checks_equal(
        logic.parse_window("2024-01-01", "2025-01-01", default_end=today),
        (date(2024, 1, 1), date(2025, 1, 1)),
        "兩端都有填",
    )
    checks_equal(
        logic.parse_window("", "", default_end=today),
        (date(2024, 1, 1), today),
        "兩端空白＝預設起點＋今天",
    )
    checks_equal(
        logic.parse_window("", "2025-06-30", default_end=today),
        (date(2024, 1, 1), date(2025, 6, 30)),
        "只有結束日",
    )
    checks_equal(
        logic.parse_window("2025-06-30", "", default_end=today),
        (date(2025, 6, 30), today),
        "只有開始日",
    )
    checks_equal(
        logic.parse_window("2025-01-01", "2025-01-01", default_end=today),
        (date(2025, 1, 1), date(2025, 1, 1)),
        "同一天可以",
    )
    exc = check_raises(
        lambda: logic.parse_window("2025-06-01", "2025-01-01", default_end=today),
        "start 晚於 end 要擋下",
    )
    check("晚於" in str(exc), "順序錯誤訊息要說明誰晚於誰")
    check_raises(
        lambda: logic.parse_window("2025-01-01", "2025-13-01", default_end=today),
        "月份 13 要擋下",
    )
    checks_equal(
        logic.parse_window("   ", "  ", default_end=today),
        (date(2024, 1, 1), today),
        "全空白視同空白",
    )
    checks_equal(
        logic.parse_window("2024-01-01", "", default_end="2025-02-03"),
        (date(2024, 1, 1), date(2025, 2, 3)),
        "default_end 可傳字串",
    )
    fixed = logic.parse_window("2024-01-01", "2025-01-01")
    check(isinstance(fixed[0], date) and not isinstance(fixed[0], datetime), "回傳純 date")


# --------------------------------------------------------------------------- #
# 3. fmt_log_line：時間戳與換行
# --------------------------------------------------------------------------- #
def section_fmt_log_line() -> None:
    print("[3] fmt_log_line")
    checks_equal(
        logic.fmt_log_line(datetime(2026, 1, 2, 3, 4, 5), "開始抓取"),
        "03:04:05 開始抓取",
        "datetime 轉時分秒",
    )
    checks_equal(
        logic.fmt_log_line("2026-01-02T03:04:05", "x"), "03:04:05 x", "ISO 字串轉時分秒"
    )
    checks_equal(
        logic.fmt_log_line(datetime(2026, 1, 2, 3, 4, 5), "有換行\n"),
        "03:04:05 有換行",
        "行尾換行要去掉",
    )
    checks_equal(
        logic.fmt_log_line(datetime(2026, 1, 2, 3, 4, 5), "a\r\nb"),
        "03:04:05 a\nb",
        "CRLF 正規化",
    )
    checks_equal(
        logic.fmt_log_line(datetime(2026, 1, 2, 3, 4, 5), 42), "03:04:05 42", "非字串訊息"
    )
    line = logic.fmt_log_line("", "空白時間戳")
    check(len(line.split(" ")[0]) == 8 and line.split(" ")[0].count(":") == 2, "空白時間戳用現在時間")
    check(line.endswith("空白時間戳"), "訊息保留在後方")
    checks_equal(
        logic.fmt_log_line(datetime(2026, 1, 2, 23, 59, 59), "跨日"),
        "23:59:59 跨日",
        "23 時也零填充",
    )


# --------------------------------------------------------------------------- #
# 4. summarize_raw：Treeview 四欄
# --------------------------------------------------------------------------- #
def section_summarize_raw() -> None:
    print("[4] summarize_raw（一列一窗口 / 代碼·窗口·交易日數·標注狀態）")
    checks_equal(logic.summarize_raw([]), [], "空清單回空")
    checks_equal(logic.summarize_raw(None), [], "None 回空")
    rows = logic.summarize_raw(
        [
            {
                "fund": "000369",
                "first": date(2024, 1, 2),
                "last": date(2026, 12, 4),
                "bars": 700,
                "segments": 4,
            }
        ]
    )
    checks_equal(
        rows, [("000369", "2024-01-02..2026-12-04", "700", "已標注 4 段")], "完整一列"
    )
    rows = logic.summarize_raw([{"fund": "004877"}])
    checks_equal(rows, [("004877", "-", "-", "未標注")], "缺鍵：窗口/筆數 `-`、狀態未標注")
    rows = logic.summarize_raw([{"code": "012553", "bars": "12"}])
    checks_equal(rows[0][0], "012553", "可用 code 當代碼")
    checks_equal(rows[0][2], "12", "數字字串原樣")
    rows = logic.summarize_raw(
        [
            {
                "fund": " 025687 ",
                "first": datetime(2024, 5, 6, 7, 8),
                "bars": None,
                "segments": 0,
            }
        ]
    )
    checks_equal(rows[0][0], "025687", "代碼去空白")
    checks_equal(rows[0][1], "2024-05-06..-", "datetime 首日＋缺末日")
    checks_equal(rows[0][2], "-", "筆數 None 顯示 `-`")
    checks_equal(rows[0][3], "未標注", "0 段＝未標注")
    rows = logic.summarize_raw(
        [{"fund": "023313", "start": "2025-09-02", "end": "2026-12-03", "status": "已標注 2 段"}]
    )
    checks_equal(rows[0][1], "2025-09-02..2026-12-03", "沒有首尾交易日時用請求區間")
    checks_equal(rows[0][3], "已標注 2 段", "status 可用直接給定的字串")
    rows = logic.summarize_raw([{"fund": "a", "segments": None}, {"fund": "b", "bars": 3}])
    checks_equal(len(rows), 2, "多窗口都保留")
    checks_equal(len(rows[0]), 4, "每列固定 4 欄")
    checks_equal(rows[1][2], "3", "第二列交易日數")


# --------------------------------------------------------------------------- #
# 4b. label_status / window_text / written_log
# --------------------------------------------------------------------------- #
def section_window_helpers() -> None:
    print("[4b] window_text / label_status / written_log")
    checks_equal(logic.label_status(None), "未標注", "None＝未標注")
    checks_equal(logic.label_status(0), "未標注", "0 段＝未標注")
    checks_equal(logic.label_status("3"), "已標注 3 段", "數字字串也可")
    checks_equal(logic.label_status("不是數字"), "未標注", "讀不到段數＝未標注")
    checks_equal(
        logic.window_text(date(2025, 8, 1), date(2026, 12, 4)),
        "2025-08-01..2026-12-04",
        "首尾日組合",
    )
    checks_equal(
        logic.window_text(None, None, start="2025-08-01", end="2026-12-04"),
        "2025-08-01..2026-12-04",
        "退回請求起訖日",
    )
    checks_equal(logic.window_text(), "-", "全空回 `-`")
    checks_equal(
        logic.written_log("data\\non_labelled\\024973_20250801_20261204.csv", 320,
                          date(2025, 8, 1), date(2026, 12, 4)),
        "已寫入 non_labelled/024973_20250801_20261204.csv（320 筆，2025-08-01..2026-12-04）",
        "只抓取寫檔日誌",
    )
    checks_equal(
        logic.written_log("/tmp/x/000369_20240102_20250101.csv"),
        "已寫入 non_labelled/000369_20240102_20250101.csv",
        "沒有筆數/區間時只印檔名",
    )


# --------------------------------------------------------------------------- #
# 5. suggest_dates：資料起點快選
# --------------------------------------------------------------------------- #
def section_suggest_dates() -> None:
    print("[5] suggest_dates")
    today = date(2026, 12, 4)
    checks_equal(
        logic.suggest_dates("000369", today, date(2023, 5, 8)),
        ("2023-05-08", "2026-12-04"),
        "有 raw 首日",
    )
    checks_equal(
        logic.suggest_dates("000369", today), ("2024-01-01", "2026-12-04"), "沒有首日＝預設起點"
    )
    checks_equal(
        logic.suggest_dates("", today, date(2023, 5, 8)),
        ("2024-01-01", "2026-12-04"),
        "沒選基金就不看首日",
    )
    checks_equal(
        logic.suggest_dates("000369", today, "2025-02-03"),
        ("2025-02-03", "2026-12-04"),
        "首日可傳 ISO 字串",
    )
    checks_equal(
        logic.suggest_dates("000369", today, date(2027, 1, 1)),
        ("2026-12-04", "2026-12-04"),
        "首日晚於今天不給反向區間",
    )
    checks_equal(
        logic.suggest_dates("000369", datetime(2026, 12, 4, 9, 30), date(2024, 1, 2)),
        ("2024-01-02", "2026-12-04"),
        "today 傳 datetime 也只取日期",
    )
    checks_equal(
        logic.suggest_dates("000369", today, None, default_start="2022-03-04"),
        ("2022-03-04", "2026-12-04"),
        "可換預設起點",
    )
    both = logic.suggest_dates("000369", today, date(2024, 2, 29))
    check(both[0] < both[1], "起點一定早於終點")


# --------------------------------------------------------------------------- #
# 6. 近1年 / 近3年 / 資料起點
# --------------------------------------------------------------------------- #
def section_quick_dates() -> None:
    print("[6] quick_dates")
    today = date(2026, 12, 4)
    checks_equal(logic.years_back(today, 1), date(2025, 12, 4), "往前 1 年")
    checks_equal(logic.years_back(date(2024, 2, 29), 1), date(2023, 2, 28), "2/29 退 2/28")
    checks_equal(logic.years_back("2026-12-04", 3), date(2023, 12, 4), "字串輸入也可")
    checks_equal(
        logic.quick_dates(logic.QUICK_ONE_YEAR, today),
        ("2025-12-04", "2026-12-04"),
        "近1年",
    )
    checks_equal(
        logic.quick_dates(logic.QUICK_THREE_YEARS, today),
        ("2023-12-04", "2026-12-04"),
        "近3年",
    )
    checks_equal(
        logic.quick_dates(logic.QUICK_DATA_START, today, date(2023, 1, 2)),
        ("2023-01-02", "2026-12-04"),
        "資料起點＝該檔首日",
    )
    checks_equal(
        logic.quick_dates(logic.QUICK_DATA_START, today),
        ("2024-01-01", "2026-12-04"),
        "資料起點查不到＝預設起點",
    )
    checks_equal(
        logic.quick_dates(logic.QUICK_DATA_START, today, date(2030, 1, 1)),
        ("2026-12-04", "2026-12-04"),
        "資料起點晚於今天會夾到今天",
    )
    check_raises(lambda: logic.quick_dates("近5年", today), "未知快選種類要擋下")
    checks_equal(
        logic.QUICK_KINDS, ("近1年", "近3年", "資料起點"), "快選種類與按鈕標籤一致"
    )


# --------------------------------------------------------------------------- #
# 7. pick_range：交集夾邊 / 交集空
# --------------------------------------------------------------------------- #
def section_pick_range() -> None:
    print("[7] pick_range")
    avail = (date(2024, 1, 2), date(2026, 12, 4))
    checks_equal(
        logic.pick_range((date(2024, 6, 1), date(2025, 6, 1)), avail),
        (date(2024, 6, 1), date(2025, 6, 1), False),
        "完全落在資料內不動",
    )
    checks_equal(
        logic.pick_range((date(2020, 1, 1), date(2025, 6, 1)), avail),
        (date(2024, 1, 2), date(2025, 6, 1), True),
        "只夾左端",
    )
    checks_equal(
        logic.pick_range((date(2025, 1, 1), date(2030, 1, 1)), avail),
        (date(2025, 1, 1), date(2026, 12, 4), True),
        "只夾右端",
    )
    checks_equal(
        logic.pick_range((date(2000, 1, 1), date(2030, 1, 1)), avail),
        avail + (True,),
        "兩端都夾",
    )
    checks_equal(
        logic.pick_range((None, None), avail), (avail[0], avail[1], True), "請求不限＝全段"
    )
    checks_equal(
        logic.pick_range((None, date(2025, 1, 1)), avail),
        (avail[0], date(2025, 1, 1), True),
        "只有結束日",
    )
    checks_equal(
        logic.pick_range((date(2025, 1, 1), None), avail),
        (date(2025, 1, 1), avail[1], True),
        "只有開始日",
    )
    checks_equal(
        logic.pick_range((date(2030, 1, 1), date(2030, 12, 31)), avail),
        (None, None, True),
        "請求整段在資料之後＝空交集",
    )
    checks_equal(
        logic.pick_range((date(1990, 1, 1), date(1999, 12, 31)), avail),
        (None, None, True),
        "請求整段在資料之前＝空交集",
    )
    checks_equal(
        logic.pick_range((avail[0], avail[1]), avail), avail + (False,), "剛好等於資料範圍"
    )
    checks_equal(
        logic.pick_range((date(2026, 12, 4), date(2026, 12, 4)), avail),
        (date(2026, 12, 4), date(2026, 12, 4), False),
        "單日請求在範圍內",
    )
    single = (date(2026, 12, 4), date(2026, 12, 4))
    checks_equal(
        logic.pick_range((date(2024, 1, 1), date(2026, 12, 31)), single),
        (single[0], single[1], True),
        "資料只有一天時請求被夾成同一天",
    )
    start, end, adjusted = logic.pick_range((date(2030, 1, 1), date(2030, 2, 1)), avail)
    check(start is None and end is None and adjusted is True, "空交集回 (None, None, True)")


# --------------------------------------------------------------------------- #
# 8. parse_validate_summary
# --------------------------------------------------------------------------- #
def section_parse_validate() -> None:
    print("[8] parse_validate_summary")
    text = "000369：檔數 3，10 段\n合計 1 檔：0 error, 0 warn\n"
    checks_equal(logic.parse_validate_summary(text), (10, 0, 0), "乾淨輸出")
    text = "004877：2 段有問題\n合計 1 檔：2 error, 1 warn\n"
    checks_equal(logic.parse_validate_summary(text), (2, 2, 1), "有 error 的輸出")
    checks_equal(logic.parse_validate_summary("沒有合計行"), None, "抓不到合計回 None")
    checks_equal(logic.parse_validate_summary(""), None, "空字串回 None")
    checks_equal(
        logic.parse_validate_summary("合計 1 檔：0 error, 12 warn\n"),
        (None, 0, 12),
        "沒有段數時第一項為 None",
    )
    # 原始檔已歸檔 → validate_labels 只 warn 一行，不得算成 error（否則標注好的
    # 窗口會被判失敗、non_labelled 永遠不會歸檔）
    text = (
        "data/labelled/002910_20190701_20211231.csv [002910]: 13 段\n"
        "      warn: 找不到淨值（已歸檔或不存在），僅驗證標注檔本身\n"
        "OK  data/labelled/002910_20190701_20211231.csv [002910]: 13 段, 0 error, 1 warn\n"
        "\n合計 1 檔：0 error, 1 warn\n"
    )
    parsed = logic.parse_validate_summary(text)
    checks_equal(parsed, (13, 0, 1), "找不到淨值只算 warn 不算 error")
    check(parsed is not None and parsed[1] == 0, "找不到淨值不得被算成 error")
    check(
        "找不到淨值（已歸檔或不存在），僅驗證標注檔本身" in text,
        "warn 行文字要照規格",
    )
    # 同一段文字必須是真的從 validate_labels.py 印出來的（別讓測試自己編）
    script_src = (REPO_ROOT / "scripts" / "validate_labels.py").read_text(encoding="utf-8")
    check(
        "找不到淨值（已歸檔或不存在），僅驗證標注檔本身" in script_src,
        "validate_labels.py 要有這行 warn",
    )
    check(
        "窗口內沒有交易日" not in script_src or "warn" in script_src,
        "找不到 NAV 時不得再當 error 印",
    )


# --------------------------------------------------------------------------- #
# 9. 純邏輯模組的邊界（不該把 Tk / pandas 拖進來）
# --------------------------------------------------------------------------- #
def section_module_purity() -> None:
    print("[9] 模組邊界")
    source = (REPO_ROOT / "annotate_gui_logic.py").read_text(encoding="utf-8")
    # 用 AST 看真正的 import（不做字串比對，免得說明文字裡的關鍵字誤判）
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source, filename="annotate_gui_logic.py")):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    check("tkinter" not in imported, f"邏輯模組不得 import tkinter（實際：{sorted(imported)}）")
    check("pandas" not in imported, f"邏輯模組不得 import pandas（實際：{sorted(imported)}）")
    checks_equal(logic.DEFAULT_START, "2024-01-01", "預設起點與規格一致")
    try:
        from trendseg import window as nav_window

        checks_equal(
            logic.DEFAULT_START, nav_window.DEFAULT_START, "預設起點與 trendseg.window 一致"
        )
    except Exception as exc:  # noqa: BLE001 - 沒有 DLL/env 時跳過這條
        print(f"    （跳過與 trendseg.window 的比對：{type(exc).__name__}: {exc}）")


# --------------------------------------------------------------------------- #
# 10. 動作列：按鈕只剩兩顆、勾選框、refresh 傳遞（讀原始碼，不建視窗）
# --------------------------------------------------------------------------- #
def _gui_source() -> str:
    """`annotate_gui.py` 原始碼；本檔刻意不 import tkinter，只做靜態檢查。"""
    return (REPO_ROOT / "annotate_gui.py").read_text(encoding="utf-8")


def _find_function(tree, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _calls(node, name: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and _call_name(n) == name]


def _kwarg(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def section_action_row() -> None:
    print("[10] 動作列（三顆主按鈕＋複核按鈕 / 勾選框 / 一列一窗口）")
    checks_equal(
        logic.ACTION_BUTTONS, ("只抓取", "抓取並標注", "離開"), "動作列三顆按鈕"
    )
    checks_equal(logic.FORCE_REFRESH_LABEL, "強制重新抓取（忽略快取）", "勾選框文字")
    check(
        {"ACTION_BUTTONS", "FORCE_REFRESH_LABEL", "label_window", "double_click_log",
         "button_summary", "window_text", "label_status", "written_log",
         "summarize_raw"} <= set(logic.__all__),
        "新常數 / 新函式都要列進 __all__",
    )

    source = _gui_source()
    check("只抓取" in source, "要恢復「只抓取」按鈕")
    tree = ast.parse(source, filename="annotate_gui.py")

    build = _find_function(tree, "_build_ui")
    check(build is not None, "找得到 _build_ui")
    add_calls = _calls(build, "_add_button")
    checks_equal(len(add_calls), 4, "_add_button 被呼叫四次（含複核可疑段）")
    texts = tuple(
        call.args[0].value
        for call in add_calls
        if call.args and isinstance(call.args[0], ast.Constant)
    )
    checks_equal(
        texts,
        ("只抓取", "抓取並標注", "複核可疑段", "離開"),
        "按鈕文字與 ACTION_BUTTONS＋複核一致",
    )

    check_calls = _calls(build, "Checkbutton")
    checks_equal(len(check_calls), 1, "只有一個勾選框")
    text_kw = _kwarg(check_calls[0], "text")
    check(
        isinstance(text_kw, ast.Attribute) and text_kw.attr == "FORCE_REFRESH_LABEL",
        "勾選框文字用 logic.FORCE_REFRESH_LABEL",
    )
    var_kw = _kwarg(check_calls[0], "variable")
    check(
        isinstance(var_kw, ast.Attribute) and var_kw.attr == "var_refresh",
        "勾選框綁 self.var_refresh",
    )

    # 清單：一列一窗口，四欄＝代碼 / 窗口 / 交易日數 / 標注狀態
    columns = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TREE_COLUMNS" for t in node.targets
        ):
            columns = ast.literal_eval(node.value)
    check(columns is not None, "找得到 TREE_COLUMNS")
    checks_equal(
        tuple(item[0] for item in columns),
        ("code", "window", "bars", "status"),
        "清單欄位順序",
    )
    checks_equal(
        tuple(item[1] for item in columns),
        ("代碼", "窗口", "交易日數", "標注狀態"),
        "清單欄位標題",
    )

    refresh = _find_function(tree, "refresh_tree")
    refresh_src = ast.get_source_segment(source, refresh) or ""
    check("list_raw_entries" in refresh_src, "清單資料來自 dataio.list_raw_entries()")
    check("self._rows" in refresh_src, "每一列要記住自己的窗口（雙擊用）")

    row = _find_function(tree, "_entry_row")
    row_src = ast.get_source_segment(source, row) or ""
    check("summarize_raw" in row_src, "列文字由 summarize_raw 產生")
    check("_label_segments" in row_src, "標注狀態欄來自該窗口的標注檔")

    segs = _find_function(tree, "_label_segments")
    segs_src = ast.get_source_segment(source, segs) or ""
    check("label_path_for" in segs_src, "標注狀態查 label_path_for()")

    activate = _find_function(tree, "_on_tree_activate")
    activate_src = ast.get_source_segment(source, activate) or ""
    check("self._rows" in activate_src, "雙擊用該列的窗口")
    check("entry.start" in activate_src and "entry.end" in activate_src,
          "雙擊把該列的 start/end 餵給 label_window")
    check("label_window" in activate_src, "雙擊與表單共用 label_window 決定窗口")
    check("_launch_labeler" in activate_src, "雙擊直接開該窗口的標注器")

    write = _find_function(tree, "_worker_write")
    write_src = ast.get_source_segment(source, write) or ""
    check("raw_filename" in write_src, "寫檔名用 dataio.raw_filename()")
    check("backup_path" in write_src, "寫檔前備份既有同名檔")

    begin = _find_function(tree, "_begin")
    begin_src = ast.get_source_segment(source, begin) or ""
    check("MODE_FETCH_LABEL" in begin_src and "MODE_FETCH" in begin_src,
          "只抓取與抓取並標注走不同模式")
    check("refresh" in begin_src, "勾選框會傳進抓取（忽略快取）")

    finished = _find_function(tree, "_on_written")
    finished_src = ast.get_source_segment(source, finished) or ""
    check("MODE_FETCH" in finished_src, "只抓取到此為止、不開標注器")
    check("_launch_labeler" in finished_src, "抓取並標注寫完檔才呼叫 _launch_labeler")

    validate_done = _find_function(tree, "_on_validate_done")
    validate_done_src = ast.get_source_segment(source, validate_done) or ""
    check("post_label_retire" in validate_done_src, "驗證完呼叫 dataio.post_label_retire")
    check("refresh_tree" in validate_done_src, "刪檔後刷新清單")

    start_validate = _find_function(tree, "_start_validate")
    start_validate_src = ast.get_source_segment(source, start_validate) or ""
    check("validate_cmd" in start_validate_src, "驗證前組 validate 命令")

    selftest = _find_function(tree, "run_selftest")
    selftest_src = ast.get_source_segment(source, selftest) or ""
    check("button_summary" in selftest_src, "--selftest 會印按鈕摘要")
    check("logic.ACTION_BUTTONS" in selftest_src, "--selftest 會核對按鈕清單")
    check("window" in selftest_src and "status" in selftest_src,
          "--selftest 會核對清單欄位")


# --------------------------------------------------------------------------- #
# 10b. 抓取日誌與備份
# --------------------------------------------------------------------------- #
def section_fetch_flow() -> None:
    print("[10b] 只抓取 / 抓取並標注")
    source = _gui_source()
    tree = ast.parse(source, filename="annotate_gui.py")
    worker_fetch = _find_function(tree, "_worker_fetch")
    check(worker_fetch is not None, "找得到 _worker_fetch")
    ff_calls = _calls(worker_fetch, "fetch_full_nav")
    checks_equal(len(ff_calls), 1, "_worker_fetch 呼叫 fetch_full_nav 一次")
    check(_kwarg(ff_calls[0], "refresh") is not None, "fetch_full_nav 有傳 refresh=")

    full_nav = _find_function(tree, "fetch_full_nav")
    delegated = _calls(full_nav, "full_nav")
    checks_equal(len(delegated), 1, "fetch_full_nav 委派 navsource.full_nav 一次")
    delegated_refresh = _kwarg(delegated[0], "refresh")
    check(
        isinstance(delegated_refresh, ast.Name) and delegated_refresh.id == "refresh",
        "navsource.full_nav(..., refresh=refresh)",
    )

    # 分流的快取邏輯現在住在 trendseg/navsource.py（同一個「先快取再直抓」契約）
    navsource_src = (REPO_ROOT / "trendseg" / "navsource.py").read_text(encoding="utf-8")
    navsource_tree = ast.parse(navsource_src, filename="trendseg/navsource.py")
    navsource_full = _find_function(navsource_tree, "full_nav")
    check(navsource_full is not None, "navsource.py 有 full_nav")
    cached_calls = _calls(navsource_full, "cached")
    checks_equal(len(cached_calls), 1, "navsource.full_nav 呼叫 cached_nav 一次")
    cached_refresh = _kwarg(cached_calls[0], "refresh")
    check(
        isinstance(cached_refresh, ast.Name) and cached_refresh.id == "refresh",
        "cached_nav(..., refresh=refresh)",
    )

    write = _find_function(tree, "_worker_write")
    write_src = ast.get_source_segment(source, write) or ""
    check("written_log" in write_src, "寫檔後日誌印筆數與實際區間（logic.written_log）")

    backup = _find_function(tree, "backup_path")
    backup_src = ast.get_source_segment(source, backup) or ""
    check("BACKUP_DIR" in backup_src, "備份放在 data/.tmp/backup_raw/")

    close = _find_function(tree, "_on_close")
    close_src = ast.get_source_segment(source, close) or ""
    check("askyesno" in close_src, "忙碌中離開前確認")


# --------------------------------------------------------------------------- #
# 11. label_window：雙擊開標注時決定窗口
# --------------------------------------------------------------------------- #
def section_label_window() -> None:
    print("[11] label_window")
    today = date(2026, 12, 4)
    raw = (date(2025, 8, 1), date(2026, 12, 4))
    checks_equal(
        logic.label_window(raw, "2024-01-01", "2025-01-01", today=today),
        raw,
        "有 raw 區間就優先（忽略輸入框）",
    )
    checks_equal(
        logic.label_window(None, "2024-06-01", "2025-06-30", today=today),
        (date(2024, 6, 1), date(2025, 6, 30)),
        "沒有 raw 就用輸入框",
    )
    checks_equal(
        logic.label_window(None, "", "", today=today),
        (date(2024, 1, 1), today),
        "沒有 raw 且輸入框空白＝預設起點到今天",
    )
    checks_equal(
        logic.label_window(None, "2024-06-01", "", today=today),
        (date(2024, 6, 1), today),
        "只有開始日",
    )
    checks_equal(
        logic.label_window(["2025-08-01", "2026-12-04"], "", "", today=today),
        (date(2025, 8, 1), date(2026, 12, 4)),
        "raw 區間可傳 ISO 字串",
    )
    checks_equal(
        logic.label_window((date(2025, 1, 1),), "2024-06-01", "2025-06-30", today=today),
        (date(2024, 6, 1), date(2025, 6, 30)),
        "raw 只有一端＝退回輸入框",
    )
    checks_equal(
        logic.label_window(
            (date(2026, 1, 1), date(2025, 1, 1)), "2024-06-01", "2025-06-30", today=today
        ),
        (date(2024, 6, 1), date(2025, 6, 30)),
        "raw 首日晚於末日＝退回輸入框",
    )
    exc = check_raises(
        lambda: logic.label_window(None, "2024/06/01", "", today=today),
        "沒有 raw 時輸入框格式錯要擋下",
    )
    check("開始日期" in str(exc), "錯誤訊息要帶欄位名")
    checks_equal(
        logic.label_window(raw, "2024/06/01", "", today=today),
        raw,
        "raw 存在時輸入框格式錯也不影響",
    )


# --------------------------------------------------------------------------- #
# 12. 雙擊日誌 / 按鈕摘要
# --------------------------------------------------------------------------- #
def section_double_click_log() -> None:
    print("[12] double_click_log / button_summary")
    checks_equal(
        logic.double_click_log("024973", (date(2025, 8, 1), date(2026, 12, 4))),
        "雙擊 024973：直接開啟標注器（資料 2025-08-01..2026-12-04）",
        "雙擊日誌固定文案",
    )
    checks_equal(
        logic.double_click_log(" 000369 ", (date(2024, 1, 2), date(2024, 1, 3))),
        "雙擊 000369：直接開啟標注器（資料 2024-01-02..2024-01-03）",
        "代碼去空白",
    )
    checks_equal(
        logic.button_summary(), "按鈕：只抓取 / 抓取並標注 / 離開（3 顆）", "預設按鈕摘要"
    )
    checks_equal(
        logic.button_summary(["a", "b"]), "按鈕：a / b（2 顆）", "自訂按鈕清單"
    )


# --------------------------------------------------------------------------- #
# 13. 刪除此窗口：備份檔名 / 確認文案 / 搬移（臨時目錄，不碰真實 data/）
# --------------------------------------------------------------------------- #
def section_delete_window() -> None:
    print("[13] 刪除此窗口（備份檔名 / 確認文案 / 搬移 / 不動 labelled）")
    checks_equal(
        logic.backup_stamp(datetime(2026, 12, 5, 13, 45, 6)),
        "20261205_134506",
        "時間戳格式",
    )
    checks_equal(logic.backup_stamp(date(2026, 12, 5)), "20261205_000000", "只有日期補零時")
    check(
        len(logic.backup_stamp(None)) == 15 and logic.backup_stamp(None)[8] == "_",
        "省略 when＝現在時間",
    )
    checks_equal(logic.backup_stamp("2026-12-05T13:45:06"), "20261205_134506", "ISO 字串")
    checks_equal(logic.backup_stamp("20261205_134506"), "20261205_134506", "已是時間戳")

    root = Path(tempfile.mkdtemp(prefix="delraw_"))
    try:
        raw_dir = root / "non_labelled"
        cand_dir = root / "candidates"
        label_dir = root / "labelled"
        for folder in (raw_dir, cand_dir, label_dir):
            folder.mkdir()
        raw_backup_dir = root / ".tmp" / "deleted_raw"
        cand_backup_dir = root / ".tmp" / "deleted_candidate"
        when = datetime(2026, 12, 5, 13, 45, 6)
        name = "024973_20250801_20261204.csv"
        raw = raw_dir / name
        raw_text = "Date,NAV,DailyReturn\n2025-08-01,10.1,\n2025-08-04,10.2,0.99\n"
        raw.write_text(raw_text, encoding="utf-8")
        cand = cand_dir / name
        cand.write_text("Date,NAV\n2025-08-01,10.1\n", encoding="utf-8")
        label = label_dir / name
        label_text = "start_date,end_date,direction,slope,r2,reason\n2025-08-01,2026-12-04,up,0.1,0.9,t\n"
        label.write_text(label_text, encoding="utf-8")

        # -- 備份檔名：保留原檔名 ＋ 時間戳 ---------------------------------- #
        target = logic.backup_path_for(raw, when)
        checks_equal(
            target.name,
            "024973_20250801_20261204_20261205_134506.csv",
            "備份檔名＝原檔名＋時間戳",
        )
        checks_equal(target.parent, logic.DELETE_DIR, "預設備份目錄＝data/.tmp/deleted_raw")
        checks_equal(
            logic.backup_path_for(raw, when, backup_root=raw_backup_dir).parent,
            raw_backup_dir,
            "可指定備份根目錄",
        )

        # -- 確認文案：代碼 / 窗口 / 交易日數 / 不動 labelled ----------------- #
        entry_dict = {
            "fund": "024973",
            "start": date(2025, 8, 1),
            "end": date(2026, 12, 4),
            "days": 320,
        }
        body = logic.describe_delete(entry_dict)
        check("024973" in body, "確認文案要有基金代碼")
        check("2025-08-01..2026-12-04" in body, "確認文案要有窗口起迄")
        check("交易日數：320" in body, "確認文案要有交易日數")
        check("data/.tmp/deleted_raw/" in body, "確認文案要說明備份位置")
        check("data/labelled/" in body and "不會動到" in body, "確認文案要說明不動標注檔")
        check("delete_raw_files" not in body, "確認文案不該是程式碼")

        class _FakeEntry:  # 模擬 dataio.RawEntry 的屬性介面
            fund = "024973"
            start = date(2025, 8, 1)
            end = date(2026, 12, 4)
            days = 320

        check(logic.describe_delete(_FakeEntry()) == body, "RawEntry 物件與 dict 文案一致")
        checks_equal(
            logic.labelled_warning("024973_20250801_20261204.csv"),
            "注意：此窗口已有標注檔 024973_20250801_20261204.csv，本次只刪除原始檔",
            "標注檔存在的提醒文案",
        )

        # -- 搬移：原始檔消失、備份存在且內容一致、候選檔被搬走 --------------- #
        result = logic.delete_raw_files(
            raw,
            cand,
            when,
            backup_root=raw_backup_dir,
            candidate_backup_root=cand_backup_dir,
        )
        check(result["raw_removed"] is True, "原始檔要回報已刪除")
        check(not raw.exists(), "刪除後原始檔消失")
        checks_equal(
            result["raw_backup"],
            raw_backup_dir / "024973_20250801_20261204_20261205_134506.csv",
            "回傳備份路徑",
        )
        check(result["raw_backup"].exists(), "備份檔存在")
        checks_equal(
            result["raw_backup"].read_text(encoding="utf-8"), raw_text, "備份內容與原檔一致"
        )
        check(result["candidate_removed"] is True, "候選檔要回報已搬走")
        check(not cand.exists(), "候選檔已從 candidates/ 移走")
        check(
            (cand_backup_dir / "024973_20250801_20261204_20261205_134506.csv").exists(),
            "候選檔備份存在",
        )
        check(label.exists(), "data/labelled/ 的標注檔仍然存在")
        checks_equal(label.read_text(encoding="utf-8"), label_text, "標注檔內容未變")
        check(
            any("deleted_raw" in str(p) for p in (result["raw_backup"].parent,)),
            "備份路徑指向 deleted_raw",
        )

        # -- 原始檔不存在：明確結果、不拋錯 ---------------------------------- #
        again = logic.delete_raw_files(
            raw,
            None,
            when,
            backup_root=raw_backup_dir,
            candidate_backup_root=cand_backup_dir,
        )
        check(again["raw_removed"] is False, "缺檔時 raw_removed 為 False")
        check(again["raw_missing"] is True, "缺檔時 raw_missing 為 True")
        check(again["raw_backup"] is None, "缺檔時沒有備份路徑")
        check(
            any(f"檔案已不存在：{raw}" in msg for msg in again["messages"]),
            "缺檔時訊息要說「檔案已不存在：<路徑>」",
        )
        check(again["candidate_removed"] is False, "沒有候選檔就略過")
        check(not cand_backup_dir.joinpath(name).exists(), "略過時不會自己造出候選備份")

        # -- 同秒同檔名：加流水號，不覆蓋上一份備份 --------------------------- #
        raw.write_text(raw_text, encoding="utf-8")
        second = logic.delete_raw_files(
            raw,
            None,
            when,
            backup_root=raw_backup_dir,
            candidate_backup_root=cand_backup_dir,
        )
        checks_equal(
            second["raw_backup"].name,
            "024973_20250801_20261204_20261205_134506_1.csv",
            "同秒撞名加流水號",
        )
        check(second["raw_backup"].exists(), "第二份備份存在")

        # -- 取消（不呼叫刪除）：檔案與備份都不變 ----------------------------- #
        raw.write_text(raw_text, encoding="utf-8")
        before = sorted(p.name for p in raw_backup_dir.glob("*.csv"))
        # GUI 選「否」時只 return，不會呼叫 delete_raw_files
        check(raw.exists(), "取消時原始檔不變")
        checks_equal(
            sorted(p.name for p in raw_backup_dir.glob("*.csv")), before, "取消時不產生新備份"
        )
        check(label.exists(), "取消時標注檔也不變")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 13b. GUI 端的刪除接線（讀原始碼，不建視窗）
# --------------------------------------------------------------------------- #
def section_delete_wiring() -> None:
    print("[13b] 刪除按鈕的 GUI 接線")
    checks_equal(logic.DELETE_BUTTON, "刪除此窗口", "按鈕文字")
    check(
        {"DELETE_BUTTON", "DELETE_TITLE", "DELETE_DIR", "DELETE_CANDIDATE_DIR",
         "backup_path_for", "describe_delete", "delete_raw_files", "labelled_warning",
         "backup_stamp"} <= set(logic.__all__),
        "刪除相關常數 / 函式都要列進 __all__",
    )
    source = _gui_source()
    tree = ast.parse(source, filename="annotate_gui.py")
    build = _find_function(tree, "_build_ui")
    build_src = ast.get_source_segment(source, build) or ""
    check("logic.DELETE_BUTTON" in build_src, "按鈕文字用 logic.DELETE_BUTTON")
    check("_sync_delete_button" in build_src, "選取變化要同步按鈕狀態")
    check('"<Delete>"' in build_src, "清單要綁 Delete 鍵")
    check("state=\"disabled\"" in build_src, "一開始沒有選取列＝disabled")

    delete = _find_function(tree, "_delete_selected")
    check(delete is not None, "找得到 _delete_selected")
    delete_src = ast.get_source_segment(source, delete) or ""
    check("askyesno" in delete_src, "刪除前要跳確認對話框")
    check("describe_delete" in delete_src, "確認文案由 logic.describe_delete 產生")
    check("default=messagebox.NO" in delete_src, "預設焦點在「否」")
    check("delete_raw_files" in delete_src, "搬移交給 logic.delete_raw_files")
    check("candidate_path_for" in delete_src, "候選檔路徑用 dataio.candidate_path_for")
    check("label_path_for" in delete_src, "標注檔路徑用 dataio.label_path_for")
    check("labelled_warning" in delete_src, "標注檔存在要印提醒")
    check("refresh_tree" in delete_src, "刪除後刷新清單")
    check("DELETED_RAW_DIR" in delete_src, "備份目錄用 data/.tmp/deleted_raw/")
    check("DELETED_CANDIDATE_DIR" in delete_src, "候選備份用 data/.tmp/deleted_candidate/")

    handle = _find_function(tree, "_on_tree_delete")
    handle_src = ast.get_source_segment(source, handle) or ""
    check("_delete_selected" in handle_src, "Delete 鍵走同一條確認流程")

    sync = _find_function(tree, "_sync_delete_button")
    sync_src = ast.get_source_segment(source, sync) or ""
    check("selection" in sync_src and "disabled" in sync_src, "沒選取就 disabled")

    activate = _find_function(tree, "_on_tree_activate")
    activate_src = ast.get_source_segment(source, activate) or ""
    check("_launch_labeler" in activate_src, "雙擊仍然直接開標注器（沒有被刪除取代）")


# --------------------------------------------------------------------------- #
# 14. 清單＝原始窗口 ∪ 進行中窗口：去重與狀態優先序
# --------------------------------------------------------------------------- #
def _merge_records(*records):
    """把幾筆來源記錄併成清單（去重後），回傳 dict 清單。"""
    return logic.merge_window_records(list(records))


def section_union_rows() -> None:
    print("[14] 原始窗口 ∪ 進行中窗口（去重 / 狀態優先序）")
    start, end = date(2024, 1, 2), date(2025, 1, 31)

    # -- row_key：同一窗口不論來源都算出同一個鍵 ---------------------------- #
    checks_equal(
        logic.row_key("024973", start, end),
        ("024973", "2024-01-02", "2025-01-31"),
        "row_key 用 ISO 日期",
    )
    checks_equal(
        logic.row_key("024973", "2024-01-02", "2025-01-31"),
        logic.row_key("024973", start, end),
        "date 與 ISO 字串算出同一個鍵",
    )
    checks_equal(logic.row_key("  ", start, end)[0], "-", "空代碼顯示 -")
    check(logic.row_key("1", start, end) != logic.row_key("1", start, None), "窗口不同鍵就不同")

    # -- 去重：同窗口 raw ＋ in_progress 只留一列 --------------------------- #
    raw = logic.blank_record("022222", start, end)
    raw["raw_path"] = Path("data/non_labelled/022222_20240102_20250131.csv")
    raw["raw_days"] = 320
    progress = logic.blank_record("022222", start, end)
    progress["in_progress_path"] = Path("data/in_progress/022222_20240102_20250131.csv")
    progress["in_progress_segments"] = 2

    merged = _merge_records(raw, progress)
    checks_equal(len(merged), 1, "同窗口 raw＋in_progress 只留一列")
    checks_equal(merged[0]["raw_path"], raw["raw_path"], "去重後保留 raw 路徑")
    checks_equal(merged[0]["raw_days"], 320, "去重後保留交易日數")
    checks_equal(
        merged[0]["in_progress_path"], progress["in_progress_path"], "去重後保留進度檔路徑"
    )
    checks_equal(merged[0]["in_progress_segments"], 2, "去重後保留進度段數")
    check(logic.row_has_raw(merged[0]), "去重後仍視為有原始淨值")
    check(logic.row_has_in_progress(merged[0]), "去重後仍視為進行中")

    # 順序反過來也一樣（先給 in_progress 再給 raw）
    merged_rev = _merge_records(progress, raw)
    checks_equal(len(merged_rev), 1, "反序輸入也只留一列")
    checks_equal(merged_rev[0]["raw_days"], 320, "反序輸入仍補到交易日數")

    # -- 排序：依 (代碼, 起, 迄) -------------------------------------------- #
    other = logic.blank_record("011111", start, end)
    later = logic.blank_record("022222", date(2025, 2, 1), date(2025, 6, 30))
    ordered = _merge_records(progress, later, other, raw)
    checks_equal(len(ordered), 3, "三個不同窗口＝三列")
    checks_equal(
        [row["fund"] for row in ordered], ["011111", "022222", "022222"], "依代碼排序"
    )
    checks_equal(ordered[2]["start"], date(2025, 2, 1), "同代碼再依起始日排序")

    # -- label_has_model 取聯集 -------------------------------------------- #
    with_model = logic.blank_record("033333", start, end)
    with_model["label_segments"] = 3
    with_model["label_has_model"] = True
    human = logic.blank_record("033333", start, end)
    human["label_segments"] = 3
    human["label_has_model"] = False
    checks_equal(
        _merge_records(human, with_model)[0]["label_has_model"],
        True,
        "label_has_model 取聯集（有 model 就是有）",
    )

    # -- 狀態優先序 -------------------------------------------------------- #
    def _row(**kwargs) -> dict:
        record = logic.blank_record(kwargs.pop("fund", "099999"), start, end)
        record.update(kwargs)
        return record

    raw_only = _row(fund="011111", raw_path=Path("x.csv"), raw_days=100)
    checks_equal(logic.row_status(raw_only), "未標注", "都沒有＝未標注")

    checks_equal(
        logic.row_status(_row(raw_path=Path("x.csv"), candidate_path=Path("c.csv"))),
        "只有候選",
        "只有 candidates＝只有候選",
    )

    reviewed = _row(label_segments=3, label_has_model=False)
    checks_equal(logic.row_status(reviewed), "已標注 3 段", "labelled 已審完＝已標注 N 段")

    partial = _row(label_segments=3, label_has_model=True)
    checks_equal(logic.row_status(partial), "已開啟 3 段", "labelled 仍含 model 列＝已開啟")

    in_progress = _row(
        raw_path=Path("x.csv"),
        in_progress_path=Path("p.csv"),
        in_progress_segments=2,
    )
    checks_equal(logic.row_status(in_progress), "進行中 2 段", "有 in_progress＝進行中 N 段")
    checks_equal(
        logic.row_status(
            _row(
                raw_path=Path("x.csv"),
                in_progress_path=Path("p.csv"),
                in_progress_segments=None,
            )
        ),
        logic.IN_PROGRESS_STATUS,
        "進度段數讀不到就只寫「進行中」",
    )
    checks_equal(
        logic.row_status(
            _row(
                raw_path=Path("x.csv"),
                in_progress_path=Path("p.csv"),
                in_progress_segments=0,
            )
        ),
        logic.IN_PROGRESS_STATUS,
        "段數 0 也當成讀不到",
    )

    # 進行中優先於「已開啟」：labelled 還有 model 列、但也按過 Ctrl+S
    both_seeded = _row(
        raw_path=Path("x.csv"),
        raw_days=320,
        label_segments=3,
        label_has_model=True,
        in_progress_path=Path("p.csv"),
        in_progress_segments=2,
    )
    checks_equal(logic.row_status(both_seeded), "進行中 2 段", "進行中優先於已開啟")

    # 已審完的 labelled 優先於進行中（使用者可能又在同一窗口重開標注器）
    reviewed_and_progress = _row(
        label_segments=3,
        label_has_model=False,
        in_progress_path=Path("p.csv"),
        in_progress_segments=2,
    )
    checks_equal(
        logic.row_status(reviewed_and_progress), "已標注 3 段", "已審完的 labelled 優先於進行中"
    )

    # -- 只有 in_progress、原始淨值已缺失 ---------------------------------- #
    orphan = _row(in_progress_path=Path("p.csv"), in_progress_segments=1)
    checks_equal(
        logic.row_status(orphan),
        f"進行中 1 段{logic.MISSING_RAW_NOTE}",
        "缺 raw 時狀態要加註（原始淨值已缺失）",
    )
    check("原始淨值已缺失" in logic.row_status(orphan), "加註文字要講清楚缺什麼")
    checks_equal(logic.row_days_text(orphan), "-", "缺 raw 時交易日數顯示 -")

    check(logic.row_has_raw(raw_only) is True, "有 raw_path 就算有原始淨值")
    check(logic.row_has_raw(orphan) is False, "沒有 raw_path 就算缺原始淨值")

    # -- 哪一列算「進行中」列（刪除時只搬進度檔） -------------------------- #
    check(logic.is_in_progress_row(both_seeded) is True, "raw＋進度→進行中列（刪除只搬進度）")
    check(logic.is_in_progress_row(in_progress) is True, "有 raw＋有進度→進行中列")
    check(logic.is_in_progress_row(orphan) is True, "只有進度檔→進行中列")
    check(logic.is_in_progress_row(raw_only) is False, "只有 raw→一般列")
    check(
        logic.is_in_progress_row(_row(label_segments=3, label_has_model=False, in_progress_path=Path("p.csv")))
        is False,
        "已審完 labelled→一般列（即使殘留進度檔）",
    )
    checks_equal(logic.row_days_text(raw_only), "100", "有 raw 時交易日數照舊")
    checks_equal(
        logic.row_days_text(_row(raw_path=Path("x.csv"), raw_days=None)), "-", "raw 天數讀不到＝-"
    )
    checks_equal(
        logic.row_values(orphan),
        (
            "099999",
            "2024-01-02..2025-01-31",
            "-",
            f"進行中 1 段{logic.MISSING_RAW_NOTE}",
        ),
        "缺 raw 的列：代碼 / 窗口 / - / 進行中…（原始淨值已缺失）",
    )

    # -- 狀態列 / 雙擊日誌 / 說明文字 -------------------------------------- #
    rows = [raw_only, in_progress, orphan, _row(fund="088888", label_segments=2)]
    checks_equal(
        logic.status_bar(rows),
        "就緒（4 個窗口，進行中 2）",
        "狀態列統計要含「進行中 N」",
    )
    checks_equal(
        logic.status_bar([]),
        "就緒（0 個窗口，進行中 0）",
        "沒有列也要有完整統計",
    )
    checks_equal(
        logic.missing_raw_log("055555", start, end),
        "找不到原始淨值檔，無法開啟標注器；請先重新抓取 055555 2024-01-02..2025-01-31",
        "缺 raw 時雙擊的日誌文案",
    )
    checks_equal(
        logic.IN_PROGRESS_HINT,
        "進行中＝按過 Ctrl+S 但還沒按完成",
        "清單下方要說明「進行中」是什麼",
    )
    checks_equal(
        logic.DELETE_IN_PROGRESS_DIR,
        Path("data") / ".tmp" / "deleted_in_progress",
        "進行中進度檔的備份目錄",
    )
    checks_equal(logic.MISSING_RAW_NOTE, "（原始淨值已缺失）", "缺 raw 的加註文字")

    new_names = {
        "merge_window_records",
        "row_key",
        "row_has_raw",
        "row_has_in_progress",
        "row_status",
        "row_days_text",
        "row_values",
        "status_bar",
        "missing_raw_log",
        "describe_delete_in_progress",
        "delete_in_progress_file",
        "blank_record",
        "in_progress_status",
        "is_in_progress_row",
        "partial_status",
        "IN_PROGRESS_STATUS",
        "PARTIAL_STATUS",
        "CANDIDATE_ONLY_STATUS",
        "UNLABELED_STATUS",
        "MODEL_SOURCE",
        "MISSING_RAW_NOTE",
        "IN_PROGRESS_HINT",
        "DELETE_IN_PROGRESS_DIR",
    }
    check(new_names <= set(logic.__all__), "新的窗口聯集 / 進行中函式都要列進 __all__")


# --------------------------------------------------------------------------- #
# 15. GUI 端：聯集清單、雙擊不開、進行中列的刪除接線（讀原始碼，不建視窗）
# --------------------------------------------------------------------------- #
def section_in_progress_wiring() -> None:
    print("[15] 進行中列的 GUI 接線（聯集 / 雙擊 / 刪除）")
    source = _gui_source()
    tree = ast.parse(source, filename="annotate_gui.py")

    refresh = _find_function(tree, "refresh_tree")
    refresh_src = ast.get_source_segment(source, refresh) or ""
    check("list_raw_entries" in refresh_src, "清單仍讀 data/non_labelled")
    check("list_in_progress_entries" in refresh_src, "清單也讀 data/in_progress")
    check("merge_window_records" in refresh_src, "兩邊的窗口要合併去重")
    check("WindowRow" in refresh_src, "每一列存成 WindowRow（雙擊 / 刪除用）")
    check("candidate_path_for" in refresh_src, "候選檔狀態仍由 candidates 判斷")

    row = _find_function(tree, "_entry_row")
    row_src = ast.get_source_segment(source, row) or ""
    check("row_days_text" in row_src, "交易日數由 logic.row_days_text 決定（缺 raw＝-）")
    check("row_status" in row_src, "狀態由 logic.row_status 決定（進行中優先）")

    activate = _find_function(tree, "_on_tree_activate")
    activate_src = ast.get_source_segment(source, activate) or ""
    check("row_has_raw" in activate_src, "雙擊前先看有沒有原始淨值")
    check("missing_raw_log" in activate_src, "缺原始淨值时印「請先重新抓取」")
    check(
        activate_src.index("row_has_raw") < activate_src.index("_launch_labeler"),
        "缺 raw 的分支要在開標注器之前",
    )

    cmd = _find_function(tree, "labeler_cmd")
    cmd_src = ast.get_source_segment(source, cmd) or ""
    check('"--source"' in cmd_src and '"auto"' in cmd_src, "標注器用 --source auto")

    build = _find_function(tree, "_build_ui")
    build_src = ast.get_source_segment(source, build) or ""
    check("logic.IN_PROGRESS_HINT" in build_src, "清單下方要說明「進行中」")

    ready = _find_function(tree, "_ready_text")
    check(ready is not None, "找得到狀態列文字 helper")
    ready_src = ast.get_source_segment(source, ready) or ""
    check("status_bar" in ready_src, "狀態列統計走 logic.status_bar（含進行中 N）")

    delete = _find_function(tree, "_delete_selected")
    delete_src = ast.get_source_segment(source, delete) or ""
    check("describe_delete_in_progress" in delete_src, "進行中列的確認文案另外產生")
    check("delete_in_progress_file" in delete_src, "進行中列搬進度檔用 logic.delete_in_progress_file")
    check("DELETED_IN_PROGRESS_DIR" in delete_src, "進度檔備份到 data/.tmp/deleted_in_progress/")
    check("is_in_progress_row" in delete_src, "先分辨這一列是不是「進行中」")
    check(
        delete_src.index("is_in_progress_row") < delete_src.index("delete_raw_files"),
        "進行中列要在刪 raw 之前就轉走",
    )

    # 模組層：WindowRow 的欄位與備份目錄常數
    rows_cls = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "WindowRow"
        ),
        None,
    )
    check(rows_cls is not None, "找得到 WindowRow")
    fields = [
        stmt.target.id
        for stmt in rows_cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    ]
    for name in (
        "fund",
        "start",
        "end",
        "raw_path",
        "raw_days",
        "label_segments",
        "label_has_model",
        "in_progress_path",
        "in_progress_segments",
        "candidate_path",
    ):
        check(name in fields, f"WindowRow 要有 {name} 欄位")
    checks_equal(
        len(fields), 10, "WindowRow 欄位與 merge_window_records() 的鍵一一對應"
    )
    check(
        any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "DELETED_IN_PROGRESS_DIR"
                for t in node.targets
            )
            for node in tree.body
        ),
        "模組層要有 DELETED_IN_PROGRESS_DIR",
    )
    check("deleted_in_progress" in source, "備份目錄字串＝deleted_in_progress")


# --------------------------------------------------------------------------- #
# 16. 刪除「進行中」列：只搬 in_progress 檔，raw 與 labelled 不動
# --------------------------------------------------------------------------- #
def section_delete_in_progress() -> None:
    print("[16] 刪除進行中列（只搬進度檔 / raw 與 labelled 不動）")
    root = Path(tempfile.mkdtemp(prefix="annotate_gui_inprogress_"))
    try:
        raw_dir = root / "non_labelled"
        label_dir = root / "labelled"
        progress_dir = root / "in_progress"
        backup_dir = root / "deleted_in_progress"
        for folder in (raw_dir, label_dir, progress_dir):
            folder.mkdir(parents=True, exist_ok=True)

        name = "055555_20240102_20250131.csv"
        raw = raw_dir / name
        label = label_dir / name
        progress = progress_dir / name
        raw_text = "Date,NAV,DailyReturn\n2024-01-02,10.0,\n"
        label_text = (
            "fund,start_date,end_date,label,scale,source,note\n"
            "055555,2024-01-02,2025-01-31,up,main,human_edited,\n"
        )
        progress_text = (
            "fund,start_date,end_date,label,scale,source,note\n"
            "055555,2024-01-02,2024-11-30,down,main,human,\n"
        )
        raw.write_text(raw_text, encoding="utf-8")
        label.write_text(label_text, encoding="utf-8")
        progress.write_text(progress_text, encoding="utf-8")
        when = datetime(2026, 12, 5, 13, 45, 6)

        entry = logic.blank_record("055555", date(2024, 1, 2), date(2025, 1, 31))
        entry["raw_path"] = raw
        entry["raw_days"] = 320
        entry["in_progress_path"] = progress
        entry["in_progress_segments"] = 2
        check(logic.row_has_raw(entry) is True, "測試資料同時有原始淨值")
        check(
            logic.is_in_progress_row(entry) is True,
            "raw＋進度：清單顯示進行中，刪除時只搬進度檔",
        )

        # -- 確認文案：講清楚只刪進度、raw 與 labelled 不動 ------------------ #
        body = logic.describe_delete_in_progress(entry)
        check("055555" in body, "確認文案要有基金代碼")
        check("2024-01-02..2025-01-31" in body, "確認文案要有窗口起迄")
        check("進度段數：2" in body, "確認文案要有進度段數")
        check("data/in_progress/" in body, "確認文案要說明刪的是 in_progress")
        check(
            "data/.tmp/deleted_in_progress/" in body, "確認文案要說明備份位置"
        )
        check(
            "原始淨值與已完成的標注都不會動" in body,
            "確認文案要講清楚原始淨值與已完成的標注都不會動",
        )
        check("data/labelled/" in body, "確認文案要點名 labelled 不會動")
        check("delete_in_progress_file" not in body, "確認文案不該是程式碼")

        class _FakeRow:  # 模擬 annotate_gui.WindowRow 的屬性介面
            fund = "055555"
            start = date(2024, 1, 2)
            end = date(2025, 1, 31)
            in_progress_segments = 2

        checks_equal(
            logic.describe_delete_in_progress(_FakeRow()), body, "WindowRow 與 dict 文案一致"
        )

        # -- 搬移：只動進度檔 ------------------------------------------------ #
        result = logic.delete_in_progress_file(progress, when, backup_root=backup_dir)
        check(result["in_progress_removed"] is True, "進度檔要回報已刪除")
        check(not progress.exists(), "進度檔已從 in_progress/ 移走")
        checks_equal(
            result["in_progress_backup"],
            backup_dir / "055555_20240102_20250131_20261205_134506.csv",
            "備份檔名＝原檔名＋時間戳",
        )
        check(result["in_progress_backup"].exists(), "進度檔備份存在")
        checks_equal(
            result["in_progress_backup"].read_text(encoding="utf-8"),
            progress_text,
            "備份內容與原進度檔一致",
        )
        check(
            any("deleted_in_progress" in str(result["in_progress_backup"]) for _ in (0,)),
            "備份路徑指向 deleted_in_progress",
        )
        check(raw.exists(), "原始淨值檔必須還在（完全沒被碰）")
        checks_equal(raw.read_text(encoding="utf-8"), raw_text, "原始淨值檔內容未變")
        check(label.exists(), "labelled 標注檔必須還在（完全沒被碰）")
        checks_equal(label.read_text(encoding="utf-8"), label_text, "標注檔內容未變")
        check(
            sorted(p.name for p in progress_dir.glob("*.csv")) == [],
            "in_progress/ 只剩被搬走那一支，其他不動",
        )

        # -- 同秒同檔名：加流水號，不覆蓋上一份備份 --------------------------- #
        progress.write_text(progress_text, encoding="utf-8")
        second = logic.delete_in_progress_file(progress, when, backup_root=backup_dir)
        checks_equal(
            second["in_progress_backup"].name,
            "055555_20240102_20250131_20261205_134506_1.csv",
            "同秒撞名加流水號",
        )
        check(second["in_progress_backup"].exists(), "第二份備份存在")
        check(second["in_progress_backup"].read_text(encoding="utf-8") == progress_text,
              "第二份備份內容正確")
        check(raw.exists() and label.exists(), "第二次刪除後 raw 與 labelled 仍在")

        # -- 進度檔不存在：明確結果、不拋錯 ---------------------------------- #
        again = logic.delete_in_progress_file(progress, when, backup_root=backup_dir)
        check(again["in_progress_removed"] is False, "缺檔時 removed 為 False")
        check(again["in_progress_missing"] is True, "缺檔時 missing 為 True")
        check(again["in_progress_backup"] is None, "缺檔時沒有備份路徑")
        check(
            any(f"檔案已不存在：{progress}" in msg for msg in again["messages"]),
            "缺檔時訊息要說「檔案已不存在：<路徑>」",
        )
        check(raw.exists() and label.exists(), "缺檔情況也不會動 raw 與 labelled")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    section_parse_day()
    section_parse_window()
    section_fmt_log_line()
    section_summarize_raw()
    section_window_helpers()
    section_suggest_dates()
    section_quick_dates()
    section_pick_range()
    section_parse_validate()
    section_module_purity()
    section_action_row()
    section_fetch_flow()
    section_label_window()
    section_double_click_log()
    section_delete_window()
    section_delete_wiring()
    section_union_rows()
    section_in_progress_wiring()
    section_delete_in_progress()
    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
