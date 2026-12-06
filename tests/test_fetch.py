"""`trendseg/fetch.py` 的離線測試：`python -X utf8 tests/test_fetch.py`

完全不打網路：所有 HTTP 都換成回傳固定 JS 字串的假函式
（`fetch._http_get`），akshare 也換成固定的 DataFrame（`fetch._akshare_raw_frame`）。
字串裡刻意同時放 `Data_netWorthTrend`（單位淨值）與 `Data_ACWorthTrend`
（累計淨值），用來證明解析的是**累計**那一條。

可選的網路葉端點測試（預設不跑，CI 不依賴網路）：
    set TRENDSEG_NET=1 && python -X utf8 tests/test_fetch.py
或  python -X utf8 tests/test_fetch.py --net

全歷史快取（`fetch.cached_nav()`）也測：命中快取不得發任何請求、`refresh=True`
會重抓、`clip_range()` 的交集與空交集、快取 CSV 來回一致，以及
`scripts/fetch_nav.py --full` / 空交集 exit 3 的路徑。

暫存檔只寫在 `data/.tmp/` 底下，結束只刪自己建的那個子目錄
（不用 `shutil.rmtree`，逐檔 unlink、逐層 rmdir）。快取目錄也一樣：整個測試
過程都把 `fetch.CACHE_DIR` 指到 `data/.tmp/fetch_*/cache`，絕不碰真正的
`data/.cache`。
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
from datetime import date, datetime
from pathlib import Path

# `python tests/test_fetch.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
import pandas as pd  # noqa: E402
from trendseg import dataio, fetch  # noqa: E402

CHECKS = 0
FAILED = 0

# 硬規則：暫存檔一律放 data/.tmp/，不准碰 data/non_labelled 等既有資料
TMP_ROOT = REPO_ROOT / "data" / ".tmp"

# 主測試序列：含正報酬、負報酬與重複日案例
SERIES = [
    ("2024-01-01", 1.0),
    ("2024-01-02", 1.0234),  # +2.34%
    ("2024-01-03", 1.0201),  # 負報酬
    ("2024-01-04", 1.05),
    ("2024-01-05", 1.07),
]

# 寫檔 / load_raw 用：嚴格遞增（累計淨值性質）
MONO_SERIES = [
    ("2024-01-01", 1.0),
    ("2024-01-02", 1.01),
    ("2024-01-03", 1.02),
    ("2024-01-04", 1.03),
    ("2024-01-05", 1.04),
]


def check(cond: bool, msg: str) -> None:
    """記一條檢查並印 OK；失敗印 FAIL（不中止，最後一起計數）。"""
    global CHECKS, FAILED
    CHECKS += 1
    if cond:
        print(f"OK   {msg}")
    else:
        FAILED += 1
        print(f"FAIL {msg}")


def check_eq(actual, expected, msg: str) -> None:
    check(actual == expected, f"{msg}（實際 {actual!r}，預期 {expected!r}）")


def _epoch_ms(day: str) -> int:
    """`YYYY-MM-DD`（台北時間）→ 毫秒 timestamp（東財的格式）。"""
    stamp = datetime.fromisoformat(day).replace(tzinfo=fetch.CST)
    return int(stamp.timestamp() * 1000)


def make_js(rows: list[tuple[str, float]], name: str = "測試累計基金") -> str:
    """造一段像真的東財 JS：同時含單位淨值與累計淨值兩條序列。"""
    body = ", ".join(f"[{_epoch_ms(day)},{value}]" for day, value in rows)
    return (
        f'var fS_name = "{name}";\n'
        'var fS_code = "000369";\n'
        'var Data_netWorthTrend = [{"x":1704067200000,"y":0.5},'
        '{"x":1704153600000,"y":0.6}];\n'
        f"var Data_ACWorthTrend = [{body}];\n"
        "var Data_grandTotal = [];\n"
    )


class HTTPStub:
    """假的 `fetch._http_fetch_bytes`：回固定 bytes 或丟指定例外，並記錄呼叫。"""

    def __init__(self, text: str | None = None, error: BaseException | None = None):
        self.text = text
        self.error = error
        self.calls: list[tuple[str, float]] = []

    def __call__(self, url: str, timeout: float = 20.0) -> bytes:
        self.calls.append((url, timeout))
        if self.error is not None:
            raise self.error
        return (self.text or "").encode("utf-8")


class stub_http:
    """with stub_http(HTTPStub(...)): 期間內所有 HTTP 都是假的（不打網路）。"""

    def __init__(self, stub: HTTPStub):
        self.stub = stub
        self._original = None

    def __enter__(self) -> HTTPStub:
        self._original = fetch._http_fetch_bytes
        fetch._http_fetch_bytes = self.stub  # type: ignore[assignment]
        return self.stub

    def __exit__(self, *exc_info) -> None:
        fetch._http_fetch_bytes = self._original  # type: ignore[assignment]


class stub_akshare:
    """with stub_akshare(raw): 期間內 `_akshare_raw_frame` 回傳固定表 / 例外。"""

    def __init__(self, raw):
        self.raw = raw
        self._original = None
        self.calls = 0

    def __call__(self, fund: str):
        self.calls += 1
        if isinstance(self.raw, BaseException):
            raise self.raw
        return self.raw

    def __enter__(self):
        self._original = fetch._akshare_raw_frame
        fetch._akshare_raw_frame = self  # type: ignore[assignment]
        return self

    def __exit__(self, *exc_info) -> None:
        fetch._akshare_raw_frame = self._original  # type: ignore[assignment]


def expect_fetch_error(fn, needles: list[str], msg: str) -> str:
    """期望 `fn()` 丟 `FetchError`，且訊息含所有 needles；回傳訊息（失敗回空字串）。"""
    try:
        fn()
    except fetch.FetchError as exc:
        text = str(exc)
    except BaseException as exc:  # noqa: BLE001 - 測試要抓出「丟錯型別」
        check(False, f"{msg}：應丟 FetchError，實際 {type(exc).__name__}: {exc}")
        return ""
    else:
        check(False, f"{msg}：應丟 FetchError，但正常回傳")
        return ""
    for needle in needles:
        check(needle in text, f"{msg}：訊息應含「{needle}」，實際 {text!r}")
    return text


def make_tmp_dir() -> Path:
    """在 `data/.tmp/` 下開一個自己的暫存目錄。"""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = TMP_ROOT / f"fetch_{os.urandom(6).hex()}"
    path.mkdir()
    return path


def remove_tmp_dir(path: Path) -> None:
    """只刪自己建的 `data/.tmp/fetch_*`：逐檔 unlink、逐層 rmdir。"""
    assert path.parent == TMP_ROOT, f"拒絕刪除 data/.tmp 以外的路徑：{path}"
    assert path.name.startswith("fetch_"), f"拒絕刪除非測試暫存目錄：{path}"
    children = sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True)
    for child in children:
        if child.is_dir():
            child.rmdir()
        else:
            child.unlink()
    path.rmdir()


# 快取：整個測試過程都把 `fetch.CACHE_DIR` 指到 data/.tmp 底下的空目錄，
# 絕不讀寫專案真正的 data/.cache（那裡的內容會隨手動抓取變動）。
_CACHE_ROOT: Path = TMP_ROOT / "fetch_cache"
_CACHE_SEQ = 0


def reset_cache() -> Path:
    """把快取指到一個全新的空目錄（等於「這次測試沒有任何快取」）。"""
    global _CACHE_SEQ
    _CACHE_SEQ += 1
    fetch.CACHE_DIR = _CACHE_ROOT / f"c{_CACHE_SEQ}"
    return fetch.CACHE_DIR


def _run(case, *args) -> None:
    """跑一個測試案例；每個案例都從乾淨的空快取開始。"""
    reset_cache()
    case(*args)


# ---------------------------------------------------------------- 1. 正常解析
def test_parse_basic() -> None:
    stub = HTTPStub(make_js(SERIES))
    with stub_http(stub):
        name, pairs = fetch.parse_cumulative_js(stub.text, "000369")
        nav = fetch.fetch_cumulative_nav("000369")

    check_eq(name, "測試累計基金", "fS_name 應被抓成基金名稱")
    check_eq(len(pairs), len(SERIES), "parse_cumulative_js 應抓到 5 筆累計淨值")
    check_eq(pairs[0][0].isoformat(), "2024-01-01", "timestamp 應以 UTC+8 切日")
    check_eq(pairs[1][1], 1.0234, "解析出的值應是 Data_ACWorthTrend 的值")

    check_eq(list(nav.columns), ["NAV"], "fetch_cumulative_nav 應只有 NAV 欄")
    check_eq(str(nav.index.name), "Date", "index 名稱應是 Date")
    check_eq(len(nav), 5, "fetch_cumulative_nav 應回 5 列")
    check_eq(nav["NAV"].iloc[-1], 1.07, "最後一筆 NAV 應是 1.07")
    check(nav.index.is_monotonic_increasing, "index 應按日期升序")
    check_eq(
        nav.attrs.get(fetch.SOURCE_USED_KEY), fetch.SOURCE_JS,
        "js 成功時 attrs source_used 應是 eastmoney",
    )
    check_eq(len(stub.calls), 1, "fetch_cumulative_nav 應只發一次 HTTP")
    check(
        "/pingzhongdata/000369.js" in stub.calls[0][0],
        "應打東財 pingzhongdata JS 端點",
    )
    check_eq(
        fetch.HEADERS["Referer"], "https://fund.eastmoney.com/",
        "headers 應帶東財 Referer",
    )
    check("Chrome" in fetch.HEADERS["User-Agent"], "headers 應帶 Chrome UA")
    print("[1] 正常解析（累計淨值、UTC+8 切日、attrs）")


def test_only_accumulated_series() -> None:
    """檔案裡同時有單位淨值；抓的必須是 Data_ACWorthTrend（1.0 起），不是 0.5。"""
    js = make_js(SERIES)
    stub = HTTPStub(js)
    with stub_http(stub):
        nav = fetch.fetch_cumulative_nav("000369")
    check_eq(nav["NAV"].iloc[0], 1.0, "應抓累計淨值 1.0，不是單位淨值 0.5")
    check(nav["NAV"].iloc[0] != 0.5, "不可抓到 Data_netWorthTrend 的 0.5")
    print("[2] 只解析 Data_ACWorthTrend，不會誤抓單位淨值")


# ---------------------------------------------------------------- 2. 範圍裁切
def test_range_clip() -> None:
    stub = HTTPStub(make_js(SERIES))
    with stub_http(stub):
        frame = fetch.fetch_range("000369", "2024-01-02", "2024-01-04")
    check_eq(list(frame.columns), list(fetch.COLUMNS), "欄序應是 Date,NAV,DailyReturn")
    check_eq(len(frame), 3, "邊界含當日：01-02..01-04 應是 3 筆")
    check_eq(frame["Date"].iloc[0], "2024-01-02", "起日邊界應含當日")
    check_eq(frame["Date"].iloc[-1], "2024-01-04", "迄日邊界應含當日")
    check(isinstance(frame["Date"].iloc[0], str), "Date 應是 YYYY-MM-DD 字串（可直接寫檔）")
    check_eq(
        frame.attrs.get(fetch.SOURCE_USED_KEY), fetch.SOURCE_JS,
        "fetch_range 應保留 source_used",
    )

    with stub_http(HTTPStub(make_js(SERIES))):
        full = fetch.fetch_range("000369", "2023-01-01", "2026-12-31")
    check_eq(len(full), 5, "範圍外放到很大的窗口應抓到全部 5 筆")
    print("[3] 範圍裁切（含兩端邊界日）")


def test_daily_return() -> None:
    with stub_http(HTTPStub(make_js(SERIES))):
        frame = fetch.fetch_range("000369", "2024-01-01", "2024-01-05")
    check_eq(frame["DailyReturn"].iloc[0], "", "第一列 DailyReturn 應是空字串")
    check_eq(frame["DailyReturn"].iloc[1], 2.34, "1.0→1.0234 應是 +2.34%")
    expected_neg = round((1.0201 / 1.0234 - 1.0) * 100.0, 4)
    check_eq(frame["DailyReturn"].iloc[2], expected_neg, "負報酬應四捨五入到 4 位")
    expected_last = round((1.07 / 1.05 - 1.0) * 100.0, 4)
    check_eq(frame["DailyReturn"].iloc[-1], expected_last, "最後一列報酬應正確")
    check_eq(len(str(frame["DailyReturn"].iloc[2]).split(".")[-1]), 4,
             "DailyReturn 應保留到 4 位小數")
    print("[4] DailyReturn = NAV.pct_change()*100（4 位、首列空字串）")


def test_same_day_dedupe() -> None:
    rows = [
        ("2024-01-02", 1.0),
        ("2024-01-02", 1.05),  # 同日補值列：取最後一筆
        ("2024-01-03", 1.06),
    ]
    with stub_http(HTTPStub(make_js(rows))):
        nav = fetch.fetch_cumulative_nav("000369")
    check_eq(len(nav), 2, "同日重複應去重成 2 筆")
    check_eq(nav["NAV"].iloc[0], 1.05, "同日重複應取最後一筆（1.05）")
    check(nav.index.is_unique, "去重後 index 應唯一")
    print("[5] 同日重複取最後一筆")


# ---------------------------------------------------------------- 3. FetchError
def test_error_parse_missing() -> None:
    js = 'var fS_name = "沒有累計淨值";\nvar Data_netWorthTrend = [{"x":1,"y":0.5}];\n'
    with stub_http(HTTPStub(js)):
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="js"),
            ["000369", "Data_ACWorthTrend"],
            "解析不到 Data_ACWorthTrend",
        )
    print("[6] 解析不到 Data_ACWorthTrend → FetchError")


def test_error_empty_array() -> None:
    js = 'var fS_name = "空陣列";\nvar Data_ACWorthTrend = [];\n'
    with stub_http(HTTPStub(js)):
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="js"),
            ["000369", "空陣列"],
            "Data_ACWorthTrend 空陣列",
        )
    print("[7] 空陣列 → FetchError")


def test_range_empty_window() -> None:
    """區間內不足 2 筆 → 回空表（不丟例外），並用 attrs 交代實際區間。"""
    stub = HTTPStub(make_js(SERIES))
    with stub_http(stub):
        empty = fetch.fetch_range("000369", "2024-02-01", "2024-02-10", source="js")
    check_eq(len(empty), 0, "範圍內 0 筆應回空表（不是丟 FetchError）")
    check_eq(list(empty.columns), list(fetch.COLUMNS), "空表仍要有 3 欄")
    check_eq(empty.attrs.get(fetch.ATTR_CLIP_COUNT), 0, "clip_count 應是 0")
    check_eq(
        empty.attrs.get(fetch.ATTR_AVAILABLE), (date(2024, 1, 1), date(2024, 1, 5)),
        "attrs 應交代該檔實際區間",
    )
    check_eq(empty.attrs.get(fetch.ATTR_WRITTEN), None, "空交集沒有實際寫入區間")
    check_eq(
        empty.attrs.get(fetch.ATTR_REQUESTED), (date(2024, 2, 1), date(2024, 2, 10)),
        "attrs 應留下請求區間",
    )
    check_eq(len(stub.calls), 1, "取全歷史只該發一次 HTTP")

    # 只有 1 筆（含邊界日：01-05 是該檔最後一天）也回空表
    with stub_http(HTTPStub(make_js(SERIES))):
        one = fetch.fetch_range("000369", "2024-01-05", "2024-02-10", source="js")
    check_eq(len(one), 0, "範圍內只有 1 筆也回空表")
    check_eq(one.attrs.get(fetch.ATTR_CLIP_COUNT), 1, "clip_count 應是 1")
    print("[8] 範圍內不足 2 筆 → 空表 + attrs（不丟例外）")


def test_error_http_404() -> None:
    url = fetch.EASTMONEY_JS_URL.format(code="000369")
    error = urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    stub = HTTPStub(error=error)
    with stub_http(stub):
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="js"),
            ["000369", "404"],
            "HTTP 404",
        )
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("016452", source="js"),
            ["016452", "404"],
            "HTTP 404（另一個代碼）",
        )
    print("[9] HTTP 404 → FetchError（訊息含代碼）")


def test_error_network() -> None:
    stub = HTTPStub(error=urllib.error.URLError("名稱解析失敗"))
    with stub_http(stub):
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="js"),
            ["000369", "連線失敗"],
            "連線失敗",
        )
    print("[10] 連線失敗 → FetchError")


def test_error_bad_arguments() -> None:
    expect_fetch_error(
        lambda: fetch.fetch_cumulative_nav("  "), ["空"], "空代碼"
    )
    expect_fetch_error(
        lambda: fetch.fetch_cumulative_nav("000369", source="xx"),
        ["000369", "未知的來源"],
        "未知來源",
    )
    with stub_http(HTTPStub(make_js(SERIES))):
        expect_fetch_error(
            lambda: fetch.fetch_range("000369", "2024-02-01", "2024-01-01"),
            ["000369", "晚於"],
            "start > end",
        )
        expect_fetch_error(
            lambda: fetch.fetch_range("000369", "2024-02-31", "2024-03-05"),
            ["開始日期", "格式錯誤"],
            "日期格式錯",
        )
    print("[11] 參數錯誤（空代碼 / 未知來源 / start>end / 日期格式）都丟 FetchError")


# ---------------------------------------------------------------- 4. 來源切換
def _ak_ok_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "净值日期": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "累计净值": [1.0, 1.01, 1.02],
        }
    )


def test_source_ak() -> None:
    with stub_akshare(_ak_ok_frame()):
        frame = fetch.fetch_cumulative_nav("000369", source="ak")
    check_eq(len(frame), 3, "akshare 來源應回 3 筆")
    check_eq(frame["NAV"].iloc[-1], 1.02, "akshare 應取「累计净值」欄")
    check_eq(
        frame.attrs.get(fetch.SOURCE_USED_KEY), fetch.SOURCE_AK,
        "source=ak 時 attrs 應標 akshare",
    )

    bad = pd.DataFrame(
        {
            "净值日期": ["2024-01-01", "2024-01-02"],
            "单位净值": [1.0, 1.01],  # 欄名不符：是單位淨值
        }
    )
    with stub_akshare(bad):
        text = expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="ak"),
            ["000369", "累计净值", "單位淨值"],
            "akshare 欄名不符",
        )
    check("1.01" not in text, "錯誤訊息不該把單位淨值當結果回傳")
    print("[12] source=ak 用「累计净值」；欄名不符明確報錯（不退單位淨值）")


def test_source_auto_fallback() -> None:
    ak = stub_akshare(_ak_ok_frame())
    js_calls = HTTPStub(error=urllib.error.URLError("被擋"))
    with stub_http(js_calls), ak:
        frame = fetch.fetch_cumulative_nav("000369", source="auto")
    check_eq(len(js_calls.calls), 1, "auto 應先試東財（1 次）")
    check_eq(ak.calls, 1, "東財失敗後應改打 akshare")
    check_eq(
        frame.attrs.get(fetch.SOURCE_USED_KEY), fetch.SOURCE_AK,
        "auto 落到 akshare 時 attrs 應標 akshare（呼叫端才知道來源）",
    )

    # source="js" 失敗時不准偷偷用 akshare
    ak2 = stub_akshare(_ak_ok_frame())
    with stub_http(HTTPStub(error=urllib.error.URLError("被擋"))), ak2:
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="js"),
            ["000369"],
            "source=js 失敗",
        )
    check_eq(ak2.calls, 0, "source=js 不該呼叫 akshare")

    # 兩邊都失敗：訊息要同時交代兩個來源
    with stub_http(HTTPStub(error=urllib.error.URLError("被擋"))), stub_akshare(
        fetch.FetchError("akshare 也掛了")
    ):
        expect_fetch_error(
            lambda: fetch.fetch_cumulative_nav("000369", source="auto"),
            ["000369", "東財", "akshare"],
            "auto 兩邊都失敗",
        )
    print("[13] auto 先 js 再 ak 並標 source_used；js 模式不偷偷 fallback")


# ---------------------------------------------------------------- 5. 寫檔 / 讀回
def test_write_csv(tmp: Path) -> None:
    code = "000369"
    with stub_http(HTTPStub(make_js(MONO_SERIES))):
        frame = fetch.fetch_range(code, "2024-01-01", "2024-01-05")
    path = fetch.write_nav_csv(frame, tmp / f"{code}.csv")

    raw_bytes = path.read_bytes()
    check(raw_bytes.startswith(b"\xef\xbb\xbf"), "寫出的檔應是 utf-8-sig（有 BOM）")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    check_eq(lines[0], "Date,NAV,DailyReturn", "欄序應是 Date,NAV,DailyReturn")
    check_eq(len(lines), 6, "5 筆資料 + 1 行表頭")
    check_eq(lines[1].split(",")[2], "", "第一列 DailyReturn 應是空欄位")
    check_eq(len(lines[2].split(",")), 3, "每列應有 3 欄")

    loaded = dataio.load_raw(code, raw_dir=tmp)
    check_eq(len(loaded), 5, "load_raw 應讀回 5 筆")
    check_eq(list(loaded.columns), ["nav", "ret", "log_nav"], "load_raw 欄位應是 nav/ret/log_nav")
    check_eq(loaded["nav"].iloc[0], 1.0, "讀回的 NAV 首筆應是 1.0")
    check(bool((loaded["nav"].diff().dropna() >= 0).all()), "累計淨值應單調遞增")
    check_eq(loaded.index[0].date().isoformat(), "2024-01-01", "讀回的日期應正確")

    # 檔已存在時 CLI 走「略過」；這裡只驗 write_nav_csv 可重複覆寫同一個檔
    fetch.write_nav_csv(frame, path)
    check_eq(path.read_text(encoding="utf-8-sig").count("\n"), 6,
             "覆寫同一個檔應只留一份 6 列內容")

    expect_fetch_error(
        lambda: fetch.write_nav_csv(pd.DataFrame({"Date": ["2024-01-01"], "NAV": [1.0]}), tmp / "x.csv"),
        ["缺少欄位", "DailyReturn"],
        "write_nav_csv 缺欄位",
    )
    print("[14] write_nav_csv（utf-8-sig / 欄序 / load_raw 讀回 / 單調遞增）")


def test_existing_raw_window(tmp: Path) -> None:
    code = "016452"
    frame = pd.DataFrame(
        {
            "Date": ["2024-04-01", "2024-04-02", "2024-04-03"],
            "NAV": [1.0, 1.01, 1.02],
            "DailyReturn": ["", 1.0, 0.9901],
        }
    )
    fetch.write_nav_csv(frame, tmp / f"{code}.csv")
    window = fetch.existing_raw_window(code, raw_dir=tmp)
    check(window is not None, "existing_raw_window 應讀到既有檔")
    if window is not None:
        check_eq(window[0].isoformat(), "2024-04-01", "--match-existing-window 起日")
        check_eq(window[1].isoformat(), "2024-04-03", "--match-existing-window 迄日")
    check_eq(
        fetch.existing_raw_window("999999", raw_dir=tmp), None,
        "沒有該檔時 existing_raw_window 應回 None",
    )
    print("[15] existing_raw_window 讀得到頭尾日期（--match-existing-window 用）")


# ----------------------------------------------------- 6. 全歷史快取 / clip_range
def test_cached_nav_cache_hit() -> None:
    """第一次抓會發請求並寫快取；第二次讀快取，一個請求都不准發。"""
    code = "000369"
    first_stub = HTTPStub(make_js(SERIES))
    with stub_http(first_stub):
        first = fetch.cached_nav(code, source="js")
    check_eq(len(first_stub.calls), 1, "第一次 cached_nav 應發一次 HTTP")
    check_eq(len(first.frame), 5, "cached_nav 應回全歷史 5 筆")
    check(first.from_cache is False, "第一次抓不該標成 from_cache")
    check_eq(first.source, fetch.SOURCE_JS, "source 應是 eastmoney")
    check_eq(first.first.isoformat(), "2024-01-01", "first 應是首日")
    check_eq(first.last.isoformat(), "2024-01-05", "last 應是末日")
    csv_path, meta_path = fetch._cache_paths(code)
    check(csv_path.exists(), "快取 CSV 應寫出來")
    check(meta_path.exists(), "快取 meta.json 應寫出來")

    # 第二次：快取命中；stub 一被呼叫就丟錯，用來證明真的沒發請求
    boom = HTTPStub(error=AssertionError("讀快取不該發網路請求"))
    with stub_http(boom):
        again = fetch.cached_nav(code, source="js")
    check_eq(len(boom.calls), 0, "快取命中時不該發任何網路請求")
    check(again.from_cache is True, "命中快取時 from_cache 應是 True")
    check_eq(len(again.frame), 5, "讀快取應回同樣 5 筆")
    check_eq(again.first.isoformat(), "2024-01-01", "讀快取的 first 應一致")
    check_eq(again.last.isoformat(), "2024-01-05", "讀快取的 last 應一致")
    check_eq(again.source, fetch.SOURCE_JS, "讀快取的 source 應取自 meta.json")
    check_eq(again.frame["NAV"].iloc[-1], 1.07, "讀快取的 NAV 應一致")
    print("[17] cached_nav：首次抓取寫快取，第二次讀快取不發任何請求")


def test_cache_refresh() -> None:
    """refresh=True 無視快取重抓，並把快取覆寫成新資料。"""
    code = "016452"
    with stub_http(HTTPStub(make_js(SERIES))):
        before = fetch.cached_nav(code, source="js")
    newer = [("2024-01-10", 2.0), ("2024-01-11", 2.2)]
    stub = HTTPStub(make_js(newer))
    with stub_http(stub):
        after = fetch.cached_nav(code, source="js", refresh=True)
    check_eq(len(stub.calls), 1, "refresh=True 應重抓（發一次 HTTP）")
    check(after.from_cache is False, "refresh=True 的結果不該標成 from_cache")
    check_eq(len(after.frame), 2, "refresh 後應拿到新資料（2 筆）")
    check_eq(after.last.isoformat(), "2024-01-11", "refresh 後 last 應更新")

    # 重抓完快取也要更新：再讀一次應該是新資料，而且不發請求
    with stub_http(HTTPStub(error=AssertionError("不該再抓"))):
        cached = fetch.cached_nav(code, source="js")
    check_eq(len(cached.frame), 2, "refresh 後快取應被覆寫成新資料")
    check_eq(before.last.isoformat(), "2024-01-05", "對照組：原本的快取是舊區間")
    print("[18] cached_nav(refresh=True)：重抓並覆寫快取")


def test_cache_fields() -> None:
    """FetchResult 的欄位型別與 frozen 性質。"""
    code = "110022"
    with stub_http(HTTPStub(make_js(MONO_SERIES))):
        result = fetch.cached_nav(code, source="js")
    check(isinstance(result, fetch.FetchResult), "cached_nav 應回 FetchResult")
    check_eq(result.fund, code, "FetchResult.fund 應是代碼")
    check(isinstance(result.first, date), "first 應是 datetime.date")
    check(isinstance(result.last, date), "last 應是 datetime.date")
    check_eq(result.first.isoformat(), "2024-01-01", "first 應是 2024-01-01")
    check_eq(result.last.isoformat(), "2024-01-05", "last 應是 2024-01-05")
    check_eq(list(result.frame.columns), ["NAV"], "frame 應只有 NAV 欄")
    check_eq(str(result.frame.index.name), "Date", "frame 的 index 應叫 Date")
    try:
        result.fund = "x"  # type: ignore[misc]
    except Exception as exc:  # noqa: BLE001 - dataclasses.FrozenInstanceError
        check_eq(type(exc).__name__, "FrozenInstanceError", "FetchResult 應是 frozen")
    else:
        check(False, "FetchResult 應是 frozen dataclass（不該改得動）")
    print("[19] FetchResult 欄位（fund/frame/source/first/last/from_cache、frozen）")


def test_clip_range() -> None:
    """clip_range：交集、單邊夾、空交集、只有 1 筆、3 欄表。"""
    with stub_http(HTTPStub(make_js(SERIES))):
        full = fetch.cached_nav("000369", source="js").frame

    mid = fetch.clip_range(full, "2024-01-02", "2024-01-04")
    check_eq(len(mid), 3, "clip_range 應取到交集 3 筆")
    check_eq(mid.index[0].date().isoformat(), "2024-01-02", "clip 起點應含當日")
    check_eq(mid.index[-1].date().isoformat(), "2024-01-04", "clip 終點應含當日")
    check_eq(list(mid.columns), ["NAV"], "clip_range 應保留原欄位")

    check_eq(len(fetch.clip_range(full, None, "2024-01-02")), 2, "只給 end 應從頭夾")
    check_eq(len(fetch.clip_range(full, "2024-01-04", None)), 2, "只給 start 應夾到尾")
    check_eq(len(fetch.clip_range(full, "2020-01-01", "2030-12-31")), 5,
             "區間比資料大時應回全部")
    check_eq(len(fetch.clip_range(full, None, None)), 5, "start/end 都 None 應回全歷史")

    empty = fetch.clip_range(full, "2025-01-01", "2025-12-31")
    check_eq(len(empty), 0, "完全沒交集應回空表")
    check_eq(list(empty.columns), ["NAV"], "空交集仍要保留欄位")
    one = fetch.clip_range(full, "2024-01-05", "2024-01-16")
    check_eq(len(one), 0, "只有 1 筆時應回空表（不是 1 筆）")
    check_eq(one.attrs.get(fetch.ATTR_CLIP_COUNT), 1, "1 筆時 clip_count 應是 1")

    check_eq(fetch.available_range(empty), None, "空表的 available_range 應是 None")
    check_eq(fetch.available_range(full), (date(2024, 1, 1), date(2024, 1, 5)),
             "available_range 應回 (首日, 末日)")

    # 3 欄表也能夾（fetch_range 的回傳值）
    rows = fetch.fetch_range("000369", None, None, source="js")
    rows_clip = fetch.clip_range(rows, "2024-01-03", "2024-01-04")
    check_eq(list(rows_clip.columns), list(fetch.COLUMNS), "3 欄表夾完仍要 3 欄")
    check_eq(len(rows_clip), 2, "3 欄表應夾到 2 筆")
    check_eq(rows_clip["Date"].iloc[0], "2024-01-03", "3 欄表夾完 Date 應仍是字串")
    print("[20] clip_range（交集 / 單邊夾 / 空交集 / 1 筆 / 3 欄表）")


def test_cache_roundtrip() -> None:
    """快取 CSV 走同一份 3 欄契約；壞掉的快取視同沒有、重抓。"""
    code = "000961"
    with stub_http(HTTPStub(make_js(MONO_SERIES))):
        result = fetch.cached_nav(code, source="js")
    csv_path, meta_path = fetch._cache_paths(code)
    lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
    check_eq(lines[0], "Date,NAV,DailyReturn", "快取 CSV 表頭應是 3 欄契約")
    check_eq(lines[1].split(",")[2], "", "快取 CSV 第一列 DailyReturn 應是空欄位")
    check_eq(len(lines), len(MONO_SERIES) + 1, "快取 CSV 應有 5 筆 + 表頭")
    check(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"), "快取 CSV 應是 utf-8-sig")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("source", "fetched_at", "first", "last"):
        check(key in meta, f"meta.json 應有 {key}")
    check_eq(meta["first"], "2024-01-01", "meta.first 應是首日")
    check_eq(meta["last"], "2024-01-05", "meta.last 應是末日")

    with stub_http(HTTPStub(error=AssertionError("不該再抓"))):
        again = fetch.cached_nav(code, source="js")
    check_eq(len(again.frame), 5, "快取讀回應有 5 筆")
    check(
        (again.frame["NAV"].to_numpy() == result.frame["NAV"].to_numpy()).all(),
        "快取來回的 NAV 應完全一致",
    )

    # 壞掉的快取（不是 CSV）→ 當作沒有，重抓
    csv_path.write_text("這不是 CSV\n", encoding="utf-8")
    stub = HTTPStub(make_js(SERIES))
    with stub_http(stub):
        fixed = fetch.cached_nav(code, source="js")
    check_eq(len(stub.calls), 1, "快取讀不出來時應重抓")
    check_eq(len(fixed.frame), 5, "重抓後應回 5 筆")
    check_eq(fixed.last.isoformat(), "2024-01-05", "重抓後 last 應正確")
    print("[21] 快取 CSV 來回一致（3 欄契約 / meta / 壞檔重抓）")


# ------------------------------------------------------------- 7. CLI 路徑
class _DataioShim:
    """把 CLI 的 data 目錄指到暫存目錄（絕不寫真的 data/non_labelled）。

    新命名是 `<code>_<YYYYMMDD>_<YYYYMMDD>.csv`（一檔多窗口），所以 shim 只需要
    目錄與檔名函式；`raw_filename` / `as_day` 直接借真的 dataio 實作。
    """

    NAV_SUFFIX = dataio.NAV_SUFFIX
    raw_filename = staticmethod(dataio.raw_filename)
    as_day = staticmethod(dataio.as_day)

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def load_config(self) -> dict:
        return {}

    def get_raw_dir(self, cfg=None) -> Path:
        return self.raw_dir

    def find_entry(self, fund, start=None, end=None, cfg=None, **_kw):
        """只在本目錄找該檔的窗口（回 None＝沒有，與真的 dataio 契約一致）。"""
        return None

    def raw_csv_path(self, fund: str, raw_dir=None, cfg=None) -> Path:
        d = self.raw_dir if raw_dir is None else Path(raw_dir)
        plain = d / f"{fund}.csv"
        return plain if plain.exists() else d / f"{fund}{self.NAV_SUFFIX}.csv"


def window_name(code: str, first: str, last: str) -> str:
    """測資期望的檔名：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`。"""
    return f"{code}_{first.replace('-', '')}_{last.replace('-', '')}.csv"


def _load_cli_module():
    """把 `scripts/fetch_nav.py` 當模組載入（不會執行 `__main__`）。"""
    import importlib.util

    path = REPO_ROOT / "scripts" / "fetch_nav.py"
    spec = importlib.util.spec_from_file_location("fetch_nav_cli_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_full_path(tmp: Path) -> None:
    """`--full` 寫全歷史到 `<code>_<首日>_<末日>.csv`，且不受 --start/--end 影響。"""
    code = "018147"
    raw_dir = tmp / "raw_full"
    module = _load_cli_module()
    original = module.dataio
    module.dataio = _DataioShim(raw_dir)
    try:
        stub = HTTPStub(make_js(MONO_SERIES))
        with stub_http(stub):
            rc = module.main(
                [code, "--full", "--source", "js",
                 "--start", "2020-01-01", "--end", "2020-06-30"]
            )
        check_eq(rc, 0, "--full 應 exit 0")
        check_eq(len(stub.calls), 1, "--full 應發一次 HTTP")
        target = raw_dir / window_name(code, "2024-01-01", "2024-01-05")
        check(target.exists(), "--full 應寫到 <code>_<首日>_<末日>.csv（忽略 --start/--end）")
        lines = target.read_text(encoding="utf-8-sig").splitlines()
        check_eq(lines[0], "Date,NAV,DailyReturn", "--full 檔頭應是 3 欄契約")
        check_eq(len(lines), len(MONO_SERIES) + 1, "--full 應寫入全歷史 5 筆")
        check(not (raw_dir / f"{code}.csv").exists(), "--full 不該寫舊命名 <code>.csv")
        check(
            not (raw_dir / f"{code}{dataio.NAV_SUFFIX}.csv").exists(),
            "--full 不該寫舊命名 <code>_daily_nav.csv",
        )

        # 已存在又沒 --force → 略過不覆寫（新命名要靠抓回來的區間才知道檔名，
        # 所以略過的判斷發生在抓取之後；這裡驗證「不覆寫」而不是「不發請求」）
        before = target.read_bytes()
        with stub_http(HTTPStub(make_js(MONO_SERIES))):
            rc2 = module.main([code, "--full", "--source", "js"])
        check_eq(rc2, 0, "已存在而略過也應 exit 0")
        check_eq(target.read_bytes(), before, "已存在而沒 --force 時不該覆寫同窗口檔")
        check_eq(
            len([p for p in raw_dir.iterdir() if p.suffix == ".csv"]),
            1,
            "略過時不該多出第二個窗口檔",
        )
    finally:
        module.dataio = original
    print("[22] CLI --full：寫 <code>_<首日>_<末日>.csv（全歷史）、略過語意")


def test_cli_empty_range_exit3(tmp: Path) -> None:
    """請求區間沒資料 → exit 3、不寫檔；有交集 → exit 0 並寫該窗口的檔。"""
    code = "018147"
    raw_dir = tmp / "raw_range"
    module = _load_cli_module()
    original = module.dataio
    module.dataio = _DataioShim(raw_dir)
    try:
        with stub_http(HTTPStub(make_js(MONO_SERIES))):
            rc = module.main(
                [code, "--start", "2020-01-01", "--end", "2022-02-04", "--source", "js"]
            )
        check_eq(rc, 3, "請求區間完全沒資料時應 exit 3")
        check(
            not any(raw_dir.glob("*.csv")) if raw_dir.exists() else True,
            "空交集不該寫任何 csv",
        )

        with stub_http(HTTPStub(make_js(MONO_SERIES))):
            rc2 = module.main(
                [code, "--start", "2024-01-02", "--end", "2024-01-04", "--source", "js"]
            )
        check_eq(rc2, 0, "有交集時應 exit 0")
        # 檔名用「實際寫入區間」：請求 01-02..01-04 就是交集本身
        target = raw_dir / window_name(code, "2024-01-02", "2024-01-04")
        check(target.exists(), f"有交集時應寫 {target.name}（實際寫入區間命名）")
        check_eq(len(target.read_text(encoding="utf-8-sig").splitlines()), 4,
                 "01-02..01-04 應寫入 3 筆 + 表頭")
    finally:
        module.dataio = original
    print("[23] CLI 空交集 exit 3 且不寫檔；有交集 exit 0")


# ------------------------------------------------------- 8. 可選的網路葉端點
def test_network_optional() -> None:
    enabled = bool(os.environ.get("TRENDSEG_NET")) or "--net" in sys.argv
    if not enabled:
        print("SKIP 網路葉端點測試（設 TRENDSEG_NET=1 或加 --net 才跑）")
        return
    frame = fetch.fetch_cumulative_nav("000369", source="js", timeout=20.0)
    check(len(frame) > 100, f"真實抓取應有上百筆（實際 {len(frame)}）")
    check_eq(
        frame.attrs.get(fetch.SOURCE_USED_KEY), fetch.SOURCE_JS,
        "網路測試應走東財來源",
    )
    print("[16] 網路葉端點（TRENDSEG_NET）")


def main() -> int:
    global _CACHE_ROOT
    tmp = make_tmp_dir()
    # 快取一律寫在本次的 data/.tmp/fetch_*/cache 底下（結束時一起刪掉）
    _CACHE_ROOT = tmp / "cache"
    try:
        _run(test_parse_basic)
        _run(test_only_accumulated_series)
        _run(test_range_clip)
        _run(test_daily_return)
        _run(test_same_day_dedupe)
        _run(test_error_parse_missing)
        _run(test_error_empty_array)
        _run(test_range_empty_window)
        _run(test_error_http_404)
        _run(test_error_network)
        _run(test_error_bad_arguments)
        _run(test_source_ak)
        _run(test_source_auto_fallback)
        _run(test_write_csv, tmp)
        _run(test_existing_raw_window, tmp)
        _run(test_cached_nav_cache_hit)
        _run(test_cache_refresh)
        _run(test_cache_fields)
        _run(test_clip_range)
        _run(test_cache_roundtrip)
        _run(test_cli_full_path, tmp)
        _run(test_cli_empty_range_exit3, tmp)
    finally:
        remove_tmp_dir(tmp)
    test_network_optional()

    if FAILED:
        print(f"FAILED {FAILED}/{CHECKS}")
        return 1
    print(f"ALL PASS {CHECKS}/{CHECKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
