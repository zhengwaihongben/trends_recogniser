"""`tools/predict_logic.py` 的純邏輯測試（不用 pytest、不開視窗）。

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_predict_logic.py

涵蓋日期解析、CSV 欄名寬鬆度、DataFrame 契約、假 Stage 2 模型的推論／解碼、
boundary_weight 覆寫、模型檔錯誤訊息與表格列，以及「本機不足時即時抓取」
（全部注入假的 fetch／本機窗口，不連網）。最後印 `ALL PASS: n checks`
或 `FAILED` 並以 exit code 表示成敗。
"""

from __future__ import annotations

import copy
import sys
import tempfile
import threading
import traceback
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import predict_logic as L
from trendseg import fetch as trend_fetch
from trendseg import model as trend_model
from trendseg.dataio import load_config

TOTAL = 0
FAILED: list[str] = []


def check(name: str):
    """收集所有案例的成敗，單一案例失敗不中斷其他檢查。"""

    def deco(fn):
        global TOTAL
        TOTAL += 1
        try:
            fn()
        except BaseException:  # noqa: BLE001 - 測試就是要抓全部
            FAILED.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            print(f"[ok]   {name}")
        return fn

    return deco


def raises(exc_type, fn, contains: str | None = None):
    try:
        fn()
    except exc_type as exc:  # noqa: BLE001
        if contains is not None:
            assert contains in str(exc), f"錯誤訊息缺少 {contains!r}：{exc}"
        return exc
    except BaseException as exc:  # noqa: BLE001
        raise AssertionError(
            f"預期 {exc_type.__name__}，實際 {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"預期 {exc_type.__name__}，但沒有丟錯")


def make_df(n: int = 120, seed: int = 7) -> pd.DataFrame:
    """120 個交易日的合成淨值，欄位符合推論契約。"""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-02", periods=n, name="date")
    nav = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n)))
    raw = pd.DataFrame({"date": index, "nav": nav})
    return L.normalize_nav_dataframe(raw)


def make_cfg() -> dict:
    """小視窗、小 stride，讓假模型測試快速且有多個切片。"""
    cfg = copy.deepcopy(load_config())
    cfg.setdefault("training", {})["window"] = 40
    cfg["training"]["stride"] = 10
    cfg.setdefault("decode", {})["boundary_weight"] = 0.15
    return cfg


def fake_stage2(in_features: int = 8, hidden: int = 8):
    return trend_model.init_params(np.random.default_rng(3), in_features, hidden)


def fake_result():
    cfg = make_cfg()
    frame = make_df()
    params = fake_stage2()
    result = L.predict_with_model(
        frame, L.ENGINE_STAGE2, params, cfg, model_name="fake.npz"
    )
    return cfg, frame, params, result


def gold_for(index: pd.DatetimeIndex) -> pd.DataFrame:
    """三段 canonical 金標，足以驗證方向一致率有值且不是 NaN。"""
    a = len(index) // 3
    b = 2 * len(index) // 3
    return pd.DataFrame(
        [
            ["T", index[0].date(), index[a - 1].date(), "up", "main", "human", ""],
            ["T", index[a].date(), index[b - 1].date(), "down", "main", "human", ""],
            ["T", index[b].date(), index[-1].date(), "range", "main", "human", ""],
        ],
        columns=["fund", "start_date", "end_date", "label", "scale", "source", "note"],
    )


# --------------------------------------------------------------------------- #
# 日期
# --------------------------------------------------------------------------- #
@check("parse_date：YYYY-MM-DD")
def _():
    assert L.parse_date("2020-01-02") == pd.Timestamp("2020-01-02")
    assert isinstance(L.parse_date("2020-01-02"), pd.Timestamp)


@check("parse_date：YYYYMMDD")
def _():
    assert L.parse_date("20200102") == pd.Timestamp("2020-01-02")


@check("parse_date：前後空白可接受、時間被正規化")
def _():
    assert L.parse_date(" 2020-01-02 ") == pd.Timestamp("2020-01-02")


@check("parse_date：非兩種格式丟 ValueError")
def _():
    raises(ValueError, lambda: L.parse_date("2020/01/02"), "YYYY-MM-DD")
    raises(ValueError, lambda: L.parse_date("2020-1-2"), "YYYY-MM-DD")


@check("parse_date：Timestamp 會正規化（GUI 請求物件）")
def _():
    value = L.parse_date(pd.Timestamp("2020-01-02 15:04:05"))
    assert value == pd.Timestamp("2020-01-02")
    assert value == value.normalize()


@check("parse_date：不存在的日期丟 ValueError")
def _():
    raises(ValueError, lambda: L.parse_date("20200230"), "日期不存在")


@check("parse_date：空白丟 ValueError")
def _():
    raises(ValueError, lambda: L.parse_date("   "), "不可空白")


@check("parse_date_range：起訖解析與先後檢查")
def _():
    lo, hi = L.parse_date_range("20200101", "2020-12-31")
    assert lo < hi
    raises(ValueError, lambda: L.parse_date_range("2021-01-01", "2020-01-01"), "起日")


# --------------------------------------------------------------------------- #
# DataFrame / CSV 契約
# --------------------------------------------------------------------------- #
@check("CSV：中文欄名（日期／淨值）")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tw.csv"
        p.write_text(
            "日期,淨值\n2024-01-02,10.0\n2024-01-03,10.2\n", encoding="utf-8-sig"
        )
        out = L.read_nav_csv(p)
    assert list(out.columns) == ["nav", "ret", "log_nav"]
    assert len(out) == 2
    assert out.index.name == "date"


@check("CSV：英文欄名、大小寫與前後空白")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "en.csv"
        p.write_text(
            " Date , NAV \n2024-01-02,10\n2024-01-03,10.5\n", encoding="utf-8"
        )
        out = L.read_nav_csv(p)
    assert len(out) == 2
    assert out["nav"].iloc[-1] == 10.5


@check("CSV：trade_date / close 別名")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "alias.csv"
        p.write_text(
            "trade_date,close\n2024-01-02,3.1\n2024-01-03,3.2\n", encoding="utf-8"
        )
        out = L.read_nav_csv(p)
    assert list(out["nav"]) == [3.1, 3.2]


@check("CSV：unit_nav / cumulative_nav 別名")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "unit.csv"
        p.write_text(
            "datetime,Unit_NAV\n2024-01-02,1.1\n2024-01-03,1.2\n", encoding="utf-8"
        )
        assert len(L.read_nav_csv(p)) == 2


@check("CSV：nav 與 daily_return 併存可接受")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ret.csv"
        p.write_text(
            "date,nav,daily_return\n2024-01-02,10,\n2024-01-03,10.2,2.0\n",
            encoding="utf-8",
        )
        out = L.read_nav_csv(p)
    assert len(out) == 2
    assert out["log_nav"].iloc[-1] == np.log(10.2)


@check("CSV：缺少淨值欄丟明確錯誤（含只給報酬率的提示）")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "noret.csv"
        p.write_text(
            "date,daily_return\n2024-01-02,\n2024-01-03,2.0\n", encoding="utf-8"
        )
        exc = raises(ValueError, lambda: L.read_nav_csv(p), "缺少淨值欄位")
        assert "報酬率" in str(exc)


@check("CSV：缺少日期欄丟明確錯誤")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nodate.csv"
        p.write_text("nav\n10\n11\n", encoding="utf-8")
        raises(ValueError, lambda: L.read_nav_csv(p), "缺少日期欄位")


@check("CSV：nav <= 0 的列被丟棄")
def _():
    df = pd.DataFrame(
        {"日期": ["2024-01-02", "2024-01-03", "2024-01-04"], "淨值": [10, 0, -1]}
    )
    out = L.normalize_nav_dataframe(df)
    assert len(out) == 1
    assert list(out["nav"]) == [10.0]


@check("CSV：全部無效淨值時丟 ValueError")
def _():
    df = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "nav": [0, np.nan]})
    raises(ValueError, lambda: L.normalize_nav_dataframe(df), "沒有可用")


@check("CSV：日期重複保留最後一筆")
def _():
    df = pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-02", "2024-01-02"],
            "nav": [1.1, 1.0, 1.05],
        }
    )
    out = L.normalize_nav_dataframe(df)
    assert len(out) == 2
    assert out.loc["2024-01-02", "nav"] == 1.05


@check("index 契約：normalized / unique / ascending / name=date")
def _():
    df = pd.DataFrame(
        {
            "date": ["2024-01-04 15:30", "2024-01-02 09:00", "2024-01-03"],
            "nav": [1.3, 1.1, 1.2],
        }
    )
    out = L.normalize_nav_dataframe(df)
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out.index.name == "date"
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert all(ts == ts.normalize() for ts in out.index)


@check("log_nav 使用 log(nav)，且 ret 是百分比")
def _():
    out = L.normalize_nav_dataframe(
        pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "nav": [100, 110]})
    )
    assert np.isclose(out["log_nav"].iloc[0], np.log(100.0))
    assert np.isclose(out["log_nav"].iloc[1], np.log(110.0))
    assert np.isclose(out["ret"].iloc[1], 10.0)


@check("normalize_nav_dataframe：已以日期為 index 也可用")
def _():
    idx = pd.bdate_range("2024-01-01", periods=3, name="date")
    out = L.normalize_nav_dataframe(pd.DataFrame({"nav": [1.0, 1.1, 1.2]}, index=idx))
    assert out.index.name == "date"
    assert "log_nav" in out


# --------------------------------------------------------------------------- #
# 模型 / 推論 / 解碼
# --------------------------------------------------------------------------- #
@check("Stage 2 假模型：window_probs 回傳 (T,3) 與 (T-1,)")
def _():
    frame = make_df()
    cfg = make_cfg()
    d, b = L.window_probs(L.ENGINE_STAGE2, fake_stage2(), frame, cfg)
    assert d.shape == (len(frame), 3)
    assert b.shape == (len(frame) - 1,)


@check("Stage 2 假模型：方向機率每列總和為 1、邊界介於 0–1")
def _():
    frame = make_df()
    d, b = L.window_probs(L.ENGINE_STAGE2, fake_stage2(), frame, make_cfg())
    assert np.allclose(d.sum(axis=1), 1.0)
    assert np.all(b >= 0.0) and np.all(b <= 1.0)


@check("decode_segments：段首尾鋪滿 index（交易日位置連續）")
def _():
    cfg = make_cfg()
    frame = make_df()
    result = L.predict_with_model(
        frame, L.ENGINE_STAGE2, fake_stage2(), cfg, model_name="fake.npz"
    )
    segments = result["segments"]
    index = frame.index
    assert len(segments) >= 1
    assert segments[0][0] == index[0]
    assert segments[-1][1] == index[-1]
    for prev, nxt in zip(segments, segments[1:]):
        prev_end = index.get_loc(prev[1])
        next_start = index.get_loc(nxt[0])
        assert next_start == prev_end + 1, "相鄰段必須在下一個交易日接續、不能有空隙"
    covered = sum(
        int(index.get_loc(end)) - int(index.get_loc(start)) + 1
        for start, end, _label in segments
    )
    assert covered == len(index)


@check("decode_segments：標籤只會是 up/down/range，相鄰標籤不同")
def _():
    _cfg, _frame, _params, result = fake_result()
    labels = [seg[2] for seg in result["segments"]]
    assert set(labels) <= set(L.LABEL_ORDER)
    assert all(a != b for a, b in zip(labels, labels[1:]))


@check("predict_with_model：摘要段數與標籤計數一致")
def _():
    _cfg, _frame, _params, result = fake_result()
    summary = result["summary"]
    assert summary["n_segments"] == len(result["segments"])
    assert sum(summary["label_counts"].values()) == summary["n_segments"]
    assert summary["n_days"] == len(_frame)
    assert summary["model_name"] == "fake.npz"
    assert summary["boundary_weight"] == 0.15


@check("boundary_weight=0.1 / 1.0：都不崩且仍鋪滿 index")
def _():
    cfg = make_cfg()
    frame = make_df()
    params = fake_stage2()
    for weight in (0.1, 1.0):
        result = L.predict_with_model(
            frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=weight
        )
        segs = result["segments"]
        assert result["boundary_weight"] == weight
        assert len(segs) >= 1
        assert segs[0][0] == frame.index[0] and segs[-1][1] == frame.index[-1]


@check("redecode：同一份機率可換 boundary_weight，且不重載模型")
def _():
    cfg, _frame, _params, result = fake_result()
    again = L.redecode(result, 1.0, cfg)
    assert again["boundary_weight"] == 1.0
    assert len(again["segments"]) >= 1
    assert again["segments"][0][0] == result["index"][0]
    assert again["segments"][-1][1] == result["index"][-1]
    assert again["model_name"] == result["model_name"]


@check("boundary_weight 驗證：超出 0–1 或非數字丟 ValueError")
def _():
    for bad in (-0.1, 1.1, "abc", float("nan")):
        raises(ValueError, lambda bad=bad: L.validate_boundary_weight(bad), "boundary_weight")


@check("default_boundary_weight：讀 config；空 cfg 回內建預設 0.0（dir_only）")
def _():
    cfg = load_config()
    expected = float(cfg["decode"]["boundary_weight"])
    assert L.default_boundary_weight(cfg) == expected
    assert expected == 0.0
    assert L.default_boundary_weight({}) == 0.0


@check("金標存在時：方向一致率是 0–1 的有限數")
def _():
    cfg = make_cfg()
    frame = make_df()
    result = L.predict_with_model(
        frame,
        L.ENGINE_STAGE2,
        fake_stage2(),
        cfg,
        gold_df=gold_for(frame.index),
    )
    rate = result["summary"]["direction_rate"]
    assert rate is not None
    assert 0.0 <= rate <= 1.0


@check("無金標時：方向一致率為 None")
def _():
    _cfg, _frame, _params, result = fake_result()
    assert result["summary"]["direction_rate"] is None


@check("segment_rows：中文標籤、交易日數合計等於 T")
def _():
    _cfg, frame, _params, result = fake_result()
    rows = L.segment_rows(result["segments"], frame.index)
    assert len(rows) == len(result["segments"])
    assert [r["no"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(r["label"] in L.LABEL_TEXT.values() for r in rows)
    assert sum(r["days"] for r in rows) == len(frame)


@check("segment_rows：日期格式 YYYY-MM-DD")
def _():
    _cfg, frame, _params, result = fake_result()
    row = L.segment_rows(result["segments"], frame.index)[0]
    assert row["start"] == f"{frame.index[0]:%Y-%m-%d}"
    assert row["end"] == row["start"] or row["end"] > row["start"]


# --------------------------------------------------------------------------- #
# 模型檔錯誤
# --------------------------------------------------------------------------- #
@check("模型路徑不存在：丟 FileNotFoundError（不是 KeyError）")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "missing.npz"
        exc = raises(FileNotFoundError, lambda: L.load_engine("stage2", p), "找不到模型檔")
        assert not isinstance(exc, KeyError)
        assert "run_stage2" in str(exc)


@check("Stage 1 模型路徑不存在：也給明確提示")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "missing.pkl"
        exc = raises(FileNotFoundError, lambda: L.load_engine("stage1", p), "找不到模型檔")
        assert "run_stage1" in str(exc)


@check("壞掉的 npz：明確的 ValueError，不是 KeyError")
def _():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.npz"
        np.savez(p, foo=np.arange(3))
        raises(ValueError, lambda: L.load_engine("stage2", p), "無法載入")


@check("未知模型種類：ValueError")
def _():
    raises(ValueError, lambda: L.load_engine("stage9", "x"), "未知的模型種類")


@check("找不到基金窗口：FileNotFoundError 內含補資料提示")
def _():
    exc = raises(
        FileNotFoundError,
        lambda: L.load_window("999999", "1900-01-01", "1900-12-31"),
        "找不到基金",
    )
    text = str(exc)
    assert "data/" in text and "fetch_nav.py" in text


@check("空 DataFrame：推論前就被擋下")
def _():
    empty = pd.DataFrame(
        {"nav": pd.Series(dtype=float)},
        index=pd.DatetimeIndex([], name="date"),
    )
    raises(
        ValueError,
        lambda: L.predict_with_model(
            empty, L.ENGINE_STAGE2, fake_stage2(), make_cfg()
        ),
        "沒有可用",
    )


# --------------------------------------------------------------------------- #
# 即時抓取（全部注入，不連網、不碰 data/）
# --------------------------------------------------------------------------- #
FETCH_FUND = "T0001"  # 不存在的假代碼：就算真的讀檔也找不到


class FakeLocalWindow:
    """假的 `dataio.load_window_nav`：模擬本機窗口（`frame=None` 代表完全沒有）。"""

    def __init__(self, frame=None):
        self.frame = frame
        self.calls = 0

    def __call__(self, fund, start=None, end=None, cfg=None):
        self.calls += 1
        if self.frame is None:
            raise FileNotFoundError(f"找不到 {fund} 的本機窗口（測試假檔）")
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        window = self.frame[(self.frame.index >= lo) & (self.frame.index <= hi)]
        if len(window) == 0:
            raise FileNotFoundError(f"找不到 {fund} 的本機窗口（測試假檔）")
        return window.copy()


class FakeFetch:
    """假的 `trendseg.fetch.fetch_range`：記錄呼叫參數，回固定表或丟指定例外。"""

    def __init__(self, frame=None, exc=None):
        self.frame = frame
        self.exc = exc
        self.calls: list[dict] = []

    def __call__(self, fund, start, end, **kwargs):
        self.calls.append(
            {
                "fund": fund,
                "start": pd.Timestamp(start),
                "end": pd.Timestamp(end),
                **kwargs,
            }
        )
        if self.exc is not None:
            raise self.exc
        return self.frame


@contextmanager
def patched_local_window(store):
    """暫時換掉 `dataio.load_window_nav`；離開後一定還原。"""
    original = L.dataio.load_window_nav
    L.dataio.load_window_nav = store
    try:
        yield store
    finally:
        L.dataio.load_window_nav = original


def fetch_frame(start, end, *, source="eastmoney", from_cache=False, available=None):
    """`fetch_range()` 的假回傳：3 欄契約 + attrs（跟真的一樣）。"""
    index = pd.bdate_range(start, end)
    nav = 100.0 + np.arange(len(index), dtype=float) * 0.1
    diffs = np.diff(nav) / nav[:-1] * 100.0
    frame = pd.DataFrame(
        {
            "Date": [f"{day:%Y-%m-%d}" for day in index],
            "NAV": np.round(nav, 4),
            "DailyReturn": [""] + [round(v, 4) for v in diffs],
        }
    )
    frame.attrs["source_used"] = source
    frame.attrs["requested_window"] = (
        pd.Timestamp(start).date(),
        pd.Timestamp(end).date(),
    )
    frame.attrs["available_window"] = available
    frame.attrs["from_cache"] = from_cache
    frame.attrs["fund_name"] = "測試基金"
    return frame


@check("即時抓取：本機資料完整就不連網")
def _():
    local_df = make_df(n=120)
    store = FakeLocalWindow(local_df)
    fake = FakeFetch(exc=AssertionError("本機有資料時不該呼叫 fetch"))
    start = f"{local_df.index[0]:%Y-%m-%d}"
    end = f"{local_df.index[-1]:%Y-%m-%d}"
    with patched_local_window(store):
        nav_df, info = L.load_window_with_fetch(
            FETCH_FUND,
            start,
            end,
            make_cfg(),
            allow_fetch=True,
            timeout=5.0,
            fetch_range_fn=fake,
        )
    assert len(nav_df) == len(local_df)
    assert fake.calls == [], f"不該發網路請求，卻呼叫了 {len(fake.calls)} 次"
    assert info["fetched"] is False
    assert info["source_used"] is None
    assert info["from_cache"] is None
    assert info["warning"] is None
    assert info["cache_path"] is None
    assert store.calls == 1


@check("即時抓取：本機沒有 + allow_fetch=True 就抓一次並正規化")
def _():
    frame = fetch_frame("2020-01-02", "2020-06-30")
    store = FakeLocalWindow(None)
    fake = FakeFetch(frame)
    with patched_local_window(store):
        nav_df, info = L.load_window_with_fetch(
            FETCH_FUND,
            "2020-01-02",
            "2020-06-30",
            make_cfg(),
            allow_fetch=True,
            timeout=15.0,
            fetch_range_fn=fake,
        )
    assert len(fake.calls) == 1, f"預期呼叫一次，實際 {len(fake.calls)} 次"
    call = fake.calls[0]
    assert call["fund"] == FETCH_FUND
    assert call["source"] == "auto"
    assert call["timeout"] == 15.0
    assert call["refresh"] is False
    assert len(nav_df) == len(frame)
    assert {"nav", "ret", "log_nav"} <= set(nav_df.columns)
    assert info["fetched"] is True
    assert info["source_used"] == "eastmoney"
    assert info["from_cache"] is False
    assert info["fund_name"] == "測試基金"
    assert info["requested_window"] == ("2020-01-02", "2020-06-30")


@check("即時抓取：本機沒有 + allow_fetch=False 丟 FileNotFoundError")
def _():
    fake = FakeFetch(exc=AssertionError("關閉即時抓取時不該呼叫 fetch"))
    with patched_local_window(FakeLocalWindow(None)):
        exc = raises(
            FileNotFoundError,
            lambda: L.load_window_with_fetch(
                FETCH_FUND,
                "2020-01-02",
                "2020-06-30",
                make_cfg(),
                allow_fetch=False,
                fetch_range_fn=fake,
            ),
            "即時抓取",
        )
    text = str(exc)
    assert "基金代碼" in text and "勾選" in text
    assert fake.calls == []


@check("即時抓取：本機缺尾 → refresh=True 重抓，回較長資料")
def _():
    local_df = make_df(n=60)
    start = f"{local_df.index[0]:%Y-%m-%d}"
    fetched = fetch_frame(start, "2020-12-31")
    store = FakeLocalWindow(local_df)
    fake = FakeFetch(fetched)
    with patched_local_window(store):
        nav_df, info = L.load_window_with_fetch(
            FETCH_FUND,
            start,
            "2020-12-31",
            make_cfg(),
            allow_fetch=True,
            timeout=5.0,
            fetch_range_fn=fake,
        )
    assert len(fake.calls) == 1
    assert fake.calls[0]["refresh"] is True, "缺尾時必須 refresh=True（避免快取仍缺）"
    assert len(nav_df) > len(local_df)
    assert len(nav_df) == len(fetched)
    assert info["fetched"] is True
    assert info["refresh"] is True


@check("即時抓取：抓取失敗回退本機並記 warning")
def _():
    local_df = make_df(n=60)
    start = f"{local_df.index[0]:%Y-%m-%d}"
    store = FakeLocalWindow(local_df)
    fake = FakeFetch(exc=trend_fetch.FetchError("網路逾時：eastmoney 無回應"))
    with patched_local_window(store):
        nav_df, info = L.load_window_with_fetch(
            FETCH_FUND,
            start,
            "2020-12-31",
            make_cfg(),
            allow_fetch=True,
            timeout=5.0,
            fetch_range_fn=fake,
        )
    assert len(nav_df) == len(local_df)
    assert info["fetched"] is False
    assert info["warning"], "回退本機時必須留下原因"
    assert "即時抓取失敗" in info["warning"]
    assert "網路逾時" in info["warning"]


@check("即時抓取：抓回空表 → 訊息含該檔可用區間")
def _():
    empty = pd.DataFrame({"Date": [], "NAV": [], "DailyReturn": []})
    empty.attrs["available_window"] = (date(2019, 1, 2), date(2025, 8, 8))
    empty.attrs["source_used"] = "eastmoney"
    empty.attrs["from_cache"] = False
    fake = FakeFetch(empty)
    with patched_local_window(FakeLocalWindow(None)):
        exc = raises(
            FileNotFoundError,
            lambda: L.load_window_with_fetch(
                FETCH_FUND,
                "2010-01-01",
                "2010-12-31",
                make_cfg(),
                allow_fetch=True,
                timeout=5.0,
                fetch_range_fn=fake,
            ),
            "2019",
        )
    text = str(exc)
    assert "2025" in text and "2010-01-01" in text and "2010-12-31" in text


@check("即時抓取：個股／指數代碼走 navsource（交易所），不走東財")
def _():
    frame = fetch_frame("2020-01-02", "2020-06-30", source="tencent")
    calls = []

    def fake_any(code, lo=None, hi=None, *, source=None, timeout=None, refresh=False):
        calls.append((code, lo, hi, source, timeout, refresh))
        return frame

    original = L.trend_navsource.fetch_range_any
    L.trend_navsource.fetch_range_any = fake_any
    try:
        nav_df, info = L.fetch_window(
            "aapl", "2020-01-02", "2020-06-30", make_cfg(),
            timeout=7.0, refresh=True,
        )
    finally:
        L.trend_navsource.fetch_range_any = original
    assert len(calls) == 1, f"預期呼叫 navsource 一次，實際 {len(calls)} 次"
    code, lo, hi, source, timeout, refresh = calls[0]
    assert code == "aapl"
    assert pd.Timestamp(lo) == pd.Timestamp("2020-01-02")
    assert pd.Timestamp(hi) == pd.Timestamp("2020-06-30")
    assert source == "auto" and timeout == 7.0 and refresh is True
    assert len(nav_df) == len(frame)
    assert info["fetched"] is True
    assert info["source_used"] == "tencent"


@check("即時抓取：基金代碼仍走東財（沒被交易所分流搶走）")
def _():
    frame = fetch_frame("2020-01-02", "2020-06-30")
    calls = []

    def fake_fund(code, lo=None, hi=None, **kwargs):
        calls.append((code, kwargs))
        return frame

    original = L.trend_fetch.fetch_range
    L.trend_fetch.fetch_range = fake_fund
    try:
        nav_df, info = L.fetch_window("000001", "2020-01-02", "2020-06-30", make_cfg())
    finally:
        L.trend_fetch.fetch_range = original
    assert len(calls) == 1
    assert calls[0][0] == "000001"
    assert calls[0][1]["source"] == "auto"
    assert info["fetched"] is True


@check("local_window_gap：區間完全相同回 (False, False)")
def _():
    frame = make_df(n=40)
    start, end = frame.index[0], frame.index[-1]
    assert L.local_window_gap(frame, start, end) == (False, False)
    assert L.local_window_gap(frame, f"{start:%Y%m%d}", f"{end:%Y%m%d}") == (
        False,
        False,
    )


@check("local_window_gap：請求更早／更晚各回 True")
def _():
    frame = make_df(n=40)
    earlier = frame.index[0] - pd.Timedelta(days=30)
    later = frame.index[-1] + pd.Timedelta(days=30)
    assert L.local_window_gap(frame, earlier, frame.index[-1]) == (True, False)
    assert L.local_window_gap(frame, frame.index[0], later) == (False, True)
    assert L.local_window_gap(frame, earlier, later) == (True, True)


# --------------------------------------------------------------------------- #
# ensemble（3 種子平均）
# --------------------------------------------------------------------------- #
@check("default_ensemble_paths：三個種子、檔名跟著 [training].zscore_mode")
def _():
    mode = L.stage2_mode()
    assert mode in ("slice", "causal"), mode
    paths = L.default_ensemble_paths()
    assert len(paths) == 3
    assert [p.name for p in paths] == [
        f"stage2_{mode}_seed{seed}_params.npz" for seed in range(3)
    ]
    assert paths[0].parent.name == "artifacts"
    assert paths[0] == L.default_stage2_model_path()
    assert paths[0] == L.default_model_path(L.ENGINE_STAGE2)


@check("default_ensemble_paths：config 的 zscore_mode 翻成 slice/causal 會換檔名")
def _():
    original = L.dataio.load_config
    try:
        L.dataio.load_config = lambda path=None: {"training": {"zscore_mode": "slice"}}
        slice_names = [p.name for p in L.default_ensemble_paths()]
        assert L.stage2_mode() == "slice"
        assert L.default_stage2_model_path().name == "stage2_slice_seed0_params.npz"
    finally:
        L.dataio.load_config = original
    try:
        L.dataio.load_config = lambda path=None: {"training": {"zscore_mode": "causal"}}
        causal_names = [p.name for p in L.default_ensemble_paths()]
        assert L.stage2_mode() == "causal"
        assert L.default_stage2_model_path().name == "stage2_causal_seed0_params.npz"
    finally:
        L.dataio.load_config = original
    assert slice_names == [f"stage2_slice_seed{seed}_params.npz" for seed in range(3)]
    assert causal_names == [f"stage2_causal_seed{seed}_params.npz" for seed in range(3)]
    assert slice_names != causal_names


@check("default_ensemble_paths(mode=...)：顯式覆寫優先於 config")
def _():
    names = [p.name for p in L.default_ensemble_paths(mode="causal")]
    assert names == [f"stage2_causal_seed{seed}_params.npz" for seed in range(3)]
    assert L.default_ensemble_paths([1], mode="slice")[0].name == (
        "stage2_slice_seed1_params.npz"
    )
    cfg = {"training": {"zscore_mode": "slice"}}
    assert L.default_stage2_model_path(cfg).name == "stage2_slice_seed0_params.npz"
    assert L.default_model_path(L.ENGINE_STAGE2, cfg).name == (
        "stage2_slice_seed0_params.npz"
    )


@check("window_probs：list 模型＝逐日機率算術平均")
def _():
    cfg = make_cfg()
    frame = make_df(n=90)
    p1, p2, p3 = fake_stage2(), fake_stage2(), fake_stage2()
    singles = [L.window_probs(L.ENGINE_STAGE2, p, frame, cfg) for p in (p1, p2, p3)]
    d, b = L.window_probs(L.ENGINE_STAGE2, [p1, p2, p3], frame, cfg)
    assert d.shape == singles[0][0].shape and b.shape == singles[0][1].shape
    assert np.allclose(d, np.mean([s[0] for s in singles], axis=0))
    assert np.allclose(b, np.mean([s[1] for s in singles], axis=0))


@check("infer(ensemble=True)：載入三模型、model_name 標 ensemble")
def _():
    cfg = make_cfg()
    frame = make_df(n=120)
    fake = [fake_stage2(), fake_stage2(), fake_stage2()]
    calls = []

    def fake_load_ensemble(seeds=L.ENSEMBLE_SEEDS, mode=None):
        calls.append(tuple(seeds))
        return list(fake)

    original = L.load_ensemble
    L.load_ensemble = fake_load_ensemble
    try:
        result = L.infer(
            frame, L.ENGINE_STAGE2, "no_such_model.npz", cfg, ensemble=True
        )
    finally:
        L.load_ensemble = original
    assert calls == [tuple(L.ENSEMBLE_SEEDS)]
    assert result["model_name"] == "ensemble(seed0+seed1+seed2)"
    assert result["engine"] == L.ENGINE_STAGE2
    assert len(result["segments"]) > 0


@check("infer(ensemble=True)：Stage 1 明確拒絕")
def _():
    cfg = make_cfg()
    frame = make_df(n=60)
    exc = raises(
        ValueError,
        lambda: L.infer(frame, L.ENGINE_STAGE1, "x.pkl", cfg, ensemble=True),
        contains="ensemble 目前只支援 Stage 2",
    )
    assert "Stage 1" in str(exc)


@check("infer(ensemble=False)：照舊走單一模型")
def _():
    cfg = make_cfg()
    frame = make_df(n=90)
    params = fake_stage2()
    calls = []

    def fake_load_engine(engine, path):
        calls.append((engine, path))
        return params

    original = L.load_engine
    L.load_engine = fake_load_engine
    try:
        result = L.infer(frame, L.ENGINE_STAGE2, "one.npz", cfg)
    finally:
        L.load_engine = original
    assert calls and calls[0][0] == L.ENGINE_STAGE2
    assert result["model_name"] == "one.npz"


# --------------------------------------------------------------------------- #
# 粒度模式（balanced / fine）
# --------------------------------------------------------------------------- #
@check("validate_granularity：只收 balanced / fine，預設 balanced")
def _():
    assert L.validate_granularity("fine") == L.GRANULARITY_FINE
    assert L.validate_granularity(" BALANCED ") == L.GRANULARITY_BALANCED
    assert L.validate_granularity(None) == L.GRANULARITY_BALANCED
    raises(ValueError, lambda: L.validate_granularity("coarse"), contains="granularity")


@check("predict_with_model(fine)：關掉短段合併、邊界權重至少 0.08，summary 有記錄")
def _():
    cfg = make_cfg()
    # 這條測的是粒度（fine）對 decode cfg 的作用，與 fitseg 融合無關 → 關掉融合再比
    cfg["fitseg"] = {"enabled": False}
    cfg["decode"]["boundary_weight"] = 0.02
    frame = make_df(n=120)
    params = fake_stage2()
    balanced = L.predict_with_model(frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.02)
    fine = L.predict_with_model(
        frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.02, granularity="fine"
    )
    assert balanced["summary"]["granularity"] == L.GRANULARITY_BALANCED
    assert fine["summary"]["granularity"] == L.GRANULARITY_FINE
    assert fine["summary"]["granularity_text"] == "細分"
    assert fine["boundary_weight"] == 0.08
    assert fine["summary"]["boundary_weight"] == 0.08
    assert fine["summary"]["merge_short_span"] == 0
    assert len(fine["segments"]) >= len(balanced["segments"])
    # 同樣的機率、fine 的解碼 cfg 應該逐段一致（確認真的有套進去）
    from trendseg.decode import decode_segments

    decode_cfg = L._inference_cfg(cfg, 0.08, L.GRANULARITY_FINE)
    expected = decode_segments(
        balanced["dir_probs"], balanced["index"], decode_cfg,
        boundary_probs=balanced["bnd_probs"],
    )
    assert [tuple(s) for s in expected] == [tuple(s) for s in fine["segments"]]


@check("redecode(granularity=fine)：用同一份機率換粒度，段數不減")
def _():
    cfg = make_cfg()
    frame = make_df(n=140)
    params = fake_stage2()
    base = L.predict_with_model(frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.05)
    fine = L.redecode(base, 0.05, granularity="fine")
    assert fine["summary"]["granularity"] == L.GRANULARITY_FINE
    assert fine["boundary_weight"] == 0.08
    assert len(fine["segments"]) >= len(base["segments"])
    back = L.redecode(fine, 0.05)
    assert back["summary"]["granularity"] == L.GRANULARITY_BALANCED


@check("fine 模式：使用者把權重調更高時不被壓回 0.08")
def _():
    cfg = make_cfg()
    frame = make_df(n=90)
    params = fake_stage2()
    fine = L.predict_with_model(
        frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.30, granularity="fine"
    )
    assert fine["boundary_weight"] == 0.30


def make_trend_df(n: int = 120) -> pd.DataFrame:
    """三段乾淨走勢（+1.5%×40、-1.5%×40、+1.5%×40），給融合解碼定切點。"""
    index = pd.bdate_range("2020-01-02", periods=n, name="date")
    steps = np.r_[np.full(40, 0.015), np.full(40, -0.015), np.full(40, 0.015)]
    nav = 100.0 * np.exp(np.cumsum(steps))
    return L.normalize_nav_dataframe(pd.DataFrame({"date": index, "nav": nav}))


@check("fitseg：config 預設關閉；enabled=false 時推論與純 CNN 解碼逐段一致")
def _():
    from trendseg.decode import decode_segments
    from trendseg.dataio import cfg_get

    cfg = make_cfg()
    assert load_config().get("fitseg", {}).get("enabled") is False
    cfg["fitseg"] = {"enabled": False, "penalty": 0.0005, "min_move": 0.02}
    frame = make_df(n=120)
    params = fake_stage2()
    off = L.predict_with_model(frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.05)
    decode_cfg = L._inference_cfg(cfg, 0.05, L.GRANULARITY_BALANCED)
    expected = decode_segments(
        off["dir_probs"], off["index"], decode_cfg, boundary_probs=off["bnd_probs"]
    )
    assert [tuple(s) for s in expected] == [tuple(s) for s in off["segments"]]
    # enabled=true 是選用旋鈕：必須能跑，但不進預設鏈
    cfg["fitseg"] = {"enabled": True, "penalty": 0.0005, "min_move": 0.02}
    on = L.predict_with_model(frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.05)
    assert len(on["segments"]) >= 1
    assert cfg_get(cfg, "fitseg", "enabled") is True


@check("fitseg：enabled=true 時融合出三段走勢的切點，且段覆蓋完整")
def _():
    cfg = make_cfg()
    cfg["fitseg"] = {"enabled": True, "penalty": 0.001, "min_move": 0.02}
    frame = make_trend_df()
    params = fake_stage2()
    fused = L.predict_with_model(frame, L.ENGINE_STAGE2, params, cfg, boundary_weight=0.05)
    segs = fused["segments"]
    assert len(segs) >= 3, segs
    # 覆蓋：第一天到最後一天、段與段無縫
    assert segs[0][0] == frame.index[0] and segs[-1][1] == frame.index[-1]
    for prev, nxt in zip(segs, segs[1:]):
        assert frame.index.get_loc(nxt[0]) - frame.index.get_loc(prev[1]) == 1
    # 兩個真實轉折（索引 39/40、79/80）附近都要有切點
    starts = [frame.index.get_loc(s[0]) for s in segs]
    for turn in (40, 80):
        assert any(abs(p - turn) <= 3 for p in starts), (turn, starts)


# --------------------------------------------------------------------------- #
# 背景工作的互斥、取消與失敗回報（GUI 只顯示，邏輯在這裡測）
# --------------------------------------------------------------------------- #
def exportable_result() -> dict:
    """可以真的寫出 CSV 的假結果（`fund` 由 GUI/DAL 補上，這裡直接給）。"""
    _cfg, _frame, _params, result = fake_result()
    result = dict(result)
    result["fund"] = "TESTFUND"
    return result


class CountingCancel:
    """第 `after` 次 `is_set()` 之後才說「已取消」，用來卡在寫入途中。"""

    def __init__(self, after: int):
        self.after = after
        self.calls = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.calls > self.after


@check("RunGuard：真實 lock 在並行競爭下只放行一個執行者")
def _():
    guard = L.RunGuard()
    winners: list[str] = []
    barrier = threading.Barrier(8)

    def contender() -> None:
        barrier.wait()
        if guard.try_begin():
            winners.append(threading.current_thread().name)

    threads = [threading.Thread(target=contender) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(winners) == 1, winners
    assert guard.busy and guard.state == L.RUN_RUNNING
    assert guard.try_begin() is False
    guard.finish()
    assert not guard.busy


@check("RunGuard：非 RUNNING 不能宣告完成，reset 一律回 idle")
def _():
    guard = L.RunGuard()
    raises(RuntimeError, lambda: guard.finish())
    raises(RuntimeError, lambda: guard.fail(ValueError("x")))
    assert guard.try_begin() is True
    assert guard.finish() == L.RUN_DONE
    raises(RuntimeError, lambda: guard.fail(ValueError("x")))
    assert guard.reset() == L.RUN_IDLE
    assert guard.state == L.RUN_IDLE and guard.error is None


@check("worker 失敗：錯誤被記錄、busy 解除，錯誤狀態不被 ready／busy 蓋掉")
def _():
    guard = L.RunGuard()
    assert guard.try_begin() is True
    boom = ValueError("模型檔壞了")
    assert guard.fail(boom) == L.RUN_ERROR
    assert guard.state == L.RUN_ERROR
    assert guard.error is boom
    assert guard.busy is False
    # 狀態列：error 是終態，只有新的完成／錯誤能蓋掉它。
    assert L.status_decision("error", "ready") is False
    assert L.status_decision("error", "busy") is False
    assert L.status_decision("error", "progress") is False
    assert L.status_decision("error", "done") is True
    assert L.status_decision("ready", "busy") is True
    raises(ValueError, lambda: L.status_decision("ready", "unknown"))
    guard.reset()
    assert guard.state == L.RUN_IDLE and guard.error is None


@check("匯出取消：事件先設好 → 一個檔都不寫，回 cancelled 且不假報成功")
def _():
    result = exportable_result()
    with tempfile.TemporaryDirectory() as raw:
        out_dir = Path(raw)
        cancel = threading.Event()
        cancel.set()
        report = L.export_result(
            result, out_dir=out_dir, kinds=("segments", "daily", "json"), cancel=cancel
        )
        assert report["cancelled"] is True
        assert report["cancelled_at"] == "segments"
        assert report["written"] == []
        assert report["partial"] == []
        assert list(out_dir.iterdir()) == []


@check("匯出取消：逐列檢查，停在寫入途中並回報部分檔案")
def _():
    result = exportable_result()
    with tempfile.TemporaryDirectory() as raw:
        out_dir = Path(raw)
        # 第 2 次檢查就取消：segments CSV 開檔後、第一列之前停住。
        cancel = CountingCancel(after=2)
        report = L.export_result(
            result, out_dir=out_dir, kinds=("segments", "daily"), cancel=cancel
        )
        assert report["cancelled"] is True
        assert report["cancelled_at"] == "segments"
        assert report["written"] == []
        assert len(report["partial"]) == 1
        partial = report["partial"][0]
        assert partial.exists()
        # 部分檔可能只有 BOM／表頭，重點是它存在且一定不是完整內容
        text = partial.read_text(encoding="utf-8-sig").strip()
        lines = text.splitlines() if text else []
        assert len(lines) < len(L.segments_dataframe(result)) + 1
        # daily 沒被寫、json 沒被寫
        assert len(list(out_dir.iterdir())) == 1


@check("write_csv_cancellable：取消後留下部分檔，且逐列寫出的內容與 to_csv 一致")
def _():
    frame = pd.DataFrame({"a": list(range(200)), "b": [i / 3 for i in range(200)]})
    with tempfile.TemporaryDirectory() as raw:
        out_dir = Path(raw)
        whole = out_dir / "whole.csv"
        L.write_csv_cancellable(frame, whole)
        frame.to_csv(out_dir / "ref.csv", index=False, encoding="utf-8-sig")
        assert whole.read_bytes() == (out_dir / "ref.csv").read_bytes()

        partial = out_dir / "partial.csv"
        raises(
            L.ExportCancelled,
            lambda: L.write_csv_cancellable(
                frame, partial, cancel=CountingCancel(after=3)
            ),
        )
        lines = partial.read_text(encoding="utf-8-sig").strip().splitlines()
        assert 1 < len(lines) < len(frame) + 1, len(lines)
        # 部分檔的前幾列就是完整檔的前幾列
        assert lines[: len(lines)] == whole.read_text("utf-8-sig").splitlines()[
            : len(lines)
        ]


@check("export_png：取消事件已設 → 丟 ExportCancelled、不寫檔")
def _():
    from matplotlib.figure import Figure

    with tempfile.TemporaryDirectory() as raw:
        target = Path(raw) / "x.png"
        cancel = threading.Event()
        cancel.set()
        raises(L.ExportCancelled, lambda: L.export_png(Figure(), target, cancel=cancel))
        assert not target.exists()


if FAILED:
    print(f"\nFAILED ({len(FAILED)}/{TOTAL}): " + ", ".join(FAILED))
    sys.exit(1)
print(f"\nALL PASS: {TOTAL} checks")
