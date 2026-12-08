"""`tools/predict_logic.py` 的純邏輯測試（不用 pytest、不開視窗）。

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_predict_logic.py

涵蓋日期解析、CSV 欄名寬鬆度、DataFrame 契約、假 Stage 2 模型的推論／解碼、
boundary_weight 覆寫、模型檔錯誤訊息與表格列。最後印 `ALL PASS: n checks`
或 `FAILED` 並以 exit code 表示成敗。
"""

from __future__ import annotations

import copy
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import predict_logic as L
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


@check("default_boundary_weight：讀 config 的 0.15")
def _():
    assert L.default_boundary_weight(load_config()) == 0.15
    assert L.default_boundary_weight({}) == 0.15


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
        lambda: L.load_window("NO_SUCH_FUND", "1900-01-01", "1900-12-31"),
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


if FAILED:
    print(f"\nFAILED ({len(FAILED)}/{TOTAL}): " + ", ".join(FAILED))
    sys.exit(1)
print(f"\nALL PASS: {TOTAL} checks")
