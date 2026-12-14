"""`trendseg.train_data` 的測試：`python -X utf8 tests/test_train_data.py`

這個環境沒有 pytest（也不准裝），所以用最原始的收集器：`@check("名字")`
把函式收進 `CHECKS`，`main()` 依序跑、失敗時印完整 traceback，最後印
``ALL PASS n/n`` 或 ``FAILED n/N`` 並用 exit code 表達結果。

測試刻意分成兩類：
1. **合成資料**：用 monkeypatch 換掉 `dataio.load_window_nav` 與
   `train_data.load_labels`，驗證切窗、對齊、跳過、截斷這些「我們自己
   的邏輯」；不依賴 repo 裡的任何檔案。
2. **真實資料**：161725 的窗口 + 全部 29 個標注窗口跑一次 build_dataset，
   確認端到端接得起來；檔案不在時印 skip 並視為通過（別讓缺資料變成
   測試失敗的藉口）。
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
import traceback
from pathlib import Path

# `python tests/test_train_data.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from trendseg import dataio as dio
from trendseg import train_data
from trendseg.train_data import (
    FEATURE_NAMES,
    LABEL_ORDER,
    boundary_target,
    build_dataset,
    build_window,
    causal_zscore,
    day_label_array,
    direction_mask,
    features,
    lofo_folds,
    load_dataset,
    save_dataset,
    window_slices,
    zscore_settings,
)

CHECKS: list[tuple[str, callable]] = []


def check(name: str):
    """把一個檢查函式收進 `CHECKS`（失敗＝拋例外，main 會印 traceback）。"""

    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# 合成資料工具
# --------------------------------------------------------------------------- #
def nav_frame(n: int = 300, seed: int = 3, drift: float = 0.0002) -> pd.DataFrame:
    """造一個合法的窗口淨值 DataFrame（index=交易日、nav/ret/log_nav）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    nav = np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    df = pd.DataFrame({"nav": nav}, index=idx)
    df["ret"] = df["nav"].pct_change() * 100.0
    df["log_nav"] = np.log(df["nav"])
    return df


def label_frame(index: pd.DatetimeIndex, specs, fund: str = "000001") -> pd.DataFrame:
    """用 ``(起index, 迄index, label)`` 造一份 main 標注（含頭含尾）。"""
    rows = []
    for i0, i1, lab in specs:
        rows.append(
            {
                "fund": fund,
                "start_date": pd.Timestamp(index[i0]),
                "end_date": pd.Timestamp(index[i1]),
                "label": lab,
                "scale": "main",
                "source": "human",
                "note": "",
            }
        )
    return pd.DataFrame(
        rows, columns=["fund", "start_date", "end_date", "label", "scale", "source", "note"]
    )


@contextlib.contextmanager
def fake_data(nav_by_fund: dict[str, pd.DataFrame], labels_by_fund: dict[str, pd.DataFrame]):
    """暫時換掉 train_data 的資料來源（離開時一定還原）。

    `build_window` 內用到的三個入口：`dio.load_window_nav`（淨值）、
    `dio.label_path_for`（標注路徑）、模組級的 `load_labels`（標注內容）。
    """
    saved_nav = train_data.dio.load_window_nav
    saved_path = train_data.dio.label_path_for
    saved_labels = train_data.load_labels

    def fake_nav(fund, start, end, cfg=None):
        code = str(fund)
        if code not in nav_by_fund:
            raise FileNotFoundError(f"fake: 沒有 {code} 的淨值")
        return nav_by_fund[code]

    try:
        train_data.dio.load_window_nav = fake_nav
        train_data.dio.label_path_for = lambda fund, start, end, cfg=None: Path(
            f"{fund}.csv"
        )
        train_data.load_labels = lambda path: labels_by_fund[Path(path).stem]
        yield
    finally:
        train_data.dio.load_window_nav = saved_nav
        train_data.dio.label_path_for = saved_path
        train_data.load_labels = saved_labels


def fake_entry(fund: str, start, end) -> dio.RawEntry:
    """造一個 RawEntry（path 只是佔位；資料由 fake_data 供給）。"""
    return dio.RawEntry(
        fund=fund,
        path=Path(f"{fund}.csv"),
        start=pd.Timestamp(start).date(),
        end=pd.Timestamp(end).date(),
        days=0,
    )


def fake_setup():
    """兩個假窗口：000001 完整覆蓋；000002 的標注超出 NAV 尾端（截斷）。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    nav1 = nav_frame(300, seed=11)
    nav2 = nav_frame(300, seed=12)
    lab1 = label_frame(idx, [(0, 59, "up"), (60, 139, "down"), (140, 299, "range")], "000001")
    # 最後一段刻意標到 NAV 之後 → build_window 應記錄 truncated
    lab2 = label_frame(idx, [(0, 99, "up"), (100, 199, "down")], "000002")
    tail = pd.DataFrame(
        [
            {
                "fund": "000002",
                "start_date": idx[200],
                "end_date": idx[-1] + pd.Timedelta(days=30),
                "label": "range",
                "scale": "main",
                "source": "human",
                "note": "",
            }
        ]
    )
    lab2 = pd.concat([lab2, tail], ignore_index=True)
    entries = [
        fake_entry("000001", idx[0], idx[-1]),
        fake_entry("000002", idx[0], idx[-1]),
    ]
    return entries, {"000001": nav1, "000002": nav2}, {"000001": lab1, "000002": lab2}


# --------------------------------------------------------------------------- #
# 1. window_slices
# --------------------------------------------------------------------------- #
@check("window_slices: n < W 回 []")
def _():
    assert window_slices(249, 250, 20) == []
    assert window_slices(0, 250, 20) == []


@check("window_slices: n == W 回 [(0, W)]")
def _():
    assert window_slices(250, 250, 20) == [(0, 250)]
    assert window_slices(1, 1, 7) == [(0, 1)]


@check("window_slices: n=700 W=250 S=20 → 23 窗且不越界")
def _():
    out = window_slices(700, 250, 20)
    assert len(out) == 23, out
    assert out[0] == (0, 250)
    assert out[-1] == (440, 690), out[-1]
    assert all(b - a == 250 for a, b in out)
    assert all(0 <= a < b <= 700 for a, b in out)
    assert [a for a, _ in out] == list(range(0, 441, 20))


@check("features: 最小擴充 (amp) 9 欄，只多 amp20")
def _():
    from trendseg.train_data import FEATURE_NAMES_AMP

    assert len(FEATURE_NAMES_AMP) == 9 and FEATURE_NAMES_AMP[-1] == "amp20"
    assert FEATURE_NAMES_AMP[:8] == FEATURE_NAMES
    Xa = features(nav_frame(300), names=FEATURE_NAMES_AMP)
    assert Xa.shape == (300, 9), Xa.shape
    assert np.isfinite(Xa).all()


# --------------------------------------------------------------------------- #
# 2. features
# --------------------------------------------------------------------------- #
@check("features: 形狀 (T, F)、dtype float32")
def _():
    df = nav_frame(300)
    X = features(df)
    assert X.shape == (300, len(FEATURE_NAMES)), X.shape
    assert X.dtype == np.float32, X.dtype
    assert len(FEATURE_NAMES) == 8 and len(set(FEATURE_NAMES)) == 8
    # 五個必要特徵必須在（log_nav 標準化、日報酬、20/60 滾動標準差、MA20/MA60 gap）
    for must in ("log_nav_z", "ret_z", "std20", "std60", "ma20_gap", "ma60_gap"):
        assert must in FEATURE_NAMES, must


@check("features: 擴充欄位組 (ext) 12 欄且前 8 欄與 base 相同")
def _():
    from trendseg.train_data import FEATURE_NAMES_EXT

    assert len(FEATURE_NAMES_EXT) == 12 and len(set(FEATURE_NAMES_EXT)) == 12
    assert FEATURE_NAMES_EXT[: len(FEATURE_NAMES)] == FEATURE_NAMES
    df = nav_frame(300)
    Xb = features(df)
    Xe = features(df, names=FEATURE_NAMES_EXT)
    assert Xe.shape == (300, 12), Xe.shape
    assert np.allclose(Xb, Xe[:, :8]), "前 8 欄應與 base 完全相同"
    assert np.isfinite(Xe).all()


@check("features: 沒有 NaN / inf")
def _():
    X = features(nav_frame(400, seed=5))
    assert np.isfinite(X).all(), "features 出現 NaN/inf"
    # 短窗口（比 60 日滾動窗還短）也不能有 NaN
    Xs = features(nav_frame(5, seed=6))
    assert Xs.shape == (5, len(FEATURE_NAMES))
    assert np.isfinite(Xs).all()


@check("features: 60 日歷史不足處為 0")
def _():
    X = features(nav_frame(200, seed=7))
    for name in ("std60", "ma60_gap", "dd60"):
        col = X[:, FEATURE_NAMES.index(name)]
        assert np.all(col[:59] == 0.0), f"{name} 前 59 天不是 0"
        assert np.any(col[59:] != 0.0), f"{name} 第 60 天起全 0（特徵沒算？）"


@check("features: 常數淨值不炸、全 0")
def _():
    idx = pd.bdate_range("2020-01-01", periods=120)
    df = pd.DataFrame({"nav": np.full(120, 1.5)}, index=idx)
    X = features(df)
    assert X.shape == (120, len(FEATURE_NAMES))
    assert np.isfinite(X).all()
    assert np.allclose(X, 0.0), "常數序列應標準化成 0"


@check("features: 滾動特徵只往左看（與原始公式逐點仿射）")
def _():
    df = nav_frame(300, seed=8)
    X = features(df)
    nav = df["nav"].to_numpy(dtype=float)
    lnav = np.log(nav)
    ma20 = pd.Series(nav).rolling(20, min_periods=20).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = lnav - np.log(ma20)
    ok = np.isfinite(raw)
    assert ok.sum() > 200
    col = X[ok, FEATURE_NAMES.index("ma20_gap")].astype(np.float64)
    corr = float(np.corrcoef(raw[ok], col)[0, 1])
    assert corr > 0.999, f"ma20_gap 相關性只有 {corr:.6f}"
    # 日報酬欄位同理
    r = np.diff(lnav, prepend=lnav[0])
    col_r = X[:, FEATURE_NAMES.index("ret_z")].astype(np.float64)
    assert float(np.corrcoef(r, col_r)[0, 1]) > 0.999


# --------------------------------------------------------------------------- #
# 3. day_label_array
# --------------------------------------------------------------------------- #
@check("day_label_array: 含頭含尾、空隙 -1")
def _():
    idx = pd.bdate_range("2020-01-01", periods=10)
    lab = label_frame(idx, [(2, 4, "up"), (8, 9, "down")])
    y = day_label_array(idx, lab, scale="main")
    assert y.dtype == np.int64
    assert y.tolist() == [-1, -1, 0, 0, 0, -1, -1, -1, 1, 1], y.tolist()
    assert LABEL_ORDER == ("up", "down", "range")
    # range 也要對
    y2 = day_label_array(idx, label_frame(idx, [(0, 9, "range")]), scale="main")
    assert set(y2.tolist()) == {2}


@check("day_label_array: scale 過濾")
def _():
    idx = pd.bdate_range("2020-01-01", periods=10)
    main = label_frame(idx, [(0, 9, "up")])
    sub = label_frame(idx, [(3, 5, "down")])
    sub["scale"] = "sub"
    lab = pd.concat([main, sub], ignore_index=True)
    y_main = day_label_array(idx, lab, scale="main")
    assert y_main.tolist() == [0] * 10
    y_sub = day_label_array(idx, lab, scale="sub")
    assert y_sub.tolist() == [-1, -1, -1, 1, 1, 1, -1, -1, -1, -1]


@check("day_label_array: 超出 NAV index 的段被忽略（不拋錯）")
def _():
    idx = pd.bdate_range("2020-01-01", periods=10)
    lab = label_frame(idx, [(5, 9, "up")])
    lab.loc[0, "end_date"] = idx[-1] + pd.Timedelta(days=60)  # 標到 NAV 之後
    y = day_label_array(idx, lab)
    assert y.tolist() == [-1] * 5 + [0] * 5, y.tolist()


# --------------------------------------------------------------------------- #
# 4. boundary_target
# --------------------------------------------------------------------------- #
@check("boundary_target: 長度 T-1、位置正確")
def _():
    y = np.array([0, 0, 1, -1, 1, 2], dtype=np.int64)
    b = boundary_target(y)
    assert b.shape == (5,), b.shape
    assert b.dtype == np.float32
    assert b.tolist() == [0.0, 1.0, 0.0, 0.0, 1.0], b.tolist()


@check("boundary_target: NA 鄰接不算邊界、T<2 回空")
def _():
    y = np.array([-1, 0, 0, -1, -1, 2, 2], dtype=np.int64)
    b = boundary_target(y)
    assert b.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], b.tolist()
    assert boundary_target(np.array([0], dtype=np.int64)).shape == (0,)
    assert boundary_target(np.zeros(0, dtype=np.int64)).shape == (0,)


@check("boundary_mask: 兩天都有標籤才有效，且保留忽略帶內的真邊界")
def _():
    from trendseg.train_data import boundary_mask, direction_mask

    # 長段 0…0 → 1…1，邊界在 index 9/10
    y = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    m = boundary_mask(y)
    assert m.shape == (19,), m.shape
    assert m.dtype == np.float32
    assert m.tolist() == [1.0] * 19, "全段有標籤 → 每個 edge 都有效"

    # 舊版 bug：方向遮罩的忽略帶把真邊界兩側都設 0，pair_mask 會濾掉正例。
    dirm = direction_mask(y, min_len=5, band_days=3)
    pair = 0.5 * (dirm[:-1] + dirm[1:])
    assert m[9] == 1.0 and pair[9] == 0.0, f"真邊界 edge 9：mask={m[9]} pair={pair[9]}"

    # -1 缺口：任一天沒標籤的 edge 無效
    y2 = np.array([-1, 0, 0, -1, 2, 2], dtype=np.int64)
    assert boundary_mask(y2).tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]
    assert boundary_mask(np.array([0], dtype=np.int64)).shape == (0,)


# --------------------------------------------------------------------------- #
# 5. direction_mask
# --------------------------------------------------------------------------- #
@check("direction_mask: 3 天短段全 0")
def _():
    y = np.array([2] * 10 + [0] * 3 + [2] * 10, dtype=np.int64)
    m = direction_mask(y, min_len=10, band_days=0)
    assert m.dtype == np.float32 and m.shape == (23,)
    # 短段本身全 0；band=0 時邊界兩側（b 與 b+1）也各 0 一天
    assert np.all(m[10:13] == 0.0), m[10:13]
    assert m[9] == 0.0 and m[12] == 0.0 and m[13] == 0.0
    assert m[0] == 1.0 and m[8] == 1.0 and m[14] == 1.0 and m[-1] == 1.0


@check("direction_mask: 邊界前後 band 天為 0")
def _():
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    m = direction_mask(y, min_len=10, band_days=3)
    assert np.all(m[26:34] == 0.0), m[26:34].tolist()  # 距離 <= 3 的聯集
    assert m[25] == 1.0 and m[34] == 1.0
    # band=0 時只有邊界兩側各 1 天（b 與 b+1）為 0
    m0 = direction_mask(y, min_len=10, band_days=0)
    assert np.all(m0[29:31] == 0.0) and m0[28] == 1.0 and m0[31] == 1.0


@check("direction_mask: 長段中段為 1")
def _():
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    m = direction_mask(y, min_len=10, band_days=3)
    assert m[0] == 1.0 and m[10] == 1.0 and m[25] == 1.0
    assert m[35] == 1.0 and m[-1] == 1.0


@check("direction_mask: 全 range（長段）全 1；短段全 0")
def _():
    y = np.array([2] * 40, dtype=np.int64)
    m = direction_mask(y, min_len=10, band_days=3)
    assert m.tolist() == [1.0] * 40, m.tolist()
    y2 = np.array([2] * 5, dtype=np.int64)
    assert direction_mask(y2, min_len=10, band_days=3).tolist() == [0.0] * 5


@check("direction_mask: -1 缺口為 0 且不製造邊界")
def _():
    y = np.array([0] * 15 + [-1] * 5 + [0] * 15, dtype=np.int64)
    m = direction_mask(y, min_len=10, band_days=3)
    assert np.all(m[15:20] == 0.0), m.tolist()
    assert m[0] == 1.0 and m[-1] == 1.0
    # 缺口旁的標籤不該被當成邊界帶而歸零（沒有真邊界）
    assert m[14] == 1.0 and m[20] == 1.0


# --------------------------------------------------------------------------- #
# 6. build_window / build_dataset（合成資料）
# --------------------------------------------------------------------------- #
@check("build_window: 整窗形狀與欄位（合成資料）")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        win = build_window(entries[0].fund, entries[0].start, entries[0].end, cfg={})
    assert win["fund"] == "000001"
    assert win["window"] == "000001_" + pd.Timestamp(entries[0].start).strftime("%Y%m%d") + "_" + pd.Timestamp(entries[0].end).strftime("%Y%m%d"), win["window"]
    assert len(win["index"]) == 300
    assert win["X"].shape == (300, len(FEATURE_NAMES))
    assert win["X"].dtype == np.float32
    assert win["y_dir"].shape == (300,) and win["y_dir"].dtype == np.int64
    assert win["y_bnd"].shape == (299,)
    assert win["mask"].shape == (300,)
    assert win["truncated"] is False
    # 標注 0..59 up / 60..139 down / 140..299 range
    assert win["y_dir"][0] == 0 and win["y_dir"][59] == 0
    assert win["y_dir"][60] == 1 and win["y_dir"][139] == 1
    assert win["y_dir"][140] == 2 and win["y_dir"][-1] == 2
    # 邊界位置 t 表示 t 與 t+1 之間：up 0..59 → down 60..139，邊界在 59 與 139
    assert win["y_bnd"][59] == 1.0 and win["y_bnd"][139] == 1.0
    assert win["y_bnd"][58] == 0.0 and win["y_bnd"][60] == 0.0


@check("build_dataset: 切窗數、形狀、逐日對齊（合成資料）")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        ds = build_dataset(entries, cfg={}, window=100, stride=50)
    W, F = 100, len(FEATURE_NAMES)
    n_per_win = len(window_slices(300, W, 50))
    assert n_per_win == 5
    assert ds["X"].shape == (10, W, F), ds["X"].shape
    assert ds["X"].dtype == np.float32
    assert ds["y_dir"].shape == (10, W) and ds["y_dir"].dtype == np.int64
    assert ds["y_bnd"].shape == (10, W - 1)
    assert ds["mask"].shape == (10, W)
    assert ds["fund"].shape == (10,) and ds["fund"].dtype.kind == "U"
    assert ds["window_key"].dtype.kind == "U"
    assert ds["start_pos"].tolist() == [0, 50, 100, 150, 200] * 2
    assert set(ds["fund"].tolist()) == {"000001", "000002"}

    # 每個樣本都要重新標準化：欄位均值 ~0
    assert np.abs(ds["X"][0].mean(axis=0)).max() < 1e-4
    assert np.abs(ds["X"][7].mean(axis=0)).max() < 1e-4

    # 逐日標籤要跟「整窗標籤的切片」一致
    full = {}
    with fake_data(navs, labs):
        for e in entries:
            win = build_window(e.fund, e.start, e.end, cfg={})
            full[e.fund] = win["y_dir"]
    for i in range(10):
        f = str(ds["fund"][i])
        a = int(ds["start_pos"][i])
        assert np.array_equal(ds["y_dir"][i], full[f][a : a + W]), (f, a)

    meta = ds["meta"]
    assert meta["funds"] == ["000001", "000002"], meta["funds"]
    assert meta["n_windows"] == 2, meta["n_windows"]
    assert meta["skipped"] == [], meta["skipped"]
    assert meta["window"] == W and meta["stride"] == 50
    assert meta["features"] == list(FEATURE_NAMES)
    # 000002 的標注超出 NAV 尾端 → 要記錄截斷
    assert meta["truncated"] == ["000002_" + ds["window_key"][0].split("_", 1)[1]], meta["truncated"]


@check("build_dataset: 缺資料／太短的窗口只被跳過，不讓整體失敗")
def _():
    idx = pd.bdate_range("2020-01-01", periods=300)
    short_idx = pd.bdate_range("2021-01-01", periods=50)
    good_lab = label_frame(idx, [(0, 299, "range")], "000005")
    entries = [
        fake_entry("000003", idx[0], idx[-1]),   # 沒有淨值 → FileNotFoundError
        fake_entry("000004", short_idx[0], short_idx[-1]),  # 只有 50 天 < W
        fake_entry("000005", idx[0], idx[-1]),   # 正常
    ]
    with fake_data(
        {"000004": nav_frame(50, seed=21), "000005": nav_frame(300, seed=22)},
        {"000004": label_frame(short_idx, [(0, 49, "range")], "000004"), "000005": good_lab},
    ):
        ds = build_dataset(entries, cfg={}, window=100, stride=100)
    assert ds["X"].shape[0] == 3, ds["X"].shape  # 300 天 / stride 100 → 3 個樣本
    assert ds["meta"]["n_windows"] == 1
    assert len(ds["meta"]["skipped"]) == 2, ds["meta"]["skipped"]
    assert ds["meta"]["skipped"][0].startswith("000003")
    assert ds["meta"]["skipped"][1].startswith("000004")


# --------------------------------------------------------------------------- #
# 7. 真實資料
# --------------------------------------------------------------------------- #
@check("真實資料: 161725 的窗口 build_window → build_dataset")
def _():
    cfg = dio.load_config()
    entries = [e for e in dio.list_label_entries(cfg) if e.fund == "161725"]
    if not entries:
        print("  [skip] data/labelled 沒有 161725 的窗口")
        return
    e = entries[0]
    try:
        win = build_window(e.fund, e.start, e.end, cfg=cfg)
        ds = build_dataset([e], cfg=cfg)
    except FileNotFoundError as exc:
        print(f"  [skip] 161725 的淨值讀不到：{exc}")
        return
    W = int(dio.cfg_get(cfg, "training", "window", default=250))
    assert win["X"].shape == (len(win["index"]), len(FEATURE_NAMES)), win["X"].shape
    assert np.isfinite(win["X"]).all()
    assert ds["X"].shape[2] == len(FEATURE_NAMES)
    assert ds["X"].shape[1] == W, ds["X"].shape
    assert ds["X"].shape[0] > 0
    assert ds["y_bnd"].shape[1] == W - 1
    assert ds["meta"]["n_windows"] == 1
    print(
        f"  161725 {win['window']}: T={len(win['index'])} "
        f"dataset X={ds['X'].shape} skipped={ds['meta']['skipped']}"
    )


@check("真實資料: 全部標注窗口 build_dataset")
def _():
    cfg = dio.load_config()
    entries = dio.list_label_entries(cfg)
    if not entries:
        print("  [skip] data/labelled 是空的")
        return
    try:
        ds = build_dataset(cfg=cfg)
    except FileNotFoundError as exc:
        print(f"  [skip] 淨值來源不可用：{exc}")
        return
    W = int(dio.cfg_get(cfg, "training", "window", default=250))
    assert ds["X"].shape[1:] == (W, len(FEATURE_NAMES)), ds["X"].shape
    assert ds["y_dir"].shape == (ds["X"].shape[0], W)
    assert ds["y_bnd"].shape == (ds["X"].shape[0], W - 1)
    assert ds["mask"].shape == ds["y_dir"].shape
    assert ds["start_pos"].shape[0] == ds["X"].shape[0]
    assert np.isfinite(ds["X"]).all()
    assert ds["meta"]["n_windows"] + len(ds["meta"]["skipped"]) == len(entries)
    print(
        f"  windows={len(entries)} n_windows={ds['meta']['n_windows']} "
        f"skipped={ds['meta']['skipped']} truncated={ds['meta']['truncated']} "
        f"X={ds['X'].shape} funds={len(ds['meta']['funds'])}"
    )


# --------------------------------------------------------------------------- #
# 8. save / load
# --------------------------------------------------------------------------- #
@check("save/load roundtrip: 陣列、dtype、meta 一致")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        ds = build_dataset(entries, cfg={}, window=100, stride=100)
    with tempfile.TemporaryDirectory() as tmp:
        p = save_dataset(ds, Path(tmp) / "ds")
        assert p.exists() and p.suffix == ".npz", p
        ds2 = load_dataset(p)
        for key in ("X", "y_dir", "y_bnd", "mask", "fund", "window_key", "start_pos"):
            assert key in ds2, key
            assert np.array_equal(ds[key], ds2[key]), key
            assert ds[key].dtype == ds2[key].dtype, (key, ds[key].dtype, ds2[key].dtype)
        assert ds2["fund"].dtype == np.dtype("<U8"), ds2["fund"].dtype
        assert ds2["window_key"].dtype == np.dtype("<U64"), ds2["window_key"].dtype
        assert ds2["meta"] == ds["meta"], (ds2["meta"], ds["meta"])
        assert ds2["meta"]["features"] == list(FEATURE_NAMES)
        # 直接給 .npz 路徑也可讀
        assert load_dataset(str(p))["X"].shape == ds["X"].shape


# --------------------------------------------------------------------------- #
# 9. lofo_folds
# --------------------------------------------------------------------------- #
@check("lofo_folds: 每折不重疊、每檔都當過一次 val")
def _():
    codes = np.array(["000001"] * 3 + ["000002"] * 2 + ["000003"] * 4)
    folds = lofo_folds(codes)
    assert [f["val_fund"] for f in folds] == ["000001", "000002", "000003"]
    all_val: list[int] = []
    for f in folds:
        tr, va = f["train_idx"], f["val_idx"]
        assert tr.dtype == np.int64 and va.dtype == np.int64
        assert set(va.tolist()).isdisjoint(tr.tolist())
        assert sorted(va.tolist() + tr.tolist()) == list(range(len(codes)))
        assert np.all(codes[va] == f["val_fund"])
        assert np.all(codes[tr] != f["val_fund"])
        all_val.extend(va.tolist())
    assert sorted(all_val) == list(range(len(codes))), "每折 val 加起來要覆蓋全部樣本"
    assert [len(f["val_idx"]) for f in folds] == [3, 2, 4]


@check("lofo_folds: k 只取前 k 折")
def _():
    codes = np.array(["b", "a", "c", "a"])
    folds = lofo_folds(codes, k=2)
    assert len(folds) == 2
    assert [f["val_fund"] for f in folds] == ["a", "b"]
    assert folds[0]["val_idx"].tolist() == [1, 3]


# --------------------------------------------------------------------------- #
# 10. causal_zscore
# --------------------------------------------------------------------------- #
def expanding_zscore(x) -> np.ndarray:
    """對照用：逐步 expanding 的 mean/std（只看 ``x[0:t+1]``）。"""
    vals = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(vals)
    for t in range(vals.shape[0]):
        seg = vals[: t + 1]
        mu = seg.mean(axis=0)
        sd = seg.std(axis=0)
        sd = np.where(np.isfinite(sd) & (sd >= 1e-9), sd, 1.0)
        out[t] = (vals[t] - mu) / sd
    return out


@check("causal_zscore: T=1 → 全 0（單點沒有離散度）")
def _():
    x = np.array([[1.5, -2.0, 0.0]], dtype=np.float64)
    z = causal_zscore(x, 5)
    assert z.shape == (1, 3), z.shape
    assert z.dtype == np.float64, z.dtype
    assert np.allclose(z, 0.0), z


@check("causal_zscore: T=0 → 同形狀空陣列")
def _():
    for dt in (np.float32, np.float64):
        z = causal_zscore(np.zeros((0, 8), dtype=dt), 10)
        assert z.shape == (0, 8), z.shape
        assert z.dtype == dt, (z.dtype, dt)


@check("causal_zscore: lookback > T 等同 expanding（逐列對照）")
def _():
    x = np.random.default_rng(3).normal(size=(7, 2))
    z = causal_zscore(x, 100)
    assert np.allclose(z, expanding_zscore(x)), z


@check("causal_zscore: 第 t 列只依賴 [t-L+1, t]（不看未來）")
def _():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 3))
    L = 20
    z = causal_zscore(x, L)
    for t in range(x.shape[0]):
        lo = max(0, t - L + 1)
        seg = x[lo : t + 1].astype(np.float64)
        mu = seg.mean(axis=0)
        sd = np.where(seg.std(axis=0) >= 1e-9, seg.std(axis=0), 1.0)
        assert np.allclose(z[t], (x[t] - mu) / sd), t

    # 改動第 45 天之後的值：前 45 列逐位不變
    y = x.copy()
    y[45:] += 10.0
    zy = causal_zscore(y, L)
    assert np.array_equal(z[:45], zy[:45]), "前面列被未來資料影響了"


@check("causal_zscore: sd=0 / 非有限值不出現 nan、inf")
def _():
    x = np.ones((6, 3), dtype=np.float64)
    x[:, 0] = 2.5            # 常數欄
    x[:, 1] = np.nan         # 全 NaN 欄
    x[2, 2] = np.inf         # 單點 inf
    x[3, 2] = -np.inf
    x[4:, 2] = 1.0
    z = causal_zscore(x, 3)
    assert np.isfinite(z).all(), z
    assert np.all(z[:, 0] == 0.0), z[:, 0]  # 常數欄 → 0
    assert np.all(z[:, 1] == 0.0), z[:, 1]  # 全 NaN 欄 → 0


@check("causal_zscore: 形狀與 dtype 保持（float32/float64）")
def _():
    for dt in (np.float32, np.float64):
        x = np.random.default_rng(7).normal(size=(12, 5)).astype(dt)
        z = causal_zscore(x, 4)
        assert z.shape == x.shape, z.shape
        assert z.dtype == dt, (z.dtype, dt)
        assert np.allclose(z.astype(np.float64), causal_zscore(x.astype(np.float64), 4))


@check("causal_zscore: lookback=1 每列標準化自己（全 0）；非法參數丟錯")
def _():
    x = np.random.default_rng(9).normal(size=(9, 4))
    assert np.allclose(causal_zscore(x, 1), 0.0)
    for bad in (0, -3):
        try:
            causal_zscore(x, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"lookback={bad} 應該丟 ValueError")
    try:
        causal_zscore(np.zeros(5), 10)  # 1 維
    except ValueError:
        pass
    else:
        raise AssertionError("1 維輸入應該丟 ValueError")


# --------------------------------------------------------------------------- #
# 11. build_dataset 的 zscore_mode
# --------------------------------------------------------------------------- #
@check("zscore_settings: 預設 slice/250、字串轉 int、非法值丟中文 ValueError")
def _():
    assert zscore_settings({}) == ("slice", 250)
    assert zscore_settings({"training": {"zscore_mode": "causal"}}) == ("causal", 250)
    assert zscore_settings(
        {"training": {"zscore_mode": "CAUSAL", "causal_lookback": "30"}}
    ) == ("causal", 30)
    for bad in ({"zscore_mode": "expanding"}, {"zscore_mode": ""}):
        try:
            zscore_settings({"training": bad})
        except ValueError as exc:
            msg = str(exc)
            assert "zscore_mode" in msg, msg
            assert any("\u4e00" <= ch <= "\u9fff" for ch in msg), msg
        else:
            raise AssertionError(f"zscore_mode={bad['zscore_mode']!r} 應該丟 ValueError")
    try:
        zscore_settings({"training": {"zscore_mode": "causal", "causal_lookback": 0}})
    except ValueError:
        pass
    else:
        raise AssertionError("causal_lookback=0 應該丟 ValueError")


@check("build_dataset: zscore_mode='causal' 能跑、meta 正確")
def _():
    entries, navs, labs = fake_setup()
    cfg = {"training": {"zscore_mode": "causal", "causal_lookback": 30}}
    with fake_data(navs, labs):
        ds = build_dataset(entries, cfg=cfg, window=100, stride=50)
    assert ds["X"].shape == (10, 100, len(FEATURE_NAMES)), ds["X"].shape
    assert ds["X"].dtype == np.float32
    assert np.isfinite(ds["X"]).all()
    assert ds["meta"]["zscore_mode"] == "causal", ds["meta"]
    assert ds["meta"]["causal_lookback"] == 30, ds["meta"]
    assert ds["meta"]["window"] == 100 and ds["meta"]["stride"] == 50


@check("build_dataset: 'slice'（預設）與明確 slice 逐位一致、meta 記 slice")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        ds_default = build_dataset(entries, cfg={}, window=100, stride=50)
        ds_slice = build_dataset(
            entries, cfg={"training": {"zscore_mode": "slice"}}, window=100, stride=50
        )
    assert ds_default["meta"]["zscore_mode"] == "slice", ds_default["meta"]
    assert ds_default["meta"]["causal_lookback"] == 250, ds_default["meta"]
    for key in ("X", "y_dir", "y_bnd", "mask", "start_pos"):
        assert np.array_equal(ds_default[key], ds_slice[key]), key


@check("build_dataset: causal 的 X == 整窗 causal_zscore 的切片")
def _():
    entries, navs, labs = fake_setup()
    L = 30
    cfg = {"training": {"zscore_mode": "causal", "causal_lookback": L}}
    with fake_data(navs, labs):
        ds = build_dataset([entries[0]], cfg=cfg, window=100, stride=50)
        win = build_window(entries[0].fund, entries[0].start, entries[0].end, cfg=cfg)
    whole = causal_zscore(win["X"], L)
    assert ds["X"].shape[0] == len(window_slices(300, 100, 50)), ds["X"].shape
    for i, a in enumerate(ds["start_pos"].tolist()):
        assert np.allclose(ds["X"][i], whole[a : a + 100]), (i, a)


@check("build_dataset: causal 不改變標籤 / mask / 切窗索引")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        base = build_dataset(entries, cfg={}, window=100, stride=50)
        caus = build_dataset(
            entries,
            cfg={"training": {"zscore_mode": "causal", "causal_lookback": 40}},
            window=100,
            stride=50,
        )
    for key in ("y_dir", "y_bnd", "mask", "fund", "window_key", "start_pos"):
        assert np.array_equal(base[key], caus[key]), key
    assert not np.array_equal(base["X"], caus["X"]), "causal 的 X 不該與 slice 相同"


@check("build_dataset: causal_lookback 真的生效（30 vs 250 前段相同、後段不同）")
def _():
    entries, navs, labs = fake_setup()
    with fake_data(navs, labs):
        short = build_dataset(
            [entries[0]],
            cfg={"training": {"zscore_mode": "causal", "causal_lookback": 30}},
            window=100,
            stride=100,
        )
        long = build_dataset(
            [entries[0]],
            cfg={"training": {"zscore_mode": "causal", "causal_lookback": 250}},
            window=100,
            stride=100,
        )
    assert np.allclose(short["X"][0][:30], long["X"][0][:30])
    assert not np.array_equal(short["X"], long["X"]), "lookback 沒有影響結果"


# --------------------------------------------------------------------------- #
# 12. short_boost：dir_weight（短段方向監督加權）
# --------------------------------------------------------------------------- #
def mixed_segment_setup(periods: int = 200, fund: str = "000009"):
    """200 天窗口：短段（10／15 日）夾著長段（50／120 日）＋一段 -1 缺口。"""
    idx = pd.bdate_range("2020-01-01", periods=periods)
    lab = label_frame(
        idx,
        [(0, 9, "up"), (10, 59, "down"), (65, 79, "range"), (80, periods - 1, "up")],
        fund,
    )
    return (
        [fake_entry(fund, idx[0], idx[-1])],
        {fund: nav_frame(periods, seed=31)},
        {fund: lab},
    )


@check("build_window: dir_weight 形狀 (T,)、dtype float32、預設／關閉時全 1.0")
def _():
    entries, navs, labs = fake_setup()
    # fake_setup 的三段長度是 60／80／160 日 → 都 > 15，預設值不該動到任何一天
    for cfg in (
        {},
        {"model": {"short_boost_max_days": 0}},  # 0 = 關閉
        {"model": {"short_boost_max_days": -3}},  # 負數 = 關閉
        {"model": {"short_boost_weight": 1.0}},  # <= 1.0 = 關閉
        {"model": {"short_boost_weight": 0.5}},
    ):
        with fake_data(navs, labs):
            win = build_window(
                entries[0].fund, entries[0].start, entries[0].end, cfg=cfg
            )
        dw = win["dir_weight"]
        assert dw.shape == (len(win["index"]),), (cfg, dw.shape)
        assert dw.dtype == np.float32, (cfg, dw.dtype)
        assert np.all(dw == 1.0), f"{cfg}：dir_weight 不是全 1.0"


@check("build_window: dir_weight 只放大 <= 15 日的標注段，長段／-1 缺口不動")
def _():
    entries, navs, labs = mixed_segment_setup()
    cfg = {"model": {"short_boost_max_days": 15, "short_boost_weight": 2.5}}
    with fake_data(navs, labs):
        win = build_window(entries[0].fund, entries[0].start, entries[0].end, cfg=cfg)
    dw, y = win["dir_weight"], win["y_dir"]
    assert dw.shape == (200,), dw.shape
    # 0..9（10 日）與 65..79（15 日，剛好在上限）是短段
    assert np.all(dw[0:10] == np.float32(2.5)), dw[0:10]
    assert np.all(dw[65:80] == np.float32(2.5)), dw[65:80]
    # 10..59（50 日）與 80..199（120 日）是長段
    assert np.all(dw[10:60] == 1.0), dw[10:60]
    assert np.all(dw[80:] == 1.0), dw[80:]
    # 60..64 是 -1 未標注缺口：既不加權，也不會把兩側段黏成一段
    assert np.all(y[60:65] == -1), y[60:65]
    assert np.all(dw[60:65] == 1.0), dw[60:65]
    # 只給上限時，倍率用預設 1.5
    with fake_data(navs, labs):
        win15 = build_window(
            entries[0].fund,
            entries[0].start,
            entries[0].end,
            cfg={"model": {"short_boost_max_days": 15}},
        )
    assert np.all(win15["dir_weight"][0:10] == np.float32(1.5)), win15["dir_weight"][:10]
    assert np.all(win15["dir_weight"][65:80] == np.float32(1.5))
    assert np.all(win15["dir_weight"][10:60] == 1.0)


@check("build_window: dir_weight_mode='segment' 每段總權重相同（一段一票）")
def _():
    entries, navs, labs = mixed_segment_setup()
    cfg = {"model": {"dir_weight_mode": "segment",
                     "short_boost_max_days": 15, "short_boost_weight": 2.5}}
    with fake_data(navs, labs):
        win = build_window(entries[0].fund, entries[0].start, entries[0].end, cfg=cfg)
    dw, y = win["dir_weight"], win["y_dir"]
    assert dw.shape == (200,), dw.shape
    # 段：0..9、10..59、65..79、80..199；-1 缺口 60..64 不計
    segs = [(0, 10), (10, 60), (65, 80), (80, 200)]
    totals = [float(dw[a:b].sum()) for a, b in segs]
    assert max(totals) - min(totals) < 1e-3, totals
    n_labeled = sum(b - a for a, b in segs)
    assert abs(totals[0] - n_labeled / len(segs)) < 1e-3, totals[0]
    # 段內每日權重 = scale/L；已標注日整體平均權重仍為 1.0
    assert abs(float(dw[y >= 0].mean()) - 1.0) < 1e-5, dw[y >= 0].mean()
    assert np.all(dw[60:65] == 1.0), dw[60:65]
    # 非法模式要丟中文 ValueError
    bad = {"model": {"dir_weight_mode": "daily"}}
    try:
        train_data.dir_weight_mode(bad)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("dir_weight_mode 應拒絕非法值")


@check("build_dataset: dir_weight 逐日切片一致、npz round-trip")
def _():
    entries, navs, labs = mixed_segment_setup()
    cfg = {"model": {"short_boost_max_days": 15, "short_boost_weight": 2.0}}
    with fake_data(navs, labs):
        ds = build_dataset(entries, cfg=cfg, window=50, stride=50)
        whole = build_window(
            entries[0].fund, entries[0].start, entries[0].end, cfg=cfg
        )["dir_weight"]
    assert ds["dir_weight"].shape == ds["X"].shape[:2], ds["dir_weight"].shape
    assert ds["dir_weight"].dtype == np.float32, ds["dir_weight"].dtype
    assert ds["dir_weight"].shape[0] == len(window_slices(200, 50, 50))
    for i, a in enumerate(ds["start_pos"].tolist()):
        assert np.array_equal(ds["dir_weight"][i], whole[a : a + 50]), (i, a)
    # 切片後仍看得到短段加權（不是整片被乘掉）
    assert np.any(ds["dir_weight"] == np.float32(2.0)), ds["dir_weight"]
    with tempfile.TemporaryDirectory() as tmp:
        p = save_dataset(ds, Path(tmp) / "ds")
        ds2 = load_dataset(p)
    assert "dir_weight" in ds2, sorted(ds2)
    assert np.array_equal(ds2["dir_weight"], ds["dir_weight"])
    assert ds2["dir_weight"].dtype == ds["dir_weight"].dtype


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    passed = 0
    failed: list[str] = []
    for name, fn in CHECKS:
        try:
            fn()
        except Exception:
            failed.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[ok] {name}")

    total = len(CHECKS)
    if failed:
        print(f"FAILED {passed}/{total}")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
