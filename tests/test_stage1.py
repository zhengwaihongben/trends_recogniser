"""tests/test_stage1.py — Stage 1 特徵模型的純 assert 自檢（不使用 pytest）。

跑法::

    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B tests\\test_stage1.py

通過時最後印 ``ALL PASS: n checks``。風格照 ``tests/test_baseline.py``。

全部用合成資料（2~3 個 30 天窗口），不讀 ``data/``，跑完在 10 秒內。
"""

from __future__ import annotations

import math
import pickle
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from trendseg import stage1, train_data  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import LABEL_ORDER, day_labels_from_segments, evaluate_window  # noqa: E402
import predict_stage1  # noqa: E402  （scripts/predict_stage1.py）

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


# --------------------------------------------------------------------------- #
# 合成資料
# --------------------------------------------------------------------------- #
W = 30
N_FEATURES = stage1.N_FEATURES
#: 每天一個標籤：前 10 天 up、中 10 天 down、後 10 天 range。
LABELS = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)


def make_ds(n_windows: int = 2, seed: int = 11) -> dict:
    """造一個 build_dataset() 形狀的迷你資料集（無檔名、無 meta 依賴）。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_windows, W, N_FEATURES)).astype(np.float32)
    y_dir = np.stack([LABELS] * n_windows).astype(np.int64)
    # 遮罩：頭 2 天與尾 2 天不計 loss（模擬 min_len / ignore band 的效果）。
    mask = np.ones((n_windows, W), dtype=np.float32)
    mask[:, :2] = 0.0
    mask[:, -2:] = 0.0
    y_bnd = np.stack([train_data.boundary_target(row) for row in y_dir])
    return {
        "X": X,
        "y_dir": y_dir,
        "y_bnd": np.ascontiguousarray(y_bnd, dtype=np.float32),
        "mask": mask,
        "fund": np.asarray(["AAA"] * n_windows, dtype="<U8"),
        "window_key": np.asarray([f"AAA_2020010{i}_2021010{i}" for i in range(n_windows)]),
        "start_pos": np.zeros(n_windows, dtype=np.int64),
        "meta": {"funds": ["AAA"], "window": W, "stride": 20},
    }


def gold_frame(labels, index) -> pd.DataFrame:
    """逐日標籤 → 7 欄金標表（一段一列，含頭含尾）。"""
    rows = []
    start = 0
    for pos in range(1, len(labels) + 1):
        if pos == len(labels) or labels[pos] != labels[start]:
            rows.append(
                {
                    "start_date": index[start],
                    "end_date": index[pos - 1],
                    "label": LABEL_ORDER[int(labels[start])],
                    "scale": "main",
                }
            )
            start = pos
    return pd.DataFrame(rows)


class StubModel:
    """假模型：固定機率、可指定 ``classes_``（用來驗證欄序映射）。"""

    def __init__(self, classes, probs):
        self.classes_ = np.asarray(classes, dtype=np.int64)
        self._probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, x):
        return np.tile(self._probs, (len(x), 1))


CFG = {"scale": {"main": {"min_len": 10}}, "labeling": {"ignore_band_days": 3}}


# --------------------------------------------------------------------------- #
# 1. direction_rows：攤平、遮罩、不跨窗
# --------------------------------------------------------------------------- #
def test_direction_rows() -> None:
    ds = make_ds(2)
    X, y, mask = stage1.direction_rows(ds)

    keep = (ds["mask"] > 0.5) & (ds["y_dir"] >= 0)
    n_per_window = int(keep[0].sum())
    check(n_per_window == W - 4, f"每窗應有 {W - 4} 天可訓練，實際 {n_per_window}")
    check(X.shape == (2 * n_per_window, N_FEATURES), f"X 形狀錯：{X.shape}")
    check(y.shape == (2 * n_per_window,), f"y 形狀錯：{y.shape}")
    check(mask.shape == y.shape, "mask 形狀應與 y 相同")
    check(X.dtype == np.float32, f"X dtype 應為 float32，實際 {X.dtype}")
    check(y.dtype == np.int64, f"y dtype 應為 int64，實際 {y.dtype}")
    check(np.all(mask == 1.0), "回傳的 mask 應該全是 1.0（已篩過）")

    # 第一個保留的是第 2 天（前 2 天被遮罩），最後一個是倒數第 3 天。
    check(np.array_equal(X[0], ds["X"][0, 2]), "第一列應是窗口 0 的第 2 天")
    check(np.array_equal(X[-1], ds["X"][1, W - 3]), "最後一列應是窗口 1 的倒數第 3 天")

    # 不跨窗：前 n 列逐位等於窗口 0 的保留下來的那幾天。
    expect0 = ds["X"][0][keep[0]]
    check(np.array_equal(X[:n_per_window], expect0), "窗口 0 的列與原資料不對齊")
    expect1 = ds["X"][1][keep[1]]
    check(np.array_equal(X[n_per_window:], expect1), "窗口 1 的列與原資料不對齊")
    check(np.array_equal(y, np.concatenate([ds["y_dir"][0][keep[0]], ds["y_dir"][1][keep[1]]])),
          "y 的順序與 X 不一致")

    # 未標注（-1）的日子一定要被剔除。
    ds2 = make_ds(1)
    ds2["y_dir"][0, 5] = -1
    X2, y2, _m2 = stage1.direction_rows(ds2)
    check(X2.shape[0] == n_per_window - 1, "-1 的日子沒有被剔除")
    check(not np.any(np.all(X2 == ds["X"][0, 5], axis=1)), "被剔除的那天還在 X 裡")

    # 空資料集不炸。
    empty = {
        "X": np.zeros((0, W, N_FEATURES), dtype=np.float32),
        "y_dir": np.zeros((0, W), dtype=np.int64),
        "mask": np.zeros((0, W), dtype=np.float32),
    }
    Xe, ye, me = stage1.direction_rows(empty)
    check(Xe.shape == (0, N_FEATURES) and ye.shape == (0,) and me.shape == (0,),
          f"空資料集形狀錯：{Xe.shape} {ye.shape}")


# --------------------------------------------------------------------------- #
# 2. boundary_rows：配對特徵、窗尾、不跨窗
# --------------------------------------------------------------------------- #
def test_boundary_rows() -> None:
    ds = make_ds(2)
    Xb, yb = stage1.boundary_rows(ds)

    per_window = W - 1
    check(Xb.shape == (2 * per_window, stage1.PAIR_DIM),
          f"邊界樣本形狀錯：{Xb.shape}")
    check(stage1.PAIR_DIM == 4 * N_FEATURES, "PAIR_DIM 應為 4 * 特徵數")
    check(yb.shape == (2 * per_window,), f"邊界標籤形狀錯：{yb.shape}")
    check(yb.dtype == np.int64, f"邊界標籤 dtype 應為 int64，實際 {yb.dtype}")

    # 第一列 = 窗口 0 的 t=0：x_0, x_1, x1-x0, |x1-x0|
    x0, x1 = ds["X"][0, 0], ds["X"][0, 1]
    expect_first = np.concatenate([x0, x1, x1 - x0, np.abs(x1 - x0)])
    check(np.allclose(Xb[0], expect_first, atol=1e-6), "第一列的配對特徵算錯")

    # 窗尾最後一點（t=W-1）不產生樣本：最後一列落在窗口 1 的 t=W-2。
    xa, xb = ds["X"][1, W - 2], ds["X"][1, W - 1]
    expect_last = np.concatenate([xa, xb, xb - xa, np.abs(xb - xa)])
    check(np.allclose(Xb[-1], expect_last, atol=1e-6), "最後一列的配對特徵算錯")

    # 不跨窗：第 per_window-1 列仍是窗口 0 的尾端，第 per_window 列是窗口 1 的 t=0。
    check(np.allclose(Xb[per_window - 1, :N_FEATURES], ds["X"][0, W - 2], atol=1e-6),
          "窗口 0 的倒數第二列不對")
    check(np.allclose(Xb[per_window, :N_FEATURES], ds["X"][1, 0], atol=1e-6),
          "窗口交界處混用了兩個窗口的天（跨窗洩漏）")

    # 標籤與 train_data.boundary_target 一致；只有 2 個切點。
    check(np.array_equal(yb, np.concatenate([ds["y_bnd"][0], ds["y_bnd"][1]])),
          "邊界標籤與 y_bnd 不一致")
    check(int(yb.sum()) == 4, f"兩個窗口各 2 個切點，實際 {int(yb.sum())}")

    # y_bnd=-1（未標注）不產生樣本。
    ds2 = make_ds(1)
    ds2["y_bnd"][0, 3] = -1.0
    Xb2, yb2 = stage1.boundary_rows(ds2)
    check(Xb2.shape[0] == per_window - 1, "-1 的邊界位置沒有被剔除")

    # W=1 的退化情況。
    tiny = {
        "X": np.zeros((1, 1, N_FEATURES), dtype=np.float32),
        "y_bnd": np.zeros((1, 0), dtype=np.float32),
    }
    Xt, yt = stage1.boundary_rows(tiny)
    check(Xt.shape == (0, stage1.PAIR_DIM) and yt.shape == (0,), "W=1 應回空樣本")


# --------------------------------------------------------------------------- #
# 3. subset_dataset：只用 train 標的
# --------------------------------------------------------------------------- #
def test_subset_dataset() -> None:
    ds = make_ds(3)
    ds["fund"] = np.asarray(["AAA", "BBB", "AAA"], dtype="<U8")
    sub = stage1.subset_dataset(ds, ["aaa "])
    check(sub["X"].shape[0] == 2, f"應留 2 個樣本，實際 {sub['X'].shape[0]}")
    check(sorted(sub["fund"].tolist()) == ["AAA", "AAA"], f"標的篩選錯：{sub['fund']}")
    check(sub["meta"]["funds"] == ["AAA"], "meta.funds 未更新")
    check(ds["X"].shape[0] == 3, "subset_dataset 不應改動原 ds")

    none = stage1.subset_dataset(ds, ["ZZZ"])
    check(none["X"].shape[0] == 0, "沒有匹配標的時應回空資料集")


# --------------------------------------------------------------------------- #
# 4. predict_window_probs：形狀與欄序
# --------------------------------------------------------------------------- #
def test_predict_window_probs() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(W, N_FEATURES)).astype(np.float32)

    models = {
        "direction": StubModel([0, 1, 2], [0.2, 0.3, 0.5]),
        "boundary": StubModel([0, 1], [0.7, 0.3]),
    }
    dir_probs, bnd_probs = stage1.predict_window_probs(models, x)
    check(dir_probs.shape == (W, 3), f"dir_probs 形狀錯：{dir_probs.shape}")
    check(bnd_probs.shape == (W - 1,), f"bnd_probs 形狀錯：{bnd_probs.shape}")
    check(np.allclose(dir_probs[0], [0.2, 0.3, 0.5]), "方向欄序不是 0=up 1=down 2=range")
    check(np.allclose(bnd_probs, 0.3), "邊界機率應取 classes_==1 的那一欄")
    check(np.allclose(dir_probs.sum(axis=1), 1.0), "方向機率每列應加總為 1")

    # 訓練集缺 up 這一類：classes_=[1,2]，機率必須補回固定欄序（欄 0 = 0）。
    models_missing = {
        "direction": StubModel([1, 2], [0.25, 0.75]),
        "boundary": StubModel([1], [1.0]),
    }
    d2, b2 = stage1.predict_window_probs(models_missing, x)
    check(np.allclose(d2[:, 0], 0.0), "缺類時欄 0（up）應為 0")
    check(np.allclose(d2[:, 1], 0.25) and np.allclose(d2[:, 2], 0.75),
          "缺類時欄位映射錯誤")
    check(np.allclose(b2, 1.0), "邊界模型只有 classes_=[1] 時應全為 1")

    # 邊界模型只有 classes_=[0]（訓練集沒有任何切點）→ 全 0。
    models_no_boundary = {
        "direction": StubModel([0, 1, 2], [1 / 3, 1 / 3, 1 / 3]),
        "boundary": StubModel([0], [1.0]),
    }
    _d3, b3 = stage1.predict_window_probs(models_no_boundary, x)
    check(np.allclose(b3, 0.0), "沒有切點類別時邊界機率應為 0")

    # 退化長度。
    d1, b1 = stage1.predict_window_probs(models, x[:1])
    check(d1.shape == (1, 3) and b1.shape == (0,), "W=1 時應無邊界樣本")
    d0, b0 = stage1.predict_window_probs(models, x[:0])
    check(d0.shape == (0, 3) and b0.shape == (0,), "W=0 時應回空陣列")


# --------------------------------------------------------------------------- #
# 5. decode_segments 能吃 Stage 1 的機率（含 boundary_probs）
# --------------------------------------------------------------------------- #
def test_decode_roundtrip() -> None:
    index = pd.bdate_range("2020-01-02", periods=W)
    # 一天一列、機率幾乎確定 → DP 應該抓回三段（10/10/10）。
    probs = np.zeros((W, 3), dtype=np.float64)
    for t in range(W):
        probs[t, LABELS[t]] = 0.9
        probs[t, (LABELS[t] + 1) % 3] = 0.1

    models = {
        "direction": StubModel([0, 1, 2], [0.9, 0.1, 0.0]),
        "boundary": StubModel([0, 1], [0.99, 0.01]),
    }
    _dp, _bp = stage1.predict_window_probs(models, np.zeros((W, N_FEATURES), np.float32))

    segs = decode_segments(probs, index, CFG)
    check(len(segs) == 3, f"應切出 3 段，實際 {len(segs)}")
    check(segs[0][0] == index[0] and segs[-1][1] == index[-1], "段未鋪滿整個 index")
    check([s[2] for s in segs] == ["up", "down", "range"], f"方向解錯：{segs}")
    check(all(s[0] <= s[1] for s in segs), "段起訖顛倒")

    # 加上邊界機率（只在真正的切點給高機率）也能解，且結果不變。
    bnd = np.full(W - 1, 0.01)
    bnd[9] = 0.99
    bnd[19] = 0.99
    segs_b = decode_segments(probs, index, CFG, bnd)
    check([s[2] for s in segs_b] == ["up", "down", "range"], "帶 boundary_probs 解錯")
    check(np.array_equal(day_labels_from_segments(segs, index),
                         day_labels_from_segments(segs_b, index)),
          "boundary_probs 不該改變這麼明確的三段結果")

    # 解出來的段再展開成逐日標籤，必須等於原標籤。
    check(np.array_equal(day_labels_from_segments(segs, index), LABELS),
          "段 → 逐日標籤不能還原原本的標籤")


# --------------------------------------------------------------------------- #
# 6. train_stage1：tiny max_iter 能 fit，且分數算得出來
# --------------------------------------------------------------------------- #
def test_train_stage1() -> None:
    train = make_ds(2, seed=5)
    test = make_ds(1, seed=6)
    models = stage1.train_stage1(train, {"stage1": {"max_iter": 5}})

    check(set(models) >= {"direction", "boundary", "features"}, "回傳值缺少必要鍵")
    check(models["features"] == list(train_data.FEATURE_NAMES), "features 順序不對")
    check(models["params"]["max_iter"] == 5, "max_iter 覆寫沒生效")
    check(models["n_rows"]["direction"] == 2 * (W - 4),
          f"方向訓練列數錯：{models['n_rows']['direction']}")
    check(models["n_rows"]["boundary"] == 2 * (W - 1),
          f"邊界訓練列數錯：{models['n_rows']['boundary']}")
    check(not any(models["degenerate"].values()), f"不該退化：{models['degenerate']}")
    check(len(models["direction"].classes_) == 3, "方向模型應有 3 類")
    check(len(models["boundary"].classes_) == 2, "邊界模型應有 2 類")

    x_win = test["X"][0].astype(np.float32)
    dir_probs, bnd_probs = stage1.predict_window_probs(models, x_win)
    check(dir_probs.shape == (W, 3) and bnd_probs.shape == (W - 1,),
          f"預測形狀錯：{dir_probs.shape} {bnd_probs.shape}")
    check(np.allclose(dir_probs.sum(axis=1), 1.0), "fit 後的方向機率每列應加總 1")

    # 解碼 + 評分（用合成金標）→ micro F1 必須是有限數。
    index = pd.bdate_range("2021-01-04", periods=W)
    segs = decode_segments(dir_probs, index, CFG, bnd_probs)
    res = evaluate_window(index, segs, gold_frame(LABELS, index), CFG)
    check(res["n_days"] == W, "evaluate_window 的 n_days 不對")
    check(res["gold_segments_count"] == 3, f"金標段數應為 3，實際 {res['gold_segments_count']}")
    check(res["f1"] is not None and math.isfinite(float(res["f1"])),
          f"fit 後 F1 應可計算，實際 {res['f1']}")

    # 空資料集不該讓 train_stage1 炸掉（退回常數模型）。
    empty = stage1.subset_dataset(train, ["ZZZ"])
    degenerate = stage1.train_stage1(empty, {"stage1": {"max_iter": 5}})
    check(all(degenerate["degenerate"].values()), "空資料集應標記為退化模型")
    d_e, b_e = stage1.predict_window_probs(degenerate, x_win)
    check(d_e.shape == (W, 3) and b_e.shape == (W - 1,), "退化模型也要能回預測")


# --------------------------------------------------------------------------- #
# 7. 不引入禁用套件
# --------------------------------------------------------------------------- #
def test_no_torch() -> None:
    check("torch" not in sys.modules, "stage1 不該 import torch")


# --------------------------------------------------------------------------- #
# 8. save_model / load_model：round-trip 與自動建目錄
# --------------------------------------------------------------------------- #
def _trained_models() -> dict:
    """小模型（max_iter=5）；真 HGB，不是 stub。"""
    return stage1.train_stage1(make_ds(2, seed=5), {"stage1": {"max_iter": 5}})


def test_model_io() -> None:
    models = _trained_models()
    x_win = make_ds(1, seed=7)["X"][0].astype(np.float32)
    dir0, bnd0 = stage1.predict_window_probs(models, x_win)

    check(stage1.DEFAULT_MODEL_PATH == "artifacts/stage1_model.pkl",
          f"預設模型路徑常數不對：{stage1.DEFAULT_MODEL_PATH}")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested" / "deeper" / "model.pkl"
        out = stage1.save_model(
            models,
            path,
            window=W,
            stride=5,
            train_instruments=["AAA", "BBB"],
            n_train_samples=42,
        )
        check(out.is_file(), f"save_model 沒有寫出檔案：{out}")
        check(out.parent.is_dir(), "save_model 應自動建立上層目錄")

        blob = pickle.loads(out.read_bytes())
        check(isinstance(blob, dict) and blob.get("version") == stage1.MODEL_VERSION,
              f"模型檔 version 不對：{blob.get('version') if isinstance(blob, dict) else blob}")
        meta = blob.get("meta") or {}
        required = {"features", "window", "stride", "trained_at", "train_instruments",
                    "n_train_samples"}
        check(required <= set(meta), f"meta 缺少欄位：{sorted(required - set(meta))}")
        check(meta["features"] == list(train_data.FEATURE_NAMES), "meta.features 不是特徵名")
        check(meta["window"] == W and meta["stride"] == 5,
              f"meta 的 window/stride 錯：{meta['window']}/{meta['stride']}")
        check(meta["train_instruments"] == ["AAA", "BBB"], "meta.train_instruments 錯")
        check(meta["n_train_samples"] == 42, "meta.n_train_samples 錯")
        try:
            datetime.fromisoformat(meta["trained_at"])
            iso_ok = True
        except (TypeError, ValueError):
            iso_ok = False
        check(iso_ok, f"meta.trained_at 不是 ISO 字串：{meta['trained_at']!r}")

        loaded = stage1.load_model(path)
        check(loaded["version"] == stage1.MODEL_VERSION, "load_model 的 version 不對")
        dir1, bnd1 = stage1.predict_window_probs(loaded, x_win)
        check(np.array_equal(dir1, dir0), "存讀後方向機率沒有逐位相同")
        check(np.array_equal(bnd1, bnd0), "存讀後邊界機率沒有逐位相同")


# --------------------------------------------------------------------------- #
# 9. load_model：壞檔 / 錯 version 一律 ValueError
# --------------------------------------------------------------------------- #
def _raises(exc_type, fn) -> bool:
    try:
        fn()
    except exc_type:
        return True
    except Exception:  # noqa: BLE001 - 丟錯型別也算失敗
        return False
    return False


def test_model_io_errors() -> None:
    models = _trained_models()

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        # 內容不是 dict。
        not_dict = tmpdir / "list.pkl"
        not_dict.write_bytes(pickle.dumps([1, 2, 3]))
        check(_raises(ValueError, lambda: stage1.load_model(not_dict)),
              "load_model 對「不是 dict」的內容應丟 ValueError")

        # version 不認得。
        bad_ver = tmpdir / "bad_version.pkl"
        bad_ver.write_bytes(
            pickle.dumps(
                {
                    "version": 999,
                    "direction": models["direction"],
                    "boundary": models["boundary"],
                    "meta": {"features": list(train_data.FEATURE_NAMES), "window": W,
                             "stride": 20, "trained_at": "2026-01-01T00:00:00",
                             "train_instruments": [], "n_train_samples": 0},
                }
            )
        )
        check(_raises(ValueError, lambda: stage1.load_model(bad_ver)),
              "load_model 對錯 version 應丟 ValueError")

        # 缺 boundary 模型。
        no_bnd = tmpdir / "no_boundary.pkl"
        no_bnd.write_bytes(pickle.dumps({"version": stage1.MODEL_VERSION,
                                         "direction": models["direction"]}))
        check(_raises(ValueError, lambda: stage1.load_model(no_bnd)),
              "load_model 對缺 boundary 的模型檔應丟 ValueError")

        # 不是 pickle（壞檔）。
        garbage = tmpdir / "garbage.pkl"
        garbage.write_bytes(b"not-a-pickle\x00\x01")
        check(_raises(ValueError, lambda: stage1.load_model(garbage)),
              "load_model 對壞檔應丟 ValueError（不是 FileNotFoundError）")

        # 檔案不存在。
        check(_raises(FileNotFoundError,
                      lambda: stage1.load_model(tmpdir / "missing.pkl")),
              "load_model 對不存在的檔案應丟 FileNotFoundError")


# --------------------------------------------------------------------------- #
# 10. predict_stage1：未標注窗口 → 段表（合成資料）
# --------------------------------------------------------------------------- #
def make_nav(days: int = 80, seed: int = 13) -> pd.DataFrame:
    """合成淨值（index=交易日、columns 至少含 nav）。"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.01, size=days)
    nav = 10.0 * np.cumprod(1.0 + ret)
    index = pd.bdate_range("2021-01-04", periods=days)
    return pd.DataFrame({"nav": nav, "log_nav": np.log(nav)}, index=index)


def test_predict_window_smoke() -> None:
    models = _trained_models()
    nav_df = make_nav(80)
    res = predict_stage1.predict_window(models, nav_df, CFG)

    segs = res["segments"]
    check(len(segs) > 0, "合成窗口上應該解出至少一段")
    labels = [s[2] for s in segs]
    check(set(labels) <= set(predict_stage1.LABELS), f"段內標籤不合法：{set(labels)}")
    check(res["segments"][0][0] == res["index"][0]
          and res["segments"][-1][1] == res["index"][-1],
          "段清單沒有鋪滿整個 index")
    check(len(res["rows"]) == len(segs), "rows 筆數與 segments 不一致")
    check(all(r["span_days"] >= 1 for r in res["rows"]), "span_days 應 >= 1")
    check(sum(r["span_days"] for r in res["rows"]) == len(nav_df),
          f"span_days 總和 {sum(r['span_days'] for r in res['rows'])} 不等於交易日數 {len(nav_df)}")
    check(set(res["thresholds"]) == {"min_len", "switch_penalty",
                                     "range_stay_bonus", "boundary_weight"},
          f"thresholds 欄位不對：{sorted(res['thresholds'])}")
    check(res["thresholds"]["min_len"] == CFG["scale"]["main"]["min_len"],
          "印出來的 min_len 不是 decode 實際用的值")

    # 短窗口（< 一個切片）也能跑：既有程式碼退化為「整窗一片」。
    short = predict_stage1.predict_window(models, make_nav(45, seed=17), CFG)
    check(len(short["rows"]) > 0, "短窗口（45 天）也應該出段")
    check(short["n_uncovered"] == 0, f"45 天單片應全部覆蓋，實際 {short['n_uncovered']}")
    check(isinstance(res["n_uncovered"], int), "n_uncovered 應為 int（尾端未覆蓋天數）")

    # window 字串解析。
    fund, start, end = predict_stage1.parse_window("001092_20191201_20220331")
    check(fund == "001092" and start == date(2019, 12, 1) and end == date(2022, 3, 31),
          f"parse_window 解析錯：{fund} {start} {end}")
    check(_raises(ValueError, lambda: predict_stage1.parse_window("001092_2019")),
          "parse_window 對格式錯誤應丟 ValueError")
    check(_raises(ValueError, lambda: predict_stage1.parse_window("001092_20220331_20191201")),
          "parse_window 對起晚於迄應丟 ValueError")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    tests = [
        ("direction_rows", test_direction_rows),
        ("boundary_rows", test_boundary_rows),
        ("subset_dataset", test_subset_dataset),
        ("predict_window_probs", test_predict_window_probs),
        ("decode_roundtrip", test_decode_roundtrip),
        ("train_stage1", test_train_stage1),
        ("no_torch", test_no_torch),
        ("model_io", test_model_io),
        ("model_io_errors", test_model_io_errors),
        ("predict_window_smoke", test_predict_window_smoke),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok   {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - 例外也要算一個失敗
            failed += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")

    print()
    if failed:
        print(f"FAILED: {failed} test(s), {CHECKS} checks")
        return 1
    print(f"ALL PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
