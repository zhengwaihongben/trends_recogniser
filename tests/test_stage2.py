"""Stage 2（純 numpy CNN）實測腳本的自我檢查（純 Python 收集器，不是 pytest）。

跑法::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 tests\\test_stage2.py

全部用合成小資料（N=8、W=60、F=8、2 檔），不載入 data/ 下任何標注、不寫
docs/ 或 artifacts/；唯一會寫檔的是 ``merge_runs`` 的 tempfile 檢查。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import evaluate_window  # noqa: E402
from trendseg.model import PARAM_KEYS, forward, init_params, param_norm, softmax  # noqa: E402
from trendseg.train import TrainConfig, train_loop  # noqa: E402
from trendseg.train_data import FEATURE_NAMES as _FN  # noqa: E402

F = len(_FN)

# ``scripts/run_stage2.py`` 不是套件的一部分，用 importlib 直接載入模組。
_SPEC = importlib.util.spec_from_file_location(
    "run_stage2", ROOT / "scripts" / "run_stage2.py"
)
stage2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stage2)

CHECKS: list[tuple[str, callable]] = []

CFG = {
    "training": {"window": 60, "stride": 20, "zscore_mode": "slice", "causal_lookback": 250},
    "scale": {"main": {"min_len": 2, "warn_len": 5}},
    "labeling": {"ignore_band_days": 2},
    "decode": {"switch_penalty": 0.0, "boundary_weight": 1.0, "range_stay_bonus": 0.0},
    "train": {"epochs": 40, "lr": 0.001, "batch_size": 16, "weight_decay": 0.0001,
              "patience": 8, "seed": 0},
    "model": {"hidden": 32, "class_weight": [1.0, 1.0, 1.0], "bnd_weight": 0.3},
}


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# 合成資料
# --------------------------------------------------------------------------- #
def _nav_frame(n_days: int = 130, seed: int = 0) -> pd.DataFrame:
    """造一段遞增交易日的 NAV（正值、有波動），features() 可直接吃。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=int(n_days))
    ret = rng.normal(0.0005, 0.01, size=int(n_days))
    nav = 1.0 * np.exp(np.cumsum(ret))
    return pd.DataFrame({"nav": nav}, index=idx)


def _tiny_ds(n=8, w=60, f=8, seed=0) -> dict:
    """形狀與 train_data.build_dataset() 相同的合成資料集（2 檔基金）。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, w, f)).astype(np.float32)
    y_dir = rng.integers(0, 3, size=(n, w)).astype(np.int64)
    y_bnd = rng.uniform(0.0, 1.0, size=(n, w - 1)).astype(np.float32)
    mask = np.ones((n, w), dtype=np.float32)
    fund = np.asarray([("F0" if i % 2 == 0 else "F1") for i in range(n)], dtype="<U8")
    key = np.asarray([f"{fund[i]}_w{i}" for i in range(n)], dtype="<U64")
    return {
        "X": X,
        "y_dir": y_dir,
        "y_bnd": y_bnd,
        "mask": mask,
        "fund": fund,
        "window_key": key,
        "start_pos": np.zeros(n, dtype=np.int64),
        "meta": {"funds": ["F0", "F1"], "n_windows": 2, "window": w,
                 "features": [f"f{i}" for i in range(f)]},
    }


def _params(f=F, hidden=8, seed=0) -> dict:
    return init_params(np.random.default_rng(seed), f, hidden=hidden)


def _biased_params(dir_bias=20.0, bnd_bias=20.0, f=F, hidden=8) -> dict:
    """把兩顆頭推到極端：方向永遠 class 0、邊界永遠 ~1。"""
    params = _params(f=f, hidden=hidden)
    params["dir_b"] = np.asarray([dir_bias, -dir_bias, -dir_bias], dtype=np.float32)
    params["bnd_b"] = np.asarray([bnd_bias], dtype=np.float32)
    return params


def _gold_df(index, cuts=(20, 40)) -> pd.DataFrame:
    """把 index 切成 cuts 給定的三段金標（up / down / range）。"""
    n = len(index)
    bounds = [0] + [int(c) for c in cuts] + [n - 1]
    labels = ["up", "down", "range"]
    rows = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        rows.append(
            {"start_date": index[a], "end_date": index[b],
             "label": labels[i % len(labels)], "scale": "main"}
        )
    return pd.DataFrame(rows)


def _pos(index, ts) -> int:
    return int(np.asarray(index).tolist().index(pd.Timestamp(ts)))


def _run_payload() -> dict:
    """用合成資料組一份 payload（schema 檢查用）。"""
    ds = _tiny_ds()
    tcfg = TrainConfig(epochs=2, lr=0.01, batch_size=4, hidden=8, seed=0)
    index = _nav_frame(60).index
    gold = _gold_df(index, cuts=(20, 40))
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    row = stage2._row("dir_only", type("E", (), {"fund": "F0", "path": Path("F0_w0")})(),
                      index, evaluate_window(index, segs, gold, CFG))
    rows = [row, dict(row, fund="F1", window="F1_w1")]
    block = stage2.split_block(
        {name: {"rows": rows, "failed": []} for name in stage2.SETTING_NAMES},
        ["F0", "F1"],
    )
    return stage2.build_payload(
        mode="slice", seed=0, tcfg=tcfg, hidden=8, cfg=CFG,
        dataset_info={"n_samples": 8, "window": 60, "n_features": 8,
                      "n_windows": 2, "skipped": [], "truncated": [],
                      "zscore_mode": "slice", "causal_lookback": 250},
        train_ds=ds, split={"train": ["F0"], "dev": ["F1"], "test": ["F2"]},
        per_split={"test": block, "dev": block, "train": None},
        model_path=None, elapsed_s=1.5, stop_reason="epochs",
        best_loss=0.5, n_steps=10, history=[{"epoch": 1, "loss": 0.6, "steps": 5}],
    )


# --------------------------------------------------------------------------- #
# A. forward / softmax / sigmoid
# --------------------------------------------------------------------------- #
@check("forward 形狀 (B,T,3) 與 (B,T-1)")
def check_forward_shapes():
    params = _params()
    X = np.random.default_rng(1).standard_normal((3, 17, F)).astype(np.float32)
    d, b = forward(params, X)
    assert d.shape == (3, 17, 3), d.shape
    assert b.shape == (3, 16), b.shape
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(b))


@check("forward T=1 時 bnd_logits 為 (B,0)")
def check_forward_t1():
    d, b = forward(_params(), np.zeros((2, 1, F), dtype=np.float32))
    assert d.shape == (2, 1, 3), d.shape
    assert b.shape == (2, 0), b.shape


@check("softmax 每列和為 1、全為正")
def check_softmax():
    logits = np.random.default_rng(2).standard_normal((4, 5, 3)) * 5
    p = softmax(logits)
    assert np.all(p > 0) and np.all(p <= 1)
    assert np.allclose(p.sum(axis=-1), 1.0, atol=1e-6)


@check("sigmoid 單調、值域 (0,1)、極端值不溢位")
def check_sigmoid():
    z = np.asarray([-800.0, -2.0, 0.0, 2.0, 800.0])
    s = stage2._sigmoid(z)
    assert np.all(np.isfinite(s)), s
    assert np.all((s >= 0) & (s <= 1)), s
    assert np.all(np.diff(s) > 0), s
    assert abs(s[2] - 0.5) < 1e-9
    assert s[0] < 1e-6 and s[-1] > 1 - 1e-6


# --------------------------------------------------------------------------- #
# B. 推論切片（尾巴補片）
# --------------------------------------------------------------------------- #
@check("inference_slices：n_days < W 時退化成整窗一片")
def check_slices_short():
    assert stage2.inference_slices(30, 250, 20) == [(0, 30)]


@check("inference_slices：n_days == W 時只有一片")
def check_slices_equal():
    assert stage2.inference_slices(60, 60, 20) == [(0, 60)]


@check("inference_slices：尾端補一片貼齊 n_days")
def check_slices_tail():
    sl = stage2.inference_slices(500, 250, 20)
    assert sl[-1] == (250, 500), sl[-1]
    assert all(b - a == 250 for a, b in sl), sl


@check("inference_slices：每一天都被至少一片覆蓋")
def check_slices_cover():
    for n in (60, 125, 249, 250, 251, 333, 566, 1000):
        sl = stage2.inference_slices(n, 250, 20)
        covered = set()
        for a, b in sl:
            covered.update(range(a, b))
        assert covered == set(range(n)), f"n={n} 缺 {sorted(set(range(n)) - covered)[:5]}"


@check("inference_slices：切片遞增、不越界、無重複")
def check_slices_order():
    sl = stage2.inference_slices(566, 250, 20)
    assert sl == sorted(sl)
    assert len(set(sl)) == len(sl)
    assert sl[0][0] == 0 and sl[-1][1] == 566
    assert all(0 <= a < b <= 566 for a, b in sl)


# --------------------------------------------------------------------------- #
# C. window_probs
# --------------------------------------------------------------------------- #
@check("window_probs 形狀 (T,3) / (T-1,) 且有限")
def check_wp_shapes():
    nav = _nav_frame(130)
    d, b = stage2.window_probs(_params(), nav, CFG)
    assert d.shape == (130, 3), d.shape
    assert b.shape == (129,), b.shape
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(b))


@check("window_probs 每日方向機率正規化")
def check_wp_normalized():
    d, _ = stage2.window_probs(_params(), _nav_frame(130), CFG)
    assert np.allclose(d.sum(axis=1), 1.0, atol=1e-9), d.sum(axis=1)


@check("window_probs 尾端每一天都有切片預測（方向頭偏壓會反映到最後一天）")
def check_wp_tail_direction():
    nav = _nav_frame(130)  # W=60,S=20 → 標準切片到 120，尾端補 (70,130)
    d, _ = stage2.window_probs(_biased_params(), nav, CFG)
    assert np.all(np.argmax(d, axis=1) == 0), "尾端仍有天數沒被任何切片覆蓋"


@check("window_probs 尾端邊界也有機率（偏壓後全部 > 0.9）")
def check_wp_tail_boundary():
    _, b = stage2.window_probs(_biased_params(), _nav_frame(130), CFG)
    assert b[-1] > 0.9, f"最後一個邊界機率 {b[-1]!r} 太低（尾端沒補片？）"
    assert b.min() > 0.9, b.min()


@check("window_probs causal 模式形狀正確、有限、正規化")
def check_wp_causal():
    cfg = json.loads(json.dumps(CFG))
    cfg["training"]["zscore_mode"] = "causal"
    d, b = stage2.window_probs(_params(), _nav_frame(130, seed=3), cfg)
    assert d.shape == (130, 3) and b.shape == (129,)
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(b))
    assert np.allclose(d.sum(axis=1), 1.0, atol=1e-9)


@check("window_probs 短窗（T<W）與 T=1 都不炸")
def check_wp_short():
    d, b = stage2.window_probs(_params(), _nav_frame(40), CFG)
    assert d.shape == (40, 3) and b.shape == (39,)
    d1, b1 = stage2.window_probs(_params(), _nav_frame(1), CFG)
    assert d1.shape == (1, 3) and b1.shape == (0,), (d1.shape, b1.shape)


@check("window_probs 同輸入重跑結果一致（推論無隨機性）")
def check_wp_deterministic():
    params = _params(seed=4)
    nav = _nav_frame(130, seed=5)
    d1, b1 = stage2.window_probs(params, nav, CFG)
    d2, b2 = stage2.window_probs(params, nav, CFG)
    assert np.array_equal(d1, d2) and np.array_equal(b1, b2)


# --------------------------------------------------------------------------- #
# D. 解碼 / 評估
# --------------------------------------------------------------------------- #
@check("decode_segments 鋪滿整個 index、相鄰標籤不同")
def check_decode_full():
    index = _nav_frame(60).index
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    assert segs, "均勻機率竟然解不出任何段"
    assert segs[0][0] == index[0] and segs[-1][1] == index[-1]
    for (s1, e1, l1), (s2, e2, l2) in zip(segs, segs[1:]):
        assert _pos(index, e1) + 1 == _pos(index, s2), (e1, s2)
        assert l1 != l2, (l1, l2)
    assert len(segs) >= 1


@check("decode_segments T=0 回 []、T=1 回一段")
def check_decode_degenerate():
    index = _nav_frame(60).index
    assert decode_segments(np.zeros((0, 3)), index[:0], CFG) == []
    one = decode_segments(np.asarray([[0.2, 0.3, 0.5]]), index[:1], CFG)
    assert len(one) == 1 and one[0][0] == index[0] and one[0][1] == index[0], one


@check("evaluate_window 回傳 micro 需要的欄位")
def check_eval_fields():
    index = _nav_frame(60).index
    gold = _gold_df(index)
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    res = evaluate_window(index, segs, gold, CFG)
    for key in ("tp", "fp", "fn", "precision", "recall", "f1", "count_ratio",
                "pred_segments_count", "gold_segments_count", "direction", "n_days"):
        assert key in res, f"evaluate_window 缺 {key}"
    assert res["n_days"] == 60
    assert isinstance(res["direction"], dict) and "rate" in res["direction"]


@check("evaluate_window：預測等於金標時 F1=1、count_ratio=1、dir=1")
def check_eval_perfect():
    index = _nav_frame(60).index
    gold = _gold_df(index, cuts=(20, 40))
    segs = [
        (index[0], index[19], "up"),
        (index[20], index[39], "down"),
        (index[40], index[59], "range"),
    ]
    res = evaluate_window(index, segs, gold, CFG)
    assert abs(res["f1"] - 1.0) < 1e-12, res["f1"]
    assert abs(res["count_ratio"] - 1.0) < 1e-12, res["count_ratio"]
    assert abs(res["direction"]["rate"] - 1.0) < 1e-12, res["direction"]


@check("_summarize 回傳 Stage 1 同款欄位")
def check_summarize_keys():
    index = _nav_frame(60).index
    gold = _gold_df(index)
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    row = stage2._row("dir_only", type("E", (), {"fund": "F0", "path": Path("w")})(),
                      index, evaluate_window(index, segs, gold, CFG))
    s = stage2._summarize([row, dict(row)])
    micro = s["micro"]
    for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
        assert key in micro, f"micro 缺 {key}"
    for key in ("median_f1", "median_direction_rate", "median_count_ratio",
                "windows", "windows_ge_0_6"):
        assert key in s, f"summary 缺 {key}"
    assert s["windows"] == 2


@check("split_block：funds/windows/n_boundaries/settings(3) 齊全")
def check_split_block():
    index = _nav_frame(60).index
    gold = _gold_df(index)
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    row = stage2._row("dir_only", type("E", (), {"fund": "F0", "path": Path("w")})(),
                      index, evaluate_window(index, segs, gold, CFG))
    block = stage2.split_block(
        {n: {"rows": [row], "failed": []} for n in stage2.SETTING_NAMES}, ["F0"]
    )
    assert block["funds"] == ["F0"]
    assert block["windows"] == 1
    assert block["n_boundaries"] == int(row["n_gold_segments"]) - 1, block["n_boundaries"]
    assert set(block["settings"]) == set(stage2.SETTING_NAMES)
    assert "summary" in block["settings"]["dir_only"]
    assert set(block["per_fund"]) == {"F0"}, block["per_fund"]
    assert "micro" in block["per_fund"]["F0"]["dir_only"]


@check("split_block 逐檔彙總：每檔的 windows 加總等於總 windows")
def check_split_block_per_fund():
    index = _nav_frame(60).index
    gold = _gold_df(index)
    segs = decode_segments(np.full((60, 3), 1.0 / 3.0), index, CFG)
    rows = [
        stage2._row("dir_only", type("E", (), {"fund": f, "path": Path(f"w{i}")})(),
                    index, evaluate_window(index, segs, gold, CFG))
        for i, f in enumerate(["F0", "F0", "F1"])
    ]
    block = stage2.split_block(
        {n: {"rows": rows, "failed": []} for n in stage2.SETTING_NAMES}, ["F0", "F1"]
    )
    total = sum(block["per_fund"][f]["dir_only"]["windows"] for f in ("F0", "F1"))
    assert block["windows"] == 3 and total == 3
    assert block["per_fund"]["F0"]["dir_only"]["windows"] == 2


# --------------------------------------------------------------------------- #
# E. 訓練
# --------------------------------------------------------------------------- #
@check("train_loop 2 步：loss 有限、參數有限、參數有動")
def check_train_two_steps():
    ds = _tiny_ds()
    tcfg = TrainConfig(epochs=5, lr=0.01, batch_size=4, weight_decay=0.0001,
                       patience=8, seed=0, hidden=8)
    before = param_norm(init_params(np.random.default_rng(0), 8, hidden=8))
    res = train_loop(ds, tcfg, allow_training=True,
                     log=lambda *a, **k: None, max_steps=2)
    assert res["n_steps"] == 2, res["n_steps"]
    assert np.isfinite(res["best_loss"]) and res["best_loss"] > 0
    for key in PARAM_KEYS:
        assert np.all(np.isfinite(res["params"][key])), f"{key} 出現 NaN/Inf"
        assert res["params"][key].dtype == np.float32
    assert abs(param_norm(res["params"]) - before) > 1e-9


@check("train_loop 同 seed 重跑參數完全一致")
def check_train_deterministic():
    ds = _tiny_ds(seed=1)
    tcfg = TrainConfig(epochs=2, lr=0.01, batch_size=4, weight_decay=0.0,
                       patience=8, seed=3, hidden=8)
    a = train_loop(ds, tcfg, allow_training=True, log=lambda *x, **k: None)
    b = train_loop(ds, tcfg, allow_training=True, log=lambda *x, **k: None)
    for key in PARAM_KEYS:
        assert np.array_equal(a["params"][key], b["params"][key]), f"{key} 不一致"


@check("train_loop 不同 seed 得到不同參數")
def check_train_seed_differs():
    ds = _tiny_ds(seed=2)
    common = dict(epochs=1, lr=0.01, batch_size=8, weight_decay=0.0,
                  patience=8, hidden=8)
    a = train_loop(ds, TrainConfig(seed=0, **common), allow_training=True,
                   log=lambda *x, **k: None)
    b = train_loop(ds, TrainConfig(seed=1, **common), allow_training=True,
                   log=lambda *x, **k: None)
    assert any(not np.array_equal(a["params"][k], b["params"][k]) for k in PARAM_KEYS)


@check("train_loop(allow_training=False) 仍然 raise")
def check_train_guard():
    try:
        train_loop(_tiny_ds(), TrainConfig(epochs=1, hidden=8))
    except RuntimeError:
        return
    raise AssertionError("allow_training=False 竟然沒有 raise")


@check("train_loop 20 步後 best_loss 不差於首個 epoch loss")
def check_train_loss_progress():
    ds = _tiny_ds(n=16, seed=6)
    tcfg = TrainConfig(epochs=4, lr=0.005, batch_size=8, weight_decay=0.0,
                       patience=8, seed=0, hidden=8)
    res = train_loop(ds, tcfg, allow_training=True, log=lambda *x, **k: None)
    losses = [row["loss"] for row in res["history"]]
    assert all(np.isfinite(v) for v in losses), losses
    assert res["best_loss"] <= min(losses), (res["best_loss"], losses)
    assert len(losses) >= 2


# --------------------------------------------------------------------------- #
# F. 資料集子集
# --------------------------------------------------------------------------- #
@check("subset_by_funds 只留指定基金、meta 保留")
def check_subset():
    ds = _tiny_ds()
    out = stage2.subset_by_funds(ds, ["F0"])
    assert out["X"].shape[0] == 4, out["X"].shape
    assert set(str(f) for f in out["fund"]) == {"F0"}
    assert out["window_key"].shape[0] == 4
    assert out["meta"] == ds["meta"], "meta 不該被切"
    assert stage2.subset_by_funds(ds, [])["X"].shape[0] == 0


@check("subset_by_funds 不改變欄位集合")
def check_subset_keys():
    ds = _tiny_ds()
    out = stage2.subset_by_funds(ds, ["F0", "F1"])
    assert set(out) == set(ds)
    for key in ("X", "y_dir", "y_bnd", "mask"):
        assert out[key].shape == ds[key].shape, key


# --------------------------------------------------------------------------- #
# G. JSON schema / merge
# --------------------------------------------------------------------------- #
@check("payload 頂層 schema 齊全")
def check_payload_schema():
    p = _run_payload()
    for key in ("generated_at", "key", "mode", "seed", "config", "hidden", "epochs",
                "n_train_samples", "n_train_windows", "test", "dev", "train",
                "config", "training", "dataset", "elapsed_s"):
        assert key in p, f"payload 缺 {key}"
    assert p["key"].startswith("slice_seed0_"), p["key"]
    assert len(p["key"]) == len("slice_seed0_") + 8
    assert p["hidden"] == 8 and p["epochs"] == 2
    assert p["n_train_samples"] == 8
    assert p["n_train_windows"] == 8  # 合成資料每個樣本一個 window_key
    assert not pd.isna(pd.Timestamp(p["generated_at"]))


@check("payload 的 test 區塊有 funds、n_boundaries、3 個 setting")
def check_payload_test_block():
    p = _run_payload()
    test = p["test"]
    assert test["funds"] == ["F0", "F1"], test["funds"]
    assert isinstance(test["n_boundaries"], int) and test["n_boundaries"] >= 0
    assert set(test["settings"]) == set(stage2.SETTING_NAMES)
    for name in stage2.SETTING_NAMES:
        s = test["settings"][name]["summary"]
        assert "micro" in s and "median_f1" in s, name


@check("payload 的 config 帶出 train/model 超參數")
def check_payload_config():
    p = _run_payload()
    c = p["config"]
    for key in ("epochs", "lr", "batch_size", "weight_decay", "patience",
                "hidden", "window", "stride", "zscore_mode", "causal_lookback"):
        assert key in c, f"config 缺 {key}"
    assert c["zscore_mode"] == "slice"
    assert c["hidden"] == 8


@check("merge_runs：同 key 覆蓋、不同 key 累積、檔案可讀")
def check_merge_runs():
    p = _run_payload()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.json"
        doc1 = stage2.merge_runs(path, p)
        assert doc1["n_runs"] == 1 and doc1["runs"][0]["key"] == p["key"]
        # 換 seed → 累積
        key2 = p["key"].replace("slice_seed0_", "slice_seed1_")
        p2 = dict(p, seed=1, key=key2)
        doc2 = stage2.merge_runs(path, p2)
        assert doc2["n_runs"] == 2, doc2["n_runs"]
        assert set(doc2["runs_by_key"]) == {p["key"], key2}
        # 同 key 重跑 → 覆蓋，不是重複
        doc3 = stage2.merge_runs(path, dict(p, elapsed_s=99.0))
        assert doc3["n_runs"] == 2, doc3["n_runs"]
        assert doc3["runs_by_key"][p["key"]]["elapsed_s"] == 99.0
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk["n_runs"] == 2
        assert on_disk["stage"] == 2


@check("merge_runs：既有檔案壞掉時重建而不是炸掉")
def check_merge_bad_file():
    p = _run_payload()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        doc = stage2.merge_runs(path, p)
        assert doc["n_runs"] == 1, doc["n_runs"]


@check("model_out 未給時的預設檔名含 mode/seed 與 _params.npz")
def check_default_model_name():
    # run_stage2.py 依 `[training].zscore_mode` 命名（config.toml 現為 causal），
    # 這裡只驗命名結構，不寫任何 artifacts。
    from trendseg.dataio import load_config
    from trendseg.train_data import zscore_settings

    mode = zscore_settings(load_config())[0]
    expected = stage2.DEFAULT_ARTIFACT_DIR / f"stage2_{mode}_seed0_params.npz"
    assert expected.name == f"stage2_{mode}_seed0_params.npz"
    assert expected.parent.name == "artifacts"


# --------------------------------------------------------------------------- #
# 收集器
# --------------------------------------------------------------------------- #
def main_checks() -> int:
    total = len(CHECKS)
    passed = 0
    failures = []
    for name, fn in CHECKS:
        print(f"[{passed + len(failures) + 1}/{total}] {name} ... ", end="", flush=True)
        try:
            fn()
        except Exception:
            failures.append(name)
            print("FAIL")
            traceback.print_exc()
        else:
            passed += 1
            print("ok")

    print("-" * 68)
    if failures:
        print(f"FAILED {passed}/{total}")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main_checks())
