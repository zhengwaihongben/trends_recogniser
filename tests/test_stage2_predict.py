"""`scripts/predict_stage2.py` 的自我檢查（純 Python 收集器，不是 pytest）。

跑法::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    $env:PYTHONPATH = (Get-Location).Path
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 tests\\test_stage2_predict.py

端到端用的是真實資料 `001092_20191201_20220331`（`data/labelled/` 或 `data/non_labelled/` 任一）與 config `[training].zscore_mode` 決定的預設模型
`artifacts/stage2_<mode>_seed0_params.npz`（兩者不在時，該幾項會改成 skip 並在輸出
標記，不會把整個測試炸掉）。其餘用合成小資料驗證切片/解碼 plumbing。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_SCRIPTS = ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trendseg.model import init_params  # noqa: E402
from trendseg.train_data import FEATURE_NAMES as _FN  # noqa: E402
from trendseg.dataio import load_config  # noqa: E402
from trendseg.train_data import zscore_settings  # noqa: E402

# ``scripts/predict_stage2.py`` 不是套件的一部分，用 importlib 直接載入模組。
_SPEC = importlib.util.spec_from_file_location(
    "predict_stage2", _SCRIPTS / "predict_stage2.py"
)
predict_stage2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(predict_stage2)

#: 重用來源（用來確認兩支 CLI 真的共用同一套解析，而不是各寫一份）。
from predict_stage1 import parse_window as stage1_parse_window  # noqa: E402

CHECKS: list[tuple[str, callable]] = []

REAL_WINDOW = "001092_20191201_20220331"
# 這個窗口已被標注，原始淨值檔從 non_labelled 移到 labelled；兩邊任一存在即可。
REAL_CSV_CANDIDATES = (
    ROOT / "data" / "non_labelled" / f"{REAL_WINDOW}.csv",
    ROOT / "data" / "labelled" / f"{REAL_WINDOW}.csv",
)
REAL_CSV = next((p for p in REAL_CSV_CANDIDATES if p.is_file()), REAL_CSV_CANDIDATES[0])
#: 預設模型跟著 config 的 `[training].zscore_mode`（causal / slice），不再寫死 slice。
REAL_MODE = zscore_settings(load_config())[0]
REAL_MODEL = ROOT / "artifacts" / f"stage2_{REAL_MODE}_seed0_params.npz"
LABELS = {"up", "down", "range"}

CFG = {
    "training": {"window": 250, "stride": 20, "zscore_mode": "slice", "causal_lookback": 250},
    "scale": {"main": {"min_len": 10, "warn_len": 20}},
    "labeling": {"ignore_band_days": 5},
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


def _nav_frame(n_days: int = 130, seed: int = 0) -> pd.DataFrame:
    """遞增交易日的 NAV（正值、有波動），`features()` 可直接吃。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=int(n_days))
    nav = 1.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=int(n_days))))
    return pd.DataFrame({"nav": nav}, index=idx)


def _params(f: int = len(_FN), hidden: int = 8, seed: int = 0) -> dict:
    return init_params(np.random.default_rng(seed), f, hidden=hidden, cfg=None)


def _run_main(argv) -> tuple[int, str, str]:
    """跑 `main(argv)`，把 stdout/stderr 收成字串（不吵測試輸出）。"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = predict_stage2.main(argv)
    return code, out.getvalue(), err.getvalue()


def _seg_positions(rows, index) -> list[tuple[int, int]]:
    pos = {ts: i for i, ts in enumerate(index)}
    return [
        (
            pos[pd.Timestamp(row["start"])],
            pos[pd.Timestamp(row["end"])],
        )
        for row in rows
    ]


def _assert_legal(window: dict, n_days: int) -> None:
    """段合法：非空、label 合法、連續鋪滿、span 加總 == 交易日數。"""
    rows = window["segments"]
    assert rows, "沒有任何段"
    assert all(r["label"] in LABELS for r in rows), [r["label"] for r in rows]
    spans = [r["span_days"] for r in rows]
    assert all(s >= 1 for s in spans), spans
    assert sum(spans) == n_days, (sum(spans), n_days)
    assert window["n_segments"] == len(rows)
    assert window["n_days"] == n_days


# --------------------------------------------------------------------------- #
# 參數解析（重用 predict_stage1）
# --------------------------------------------------------------------------- #
@check("parse_window：直接重用 predict_stage1（同一個函式物件）")
def check_parse_reuse():
    assert predict_stage2.parse_window is stage1_parse_window


@check("parse_window：合法窗口回 (代碼, 起日, 迄日)")
def check_parse_ok():
    fund, start, end = predict_stage2.parse_window("001092_20191201_20220331")
    assert fund == "001092"
    assert (start.year, start.month, start.day) == (2019, 12, 1)
    assert (end.year, end.month, end.day) == (2022, 3, 31)


@check("parse_window：格式錯誤 → 中文 ValueError")
def check_parse_bad_format():
    for text in ("001092_20191201", "001092-20191201-20220331", "001092_abc_def"):
        try:
            predict_stage2.parse_window(text)
        except ValueError as exc:
            assert "窗口格式錯誤" in str(exc), str(exc)
        else:
            raise AssertionError(f"{text!r} 應該要丟 ValueError")


@check("parse_window：起日晚於迄日 → 中文 ValueError")
def check_parse_order():
    try:
        predict_stage2.parse_window("001092_20220331_20191201")
    except ValueError as exc:
        assert "起日晚於迄日" in str(exc), str(exc)
    else:
        raise AssertionError("起>迄 應該要丟 ValueError")


@check("parse_window：不存在的日期 → 中文 ValueError")
def check_parse_bad_date():
    try:
        predict_stage2.parse_window("001092_20190230_20220331")
    except ValueError as exc:
        assert "不存在" in str(exc), str(exc)
    else:
        raise AssertionError("20190230 應該要丟 ValueError")


@check("parse_window：空代碼 → 中文 ValueError")
def check_parse_empty_fund():
    try:
        predict_stage2.parse_window("_20191201_20220331")
    except ValueError as exc:
        assert "基金代碼是空的" in str(exc), str(exc)
    else:
        raise AssertionError("空代碼應該要丟 ValueError")


# --------------------------------------------------------------------------- #
# config 覆寫 / 小工具
# --------------------------------------------------------------------------- #
@check("inference_cfg：--mode 覆寫 zscore_mode 且不改原 dict")
def check_inference_cfg_mode():
    before = json.loads(json.dumps(CFG))
    out = predict_stage2.inference_cfg(CFG, mode="causal")
    assert out["training"]["zscore_mode"] == "causal"
    assert CFG == before, "原 config 被改了"


@check("inference_cfg：boundary_weight 覆寫到 decode 段")
def check_inference_cfg_weight():
    out = predict_stage2.inference_cfg(CFG, boundary_weight=0.5)
    assert float(out["decode"]["boundary_weight"]) == 0.5


@check("inference_cfg：未知 mode → ValueError")
def check_inference_cfg_bad_mode():
    try:
        predict_stage2.inference_cfg(CFG, mode="nope")
    except ValueError as exc:
        assert "未知的切片模式" in str(exc), str(exc)
    else:
        raise AssertionError("未知 mode 應該要丟 ValueError")


@check("resolve_path：相對路徑以專案根為基準")
def check_resolve_path():
    resolved = predict_stage2.resolve_path("artifacts/x.npz")
    assert resolved == ROOT / "artifacts" / "x.npz", resolved
    assert predict_stage2.resolve_path(ROOT / "a.npz").is_absolute()


@check("方向比例：三段相加為 1，全部押同一類時該類為 1")
def check_direction_share():
    probs = np.tile(np.array([0.7, 0.2, 0.1]), (20, 1))
    share = predict_stage2.direction_share(probs)
    assert abs(sum(share.values()) - 1.0) < 1e-9, share
    assert share["up"] == 1.0, share
    assert predict_stage2.direction_share(np.zeros((0, 3))) == {
        "up": 0.0,
        "down": 0.0,
        "range": 0.0,
    }


# --------------------------------------------------------------------------- #
# 合成資料：切片 / 尾端補片 / 解碼 plumbing
# --------------------------------------------------------------------------- #
@check("predict_window（合成 60 天）：機率形狀與尾端補片正確")
def check_predict_short_window():
    nav = _nav_frame(60)
    result = predict_stage2.predict_window(_params(), nav, CFG)
    assert result["dir_probs"].shape == (60, 3), result["dir_probs"].shape
    assert result["bnd_probs"].shape == (59,), result["bnd_probs"].shape
    # 短於 window（250）→ inference_slices 給整窗一片，因此每一天都被覆蓋。
    assert result["n_uncovered"] == 0
    sums = result["dir_probs"].sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6), sums.min()


@check("predict_window（合成 600 天）：長窗口逐日都有機率（尾端補片）")
def check_predict_long_window():
    nav = _nav_frame(600, seed=3)
    result = predict_stage2.predict_window(_params(), nav, CFG)
    assert len(result["index"]) == 600
    assert result["dir_probs"].shape == (600, 3)
    assert result["n_uncovered"] == 0, result["n_uncovered"]
    assert abs(sum(result["direction_share"].values()) - 1.0) < 1e-9


@check("predict_window：段合法（連續鋪滿、span 加總 == 交易日數）")
def check_predict_segments_legal():
    nav = _nav_frame(600, seed=4)
    result = predict_stage2.predict_window(_params(), nav, CFG)
    rows = result["rows"]
    assert rows, "應該至少有一段"
    assert all(r["label"] in LABELS for r in rows)
    assert sum(r["span_days"] for r in rows) == len(nav), sum(
        r["span_days"] for r in rows
    )
    pos = _seg_positions(rows, result["index"])
    assert pos[0][0] == 0, pos[0]
    assert pos[-1][1] == len(nav) - 1, pos[-1]
    for (a0, a1), (b0, b1) in zip(pos, pos[1:]):
        assert b0 == a1 + 1, (a0, a1, b0, b1)


@check("predict_window：空預測 / 空窗口不崩")
def check_predict_empty():
    nav = _nav_frame(60)
    empty = pd.DataFrame({"nav": []}, index=pd.DatetimeIndex([], name="date"))
    result = predict_stage2.predict_window(_params(), empty, CFG)
    assert result["dir_probs"].shape == (0, 3)
    assert result["rows"] == []
    assert result["segments"] == []


# --------------------------------------------------------------------------- #
# CLI 錯誤處理
# --------------------------------------------------------------------------- #
@check("CLI：沒有窗口 → 退出碼 2 並印用法")
def check_cli_no_window():
    code, out, err = _run_main([])
    assert code == 2, code
    assert "沒有指定窗口" in err, err
    assert "predict_stage2.py --window" in err, err


@check("CLI：--fund 只給一半 → 退出碼 2")
def check_cli_partial_fund():
    code, _out, err = _run_main(["--fund", "001092", "--start", "20191201"])
    assert code == 2, code
    assert "必須三個一起給" in err, err


@check("CLI：--window 格式錯誤 → 退出碼 2 且訊息是中文")
def check_cli_bad_window():
    code, _out, err = _run_main(["--window", "001092_20191201"])
    assert code == 2, code
    assert "參數錯誤" in err and "窗口格式錯誤" in err, err


@check("CLI：模型檔不存在 → 退出碼 1、友善訊息、不印 traceback")
def check_cli_missing_model():
    code, _out, err = _run_main(["--window", REAL_WINDOW, "--model", "artifacts/nope.npz"])
    assert code == 1, code
    assert "讀取模型失敗" in err and "找不到參數檔" in err, err
    assert "Traceback" not in err, err


@check("CLI：模型檔壞掉 → 退出碼 1、不炸 traceback")
def check_cli_corrupt_model():
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.npz"
        bad.write_bytes(b"not-a-real-npz")
        code, _out, err = _run_main(["--window", REAL_WINDOW, "--model", str(bad)])
    assert code == 1, code
    assert "讀取模型失敗" in err, err
    assert "Traceback" not in err, err


@check("CLI：--mode 非法值由 argparse 擋下（退出碼 2）")
def check_cli_bad_mode():
    try:
        _run_main(["--window", REAL_WINDOW, "--mode", "nope"])
    except SystemExit as exc:
        assert int(exc.code) == 2, exc.code
    else:
        raise AssertionError("非法 --mode 應該由 argparse 結束程式")


# --------------------------------------------------------------------------- #
# 真實資料端到端
# --------------------------------------------------------------------------- #
def _require_real_inputs():
    if not REAL_CSV.is_file():
        raise AssertionError(f"缺少真實資料 {REAL_CSV}（這幾項需要它）")
    if not REAL_MODEL.is_file():
        raise AssertionError(f"缺少模型 {REAL_MODEL}（先跑 scripts/run_stage2.py）")


@check("真實窗口（預設模型）：退出碼 0、段合法、段數 >= 1")
def check_real_slice():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "one.json"
        code, out, err = _run_main(
            ["--window", REAL_WINDOW, "--out-json", str(out_json)]
        )
        assert code == 0, (code, err)
        assert "Traceback" not in err, err
        doc = json.loads(out_json.read_text(encoding="utf-8"))
    window = doc["windows"][0]
    _assert_legal(window, window["n_days"])
    assert window["n_days"] > 100, window["n_days"]
    assert "交易日" in out and "段數" in out, out[:400]
    assert "方向輸出（逐日 argmax）" in out


@check("真實窗口：JSON schema 齊全（窗口／段清單／threshold／方向比例）")
def check_real_json_schema():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "schema.json"
        code, _out, _err = _run_main(
            ["--window", REAL_WINDOW, "--out-json", str(out_json)]
        )
        assert code == 0
        doc = json.loads(out_json.read_text(encoding="utf-8"))
    for key in ("generated_at", "model", "config", "decode_thresholds", "windows"):
        assert key in doc, key
    # 預設模型＝config 的 zscore_mode（config.toml 現為 causal），不是寫死的 slice。
    assert doc["model"]["path"].endswith(f"stage2_{REAL_MODE}_seed0_params.npz")
    assert doc["model"]["mode"] == REAL_MODE
    assert set(doc["decode_thresholds"]) == {
        "min_len",
        "switch_penalty",
        "range_stay_bonus",
        "boundary_weight",
    }
    window = doc["windows"][0]
    for key in ("fund", "start", "end", "window", "mode", "n_days", "n_segments",
                "segments", "direction_share", "decode"):
        assert key in window, key
    assert window["window"] == REAL_WINDOW
    assert window["fund"] == "001092"
    for row in window["segments"]:
        assert set(row) == {"start", "end", "label", "span_days"}, row
    assert abs(sum(window["direction_share"].values()) - 1.0) < 1e-9
    # 真實 JSON 走的是專案 config（不是上面的合成 CFG fixture），所以要比對真實 config。
    from trendseg.dataio import load_config
    real_bw = float(load_config()["decode"]["boundary_weight"])
    assert abs(window["decode"]["boundary_weight"] - real_bw) < 1e-9


@check("真實窗口：--mode causal 可跑、段仍合法")
def check_real_causal():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "causal.json"
        code, _out, err = _run_main(
            ["--window", REAL_WINDOW, "--mode", "causal", "--out-json", str(out_json)]
        )
        assert code == 0, err
        doc = json.loads(out_json.read_text(encoding="utf-8"))
    window = doc["windows"][0]
    assert doc["model"]["mode"] == "causal"
    assert doc["config"]["training"]["zscore_mode"] == "causal"
    _assert_legal(window, window["n_days"])


@check("真實窗口：--boundary-weight 改變門檻、schema 不變")
def check_real_boundary_weight():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for tag, weight in (("w0", "0.0"), ("w05", "0.5")):
            path = Path(tmp) / f"{tag}.json"
            code, _out, err = _run_main(
                ["--window", REAL_WINDOW, "--boundary-weight", weight,
                 "--out-json", str(path)]
            )
            assert code == 0, err
            files.append(json.loads(path.read_text(encoding="utf-8")))
    a, b = files
    assert abs(a["windows"][0]["decode"]["boundary_weight"] - 0.0) < 1e-9
    assert abs(b["windows"][0]["decode"]["boundary_weight"] - 0.5) < 1e-9
    assert set(a["windows"][0]) == set(b["windows"][0])
    _assert_legal(b["windows"][0], b["windows"][0]["n_days"])


@check("真實窗口：同輸入重跑輸出完全一致（決定性）")
def check_real_deterministic():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        docs = []
        for i in range(2):
            path = Path(tmp) / f"run{i}.json"
            code, _out, err = _run_main(
                ["--window", REAL_WINDOW, "--out-json", str(path)]
            )
            assert code == 0, err
            docs.append(json.loads(path.read_text(encoding="utf-8")))
    assert docs[0]["windows"] == docs[1]["windows"]
    assert docs[0]["decode_thresholds"] == docs[1]["decode_thresholds"]
    assert docs[0]["model"]["mode"] == docs[1]["model"]["mode"]


@check("CLI：--window 可重複（同一窗口兩次 → 兩個窗口區塊）")
def check_cli_repeat_window():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "twice.json"
        code, _out, err = _run_main(
            ["--window", REAL_WINDOW, "--window", REAL_WINDOW, "--out-json", str(path)]
        )
        assert code == 0, err
        doc = json.loads(path.read_text(encoding="utf-8"))
    assert len(doc["windows"]) == 2, len(doc["windows"])
    assert abs(sum(doc["windows"][0]["direction_share"].values()) - 1.0) < 1e-9


@check("CLI：不存在的窗口 → 該窗失敗但仍回報、全失敗時退出碼 1")
def check_cli_missing_window_file():
    _require_real_inputs()
    code, out, err = _run_main(["--window", "999999_20200102_20201231"])
    assert code == 1, code
    assert "失敗" in err, err
    assert "沒有任何窗口成功推論" in err, err


@check("CLI：好窗口 + 壞窗口 → 退出碼 0（部分成功），並印失敗數")
def check_cli_partial_failure():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mixed.json"
        code, out, err = _run_main(
            ["--window", REAL_WINDOW, "--window", "999999_20200102_20201231",
             "--out-json", str(path)]
        )
        assert code == 0, (code, err)
        doc = json.loads(path.read_text(encoding="utf-8"))
    assert len(doc["windows"]) == 1, len(doc["windows"])
    assert "失敗 1 個" in out, out[-300:]


@check("CLI：--model 可指定其他參數檔（路徑回報一致）")
def check_cli_custom_model():
    _require_real_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "custom.json"
        code, _out, err = _run_main(
            ["--window", REAL_WINDOW, "--model", str(REAL_MODEL), "--out-json", str(path)]
        )
        assert code == 0, err
        doc = json.loads(path.read_text(encoding="utf-8"))
    assert Path(doc["model"]["path"]) == REAL_MODEL
    _assert_legal(doc["windows"][0], doc["windows"][0]["n_days"])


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
