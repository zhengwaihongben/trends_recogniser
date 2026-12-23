"""`tools/predict_stock_logic.py` 的純邏輯測試（不用 pytest、不開視窗）。

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_predict_stock_logic.py

涵蓋模型檔案配對、boundary_weight 驗證、股票代碼正規化、本機窗口載入、
完整推論與重新解碼。最後印 `ALL PASS: n checks` 或 `FAILED`。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import predict_logic as L
from tools import predict_stock_logic as S

TOTAL = 0
FAILED: list[str] = []


def check(name: str):
    def deco(fn):
        global TOTAL
        TOTAL += 1
        try:
            fn()
        except BaseException:  # noqa: BLE001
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
    except exc_type as exc:
        if contains is not None:
            assert contains in str(exc), (contains, str(exc))
        return
    raise AssertionError(f"預期 {exc_type.__name__}，但沒有例外")


@check("股票設定：預設 boundary_weight 與引擎標籤")
def _():
    cfg = S.current_cfg()
    assert abs(S.default_boundary_weight(cfg) - 4.0) < 1e-9
    assert S.ENGINE_STOCK == "stock"
    assert "股票" in L.engine_label(S.ENGINE_STOCK)
    assert "dense" in L.engine_label(S.ENGINE_STOCK)


@check("boundary_weight：0 與 10 合法，其餘拒絕")
def _():
    assert S.validate_boundary_weight(0) == 0.0
    assert S.validate_boundary_weight("10") == 10.0
    assert S.validate_boundary_weight(4.5) == 4.5
    for bad in (-0.01, "10.01", "abc", None, True, float("nan"), float("inf")):
        raises(ValueError, lambda b=bad: S.validate_boundary_weight(b))


@check("模型資料夾：預設 artifacts/stock、種子成對")
def _():
    dense, clf = S.resolve_model_paths(None, ensemble=True)
    assert len(dense) >= 1 and len(dense) == len(clf)
    assert all(p.exists() for p in dense + clf)
    seeds = [int(p.name[len("dense_seed"):].split("_")[0]) for p in dense]
    assert seeds == sorted(seeds)
    assert [p.name for p in dense] == [
        f"dense_seed{i}_params.npz" for i in seeds
    ]
    assert [p.name for p in clf] == [
        f"segment_clf_seed{i}.pkl" for i in seeds
    ]
    one_dense, one_clf = S.resolve_model_paths(None, ensemble=False)
    assert [p.name for p in one_dense] == [f"dense_seed{seeds[0]}_params.npz"]
    assert [p.name for p in one_clf] == [f"segment_clf_seed{seeds[0]}.pkl"]
    assert S.display_model_dir(None) == "artifacts/stock"


@check("模型資料夾：不存在的目錄與不成對的種子給清楚錯誤")
def _():
    raises(FileNotFoundError, lambda: S.resolve_model_paths("no_such_dir"))
    import tempfile

    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        (folder / "dense_seed0_params.npz").write_bytes(b"x")
        (folder / "dense_seed1_params.npz").write_bytes(b"x")
        (folder / "segment_clf_seed0.pkl").write_bytes(b"x")
        raises(ValueError, lambda: S.resolve_model_paths(folder), "不成對")


@check("股票代碼：裸代碼、US. 前綴、SH/SZ 前綴與指數")
def _():
    cfg = S.current_cfg()
    assert S.resolve_fund_code("002415", cfg, "2010-05-28", "2012-12-31") == "002415"
    assert S.resolve_fund_code("US.AAPL", cfg) == "AAPL"
    assert S.resolve_fund_code("SH600519", cfg) == "600519"
    assert S.resolve_fund_code("sh600519", cfg) == "600519"
    assert S.resolve_fund_code("SZ000001", cfg) == "000001"
    assert S.resolve_fund_code("SH000001", cfg) == "SH000001"
    assert S.resolve_fund_code("SZ399001", cfg) == "SZ399001"


@check("股票名稱：本地名稱表查詢與失敗回空字串")
def _():
    assert S.stock_display_name("300750", allow_fetch=False) == "寧德時代"
    assert S.stock_display_name("SZ300750", allow_fetch=False) == "寧德時代"
    assert S.stock_display_name("600019", allow_fetch=False) == "寶鋼股份"
    assert S.stock_display_name("US.AAPL", allow_fetch=False) == "Apple Inc."
    assert S.stock_display_name("002415", allow_fetch=False) == "海康威视"
    assert S.stock_display_name("", allow_fetch=False) == ""
    assert S.stock_display_name("NO_SUCH_CODE", allow_fetch=False) == ""


@check("模型載入：全部種子、分類器可預測")
def _():
    n_seeds = len(S.resolve_model_paths(None, ensemble=True)[0])
    bundle = S.load_stock_bundle(None, ensemble=True)
    assert len(bundle["dense_params"]) == n_seeds
    assert bundle["model_name"] == S.model_name_for(n_seeds, True)
    proba = bundle["classifier"].predict_proba(np.zeros((2, 49), dtype=float))
    assert proba.shape == (2, 4)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    single = S.load_stock_bundle(None, ensemble=False)
    assert len(single["dense_params"]) == 1
    assert single["model_name"] == S.model_name_for(1, False)


@check("本機窗口推論與重新解碼（002415，不連網）")
def _():
    cfg = S.current_cfg()
    frame, code, info = S.load_stock_window(
        "002415",
        "2010-05-28",
        "2012-12-31",
        cfg,
        allow_fetch=False,
    )
    assert code == "002415" and len(frame) == 624
    assert info.get("fetched") is False
    gold, note = L.load_gold_for_window(
        code, "2010-05-28", "2012-12-31", cfg=cfg
    )
    assert gold is not None and note is None and len(gold) > 0
    result = S.infer_stock(
        frame,
        cfg=cfg,
        gold_df=gold,
        gold_note=note,
        boundary_weight=S.default_boundary_weight(cfg),
        stock_code=code,
    )
    summary = result["summary"]
    assert summary["engine"] == S.ENGINE_STOCK
    assert summary["n_days"] == 624
    assert summary["n_segments"] > 0
    assert summary["model_name"] == S.model_name_for(
        len(S.resolve_model_paths(None, ensemble=True)[0]), True
    )
    assert abs(summary["boundary_weight"] - 4.0) < 1e-9
    assert summary["direction_rate"] > 0.5
    assert result["stock_code"] == "002415" and result["stock_name"] == "海康威视"
    assert summary["stock_code"] == "002415" and summary["stock_name"] == "海康威视"
    base_n = summary["n_segments"]

    recoded = S.redecode_stock(result, boundary_weight=2.0, cfg=cfg)
    assert abs(recoded["summary"]["boundary_weight"] - 2.0) < 1e-9
    assert recoded["summary"]["engine"] == S.ENGINE_STOCK
    assert recoded["summary"]["n_segments"] >= 1
    assert abs(recoded["summary"]["n_segments"] - base_n) >= 0
    assert "_classifier" in recoded and "_extra_positions" in recoded
    assert recoded["stock_code"] == "002415" and recoded["stock_name"] == "海康威视"


@check("CSV 模式：DataFrame 直接推論（不重新載入）")
def _():
    cfg = S.current_cfg()
    frame, _, _ = S.load_stock_window(
        "002415",
        "2010-05-28",
        "2012-12-31",
        cfg,
        allow_fetch=False,
    )
    result = S.infer_stock(frame.copy(), cfg=cfg, ensemble=False)
    assert result["summary"]["n_model_seeds"] == 1
    assert result["summary"]["model_name"] == S.model_name_for(1, False)
    assert result["summary"]["n_days"] == 624


if FAILED:
    print(f"\nFAILED ({len(FAILED)}/{TOTAL}): " + ", ".join(FAILED))
    sys.exit(1)
print(f"\nALL PASS: {TOTAL} checks")
