"""`tools/predict_logic` 匯出功能的測試（純 assert script，不用 pytest）。

驗的是「匯出的檔案能不能被別的工具吃」：
  * `segments_dataframe()` 欄位順序、段數、`segment_id`、`span_days`、
    `direction_share`（逐日 argmax 比例）與 `mean_boundary_prob`（最後一段 NaN）
  * `daily_dataframe()` 對齊天數、label 展開、最後一日 `p_boundary` 為 NaN
  * `export_result()` 真的寫出 CSV/JSON，且能再讀回（欄位、round-trip）
  * `result_export_folder()` 自動資料夾 `<fund>_<YYYY-MM-DD>_<YYYY-MM-DD>/`
  * `suggest_export_path()` 撞名加 `_1`／`_2`，不覆寫既有檔
  * 缺欄位丟 `ValueError`（不是 KeyError）、不修改傳入的 result
  * `export_png()` 沒有 figure 時回 False

全部用合成資料（T=20、3 段），不碰 `data/`。

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_export.py
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tools import predict_logic as L

TOTAL = 0
FAILED: list[str] = []
#: 合成結果的暫存目錄放在工作區內（平台的 system temp 子目錄可能不可寫）。
_TMP = PROJECT_ROOT / ".tmp_export_test"

#: 合成窗口：T=20、3 段，逐日 argmax 與段標籤完全一致（direction_share 必為 1）。
T = 20
PLAN = ((0, 6, "up"), (7, 13, "down"), (14, 19, "range"))


def check(name: str):
    """把單一測試的斷言失敗收集起來，最後統一 exit code，不中斷其他案例。"""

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


def tmpdir(name: str) -> Path:
    path = _TMP / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_result() -> dict:
    index = pd.bdate_range("2024-01-01", periods=T)
    index.name = "date"
    dir_probs = np.full((T, 3), 0.15, dtype=float)
    for a, b, label in PLAN:
        dir_probs[a : b + 1, L.LABEL_ORDER.index(label)] = 0.7
    bnd_probs = np.linspace(0.1, 0.9, T - 1)
    nav = np.linspace(100.0, 119.0, T)
    nav_df = pd.DataFrame({"nav": nav, "log_nav": np.log(nav)}, index=index)
    segments = [(index[a], index[b], label) for a, b, label in PLAN]
    return {
        "nav_df": nav_df,
        "index": index,
        "dir_probs": dir_probs,
        "bnd_probs": bnd_probs,
        "segments": segments,
        "cfg": {"scale": {"mode": "log"}, "decode": {"boundary_weight": 0.15}},
        "engine": "stage2",
        "model_name": "fake_model.npz",
        "boundary_weight": 0.15,
        "gold_df": None,
        "summary": {
            "fund": "TEST01",
            "start": index[0],
            "end": index[-1],
            "n_days": T,
            "n_segments": len(segments),
            "engine": "stage2",
            "model_name": "fake_model.npz",
            "boundary_weight": 0.15,
            "direction_rate": None,
            "gold_note": None,
            "note": "測試",
        },
    }


def assert_raises(exc_type, fn, *needles: str) -> None:
    try:
        fn()
    except exc_type as exc:
        text = str(exc)
        for needle in needles:
            assert needle in text, f"錯誤訊息缺少 {needle!r}：{text}"
        return
    except BaseException as exc:  # noqa: BLE001
        raise AssertionError(
            f"應丟 {exc_type.__name__}，實際丟 {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"應丟 {exc_type.__name__}，但沒有丟")


def same_result(a: dict, b: dict) -> None:
    """深比較兩份 result（DataFrame / ndarray / Timestamp 都要比到值）。"""
    assert sorted(a) == sorted(b), f"鍵不同：{sorted(a)} vs {sorted(b)}"
    assert a["index"].equals(b["index"])
    assert a["nav_df"].equals(b["nav_df"])
    assert np.array_equal(a["dir_probs"], b["dir_probs"])
    assert np.array_equal(a["bnd_probs"], b["bnd_probs"])
    assert list(a["segments"]) == list(b["segments"])
    assert a["cfg"] == b["cfg"]
    assert a["summary"] == b["summary"]
    assert a["engine"] == b["engine"]
    assert a["model_name"] == b["model_name"]
    assert a["boundary_weight"] == b["boundary_weight"]


def drop(key: str) -> dict:
    result = make_result()
    result.pop(key)
    return result


def bnd_at(position: int) -> float:
    return float(np.linspace(0.1, 0.9, T - 1)[position])


# --------------------------------------------------------------------------- #
# segments_dataframe
# --------------------------------------------------------------------------- #
@check("segments_dataframe 欄位順序固定")
def segments_columns() -> None:
    frame = L.segments_dataframe(make_result())
    assert list(frame.columns) == [
        "segment_id",
        "fund",
        "start_date",
        "end_date",
        "label",
        "span_days",
        "direction_share",
        "mean_boundary_prob",
    ], list(frame.columns)


@check("segments_dataframe 一列一段、segment_id 從 1 起")
def segments_rows() -> None:
    frame = L.segments_dataframe(make_result())
    assert len(frame) == 3, len(frame)
    assert list(frame["segment_id"]) == [1, 2, 3]
    assert set(frame["fund"]) == {"TEST01"}
    assert list(frame["label"]) == ["up", "down", "range"]


@check("segments_dataframe 日期是 YYYY-MM-DD")
def segments_dates() -> None:
    frame = L.segments_dataframe(make_result())
    assert frame["start_date"].iloc[0] == "2024-01-01"
    assert frame["end_date"].iloc[0] == "2024-01-09"
    assert frame["start_date"].iloc[-1] == "2024-01-19"
    assert frame["end_date"].iloc[-1] == "2024-01-26"
    assert frame["start_date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()


@check("segments_dataframe span_days 是 index 位置數（含頭含尾）")
def segments_span() -> None:
    frame = L.segments_dataframe(make_result())
    assert list(frame["span_days"]) == [7, 7, 6]
    assert int(frame["span_days"].sum()) == T


@check("segments_dataframe direction_share＝段內逐日 argmax 比例")
def segments_share() -> None:
    frame = L.segments_dataframe(make_result())
    assert np.allclose(frame["direction_share"], 1.0)
    result = make_result()
    result["dir_probs"] = result["dir_probs"].copy()
    result["dir_probs"][3] = [0.1, 0.8, 0.1]  # 那天 argmax 變成 down
    share = L.segments_dataframe(result)["direction_share"].iloc[0]
    assert abs(share - 6 / 7) < 1e-12, share


@check("segments_dataframe mean_boundary_prob 取段結束邊")
def segments_boundary() -> None:
    frame = L.segments_dataframe(make_result())
    assert abs(frame["mean_boundary_prob"].iloc[0] - bnd_at(6)) < 1e-12
    assert abs(frame["mean_boundary_prob"].iloc[1] - bnd_at(13)) < 1e-12


@check("segments_dataframe 最後一段 mean_boundary_prob 是 NaN")
def segments_last_nan() -> None:
    frame = L.segments_dataframe(make_result())
    assert pd.isna(frame["mean_boundary_prob"].iloc[-1])
    assert not pd.isna(frame["mean_boundary_prob"].iloc[0])


@check("segments_dataframe 空段清單回空表但有欄位")
def segments_empty() -> None:
    result = make_result()
    result["segments"] = []
    frame = L.segments_dataframe(result)
    assert len(frame) == 0
    assert len(frame.columns) == 8


@check("segments_dataframe 缺 dir_probs 丟 ValueError")
def segments_missing_dir() -> None:
    assert_raises(
        ValueError, lambda: L.segments_dataframe(drop("dir_probs")), "dir_probs"
    )


@check("segments_dataframe 缺 bnd_probs 丟 ValueError")
def segments_missing_bnd() -> None:
    assert_raises(
        ValueError, lambda: L.segments_dataframe(drop("bnd_probs")), "bnd_probs"
    )


@check("segments_dataframe 缺 segments 丟 ValueError")
def segments_missing_segments() -> None:
    assert_raises(
        ValueError, lambda: L.segments_dataframe(drop("segments")), "segments"
    )


@check("segments_dataframe 缺 index 丟 ValueError")
def segments_missing_index() -> None:
    assert_raises(ValueError, lambda: L.segments_dataframe(drop("index")), "index")


@check("segments_dataframe 非 dict 丟 ValueError")
def segments_bad_type() -> None:
    assert_raises(ValueError, lambda: L.segments_dataframe(["not", "a", "dict"]), "dict")


# --------------------------------------------------------------------------- #
# daily_dataframe
# --------------------------------------------------------------------------- #
@check("daily_dataframe 欄位順序固定")
def daily_columns() -> None:
    frame = L.daily_dataframe(make_result())
    assert list(frame.columns) == [
        "date",
        "nav",
        "log_nav",
        "label",
        "p_up",
        "p_down",
        "p_range",
        "p_boundary",
    ], list(frame.columns)


@check("daily_dataframe 一天一列、日期與 index 對齊")
def daily_rows() -> None:
    frame = L.daily_dataframe(make_result())
    assert len(frame) == T, len(frame)
    assert frame["date"].iloc[0] == "2024-01-01"
    assert frame["date"].iloc[-1] == "2024-01-26"
    assert frame["date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()


@check("daily_dataframe label 由 segments 展開且每天都有")
def daily_labels() -> None:
    frame = L.daily_dataframe(make_result())
    expected = [label for _a, _b, label in PLAN for _ in range(_b - _a + 1)]
    assert list(frame["label"]) == expected
    assert len(frame["label"].dropna()) == T


@check("daily_dataframe p_boundary 對齊 bnd_probs、最後一日 NaN")
def daily_boundary() -> None:
    frame = L.daily_dataframe(make_result())
    assert pd.isna(frame["p_boundary"].iloc[-1])
    assert abs(frame["p_boundary"].iloc[0] - bnd_at(0)) < 1e-12
    assert abs(frame["p_boundary"].iloc[-2] - bnd_at(T - 2)) < 1e-12


@check("daily_dataframe 機率欄對齊 dir_probs 欄序")
def daily_probs() -> None:
    result = make_result()
    frame = L.daily_dataframe(result)
    assert np.allclose(frame["p_up"], result["dir_probs"][:, 0])
    assert np.allclose(frame["p_down"], result["dir_probs"][:, 1])
    assert np.allclose(frame["p_range"], result["dir_probs"][:, 2])


@check("daily_dataframe nav / log_nav 原值帶過")
def daily_nav() -> None:
    result = make_result()
    frame = L.daily_dataframe(result)
    assert np.allclose(frame["nav"], result["nav_df"]["nav"].to_numpy())
    assert np.allclose(frame["log_nav"], result["nav_df"]["log_nav"].to_numpy())


@check("daily_dataframe include_probs=False 只留四欄")
def daily_no_probs() -> None:
    frame = L.daily_dataframe(make_result(), include_probs=False)
    assert list(frame.columns) == ["date", "nav", "log_nav", "label"]
    assert len(frame) == T


@check("daily_dataframe 缺 nav_df 丟 ValueError")
def daily_missing_nav() -> None:
    assert_raises(ValueError, lambda: L.daily_dataframe(drop("nav_df")), "nav_df")


@check("daily_dataframe nav_df 缺 log_nav 欄丟 ValueError")
def daily_missing_log_nav() -> None:
    result = make_result()
    result["nav_df"] = result["nav_df"][["nav"]]
    assert_raises(ValueError, lambda: L.daily_dataframe(result), "log_nav")


@check("daily_dataframe 缺 index 丟 ValueError")
def daily_missing_index() -> None:
    assert_raises(ValueError, lambda: L.daily_dataframe(drop("index")), "index")


# --------------------------------------------------------------------------- #
# suggest_export_path
# --------------------------------------------------------------------------- #
@check("result_export_folder 資料夾為 <fund>_<YYYY-MM-DD>_<YYYY-MM-DD>")
def export_folder_name() -> None:
    base = tmpdir("folder_base")
    folder = L.result_export_folder(make_result(), base)
    assert folder == base / "TEST01_2024-01-01_2024-01-26", folder
    assert not folder.exists(), "只計算路徑時不該先建空資料夾"


@check("result_export_folder 代碼中的檔名非法字元換成底線")
def export_folder_sanitizes_code() -> None:
    result = make_result()
    result["summary"]["fund"] = 'A/B:C*D?E"F<G>H|I'
    folder = L.result_export_folder(result, tmpdir("folder_bad_code"))
    assert folder.name == "A_B_C_D_E_F_G_H_I_2024-01-01_2024-01-26", folder.name


@check("result_export_folder 缺日期時用 index 首尾交易日")
def export_folder_falls_back_to_index() -> None:
    result = make_result()
    result["summary"] = {"fund": "TEST01"}
    folder = L.result_export_folder(result, tmpdir("folder_index_dates"))
    assert folder.name == "TEST01_2024-01-01_2024-01-26", folder.name


@check("result_export_folder 沒有基金代碼丟 ValueError")
def export_folder_needs_fund() -> None:
    result = make_result()
    result["summary"] = {}
    assert_raises(
        ValueError,
        lambda: L.result_export_folder(result, tmpdir("folder_no_fund")),
        "基金代碼",
    )


@check("result_export_folder 預設 base 是專案 outputs/")
def export_folder_default_base() -> None:
    folder = L.result_export_folder(make_result())
    assert folder.parent == PROJECT_ROOT / "outputs", folder


@check("寫檔到 result_export_folder 會自動建立子資料夾")
def export_folder_auto_creates() -> None:
    base = tmpdir("folder_autocreate")
    folder = L.result_export_folder(make_result(), base)
    report = L.export_result(make_result(), out_dir=folder, kinds=("segments",))
    assert folder.is_dir(), "匯出時應自動建立子資料夾"
    assert len(report["written"]) == 1, report["written"]
    assert report["written"][0].parent == folder


@check("suggest_export_path 檔名格式 <fund>_<start>_<end>_predict.<ext>")
def suggest_name() -> None:
    path = L.suggest_export_path(make_result(), "segments", tmpdir("paths"))
    assert path.name == "TEST01_20240101_20240126_predict.csv", path.name
    assert path.parent == tmpdir("paths")


@check("suggest_export_path 各 kind 的副檔名")
def suggest_exts() -> None:
    folder = tmpdir("exts")
    assert L.suggest_export_path(make_result(), "daily", folder).suffix == ".csv"
    assert L.suggest_export_path(make_result(), "json", folder).suffix == ".json"
    assert L.suggest_export_path(make_result(), "png", folder).suffix == ".png"


@check("suggest_export_path 撞名自動加 _1、_2 且不覆寫")
def suggest_collision() -> None:
    folder = tmpdir("collision")
    first = L.suggest_export_path(make_result(), "segments", folder)
    first.write_text("occupied", encoding="utf-8")
    second = L.suggest_export_path(make_result(), "segments", folder)
    second.write_text("occupied", encoding="utf-8")
    third = L.suggest_export_path(make_result(), "segments", folder)
    assert second.name == "TEST01_20240101_20240126_predict_1.csv", second.name
    assert third.name == "TEST01_20240101_20240126_predict_2.csv", third.name
    assert first.read_text(encoding="utf-8") == "occupied"


@check("suggest_export_path 未知 kind 丟 ValueError")
def suggest_bad_kind() -> None:
    assert_raises(ValueError, lambda: L.suggest_export_path(make_result(), "excel"), "excel")


@check("suggest_export_path 沒有基金代碼丟 ValueError")
def suggest_needs_fund() -> None:
    result = make_result()
    result["summary"] = {"start": result["index"][0], "end": result["index"][-1]}
    assert_raises(
        ValueError, lambda: L.suggest_export_path(result, "segments"), "基金代碼"
    )


@check("suggest_export_path 可由 window key 推基金")
def suggest_window_key() -> None:
    result = make_result()
    result["summary"] = {}
    result["window"] = "888001_20190101_20191231"
    assert L.suggest_export_path(result, "json").name.startswith("888001_")


@check("suggest_export_path 可由 nav_df.attrs 推基金")
def suggest_nav_attrs() -> None:
    result = make_result()
    result["summary"] = {}
    result["nav_df"] = result["nav_df"].copy()
    result["nav_df"].attrs["fund"] = "555001"
    assert L.suggest_export_path(result, "daily").name.startswith("555001_")


# --------------------------------------------------------------------------- #
# export_result / export_png
# --------------------------------------------------------------------------- #
@check("export_result 一次寫出 3 個檔")
def export_writes_three() -> None:
    report = L.export_result(make_result(), out_dir=tmpdir("all"))
    assert report["skipped"] == []
    assert len(report["written"]) == 3, report["written"]
    for path in report["written"]:
        assert path.is_file(), path
    assert {path.suffix for path in report["written"]} == {".csv", ".json"}


@check("export_result segments CSV 可讀回且欄位正確")
def export_segments_csv() -> None:
    path = L.export_result(
        make_result(), out_dir=tmpdir("seg"), kinds=("segments",)
    )["written"][0]
    back = pd.read_csv(path, encoding="utf-8-sig")
    assert list(back.columns) == [
        "segment_id",
        "fund",
        "start_date",
        "end_date",
        "label",
        "span_days",
        "direction_share",
        "mean_boundary_prob",
    ]
    assert len(back) == 3
    assert int(back["segment_id"].iloc[0]) == 1
    assert back["start_date"].iloc[0] == "2024-01-01"
    assert back["end_date"].iloc[-1] == "2024-01-26"


@check("export_result daily CSV 可讀回、最後一日 p_boundary 空白")
def export_daily_csv() -> None:
    path = L.export_result(
        make_result(), out_dir=tmpdir("daily"), kinds=("daily",)
    )["written"][0]
    back = pd.read_csv(path, encoding="utf-8-sig")
    assert list(back.columns) == [
        "date",
        "nav",
        "log_nav",
        "label",
        "p_up",
        "p_down",
        "p_range",
        "p_boundary",
    ]
    assert len(back) == T
    assert pd.isna(back["p_boundary"].iloc[-1])
    assert back["label"].iloc[-1] == "range"


@check("export_result include_daily_probs=False 的 daily CSV 只有四欄")
def export_daily_no_probs() -> None:
    path = L.export_result(
        make_result(),
        out_dir=tmpdir("daily_nop"),
        kinds=("daily",),
        include_daily_probs=False,
    )["written"][0]
    back = pd.read_csv(path, encoding="utf-8-sig")
    assert list(back.columns) == ["date", "nav", "log_nav", "label"]


@check("export_result daily_path 指定目的檔")
def export_daily_path() -> None:
    target = tmpdir("daily_explicit") / "custom_daily.csv"
    report = L.export_result(
        make_result(), out_dir=tmpdir("daily_explicit"), kinds=("daily",), daily_path=target
    )
    assert report["written"] == [target]
    assert target.is_file()


@check("export_result JSON 可讀回、必備鍵齊全")
def export_json_keys() -> None:
    path = L.export_result(
        make_result(), out_dir=tmpdir("json"), kinds=("json",)
    )["written"][0]
    text = path.read_text(encoding="utf-8")
    assert "測試" in text, "ensure_ascii=False 應保留中文"
    doc = json.loads(text)
    assert {"generated_at", "config", "window", "summary", "segments"} <= set(doc)
    assert doc["window"] == {
        "fund": "TEST01",
        "start": "2024-01-01",
        "end": "2024-01-26",
        "n_days": T,
    }
    assert doc["config"]["engine"] == "stage2"
    assert doc["config"]["model_name"] == "fake_model.npz"
    assert doc["config"]["boundary_weight"] == 0.15
    assert doc["config"]["scale"] == {"mode": "log"}
    assert doc["summary"]["n_days"] == T


@check("export_result JSON segments 是 ISO 日期、最後一段 boundary 為 null")
def export_json_segments() -> None:
    path = L.export_result(
        make_result(), out_dir=tmpdir("json_seg"), kinds=("json",)
    )["written"][0]
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert len(doc["segments"]) == 3
    first = doc["segments"][0]
    assert first["segment_id"] == 1
    assert first["start_date"] == "2024-01-01"
    assert first["end_date"] == "2024-01-09"
    assert first["label"] == "up"
    assert first["span_days"] == 7
    assert abs(first["mean_boundary_prob"] - bnd_at(6)) < 1e-12
    assert doc["segments"][-1]["mean_boundary_prob"] is None
    assert doc["summary"]["start"].startswith("2024-01-01")


@check("export_result kinds=('png',) 列進 skipped 且不寫檔")
def export_png_skipped() -> None:
    folder = tmpdir("png_skipped")
    report = L.export_result(make_result(), out_dir=folder, kinds=("png",))
    assert report["written"] == []
    assert len(report["skipped"]) == 1
    assert not list(folder.glob("*.png"))


@check("export_result 未知 kind 丟 ValueError")
def export_bad_kind() -> None:
    assert_raises(
        ValueError, lambda: L.export_result(make_result(), kinds=("xlsx",)), "xlsx"
    )


@check("export_png 沒有 figure 回 False")
def png_none() -> None:
    assert L.export_png(None, _TMP / "no_figure.png") is False
    assert not (_TMP / "no_figure.png").exists()


@check("export_png 有 figure 時以 dpi=150 存檔")
def png_fake_figure() -> None:
    calls = {}

    class FakeFigure:
        def savefig(self, path, dpi=None):
            calls["path"] = Path(path)
            calls["dpi"] = dpi
            Path(path).write_bytes(b"\x89PNG\r\n")

    target = tmpdir("png") / "fig.png"
    assert L.export_png(FakeFigure(), target) is True
    assert calls["dpi"] == 150
    assert target.is_file()


@check("匯出流程不修改傳入的 result")
def no_mutation() -> None:
    result = make_result()
    before = copy.deepcopy(result)
    L.segments_dataframe(result)
    L.daily_dataframe(result)
    L.daily_dataframe(result, include_probs=False)
    L.export_result(result, out_dir=tmpdir("immutable"))
    L.suggest_export_path(result, "segments", tmpdir("immutable"))
    same_result(result, before)


# --------------------------------------------------------------------------- #
def run() -> int:
    try:
        if FAILED:
            print(f"\nFAILED ({len(FAILED)}/{TOTAL}): " + ", ".join(FAILED))
            return 1
        print(f"\nALL PASS: {TOTAL} checks")
        return 0
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(run())
