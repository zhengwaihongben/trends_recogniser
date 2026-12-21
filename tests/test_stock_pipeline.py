"""tests/test_stock_pipeline.py — 股票專用模型管線設定/隔離/入口自檢。"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def _load_script(name: str):
    p = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"_test_{name.replace('.py', '')}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    cfg = SC.load_stock_config()
    check(D.get_label_dir(cfg) == REPO_ROOT / "data" / "stock" / "labelled", "股票 label_dir 隔離")
    check(D.get_raw_dir(cfg) == REPO_ROOT / "data" / "stock" / "non_labelled", "股票 raw_dir 隔離")
    check(D.get_candidate_dir(cfg) == REPO_ROOT / "data" / "stock" / "candidates", "股票 candidate_dir 隔離")
    check(D.get_in_progress_dir(cfg) == REPO_ROOT / "data" / "stock" / "in_progress", "股票 in_progress_dir 隔離")
    check(D.get_retired_dir(cfg) == REPO_ROOT / "data" / "stock" / "retired_raw", "股票 retired_dir 隔離")

    ucfg = D.load_config()
    check(D.get_label_dir(cfg) != D.get_label_dir(ucfg), "股票 label_dir ≠ 統一模型 label_dir")
    check(D.get_raw_dir(cfg) != D.get_raw_dir(ucfg), "股票 raw_dir ≠ 統一模型 raw_dir")
    check(cfg.get("split", {}).get("mode") == "md5", "股票設定 —預設不污染統一 split 設定（md5）")

    check("stock_decode" in cfg, "[stock_decode] 存在")
    sd = cfg.get("stock_decode", {})
    check(sd.get("boundary_weight") is not None and sd.get("candidate_top_k") is not None, "stock_decode 關鍵參數")
    check(sd.get("class_score_scale", "none") in ("none", "length"), "stock_decode class_score_scale")
    check("segment_model" in cfg, "[segment_model] 存在")
    cwm = cfg.get("segment_model", {}).get("class_weight_mult")
    check(isinstance(cwm, (list, tuple)) and len(cwm) == 4 and all(float(v) > 0 for v in cwm),
          "segment_model class_weight_mult 為 4 個正數")
    check(isinstance(sd.get("class_bias_up"), (int, float))
          and isinstance(sd.get("class_bias_down"), (int, float))
          and isinstance(sd.get("class_bias_range"), (int, float)), "stock_decode class_bias 欄位")
    check(cfg.get("assets", {}).get("stocks") and "600519" in cfg["assets"]["stocks"], "股票清單含 600519")
    check(SS.manifest_path(cfg).name == Path(cfg["stock_split"]["freeze_file"]).name
          and SS.manifest_path(cfg).exists(), "split manifest 路徑（config freeze_file）")
    check(SC.load_stock_config(REPO_ROOT / "config.stock.toml") == cfg, "明確路徑讀設定一致")

    # gt_positions / segments_from_positions roundtrip
    idx = pd.bdate_range("2024-01-01", periods=20)
    rows = [
        {"label": "up", "scale": "main", "start_date": idx[0].date(), "end_date": idx[5].date()},
        {"label": "down", "scale": "main", "start_date": idx[6].date(), "end_date": idx[12].date()},
        {"label": "range", "scale": "main", "start_date": idx[13].date(), "end_date": idx[19].date()},
    ]
    gdf = pd.DataFrame(rows)
    pos = SC.gt_positions(gdf, idx)
    check(pos == [(0, 6, 0), (6, 13, 1), (13, 20, 2)], f"gt_positions（got {pos}）")
    segs = SC.segments_from_positions(pos, idx)
    check([(s, e, l) for s, e, l in segs] == [(idx[0], idx[5], "up"), (idx[6], idx[12], "down"), (idx[13], idx[19], "range")], "segments_from_positions")
    check(SC.gt_positions(pd.DataFrame([]), idx) == [], "空金標")
    check(SC.segments_from_positions([], idx) == [], "空位置段")

    # 訓練腳本 gate：未帶 --i-know-this-trains / TRENDSEG_ALLOW_TRAIN 必須拒絕
    env = {k: v for k, v in os.environ.items() if k != "TRENDSEG_ALLOW_TRAIN"}
    for script, extra in (
        ("train_stock_segment.py", ["--seed", "0"]),
        ("train_stock_dense.py", ["--seed", "0"]),
    ):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(REPO_ROOT / "scripts" / script), *extra],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        check(proc.returncode != 0, f"{script} 未授權訓練須 non-zero（got {proc.returncode}）")
        check("拒絕" in out or "i-know" in out, f"{script} 拒絕訊息")

    # predict_stock args
    ps = _load_script("predict_stock.py")
    a = ps.parse_args(["--code", "600519", "--start", "2020-01-02", "--end", "2020-06-30"])
    check(a.code == "600519" and a.start == "2020-01-02" and a.end == "2020-06-30", "predict_stock parse_args")
    check(a.config.endswith("config.stock.toml"), "predict_stock 預設股票 config")
    check(hasattr(ps, "main"), "predict_stock main")
    check(ps.LABEL_ZH == {"up": "上漲", "down": "下跌", "range": "盤整"}, "LABEL_ZH 對應")

    # eval_stock_model args
    ev = _load_script("eval_stock_model.py")
    a2 = ev.parse_args(["--split", "dev", "--tol", "0,1,2,5"])
    check(a2.split == "dev" and a2.tol == "0,1,2,5", "eval_stock_model parse_args")
    check(hasattr(ev, "main"), "eval_stock_model main")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
