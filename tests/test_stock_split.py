"""tests/test_stock_split.py — 股票 split/manifest 自檢（純 assert）。"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def main() -> int:
    check(SS.market_of("600519") == "A", "A 股純數字")
    check(SS.market_of("000001") == "A", "A 股 000001")
    check(SS.market_of("AAPL") == "US", "美股字母")
    check(SS.market_of(" TSLA ") == "US", "strip 後判 US")

    # _allocate
    check(SS._allocate(10, [0.7, 0.15, 0.15]) == (2, 2), "n=10 → dev2 test2")
    check(SS._allocate(4, [0.7, 0.15, 0.15]) == (1, 1), "n=4 → dev1 test1 train2")
    check(SS._allocate(3, [0.7, 0.15, 0.15]) == (1, 1), "n=3 → dev1 test1 train1")
    check(SS._allocate(2, [0.7, 0.15, 0.15]) == (0, 0), "n=2 → 全 train")
    check(SS._allocate(20, [0.7, 0.15, 0.15]) == (3, 3), "n=20 → dev3 test3")

    cfg = {"stock_split": {"seed": 20261218, "ratios": [0.70, 0.15, 0.15], "stratify_by": "market"}}
    syms = [f"{600000 + i}" for i in range(20)] + [f"TST{i:02d}" for i in range(20)]
    sp = SS.make_split(syms, cfg)
    check(set(sp["train"]) | set(sp["dev"]) | set(sp["test"]) == set(syms), "所有 symbol 都被分配")
    check(not (set(sp["train"]) & set(sp["dev"])), "train/dev 不重疊")
    check(not (set(sp["train"]) & set(sp["test"])), "train/test 不重疊")
    check(not (set(sp["dev"]) & set(sp["test"])), "dev/test 不重疊")
    check(len(sp["test"]) == 6, "20+20 symbol → test 6 檔（每市場 3）")
    check(len(sp["dev"]) == 6, "dev 6 檔")
    check(sp["seed"] == 20261218 and sp["ratios"] == [0.7, 0.15, 0.15], "seed/ratios 紀錄")
    check(set(sp["markets"]) == {"A", "US"}, "市場分層 A/US")
    for m in ("A", "US"):
        check(len(sp["markets"][m]["test"]) >= 1, f"{m} 至少 1 test")
        check(len(sp["markets"][m]["dev"]) >= 1, f"{m} 至少 1 dev")
    sp2 = SS.make_split(syms, cfg)
    check(sp == sp2, "同 seed 決定性一致")
    sp3 = SS.make_split(syms, cfg, seed=1)
    check(sp3["by_symbol"] != sp["by_symbol"], "不同 seed 不同切分")
    # A 股 symbol 不可能跑到 US 之外；字母 ticker 都在 US
    for s in sp["test"]:
        exp = "A" if s.isdigit() else "US"
        check(sp["markets"][exp]["test"] and s in sp["markets"][exp]["test"], "test symbol 標在正確市場")
    # 非法設定
    for bad in (
        {"stock_split": {"ratios": [0.5, 0.5]}},
        {"stock_split": {"ratios": [0.0, 0.0, 0.0]}},
        {"stock_split": {"stratify_by": "sector"}},
    ):
        raised = False
        try:
            SS.make_split(syms, bad)
        except ValueError:
            raised = True
        check(raised, f"非法設定 raise ValueError: {bad}")

    # extend_split：保留舊 symbol 分組，只加入新 symbol（v3 批次計畫用）
    base_doc = {
        "by_symbol": {"600519": "train", "AAPL": "test"},
        "seed": 20261218,
        "ratios": [0.70, 0.15, 0.15],
    }
    ext = SS.extend_split(base_doc, {"000858": "dev", "COST": "dev", "META": "test"})
    check(ext["by_symbol"]["600519"] == "train" and ext["by_symbol"]["AAPL"] == "test", "extend 保留舊 split")
    check(ext["by_symbol"]["000858"] == "dev" and ext["by_symbol"]["COST"] == "dev", "extend 加入新 split")
    check(ext["train"] == ["600519"], "extend train 清單")
    check(set(ext["dev"]) == {"000858", "COST"}, "extend dev 清單")
    check(set(ext["test"]) == {"AAPL", "META"}, "extend test 清單")
    check(ext["markets"]["A"]["dev"] == ["000858"], "extend A 股市場分組")
    check(ext["markets"]["US"]["test"] == ["AAPL", "META"], "extend 美股市場分組")
    check(ext["markets"]["US"]["n_symbols"] == 3, "extend n_symbols")
    check(ext["seed"] == 20261218 and ext["ratios"] == [0.7, 0.15, 0.15], "extend seed/ratios")
    check(SS.extend_split(base_doc, {"AAPL": "test"})["by_symbol"] == base_doc["by_symbol"], "extend 同指派幂等")
    for bad in (
        lambda: SS.extend_split(base_doc, {"AAPL": "dev"}),
        lambda: SS.extend_split(base_doc, {"NEW": "holdout"}),
        lambda: SS.extend_split({}, {"NEW": "train"}),
        lambda: SS.extend_split({"by_symbol": {"X": "bad"}}, {}),
    ):
        raised = False
        try:
            bad()
        except ValueError:
            raised = True
        check(raised, "extend 非法指派 raise ValueError")
    check(ext["by_symbol"] == base_doc["by_symbol"] | {"000858": "dev", "COST": "dev", "META": "test"}, "extend 不改動輸入")

    # manifest：mock 檔目錄
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lab = tmp / "labelled"
        lab.mkdir()
        raw_dir = tmp / "raw"
        raw_dir.mkdir()
        entries = []
        for i, sym in enumerate(sorted(syms)):
            s = date(2020, 1, 2 + i % 5)
            e = date(2020, 3, 2 + i % 5)
            p = lab / f"{sym}_{s:%Y%m%d}_{e:%Y%m%d}.csv"
            p.write_text("fund,start_date,end_date,label,scale,source,note\n", encoding="utf-8")
            entries.append(SimpleNamespace(fund=sym, start=s, end=e, path=p, days=40))

        orig_le = D.list_label_entries
        orig_ln = D.load_window_nav
        orig_ll = SS.load_labels
        try:
            D.list_label_entries = lambda cfg_: list(entries)
            D.load_window_nav = lambda fund, s, e, cfg=None: pd.DataFrame(
                {"nav": [1.0] * 40}
            )
            SS.load_labels = lambda path: pd.DataFrame(
                [
                    {"label": "up", "scale": "main", "start_date": date(2020, 1, 2), "end_date": date(2020, 1, 20)},
                    {"label": "down", "scale": "main", "start_date": date(2020, 1, 21), "end_date": date(2020, 2, 20)},
                ]
            )
            mcfg = {
                "data": {"raw_dir": str(raw_dir), "label_dir": str(lab)},
                "stock_split": {
                    "seed": 20261218, "ratios": [0.70, 0.15, 0.15], "stratify_by": "market",
                    "freeze_file": str(tmp / "split_v1.json"),
                },
            }
            doc = SS.build_manifest(mcfg, force=True)
            check(len(doc["windows"]) == len(syms), "manifest windows 數")
            check(set(doc["by_symbol"]) == set(syms), "by_symbol 覆蓋所有 symbol")
            check(doc["version"] == SS.MANIFEST_VERSION, "version")
            check(all(r["segments"] == 2 and r["trading_days"] == 40 for r in doc["windows"]), "rows 統計")
            check(all(doc["by_symbol"][r["symbol"]] == r["split"] for r in doc["windows"]), "row split 一致")
            check(all(r["sha256"] and len(r["sha256"]) == 64 for r in doc["windows"]), "sha256 紀錄")
            check(len({r["key"] for r in doc["windows"]}) == len(syms), "key 唯一")
            # write / load
            p = SS.write_manifest(doc, tmp / "split_v1.json")
            check(p.exists(), "write_manifest 寫檔")
            loaded = SS.load_manifest(tmp / "split_v1.json", mcfg)
            check(loaded["by_symbol"] == doc["by_symbol"], "load_manifest 一致")
            # 再讀不 force：沿用凍結 by_symbol
            doc_again = SS.build_manifest(mcfg)
            check(doc_again["by_symbol"] == doc["by_symbol"], "不 force 沿用凍結 split")
            # 新版本：freeze_file 不存在時沿用 base_file 的凍結 by_symbol
            base_path = tmp / "base_v1.json"
            SS.write_manifest(doc, base_path)
            mcfg2 = {
                "data": {"raw_dir": str(raw_dir), "label_dir": str(lab)},
                "stock_split": {
                    "seed": 20261218, "ratios": [0.70, 0.15, 0.15], "stratify_by": "market",
                    "version": "stock_split_v2",
                    "base_file": str(base_path),
                    "freeze_file": str(tmp / "split_v2.json"),
                },
            }
            doc_v2 = SS.build_manifest(mcfg2)
            check(doc_v2["by_symbol"] == doc["by_symbol"], "新版本沿用 base_file 凍結分組")
            check(doc_v2["version"] == "stock_split_v2", "新版本 version 由 config 指定")
            check(len(doc_v2["windows"]) == len(syms), "新版本刷新窗口列")
            check(not (tmp / "split_v2.json").exists(), "build_manifest 本身不寫檔")
            # 新符號不在凍結 by_symbol → 拒絕
            new_path = lab / "NEWSYM_20200102_20200302.csv"
            new_path.write_text("fund,start_date,end_date,label,scale,source,note\n", encoding="utf-8")
            new_entry = SimpleNamespace(
                fund="NEWSYM", start=date(2020, 1, 2), end=date(2020, 3, 2),
                path=new_path, days=40,
            )
            entries.append(new_entry)
            raised = False
            try:
                SS.build_manifest(mcfg)
            except ValueError:
                raised = True
            check(raised, "凍結後新增符號 → 拒絕（需 --force 版本）")
            entries.pop()
            # force 重算：新符號併入
            entries.append(new_entry)
            doc_new = SS.build_manifest(mcfg, force=True)
            check(doc_new["by_symbol"]["NEWSYM"] in ("train", "dev", "test"), "force 重算含新符號")
            check(doc_new.get("stratify_by") == "market", "stratify_by 紀錄")
            check(set(doc_new["markets"]) == {"A", "US"}, "markets 區塊")
            for m, block in doc_new["markets"].items():
                check(block["n_symbols"] == len(block.get("train", [])) + len(block.get("dev", [])) + len(block.get("test", [])), "markets n_symbols 一致")
        finally:
            D.list_label_entries = orig_le
            D.load_window_nav = orig_ln
            SS.load_labels = orig_ll

    # test freeze：test 窗口 + 標籤/原始淨值 hash 的封存與驗證（純 assert）
    with tempfile.TemporaryDirectory() as td2:
        root2 = Path(td2)
        lab2 = root2 / "lab"
        lab2.mkdir()
        label_csv = lab2 / "AAA_20200102_20200110.csv"
        label_text = "fund,start_date,end_date,label,scale,source,note\n"
        label_csv.write_text(label_text, encoding="utf-8")
        label_sha = hashlib.sha256(label_csv.read_bytes()).hexdigest()
        test_row = {
            "key": "AAA_20200102_20200110",
            "symbol": "AAA",
            "market": "US",
            "file": "lab/AAA_20200102_20200110.csv",
            "sha256": label_sha,
            "split": "test",
            "start": "2020-01-02",
            "end": "2020-01-10",
            "trading_days": 7,
            "segments": 2,
        }
        mini_manifest = {
            "version": "stock_split_test",
            "split": {"train": ["CCC"], "dev": ["DDD"], "test": ["AAA"]},
            "windows": [test_row],
        }
        frozen = SS.freeze_test_doc(
            mini_manifest,
            manifest_path=root2 / "manifest.json",
            frozen_at="2026-12-21T00:00:00",
            reason="unit test",
        )
        check(frozen["freeze_version"] == SS.FREEZE_VERSION, "freeze_version")
        check(frozen["n_test_symbols"] == 1 and frozen["n_test_windows"] == 1, "freeze 統計")
        check(frozen["test_windows"][0]["nav_file"] is None, "freeze 未給 cfg 時不記錄 nav")
        check(SS.verify_test_freeze(frozen, mini_manifest, root=root2)["ok"], "freeze 驗證通過")
        # 封存後改標籤檔 → hash 驗證失敗
        label_csv.write_text("changed", encoding="utf-8")
        raised = False
        try:
            SS.verify_test_freeze(frozen, mini_manifest, root=root2)
        except ValueError:
            raised = True
        check(raised, "封存標籤檔被改 → 拒絕")
        label_csv.write_text(label_text, encoding="utf-8")
        # freeze digest 被改 → 拒絕
        bad_freeze = json.loads(json.dumps(frozen))
        bad_freeze["test_windows"][0]["segments"] = 99
        bad_freeze["test_windows_sha256"] = SS.test_windows_digest(bad_freeze["test_windows"])
        bad_freeze["n_test_windows"] = 1
        raised = False
        try:
            SS.verify_test_freeze(bad_freeze, mini_manifest, root=root2)
        except ValueError:
            raised = True
        check(raised, "manifest row 與 freeze 不一致 → 拒絕")
        # manifest 的 test rows 被移除/改動 → 拒絕
        manifest_changed = json.loads(json.dumps(mini_manifest))
        manifest_changed["windows"] = []
        raised = False
        try:
            SS.verify_test_freeze(frozen, manifest_changed, root=root2)
        except ValueError:
            raised = True
        check(raised, "manifest test rows 被移除 → 拒絕")
        # test symbol 洩漏到 train → 建立 freeze 時拒絕
        leak_manifest = json.loads(json.dumps(mini_manifest))
        leak_manifest["split"]["train"] = ["CCC", "AAA"]
        raised = False
        try:
            SS.freeze_test_doc(leak_manifest)
        except ValueError:
            raised = True
        check(raised, "test 符號洩漏到 train → 拒絕")
        # 原始淨值檔 hash 也納入封存
        nav_csv = root2 / "raw" / "AAA_nav.csv"
        nav_csv.parent.mkdir()
        nav_csv.write_text("Date,NAV\n2020-01-02,1.0\n", encoding="utf-8")
        frozen_nav = SS.freeze_test_doc(
            mini_manifest,
            nav_paths={"AAA_20200102_20200110": nav_csv},
            frozen_at="2026-12-21T00:00:00",
        )
        check(
            frozen_nav["test_windows"][0]["nav_file"] is not None
            and len(frozen_nav["test_windows"][0]["nav_sha256"]) == 64,
            "freeze 記錄原始淨值檔",
        )
        check(SS.verify_test_freeze(frozen_nav, mini_manifest, root=root2)["ok"], "freeze nav 驗證通過")
        nav_csv.write_text("tampered", encoding="utf-8")
        raised = False
        try:
            SS.verify_test_freeze(frozen_nav, mini_manifest, root=root2)
        except ValueError:
            raised = True
        check(raised, "封存原始淨值被改 → 拒絕")

    # manifest_path()
    check(str(SS.manifest_path({"stock_split": {"freeze_file": "data/stock/split_v1.json"}})).endswith("split_v1.json"), "manifest_path 由 config")
    check(SS.manifest_path({"stock_split": {"freeze_file": str(Path(td) / "x.json")}}) == Path(td) / "x.json", "manifest_path 絕對路徑")
    check(SS.manifest_path(None, path=Path("foo.json")).name == "foo.json", "manifest_path 顯式 path")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
