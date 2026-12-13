# -*- coding: utf-8 -*-
"""可重現的 train/dev/test 清單（manifest），以及既有訓練資料集的洩漏稽核。

用法::

    python scripts/build_train_manifest.py           # 寫 docs/train_manifest.json
    python scripts/build_train_manifest.py --audit   # 另掃 data/.tmp/*.npz 的 meta 稽核

背景
----
`stage0_split()` 的切分完全決定性（md5 排序，不看資料），但 repo 裡沒有任何檔案
記錄「哪些窗口屬於哪一組」。訓練資料集是 ad-hoc 的 `data/.tmp/*.npz`，而
`artifacts/stage1_model.pkl`、`artifacts/stage2_*_params.npz` 沒帶來源資訊，
所以「test 8 檔有沒有混進訓練」無法回答。

`--audit` 讀每個 npz 的 ``meta_json["funds"]``（`train_data.save_dataset()` 一定會
寫），和 test 8 檔取交集；有交集就是洩漏。沒有 meta 的 npz 標成「來歷不明」。

Exit code：0 = 無洩漏；1 = 發現洩漏。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.baseline import split_for_codes  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "train_manifest.json"
AUDIT_GLOBS = ("data/.tmp/*.npz", "artifacts/*.npz", "artifacts/*.pkl")


def _iso(value) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def build_manifest(entries, cfg, split_mode: str | None = None) -> tuple[dict, list[dict]]:
    """由 `data/labelled` 的標注窗口產生 manifest；回傳 (split, windows)。"""
    mode = (split_mode or D.cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split = split_for_codes(sorted({e.fund for e in entries}), cfg=cfg, mode=mode)
    fund_split = {f: group for group, funds in split.items() for f in funds}

    windows: list[dict] = []
    for entry in entries:
        try:
            segments = len(load_labels(entry.path))
        except Exception:  # 壞檔不讓整份 manifest 失敗，記 0 並由 lint 管
            segments = 0
        windows.append(
            {
                "key": entry.path.stem,
                "fund": entry.fund,
                "start": _iso(entry.start),
                "end": _iso(entry.end),
                "split": fund_split[entry.fund],
                "segments": segments,
            }
        )

    # ---- 不變量：test/dev 窗口不得出現在 train 組 ----
    for group in ("dev", "test"):
        leaked = [w["key"] for w in windows if w["split"] == "train" and w["fund"] in set(split[group])]
        assert not leaked, f"train 組出現 {group} 的基金：{leaked[:5]}"
    assert len({w["key"] for w in windows}) == len(windows), "manifest 有重複窗口鍵"

    return split, windows


def audit(npz_globs, test_funds: set[str]) -> list[dict]:
    """掃描既有資料集/模型檔，回報各自用了哪些基金、有沒有碰到 test。"""
    rows: list[dict] = []
    seen: set[Path] = set()
    for pattern in npz_globs:
        for path in sorted(ROOT.glob(pattern)):
            if path in seen:
                continue
            seen.add(path)
            funds = None
            error = None
            try:
                with np.load(path, allow_pickle=False) as z:
                    if "meta_json" in z.files:
                        funds = json.loads(str(z["meta_json"])).get("funds")
            except Exception as exc:  # 非 npz / 參數檔 / 損壞
                error = f"{type(exc).__name__}: {exc}"
            if funds is None:
                rows.append(
                    {
                        "path": _rel(path),
                        "funds": None,
                        "leaked": None,
                        "note": "no meta_json（來歷不明）" if error is None else error,
                    }
                )
                continue
            fund_set = {str(f).strip().upper() for f in funds}
            leaked = sorted(fund_set & test_funds)
            rows.append(
                {
                    "path": _rel(path),
                    "funds": len(fund_set),
                    "leaked": leaked,
                    "note": "洩漏 test" if leaked else "clean",
                }
            )
    return rows


def audit_reports(glob_pattern: str, test_funds: set[str]) -> list[dict]:
    """稽核 `docs/*.json` 實驗報告：run_stage1/2 會把 ``train_instruments`` 寫進 JSON，
    這是最可靠的「這批數字用了哪些基金」證據。"""
    rows: list[dict] = []
    for path in sorted(ROOT.glob(glob_pattern)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict) or "train_instruments" not in payload:
            continue
        train = {str(f).strip().upper() for f in payload.get("train_instruments") or []}
        leaked = sorted(train & test_funds)
        rows.append(
            {
                "path": _rel(path),
                "train_instruments": len(train),
                "leaked": leaked,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="產生 train/dev/test manifest 並稽核資料集洩漏")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="manifest 輸出路徑")
    ap.add_argument("--audit", action="store_true", help="另掃 data/.tmp/artifacts 的 npz meta")
    ap.add_argument(
        "--split-mode",
        choices=("md5", "asset"),
        default=None,
        help="切分模式（覆寫 [split].mode；asset＝指數/個股/基金分池）",
    )
    args = ap.parse_args(argv)

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    split_mode = (args.split_mode or D.cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split, windows = build_manifest(entries, cfg, split_mode)

    n_by = {g: sum(1 for w in windows if w["split"] == g) for g in ("train", "dev", "test")}
    seg_by = {g: sum(w["segments"] for w in windows if w["split"] == g) for g in ("train", "dev", "test")}
    payload = {
        "generated_at": date.today().isoformat(),
        "generator": "scripts/build_train_manifest.py",
        "split_mode": split_mode,
        "split_rule": (
            "trendseg.baseline.stage0_split（md5 排序，決定性）"
            if split_mode == "md5"
            else "trendseg.baseline.stage0_split_by_asset（指數/個股/基金分池，各池 md5 排序，決定性）"
        ),
        "n_windows": len(windows),
        "n_windows_by_split": n_by,
        "n_segments_by_split": seg_by,
        "split": split,
        "windows": windows,
    }

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"  windows: train {n_by['train']} / dev {n_by['dev']} / test {n_by['test']}")
    print(f"  segments: train {seg_by['train']} / dev {seg_by['dev']} / test {seg_by['test']}")
    print(f"  test funds: {split['test']}")

    if not args.audit:
        return 0

    test_funds = {f.strip().upper() for f in split["test"]}

    reports = audit_reports("docs/*.json", test_funds)
    if reports:
        report_leaks = [r for r in reports if r["leaked"]]
        print(f"\n報告稽核: {len(reports)} 份帶 train_instruments → 洩漏 {len(report_leaks)}")
        for row in report_leaks:
            print(f"  LEAK  {row['path']}  訓練用了 {row['leaked']}")
        if not report_leaks:
            print(f"  全部乾淨（train_instruments 與 test {len(test_funds)} 檔無交集）")

    rows = audit(AUDIT_GLOBS, test_funds)
    leaked = [r for r in rows if r["leaked"]]
    unknown = [r for r in rows if r["funds"] is None]
    clean = [r for r in rows if r["funds"] is not None and not r["leaked"]]

    print(f"\naudit: {len(rows)} 檔 → clean {len(clean)} / 洩漏 {len(leaked)} / 來歷不明 {len(unknown)}")
    for row in leaked:
        print(f"  LEAK  {row['path']}  碰到 {row['leaked']}")
    for row in unknown:
        print(f"  ???   {row['path']}  {row['note']}")
    return 1 if leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
