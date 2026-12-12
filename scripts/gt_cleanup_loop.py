#!/usr/bin/env python
"""反覆清 range_wide，直到收斂（plan → relabel A → split B → lint）。

預設 **dry-run**：只跑計畫階段並印出這一輪會做什麼，不改任何 GT／備份檔；
加 `--apply` 才真的套用（各工具自己會把 GT 備份成 `<檔名>.<UTC>.bak` 並記進
自己的 log）。dry-run 的計畫／lint JSON 寫在 `data/.tmp/`（可重建、已 gitignore）。

嚴格判定：任何子程序 rc != 0 就算失敗，印出**完整** stderr 後立即停止
（`gt_lint.py` 的 rc=1 代表「有 error 級 issue」，是資料狀態而非工具失敗，
所以 lint 只接受 rc ∈ {0, 1}，其餘照樣失敗）。
收斂條件：linter 的 **error 級 issue 為 0**（不是只看 range_wide），且 range_wide 為 0。

用法：
    python -X utf8 scripts/gt_cleanup_loop.py                 # dry-run
    python -X utf8 scripts/gt_cleanup_loop.py --apply          # 真的套用
    python -X utf8 scripts/gt_cleanup_loop.py --apply --rounds 3
    python -X utf8 scripts/gt_cleanup_loop.py --dry-run --workdir data/.tmp/loop
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, *args: str, ok_rc: tuple[int, ...] = (0,)) -> None:
    """跑一支子程序；rc 不在 ok_rc 就印完整輸出並中止整個迴圈。"""
    r = subprocess.run([PY, "-X", "utf8", str(ROOT / "scripts" / script), *args],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=ROOT)
    if r.returncode not in ok_rc:
        print(f"[{script} rc={r.returncode}]", file=sys.stderr)
        if r.stdout:
            print(r.stdout, file=sys.stderr)
        print(r.stderr or "(沒有 stderr)", file=sys.stderr)
        raise SystemExit(f"{script} 失敗 rc={r.returncode}")
    for line in (r.stdout or "").strip().splitlines()[:3]:
        print("   ", line)


def lint(path: Path) -> dict:
    # gt_lint 的 rc=1 = 有 error 級 issue（資料狀態），不是執行失敗
    run("gt_lint.py", "--out", str(path), "--limit", "0", ok_rc=(0, 1))
    if not path.exists():
        raise SystemExit(f"gt_lint.py 沒有產出 {path}（rc 在容許範圍但沒有 JSON，視為執行失敗）")
    d = json.loads(path.read_text(encoding="utf-8"))
    errs = sum(1 for f in d["files"] for i in f["issues"] if i["level"] == "error")
    wide = d["totals"]["by_code"].get("range_wide", 0)
    print(f"   error 級 issue {errs}｜range_wide {wide}｜檔案 {d['totals']['files']}")
    return {"errors": errs, "range_wide": wide}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="清 range_wide 的反覆套用迴圈（預設 dry-run）",
        epilog="exit code：0 = 收斂（或 dry-run 完成）；1 = 跑滿輪數仍未收斂；"
               "子程序 rc!=0 一律立即中止（gt_lint rc=1 視為資料狀態，不中止）",
    )
    ap.add_argument("--apply", action="store_true",
                    help="真的套用（預設 dry-run：不動 data/labelled）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只印計畫（預設行為；與 --apply 互斥）")
    ap.add_argument("--rounds", type=int, default=4, help="最多幾輪（預設 4）")
    ap.add_argument("--workdir", default=None,
                    help="計畫／lint 輸出目錄（預設：dry-run 用 data/.tmp/gt_cleanup_*，--apply 用 docs/）")
    args = ap.parse_args()
    if args.apply and args.dry_run:
        ap.error("--apply 與 --dry-run 不能同時給")
    do_apply = args.apply and not args.dry_run

    mode = ["--apply"] if do_apply else ["--dry-run"]
    if args.workdir:
        base = Path(args.workdir)
    elif do_apply:
        base = ROOT / "docs"
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = ROOT / "data" / ".tmp" / f"gt_cleanup_{stamp}"
    base.mkdir(parents=True, exist_ok=True)
    if not do_apply:
        print(f"dry-run（不動 GT）：計畫/lint → {base}；加 --apply 才會套用")

    rounds = args.rounds if do_apply else 1
    last: dict = {"errors": 0, "range_wide": 0}
    for rnd in range(1, rounds + 1):
        print(f"round {rnd}（{'apply' if do_apply else 'dry-run'}）")
        wide = base / "gt_range_wide_plan.json"
        run("gt_range_wide_plan.py", "--out", str(wide))
        run("gt_range_relabel.py", *mode, "--plan", str(wide))

        split = base / "gt_range_split_plan.json"
        docs_wide = ROOT / "docs" / "gt_range_wide_plan.json"
        if do_apply or docs_wide.exists():
            if not do_apply:
                print("   [note] B 類切段以既有 docs/gt_range_wide_plan.json 為輸入"
                      "（該工具未提供 --in）")
            run("gt_range_split_plan.py", "--out", str(split))
            run("gt_range_apply_b.py", *mode, "--plan", str(split))
        else:
            print("   [skip] 沒有 docs/gt_range_wide_plan.json，且 dry-run 不寫 docs → 跳過 B 類")

        # gt_fix_endpoints 預設就是 dry-run；只有 --apply 才寫檔
        run("gt_fix_endpoints.py", *(["--apply"] if do_apply else []))
        last = lint(base / f"gt_lint_loop{rnd}.json")
        if last["errors"] == 0 and last["range_wide"] == 0:
            print(f"收斂於 round {rnd}")
            return 0

    if not do_apply:
        print(f"dry-run 完成（未套用）：目前 error {last['errors']}、range_wide {last['range_wide']}")
        print("要真的迭代到收斂請加 --apply")
        return 0
    print(f"{rounds} 輪未收斂（error {last['errors']}｜range_wide {last['range_wide']}）")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
