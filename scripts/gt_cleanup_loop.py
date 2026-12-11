#!/usr/bin/env python
"""反覆清 range_wide，直到收斂（plan → relabel A → split B → lint）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, *args: str) -> None:
    r = subprocess.run([PY, "-X", "utf8", str(ROOT / "scripts" / script), *args],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    out = (r.stdout or "").strip().splitlines()
    if r.returncode not in (0, 1):
        print(r.stderr[-2000:])
        raise SystemExit(f"{script} failed rc={r.returncode}")
    for line in out[:2]:
        print("   ", line)


def lint(tag: str) -> dict:
    path = f"docs/gt_lint_{tag}.json"
    run("gt_lint.py", "--out", path, "--limit", "0")
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    t = d["totals"]
    print(f"   段 {t['segments']}｜error {t['by_code'].get('gap', 0) + t['by_code'].get('overlap', 0) + t['by_code'].get('too_short', 0) + t['by_code'].get('incomplete', 0)}"
          f"｜range_wide {t['by_code'].get('range_wide', 0)}")
    return t


def main() -> int:
    for rnd in range(1, 5):
        print(f"round {rnd}")
        run("gt_range_wide_plan.py", "--out", "docs/gt_range_wide_plan.json")
        run("gt_range_relabel.py", "--apply")
        run("gt_range_split_plan.py", "--out", "docs/gt_range_split_plan.json")
        run("gt_range_apply_b.py", "--apply")
        run("gt_fix_endpoints.py", "--apply")
        t = lint(f"loop{rnd}")
        if t["by_code"].get("range_wide", 0) == 0:
            print(f"收斂於 round {rnd}")
            return 0
    print("4 輪未收斂")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
