"""列出／開啟「可疑 GT 段」，逐一複核（不改標註）。

兩種模式：
    conflict  端點方向矛盾（up 段卻淨跌、down 段卻淨漲）——實測 0 段
    leak      段內越界（up 段內部高點高於終點 >門檻）——目前最大的 GT 噪聲來源

用法：
    python scripts/gt_conflicts.py                       # conflict 模式，掃描並存清單
    python scripts/gt_conflicts.py --mode leak --list    # 段內越界清單（預設門檻 10%）
    python scripts/gt_conflicts.py --mode leak --open 3  # 掃描（或讀既有清單）開標注器複核第 3 筆
    python scripts/gt_conflicts.py --open 3 --no-scan    # 沿用既有清單，直接開
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from trendseg import conflicts as C  # noqa: E402

DEFAULT_OUT = ROOT / "data" / ".tmp" / "gt_conflicts.json"


def _load_or_scan(
    out: Path, rescan: bool, mode: str, min_overshoot: float
) -> dict:
    if not rescan and out.exists():
        payload = C.load_conflicts(out)
        cached = abs(float(payload.get("min_overshoot", 0.0)) - float(min_overshoot)) < 1e-9
        if payload.get("mode", "conflict") == mode and cached:
            return payload
    payload = C.scan_conflicts(mode=mode, min_overshoot=min_overshoot)
    C.save_conflicts(payload, out)
    return payload


def _print_summary(payload: dict, out: Path, limit: int = 40) -> None:
    total = payload.get("total", 0)
    mode = payload.get("mode", "conflict")
    title = "端點矛盾段" if mode == "conflict" else f"段內越界段（>={payload.get('min_overshoot', 0):.0%}）"
    print(
        f"{title}：{total} 段，分布於 {payload.get('windows_with_conflicts', 0)} 窗"
        f"（掃描 {payload.get('windows_scanned', 0)} 窗、跳過 {len(payload.get('skipped', []))}）"
    )
    print(f"清單：{out}")
    if payload.get("skipped"):
        print("跳過：", ", ".join(s["file"] for s in payload["skipped"][:5]))
    if not total:
        print("沒有符合條件的段。")
        return
    score_head = "越界" if mode == "leak" else "位移"
    print(f"\n{'#':>4}  {'檔名':38s} {'標籤':5s} {score_head:>8s} {'位移':>8s} {'日數':>5s}  區間")
    for i, c in enumerate(payload["conflicts"][:limit], 1):
        print(
            f"{i:>4}  {c['file']:38s} {c['label']:5s} {c['severity']:>8.2%} {c['delta']:>+8.2%} "
            f"{c['days']:>5d}  {c['start']}~{c['end']}"
        )
    if total > limit:
        print(f"…（僅列前 {limit} 筆；其餘見 JSON）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="列出／開啟端點矛盾的 GT 段")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=("conflict", "leak"), default="conflict", help="可疑段種類")
    ap.add_argument("--min-overshoot", type=float, default=C.LEAK_MIN_OVERSHOOT, help="leak 模式門檻（log 空間，0.10＝10%）")
    ap.add_argument("--list", action="store_true", help="印出清單")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--open", type=int, default=0, metavar="N", help="開第 N 筆（1 起）")
    ap.add_argument("--no-scan", action="store_true", help="沿用既有清單，不重掃")
    args = ap.parse_args(argv)

    payload = _load_or_scan(
        args.out, rescan=not args.no_scan, mode=args.mode, min_overshoot=args.min_overshoot
    )
    _print_summary(payload, args.out, args.limit)
    if not args.open:
        return 0
    items = payload.get("conflicts", [])
    if not 1 <= args.open <= len(items):
        print(f"錯誤：--open 需介於 1..{len(items)}", file=sys.stderr)
        return 2
    c = items[args.open - 1]
    cmd = C.review_cmd(c, args.open, len(items), args.out)
    print(f"\n開啟標注器複核第 {args.open}/{len(items)} 筆：{c['file']} {c['label']} {c['start']}~{c['end']}")
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
