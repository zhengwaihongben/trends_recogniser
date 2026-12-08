"""列出 data/labelled 內每檔基金的名稱與窗口數（只讀網路查名稱，不寫檔）。"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"^((?:\d+|[A-Za-z]{2}\d{6}))_(\d{8})_(\d{8})$")
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://fund.eastmoney.com/"}


def fund_name(code: str) -> str:
    if code.startswith(("SH", "SZ")):
        return {"SH000001": "上證指數", "SZ399001": "深證成指", "SH000300": "滬深300",
                "SZ399006": "創業板指"}.get(code.upper(), code)
    url = f"https://fundsuggest.eastmoney.com/FundSearch/api/FundSearchAPI.ashx?m=1&key={code}"
    try:
        text = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=10).read()
        data = json.loads(text.decode("utf-8", "replace"))
        for item in data.get("Datas") or []:
            if str(item.get("CODE")) == code and item.get("NAME"):
                return str(item["NAME"])
    except Exception as exc:  # noqa: BLE001
        return "ERR:" + type(exc).__name__
    # 退路：pingzhongdata 的 fS_name
    try:
        text = urllib.request.urlopen(
            urllib.request.Request(f"https://fund.eastmoney.com/pingzhongdata/{code}.js", headers=UA),
            timeout=20).read().decode("utf-8", "replace")
        m = re.search(r'fS_name\s*=\s*"(.*?)"', text)
        return m.group(1) if m else "?"
    except Exception as exc:  # noqa: BLE001
        return "ERR:" + type(exc).__name__


def main() -> int:
    groups: dict[str, list[str]] = {}
    for path in sorted((ROOT / "data" / "labelled").glob("*.csv")):
        m = PAT.match(path.stem)
        if not m:
            print("SKIP", path.name)
            continue
        groups.setdefault(m.group(1), []).append(path.name)
    for code in sorted(groups):
        print(code, fund_name(code), len(groups[code]), "|".join(groups[code]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
