"""挑跨行業板塊的場外基金候選，並回報各自可用的資料區間。

用途：使用者要求「再找基金，最好涵蓋不同行業板塊」。做法是先從 akshare 的
基金名稱表按板塊關鍵字篩，再用專案自己的抓取層（累計淨值、有快取）確認每檔
真的有足夠歷史，最後由人（lead）挑一檔一行。

不寫任何檔案到 data/，只印表格。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = Path(r"C:\Users\user\anaconda3\envs\machine_learning")
os.environ["PATH"] = str(ENV / "Library" / "bin") + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(str(ENV / "Library" / "bin"))
    except OSError:
        pass

sys.path.insert(0, str(ROOT))

SECTORS: dict[str, tuple[str, ...]] = {
    "醫藥醫療": ("医药", "医疗", "生物"),
    "半導體晶片": ("半導體", "芯片", "晶片"),
    "新能源": ("新能源", "光伏", "電池", "碳中和"),
    "消費白酒": ("消費", "白酒", "食品飲料"),
    "金融銀行": ("银行", "证券", "保险"),
    "軍工國防": ("軍工", "國防", "航天"),
    "地產基建": ("地产", "基建", "建筑"),
    "有色黃金": ("有色", "黄金", "稀有"),
    "農業養殖": ("农业", "养殖", "农牧"),
    "傳媒遊戲": ("传媒", "游戏", "文娱"),
    "煤炭化工": ("煤炭", "化工", "鋼鐵"),
    "汽車": ("汽车", "智能车", "车联"),
    "科技AI": ("科技", "人工智能", "計算機", "軟件"),
    "環保電力": ("环保", "电力", "公用"),
}

BAD_TYPE = ("貨幣", "債券", "純債", "定開", "理財", "保本")
BAD_NAME = ("貨幣", "債", "定期", "存單", "短融", "發起式")
MAX_PER_SECTOR = 6


def fund_table():
    import akshare as ak

    df = ak.fund_name_em()
    df = df.rename(columns={"基金代码": "code", "基金简称": "name", "基金类型": "type"})
    return df[["code", "name", "type"]]


def main() -> None:
    from trendseg import fetch

    df = fund_table()
    print(f"akshare 基金總數 {len(df)}", flush=True)
    mask_type = df["type"].astype(str).str.contains("股票|混合|指數|联接|聯接|QDII", regex=True)
    mask_bad = df["type"].astype(str).str.contains("|".join(BAD_TYPE), regex=True)
    pool = df[mask_type & ~mask_bad].copy()
    pool["code"] = pool["code"].astype(str).str.zfill(6)
    pool = pool.sort_values("code")
    print(f"股票/混合/指數/QDII 類 {len(pool)}", flush=True)

    rows = []
    for sector, words in SECTORS.items():
        pat = "|".join(words)
        hits = pool[pool["name"].astype(str).str.contains(pat, regex=True)]
        hits = hits[~hits["name"].astype(str).str.contains("|".join(BAD_NAME), regex=True)]
        picked = hits.head(MAX_PER_SECTOR)
        print(f"\n== {sector}: 命中 {len(hits)}，檢查前 {len(picked)} ==", flush=True)
        for _, r in picked.iterrows():
            code, name = r["code"], str(r["name"])
            try:
                res = fetch.cached_nav(code, timeout=15.0)
            except Exception as exc:  # noqa: BLE001 - 只是探測
                print(f"  {code} {name[:18]:<18} 抓取失敗 {type(exc).__name__}: {exc}", flush=True)
                continue
            first, last = res.first, res.last
            days = len(res.frame)
            flag = "OK" if days >= 400 else "短"
            print(
                f"  {code} {name[:18]:<18} {first}..{last} {days:>5} 日 {flag}  {r['type']}",
                flush=True,
            )
            if days >= 400:
                rows.append((sector, code, name, first, last, days, str(r["type"])))

    print(f"\n可用候選 {len(rows)} 檔（>=400 交易日）", flush=True)


if __name__ == "__main__":
    main()
