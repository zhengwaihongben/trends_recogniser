"""挑「2010 年代就有資料」的板塊基金候選。

跟 pick_sector_funds.py 的差別：候選按代碼升序（代碼越早、成立越早），且只保留
第一筆淨值早於 --cutoff 的基金，用來找 2010–2019 的早期窗口。只印表格，不寫檔。
"""
from __future__ import annotations

import argparse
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
    "醫藥醫療": ("医药", "医疗"),
    "消費": ("消费", "食品饮料", "白酒"),
    "金融地產": ("金融", "银行", "证券", "地产"),
    "資源有色": ("资源", "有色", "黄金", "矿产"),
    "能源煤炭": ("能源", "煤炭", "石油"),
    "新能源環保": ("新能源", "环保", "低碳"),
    "科技信息": ("科技", "信息", "互联网", "计算机"),
    "傳媒": ("传媒", "文化"),
    "軍工": ("军工", "国防", "航天"),
    "農業": ("农业", "养殖", "农牧"),
    "汽車": ("汽车",),
    "基建地產": ("基建", "建筑"),
    "海外港股": ("恒生", "港股", "香港", "海外", "纳斯达克"),
    "半導體": ("半导体", "芯片"),
}

BAD_TYPE = ("货币", "债券", "纯债", "定开", "理财", "保本")
BAD_NAME = ("货币", "债", "定期", "存单", "短融", "发起式", "后端", "美元")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2012-12-31", help="第一筆淨值必須早於此日")
    ap.add_argument("--max-check", type=int, default=20, help="每個板塊最多檢查幾檔")
    ap.add_argument("--keep", type=int, default=3, help="每個板塊最多留下幾檔")
    args = ap.parse_args()

    import akshare as ak

    from trendseg import fetch

    df = ak.fund_name_em().rename(columns={"基金代码": "code", "基金简称": "name", "基金类型": "type"})
    df["code"] = df["code"].astype(str).str.zfill(6)
    mask = df["type"].astype(str).str.contains("股票|混合|指数|联接|QDII", regex=True)
    mask_bad = df["type"].astype(str).str.contains("|".join(BAD_TYPE), regex=True)
    pool = df[mask & ~mask_bad].sort_values("code")
    print(f"pool {len(pool)}，cutoff {args.cutoff}", flush=True)

    total = 0
    for sector, words in SECTORS.items():
        pat = "|".join(words)
        hits = pool[pool["name"].astype(str).str.contains(pat, regex=True)]
        hits = hits[~hits["name"].astype(str).str.contains("|".join(BAD_NAME), regex=True)]
        print(f"\n== {sector}: 命中 {len(hits)} ==", flush=True)
        kept = 0
        for _, r in hits.head(args.max_check).iterrows():
            code, name = r["code"], str(r["name"])
            try:
                res = fetch.cached_nav(code, timeout=15.0)
            except Exception as exc:  # noqa: BLE001 - 探測
                print(f"  {code} {name[:20]:<20} 失敗 {type(exc).__name__}", flush=True)
                continue
            if str(res.first) >= args.cutoff:
                continue
            print(
                f"  {code} {name[:22]:<22} {res.first}..{res.last} {len(res.frame):>5} 日  {r['type']}",
                flush=True,
            )
            kept += 1
            total += 1
            if kept >= args.keep:
                break
        if kept == 0:
            print("  （沒有早於 cutoff 的）", flush=True)
    print(f"\n共 {total} 檔候選", flush=True)


if __name__ == "__main__":
    main()
