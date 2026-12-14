# 股票標註計畫（2026-12-14）

目標：把 stock 的標註量從 32 窗拉高，先補「train 切分、已抓好、未標」的窗口，同時抽一批
既有 GT 做盲標上限。**不碰 test 切分的窗口**（`600028`、`AMZN`、`002415` 目前落在 test，
不可拿來訓練）。

目前 stock：32 窗（A 股 7 檔＋美股 12 檔）／訓練 29 窗；模型 stock F1 0.597（test）。
`data/non_labelled/` 已有 **26 個 train 切分的股票窗口**沒標，先做這批，不必抓資料。

## 批次 A：先標 12 個 1 年期窗口（約 15 分鐘/窗）

全部是 train 切分、`data/non_labelled/` 現成檔案，標完直接可訓練。

| # | 檔名 | 交易日 | 標註重點 |
|---|---|---|---|
| 1 | `KWEB_20180102_20181231.csv` | 251 | 中概 2018 空頭 |
| 2 | `KWEB_20210104_20211231.csv` | 252 | 中概崩跌＋反彈 |
| 3 | `QQQ_20180102_20181231.csv` | 251 | 2018 年末急跌 |
| 4 | `SMH_20190102_20191231.csv` | 252 | 半導體 2019 上行 |
| 5 | `SMH_20210104_20211231.csv` | 252 | 2021 震盪 |
| 6 | `USO_20190102_20191231.csv` | 252 | 原油 2019 |
| 7 | `USO_20230103_20231229.csv` | 250 | 原油 2023 |
| 8 | `XBI_20180102_20181231.csv` | 251 | 生技 2018 |
| 9 | `XBI_20220103_20221230.csv` | 251 | 生技 2022 空頭 |
| 10 | `XLF_20200102_20201231.csv` | 253 | 金融 2020 疫情崩跌 |
| 11 | `XLK_20190102_20191231.csv` | 252 | 科技 2019 |
| 12 | `XLK_20240102_20241231.csv` | 252 | 科技 2024 |

開法：`python annotate_gui.py` → 清單找到該窗口 → 雙擊 → 標注器（來源 auto）。
或直接指定：

```bash
python tools/labeler.py --fund SMH --start 2019-01-02 --end 2019-12-31 --source auto
```

## 批次 B：3 年期窗口（每窗 60~100 段，較重；A 批做完再做）

| 檔名 | 交易日 | 為什麼值得 |
|---|---|---|
| `MSFT_20100104_20121231.csv` | 754 | 2010–12 美股長多＋2011 回檔 |
| `NVDA_20150102_20171229.csv` | 755 | 2015–17 成長股 |
| `SPY_20200102_20221230.csv` | 756 | COVID 崩跌＋2022 空頭（壓力測試） |
| `QQQ_20200102_20221230.csv` | 756 | 同上、科技版 |

其餘 `MSFT/NVDA/SPY/QQQ` 的 2010–12、2015–17、2020–22 也在待標清單（見
`data/non_labelled/`），有時間再續。

## 批次 C：盲標上限抽樣（10 窗，量 GT 可靠度）

用 `--label-dir` 寫到獨立目錄，不動 `data/labelled`；這批**只當天花板量測**，
不進訓練。

test 切分優先（模型評估同分布）：`600028_20100104_20121231.csv`、
`AMZN_20170103_20190628.csv`、`002415_20100528_20121231.csv`。
其餘 7 窗取 train：`002910_20170125_20190630`、`600519_20100104_20121231`、
`601088_20150105_20171229`、`601899_20100104_20121231`、`AAPL_20140102_20151231`、
`TSLA_20150102_20171229`、`GOOGL_20200701_20221230`。

```bash
python tools/labeler.py --fund 600028 --start 2010-01-04 --end 2012-12-31 \
    --source blank --label-dir data/.tmp/stock_ceiling/labels
python scripts/gt_ceiling.py score --labels-dir data/.tmp/stock_ceiling/labels --asset stock
```

## 標完之後

1. 每窗存檔前 `Ctrl+E`（驗證；0 error 才歸檔）。
2. 批次驗證：`python scripts/validate_labels.py --all`（0 error）。
3. 重建切分指紋：`python scripts/build_train_manifest.py --write`（manifest 目前落後 6 窗）。
4. 重訓＋評估：

```bash
for s in 0 1 2; do python scripts/run_stage2.py --seed $s --model-out data/.tmp/stock_seed${s}_params.npz --out data/.tmp/stock_results_seed${s}.json --i-know-this-trains; done
python scripts/eval_ensemble.py --params data/.tmp/stock_seed{0,1,2}_params.npz --out data/.tmp/stock_ensemble.json
python scripts/asset_eval.py --json data/.tmp/stock_ensemble.json   # 按資產拆
```

驗收門檻：stock test F1（±5）> 0.62 且 fund 不掉超過 0.01，才算補標有用；
若 stock 仍停在 0.60 附近，瓶頸就轉向 GT 定義（改用批次 C 的結果判讀）。
