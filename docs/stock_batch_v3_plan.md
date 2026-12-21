# 股票新增批次（v3 前置）：新代號與新時間段

- 日期：2026-12-20
- 狀態：**已標注、凍結並完成 v3 全流程（2026-12-21）**（`data/stock/labelled` 共 134 窗；`data/stock/split_v3.json` 已建立，`config.stock.toml` 使用 split v3；v3 最終 dev F1@5 **0.7713**／test **0.7783**，dense seed0 dev 0.7639／test 0.7777；v2 的 107 窗模型與結果保留在 `artifacts/stock/v2_final_107/`、`docs/v2_final_107/`；v3 baseline 3-seed 備份在 `artifacts/stock/v3_baseline_3seed/`、`docs/v3_baseline_3seed/`）
- 本批 24 窗全部標完；另補標 3 個舊代號窗口（`600309_20100104_20121231`、`AMZN_20150102_20171229`、`AMZN_20200102_20221230`）。v3 實際規模：48 檔、134 窗（train 28 檔／82 窗、dev 10 檔／24 窗、test 10 檔／28 窗），段數 5,751／1,659／2,033。
- 目的：加入**全新 12 檔**（A 股 6、美股 6）與**新歷史時期**，補足 A 股覆蓋，並為下一次（v3）提供乾淨的新資料；v2 test 已被使用兩次，不再作為乾淨 holdout。

## 1. 本批新代號（12 檔）

| 代號 | 名稱 | 市場 | v3 計畫 split | 本次新窗口 |
|---|---|---|---|---:|
| 600019 | 寶鋼股份 | A | test | 2 |
| 600031 | 三一重工 | A | train | 2 |
| 000858 | 五糧液 | A | dev | 2 |
| 000651 | 格力電器 | A | test | 2 |
| 000063 | 中興通訊 | A | train | 2 |
| 300750 | 寧德時代 | A | dev | 2 |
| COST | Costco | US | train | 2 |
| CAT | Caterpillar | US | train | 2 |
| ORCL | Oracle | US | dev | 2 |
| MCD | McDonald's | US | test | 2 |
| META | Meta Platforms | US | dev | 2 |
| ABBV | AbbVie | US | test | 2 |

split 已於 2026-12-21 凍結（`data/stock/split_v3.json`）；每個 split 恰有 2 檔新 A 股＋2 檔新美股（舊 36 檔分組不動）。實際 v3：train 28 檔／82 窗、dev 10 檔／24 窗、test 10 檔／28 窗；連同另補標的 3 個舊符號窗口，共 **134 窗**（原預定 131 窗＋3 窗）。

## 2. 本批 24 個窗口（全部已抓到 `data/stock/non_labelled/`）

| 代號 | split | 起 | 迄 | 交易日 | 檔名 |
|---|---|---|---|---:|---|
| 600019 | test | 2005-01-04 | 2007-12-28 | 691 | `600019_20050104_20071228.csv` |
| 600019 | test | 2023-01-03 | 2025-12-31 | 727 | `600019_20230103_20251231.csv` |
| 600031 | train | 2005-01-04 | 2007-12-28 | 704 | `600031_20050104_20071228.csv` |
| 600031 | train | 2023-01-03 | 2025-12-31 | 727 | `600031_20230103_20251231.csv` |
| 000858 | dev | 2005-01-04 | 2007-12-28 | 682 | `000858_20050104_20071228.csv` |
| 000858 | dev | 2023-01-03 | 2025-12-31 | 727 | `000858_20230103_20251231.csv` |
| 000651 | test | 2005-01-04 | 2007-12-28 | 695 | `000651_20050104_20071228.csv` |
| 000651 | test | 2023-01-03 | 2025-12-31 | 727 | `000651_20230103_20251231.csv` |
| 000063 | train | 2005-01-04 | 2007-12-27 | 682 | `000063_20050104_20071227.csv` |
| 000063 | train | 2023-01-03 | 2025-12-31 | 727 | `000063_20230103_20251231.csv` |
| 300750 | dev | 2018-06-11 | 2021-06-30 | 743 | `300750_20180611_20210630.csv` |
| 300750 | dev | 2023-01-03 | 2025-12-31 | 727 | `300750_20230103_20251231.csv` |
| COST | train | 2005-01-03 | 2007-12-31 | 754 | `COST_20050103_20071231.csv` |
| COST | train | 2023-01-03 | 2025-12-31 | 752 | `COST_20230103_20251231.csv` |
| CAT | train | 2005-01-03 | 2007-12-31 | 754 | `CAT_20050103_20071231.csv` |
| CAT | train | 2023-01-03 | 2025-12-31 | 752 | `CAT_20230103_20251231.csv` |
| ORCL | dev | 2005-01-03 | 2007-12-31 | 754 | `ORCL_20050103_20071231.csv` |
| ORCL | dev | 2023-01-03 | 2025-12-31 | 752 | `ORCL_20230103_20251231.csv` |
| MCD | test | 2005-01-03 | 2007-12-31 | 754 | `MCD_20050103_20071231.csv` |
| MCD | test | 2023-01-03 | 2025-12-31 | 752 | `MCD_20230103_20251231.csv` |
| META | dev | 2013-01-02 | 2015-12-31 | 756 | `META_20130102_20151231.csv` |
| META | dev | 2023-01-03 | 2025-12-31 | 752 | `META_20230103_20251231.csv` |
| ABBV | test | 2013-01-02 | 2015-12-31 | 756 | `ABBV_20130102_20151231.csv` |
| ABBV | test | 2023-01-03 | 2025-12-31 | 752 | `ABBV_20230103_20251231.csv` |

- 時期設計：2005–2007（較早上市者）或上市後最早 3 年（META 2013–2015、ABBV 2013–2015、寧德時代 2018-06~2021-06），另加 2023–2025 近期段；A 股 2005 窗口結束日為實際最後交易日（12-27/12-28），仍依 `[data].scale_min_days=5`、`range_tol=0.05` 等既有規則標注。
- 資料來源：A 股 Tencent 日線、美股 Yahoo 日線（與 `fetch_stock` 相同，hfq）；原始輸出 3 欄 `Date,NAV,DailyReturn`，寫入檔為 UTF-8 BOM。`data/stock_record.csv` 已追加 24 筆記錄。
- 抓取後檢查：24 檔全部存在且列數如上；`data/stock/non_labelled` 由 25 增至 **49** 檔，`data/stock/labelled` 仍為 107 檔；無檔名碰撞。

## 3. 段標注

直接使用股票標注入口（不要用統一模型入口）：

```bat
annotate_stock.bat
```

資料夾已放好，標注器會從 `data/stock/non_labelled` 看到這 24 個窗口；在 GUI 按既有規則標（上漲／下跌／盤整，可混合段、段界；拖曳與快捷鍵見 README）。標完後 `sync_stock_data.py` 會搬到 `data/stock/labelled`。

完成標準：24 個窗口全部有對應 labelled 檔，且：

```bat
set TRENDSEG_CONFIG=config.stock.toml
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -B scripts\validate_labels.py data\stock\labelled
```

應為 0 error（warn 依既有規則接受）。

## 4. 啟用 v3（2026-12-21 已完成；以下為執行紀錄）

1. 凍結新 split（舊 36 檔沿用 v2 的 symbol 分組，新 12 檔用本批預分配）：

```bat
C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 -B scripts\build_stock_manifest.py ^
  --config config.stock.toml --plan data/stock/split_v3_plan.json ^
  --out data/stock/split_v3.json --version stock_split_v3
```

`--plan` 模式要求 24 個新窗口都有 labelled 檔，否則會拒絕（避免未標資料混入 manifest）；輸出新檔 `data/stock/split_v3.json`，不覆寫 v2。

2. 更新 `config.stock.toml`：

```toml
[stock_split]
version = "stock_split_v3"
base_file = "data/stock/split_v2.json"   # 舊 36 檔沿用 v2 分組
freeze_file = "data/stock/split_v3.json"  # 新 48 檔凍結
```

3. 之後重建段資料集（`segment_dataset_v3.npz`）、重訓 dense 與段分類器、只以 dev 調參，最後跑一次 test。實際 v3 最終只部署 seed0（dense `class_weight=[1,1,1.2]`、ext12；段分類器 hpA、`class_weight_mult=[1,1,1.6,1]`；解碼 dw7/pen-7/merge2/topk75、zigzag 0.04＋extrema 5）；dev F1@5 0.7713、test 0.7783（dense seed0 0.7639／0.7777；test 僅一次）。v2 結果仍在 `docs/v2_final_107/`，未覆蓋。

## 5. 工具與檔案

- `data/stock/annotation_batch_v3.json`：本批規格（12 檔、24 窗；latest 狀態與實際檔名/列數）。
- `data/stock/split_v3_plan.json`：預分配 split（`by_symbol` 48 檔、`split`、`markets`、`pending_windows` 24）。
- `scripts/prepare_stock_batch.py`：本批抓取與規格產生器（預設只補齊，不覆寫；`--dry-run`、`--refresh`、`--force` 可用）。
- `trendseg/stock_split.py::extend_split`：在舊 split 上新增 symbol，不重排舊 symbol。
- `scripts/build_stock_manifest.py --plan ... --version ...`：等全部標完後凍結 v3。

## 6. 風險與注意

- 2005–2007 A 股與美股市場結構／波動與 2023–2025 差異大，屬真實分布外測試；v3 的 dev/test 仍需至少 10 檔／5 A 股才足以判讀市場差異。
- 新 split 已在 2026-12-21 啟用並凍結；任何人現在跑 `build_stock_manifest.py` 會使用 config 的 split v3（134 窗）。
- 本批只新增窗口，不修改舊 36 檔已標邊界；若標注時發現邊界規則與舊資料衝突，照舊規則標並記錄。
