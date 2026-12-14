# 可疑 GT 段複核工具（gt_conflicts）

> 2026-12-14。目的：把「標註可能錯」的段列成清單、能在標注器裡逐段看。**工具只讀不寫**，
> 改不改由人在標注器裡決定。

## 結論先講：端點矛盾是 0 段

原本的說法是「696 段（約 12%）up/down 段端點方向與標籤相反」——**這是錯的**。
`trendseg/conflicts.py` 直接以「端點 log 位移符號 vs 標籤」掃 190 窗：

| 檢查 | 結果 |
|---|---|
| up 段終點低於起點 / down 段終點高於起點 | **0 段**（up 1,966、down 1,842 段） |
| `gt_normalize.py` 重跑自報 | 方向翻正 **0 段** |

獨立用 day-array 重寫一次（不用 `conflicts.py`）也是 0。舊文件的 696 應是把
「邊界沒貼極值」（653 個邊界被挪 ±5 日）誤記成方向矛盾。

真正能量到的 GT 噪聲是**段內越界**：段標 up，但段內高點比段終點還高（down 反之），
代表邊界沒切在轉折點：

| 門檻（log 空間） | 段數 | 窗數 |
|---|---|---|
| >1% | 181 | — |
| >2% | 76 | — |
| >5% | 14 | 14 |
| >10% | 2 | 2 |

>10% 只有兩段：`TSLA_20200102_20221230.csv`（down 2022-12-02~12-30，越界 12.1%）、
`USO_20200102_20201231.csv`（up 2020-03-30~04-07，越界 14.8%）。

**不要**把越界段整批改掉：`docs/gt_normalize_results.md` 的貼極值實驗顯示
test +0.011／dev −0.007，方向不一致，改 GT 沒有好處。這份清單的用途是「人看一眼、
真的標錯才改」。

## 用法

```bash
# 端點矛盾（預期 0 段）
python scripts/gt_conflicts.py --list

# 段內越界 >5%（14 段）
python scripts/gt_conflicts.py --mode leak --min-overshoot 0.05 --list

# 越界 >2%（76 段）
python scripts/gt_conflicts.py --mode leak --min-overshoot 0.02 --list

# 開標注器複核第 3 筆（--no-scan 沿用既有清單）
python scripts/gt_conflicts.py --mode leak --min-overshoot 0.05 --open 3
python scripts/gt_conflicts.py --open 3 --no-scan
```

清單一律寫 `data/.tmp/gt_conflicts.json`（`--out` 可改）；`--mode` 與快取不符會自動重掃。
掃描 190 窗約 13 秒。

GUI：`annotate_gui.py` 動作列多了「**複核可疑段**」——按一下掃描（段內越界 >5%）、
開標注器第 1 筆；關窗後再按看下一筆，狀態列顯示「已開第 k/N 筆」。

標注器：`--conflicts <json> --conflict-index N` 會在畫布上方顯示紅色提示
「複核 k/N：<基金> <label> <起>~<止>（段內越界 X%、n 日）」，並直接開在該窗口。

## 實作邊界

- 只列 up/down；`range` 不判越界（沒有方向）。
- 對不上窗口 NAV 的標註列直接跳過；整窗缺 NAV 記在 payload `skipped`，不中斷掃描。
- 越界量定義：up＝`max(log NAV[s:e]) − log NAV[e]`；down＝`log NAV[e] − min(log NAV[s:e])`。
- 排序依 severity（越界量）遞減；`--open N` 是 1 起算。
- 複核時 NAV 由 `materialize_raw` 寫到 `data/.tmp/review_raw/<原檔名>`（3 欄格式），
  標注器用 `--source auto` 載入 `data/labelled` 的既有標註；存檔才會改 GT。
- 測試：`tests/test_conflicts.py`（42 checks）。
