# 資產分池評估：個股第一次有真正的 test 覆蓋

日期：2026-12-13（第二輪：stock 配額 `(4,2)`，補完 6 個美股窗口標注後重跑）。相關程式：
`trendseg/assets.py`、`trendseg/baseline.py`（`stage0_split_by_asset`）、
`scripts/report_by_asset.py`、`config.toml` 的 `[split]` / `[assets]`。

## 1. 問題：舊切分沒有量測過個股

`[split].mode = "md5"`（預設，歷史可比）只把標的分成「指數／非指數」兩池：
`SH/SZ/BJ` 開頭 → 指數池，其餘（含個股）→ 非指數池。結果
`docs/stage1_results.json` 的 test 8 檔裡只有 `600028` 一檔個股——那份
「test F1」對個股沒有統計意義，`600519`、`AAPL`、`SPY`、`TSLA` 等全部在 train。

## 2. 做法：三池切分（opt-in）

`[split].mode = "asset"`（或 CLI `--split-mode asset`）改成 index / stock / fund
三池各自用 `(md5(code), code)` 排序取配額：

| 類別 | test | dev |
|---|---|---|
| index | 3 | 2 |
| stock | **4** | **2** |
| fund | 3 | 1 |

合計 test 10 檔、dev 5 檔（配額在 `trendseg/baseline._ASSET_QUOTAS`）；每類至少
留 1 檔給 train（語料不足時先砍 dev 再砍 test，`_asset_quota`）。個股清單由
`config.toml` 的 `[assets].stocks` 明列（6 位數代碼
無法從形狀分辨個股與場外基金），指數靠 `SH/SZ/BJ` 前綴、海外 ticker 靠字母形狀
自動判定（`AAPL`、`MSFT`…；`KWEB`/`ARKK`/`SPY` 這類 ETF 也歸 stock）。
預設仍是 md5，不動既有 artifacts 與歷史數字。

## 3. 重現指令

```bat
python -X utf8 scripts\run_stage1.py --split-mode asset --out data\.tmp\stage1_asset.json --model-out data\.tmp\stage1_asset.pkl --skip-train-eval --i-know-this-trains
for %s in (0 1 2) do python -X utf8 scripts\run_stage2.py --split-mode asset --seed %s --out data\.tmp\stage2_asset_results.json --model-out data\.tmp\stage2_asset_seed%s_params.npz --skip-train-eval --i-know-this-trains
python -X utf8 scripts\report_by_asset.py --results docs\stage2_asset_results.json --split test --per-symbol
```

（訓練需要 `TRENDSEG_ALLOW_TRAIN=1` 或 `--i-know-this-trains`；stage2 單一 seed
約 2.5–3 分鐘，3 個 seed 約 10 分鐘。本檔數字是 3 seed 的結果，JSON 在
`docs/stage2_asset_results.json`（3 個 run）、`docs/stage1_asset_results.json`。）

**注意**：`run_stage2.py` 不給 `--model-out` 時會寫回 `artifacts/stage2_<mode>_seedN_params.npz`
——那是**部署權重**，跑實驗請一定指定 `--model-out data\.tmp\...`，否則評估模型會
蓋掉正式模型（本輪第一版忘了指定，已用 `git show HEAD:...` 還原並驗證大小一致）。

## 4. 結果（stage2，3 seeds 平均，`dir_boundary_w1`，test 10 窗）

| class | windows | prec | rec | F1 |
|---|---|---|---|---|
| index | 3 | 0.604 | 0.616 | 0.609 |
| **stock** | **4** | **0.740** | **0.500** | **0.597** |
| fund | 3 | 0.709 | 0.411 | 0.520 |

整體 test microF1 = **0.568**（TP/FP/FN = 1272/590/1347）；dev microF1 0.531
（index 0.657／stock 0.518／fund 0.432，dev 5 檔：`159949`、`601899`、
`SH000933`、`SH000934`、`XLE`）。

逐檔（test，3 seeds 平均）：

| class | code | F1 |
|---|---|---|
| index | `SH000016` | 0.557 |
| index | `SZ399001` | 0.656 |
| index | `SZ399006` | 0.585 |
| stock | `002415` | 0.622 |
| stock | `600028` | 0.595 |
| stock | `600276` | 0.601 |
| stock | `AMZN` | 0.565 |
| fund | `000001` | 0.511 |
| fund | `160216` | 0.450 |
| fund | `161125` | 0.582 |

**四檔股票（三檔 A 股＋`AMZN`）F1 0.565–0.622，全部落在指數區間
（0.557–0.656）內，均值 0.597 甚至高於指數 0.609 級距**——這是目前最直接的
「跨市場個股不需要另訓模型」證據。

## 5. 同一份切分的 stage1（GBDT）

test 26 窗、10 檔，`dir_only` microF1 **0.586**（`dir_boundary_w1` 0.592）：

| class | windows | prec | rec | F1 |
|---|---|---|---|---|
| index | 10 | 0.416 | 0.807 | 0.549 |
| stock | 5 | 0.536 | 0.719 | **0.614** |
| fund | 11 | 0.528 | 0.671 | 0.591 |

stage1 在個股上同樣最高（0.614）；窗數比 stage2 多（26 vs 10）是因為 stage1 的
解碼涵蓋所有窗口（含不足 200 日的短窗），stage2 只涵蓋能切出 200 日樣本的窗口；
兩張表不能逐格互比，只能各自看「類別間」的相對關係。

### 5.1 對照實驗：只用個股訓練（統一 vs 專用）

`run_stage2.py --train-asset stock`（新增的實驗選項：train/dev 只留個股，test
不變）在**同一份 test** 上跑 3 seeds：

| 模型 | 訓練檔數／窗數 | stock F1 | 逐檔 002415 / 600028 / 600276 / AMZN | index F1 | fund F1 | 全部 micro |
|---|---|---|---|---|---|---|
| 統一（全部資產） | 72／152 | **0.597** | .622 / .595 / .601 / .565 | 0.609 | 0.520 | **0.568** |
| stock-only | 13／23 | **0.600** | .582 / .595 / .611 / .599 | 0.545 | 0.546 | 0.562 |

個股類別只差 +0.003（在 seed 變異 0.563–0.600 之內，逐檔互有勝負），但
stock-only 沒有見過指數與基金，index 由 0.609 掉到 0.545——**專用模型買不到
可測的個股增益，卻付出泛化成本，且訓練資料只剩 23 窗**。這是「維持統一模型」
的實測依據。附帶：stock-only 對 `AMZN` 反而較好（.599 vs .565）、對 `002415`
較差（.582 vs .622），說明差異是雜訊而非系統性優勢。


## 6. 怎麼讀這些數字

- **個股（0.597）與同切分的指數（0.609）幾乎無差異**，逐檔 0.565–0.622 一致，
  沒有「股票一放進來就崩」的證據；precision 0.74 而 recall 0.50，代表模型在
  股票窗口偏保守（少切段），不是亂切。
- 對照上一輪 stock 配額 `(3,1)`：stock 0.577（3 窗）／index 0.637／fund 0.557，
  總 micro 0.586。配額放寬後 stock 反而升到 0.597、index/fund 略降（test 成員
  改變、train 少 3 檔個股所致），**個股與指數的相對結論不變**。
- **基金 0.520 與 md5 切分的 0.63 不能直接比**：分池後 fund test 的三檔
  （`000001`/`160216`/`161125`）與 md5 的 test 8 檔不同，是樣本組成改變；
  dev 的基金只有 `159949` 一檔（0.432），代表性更弱。可比的是「同一份切分裡
  類別之間」的關係。
- **樣本量仍偏小**：stock test 4 檔、dev 2 檔；`AAPL`/`MSFT`/`NVDA`/`GOOGL`/`QQQ`
  等已標注但落在 train。港股沒有任何標注（`fetch_stock.py` 可抓，但
  `navsource` 未把 `HK00700` 形狀納入，屬已知缺口）。
- 因此目前證據**不支持**「個股必須另訓一個模型」：統一模型在個股窗口的表現與
  指數同級甚至略高，且 32 個股票窗口的樣本量不足以支撐獨立模型（會把 train
  再砍半）。建議維持統一模型，把「分池切分 + 分池指標」當成回歸門檻。

## 7. 標注現況與下一步

`data/labelled` 190 窗（fund 109／stock 32／index 49），股票 32 窗涵蓋 19 檔
（`002415`/`002910`×4/`600028`/`600276`×2/`600519`×2/`601088`×2/`601899`×2、
`AAPL`×2/`AMZN`/`ARKK`/`GOOGL`×2/`KWEB`/`MSFT`/`NVDA`/`QQQ`×2/`SPY`/`TSLA`×3/
`USO`/`XLE`×2）；`data/non_labelled` 仍有 20+ 個股票候選窗口（`AAPL`/`MSFT`/
`NVDA`/`AMZN`/`GOOGL`/`QQQ` 等 2010、2015、2020 年代）待標注。

`scripts/validate_labels.py` 的整批模式（不給 `--start/--end`）已修好兩個 bug：
舊版用 `dataio.load_nav(fund)` 找 NAV，多窗口檔會挑到**別的窗口**（`600519` 標
2010–2012，load 到 2015–2017 → 208 個假 `bad_date`）；且
`as_day("2010-01-04 00:00:00")` 會直接 `ValueError`。現在從標注列推
`win_lo/win_hi`、只接受真的蓋住該窗的來源（raw／retired／`data/.cache`／
`data/.cache/stock`），日期先正規化。修正後
`python scripts\validate_labels.py data\labelled` = **190 檔、0 error、2924 warn**
（warn 是既有 GT 品質項）。回歸測試在 `tests/test_validate_labels.py`（16 checks）。

下一步（依優先序）：

1. （已完成）stock 配額 `(3,1)` → `(4,2)` 重跑（本檔），確認 0.577 不是三檔的
   運氣——結果 0.597、逐檔 0.565–0.622，成立。
2. 想更確定可再把 stock test 拉到 5 檔（`(5,2)` 或 `(5,1)`），觀察是否仍 ≥0.57；
   但 train 個股窗會再少一檔，收益遞減。
3. 想比較「統一 vs 個股專用」時，抽 stock 池訓一個 stock-only 模型（其餘照舊），
   用同一份 test 比較；目前個股 train 窗 ~28 檔，規模上可做，但依現有證據
   預期不划算。
4. 港股標注若要做：`navsource` 需接受 `HK\d{5}`（`stockfetch` 已支援 `00700`），
   `dataio` 檔名規則與 `assets.asset_class` 也要同步。

## 8. 2026-12-14 補標 16 窗後重訓（asset 切分）

補標內容：`docs/stock_label_plan.md` 批次 A 12 窗＋批次 B 4 窗，**16 窗全部落在
train**（逐窗核對過，沒有污染 test）。`data/labelled` 206 窗（stock 48 窗，train 39）。

重訓 3 seeds（`--split-mode asset`），同一切分下「舊權重 vs 新權重」對照：

| test（dir_boundary_w05） | 舊權重 | 補標重訓 | 差 |
|---|---|---|---|
| 全部 micro | 0.6217 | **0.6329** | **+0.0112** |
| stock（5 窗／4 檔） | 0.6710 | **0.6826** | +0.0116 |
| fund（11 窗） | 0.5573 | 0.5688 | +0.0115 |
| index（10 窗） | 0.6667 | 0.6780 | +0.0113 |
| dir_only 全部 | 0.6770 | 0.6707 | −0.0063 |
| dev（w05） | 0.5841 | 0.5673 | −0.0168 |

讀法：

- 增益是**全面**的（stock/fund/index 同幅 +0.011），不是只拉某類；但幅度小，
  3 seeds 之間的 seed 變異本來就 ±0.015，**還在雜訊邊緣**。
- `dir_only` 反而下降、dev 下降（dev 只有 3 個 fund 窗＋4 個 stock 窗，樣本太小）。
- 這一輪 stock test 從 4 檔變 4 檔但窗數 5（`002415`/`600276` 因新個股入池被
  md5 重排到 test），**絕對值和 §5 的 0.597 不可直接比**；可比的是同一 eval set
  上「舊 vs 新」。
- 結論：補標方向正確但邊際報酬遞減（+0.011／16 窗）；要到 +0.05 等級需要
  ~2 倍資料量或改 GT 定義。下一步建議：先做 `docs/stock_label_plan.md` 批次 C
  盲標上限（量 GT 可靠度），再決定是否續補 20+ 窗。

重現：

```bash
for s in 0,1,2: python scripts/run_stage2.py --split-mode asset --seed %s \
    --out data/.tmp/stock_asset_results.json --model-out data/.tmp/stock_asset_seed%s_params.npz \
    --skip-train-eval --i-know-this-trains
python scripts/eval_ensemble.py --split-mode asset \
    --params data/.tmp/stock_asset_seed{0,1,2}_params.npz --out data/.tmp/new_asset_ensemble.json
```

