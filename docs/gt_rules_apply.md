# GT 粒度規則：套用可自動修 findings（2026-12-14）

來源：`docs/gt_rules_audit.json`（規則見 `docs/gt_rules_audit.md`／`trendseg/gt_rules.py`）。
使用者選擇**方案 1：全部套用 227 條 auto 修正**。

工具：`scripts/gt_rules_apply.py`
- 預設 dry-run；`--apply` 才備份＋寫回；`--restore <備份目錄>` 還原。
- R6 merge 優先於同一列的 R3 relabel；同一列若同時有 R4 split 則放棄 merge。
- 連續 merge（A+B、B+C）合成一個群組。
- 每個改動窗口先過 `labeling.validate()`（0 error）與覆蓋範圍不變，才寫回；
  寫檔格式維持 UTF-8 BOM + CRLF + 7 欄。

## 套用過程（迭代到沒有 auto 修正）

| 輪 | 稽核 findings | auto | 動作 | 視窗 | 套用 | 放棄 |
|---|---|---|---|---|---|---|
| 原 | 475 | 227 | — | — | — | — |
| 第 1 輪 | — | 227 | split 186、relabel 24、merge 15 | 110 | 110 窗 rows 3734→4007 | 2（MSFT row 3/4 R3 relabel 被 merge 取代） |
| 第 2 輪 | 322 | 73 | merge 68、split 4 | 38 | rows 1545→1484 | 2（MSFT merge 與 split 衝突／skipped） |
| 第 3 輪 | 265 | 7 | split 7 | 7 | rows 236→250 | 0 |
| 第 4 輪 | 258 | 0 | 停 | — | — | — |

- 第 2、3 輪的 auto findings 是第 1 輪拆段/改標籤後新產生的相鄰同標籤與回轉，
  屬必然的後續清理；迭代到 auto=0 為止。
- **最終語料**：206 窗、6,851 段（套用前 6,625 段；manifest 重建：train 5,727／dev 320／test 804）。
- 最終稽核（`docs/gt_rules_audit_after.json`／`.md`）：258 findings、**auto 0**、需人工 258
  （R4 251、R3 7、R5 1、R6 2）。這些是「切點自動切不乾淨」的段，照原報告留待人工。
- `validate_labels.py`（206 檔）：0 error、3,544 warn（多為 short_advice 與 too_many，屬提示）。
- 備份：
  - 原始（套用前）110 窗 + manifest：`data/.tmp/gt_rules_backup_20261214T122620Z/`
  - 第 2、3 輪備份：`gt_rules_backup_20261214T122737Z/`、`gt_rules_backup_20261214T122809Z/`
  - 還原整套到套用前：`python -X utf8 scripts/gt_rules_apply.py --restore data/.tmp/gt_rules_backup_20261214T122620Z`
    （後來兩輪動到的視窗都在第一輪 110 窗之內）。
- 測試：`tests/test_gt_rules_apply.py` 24 checks（連鎖 merge、merge 優先、split、
  merge/split 衝突、驗證失敗拒寫、寫檔格式）。

## 重訓與評估

套用後以 **asset 切分**重訓 3 seeds（`run_stage2.py --split-mode asset --skip-train-eval`，
其餘設定同部署：causal zscore、dir_weight_mode=segment、bnd_sigma=0.75、bnd_weight=0.1、
decode 預設 boundary_weight=0.05/band 4/percentile 70-95）。權重在
`data/.tmp/rules_asset_seed{0,1,2}_params.npz`，**尚未部署到 `artifacts/`**。

### Ensemble microF1（asset 切分；舊＝補標 16 窗後、規則修正前）

| split | 設定 | 舊 micro | 新 micro | 舊基金／指數／個股 | 新基金／指數／個股 |
|---|---|---|---|---|---|
| test（26 窗） | dir_boundary_w05 | 0.6329 | **0.6251**（-0.0078） | 0.5688／0.6780／0.6826 | 0.5625／0.6963／0.6462 |
| test（26 窗） | dir_only | 0.6707 | **0.6840**（+0.0133） | 0.6314／0.6786／0.7193 | 0.6430／0.7409／0.6898 |
| dev（11 窗） | dir_boundary_w05 | 0.5673 | **0.5769**（+0.0096） | 0.4460／0.7413／0.5382 | 0.4539／0.7671／0.5404 |
| dev（11 窗） | dir_only | 0.6430 | **0.6452**（+0.0022） | 0.5935／0.7027／0.6328 | 0.6145／0.7191／0.6213 |

- 部署解碼設定（w05）test 略降、dev 小升、測資微小波動（種子變異）；
  不加邊界權重的 `dir_only` 反而 test/dev 都升（test +0.013、dev +0.002）。
- 分資產：`dir_only` 下 test fund 升（0.6314→0.6430）、index 升（0.6786→0.7409）、
  stock 降（0.7193→0.6898）；`w05` 下 index 升（0.6780→0.6963）、fund 小降（0.5688→0.5625）、
  stock 降（0.6826→0.6462，test 個股只有 002415/600028/600276/AMZN，變異大）。

### stock 盲標 10 窗三向比較（同窗同口徑；GT 為套用規則後的 GT）

| 配對 | F1@0 | F1@1 | F1@2 | F1@3 | **F1@5** | 段數比 | 逐日一致（中位） |
|---|---|---|---|---|---|---|---|
| 人工 vs GT（舊） | 0.5377 | 0.7123 | 0.7373 | 0.7476 | 0.7720 | 1.302 | 0.786 |
| 人工 vs GT（新） | 0.5302 | 0.7093 | 0.7362 | 0.7464 | **0.7738** | 1.255 | 0.799 |
| 模型 vs GT（舊） | 0.2247 | 0.4766 | 0.5601 | 0.5963 | 0.6239 | 0.669 | 0.681 |
| 模型 vs GT（新） | 0.1953 | 0.4383 | 0.5287 | 0.5644 | **0.5944** | 0.631 | 0.697 |
| 人工 vs 模型（舊） | 0.2269 | 0.4565 | 0.5302 | 0.5619 | 0.5872 | 1.971 | 0.634 |
| 人工 vs 模型（新） | 0.1957 | 0.4160 | 0.4865 | 0.5322 | **0.5533** | 2.047 | 0.591 |

- 人工 vs GT 幾乎不變（規則修正只是把 GT 拉近人工：段數比 1.30→1.25、逐日 0.79→0.80）。
- **模型 vs GT 掉了 0.0295（0.624→0.594），段數比再降（0.67→0.63）**：GT 拆細/改標後
  模型沒有跟上；模型在 stock 仍偏少段。不能只憑 asset test micro 判定規則修正有效。

### 結論

1. 規則自動套用本身安全（驗證 0 error、覆蓋不變、備份可還原、迭代後 auto=0），
   但**對部署解碼設定（w05）的模型指標沒有提升**：asset test 0.6329→0.6251、
   dev +0.0096；stock 10 窗三向模型 vs GT 0.624→0.594。
2. `dir_only` 反而三資產 test 全面提升（0.6707→0.6840），或許值得考慮改用 dir_only
   或不加邊界項；但這屬於解碼設定決策，尚未改部署。
3. 是否部署新權重、是否改 dir_only 預設、如何處理剩下的 258 條需人工 findings，
   待使用者決定。
