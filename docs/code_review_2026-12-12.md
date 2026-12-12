# 代碼審查彙總（2026-12-12）

三份唯讀審查（`trendseg/`、`tools/`＋GUI、`scripts/`＋`.bat`／建置）共 45 條原始發現，
去重後 22 條。沒有修改任何程式碼；本檔只做排序與合併，供逐項決定。

分級定義：**P0** 不可逆資料損失／人工判斷被無聲丟棄；**P1** 會讓既有數字不可信或
靜默出錯；**P2** 安全邊界（本機工具、風險中等）；**P3** 邊界條件／效能。

## P0 — 不可逆資料損失

| # | 項目 | 位置 | 影響 | 修法 |
|---|---|---|---|---|
| 1 | GT／標注寫檔全非原子，`.bak` 只留一代，`--restore` 掃全目錄 | `scripts/gt_apply_merges.py:49`、`gt_fix_endpoints.py:44`、`gt_range_apply_b.py:44`、`gt_range_relabel.py:43`、`gt_split_plan.py:53`、`trendseg/labeling.py:86-97`、`tools/labeler.py:2733-2743`、`scripts/gt_leak_plan.py:326-334` | 斷電／Ctrl-C／磁碟滿 → labelled CSV 截半，舊檔已毀；連跑兩次同 plan 會用「已改過的檔」蓋掉 `.bak`，原始 GT 永久消失；`--restore` 把多輪中間狀態當原始狀態寫回 | `tmp → flush+fsync → os.replace`；`.bak` 帶 UTC 時間戳累積；restore 只認本次 plan 的 bak，並比對 mtime／hash |
| 2 | 標注 GUI 的「存檔」可繞過「完成」閘門 | `tools/labeler.py:2726-2753`（`save()`）、`:1645-1656`、`:2927-2937` | 有 error 的草稿答「是＝存檔」就進 `data/labelled`，`review_state_of` 回 REVIEWED，之後不再提醒 | `_save_before_switch`／`quit_app` 改寫 in_progress；或改成走 `finish()` 的驗證＋blocker 檢查 |
| 3 | 空白畫布按一次 `s` 即成「已審核」 | `tools/labeler.py:2721-2725`、`tools/labeler_logic.py:582-591`、`:199-205` | 兩個預設 `range` 段、零人工判斷的檔可進 labelled | 以「人工碰過」旗標（只有 `apply_range`／`set_label` 設）當守門 |
| 4 | `load_entry` 先改狀態再讀檔，壞檔留下半切換 | `tools/labeler.py:1402-1455` | 0-byte／缺欄位的 labelled 會讓 `entry` 換新、`segs` 留舊；接著 Ctrl+S 寫出 fund／日期矛盾的 in_progress | 先讀完再提交；補 `root.report_callback_exception`（與 predict_gui 一致） |
| 5 | `gt_cleanup_loop` 把 rc=1 當成功、無 dry-run、只看 `range_wide` 收斂 | `scripts/gt_cleanup_loop.py:19-21`、`:40-45`、`gt_fix_endpoints.py:109`、`gt_apply_merges.py:115` | 一次 4 輪不可回滾寫入；失敗被吞；其它 error 非 0 也算「已收斂」 | 嚴格 rc；工具端成功／失敗要有 exit code；先 plan 後 apply；收斂＝所有 error 類為 0；每輪先打包 rollback 目錄 |
| 6 | GT 套用順序被丟棄、兩套移動門檻並存 | `scripts/gt_split_plan.py:82-83`、`:143-145`、`:153`、`:193`、`gt_leak_plan.py:46-49` | 同批 plan 不同順序跑出不同 GT；2% 與 5% 對「有方向」的定義不同 | 實際排序（或 plan 產生時排好）；門檻集中到 `[labeling].min_move_log`；刪死碼 |
| 7 | `finish()` 刪掉比 labelled 更新的草稿 | `tools/labeler.py:2827-2842`、`:667-683`、`:1517-1519` | 「存 labelled → 續改 → 重開 → 完成」會永久刪掉較新草稿 | 草稿 mtime 較新時先詢問／搬到 `.tmp/` |

## P1 — 讓數字不可信或靜默出錯

| # | 項目 | 位置 | 影響 | 修法 |
|---|---|---|---|---|
| 8 | `dataset_fingerprint` 對標注不敏感；provenance 記的是全量 `ds` 而非 `train_ds` | `trendseg/provenance.py:52-65`、`scripts/run_stage1.py:528/535`、`run_stage2.py:640` | 改 `y_dir`／`y_bnd`／`mask` 後 hash 不變；`split_overlap_train_test` 寫死 `[]` → 「test 沒被訓練過」無法證明 | hash 納入所有 y／mask／weight／meta；傳 `train_ds`；overlap 實算 |
| 9 | 早停與 best epoch 只看訓練 loss；選參用 test | `trendseg/train.py:250-277`、`scripts/run_stage1.py:597-611`、`experiment_bnd.py:600-640`、`config.toml:51-55` 自承 test sweep | `best_loss` 是訓練誤差；對外 F1 屬 test-tuned 樂觀偏差；dev 在選參流程中沒有角色 | `train_loop` 接 `val_ds` 以 dev loss 早停；選參在 dev；test 只跑一次並標記 |
| 10 | 資料層靜默失敗四連 | `trendseg/dataio.py:1175-1181`（備援不驗空）、`trainseg/fetch.py:588-649`（快取永不過期）、`dataio.py:974`（NAV≤0 靜默刪列）、`stage1.py:257-261`（空集→恆 up 1.0） | 請求 A 窗拿到 B∩A；快取過期被誤報「這段沒資料」；刪列造出假跳空；空訓練集輸出「信心 1.0 單一 up」 | 備援驗空並記 `truncated`；快取 TTL／`hi>last` 重抓；NAV≤0 警告或 NaN；空集回均勻機率並 raise |
| 11 | 預設 `zscore_mode="slice"` 含未來 249 天 | `trendseg/train_data.py:84`、`:711-717` | 離線指標偏樂觀；同一交易日跨切片特徵不同 → 切點隨窗邊界漂移 | 預設 `causal`，或在 meta／結果 JSON 標「非因果」 |
| 12 | config 不是單一真相：`--hidden` 無條件覆寫、硬編碼基準值、GT 門檻讀不存在的鍵 | `scripts/run_stage2.py:480/526`、`run_stage1.py:86`、`run_stage2.py:80-81`、`gt_split_plan.py:193-194` | `[model].hidden=64` 靜默失效；GT 永遠 fallback 0.02／5 | `default=None` 才覆寫；缺 config 鍵報錯；基準值移到 config |
| 13 | artifact 覆寫無版本，`merge_runs` 同 key 整筆覆蓋 | `trendseg/stage1.py:482`、`trendseg/model.py:937-958`、`scripts/run_stage2.py:417-437` | 同 mode/seed 換 config 重跑，前一組數字與 config 無聲消失 | key 加 config hash；tmp+replace；模型檔記 hash |
| 14 | prelabel 三處缺陷 | `trendseg/prelabel.py:409-413`（長窗優先反了）、`:666-668`（`bfill` 回填未來）、`:440-455`（single-linkage 串段） | 方法 3 意圖失效；開頭 5 天 HMM 含未來；相鄰轉折被吞成一個 | 哨兵值／先短後長；`ffill`＋初始值；以叢集中心比距離並限寬 |
| 15 | `fitseg` 融合輸出違反契約 | `trendseg/fitseg.py:153-170`、`:246-250` | 可能產生 <`min_len` 段與相鄰同標籤段，違反 `decode`／`labeling` 契約 | 併集後跑 `min_len` 修復；`_merge_same` 改 `while changed` 並重算標籤 |

## P2 — 安全邊界（本機工具）

| # | 項目 | 位置 | 影響 | 修法 |
|---|---|---|---|---|
| 16 | 裸 `pickle.load` 載入可自選模型檔 | `trendseg/stage1.py:516-522`（先載後驗）、`tools/predict_logic.py:683-704`、`predict_gui.py:1939-1954` | 載入他人 `.pkl` ＝任意程式碼執行 | 改 `npz`；或 HMAC＋白名單 `find_class`；UI 標「僅載入自己訓練的」 |
| 17 | `fund` 直插檔名／路徑，三入口不一致 | `trendseg/dataio.py:174-176`、`scripts/predict_stage1.py:70-95/184-190`、`tools/predict_gui.py:1983-1999` | `..\..\x` 可寫出 `data/` 之外；GUI 非法字元走一半丟 OSError | 所有入口用 `_FUND_RE` 驗證；輸出路徑 `resolve()` 後限縮 |
| 18 | `.bat` `%*` 未引號、Python 靜默降級、無 `setlocal`；`TRENDSEG_ALLOW_TRAIN` 可被程式繞過 | 6 個 `.bat`、`trendseg/train.py:227`、`experiment_bnd.py:669` | 參數含 `&` 被 cmd 重解析；PATH 上任意 python；守門只防手滑 | `setlocal`＋import 驗證；`--i-know-this-trains` 顯式旗標 |

## P3 — 邊界條件與效能

| # | 項目 | 位置 | 影響 | 修法 |
|---|---|---|---|---|
| 19 | `trim_raw_window` 就地截斷原始淨值、零備份 | `scripts/trim_raw_window.py:60-66` | 2024 前歷史永久消失；pandas 重寫改欄序 | 預設寫新目錄；`--in-place` 才覆寫且先 `.bak` |
| 20 | 推論端模型／模式／hidden 錯配不報錯 | `scripts/predict_stage2.py:69/204/288-305`、`trendseg/model.py:973-977` | 載 causal 模型用 slice 解碼、hidden 不符，只得到「不一樣但不報錯」 | `load_params` 回 `meta_*` 並覆寫／raise；mode 從檔名推斷 |
| 21 | 驗證用序列化 ≠ 實際寫出的序列化（並行互踩暫存檔） | `scripts/gt_leak_plan.py:274-312` | 含逗號／引號欄位時「先驗後寫」失效 | 只序列化一次，同一份 bytes 驗證＋落檔；`NamedTemporaryFile` |
| 22 | `os.replace` 跨磁碟失敗時「刪除」靜默失效；`csv_date_span` 每檔全讀；adaptive 十次全 DP | `annotate_gui_logic.py:727-731/785-792`、`trendseg/dataio.py:266-285`、`postprocess.py:815` | junction／外接碟刪不掉但顯示成功；清單卡頓；2500 天窗十幾秒 | `shutil.move`；span 延遲／快取；粗網格二分 `bw` |

## 對既有數字的影響（重要）

- **直接推翻**：#8 provenance（`dataset_sha256` 證明不了任何事）、#9 test 選參（對外 F1 是樂觀值）、
  #11 slice 非因果（離線指標偏樂觀）、#12 hidden 被覆寫（`[model].hidden` 與實際訓練不符）。
- **已發生的資料缺陷**：660 個 leak 已知；#6 的門檻不一致可能讓「清理後」的 GT 仍有定義模糊段。
- **不影響**：GT v7 的 lint 計數、重訓後的 artifact 本身、測試套件結果。

## 決策選單

- **A. 只修 P0（1–7）**：保護 GT／標注不被毀，約 1 天，風險低。
- **B. P0＋P1（1–15）**：讓數字與 provenance 可被證明，需重跑重訓與文件更新，約 2–3 天。
- **C. 全修（1–22）**：再加安全與邊界，另加 1–2 天。
- **D. 只修「會推翻既有數字」的四項（#8、#9、#11、#12）**：最快讓報告站得住腳，但不動資料安全。
