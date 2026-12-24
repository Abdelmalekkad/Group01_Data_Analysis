# Phase 4.2 — Controlled Model Benchmarking Report

**Project:** Precision Agriculture Monitoring Using Machine Learning Models (**ING2**, 2026–2027)  
**Target:** `environmental_condition` (`Adverse`, `Dry_Stress`, `Heat_Stress`, `High_Humidity`, `Optimal`)  
**Task Framing:** Concurrent multi-class classification (`h = 0`, `X_t → y_t`) — **not** future forecasting  
**Final Test Status:** **Strictly untouched** (`FINAL_TEST_ACCESSED = False`; `test_index.csv` never opened or read)

---

## 1. Pre-Benchmark Verification & Memory Remediation
- **Memory remediation:** Replaced full in-memory prediction buffering (`pred_parts`) with `StreamingPredictionsGzipWriter` (`mode="xb"`, deterministic gzip `mtime=0`, `float_format="%.10f"`), per-config minimal OOF aggregation, bounded chunked reload validation (`chunksize=50,000`), pipeline deletion per fold, and `gc.collect()` after every `RandomForest` configuration.
- **Pre-benchmark tests (single-threaded BLAS):**
  - `tests/test_phase4_2.py`: **`19 passed, 0 failed, 0 skipped` in `12.24s`**.
  - Full project test suite (`pytest -v`): **`69 passed, 0 failed, 0 skipped` in `34.22s`** (`PYTEST_EXIT=0`).
- **Four confirmed-empty partial directories from the earlier interrupted run** (`MemoryError` at config `33/40`, `FreeVirtualMB = 459.5 MB`) were removed before starting this clean full `1,400`-fit execution from scratch.

---

## 2. Benchmark Design, Fit Counts & Runtime Summary
- **Frozen matrix (`matrix_sha256 = 9dc6342478722b08eca70eb679016e78c619c919d7014a3351399abd0b5b5187`):** **`40` configurations × `35` folds (`30` stratified + `5` temporal) = `1,400 / 1,400` completed fits**.
- **Feature sets (immutable Phase 4.1 definitions):** Set `A` (`full_retained`, `22`), Set `B` (`no_rule_inputs`, `19`), Set `C` (`conservative_low_assoc`, `13`).
- **Execution command:**
  ```powershell
  $env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; .\.venv\Scripts\python.exe -m src.phase4_2_benchmark --confirm-execute
  ```
- **Total elapsed time:** `2,712.092 s` (`45m 12s` inside runner; `45m 17s` process wall clock), exit code `0`.

| Model Family | Configs | Stratified Fits (`30`/cfg) | Temporal Fits (`5`/cfg) | Strat Train / Pred / Proba (s) | Temp Train / Pred / Proba (s) |
|---|---|---|---|---|---|
| `dummy` | `1` | `30` | `5` | `1.67` / `0.23` / `0.22` | `0.20` / `0.05` / `0.04` |
| `decision_tree` | `6` | `180` | `30` | `33.27` / `1.49` / `1.35` | `2.30` / `0.20` / `0.18` |
| `logistic_regression` | `12` | `360` | `60` | `471.08` / `2.98` / `2.88` | `32.32` / `0.41` / `0.40` |
| `knn` | `9` | `270` | `45` | `16.84` / `28.87` / `28.42` | `1.30` / `3.33` / `3.26` |
| `hist_gradient_boosting` | `6` | `180` | `30` | `172.21` / `3.53` / `3.54` | `55.43` / `1.97` / `2.00` |
| `random_forest` (`200`, `n_jobs=1`) | `6` | `180` | `30` | `1,569.49` / `23.41` / `23.25` | `100.72` / `3.45` / `3.41` |
| **Total** | **`40`** | **`1,200`** | **`200`** | **`2,264.56` / `60.51` / `59.66`** | **`192.27` / `9.41` / `9.29`** |

---

## 3. Best Configurations (Predefined Rule: Max Mean Macro-F1, Tie: Max Mean Balanced Accuracy)

| Validation Strategy | Set | Selected `config_id` | Macro-F1 (mean ± SD) | Bal Acc (mean ± SD) | Accuracy (mean ± SD) | Weighted-F1 (mean ± SD) | Repeat OOF Macro-F1 (mean ± SD) |
|---|---|---|---|---|---|---|---|
| `repeated_stratified_10x3` | **A (`22`)** | `rf__setA__none__cw` | **`0.9971 ± 0.0019`** | `0.9961 ± 0.0028` | `0.9973 ± 0.0013` | `0.9973 ± 0.0013` | `0.9971 ± 0.0003` |
| `repeated_stratified_10x3` | **B (`19`)** | `hgb__setB__none__cw` | **`0.4673 ± 0.0125`** | `0.5521 ± 0.0174` | `0.5272 ± 0.0119` | `0.4901 ± 0.0104` | `0.4672 ± 0.0035` |
| `repeated_stratified_10x3` | **C (`13`)** | `hgb__setC__none__cw` | **`0.1835 ± 0.0091`** | `0.2011 ± 0.0139` | `0.2189 ± 0.0100` | `0.2423 ± 0.0105` | `0.1838 ± 0.0063` |
| `time_series_split_5_gap48` | **A (`22`)** | `hgb__setA__none__cw` | **`0.9951 ± 0.0013`** | `0.9940 ± 0.0014` | `0.9949 ± 0.0005` | `0.9949 ± 0.0005` | — |
| `time_series_split_5_gap48` | **B (`19`)** | `hgb__setB__none__cw` | **`0.4600 ± 0.0245`** | `0.4748 ± 0.0398` | `0.5165 ± 0.0102` | `0.4945 ± 0.0160` | — |
| `time_series_split_5_gap48` | **C (`13`)** | `hgb__setC__none__cw` | **`0.1960 ± 0.0105`** | `0.2005 ± 0.0076` | `0.3151 ± 0.0179` | `0.3039 ± 0.0087` | — |

*(Note: `repeated_stratified_10x3` fold SD is computed across 30 dependent folds sharing `11,962` underlying rows; see `repeat_oof_metrics.csv` for non-duplicated 3-repeat OOF SD. `rf__setA__none__unw` scored `0.9971 ± 0.0023` Macro-F1 on Stratified CV, nearly tied with `rf__setA__none__cw` — formal significance testing belongs to Part 2 Step D.)*

---

## 4. Key Preprocessing & Model Findings

Full 40-config tables: [stratified/compare_cv_results.csv](../tables/phase4_2/stratified/compare_cv_results.csv), [temporal/compare_cv_results.csv](../tables/phase4_2/temporal/compare_cv_results.csv), and [compare_cv_combined.csv](../tables/phase4_2/compare_cv_combined.csv).

- **Dummy floor (`dummy__setA__none__unw`):**
  - Stratified `10×3`: `Accuracy = 0.4284`, `BalAcc = 0.2000`, `Macro-F1 = 0.1200`.
  - Temporal `TS-5`: `Accuracy = 0.4271`, `BalAcc = 0.2000`, `Macro-F1 = 0.1197`.
- **Effect of scaling (`C3`) on `LR` and `KNN`:**
  - `LogisticRegression` on Set A jumped from `0.5414` Macro-F1 (`none`, **100% convergence warnings**) to **`0.8154`** (`standard`, `0` warnings) and `0.8096` (`robust`, `0` warnings) on Stratified CV (and `0.5460` → `0.7958` on `TS-5`).
  - `KNeighbors` on Set A jumped from `0.3530` (`none`) to **`0.5328`** (`standard`) and `0.4718` (`robust`) on Stratified CV (and `0.3344` → `0.5080` on `TS-5`).
  - On Set B, `LR` jumped from `0.1960` (`none`) to `0.4069` (`standard`) / `0.4005` (`robust`). On Set C, unweighted `LR` (`standard` & `robust`) collapsed to the exact majority-class dummy baseline (`Macro-F1 = 0.1200`, `BalAcc = 0.2000`).
- **Effect of `class_weight` (`10.55:1` imbalance):**
  - Consistently increased **`balanced_accuracy`** on Sets A and B for `LR` (`0.8237` → `0.8448` on Set A; `0.4597` → `0.5574` on Set B), `DT` (`0.4552` → `0.5454` on Set B), and `HGB` (`0.4787` → `0.5521` on Set B), while slightly lowering raw `accuracy` — expected precision/recall trade-off for minority classes.
  - On Set A, unweighted `DT` (`0.9949`) slightly exceeded weighted `DT` (`0.9846`) because the underlying threshold cascade is nearly noise-free.

---

## 5. Confusion Matrix Interpretation (`confusion_matrices_set_A_B_C.png`)
- **Set A (`22` predictors):** Nearly pure `0.98–1.00` diagonal across all 5 classes on both `10×3` and `TS-5` → directly confirms near-deterministic rule recovery from simultaneous `(soil_moisture_pct, air_temperature_c, relative_humidity_pct)`.
- **Set B (`19` predictors, removing `T, RH, SM`):**
  - **`Heat_Stress`** recall = `0.72` (`10×3`) / `0.48` (`TS-5`) and **`High_Humidity`** recall = `0.78` (`10×3`) / `0.57` (`TS-5`) — partially reconstructed via diurnal proxies (`soil_temperature_c`, `evapotranspiration_mm`, `solar_radiation_w_m2`, `light_intensity_lux`, `leaf_wetness_pct`, where `solar/light == 0` isolates nighttime `High_Humidity`).
  - **`Dry_Stress`** recall collapses to **`0.09`** (`10×3`) / **`0.15`** (`TS-5`), with **`48–49%`** misclassified as `Optimal`, because `soil_moisture_pct` is only weakly correlated (`|r| <= 0.17`) with all secondary features!
- **Set C (`13` low-association predictors):** Uniform prediction rows across all true classes (`BalAcc ≈ 0.2005–0.2011` ≈ exact `1/5` random chance), empirically confirming negligible standalone predictive signal without `(T, RH, SM)` and diurnal proxies.

---

## 6. `HistGradientBoostingClassifier` Early-Stopping Diagnostics
Because default `early_stopping='auto'` triggers strictly when `n_train > 10,000` in `scikit-learn==1.10.0`:

| Strategy | Config | `do_early_stopping_` | `n_iter_` (min / median / max) |
|---|---|---|---|
| Stratified `10×3` (`n_train = 10,765–10,766`) | `hgb__setA__none__cw` / `unw` | **`True`** (`30/30` each) | `40 / 47.5 / 100` · `38 / 45.0 / 79` |
| Stratified `10×3` (`n_train = 10,765–10,766`) | `hgb__setB__none__cw` / `unw` | **`True`** (`30/30` each) | `30 / 36.0 / 43` · `34 / 42.0 / 58` |
| Stratified `10×3` (`n_train = 10,765–10,766`) | `hgb__setC__none__cw` / `unw` | **`True`** (`30/30` each) | `10 / 10.0 / 19` · `10 / 10.0 / 14` |
| Temporal `TS-5` (`n_train = 1,949–9,921`) | All 6 `hgb__*` configs | **`False`** (`5/5` each) | **`100 / 100.0 / 100`** (all 30 fits) |

*(Note: Stratified HGB stops after ~10 iterations on noise Set C via its internal 10% validation slice, whereas Temporal HGB runs all 100 boosting iterations — a methodological asymmetry to keep explicit when comparing Stratified vs Temporal HGB metrics.)*

---

## 7. Warnings & Convergence Diagnostics
- **Stratified `10×3`:** `90 / 1,200` folds emitted warnings — **100% `ConvergenceWarning`** exclusively from the 3 *unscaled* `LogisticRegression` configs (`lr__setA__none__unw`: `30/30`, `lr__setB__none__unw`: `30/30`, `lr__setC__none__unw`: `30/30`, `lbfgs` hit `max_iter=1000`).
- **Temporal `TS-5`:** `15 / 200` folds emitted warnings — **100% `ConvergenceWarning`** exclusively from the same 3 unscaled `LR` configs (`5/5` each).
- **All scaled `LR` (`standard`/`robust`) and all `DT`, `RF`, `HGB`, `KNN`, `Dummy` runs:** **`0` warnings across all `1,295` fits**.

---

## 8. Integrity Audit & Scientific Limitations
- **Audit results (verified post-run):**
  - `18/18` baseline SHA-256 hashes unchanged (raw CSV `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`, all `14` Phase 3 artifacts, all `3` Phase 4.1 files).
  - `stratified/fold_predictions.csv.gz` (`33,798,201` bytes): `1,435,440` data rows, `0` duplicate headers, `max_proba_sum_err = 2.000e-10` (`<= 1e-7`), `0` gap/non-dev IDs.
  - `temporal/fold_predictions.csv.gz` (`9,214,545` bytes): `398,600` data rows, `0` duplicate headers, `max_proba_sum_err = 2.000e-10`, `0` gap/non-dev IDs.
  - `fold_metrics.csv`: `1,200` strat / `200` temp rows; `repeat_oof_metrics.csv`: `120` rows (`11,962` unique rows each); `confusion_matrices.csv`: exact sums `11,962.0` (avg/repeat) and `9,965.0` (sum over 5 folds).
  - **Final chronological test set (`2,990` rows, `test_index.csv`):** **Never accessed, evaluated, or used for selection.**
- **Preserved scientific limitations:**
  1. Concurrent classification (`h = 0`), **not** future forecasting.
  2. Stratified CV breaks chronology; Temporal CV evaluates out-of-time robustness on `9,965 / 11,962` (`83.31%`) dev rows (`1,997` globally unvalidated = Fold 1 train + Fold 1 gap).
  3. Spatial CV disabled (`0/30` fixed-location sensors; `30/30` in all `5` overlapping zones).
  4. Set A near-perfect scores reflect **threshold-rule recovery** from `(T, RH, SM)` (`99.94%` mixed / `99.96%` strict rule match; authoritative generator docs still missing).
  5. Set B retains strong secondary diurnal proxies; Set C is a low-association diagnostic control, not proof of leakage-free predictors.
  6. `evapotranspiration_mm` full-day magnitude anomaly (`89.08–101.01 mm/day`) remains unresolved.
  7. High benchmark scores must **not** be presented as proof of real-world field deployment performance.
