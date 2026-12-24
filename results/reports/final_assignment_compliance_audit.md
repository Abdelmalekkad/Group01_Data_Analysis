# Final Assignment Compliance Audit — Part 1 (ING2 Precision Agriculture Mini-Project)

**Project:** Precision Agriculture Monitoring Using Machine Learning Models  
**Level:** ING2 (teams of 2 — *not* Master 1) | **Academic Year:** 2026–2027  
**Audit Date:** 2026-12-24  
**Primary Authoritative Source Available:** `instructions/Detailled workfolw_Part1_Mini project.pdf` (9 pages)  
**Missing Referenced Documents (`A6`):** `instructions/project_requirements.pdf`, `instructions/All files_CSV.pdf`, `Precision Agriculture Monitoring mini_project.pdf` (cited on p. 9 of the available PDF)  
**Audit Mode:** **Read-only compliance audit** — zero source files, datasets, split files, or Phase 4.2 outputs were modified; zero experiments or Part 2 tasks were executed.

---

## Executive Summary

The **technical core of Part 1 (Phases 1, 2, 3, 4.1, and 4.2)** is complete, methodologically defensible, strongly tested (**69 tests collected** across `tests/test_phase1.py`–`test_phase4_2.py`, last full execution **`69 passed, 0 failed, 0 skipped`**), and verified against immutable raw data (**SHA-256 unchanged:** `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`, `3,254,959` bytes). The final chronological test set (`data/processed/test_index.csv`, `2,990` rows) remains strictly untouched (`final_test_accessed: False` in `phase4_2_manifest.json`).

**Overall Part 1 Submission Verdict: `NOT READY FOR SUBMISSION` (Technical Core Ready; Documentation, Step 10 Diurnal Features & Packaging Remaining).**

### Compliance Counts & Percentages (Calculated Directly from Section 1 Audit Table)

| Scope / Status | Count | Notes |
|---|---:|---|
| `COMPLETED AND VERIFIED` | **30** | Exact deliverables & contents verified on disk |
| `IMPLEMENTED BUT NOT VERIFIED` | **0** | — |
| `PARTIALLY COMPLETED` | **3** | `P4-R04` (`5-fold` vs `10×3`), `SUB-R02` (stale `README.md`), `SUB-R03` (repo vs `GroupXX_Data_Analysis/`) |
| `MISSING` | **5** | `P4-R02` (Step 10 `hour_sin`/`hour_cos`), `P4-R12` (`C5` benchmark), `SUB-R04` (`Report/GroupXX_Report.pdf`), `SUB-R05` (`Presentation/GroupXX_Presentation.pptx`), `SUB-R06` (`.ipynb` notebooks) |
| `SCIENTIFICALLY JUSTIFIED OMISSION` | **6** | `P3-R04`, `P4-R03`, `P4-R06`, `P4-R07`, `P4-R09`, `P4-R11` |
| **Total Audited Part 1 Requirements** | **44** | `30 + 0 + 3 + 5 + 6 = 44` |

- **Strict Completed & Verified Rate (applicable requirements, excluding 6 SJO):** `30 / 38` = **`78.9%`** (`78.95%`).
- **Technical Pipeline Compliance (Phases 1–4 only, excluding 6 Submission items & 6 SJO):** `29 / 32` = **`90.6%`** (`90.63%`).
- **Overall Incl. Scientifically Justified Omissions as Resolved Decisions:** `(30 + 6) / 44` = **`81.8%`** (`81.82%`).
- **Part 2 (Steps A–E, p. 9):** **`NOT STARTED`** (explicitly out of scope for Part 1 compliance denominator).

---

## Verified Repository & Integrity Baseline

- **Project files (excluding `.venv/`, `.git/`, `.pytest_cache/`, `__pycache__/`):** `98` files on disk prior to writing this audit report.
- **Runtime environment:** Python `3.14.3` in `.venv`, `requirements.txt` (30 pinned stable packages incl. `scikit-learn==1.10.0`, `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `statsmodels==0.15.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `pytest==9.2.0`). Not installed: `imbalanced-learn`, `xgboost`, `lightgbm`, `catboost`.
- **Raw dataset (immutable):** `data/raw/precision_agriculture_dataset.csv` — `15,000 × 32`, `3,254,959` bytes, live SHA-256 `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`.
- **Cleaned reference dataset:** `data/processed/data_clean.csv` — `15,000 × 25`, SHA-256 `ba6db514f4c53b76f330f0864402842c45002a055d0aa080cfe0fbfb20a7d6a4`.
- **Automated test suite (`pytest --collect-only -q`):** `69` tests total — `tests/test_phase1.py` (`16`), `tests/test_phase2.py` (`13`), `tests/test_phase3.py` (`10`), `tests/test_phase4.py` (`11`), `tests/test_phase4_2.py` (`19`).
- **Phase 4.2 execution manifest (`results/tables/phase4_2/phase4_2_manifest.json`):** `40` configs, `1,200` stratified + `200` temporal = **`1,400 / 1,400` fits**, `elapsed_seconds = 2712.092` (`45m 12s`), `matrix_sha256 = 9dc6342478722b08eca70eb679016e78c619c919d7014a3351399abd0b5b5187`, `final_test_accessed = False`, `probability_format = %.10f`, `probability_reload_atol = 1e-07`.

---

## Stage 1 — Complete Requirement-by-Requirement Assignment Compliance Audit

Source mapping: `instructions/Detailled workfolw_Part1_Mini project.pdf` (pp. 1–9). Requirements are evaluated on **actual verified contents**, not solely exact flat filenames.

### Phase 1 — Initial Data Preparation (p. 1) — `9 / 9 COMPLETED AND VERIFIED`

| Req ID | Exact Assignment Requirement | Expected Deliverable | Actual Implementation | Evidence (Path / Function / Schema / Tests) | Status | Explanation & Recommended Action |
|---|---|---|---|---|---|---|
| `P1-R01` | Load original `precision_agriculture_dataset.csv` and preserve an unchanged copy | Untouched raw CSV | Raw file immutable; SHA-256 verified before/after every phase | `data/raw/precision_agriculture_dataset.csv` (`3,254,959` B, SHA-256 `f7129d10...beba2`); `test_raw_file_unchanged`, `test_raw_dimensions` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R02` | Create permanent unique `row_id` for every original observation, preserved across operations | `row_id` `0..14999` in processed CSVs | Permanent integer `row_id` aligned across all Phase 1–4.2 outputs | `data/processed/data_clean.csv` (`15000×25`), `data_metadata.csv` (`15000×7`), `excluded_irrigation_leakage_audit.csv` (`15000×10`); `test_data_clean_schema_and_safeguards` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R03` | Inspect schema, missing values, duplicates, invalid types, and impossible values | `data_quality_report.csv` | Full 32-column quality audit (0 nulls, 0 sentinels, 0 duplicates, 0 domain violations) | `results/tables/data_quality_report.csv` (`32×19`); `test_data_quality_report_consistency` | `COMPLETED AND VERIFIED` | Re-verify schema only if `All files_CSV.pdf` (`A6`) is supplied later. |
| `P1-R04` | Review target leakage; remove only columns unavailable at prediction time or directly revealing target | Leakage audit & separated file | 3 direct irrigation columns (`100%` 1:1 with `Dry_Stress`) isolated; 3 rule-input vars (`T, RH, SM`) retained & flagged with 6 strict + 9 mixed = 15 boundary rows | `data/processed/excluded_irrigation_leakage_audit.csv` (`15000×10`), `results/tables/leakage_diagnostics.csv` (`30×13`), `results/tables/target_rule_boundary_exceptions.csv` (`15×13`); `test_excluded_irrigation_audit_file`, `test_boundary_exceptions_documented`, `test_leakage_diagnostics_flags` | `COMPLETED AND VERIFIED` | Preserved in report; include prominently in final PDF report and slides. |
| `P1-R05` | Descriptive exploration: target distribution, summaries, histograms, boxplots, correlations (no global fitting/selection) | `Exploratory_Data.csv`, `class_distribution.csv`, EDA figures | Full numeric summaries (24 raw numeric vars), 5-class distribution, Pearson matrix, 6 PNGs | `results/tables/Exploratory_Data.csv` (`24×24`), `class_distribution.csv` (`5×7`), `correlation_matrix_pearson.csv` (`24×25`), `results/figures/eda_{target_distribution,numeric_histograms,numeric_boxplots,categorical_distributions,correlation_heatmap,leakage_diagnostic}.png`; `test_class_distribution_consistency`, `test_exploratory_data_covers_all_numeric_cols`, `test_correlation_matrix_exact_values` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R06` | Investigate temporal structure & spatial metadata; separate audit metadata | `data_metadata.csv` + preliminary summary | Metadata separated without modifying raw fields | `data/processed/data_metadata.csv` (`15000×7`), `results/tables/sensor_spatial_summary_p1.csv` (`35×14`); `test_data_metadata_alignment` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R07` | Create shared `data_clean.csv` using only documented deterministic cleaning rules (zero learned transforms) | `data_clean.csv` | `15,000 × 25` (`row_id`, `timestamp`, `environmental_condition`, `22` retained raw predictors; 0 NaN, 0 imputation/scaling/clipping/resampling) | `data/processed/data_clean.csv` (SHA-256 `ba6db514...d6a4`); `test_data_clean_schema_and_safeguards` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R08` | Document every cleaning/separation/exclusion decision (fixed vs learned) | `cleaning_decisions.csv` | 10 deterministic rules (`CD-01`–`CD-10`), `CD-10` corrected to `22` retained predictors | `results/tables/cleaning_decisions.csv` (`10×8`); `test_cleaning_decisions_schema`, `test_cleaning_decisions_predictor_count_and_et_anomaly` | `COMPLETED AND VERIFIED` | None required. |
| `P1-R09` | Save cleaning script and reproducible dataset manifest | Script + `dataset_manifest.json` | Versioned manifest with checksums, schemas, target-rule audit, missing docs, and `A1–A8` ambiguities | `src/config.py`, `src/phase1_prepare_data.py`, `data/processed/dataset_manifest.json` (`script_version=1.0.0`), `results/reports/phase1_verification_report.md`; `test_manifest_completeness_and_integrity` | `COMPLETED AND VERIFIED` | None required. |

### Phase 2 — Temporal and Spatial Analysis (pp. 1–2) — `8 / 8 COMPLETED AND VERIFIED`

| Req ID | Exact Assignment Requirement | Expected Deliverable | Actual Implementation | Evidence (Path / Function / Schema / Tests) | Status | Explanation & Recommended Action |
|---|---|---|---|---|---|---|
| `P2-R01` | Parse timestamp, verify chronological order, 30-min intervals, missing/duplicate slots, sparse periods, no artificial rows | Temporal axis diagnostics | Verified global `14,999/14,999` exact 30-min pairs (`0` missing, `0` dups; partial Nov 2024 `n=360`); per-sensor irregular (`median=630 min`, `3.32%` exact 30 min) | `results/tables/temporal_axis_summary.csv` (`24×3`), `results/tables/per_sensor_intervals.csv` (`30×14`); `test_per_sensor_intervals_irregularity` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R02` | Required time-axis files (`Exploratory_temporal.csv` & `timestamp_checks.png`) | CSV + PNG | Combined assignment-compatible `Exploratory_temporal.csv` (axis + test sections) plus interval plot | `results/tables/Exploratory_temporal.csv` (`269×10`), `results/figures/timestamp_checks.png` (`205,593` B); `test_exploratory_temporal_contains_all_sections` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R03` | Diagnose distinct sensors, sensor-to-zone mapping, coordinate stability, and zone overlap | `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv` | All `30` sensors across all `5` zones, `0/30` fixed coordinates, `10/10` overlapping zone bounding boxes | `results/tables/spatial_diagnostics.csv` (`35×23`), `results/tables/sensor_zone_cross_tab.csv` (`30×8`), `results/figures/spatial_overlap_map.png` (`1,139,465` B); `test_sensor_zone_crosstab_integrity`, `test_spatial_diagnostics_no_valid_groups`, `test_spatial_span_uses_actual_midpoint_and_neutral_seasonality_title` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R04` | Evidence-based spatial GroupKFold decision document | `spatial_group_decision.md` | Explains rejection of geographic GroupKFold and distinguishes sensor-ID isolation from spatial generalization | `docs/spatial_group_decision.md` (`4,259` B); `test_spatial_decision_doc_explicit_and_truthful` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R05` | Temporal dependency diagnostics: ACF/PACF, ADF, KPSS, Ljung–Box, cyclostationarity, interpretations | Test results inside `Exploratory_temporal.csv` (+ companion table) | Covers all 20 numeric predictors (`global_autocorrelation: 120`, `ljung_box: 60`, `within_sensor: 20`, `ADF: 20`, `KPSS: 20`, `target: 5`) + deseasonalized residuals | `results/tables/temporal_tests_summary.csv` (`245×10`), `results/tables/cyclostationary_residuals.csv` (`20×11`), `results/tables/Exploratory_temporal.csv` (`269×10`); `test_stationarity_tests_cover_all_20_retained_numeric_predictors`, `test_cyclostationary_residuals_table` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R06` | Cycle, hourly profile & target drift figures | `acf_pacf.png`, `seasonality_mesure.png`, `target_drift_mesure.png`, `date_per_hour.png` | All 4 exact PDF-spelled filenames exist plus monthly target drift CSV (`V=0.0247, p=0.6276`; hourly `V=0.3150, p<1e-300`) | `results/figures/{acf_pacf,seasonality_mesure,target_drift_mesure,date_per_hour}.png`, `results/tables/monthly_target_drift.csv` (`11×7`); `test_required_phase2_files_exist_with_exact_names` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R07` | Correlations, ±6 h lead-lag cross-correlation, past vs future flags, within-sensor check | `lead_lag_analysis.csv` | 13 pairs × 25 lags (`±12` global 30-min rows = `±6 h`), explicit `future_lookahead_leakage_flag`, plus irregular within-sensor `lag=-1` check | `results/tables/lead_lag_analysis.csv` (`325×19`), `results/tables/lead_lag_peak_summary.csv` (`13×9`), `results/tables/within_sensor_lead_lag_summary.csv` (`4×7`); `test_lead_lag_schema_window_and_leakage_flags`, `test_hand_verifiable_impulse_toy_lag_convention` | `COMPLETED AND VERIFIED` | None required. |
| `P2-R08` | Lead-lag visualization | `lead_lag_plot.png` | Generated and verified | `results/figures/lead_lag_plot.png` (`339,657` B), `results/reports/phase2_verification_report.md`; `test_required_phase2_files_exist_with_exact_names` | `COMPLETED AND VERIFIED` | None required. |

### Phase 3 — Build Splits Before Learned Preprocessing (pp. 2–4) — `4 CV, 1 SJO`

| Req ID | Exact Assignment Requirement | Expected Deliverable | Actual Implementation | Evidence (Path / Function / Schema / Tests) | Status | Explanation & Recommended Action |
|---|---|---|---|---|---|---|
| `P3-R01` | Step 5: Disjoint chronological `[DEV][24h GAP][FINAL TEST]`, suitability assessment | `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json` | Working `ratio:0.80`: `11,962` dev / `48` gap / `2,990` test (`2024-01-01` → `2024-11-08`). Final test untouched | `data/processed/{dev_index.csv (11962×3), gap_index.csv (48×3), test_index.csv (2990×3), split_summary.json}`; `src/phase3_build_splits.py`; `test_authorized_phase3_split_artifacts_exist_and_valid`, `test_ratio_080_arithmetic_and_working_baseline_outputs` | `COMPLETED AND VERIFIED` | Note two caveats in final report: (1) `ratio:0.80` is a working decision (Step 5 omits ratio, `A2`); (2) `split_summary.json` phrase `"no monthly drift observed"` should be read alongside Phase 2's caveat that failure to reject monthly target independence (`p=0.6276`) does not prove stationarity. |
| `P3-R02` | Step 6: Repeated Stratified K-Fold (`10 folds × 3 repetitions = 30 evals`, dev only) | `splits_stratified.{csv,json}`, `stratified_class_counts.csv`, `stratified_cv_config.json` | Exact `10×3` splits (`seed=42`) on `11,962` dev rows; disjoint train/val; every row validated once/repeat | `data/processed/{splits_stratified.csv (358860×4), splits_stratified.json, stratified_cv_config.json}`, `results/tables/stratified_class_counts.csv` (`300×6`); `test_full_phase3_invariants_with_explicit_config`, `test_reproducibility_with_same_seed` | `COMPLETED AND VERIFIED` | Minor schema nuance: JSON uses `"random_seed": 42` (singular) while Step 6 prose mentions `"random seeds"`. No companion CSV-schema PDF (`A6`) mandates plural. |
| `P3-R03` | Step 7: Expanding `TimeSeriesSplit(5, gap=48)` on dev sorted by timestamp | `splits_temporal.{csv,json}`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json` | Exact 5 expanding folds, `gap=48` global rows (`24 h`), `9,965 / 11,962` (`83.31%`) dev rows validated at least once | `data/processed/{splits_temporal.csv (39880×4), splits_temporal.json, temporal_cv_config.json}`, `results/tables/{temporal_fold_summary.csv (5×10), temporal_class_counts.csv (75×5)}`; `test_optional_lookback_window_gap_guard`, `test_temporal_rejects_chronology_nesting_gap_and_test_leaks` | `COMPLETED AND VERIFIED` | None required. |
| `P3-R04` | Step 8: `splits_spatial.{csv,json}` GroupKFold folds — *only if* stable independent spatial groups exist | `splits_spatial.{csv,json}` (conditional) | Deliberately omitted (`stress_test_mode="none"`, `n_folds=0`) per Step 8 rule 27 | `data/processed/spatial_cv_config.json`, `docs/spatial_group_decision.md`, `results/tables/spatial_diagnostics.csv` | `SCIENTIFICALLY JUSTIFIED OMISSION` | Fully complies with Step 8 rule 27: `0/30` fixed sensors and `30/30` in all `5` overlapping zones. |
| `P3-R05` | Step 8: Spatial config & decision documentation | `spatial_cv_config.json`, `spatial_diagnostics.csv`, `spatial_group_decision.md` | All 3 files present with dynamic verified counts | `data/processed/spatial_cv_config.json`, `results/tables/spatial_diagnostics.csv` (`35×23`), `docs/spatial_group_decision.md`; `test_authorized_phase3_split_artifacts_exist_and_valid` | `COMPLETED AND VERIFIED` | None required. |

### Phase 4 — Preprocessing, Feature Engineering & CV Benchmarking (pp. 4–8) — `8 CV, 1 PC, 2 M, 5 SJO`

| Req ID | Exact Assignment Requirement | Expected Deliverable | Actual Implementation | Evidence (Path / Function / Schema / Tests) | Status | Explanation & Recommended Action |
|---|---|---|---|---|---|---|
| `P4-R01` | Step 9: Fit all data-dependent preprocessing strictly inside each fold via `Pipeline` / `ColumnTransformer` | `src/preprocessing.py` + `src/phase4_config.py` | Fresh `Pipeline` per fold (`SimpleImputer`, inactive `outlier_clip` hook, scaler, `OneHotEncoder(handle_unknown="ignore")`, `remainder="drop"`, native `class_weight` on train only) | `src/phase4_config.py`, `src/preprocessing.py`; `tests/test_phase4.py` (`11` tests: `test_scaling_and_imputation_fit_only_on_training_data`, etc.) | `COMPLETED AND VERIFIED` | None required. |
| `P4-R02` | Step 10: Time-series cyclical features (`hour_sin`, `hour_cos`) if daily cycle is justified | `temporal_features.py`, `temporal_features.csv`, `temporal_feature_manifest.json` | Not yet created (explicitly deferred during Phase 4.1) | Absent from `src/`, `data/processed/`, `results/` | `MISSING` | **Strongly justified** (`28.8%–95.5%` diurnal variance across 7 predictors; target hourly shift `V=0.3150`; deterministic function of current `t`, `lookback=0`, zero gap impact). Implement before final submission (see Stage 3). |
| `P4-R03` | Step 10: Causal `lag_1` and `lag_2` within-sensor (or global) features | Within-sensor / global lags in `temporal_features.*` | Deliberately deferred / not implemented | `results/tables/per_sensor_intervals.csv` (`median=630 min`, `3.32%` 30-min), `within_sensor_lead_lag_summary.csv` (`|r|<=0.0226`), `cyclostationary_residuals.csv` (resid `|r|<=0.012`) | `SCIENTIFICALLY JUSTIFIED OMISSION` | Neither within-sensor nor global lags are scientifically justified for `h=0` classification. Document this omission explicitly inside `temporal_feature_manifest.json` when implementing `P4-R02`. |
| `P4-R04` | Step 11.1 (1): Stratified K-Fold CV (`5 folds` cited in Step 11.1 vs `10×3` in Step 6) | Stratified CV results | Primary `10×3` (`1,200` fits) executed; separate `5-fold` benchmark **not** executed (`A1` preserved) | `results/tables/phase4_2/stratified/*`; `src/phase3_build_splits.py` supports `--stratified-mode both` | `PARTIALLY COMPLETED` | Step 6 (`10×3`) takes precedence per approved baseline. Document the `A1` contradiction clearly in the report; optionally run a separate `5-fold` check only if instructor requests it. |
| `P4-R05` | Step 11.1 (2): Temporal validation `TimeSeriesSplit(5, gap=48)` | Temporal CV results | `40` configs × `5` folds = `200` fits executed cleanly on `11,962` dev rows | `results/tables/phase4_2/temporal/{fold_metrics.csv (200×44), fold_predictions.csv.gz (398,600 rows), compare_cv_results.csv (40×26), confusion_matrices.csv (1000×8)}` | `COMPLETED AND VERIFIED` | None required. |
| `P4-R06` | Step 11.1 (3): `GroupKFold(5)` by `sensor_node_id` (unseen-sensor) | Spatial/sensor CV results | Disabled (`spatial_stress_test_mode="none"`) | `data/processed/spatial_cv_config.json`, `docs/spatial_group_decision.md` | `SCIENTIFICALLY JUSTIFIED OMISSION` | `0/30` sensors occupy fixed physical locations; `30/30` roam across all `5` zones (`ANOVA p=0.46–0.94`). Does not evaluate unseen physical stations. |
| `P4-R07` | Step 11.1 (4): `GroupKFold(5)` by `field_zone` (unseen-zone) | Spatial/zone CV results | Disabled (`spatial_stress_test_mode="none"`) | `data/processed/spatial_cv_config.json`, `docs/spatial_group_decision.md` | `SCIENTIFICALLY JUSTIFIED OMISSION` | All `5` zones overlap completely (`10/10` bbox pairs, `ANOVA p=0.10–0.95`) and share all `30` sensors. Cannot isolate geography or sensors. |
| `P4-R08` | Step 11.2 `C1`: Basic reference preprocessing configuration | Reference baseline runs | Clean `data_clean.csv` + `SimpleImputer(median)` safeguard + `OneHotEncoder`, unscaled baseline across all 6 models & 3 feature sets | `results/tables/phase4_2/*/compare_cv_results.csv` (`scaling_mode=none`) | `COMPLETED AND VERIFIED` | None required. |
| `P4-R09` | Step 11.2 `C2`: Imputation comparison (`median` vs `mean` vs `KNN`) | Comparative imputation runs | Not run (`SimpleImputer` safeguard included only) | `results/tables/data_quality_report.csv` (`0/15,000` missing, `0` sentinels across all 32 cols) | `SCIENTIFICALLY JUSTIFIED OMISSION` | On a dataset with zero missing values, `mean`, `median`, and `KNN` imputation produce mathematically identical transformed matrices (zero scientific signal). |
| `P4-R10` | Step 11.2 `C3`: Scaling comparison (`none`, `StandardScaler`, `RobustScaler`) | Controlled scaling experiments | Executed for `LogisticRegression` (`12` cfgs) & `KNN` (`9` cfgs) across Sets A/B/C (`630` strat + `105` temp = `735` fits) | `results/tables/phase4_2/compare_cv_combined.csv` (`80×30`); `LR` Set A Macro-F1 `0.5414→0.8154` (`standard`) / `0.8096` (`robust`), eliminating all `105` `ConvergenceWarning`s | `COMPLETED AND VERIFIED` | None required. |
| `P4-R11` | Step 11.2 `C4`: Outlier handling comparison (clipping/winsorization vs retaining extremes) | Comparative outlier runs | Deferred; inactive `"outlier_clip": "passthrough"` hook preserved in `src/preprocessing.py` | `results/tables/Exploratory_Data.csv` (`rainfall_mm`: `12,808/15,000 = 85.39%` zeros, `IQR=0.0`, `2,192` flagged); `0` domain-rule violations | `SCIENTIFICALLY JUSTIFIED OMISSION` | Naïve IQR clipping destroys all `2,192` valid rain events; extreme `T`/`RH` values define `Heat_Stress`/`High_Humidity`. Optional targeted p99 winsorization on Set B only is listed in Stage 3. |
| `P4-R12` | Step 11.2 `C5`: Feature engineering benchmark (`C1 + C5`) | Comparative FE experiment | Not executed (depends on `P4-R02` `hour_sin`/`hour_cos`) | Absent from `results/tables/` | `MISSING` | Execute a small targeted `Set B` vs `Set B + {hour_sin, hour_cos}` experiment **without** rerunning the 1,400-fit baseline (Stage 3). |
| `P4-R13` | Step 11.3: Report per-fold & mean/SD Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy, per-class P/R/F1, train/inference time, confusion analysis | Metrics & analysis report | All required metrics + separate `predict_time_s` & `predict_proba_time_s` + HGB `do_early_stopping_`/`n_iter_` + warning tracking | `results/tables/phase4_2/{stratified,temporal}/fold_metrics.csv` (`44` cols incl. all 5 classes × P/R/F1/support), `results/reports/phase4_2_benchmark_report.md` | `COMPLETED AND VERIFIED` | None required. |
| `P4-R14` | Step 11.4: Required evaluation CSVs (`fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`) | 3 CSV files | All contents exist under nested `results/tables/phase4_2/{stratified,temporal}/` with `.csv.gz` compression (`%.10f`, `mtime=0`, `max_proba_sum_err=2.000e-10`), plus `repeat_oof_metrics.csv` & `compare_cv_combined.csv` | `stratified/{fold_metrics.csv (1200×44), fold_predictions.csv.gz (33.8 MB, 1,435,440 rows), compare_cv_results.csv (40×30), repeat_oof_metrics.csv (120×12), confusion_matrices.csv (1000×8)}`; `temporal/{fold_metrics.csv (200×44), fold_predictions.csv.gz (9.2 MB, 398,600 rows), compare_cv_results.csv (40×26), confusion_matrices.csv (1000×8)}`; `compare_cv_combined.csv (80×30)` | `COMPLETED AND VERIFIED` | Content is **100% present**; nested layout intentionally preserved Phase 1–4.1 test guards. Document mapping clearly in `README.md` and final submission package. *(Note: `temporal/compare_cv_results.csv` has 26 cols because non-overlapping temporal folds have no `oof_*` cols.)* |
| `P4-R15` | Step 11.4: Required figures (`confusion_matrix.png`, `cv_results_comparison.png`) | 2 PNG figures | 3 high-resolution figures covering Set A/B/C confusion matrices & separate Stratified/Temporal CV comparisons | `results/figures/phase4_2/{confusion_matrices_set_A_B_C.png, cv_results_comparison_stratified.png, cv_results_comparison_temporal.png}` | `COMPLETED AND VERIFIED` | Descriptive filenames are clearer than single merged figures; visually verified in Phase 4.2. |
| `P4-R16` | Page 8: Mandatory 11-point leakage checklist (row ID, overlaps, temporal gap, spatial check, stratification, train-only transforms, resampling, test independence) | Verified leakage controls | All applicable controls verified via automated tests & manifest hashes; PCA/feature selection/resampling/outlier clipping unused (N/A) | `tests/test_phase3.py` (`10`), `tests/test_phase4.py` (`11`), `tests/test_phase4_2.py` (`19`); `phase4_2_manifest.json` (`18/18` hashes unchanged, `final_test_accessed=False`) | `COMPLETED AND VERIFIED` | Summarize all 11 rows explicitly as a table inside the final PDF report. |

### Submission Package & Final Deliverables (pp. 8–9) — `1 CV, 2 PC, 3 M`

| Req ID | Exact Assignment Requirement | Expected Deliverable | Actual Implementation | Evidence (Path / Status) | Status | Explanation & Recommended Action |
|---|---|---|---|---|---|---|
| `SUB-R01` | `requirements.txt` with pinned dependencies & Python version | `requirements.txt` | 30 pinned stable packages (no pre-release pins); Python `3.14.3` verified | `requirements.txt`, `pyproject.toml`, `phase4_2_manifest.json` | `COMPLETED AND VERIFIED` | None required. |
| `SUB-R02` | `README.md` explaining folder contents, Python/deps, execution order, input location, target, commands | Current `README.md` | Exists, **but severely STALE** — still states *"Phase 3 (splitting) and Phase 4 (modelling) have NOT started"* and omits `phase3`, `phase4_config`, `preprocessing`, `phase4_2_benchmark` | `README.md` (line 5, lines 28–75) | `PARTIALLY COMPLETED` | **Mandatory update** before submission (Stage 3). |
| `SUB-R03` | Recommended directory structure `GroupXX_Data_Analysis/` (`Report/`, `Presentation/`, `Source_Code/`, `Data/`, `Results/{Figures,Tables}/`) | Packaged submission folder | Current repo uses standard engineering layout (`src/`, `tests/`, `data/`, `results/`, `docs/`); final `GroupXX_Data_Analysis/` copy not assembled | Workspace root directory listing | `PARTIALLY COMPLETED` | Keep the working repo intact (tests depend on current paths); assemble a clean export copy `GroupXX_Data_Analysis/` at final packaging time. |
| `SUB-R04` | Complete final PDF report (`Report/GroupXX_Report.pdf`, numbered figures/tables; optional DOCX if requested) | `Report/GroupXX_Report.pdf` | Only modular Markdown reports exist (`phase1_verification_report.md`, `phase2_verification_report.md`, `phase4_2_benchmark_report.md`, `spatial_group_decision.md`) | No `Report/` folder or `.pdf` deliverable on disk | `MISSING` | **Mandatory** for Part 1 submission. |
| `SUB-R05` | Final presentation (`Presentation/GroupXX_Presentation.pptx` + exported PDF) | `.pptx` + `.pdf` | Not created | No `Presentation/` folder on disk | `MISSING` | **Mandatory** for Part 1 submission. |
| `SUB-R06` | Source code `.py` scripts **and** notebooks `.ipynb` | `.py` + `.ipynb` | Complete reproducible `.py` pipeline (`src/*.py`); zero `.ipynb` notebooks | `src/` contains 7 `.py` modules + `__init__.py`; 0 `.ipynb` files | `MISSING` | Optional/low-priority wrapper: create a clean read-only showcase notebook loading verified outputs (do **not** duplicate 45-min training inside it). |

### Part 2 — Steps Following Winter Break (p. 9) — *Excluded from Part 1 Score*

| Step | Objective | Status |
|---|---|---|
| A | Model hyperparameter tuning and optimization | `NOT STARTED` (out of scope for Part 1) |
| B | Training best hyperparameters & evaluation on untouched final test set (`2,990` rows) | `NOT STARTED` (out of scope for Part 1) |
| C | Ablation studies and robustness analysis | `NOT STARTED` (out of scope for Part 1) |
| D | Statistical significance testing and model comparison | `NOT STARTED` (out of scope for Part 1) |
| E | Model explainability and feature importance analysis | `NOT STARTED` (out of scope for Part 1) |

*(Deadline anomaly `A5` preserved: p. 9 lists Part 1 deadline `24 December 2026` and Part 2 deadline `14 Janvier 2026` — likely a typo for `14 Janvier 2027` requiring instructor confirmation.)*

---

## Stage 2 — Analysis of Unresolved Scientific Decisions

### 1. Temporal Feature Engineering (Step 10)
- **What is justified (`hour_sin`, `hour_cos`):**
  - Seven numeric predictors are strongly cyclostationary (`cyclostationary_residuals.csv`): `evapotranspiration_mm` (`95.53%` diurnal variance explained), `solar_radiation_w_m2` (`94.86%`), `light_intensity_lux` (`92.86%`), `air_temperature_c` (`85.10%`), `soil_temperature_c` (`78.90%`), `relative_humidity_pct` (`69.41%`), and `leaf_wetness_pct` (`28.79%`).
  - The target itself shifts strongly by hour of day (`Cramér's V = 0.3150`, `p < 1e-300`, though naive χ² ignores serial autocorrelation; rely on effect size `V`).
  - `hour_sin = sin(2π · hour / 24)` and `hour_cos = cos(2π · hour / 24)` (use fractional hour `hour + minute / 60` for exact 30-min resolution, or document exact choice vs integer `hour` from PDF formula!) are **deterministic functions of current timestamp `t`**, require **`lookback_window_steps = 0`**, create zero NaN rows at boundaries, and leave the **48-row global temporal gap invariant intact**.
- **What is NOT justified (`lag_1`, `lag_2`):**
  - *Within-sensor lags:* Individual sensors have `median = 630 min` (`10.5 h`) consecutive diffs; only `3.32%` (`497 / 14,970`) are exact `30 min`, and `2,924` gaps exceed `24 h`. Verified `within_sensor_lead_lag_summary.csv` correlations are negligible (`|r| <= 0.0226` across all 4 diagnostic pairs, e.g., `rainfall→soil_moisture r=-0.0133, p=0.1031`).
  - *Global row lags:* After removing the 48 half-hour slot means, residual linear autocorrelation drops to `|r| <= 0.0118` at lag-1 and `|r| <= 0.0102` at lag-2 for all top 7 diurnal variables (`cyclostationary_residuals.csv`). Moreover, consecutive global rows belong to **different sensor nodes**.
  - *Future boundary leakage check:* Zero future information enters `hour_sin`/`hour_cos`, and no cross-boundary imputation or shift is needed when lags are omitted.

### 2. Validation Strategy Conflicts (`A1` & `A4`)
- **`10×3` RepeatedStratifiedKFold vs `5-fold` StratifiedKFold (`A1`):**
  - Step 6 (p. 3) explicitly prescribes `10 folds × 3 repetitions = 30 evaluations`; Step 11.1 (p. 5) mentions `StratifiedKFold` with `5 folds`.
  - Working project decision kept Step 6 (`10×3`, `seed=42`) as the primary protocol because it provides lower-variance estimates and matches the explicit Step 6 specification/diagram.
  - Note: Both `10×3` and `5-fold` are **exchangeable benchmarks** (they break chronology). Neither should be merged with the other; the `A1` conflict remains openly flagged pending instructor confirmation.
- **Disabling Spatial `GroupKFold` (`sensor_node_id` & `field_zone`, `A4`):**
  - `0 / 30` sensors occupy fixed coordinates; `30 / 30` sensors appear in all `5` zones; `10 / 10` zone bounding boxes overlap across the entire study footprint.
  - Per Step 8 rule 27, fabricating geographic groups would be scientifically invalid. Omitting `GroupKFold` is the **scientifically correct compliance choice**. Note the distinction: `sensor_node_id` isolation would only test *ID memorization / unseen synthetic label* (not a new physical station).

### 3. Preprocessing Comparisons (`C2`, `C3`, `C4`)
- **`C2` (Imputation):** `0 / 15,000` missing values and `0` sentinel strings exist across all 32 raw columns (`data_quality_report.csv`). `SimpleImputer(strategy="median")` is retained inside the `Pipeline` strictly as a deployment safeguard; comparing `mean`, `median`, and `KNN` on 0-NaN data yields mathematically identical outputs.
- **`C4` (Outlier clipping/winsorization):** `0` domain-rule violations exist. Critically, **`rainfall_mm` has `12,808 / 15,000` (`85.39%`) exact zeros (`q25=q75=IQR=0.0`)**, so naïve IQR clipping zeroes out all `2,192` genuine rain events! Furthermore, extreme values of `air_temperature_c` (max `39.61 °C`) and `relative_humidity_pct` (max `98.00%`) literally *define* `Heat_Stress` and `High_Humidity`. The inactive `"outlier_clip": "passthrough"` hook in `src/preprocessing.py` preserves future extensibility if a targeted training-only percentile cap (e.g., `[0, p99]` on Set B) is ever requested.
- **`C3` (Scaling):** Fully completed (`735` fits across `LR` and `KNN` × `none`/`standard`/`robust`). Empirical payoff was dramatic: `LR` Set A jumped from `0.5414` (100% convergence warnings) to `0.8154` (`standard`, 0 warnings); `KNN` Set A jumped from `0.3530` to `0.5328` (`standard`).

### 4. Dataset-Specific Issues & Verified Phase 4.2 Implications
- **`PM2.5` leftover template artifact (`A7`):** Steps 11.1 (p. 5) and 11.2 (p. 6) retain `"PM2.5"` text from an air-quality template. The actual target is `environmental_condition` (`5` imbalanced classes, `10.55:1` ratio: `Optimal 42.55%`, `Dry_Stress 23.71%`, `Adverse 22.41%`, `High_Humidity 7.29%`, `Heat_Stress 4.03%`).
- **Near-deterministic `(T, RH, SM)` label cascade (`A3`):** `14,991 / 15,000` (`99.94%`) mixed-inequality match (`9` exceptions) and `14,994 / 15,000` (`99.96%`) strict-inequality match (`6` exceptions); all `15` unique exceptions lie on 2-decimal rounding boundaries. Phase 4.2 confirmed this empirically:
  - **Set A (`22`):** `rf__setA__none__cw` `Macro-F1 = 0.9971` (`10×3`), `hgb__setA__none__cw` `0.9951` (`TS-5`) → **rule recovery, not field generalization**.
  - **Set B (`19`, removes `T, RH, SM`):** `hgb__setB__none__cw` `0.4673` (`10×3`) / `0.4600` (`TS-5`) → `Heat_Stress` (`0.72/0.48`) & `High_Humidity` (`0.78/0.57`) partially recovered via diurnal proxies; `Dry_Stress` collapses to `0.09/0.15`.
  - **Set C (`13`, control):** `hgb__setC__none__cw` `0.1835` (`10×3`) / `0.1960` (`TS-5`) → `BalAcc ≈ 0.2005–0.2011` (random chance), diagnostic control only (not claimed leakage-free).
- **`HistGradientBoostingClassifier` early-stopping asymmetry:** Default `early_stopping="auto"` triggers at `n_train > 10,000`, so `do_early_stopping_=True` on all `180` stratified fits (`n_iter_` median `10.0–47.5`) vs `False` on all `30` temporal fits (`n_iter_=100`).
- **`evapotranspiration_mm` unit/plausibility anomaly:** Full-day 48-slot sums reach `89.08–101.01 mm/day` (`max=5.37`, `median=1.36`), unexplained by the available documentation. Values remain untouched pending authoritative data dictionary.
- **Unresolved monthly feature drift caveat:** `split_summary.json` claims `"no monthly drift observed"`; Phase 2 formally recorded monthly **target** drift (`V=0.0247, p=0.6276`), noting failure to reject independence is not proof of stationarity.

---

## Stage 3 — Minimal Prioritized Completion Plan (Part 1 Only)

> **Preservation Guarantee:** None of the items below require modifying `data/raw/`, Phase 1–3 processed artifacts, or rerunning the 45-minute, 1,400-fit Phase 4.2 baseline.

### Mandatory Actions (Required for Compliant Part 1 Submission)

| Priority | Action | Missing Item(s) | Scientifically Justified? | Files to Create / Modify | Expected Outputs | Tests Needed | Impact / Rerun Phase 4.2? |
|---|---|---|---|---|---|---|---|
| **M1** | **Implement Step 10 diurnal features (`hour_sin`, `hour_cos` ONLY) + targeted `C5` ablation on `Set B`** | `P4-R02`, `P4-R12` | **Yes** (`28.8–95.5%` diurnal var; target `V=0.3150`; `lookback=0`, zero leakage). Explicitly omit `lag_1`/`lag_2` in manifest | Create `src/temporal_features.py`, `tests/test_step10_temporal_features.py` (new isolated dirs `results/tables/phase4_c5/`) | `data/processed/temporal_features.csv` (`15000×3` or dev-indexed), `data/processed/temporal_feature_manifest.json`, small `C5` comparison CSV + PNG (e.g., `Set B` vs `Set B + {hour_sin, hour_cos}` on `LR-std`, `DT`, `RF`, `HGB`, `KNN-std` — **~2–4 min**, reusing frozen Phase 3 folds) | Verify `row_id` alignment, `[-1,1]` bounds, exact sin/cos math, `lookback=0`, zero future info, unchanged Phase 1–4.2 hashes | **Zero rerun** of 1,400-fit baseline; read-only reuse of Phase 3 folds |
| **M2** | **Refresh stale project documentation** | `SUB-R02` (`README.md`), stale `docs/master_checklist.md` | Yes (reproducibility & grader accuracy) | Update `README.md`, `docs/master_checklist.md` | Accurate status covering Phases 1–4.2 + Step 10, exact commands, nested-to-PDF filename mapping table | Manual link check + confirm no broken references | Zero code/data change; zero rerun |
| **M3** | **Write & export unified Part 1 Report (`Report/GroupXX_Report.pdf`)** | `SUB-R04` | Yes (core graded deliverable) | Compile Markdown/LaTeX/DOCX source → `Report/GroupXX_Report.pdf` | Numbered figures/tables covering Phases 1–4.2, `C1–C5` decisions, 11-point leakage checklist, `A1–A8` ambiguities, ET₀ & `(T,RH,SM)` rule limitations | Visual PDF page review, cross-check every metric against CSVs | Zero rerun |
| **M4** | **Build Part 1 Presentation (`Presentation/GroupXX_Presentation.pptx` + PDF export)** | `SUB-R05` | Yes (core graded deliverable) | Create `Presentation/GroupXX_Presentation.pptx` + `Presentation/GroupXX_Presentation.pdf` | Concise slide deck summarizing problem, workflow, dataset findings, validation design, Phase 4.2 + `C5` results, limitations | Visual slide check | Zero rerun |
| **M5** | **Assemble `GroupXX_Data_Analysis/` submission package** | `SUB-R03` | Yes (exact instructor folder layout, p. 8) | Export script or copy step into `GroupXX_Data_Analysis/` (*keep original repo structure untouched so all 69+ pytest guards stay green!*) | `GroupXX_Data_Analysis/{README.md, requirements.txt, Report/, Presentation/, Source_Code/, Data/, Results/{Figures,Tables}/}` (optionally include a mapping README inside `Results/` explaining nested `phase4_2/` & `.csv.gz` compression) | Verify all CSV/JSON/PNG/PDF/PPTX files copied, checksum matches raw CSV, archive size acceptable | Zero rerun |

### Optional / Instructor-Gated Improvements (Do NOT Run Without Explicit Approval)

| ID | Optional Item | Why Optional / Condition | Impact on Baseline |
|---|---|---|---|
| **O1** | Showcase walkthrough notebook (`Source_Code/Part1_Walkthrough.ipynb`) | Satisfies `.ipynb` mention in `SUB-R06`; loads verified outputs read-only (does **not** retrain 1,400 fits) | Zero impact |
| **O2** | Separate `5-fold StratifiedKFold` check (`A1`) | Only if instructor confirms Step 11.1 `5-fold` is additionally required alongside Step 6 `10×3` (`src/phase3_build_splits.py` already supports `--stratified-mode both`) | Zero impact if written to separate directory |
| **O3** | Targeted `C4` percentile winsorization test on `Set B` (`rainfall_mm: [0, p99]`) | Only to demonstrate empirical impact of training-only capping if requested; keep `C4` omission documented otherwise | Zero impact |
| **O4** | `C2` 0-NaN equivalence audit note/table | Concise 3-row CSV noting `median == mean == KNN` on 0-NaN data | Zero impact |
| **O5** | Confirm `A1–A8` & missing PDFs (`project_requirements.pdf`, `All files_CSV.pdf`, `Precision Agriculture Monitoring mini_project.pdf`) with instructor | Before freezing Part 2 plan (`Steps A–E`) | May affect Part 2 scope only |

---

## Key Items Requiring User Decision Before Any Implementation

1. **Step 10 (`M1`):** Approve creating `src/temporal_features.py` (`hour_sin`/`hour_cos` using fractional hour `hour + minute/60`, with lags explicitly documented as omitted) and running the small targeted `Set B` vs `Set B + diurnal` `C5` benchmark (~2–4 min)?
2. **Documentation & Packaging (`M2`, `M5`):** Approve updating `README.md` + `docs/master_checklist.md`, and confirm your **group number (`GroupXX`)** for final `GroupXX_Data_Analysis/` / `GroupXX_Report.pdf` / `GroupXX_Presentation.pptx` naming?
3. **Optional items (`O1–O4`):** Should we include a read-only showcase notebook (`O1`) or skip optional experiments (`O2–O4`)?

---

*Audit completed strictly read-only. Zero existing files were modified, zero datasets or split files were altered, zero models were trained, and Part 2 (`Steps A–E`) has not started.*
