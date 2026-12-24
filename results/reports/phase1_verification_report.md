# Phase 1 Verification Report — Precision Agriculture Mini-Project

**Date:** 2026-12-22  
**Authorized Scope:** Phase 1 ONLY (Initial Data Preparation, Integrity Audit, Leakage Diagnostics, Exploratory Data Analysis)  
**Pipeline Entry Point:** `.venv\Scripts\python.exe -m src.phase1_prepare_data`  
**Test Suite:** `.venv\Scripts\pytest.exe -v`

---

## 1. What Was Implemented

1. **Governance & Documentation Updates**
   - Created `AGENTS.md` enforcing dataset immutability, permanent `row_id`, target-leakage controls, temporal/spatial validity rules, unresolved assignment ambiguities, and the strict Phase 1 stopping gate.
   - Updated `docs/audit_and_implementation_plan.md` (and mirrored artifact) with verified findings and missing-document disclosures.
   - Created and updated `docs/master_checklist.md` tracking P0 through Part 2.
2. **Reproducible Environment & Configuration**
   - Created project virtual environment `.venv` (`Python 3.14.3`) with minimal Phase 1 dependencies frozen in `requirements.txt` (`pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pytest 9.2.0`).
   - Created `pyproject.toml` so `pytest -v` resolves `src` directly.
   - Created `src/config.py` with relative/configurable paths, baseline SHA-256/size checks, fixed seed (`42`), column roles, domain rules, units, missing reference docs, and unresolved ambiguities.
3. **Phase 1 Pipeline (`src/phase1_prepare_data.py`)**
   - Verifies raw CSV existence, byte size (`3,254,959`), line count (`15,001`), and SHA-256 hash (`f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`) **before and after** execution.
   - Assigns permanent sequential integer `row_id` (`0..14999`) matching original row order.
   - Runs missing-value, sentinel-string, whitespace, duplicate, timestamp format/regularity (global vs within-sensor), and physical domain bound checks.
   - Separates direct actuation leakage (`irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`) into an audit-only file (`data/processed/excluded_irrigation_leakage_audit.csv`).
   - Separates spatial/device audit metadata (`sensor_node_id`, `field_zone`, `latitude`, `longitude`, `sensor_status`) into `data/processed/data_metadata.csv`.
   - Retains all 22 raw predictors—including `soil_moisture_pct`, `air_temperature_c`, and `relative_humidity_pct`—unmodified in `data/processed/data_clean.csv` with **zero** imputation, scaling, learned clipping, feature selection, or resampling.
   - Evaluates the deterministic target-generation cascade dynamically (`14,991 / 15,000` exact matches; `9` exceptions, all on 2-decimal rounding boundaries) and logs classical statistical leakage diagnostics (`Cramér's V`, `η²`, correlations with rule inputs).
   - Computes target class distribution, numeric descriptive statistics, Pearson correlation matrix, preliminary spatial/sensor summary, cleaning decision log, machine-readable manifest, and 6 unit-labeled PNG figures.

---

## 2. Files Created

| Category | File | Shape / Size Note |
|---|---|---|
| Governance | `AGENTS.md` | Non-negotiable rules & Phase 1 gate |
| Docs | `docs/audit_and_implementation_plan.md` | Complete audit & plan |
| Docs | `docs/master_checklist.md` | Phase 0–Part 2 compliance tracker |
| Config / Env | `pyproject.toml`, `requirements.txt`, `.venv/` | Reproducible environment |
| Source Code | `src/__init__.py`, `src/config.py`, `src/phase1_prepare_data.py` | Clean modular Phase 1 code |
| Tests | `tests/test_phase1.py` | 14 automated verification checks |
| Processed Data | `data/processed/data_clean.csv` | `15,000 × 25` (zero leakage, zero learned ops) |
| Processed Data | `data/processed/data_metadata.csv` | `15,000 × 7` (spatial/device audit metadata) |
| Audit-Only Data | `data/processed/excluded_irrigation_leakage_audit.csv` | `15,000 × 10` (excluded `irrigation_*` + reasons) |
| Manifest | `data/processed/dataset_manifest.json` | Hashes, schemas, versions, ambiguities |
| Required Table | `results/tables/cleaning_decisions.csv` | `10` documented fixed rules (`CD-01`–`CD-10`) |
| Required Table | `results/tables/Exploratory_Data.csv` | `24` numeric raw variables, full stats |
| Required Table | `results/tables/class_distribution.csv` | `5` target classes summing to `15,000` / `100.00%` |
| Required Table | `results/tables/data_quality_report.csv` | `32` raw columns audited |
| Diagnostic Table | `results/tables/target_rule_boundary_exceptions.csv` | Exact `9` rounding-boundary exceptions |
| Diagnostic Table | `results/tables/leakage_diagnostics.csv` | `30` non-timestamp, non-target variables |
| Diagnostic Table | `results/tables/correlation_matrix_pearson.csv` | `24 × 24` exploratory correlation matrix |
| Diagnostic Table | `results/tables/sensor_spatial_summary_p1.csv` | `35` rows (`30` sensors + `5` zones snapshot) |
| Figure | `results/figures/eda_target_distribution.png` | Target counts & percentages |
| Figure | `results/figures/eda_numeric_histograms.png` | All `24` numeric vars (color-coded by role) |
| Figure | `results/figures/eda_numeric_boxplots.png` | All `24` numeric vars (individual physical scales) |
| Figure | `results/figures/eda_correlation_heatmap.png` | Annotated lower-triangle Pearson heatmap |
| Figure | `results/figures/eda_categorical_distributions.png` | Non-target categorical distributions |
| Figure | `results/figures/eda_leakage_diagnostic.png` | 1:1 actuation leak + `(SM, T, RH)` rule separation |
| Report | `results/reports/phase1_verification_report.md` | This report |

---

## 3. Automated Tests Performed

Command: `.venv\Scripts\pytest.exe -v`  
**Result: `14 passed, 0 failed` in `1.18s` (0 warnings).**

| Test | Verification Focus | Status |
|---|---|---|
| `test_raw_file_unchanged` | File exists, byte size == `3,254,959`, SHA-256 unchanged | PASSED |
| `test_raw_dimensions` | Raw CSV `15,000 × 32`, 0 NaNs, 0 exact duplicates | PASSED |
| `test_required_files_exist_and_nonempty` | All 18 required Phase 1 CSV/JSON/PNG outputs exist & non-empty | PASSED |
| `test_data_clean_schema_and_safeguards` | `15,000 × 25`, unique `row_id`, 0 NaN, `irrigation_*` & metadata absent, raw `T/RH/SM` identical to raw | PASSED |
| `test_data_metadata_alignment` | `15,000 × 7`, exact `row_id` order & column parity with raw | PASSED |
| `test_excluded_irrigation_audit_file` | `15,000 × 10`, raw `irrigation_*` preserved, `dry_stress_exact_match` all `True`, exclusion reasons present | PASSED |
| `test_class_distribution_consistency` | 5 classes, sum == `15,000`, percentage sum == `100.0%` | PASSED |
| `test_exploratory_data_covers_all_numeric_cols` | All 24 numeric vars covered, count == `15,000`, 0 missing | PASSED |
| `test_data_quality_report_consistency` | All 32 raw cols, 0 nulls/sentinels/whitespace/dups/invalid values | PASSED |
| `test_boundary_exceptions_documented` | Exact 9 exceptions, all flagged as 2-decimal rounding boundaries | PASSED |
| `test_leakage_diagnostics_flags` | Exact 30 cols; exact 3 `CRITICAL` actuation leaks & 3 `HIGH` rule inputs flagged | PASSED |
| `test_cleaning_decisions_schema` | Required schema, all rules `fixed` (zero learned rules) | PASSED |
| `test_manifest_completeness_and_integrity` | SHA-256, timestamp summary, target rule audit, missing docs, ambiguities recorded | PASSED |
| `test_no_phase2_or_split_or_model_artifacts_created` | Confirms zero Phase 2/3/4 files created | PASSED |

---

## 4. Independent Manual Verification Results

- **Raw dataset immutability:** Verified before and after pipeline execution (`SHA-256 = f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`, `3,254,959` bytes).
- **Reopened generated CSVs & JSON:** Inspected `class_distribution.csv`, `cleaning_decisions.csv`, `target_rule_boundary_exceptions.csv`, `leakage_diagnostics.csv`, `data_quality_report.csv`, and `dataset_manifest.json`. All counts, percentages, and schema columns reconcile exactly.
- **Boundary exceptions verified:** All `9` exceptions (`row_id`s `264`, `1888`, `1940`, `6123`, `6646`, `7706`, `7823`, `8713`, `9383`) lie exactly on `air_temperature_c == 34.00` (6 rows), `air_temperature_c == 32.00` (2 rows), or `relative_humidity_pct == 85.00` (1 row).
- **Leakage exclusion verified:** `irrigation_status`, `irrigation_amount_l`, and `water_flow_rate_l_min` are **absent** from `data_clean.csv` and preserved unmodified in `excluded_irrigation_leakage_audit.csv`.
- **Visual figure inspection:** All 6 PNG figures inspected visually; titles, axis labels, physical units, colorblind-safe palette, legends, and `CO₂` subscript render cleanly with no clipped labels or font warnings.
- **Clean reproducibility:** Pipeline executed end-to-end with zero manual edits and zero warnings (after fixing Matplotlib 3.11 `orientation="horizontal"` deprecation and `CO₂` mathtext rendering).

---

## 5. Remaining Limitations

- **Synthetic data characteristics:** Heavy hard-clipping at min/max bounds (e.g., `battery_level_pct == 100.0` in `1,266` rows, `nitrogen_mg_kg == 15.0` in `208`), flat monthly means across Jan–Nov 2024 (no annual seasonality), `sensor_status` decoupled from battery/RSSI (`4/49` rows with battery `<25%` labeled `Low_Battery`), and randomized spatial/crop/stage assignments.
- **Near-zero spatial isolation:** Preliminary check confirms `30/30` sensors appear in all `5` zones with `0/30` fixed locations (full formal diagnostics deferred to Phase 2).
- **Within-sensor time irregularity:** Global axis is strictly regular (`30 min`, `0` missing slots), but within-sensor consecutive gaps average `898.35 min` (median `630 min`; only `3.32%` are `30 min`).
- **Deterministic label generation:** Simultaneous `(soil_moisture_pct, air_temperature_c, relative_humidity_pct)` nearly perfectly define `environmental_condition` (`99.94%`), and proxies (`soil_temperature_c`, `evapotranspiration_mm`, `solar_radiation_w_m2`, `light_intensity_lux`, `leaf_wetness_pct`) correlate strongly (`|r| = 0.64–0.96`) with those inputs.
- **No Phase 2+ packages installed yet:** `statsmodels` (needed for Phase 2 ADF/KPSS/Ljung–Box) and `scikit-learn`/`imbalanced-learn` are intentionally deferred from `.venv` to keep Phase 1 dependencies minimal.

---

## 6. Unresolved Assignment Questions (Not Silently Resolved)

1. **StratifiedKFold:** `10 folds × 3 repeats` (Step 6, p. 3) vs `5 folds` (Step 11.1, p. 5).
2. **Dev / Test split ratio:** Unspecified in Step 5 (p. 2).
3. **Prediction horizon / task framing:** Concurrent classification ($X_t \to y_t$) vs future forecasting ($X_{\le t} \to y_{t+h}$).
4. **Spatial GroupKFold policy:** Omit per Step 8 rule 27 vs run as a labeled non-spatial ID-isolation stress test per Step 11.1.
5. **Part 2 deadline inconsistency:** `14 Janvier 2026` vs Part 1 `24 December 2026` (p. 9).
6. **Leftover `"PM2.5"` template references** in Step 11.1/11.2 (target is `environmental_condition`).
7. **Assigned candidate models & preprocessing scope** (likely in missing companion PDF).
8. **Within-sensor vs global lags** (Step 10 vs irregular ~15 h within-sensor spacing).

---

## 7. Deviations from Assignment & Missing Documents

| Item | Reason | Impact / Follow-up |
|---|---|---|
| `instructions/project_requirements.pdf` not present | File was absent from workspace at execution time | Cannot verify any additional requirements outside `Detailled workfolw_Part1_Mini project.pdf` |
| `instructions/All files_CSV.pdf` not present | File was absent from workspace at execution time | CSV schemas validated against `Detailled workfolw_Part1_Mini project.pdf` (p. 1); must be re-validated if `All files_CSV.pdf` is added |
| `Precision Agriculture Monitoring mini_project.pdf` not present | Cited on p. 9 of available PDF but absent | Candidate models / Part 2 details remain unresolved |
| Additional diagnostic outputs added (`excluded_irrigation_leakage_audit.csv`, `target_rule_boundary_exceptions.csv`, `leakage_diagnostics.csv`, `correlation_matrix_pearson.csv`, `sensor_spatial_summary_p1.csv`) | Strengthens scientific auditability without altering any required filename or schema | Strictly additive; all 7 required Phase 1 CSV/JSON files keep exact assignment names |
| `sensor_status` moved to `data_metadata.csv` | Operational/audit device status metadata decoupled from battery/RSSI telemetry | Documented in `cleaning_decisions.csv` (`CD-09`); does not discard any raw environmental variable |

---

**Stopping Gate Confirmed:** Phase 1 is complete and verified. **Phase 2 has NOT been started.** No train/test splits, feature engineering, model training, or hyperparameter tuning have been performed.
