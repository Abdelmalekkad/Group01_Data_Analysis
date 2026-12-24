# Precision Agriculture Mini-Project — Complete Audit & Implementation Plan

> [!IMPORTANT]
> **Status:** **Phases 1 and 2 implemented, independently audited, and audit corrections applied.** Raw dataset untouched (`SHA-256: f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`). **Phase 3 and Phase 4 have NOT started** and await instructor resolution of open questions. See [master_checklist.md](master_checklist.md) and [phase3_readiness_recommendations.md](phase3_readiness_recommendations.md) for current authoritative status.
>
> **Missing Reference Documents (recorded as unavailable at Phase 1 execution):**
> - `instructions/project_requirements.pdf` — NOT present in workspace.
> - `instructions/All files_CSV.pdf` — NOT present in workspace.
> - `Precision Agriculture Monitoring mini_project.pdf` — cited on p. 9 of `Detailled workfolw_Part1_Mini project.pdf`, NOT present in workspace.
> - Schemas and requirements below are grounded strictly in the available file `instructions/Detailled workfolw_Part1_Mini project.pdf` (9 pages) and must be re-verified if `All files_CSV.pdf` or `project_requirements.pdf` are supplied later.

**Source Files Audited**
- Assignment PDF: [Detailled workfolw_Part1_Mini project.pdf](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/instructions/Detailled%20workfolw_Part1_Mini%20project.pdf) (9 pages, 493,372 bytes)
- Raw Dataset: [precision_agriculture_dataset.csv](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/data/raw/precision_agriculture_dataset.csv) (3,254,959 bytes, SHA-256: `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`)
- Governance Rules: [AGENTS.md](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/AGENTS.md)
- Master Checklist: [master_checklist.md](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/docs/master_checklist.md)
- Repository Layout: [README.md](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/README.md)

---

## Goal Description

Execute Part 1 (Phases 1–4) of the Precision Agriculture Mini-Project with strict scientific rigor, full reproducibility, zero data leakage, and traceable compliance with the assignment PDF—followed only later by Part 2 (Steps A–E) once Part 1 is approved and the missing companion PDF is clarified.

```mermaid
flowchart LR
    RAW["Raw CSV (unchanged)<br/>15,000 x 32"] --> P1["Phase 1<br/>Inspection, Audit &<br/>Deterministic Cleaning"]
    P1 --> P2["Phase 2<br/>Temporal, Spatial,<br/>ACF/PACF & Lead-Lag"]
    P1 --> P3["Phase 3<br/>Dev / 24h Gap / Test &<br/>CV Splits (No Leakage)"]
    P2 --> P3
    P3 --> P4["Phase 4<br/>In-Fold Preprocessing,<br/>Features & CV Benchmark"]
    P4 -.-> P2EXT["Part 2 (Later)<br/>Steps A–E: Tuning, Test,<br/>Ablation, Stats, XAI"]
```

---

## Task 1 — Complete Assignment Requirements (PDF Audit)

**Core rule (p. 1):** Follow a reproducible sequence from the original dataset to final evaluation. All groups must use the same cleaned reference dataset. **Every data-dependent operation must be fitted on the training partition/fold only.**

### Phase 1 — Initial Data Preparation (p. 1)
- **Required analyses:**
  1. Load original `precision_agriculture_dataset.csv`; preserve an unchanged copy.
  2. Assign permanent `row_id` to every original observation; preserve across sorting, filtering, and feature engineering.
  3. Inspect schema (row count, column names, dtypes, target, timestamp, metadata).
  4. Audit missing values, duplicated rows, duplicated timestamps, invalid dtypes, and impossible values.
  5. Review target leakage; remove only columns unavailable at prediction time or directly revealing the target.
  6. Descriptive exploration: target distribution, variable summaries, histograms, boxplots, correlations (global summaries must NOT be used to fit transforms or select features).
  7. Investigate temporal structure and spatial metadata; document findings and limitations.
  8. Build shared cleaned dataset using only deterministic, documented cleaning rules.
  9. Save cleaning script, decisions, and dataset manifest.
- **Required outputs:**
  - `data_clean.csv` (`row_id`, `timestamp`, target, retained raw predictors; NO imputation, scaling, learned clipping, feature selection, or resampling)
  - `data_metadata.csv` (`row_id` + `sensor_node_id`, `field_zone`, `latitude`, `longitude`, other audit metadata)
  - `cleaning_decisions.csv` (column/row rule, action, reason, evidence, fixed vs learned)
  - `dataset_manifest.json` (source filename/version, row count, column list, target name, `row_id` definition, timestamp frequency, script version)
  - `Exploratory_Data.csv` (descriptive statistics for numeric variables)
  - `class_distribution.csv` (count and percentage for every target class)
  - `data_quality_report.csv` (missing values, duplicates, dtypes, invalid values, timestamp checks)
- **Required graphs (from Phase 1 item 6 & Section 5):** Exploratory histograms, boxplots, correlation heatmap/matrix, target distribution plots.

### Phase 2 — Temporal and Spatial Analysis (pp. 1–2)
- **Step 1 — Check the time axis:** Parse `timestamp` as datetime, verify chronological order, compute consecutive diffs, verify 30-min interval, report missing intervals/duplicates/irregular gaps, identify sparse periods. **Restriction:** Do NOT invent artificial observations to regularize the series.
  - Outputs: `Exploratory_temporal.csv` (schema A: count, min/max, duplicates, intervals, missing intervals, regularity), `timestamp_checks.png`.
- **Step 2 — Diagnose sensors and spatial groups:** Count distinct `sensor_node_id` and obs/sensor, map `sensor_node_id` vs `field_zone`, check physical location stability (constant vs varying lat/lon per sensor), detect overlapping geographic areas. **Restriction:** Do NOT assume sensor ID, zone label, or rounded coordinates automatically define independent spatial groups.
  - Outputs: `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `spatial_group_decision.md`.
- **Step 3 — Temporal dependencies and cycles:** Plot variables over time; ACF & PACF; ADF, KPSS, Ljung–Box tests with interpretations; hourly/daily profiles & seasonality; target distribution across time (temporal drift). **Restriction:** Do NOT interpret a statistical test as proof that the future behaves like the past.
  - Outputs: `acf_pacf.png`, `seasonality_mesure.png`, `target_drift_mesure.png`, `date_per_hour.png`, `Exploratory_temporal.csv` (schema B: test stats, p-values, selected lags, interpretations). *(Exact PDF spelling `mesure` flagged in Ambiguity #9.)*
- **Step 4 — Variable relationships and lead-lag:** Cross-correlations and the requested `±6`-hour window where scientifically meaningful; separate past-to-present from future-to-present; flag future-directed lags; document lag validity and whether computed per sensor. **Restriction:** Only create predictors genuinely available at prediction time.
  - Outputs: `lead_lag_analysis.csv`, `lead_lag_plot.png`.

### Phase 3 — Build Splits Before Learned Preprocessing (pp. 2–4)
- **Step 5 — Development / Gap / Final Test split:** Chronological order `[DEVELOPMENT] [24-hour GAP] [FINAL TEST]`. CV folds created **only inside development**. Save `row_id` and `timestamp` per partition; keep disjoint; never inspect test labels/distributions for design choices. Note whether one fixed test suits random/temporal/spatial objectives.
  - Outputs: `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`.
- **Step 6 — Stratified K-Fold (class-balanced, random-reference CV):** Development rows only. Step 6 states *"If following the diagram, use 10 folds × 3 repetitions (30 fold evaluations)"*; Step 11.1 states *"5 folds"*. *(See Ambiguity #1.)* Verify disjoint train/val and single validation per row per repeat.
  - Outputs: `splits_stratified.csv`, `splits_stratified.json`, `stratified_class_counts.csv`, `stratified_cv_config.json`.
- **Step 7 — TimeSeriesSplit (chronological expanding-window CV):** Sort dev rows by `timestamp`, 5 folds, gap = 48 rows *if 30-min frequency verified*. Ensure `max(train_ts) < min(val_ts)`, exclude gap from both train and val, inspect class counts without breaking order.
  - Outputs: `splits_temporal.csv`, `splits_temporal.json`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json`.
- **Step 8 — Spatial GroupKFold (unseen-location CV):** Investigate `sensor_node_id` and `field_zone` separately. Ensure disjoint group IDs between train and val. **Restriction (rule 27):** *"If no reliable independent groups exist, do not fabricate them. Submit diagnostics and explain why spatial GroupKFold is not valid for this dataset."*
  - Outputs: `spatial_diagnostics.csv`, `splits_spatial.csv` (if applicable), `splits_spatial.json` (if applicable), `spatial_cv_config.json`, `spatial_group_decision.md`.

### Phase 4 — Preprocessing, Modelling and Final Evaluation (pp. 4–7)
- **Step 9 — In-fold preprocessing (leakage prevention):** Fit imputation, outlier clipping thresholds, scaling, encoding, PCA/feature selection, resampling (SMOTE/ADASYN/undersampling), and class weights strictly on each fold's **training rows** inside a `sklearn.pipeline.Pipeline` or `imblearn.pipeline.Pipeline`. Never resample validation or test sets.
- **Step 10 — Time-series feature engineering:** `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`, `lag_1`, `lag_2` from earlier observations only (within sensor series when multiple sensors exist). Document boundary handling and availability assumptions.
  - Outputs: `temporal_features.py`, `temporal_features.csv` (if materialized), `temporal_feature_manifest.json`.
- **Step 11 — Model & preprocessing CV comparison:**
  - **11.1 Validation strategies (4 listed, p. 5):** (1) StratifiedKFold (5 folds), (2) TimeSeriesSplit (5 folds + gap), (3) GroupKFold by `sensor_node_id` (5 folds), (4) GroupKFold by `field_zone` (5 folds). Report each strategy separately.
  - **11.2 Controlled preprocessing experiments (p. 6):** C1 (basic reference), C2 (imputation: median/mean/KNN), C3 (scaling: none/`StandardScaler`/`RobustScaler`), C4 (outlier handling: keep vs clipping/winsorization — do NOT blindly drop extremes), C5 (feature engineering: temporal, lags, rolling stats — past only). One-factor-at-a-time comparisons (E1–E5) adapted to candidate models; reuse identical fold indices within each strategy.
  - **11.3 Evaluation metrics (pp. 6–7):**
    - Per-fold and aggregated (mean ± std): **Accuracy**, **Macro-F1** *(primary for imbalance)*, **Weighted-F1**, **Balanced Accuracy** *(primary for imbalance)*.
    - Per-class **Precision**, **Recall**, **F1-score**.
    - **Training time** and **inference time**.
    - Confusion matrices and cross-strategy comparison analysis.
  - **11.4 Required outputs (p. 7):** `fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`, `confusion_matrix.png`, `cv_results_comparison.png`.

### Mandatory Leakage Checks (p. 8) & Submission Structure (pp. 8–9)
- 11 mandatory checks: row identity, train/val overlap, dev/test overlap, temporal ordering & gap, spatial group isolation, stratification balance, in-fold scaler/imputer/encoder fit, in-fold feature selection/PCA fit, in-fold outlier threshold fit, train-only resampling, test independence.
- Submission layout (`GroupXX_Data_Analysis/`): `README.md`, `requirements.txt`, `Report/GroupXX_Report.pdf`, `Presentation/GroupXX_Presentation.pptx` (+ PDF), `Source_Code/`, `Data/`, `Results/Figures/`, `Results/Tables/`.
- **Part 2 (pp. 9, "Following the winter break"):** Steps A (hyperparameter tuning), B (train best & evaluate untouched test), C (ablation & robustness), D (statistical significance testing), E (explainability & feature importance). Reference doc `Precision Agriculture Monitoring mini_project.pdf` is missing from `instructions/`.
- **Stated deadlines (p. 9):** Part 1: **24 December 2026**; Final part (A–E): **14 Janvier 2026** *(inconsistent — see Ambiguity #4)*.

---

## Task 2 — Verified Dataset Audit (`precision_agriculture_dataset.csv`)

### Schema, Dimensions, Missingness & Duplicates
- **Dimensions:** `15,000` rows × `32` columns (`15,001` raw lines incl. header; `3,254,959` bytes). No `row_id` column exists in raw data.
- **Missing values:** `0` NaNs across all 32 columns. `0` sentinel strings (`""`, `"na"`, `"n/a"`, `"nan"`, `"null"`, `"none"`, `"?"`, `"-"`, `"unknown"`, `"missing"`, `"inf"`). `0` leading/trailing whitespace hits.
- **Duplicates:** `0` exact duplicate rows, `0` duplicates excluding `timestamp`, `0` duplicate `timestamp`, `0` duplicate `(timestamp, sensor_node_id)`, `0` duplicate `(sensor_node_id, latitude, longitude)`.

| # | Column | Dtype | Nunique | Nulls | Role / Audit Note |
|---:|---|---|---:|---:|---|
| 1 | `timestamp` | `str` (ISO datetime) | 15,000 | 0 | Exact 30-min axis, strictly increasing |
| 2 | `sensor_node_id` | `str` | 30 | 0 | Metadata (`SN_001`–`SN_030`); NOT spatially fixed |
| 3 | `field_zone` | `str` | 5 | 0 | Metadata (`Zone_A`–`Zone_E`); overlaps 100% geographically |
| 4 | `latitude` | `float64` | 14,957 | 0 | 10.800309°–13.199668°N (mean 12.0080°, std 0.6925°) |
| 5 | `longitude` | `float64` | 14,929 | 0 | 78.500086°–80.299811°E (mean 79.4022°, std 0.5220°) |
| 6 | `crop_type` | `str` | 5 | 0 | Cotton, Tomato, Maize, Rice, Wheat (uniform ~19.6–20.6%) |
| 7 | `growth_stage` | `str` | 5 | 0 | Vegetative, Maturity, Fruiting, Flowering, Seedling (~19.7–20.5%) |
| 8 | `air_temperature_c` | `float64` | 1,929 | 0 | 15.00–39.61 °C (**part of target rule!**) |
| 9 | `relative_humidity_pct` | `float64` | 4,780 | 0 | 30.00–98.00 % (**part of target rule!**) |
| 10 | `soil_temperature_c` | `float64` | 2,041 | 0 | 14.00–38.00 °C (*r* = 0.9614 with `air_temperature_c`) |
| 11 | `soil_moisture_pct` | `float64` | 5,471 | 0 | 10.00–95.00 % (**part of target rule!**) |
| 12 | `soil_ph` | `float64` | 396 | 0 | 4.50–8.50 (clipped at both bounds) |
| 13 | `soil_ec_ds_m` | `float64` | 301 | 0 | 0.20–3.41 dS/m (clipped at 0.20) |
| 14 | `nitrogen_mg_kg` | `float64` | 7,452 | 0 | 15.00–150.00 (208 hits at 15.0) |
| 15 | `phosphorus_mg_kg` | `float64` | 5,435 | 0 | 10.00–100.00 (141 hits at 10.0) |
| 16 | `potassium_mg_kg` | `float64` | 7,459 | 0 | 20.00–160.00 (115 hits at 20.0) |
| 17 | `atmospheric_pressure_hpa` | `float64` | 3,147 | 0 | 982.94–1030.00 hPa (34 hits at 1030.0) |
| 18 | `solar_radiation_w_m2` | `float64` | 6,582 | 0 | 0.00–949.23 W/m² (8,126 zeros = hours 0–6 & 18–23) |
| 19 | `light_intensity_lux` | `float64` | 6,821 | 0 | 0.00–100,000.00 lux (*r* = 0.9895 with solar; exact same zeros) |
| 20 | `wind_speed_m_s` | `float64` | 1,044 | 0 | 0.01–15.00 m/s (12 hits at 15.0) |
| 21 | `wind_direction_deg` | `float64` | 12,189 | 0 | 0.01–359.98° (uniform) |
| 22 | `rainfall_mm` | `float64` | 1,236 | 0 | 0.00–39.07 mm (12,808 zeros = 85.4%) |
| 23 | `leaf_wetness_pct` | `float64` | 4,704 | 0 | 0.18–98.45 % (*r* = 0.637 with RH) |
| 24 | `co2_ppm` | `float64` | 9,895 | 0 | 300.00–600.34 ppm (51 hits at 300.0) |
| 25 | `evapotranspiration_mm` | `float64` | 512 | 0 | 0.00–5.37 mm (1 zero at 2024-08-02 23:30; *r* = 0.911 with T) |
| 26 | `irrigation_status` | `str` | 2 | 0 | **CRITICAL LEAKAGE** (`On` ⇔ `Dry_Stress`, 100.00%) |
| 27 | `irrigation_amount_l` | `float64` | 2,807 | 0 | **CRITICAL LEAKAGE** (`> 0` ⇔ `Dry_Stress`, 100.00%) |
| 28 | `water_flow_rate_l_min` | `float64` | 1,217 | 0 | **CRITICAL LEAKAGE** (`> 0` ⇔ `Dry_Stress`, 100.00%) |
| 29 | `battery_level_pct` | `float64` | 5,376 | 0 | 10.00–100.00 % (1,266 hits at 100.0; unrelated to `sensor_status`) |
| 30 | `signal_strength_dbm` | `float64` | 4,737 | 0 | -100.00 to -30.00 dBm (valid dBm range; unrelated to `sensor_status`) |
| 31 | `sensor_status` | `str` | 3 | 0 | Active 87.95%, Low_Battery 7.14%, Weak_Signal 4.91% |
| 32 | `environmental_condition` | `str` | 5 | 0 | **TARGET VARIABLE** |

*(Pandas 3.0.1 reports string columns with `str` dtype rather than `object`.)*

### Target Variable & Class Distribution (`environmental_condition`)
| Class | Count | Percentage | Notes |
|---|---:|---:|---|
| `Optimal` | 6,383 | 42.553% | Majority class |
| `Dry_Stress` | 3,557 | 23.713% | Exact 1:1 with `irrigation_status == "On"` |
| `Adverse` | 3,361 | 22.407% | Residual class outside Optimal & stress rules |
| `High_Humidity` | 1,094 | 7.293% | Minority class; all have `solar_radiation_w_m2 == 0` |
| `Heat_Stress` | 605 | 4.033% | Smallest class (imbalance ratio **10.55:1** vs Optimal) |

*(Class proportions are remarkably stable across months Jan–Nov 2024: Optimal 40.05–44.17%, Dry_Stress 21.46–25.81%, Adverse 20.00–23.72%, High_Humidity 6.68–7.78%, Heat_Stress 3.23–4.72%.)*

### Timestamp Format & Interval Analysis
- Format: `YYYY-MM-DD HH:MM:SS` (`15,000/15,000` valid regex matches, `0` parse failures).
- Range: `2024-01-01 00:00:00` → `2024-11-08 11:30:00` (`312 days 11:30:00`).
- **Global axis:** Strictly monotonically increasing. **14,999 / 14,999 consecutive differences are EXACTLY `00:30:00`.** Minutes are strictly `[0, 30]`, seconds strictly `[0]`. Expected 30-min slots: `15,000`; observed: `15,000`; missing slots: **`0`**.
- **Within-sensor axis (CRITICAL):** Consecutive diffs within the same `sensor_node_id` have mean `898.35 min` (~15 h), median `630 min` (10.5 h), IQR `270–1,230 min`, max `8,040 min` (5.6 days). Only **`497 / 14,970` (3.32%)** are 30-minute intervals!
- **Global vs within-sensor autocorrelation:**
  - Global lag-1: `evapotranspiration_mm +0.9357`, `solar_radiation_w_m2 +0.9213`, `air_temperature_c +0.8372`, `relative_humidity_pct +0.6824`, `soil_moisture_pct -0.0054`, `nitrogen_mg_kg +0.0048`, `battery_level_pct -0.0035`.
  - Global lag-48 (24 h): `ET +0.9543`, `solar +0.9467`, `T +0.8478`, `RH +0.6935` (driven by a clean diurnal curve).
  - Within-sensor lag-1 (mean across 30 sensors): `T +0.0419`, `RH +0.0360`, `solar +0.0321`, `SM -0.0032`, `N -0.0038`, `battery -0.0041` (virtually IID).
  - Target persistence: global lag-1 exact match `35.75%`, lag-48 `35.39%`, vs random chance $\sum p_i^2 = 29.45\%$ (modest persistence from diurnal cycle).

### Spatial & Sensor Identifier Diagnostics
- **30 sensors** (`SN_001`–`SN_030`): 453–553 obs each (mean 500.0, std 25.2).
- **5 zones** (`Zone_A`–`Zone_E`): 2,924–3,055 obs each.
- **Sensor × Zone mapping:** **30/30 sensors appear in ALL 5 zones** (~79–116 obs per cell). **5/5 zones contain ALL 30 sensors.**
- **Coordinate stability:** **`0 / 30` sensors have constant coordinates.** Every sensor scatters across the full ~265 × 195 km box (lat `10.80–13.20°N`, std `0.674–0.720°`; lon `78.50–80.30°E`, std `0.499–0.539°`). All `15,000` rows have unique `(latitude, longitude)` pairs (`12,683` unique even after rounding to 2 decimals ≈ 1.1 km).
- **Zone overlap:** **`10 / 10` zone pairs have completely overlapping bounding boxes.**
- **Crop / growth stage:** Even within a single sensor (`SN_001`) in every single month (1–11), all 5 `growth_stage` values appear, and `SN_001` records all 5 `crop_type` values.
- **Conclusion:** Spatial metadata (`sensor_node_id`, `field_zone`, `latitude`, `longitude`) are **synthetically randomized labels with no physical spatial structure**.

### Suspicious Values & Synthetic Data Signatures
- **Physically valid bounds:** No impossible percentages (`<0` or `>100`), no invalid `wind_direction_deg` or `soil_ph`, no negative rainfall/wind/ET/NPK/CO₂. `signal_strength_dbm` is all negative (`-100` to `-30` dBm, normal for RF RSSI). `solar_radiation_w_m2` and `light_intensity_lux` are strictly `0` at hours `0–6` & `18–23` and strictly positive at `7–17`.
- **Synthetic boundary clipping:** Many columns pile up at exact hard min/max caps: `battery_level_pct == 100.0` (`1,266` rows), `nitrogen_mg_kg == 15.0` (`208`), `phosphorus_mg_kg == 10.0` (`141`), `soil_moisture_pct == 10.0` (`131`), `potassium_mg_kg == 20.0` (`115`), `soil_ec_ds_m == 0.2` (`56`), `light_intensity_lux == 100,000.0` (`52`), `co2_ppm == 300.0` (`51`), `soil_temperature_c == 14.0` (`47`), `soil_ph == 8.5` (`44`) / `4.5` (`39`), `relative_humidity_pct == 98.0` (`34`), `atmospheric_pressure_hpa == 1030.0` (`34`).
- **`sensor_status` inconsistency:** Completely decoupled from telemetry — `Low_Battery` has mean battery `74.52%` (min `10%`, max `100%`) vs `Active` mean `74.33%`; only `4 / 49` rows with `battery < 25%` are labeled `Low_Battery`. `Weak_Signal` has mean RSSI `-64.86 dBm` vs `Active` `-65.04 dBm`; only `16 / 287` rows with `RSSI < -90 dBm` are labeled `Weak_Signal`.
- **Zero annual seasonality:** Monthly means are flat from Jan to Nov 2024 (`T`: 26.95–27.09 °C; `RH`: 67.66–68.33%; `SM`: 45.21–46.57%).
- **Multicollinearity:** `solar_radiation_w_m2` ↔ `light_intensity_lux` (*r* = 0.9895), `air_temperature_c` ↔ `soil_temperature_c` (*r* = 0.9614), `air_temperature_c` ↔ `evapotranspiration_mm` (*r* = 0.911), `relative_humidity_pct` ↔ `evapotranspiration_mm` (*r* = -0.827), `air_temperature_c` ↔ `relative_humidity_pct` (*r* = -0.766).

### Critical Target Leakage Audit
> [!CAUTION]
> **Two distinct leakage layers exist in this dataset:**
> 1. **Actuation/response leakage (MUST remove from concurrent predictors):**
>    - `irrigation_status == "On"` ⇔ `irrigation_amount_l > 0` ⇔ `water_flow_rate_l_min > 0` ⇔ `environmental_condition == "Dry_Stress"` with **`15,000 / 15,000` (100.00%) exact match**. Keeping them leaks the `Dry_Stress` class directly from the irrigation actuator.
> 2. **Deterministic label-generation formula (MUST document & confirm task framing with instructor):**
>    - **`14,991 / 15,000` rows** match the following exact threshold cascade verbatim, and **all `9` remaining rows sit on exact 2-decimal rounding boundaries** (`34.00`, `32.00`, `85.00`, `70.00`):
>      1. `soil_moisture_pct < 35` → `Dry_Stress` (`3,557` rows)
>      2. else `air_temperature_c > 34` → `Heat_Stress` (`605` rows)
>      3. else `relative_humidity_pct > 85` → `High_Humidity` (`1,094` rows)
>      4. else `20 < air_temperature_c < 32` AND `45 < relative_humidity_pct < 80` AND `35 < soil_moisture_pct < 70` → `Optimal` (`6,383` rows)
>      5. else → `Adverse` (`3,361` rows)
>    - Consequences: For **concurrent classification ($X_t \to y_t$)**, any model given `(T, RH, SM)` is merely rediscovering a noiseless step function (approaching ~99.9% F1). For **proxy sensitivity / ablation**, `soil_temperature_c` (*r*=0.961 with T), `evapotranspiration_mm` (*r*=0.911 with T, -0.827 with RH), `solar_radiation_w_m2`, `light_intensity_lux`, and `leaf_wetness_pct` indirectly encode T and RH, whereas all soil NPK/pH/EC, wind, pressure, CO₂, battery, RSSI, crop, growth stage, and zone features have near-zero predictive power for $y_t$.

---

## Task 3 — Ambiguities & Discrepancies Registry

| # | Category | Evidence in PDF / Dataset | Impact | Recommended Action (Needs Approval) |
|---:|---|---|---|---|
| **1** | **StratifiedKFold folds & repeats** *(user-flagged)* | Step 6 (p. 3): *"use 10 folds × 3 repetitions (30 fold evaluations)"*. Step 11.1 (p. 5): *"Use StratifiedKFold with 5 folds."* | Changes fold count (30 vs 5), train size (90% vs 80%), JSON/CSV size, and runtime. | Confirm with instructor. If proceeding before reply, propose **one canonical config** (`10×3` for Phase 3 artifact compliance OR `5-fold` for Step 11.1) — do NOT silently pick one. |
| **2** | **24-hour gap = 48 rows** *(user-flagged)* | Step 5 (p. 2) & Step 7 (p. 3): conditional *"only when the sampling interval is consistently 30 minutes."* | **Verified globally** (14,999/14,999 diffs = 30 min, 0 missing slots). **FALSE within sensor** (median 630 min; only 3.32% are 30 min). | Use `gap = 48` **only on the globally time-ordered axis**. For Step 10 lags, explicitly decide between global time lags vs within-sensor lags (with huge irregular gaps). |
| **3** | **Spatial GroupKFold validity** *(user-flagged)* | Step 8 rule 27 (p. 4): *"If no reliable independent groups exist, do not fabricate them."* vs Step 11.1 (p. 5): lists GroupKFold by `sensor_node_id` & `field_zone` as required #3 and #4. | Data prove 30/30 sensors visit all 5 zones and scatter across the full 265×195 km box (0/30 fixed locations; 10/10 overlapping bboxes). | **Do NOT claim spatial generalization.** Document full rejection in `spatial_group_decision.md`. Clarify whether to omit `splits_spatial.*` per Step 8 #27 OR also run GroupKFold labeled strictly as a *"non-spatial ID-isolation stress test"*. |
| **4** | **Deadline inconsistency** *(user-flagged)* | Page 9: Part 1 deadline = **`24 December 2026`**; Final part (Steps A–E, *"Following the winter break"*) = **`14 Janvier 2026`** (mixed French `"Janvier"`). | Chronologically impossible (11 months earlier than Part 1). Clearly a typo for **`14 January 2027`**. | Flag immediately to instructor for written confirmation. |
| **5** | **"PM2.5" template leftover** | Step 11.1 (p. 5) & Step 11.2 (p. 6) say *"classify future PM2.5 observations"* and *"extreme PM2.5 values"*. | Dataset has NO PM2.5 column; target is 5-class `environmental_condition`. | Treat as a template artifact; confirm with instructor that target is `environmental_condition`. |
| **6** | **Missing companion PDF** | Page 9 cites `Precision Agriculture Monitoring mini_project.pdf` — NOT present in `instructions/`. | Likely specifies assigned **candidate model families**, team-specific requirements, exact **target horizon** ($y_t$ vs $y_{t+h}$), and final test split ratio. | Obtain this PDF before starting Phase 4 modelling (and before Part 2 Steps A–E). |
| **7** | **Target task framing & deterministic columns** | PDF does not explicitly specify concurrent classification ($X_t \to y_t$) vs future forecasting ($X_{\le t} \to y_{t+h}$), nor policy on `(T, RH, SM)` and `irrigation_*`. | Dropping `irrigation_*` is clearly justified (100% post-condition actuator leak). Dropping `(T, RH, SM)` would completely alter the scientific question. | Drop `irrigation_*` from predictive features in `data_clean.csv` (preserve in `data_metadata.csv` for audit? — confirm!). Keep `(T, RH, SM)` unless instructor assigns a forecast or proxy-only variant, and report the deterministic rule transparently. |
| **8** | **Dev/Test split ratio unspecified** | Step 5 (p. 2) prescribes `[DEV][24h GAP][TEST]` without giving a split ratio or cutoff date. | Determines exact row counts and class representation in final test. | Propose chronological **80% dev / 48-row (24 h) gap / 20% test** (or confirm instructor preference). Verify test class counts without tuning on them. |
| **9** | **Overloaded/typoed output filenames & folder mismatch** | `Exploratory_temporal.csv` has two different schemas (Step 1 vs Step 3). `spatial_diagnostics.csv` & `spatial_group_decision.md` appear in both Step 2 & Step 8. PDF spells `seasonality_mesure.png` and `target_drift_mesure.png`. Repo `README.md` uses `src/`, `results/` while PDF Section 5 uses `Source_Code/`, `Results/`, `Data/`. | Risk of overwriting files or failing automated grading checks. | Keep single canonical repo structure (`src/`, `data/processed/`, `results/...`) plus a submission-packaging script. Consolidate `Exploratory_temporal.csv` with both summary + test sections OR save distinct `temporal_axis_summary.csv` + `temporal_tests.csv` + combined `Exploratory_temporal.csv`. Confirm whether to keep exact `"mesure"` spelling. |
| **10** | **C2 Imputation / C4 Outlier applicability** | Dataset has `0` missing values. `rainfall_mm` has `12,808` zeros (so all 2,192 rainy rows appear as IQR outliers!). | C2 (median/mean/KNN) is a no-op on zero-null data; naive IQR clipping destroys rainfall. | Document C2 as *"verified no-op (0 nulls)"* without injecting fake NaNs (unless instructed). Design C4 carefully (e.g., training-fold quantile winsorization on continuous skewed vars while preserving genuine extremes like rainfall/heat stress). |
| **11** | **Environment & package gaps** | Local Python is `3.14.3` with `pandas 3.0.1`, `numpy 2.4.2`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `jupyter 1.1.1`. **Missing:** `statsmodels`, `imbalanced-learn`, `pytest`, `xgboost`, `lightgbm`, `shap`, `openpyxl`. | Phase 2 requires `statsmodels` (ADF, KPSS, Ljung–Box, ACF/PACF); tests require `pytest`; optional resampling requires `imblearn`. | Install `statsmodels` and `pytest` (and `imbalanced-learn` if resampling experiments are selected) into a project venv or document pinned versions. Note pandas 3.0 `str` dtype compatibility. |
| **12** | **Step 10 lag definition vs random sensors** | Step 10 (p. 4): *"Compute lags within the correct sensor/site series when multiple sensors exist."* | Because sensors are randomly sampled ~15 h apart, within-sensor lag-1 is meaningless physically (`r ≈ 0.04`), whereas global lag-1 is exactly 30 min (`r ≈ 0.84–0.94`). | Decide explicitly with instructor: global 30-min lags vs sensor-grouped lags (or document comparison transparently in `temporal_feature_manifest.json`). |

---

## Task 4 — Master Compliance Checklist

| Requirement | Phase | Expected Output | Implementation Status | Verification Method |
|---|---|---|---|---|
| Preserve untouched raw dataset + hash | P1 | `data/raw/precision_agriculture_dataset.csv` + manifest hash | **Done** | Recompute SHA-256 == `f7129d10...` (`pytest` passed) |
| Permanent unique `row_id` (0..14999) | P1 | `data_clean.csv`, `data_metadata.csv` | **Done** | Tested uniqueness, completeness, alignment across joins |
| Schema, missing, duplicate, domain audit | P1 | `data_quality_report.csv`, `Exploratory_Data.csv`, `class_distribution.csv` | **Done** | Value-level unit tests match raw CSV (15,000 × 32) |
| Leakage review & deterministic cleaning | P1 | `data_clean.csv`, `data_metadata.csv`, `cleaning_decisions.csv`, `dataset_manifest.json`, `excluded_irrigation_leakage_audit.csv` | **Done** | Zero learned ops, zero NaNs, `irrigation_*` excluded; 6/9 boundary rules logged |
| Global descriptive plots (no fitting) | P1 | `results/figures/eda_*.png` (6 figures) | **Done** | Visual check + non-empty PNG verification |
| Time axis & 30-min regularity check | P2.1 | `Exploratory_temporal.csv`, `temporal_axis_summary.csv`, `timestamp_checks.png` | **Done** | Verified 14,999 diffs == 30 min, 0 missing slots |
| Sensor & spatial group diagnostics | P2.2 | `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `spatial_group_decision.md` | **Done** | Verified 30×5 crosstab sum == 15,000; Kruskal–Wallis + ANOVA + relative links |
| ACF/PACF, ADF, KPSS, Ljung–Box, cycles, drift | P2.3 | `acf_pacf.png`, `seasonality_mesure.png`, `target_drift_mesure.png`, `date_per_hour.png`, `Exploratory_temporal.csv`, `temporal_tests_summary.csv`, `cyclostationary_residuals.csv` | **Done** | Numerical recomputation tests + cyclostationary residual check |
| Lead-lag ±6 h analysis (flag future lags) | P2.4 | `lead_lag_analysis.csv`, `lead_lag_plot.png`, `within_sensor_lead_lag_summary.csv` | **Done** | Value-level tests + toy impulse proof for `shift(-k)` |
| Chronological dev / 24h gap / test split | P3.5 | `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json` | Pending Approval (ratio Q8) | Assert disjoint sets, union == 15,000, gap == 48 rows, strict time order |
| Stratified K-Fold (dev only) | P3.6 | `splits_stratified.{csv,json}`, `stratified_class_counts.csv`, `stratified_cv_config.json` | Pending Approval (10×3 vs 5) | Assert dev-only, disjoint train/val, each dev row validated once/repeat |
| TimeSeriesSplit (dev only, 5 folds, gap=48) | P3.7 | `splits_temporal.{csv,json}`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json` | Pending Approval (Q2) | Assert `max(train_ts) < min(gap_ts) <= max(gap_ts) < min(val_ts)`, gap excluded |
| Spatial GroupKFold decision & artifacts | P3.8 | `spatial_diagnostics.csv`, `spatial_group_decision.md`, `spatial_cv_config.json` (+ `splits_spatial.*` if requested) | Pending Approval (Q3) | Assert decision matches diagnostics; if run, zero group overlap |
| In-fold preprocessing pipelines (no leakage) | P4.9 | `src/preprocessing.py` | Not Started | Automated leakage tests verifying fit strictly on train indices |
| Causal temporal features (`hour_sin/cos`, `lag_1`, `lag_2`) | P4.10 | `src/temporal_features.py`, `temporal_features.csv`, `temporal_feature_manifest.json` | Pending Approval (Q12) | Shift-direction test verifying zero future row dependency |
| Multi-strategy, multi-config CV benchmark | P4.11 | `fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`, `confusion_matrix.png`, `cv_results_comparison.png` | Pending Approval (models Q6) | Check per-fold metrics, mean/std, timings, identical folds across configs |
| 11 mandatory leakage checks automated | All | `tests/test_leakage_and_integrity.py` | Not Started (needs `pytest`) | `pytest` passes 100% |
| Reproducible submission package & docs | End | `README.md`, `requirements.txt`, report/slides inputs, packager script | Not Started | Clean dry-run reproduction + file inventory check |

---

## Open Questions (User / Instructor Review Required)

> [!WARNING]
> **Please clarify these before we write any implementation code:**
> 1. **StratifiedKFold configuration:** Follow Step 6 (`10 folds × 3 repeats = 30 folds`) or Step 11.1 (`5 folds`)? *(Or produce Step 6's `10×3` file for Phase 3 AND evaluate `5-fold` in Phase 4 Step 11.1 — or pick one canonical setting?)*
> 2. **Spatial GroupKFold:** Given verified proof that `sensor_node_id` and `field_zone` have zero spatial isolation, should we **skip generating `splits_spatial.*`** per Step 8 rule 27, OR generate them strictly labeled as *"non-spatial ID-isolation stress test"* so Step 11.1's 4-strategy comparison table has entries?
> 3. **Missing companion PDF & assigned models:** Do you have `Precision Agriculture Monitoring mini_project.pdf`, and which candidate classification models are assigned to your group (e.g., Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting/GradientBoosting, SVM, KNN, MLP)?
> 4. **Target framing & feature set:** Is the task **concurrent classification ($X_t \to y_t$)** (dropping `irrigation_*` leakage, retaining `air_temperature_c`, `relative_humidity_pct`, `soil_moisture_pct`), OR **future forecasting ($X_{\le t} \to y_{t+h}$)**, OR a **proxy-feature study** excluding the 3 rule variables? Also, should `irrigation_*` be saved inside `data_metadata.csv` for auditability?
> 5. **Chronological test split ratio:** Approve default **80% dev / 48-row (24 h) gap / 20% final test**, or specify a different cutoff?
> 6. **Step 10 lags & Step 2/3 filename spelling:** Confirm global 30-min lags vs sensor-grouped lags (given ~15 h random within-sensor gaps), and whether to match exact PDF spellings (`seasonality_mesure.png`, `target_drift_mesure.png`).
> 7. **Part 1 / Part 2 deadlines:** Flag **`14 Janvier 2026`** vs **`24 December 2026`** with the instructor (presumably `14 January 2027`).
> 8. **Package installation:** Approve installing `statsmodels`, `pytest`, and (optionally) `imbalanced-learn` in a local project environment or global Python 3.14.

---

## Task 5 — Proposed Implementation Plan

### Dependencies & Environment
- Runtime verified: Python `3.14.3`.
- Already installed: `pandas 3.0.1`, `numpy 2.4.2`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `jupyter 1.1.1`, `pypdf 6.21.2`, `python-docx 1.2.0`, `python-pptx 1.0.2`.
- Needed to install (after approval): `statsmodels` (ADF, KPSS, Ljung–Box, ACF/PACF), `pytest` (automated integrity & leakage tests), and optionally `imbalanced-learn` (only if SMOTE/undersampling is evaluated). Recommend creating a `.venv` inside the project and freezing `requirements.txt`.

### Proposed File Architecture & Execution Order

#### Phase 0 — Project Configuration & Environment
- `requirements.txt` — pinned dependencies & Python version note.
- `src/config.py` — centralized constants: paths, `RANDOM_SEED = 42`, target name, leakage columns, resolved CV configs (from Open Questions above), gap size (`48`), figure DPI.

#### Phase 1 — Audit & Deterministic Cleaning (`src/phase1_prepare_data.py`)
- Reads `data/raw/precision_agriculture_dataset.csv` read-only; verifies SHA-256.
- Assigns permanent `row_id` (`0..14999`).
- Generates:
  - `data/processed/data_clean.csv`
  - `data/processed/data_metadata.csv`
  - `results/tables/cleaning_decisions.csv`
  - `data/processed/dataset_manifest.json`
  - `results/tables/Exploratory_Data.csv`
  - `results/tables/class_distribution.csv`
  - `results/tables/data_quality_report.csv`
  - `results/figures/eda_*.png` (target distribution, numeric histograms, boxplots, correlation heatmap)

#### Phase 2 — Temporal & Spatial Analysis (`src/phase2_temporal_spatial.py`)
- Consumes `data_clean.csv` + `data_metadata.csv`.
- Runs time-axis checks, sensor/zone/coordinate diagnostics, ACF/PACF, ADF, KPSS, Ljung–Box, diurnal/hourly profiles, monthly target drift, and `±6 h` (±12 steps at 30 min) cross-correlation lead-lag analysis (explicitly separating past vs future lags and comparing global vs within-sensor).
- Generates:
  - `results/tables/Exploratory_temporal.csv` (+ clearly documented sub-tables if separating axis stats vs stationarity tests)
  - `results/tables/spatial_diagnostics.csv`
  - `results/tables/sensor_zone_cross_tab.csv`
  - `docs/spatial_group_decision.md`
  - `results/tables/lead_lag_analysis.csv`
  - `results/figures/timestamp_checks.png`
  - `results/figures/acf_pacf.png`
  - `results/figures/seasonality_mesure.png`
  - `results/figures/target_drift_mesure.png`
  - `results/figures/date_per_hour.png`
  - `results/figures/lead_lag_plot.png`
  - `results/figures/spatial_overlap_map.png` (supporting diagnostic figure)

#### Phase 3 — Leak-Free Split Generation (`src/phase3_build_splits.py`)
- Consumes `data_clean.csv` + `data_metadata.csv` + resolved CV decisions.
- Builds chronological `[DEV][48-row GAP][TEST]`, Stratified K-Fold (dev only), TimeSeriesSplit (dev only, 5 folds, gap=48), and conditional Spatial GroupKFold (only per approved policy).
- Generates:
  - `data/processed/dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`
  - `data/processed/splits_stratified.{csv,json}`, `results/tables/stratified_class_counts.csv`, `data/processed/stratified_cv_config.json`
  - `data/processed/splits_temporal.{csv,json}`, `results/tables/temporal_fold_summary.csv`, `results/tables/temporal_class_counts.csv`, `data/processed/temporal_cv_config.json`
  - `data/processed/spatial_cv_config.json` (+ `splits_spatial.{csv,json}` only if approved)

#### Phase 4 — Preprocessing, Feature Engineering & CV Benchmark
- `src/temporal_features.py` — reproducible causal feature builder (`hour_sin`, `hour_cos`, `lag_1`, `lag_2`, optional past-only rolling stats) + `data/processed/temporal_features.csv` & `data/processed/temporal_feature_manifest.json`.
- `src/preprocessing.py` — leak-free `sklearn.pipeline.Pipeline` builders implementing C1–C5 (no leakage; optional train-only resampling).
- `src/phase4_run_cv.py` — runs predefined candidate models × justified controlled experiments (E1–E5, one-factor-at-a-time) on identical saved fold indices; logs accuracy, macro-F1, weighted-F1, balanced accuracy, per-class P/R/F1, train/inference time, and out-of-fold predictions.
  - Generates: `results/tables/fold_metrics.csv`, `results/tables/fold_predictions.csv`, `results/tables/compare_cv_results.csv`, `results/figures/confusion_matrix.png`, `results/figures/cv_results_comparison.png`, `data/processed/experiment_config.json`.

#### Notebooks (Exploration & Reporting Wrappers)
- `notebooks/01_data_audit_and_eda.ipynb` — calls Phase 1 modules, renders tables/plots with narrative.
- `notebooks/02_temporal_spatial_analysis.ipynb` — calls Phase 2 modules, documents statistical interpretations.
- `notebooks/03_splits_and_cv_benchmark.ipynb` — calls Phases 3–4 modules, interprets CV differences and leakage checks.

#### Submission Packager (Final Step Only)
- `src/package_submission.py` — exports a verified copy matching PDF Section 5 (`GroupXX_Data_Analysis/`) without disturbing the repo structure.

---

## Verification Plan

### Automated Tests (`tests/test_leakage_and_integrity.py`, run with `pytest -v`)
1. Raw file immutability (SHA-256 matches baseline).
2. `row_id` uniqueness, completeness (`0..14999`), and exact alignment between `data_clean.csv` and `data_metadata.csv`.
3. `irrigation_status`, `irrigation_amount_l`, and `water_flow_rate_l_min` absent from predictive feature matrix.
4. Dev / gap / test partitions are pairwise disjoint, union == 15,000, gap == 48 rows, strict chronological monotonicity.
5. Stratified folds: dev-only, zero train/val overlap, each dev row validated exactly once per repeat, class proportions within tolerance.
6. Temporal folds: dev-only, strict `max(train_ts) < min(val_ts)`, gap strictly excluded from both train and val, exact gap size = 48.
7. Spatial diagnostics match 30×5 crosstab and zero-isolation proof; if GroupKFold is generated, zero group overlap per fold.
8. Causal temporal features: perturbing future rows `t+1..N` produces bit-identical features for rows `0..t`.
9. In-fold preprocessing check: scaler/imputer/outlier-clipper/encoder fitted statistics match training-fold statistics exactly, never validation/test.
10. Output contract check: every required CSV/JSON/PNG exists, is non-empty, and contains required columns/keys.
11. Final-test isolation check: verify test `row_id`s never appear in any CV split or Phase 4 output.

### Manual Verification
- Visually inspect all generated PNGs (axis labels, legends, class names, readability, exact filenames).
- Review `cleaning_decisions.csv`, `spatial_group_decision.md`, and `temporal_feature_manifest.json` for clear scientific reasoning and absence of unsupported claims.
- Verify Part 1 results against the instructor's clarification of Open Questions 1–7 before launching Part 2 (Steps A–E).
