# Phase 2 Verification Report — Precision Agriculture Mini-Project

**Date:** 2026-12-23  
**Authorized Scope:** Phase 2 ONLY (Temporal Axis, Spatial/Sensor Diagnostics, Temporal Dependencies/Seasonality/Drift, ±6-Hour Lead-Lag Analysis)  
**Pipeline Entry Point:** `.venv\Scripts\python.exe -m src.phase2_temporal_spatial`  
**Test Suite:** `.venv\Scripts\pytest.exe -v`

---

## 1. Work Completed

1. **Mandatory Pre-Flight Audit**
   - Inspected actual workspace structure, `AGENTS.md`, `docs/master_checklist.md`, `results/reports/phase1_verification_report.md`, and Phase 1 deliverables.
   - Re-ran Phase 1 pytest suite (`14 passed`) before starting Phase 2.
   - Installed `statsmodels 0.15.0` (only new Phase 2 dependency) into `.venv` and updated `requirements.txt`.
2. **Step 1 — Time-Axis Verification**
   - Verified strict chronological order, exact 30-minute global sampling (`14,999 / 14,999` consecutive diffs = `30.0 min`, `0` missing slots, `0` duplicate timestamps, NO artificial observations inserted).
   - Documented partial final month (`2024-11`, `n = 360`, covering Nov 1–8 11:30).
   - Quantified per-sensor irregular sampling across all 30 sensors (`median = 630.0 min`, `mean = 898.35 min`, `max = 8,040.0 min`; only `3.32%` are exact 30-min diffs).
3. **Step 2 — Spatial and Sensor Diagnostics**
   - Built exact `30 × 5` sensor-by-zone crosstab and evaluated physical location stability, bounding-box overlaps, rounded-coordinate uniqueness, and `sensor_status` consistency against `battery_level_pct` and `signal_strength_dbm`.
   - Documented evidence-based conclusion in `docs/spatial_group_decision.md` distinguishing **non-spatial sensor ID isolation** from **genuine geographical spatial validation**.
4. **Step 3 — Temporal Dependencies, Stationarity, Seasonality & Target Drift**
   - Executed global ACF/PACF (lags `0..96` = 48 h), ADF, KPSS, and Ljung–Box tests (`lags = 12, 48, 96`) across all **20 retained numeric predictors** (no cherry-picking; no `irrigation_*` leakage inputs).
   - Computed within-sensor lag-1 autocorrelations with explicit irregular-sampling caveat.
   - Tested monthly target drift (all 11 months + Jan–Oct complete-months sensitivity check), hourly diurnal target shift, and global lag-1 / lag-48 target persistence vs random chance.
5. **Step 4 — ±6-Hour Lead-Lag Analysis**
   - Verified `±6 hours = ±12 global 30-min rows` (`k = -12..+12`) using explicit sign convention `corr(X_{t+k}, Y_t)`.
   - Evaluated **13 scientifically motivated pairs × 25 lags = 325 rows** (including 3 target-indicator pairs and 1 independent control pair).
   - Separated **past-to-present (`k < 0`)**, **contemporaneous (`k = 0`)**, and **future-to-present (`k > 0`, flagged as look-ahead leakage)** relationships, with exact sample sizes (`15,000 - |k|`) and prediction-time availability notes.

---

## 2. Files Created or Modified

| Action | Path | Details |
|---|---|---|
| Modified | `AGENTS.md` | Updated active phase gate to Phase 2 ONLY |
| Modified | `requirements.txt` | Added `statsmodels==0.15.0` and its dependencies |
| Modified | `docs/master_checklist.md` | Marked P2-1 through P2-4 done; Phase 3+ blocked |
| Created | `src/phase2_temporal_spatial.py` | Modular Phase 2 diagnostic pipeline (zero splits/models) |
| Created | `tests/test_phase2.py` | 10 automated Phase 2 verification tests |
| Created | `results/tables/Exploratory_temporal.csv` | `266` rows (time-axis summary + global/within-sensor AC + ADF + KPSS + Ljung–Box + drift) |
| Created | `results/tables/per_sensor_intervals.csv` | `30` rows (interval quantiles & gaps per sensor) |
| Created | `results/tables/spatial_diagnostics.csv` | `35` rows (`30` sensors + `5` zones, overlaps, validity flags) |
| Created | `results/tables/sensor_zone_cross_tab.csv` | `30 × 5` crosstab with row totals & nonzero zone counts |
| Created | `results/tables/monthly_target_drift.csv` | `11` months class proportions + counts |
| Created | `results/tables/lead_lag_analysis.csv` | `325` rows (`13` pairs × `25` lags, leakage flags, sample sizes) |
| Created | `results/tables/lead_lag_peak_summary.csv` | `13` rows (overall peak & best past-only peak per pair) |
| Created | `docs/spatial_group_decision.md` | Evidence-based spatial validation rejection & conflict note |
| Created | `results/figures/timestamp_checks.png` | 4-panel time-axis regularity & irregularity diagnostic |
| Created | `results/figures/spatial_overlap_map.png` | 4-panel zone/sensor overlap, heatmap & status decoupling |
| Created | `results/figures/acf_pacf.png` | Exact required filename (lags `0..96`, 6 core variables) |
| Created | `results/figures/seasonality_mesure.png` | Exact required PDF spelling (hourly vs monthly profiles) |
| Created | `results/figures/target_drift_mesure.png` | Exact required PDF spelling (monthly vs hourly target mix) |
| Created | `results/figures/date_per_hour.png` | Exact required filename (hour/day coverage & profiles) |
| Created | `results/figures/lead_lag_plot.png` | Exact required filename (13-panel ±6 h curves, causal vs leakage) |
| Created | `results/reports/phase2_verification_report.md` | This report |

*Phase 1 outputs (`data_clean.csv`, `data_metadata.csv`, `excluded_irrigation_leakage_audit.csv`, `dataset_manifest.json`, tables, figures) and the raw dataset (`SHA-256: f7129d10...beba2`) remain untouched.*

---

## 3. Statistical Methods Used & Assumptions

- **Time-axis regularity:** Exact timestamp difference distribution, slot-count comparison, and monotonic uniqueness checks.
- **Spatial diagnostics:** Pairwise bounding-box overlap, haversine span estimates (km), coordinate variance, Pearson χ² test on sensor × zone crosstab, and one-way ANOVA of `battery_level_pct` / `signal_strength_dbm` across `sensor_status`.
- **Autocorrelation (ACF/PACF):** FFT-based ACF (`nlags=96`) and Yule–Walker modified PACF (`method="ywm"`) computed **only** on the verified global regular 30-min axis; null reference band `±1.96/√n`.
- **ADF (`maxlag=48`, `regression="c"`, `autolag="AIC"`, `result_object=False`):** H₀ = unit root (non-stationary).
- **KPSS (`regression="c"`, `nlags="auto"`, `result_object=False`):** H₀ = level stationary. Note statsmodels lookup table clips p-values at `[0.01, 0.10]`.
- **Ljung–Box (`lags=[12, 48, 96]`):** H₀ = white noise up to lag *m*. At `n = 15,000`, tiny autocorrelations reject H₀ statistically; practical magnitude (`max |ACF|`) is therefore reported alongside p-values.
- **Target drift:** χ² test of independence + Cramér's V effect size across months (incl. and excl. partial Nov 2024) and across hours `0..23`.
- **Lead-lag:** Pairwise Pearson cross-correlation `corr(X_{t+k}, Y_t)` on complete shifted pairs (`n = 15,000 - |k|`).

---

## 4. Key Findings

1. **Global vs Within-Sensor Time Axis**
   - Global timeline (`2024-01-01 00:00:00` → `2024-11-08 11:30:00`): **strictly regular at 30 minutes** (`14,999 / 14,999` intervals, `0` missing slots, `0` duplicate timestamps). Thus `48 global rows = 24 hours` and `12 global rows = 6 hours` **globally only**.
   - Within-sensor timelines: **highly irregular** (`median = 630 min`, `mean = 898.35 min`, `max = 8,040 min`; only `497 / 14,970 = 3.32%` are 30 min).
2. **Spatial Metadata Validity**
   - `0 / 30` sensors have fixed coordinates; `30 / 30` sensors visit all `5` zones (`χ² = 140.48`, `p = 0.0607`); `10 / 10` zone bounding boxes and `435 / 435` sensor bounding boxes overlap across the entire `~266.8 × 195.75 km` extent.
   - `15,000 / 15,000` rows have unique exact `(lat, lon)` pairs (`12,683` unique at 2 decimals).
   - `sensor_status` is statistically decoupled from battery (`ANOVA F = 0.264, p = 0.768`) and RSSI (`F = 0.143, p = 0.867`).
   - **Decision:** No valid geographical spatial holdout exists.
3. **Temporal Dependencies, Seasonality & Drift**
   - All `20 / 20` retained numeric predictors reject unit root (ADF) and remain consistent with level stationarity (KPSS, `p ≥ 0.10` clipped).
   - Ljung–Box (`lags = 1..48`) identifies **6 STRONG** diurnal series (`air_temperature_c`, `relative_humidity_pct`, `soil_temperature_c`, `solar_radiation_w_m2`, `light_intensity_lux`, `evapotranspiration_mm`; max `|ACF| = 0.691–0.951`), **1 MODERATE** (`leaf_wetness_pct`; max `|ACF| = 0.287`), and **13 NEGLIGIBLE** (incl. `soil_moisture_pct`, NPK, pH, EC, rainfall, wind, pressure, CO₂, battery, RSSI).
   - Within-sensor lag-1 autocorrelation is **negligible for every variable** (e.g., `T +0.042`, `RH +0.036`, `SM -0.003`, `solar +0.032`, `N -0.004`, `battery -0.004`).
   - **Monthly target drift:** Absent (all months: `χ² = 36.52, p = 0.6276, V = 0.0247`; Jan–Oct only: `χ² = 34.79, p = 0.5258, V = 0.0244`).
   - **Hourly target shift:** **Strong** (`χ² = 5,953.07, p < 1e-300, V = 0.3150`), driven by the diurnal T/RH cycle (`Heat_Stress` peaks midday; `High_Humidity` peaks at night; `Dry_Stress` stays flat across hours).
4. **±6-Hour Lead-Lag Insights**
   - Strongest physical pairs peak **contemporaneously (`lag = 0.0 h`)** with high persistence from the diurnal wave (e.g., `solar → ET`: `r = 0.973` at `0 h`, `0.917` at `-0.5 h`; `T → soil_T`: `r = 0.961` at `0 h`, `0.806` at `-0.5 h`).
   - **`rainfall_mm → soil_moisture_pct` (`r = 0.168` at `0 h`, `-0.019` best past lag)** and **`rainfall_mm → leaf_wetness_pct` (`r = 0.362` at `0 h`, `-0.014` best past lag)** vanish immediately at non-zero lags — evidence of synthetic instant-row generation without physical infiltration/decay lag.
   - **Rule-input targets:** `soil_moisture_pct → target_is_Dry_Stress` is `r = -0.727` at `0 h` and `-0.017` at best past lag (`-2.5 h`) — **past soil moisture alone shows near-zero linear predictive power for future `Dry_Stress`!** By contrast, past `air_temperature_c` (`r = +0.237` at `-0.5 h`) and `relative_humidity_pct` (`r = +0.280` at `-0.5 h`) carry modest signal for `Heat_Stress` / `High_Humidity` solely through the smooth diurnal cycle.
   - Control pair (`nitrogen_mg_kg → soil_moisture_pct`): pure noise across all lags (`|r| ≤ 0.014`).
   - **All 156 positive lags (`k = +1..+12`) are explicitly flagged as `future_lookahead_leakage_flag = True`.**

---

## 5. Methodological Limitations

- **Irregular within-sensor spacing:** Standard ACF/PACF, ADF, KPSS, Ljung–Box, and fixed-step lead-lag tests are invalid on unregularized per-sensor series; they were applied strictly to the regular global 30-min axis.
- **Deterministic cycles & stationarity tests:** Passing ADF + KPSS does not prove stationarity of future real-world regimes, nor does it remove deterministic 24-h seasonality.
- **Large-sample significance:** At `n = 15,000`, `|r| ≥ 0.016` triggers `p < 0.05`. Practical effect sizes (`|r| ≥ 0.10`, Cramér's V, max `|ACF|`) must guide interpretation.
- **No causal claims:** Cross-correlations measure linear association only, not physical causality.
- **Preserved Phase 1 leakage caveats:** `irrigation_*` remain excluded (audit-only), and simultaneous `(T, RH, SM)` deterministically generate `environmental_condition` (`14,991 / 15,000` exact + `9` rounding-boundary exceptions).

---

## 6. Tests Performed & Results

Command: `.venv\Scripts\pytest.exe -v`  
**Result: `24 passed, 0 failed` in `3.10s` (0 pipeline warnings; 0 `statsmodels` warnings after adding `result_object=False`).**

- `tests/test_phase1.py`: **14/14 passed** (raw immutability, `data_clean` safeguards, metadata, audit file, tables, manifest, no out-of-scope artifacts).
- `tests/test_phase2.py`: **10/10 passed** (raw & Phase 1 untouched, all 15 exact Phase 2 filenames exist & non-empty, zero Phase 3/model artifacts, `Exploratory_temporal.csv` sections, per-sensor irregularity, 20/20 stationarity tests, 30×5 crosstab, zero valid spatial groups, explicit `spatial_group_decision.md`, exact `±6 h` lead-lag schema & positive-lag leakage flags).

All 7 generated PNG figures and key CSV/MD outputs were visually/manually inspected for readability, axis labels, units, exact filename spellings, and internal numerical consistency.

---

## 7. Missing Reference Documents & Unresolved Questions

- **Still missing from `instructions/`:** `project_requirements.pdf`, `All files_CSV.pdf`, and `Precision Agriculture Monitoring mini_project.pdf`. Schemas were validated against [Detailled workfolw_Part1_Mini project.pdf](file:///C:/Users/Malek/Desktop/Precision_Agriculture_Project/instructions/Detailled%20workfolw_Part1_Mini%20project.pdf).
- **Still unresolved (must be confirmed before/during Phase 3–4):**
  1. StratifiedKFold: `10×3` (Step 6) vs `5` folds (Step 11.1).
  2. Dev / final-test chronological split ratio.
  3. Concurrent classification ($X_t \to y_t$) vs future forecasting ($X_{\le t} \to y_{t+h}$).
  4. Spatial GroupKFold conflict: omit (Step 8 #27) vs run labeled strictly as non-spatial ID-isolation stress test (Step 11.1).
  5. Part 2 deadline inconsistency (`14 Janvier 2026` vs `24 December 2026`).
  6. Leftover `"PM2.5"` text in Step 11.1/11.2.
  7. Assigned candidate model families.
  8. Step 10 lag construction (global 30-min vs irregular within-sensor).

---

## 8. Deviations from Assignment

- **Combined `Exploratory_temporal.csv` schema:** Because the PDF lists `Exploratory_temporal.csv` in both Step 1 (time-axis checks) and Step 3 (test statistics/p-values/lags), both sections were combined cleanly using a `section` column so no data is overwritten.
- **Additional diagnostic artifacts added:** `per_sensor_intervals.csv`, `monthly_target_drift.csv`, `lead_lag_peak_summary.csv`, and `spatial_overlap_map.png` were added to strengthen auditability while keeping every required assignment filename verbatim (including `seasonality_mesure.png` and `target_drift_mesure.png`).
- **No artificial regularizing or imputation:** Confirmed zero missing global slots and refused to synthesize within-sensor 30-min rows.

---

**Stopping Gate Confirmed:** Phase 2 is complete and verified. **Phase 3 has NOT been started.** No data partitions, CV folds, engineered model features, feature selections, or trained models exist.
