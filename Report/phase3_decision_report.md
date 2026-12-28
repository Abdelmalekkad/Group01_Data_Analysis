# Phase 3 Decision Report & Technical Readiness Audit

**Date:** 2026-12-24  
**Project Level:** ING2 Precision Agriculture Monitoring Mini-Project *(teams of 2 — corrected from earlier Master 1 wording)*  
**Primary Specification:** [Detailled workfolw_Part1_Mini project.pdf](../instructions/Detailled%20workfolw_Part1_Mini%20project.pdf) (pp. 2–4, Steps 5–8; p. 5, Step 11.1)  
**Target Variable:** `environmental_condition` (`Optimal`, `Dry_Stress`, `Adverse`, `High_Humidity`, `Heat_Stress`) *— `"PM2.5"` in Step 11 is a leftover template artifact.*  
**Execution Status:** **EXECUTED & FROZEN (`ratio:0.80` -> `11,962` dev / `48` gap / `2,990` test).** Chronological splits and CV folds are saved under `data/processed/`; the final chronological test set (`2,990` rows) remains strictly isolated and untouched for Part 2.

> **Epistemic Hygiene Notice:** Every item below distinguishes **verified facts** (computed directly from project files), **evidence-based interpretations**, **working methodological decisions** (project baseline pending official instructor confirmation — *NOT fabricated instructor approval*), and **unresolved questions**.

---

## 1. Epistemic Taxonomy: Instructor Requirements vs Working Decisions vs Unresolved Discrepancies

The primary methodological reference remains [Detailled workfolw_Part1_Mini project.pdf](../instructions/Detailled%20workfolw_Part1_Mini%20project.pdf). Every choice below is kept strictly separated so the final report can justify each decision transparently to the instructor.

### A. Explicit Instructor Requirements
- **Step 5 (p. 2):** Separate chronological `[ DEVELOPMENT DATA ] → [ 24-hour GAP ] → [ FINAL TEST ]` partitions; hold out the final test set before model/feature decisions. *(Does **not** specify a dev/test ratio.)*
- **Step 6 (p. 3):** Primary Stratified CV uses `RepeatedStratifiedKFold(n_splits=10, n_repeats=3)`.
- **Step 7 (p. 3):** Temporal CV uses `TimeSeriesSplit(n_splits=5, gap=48)` on chronologically sorted development data (valid only when 30-min intervals are verified).
- **Step 8 (pp. 3–4):** Apply geographic `GroupKFold` **only** where reliable independent geographic groups exist; do not fabricate invalid groups.

### B. Working Project Decisions *(NOT fabricated instructor approval)*

| Component | Working Decision | Basis & Status |
|---|---|---|
| **Primary task** | Supervised multi-class classification of current agricultural environmental conditions | Working decision (does **not** claim future forecasting) |
| **Target** | `environmental_condition` (5 classes) | Verified dataset column (`PM2.5` is a template artifact) |
| **Prediction horizon** | `h = 0` (concurrent classification $X_t \to y_t$) | Working decision; official instructor confirmation still pending |
| **Development / Test** | `ratio:0.80` (`11,962` dev / `48` gap / `2,990` test) | Working project choice (Step 5 omits ratio) |
| **Primary Stratified CV** | `RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)` (30 evaluations) | Explicit Step 6 protocol; Step 11.1 `5-fold` discrepancy preserved separately |
| **Temporal robustness CV** | `TimeSeriesSplit(n_splits=5, gap=48)` on sorted `DEVELOPMENT` | Complementary robustness check evaluating later rows from earlier rows; does **not** redefine task as future forecasting |
| **Temporal gap** | `48` global rows = exact `24.0 h` (`test_start - dev_end = 24h 30m`) | Justified **solely** by verified regular global 30-min axis (`14,999/14,999`), **not** within-sensor |
| **Lookback guard** | `lookback_window_steps = 0` (optional guard inactive in raw-feature Phase 3) | Ready for future Phase 4 rolling features: `gap_rows >= max(48, h + lookback_window_steps)` |
| **Geographic `GroupKFold`** | **Do NOT implement as geographic validation** | Verified invalid: `0/30` fixed-location sensors; `30/30` in all `5` overlapping zones |
| **Spatial stress tests** | `spatial_stress_test_mode = "none"` | Working configuration; non-spatial ID-isolation stress test disabled |
| **Random seed** | `42` (`config.RANDOM_SEED`; JSON key kept as `"random_seed"`) | Reproducibility baseline |

### C. Unresolved Discrepancies & Missing Reference Docs
- **Step 6 vs Step 11.1:** `RepeatedStratifiedKFold(10×3)` (Step 6, p. 3) vs `StratifiedKFold(5 folds)` (Step 11.1, p. 5). Primary is `10×3`; `--stratified-mode both` keeps `5-fold` strictly separate (`splits_stratified_5f.*`) without merging or overwriting. No unnecessary extra experiments run during this task.
- **Missing reference PDFs:** `instructions/project_requirements.pdf`, `instructions/All files_CSV.pdf`, and `Precision Agriculture Monitoring mini_project.pdf` remain absent.
- **Dataset target-generation documentation:** Authoritative source code/documentation proving how `environmental_condition` was generated is missing; empirical threshold evidence does not replace source proof.
- **Other tracked ambiguities:** Part 2 deadline inconsistency (`14 Janvier 2026` vs `24 December 2026`), leftover `"PM2.5"` template references, Step 10 within-sensor lag instruction vs irregular `630 min` median sampling, and unresolved `evapotranspiration_mm` unit/plausibility anomaly (`89.08–101.01 mm/day`).

---

## 2. Partition Arithmetic & Gap Sufficiency (`src/phase3_build_splits.py`)

### Verified `ratio:0.80` Arithmetic (Step 5)
In `build_dev_gap_test_partition()` (`n_dev = int(round((n_total - gap_n) * dev_frac))`), verified directly against `data/processed/data_clean.csv` **without inspecting final test target labels**:

| Partition | Row Count | Exact Timestamp Span |
|---|---|---|
| `DEVELOPMENT` | `11,962` | `2024-01-01 00:00:00` → `2024-09-06 04:30:00` |
| `GAP` | `48` | `2024-09-06 05:00:00` → `2024-09-07 04:30:00` |
| `FINAL TEST` | `2,990` | `2024-09-07 05:00:00` → `2024-11-08 11:30:00` |
| **Total** | **`15,000`** | `test_start - dev_end = 1 day 00:30:00` (`gap_start - dev_end = 30m`, `test_start - gap_end = 30m`) |

*Reconciliation note:* The earlier draft of [phase3_preimplementation_review.md](phase3_preimplementation_review.md) described a naive `11,952 / 48 / 3,000` Option A split with timestamps off by 1 day (`2024-09-06 23:30 / 09-07 / 09-08`). On the actual dataset, `11,952 / 48 / 3,000` ends dev at `2024-09-05 23:30:00`, gap at `2024-09-06 00:00:00–23:30:00`, and starts test at `2024-09-07 00:00:00`. `ratio:0.80` in code produces `11,962 / 48 / 2,990`. Both are now reconciled in [phase3_preimplementation_review.md](phase3_preimplementation_review.md).

### Verified `TimeSeriesSplit(n_splits=5, gap=48)` on `dev = 11,962`
All 5 folds contain all 5 target classes in both train and validation, with exact `1 day 00:30:00` separation (`gap = 48` excluded):

| Fold | Train `n` (Span) | Gap | Val `n` (Span) | Min Class Count (Train / Val) |
|---|---|---|---|---|
| 1 | `1,949` (`2024-01-01 00:00` → `2024-02-10 14:00`) | `48` | `1,993` (`2024-02-11 14:30` → `2024-03-24 02:30`) | `68` / `67` |
| 2 | `3,942` (`2024-01-01 00:00` → `2024-03-23 02:30`) | `48` | `1,993` (`2024-03-24 03:00` → `2024-05-04 15:00`) | `137` / `80` |
| 3 | `5,935` (`2024-01-01 00:00` → `2024-05-03 15:00`) | `48` | `1,993` (`2024-05-04 15:30` → `2024-06-15 03:30`) | `215` / `87` |
| 4 | `7,928` (`2024-01-01 00:00` → `2024-06-14 03:30`) | `48` | `1,993` (`2024-06-15 04:00` → `2024-07-26 16:00`) | `300` / `95` |
| 5 | `9,921` (`2024-01-01 00:00` → `2024-07-25 16:00`) | `48` | `1,993` (`2024-07-26 16:30` → `2024-09-06 04:30`) | `397` / `79` |

### Gap Guard Sufficiency (`max(48, prediction_horizon_steps)`)
- **Current `h = 0` setup with raw concurrent features:** `gap_rows = 48` (24.0 h globally) is **sufficient** to break the 24-hour diurnal cycle across the split boundary.
- **Future Phase 4 lookback caveat (IMPORTANT):** `max(48, h)` does **not** account for feature-engineering lookback windows `W`. If Phase 4 computes rolling statistics or lags spanning `W > 48` global rows (or if future forecasting `h > 0` is combined with lags), the gap must satisfy `gap_rows >= max(48, h + W)` to prevent boundary overlap between training and validation/test rows. Because within-sensor sampling is irregular (median `630 min`, `3.32%` exact `30 min`), this rule applies **only** to global time-ordered features.

---

## 3. Target Leakage Investigation (Pre-Modeling)

### Documentation Check
- **Verified fact:** Only [Detailled workfolw_Part1_Mini project.pdf](../instructions/Detailled%20workfolw_Part1_Mini%20project.pdf) exists in `instructions/`. Three referenced documents (`project_requirements.pdf`, `All files_CSV.pdf`, `Precision Agriculture Monitoring mini_project.pdf`) are missing. No authoritative dataset-generation specification exists in the workspace to prove *how* the CSV generator was coded.

### Three-Layer Leakage Structure (Verified on `data_clean.csv` & `leakage_diagnostics.csv`)
1. **Layer 1 — Direct Actuation Leakage (EXCLUDED to `excluded_irrigation_leakage_audit.csv`):**
   - `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`: exact `15,000 / 15,000` (`100.00%`) 1:1 identity with `environmental_condition == "Dry_Stress"` (`Cramér's V = 1.0`, `η² = 0.7902–0.7958`). Permanently excluded from predictive features.
2. **Layer 2 — Near-Deterministic Target-Rule Inputs (RETAINED in `data_clean.csv`, FLAGGED):**
   - `soil_moisture_pct` (`η² = 0.5475`), `relative_humidity_pct` (`η² = 0.2599`), `air_temperature_c` (`η² = 0.2073`).
   - Verified threshold cascade ([src/phase1_prepare_data.py](../src/phase1_prepare_data.py#L407-L455)):
     1. `sm <= 35.0` → `Dry_Stress`
     2. else `T >= 34.0` → `Heat_Stress`
     3. else `RH >= 85.0` → `High_Humidity`
     4. else `20.0 < T <= 32.0` AND `45.0 < RH < 80.0` AND `35.0 < sm <= 70.0` → `Optimal`
     5. else → `Adverse`
   - **Mixed inequalities:** `14,991 / 15,000` (`99.9400%`, **9 exceptions**: `264, 1888, 1940, 6123, 6646, 7706, 7823, 8713, 9383`).
   - **Strict inequalities:** `14,994 / 15,000` (`99.9600%`, **6 exceptions**: `1183, 1491, 2118, 7586, 10711, 10929`).
   - **Union:** `15` unique rows, `0` overlap between the two sets, **all 15** sit on exact 2-decimal rounding boundaries (`32.00`, `34.00`, `35.00`, `70.00`, `85.00`) — see [target_rule_boundary_exceptions.csv](../results/tables/target_rule_boundary_exceptions.csv).
   - **Evidence-based interpretation:** Strong empirical evidence consistent with deterministic rule-based label construction evaluated prior to 2-decimal rounding, though not *proven* from authoritative generator documentation (which is missing). Do **not** delete these columns from `data_clean.csv`.
3. **Layer 3 — Strong Physical / Diurnal Proxy Variables (RETAINED, FLAGGED `MODERATE_STRONG_PROXY_OF_RULE_VAR`):**
   - `soil_temperature_c` (`η² = 0.1899`, `r_T = +0.9614`, `r_RH = -0.7353`, overlaps all 5 classes)
   - `evapotranspiration_mm` (`η² = 0.1921`, `r_T = +0.9105`, `r_RH = -0.8272`, overlaps all 5 classes; **unresolved unit/plausibility anomaly**: full-day sums `89.08–101.01 mm/day`)
   - `solar_radiation_w_m2` (`η² = 0.1584`, `r_T = +0.8190`, `r_RH = -0.7386`; **`0.00–0.00` for 100% of `High_Humidity` rows**, `271.14–949.23` for `Heat_Stress`)
   - `light_intensity_lux` (`η² = 0.1542`, `r_T = +0.8105`, `r_RH = -0.7312`; **`0.00–0.00` for 100% of `High_Humidity` rows**, `24,359.69–100,000.00` for `Heat_Stress`)
   - `leaf_wetness_pct` (`η² = 0.1058`, `r_RH = +0.6373`, overlaps all 5 classes)
   - *Weaker rainfall link:* `rainfall_mm` (`η² = 0.0101`, `r_SM = +0.1676`, `LOW_OR_NONE` flag, overlaps all 5 classes)
   - *Remaining 13 retained raw predictors:* `crop_type`, `growth_stage`, `soil_ph`, `soil_ec_ds_m`, `nitrogen_mg_kg`, `phosphorus_mg_kg`, `potassium_mg_kg`, `atmospheric_pressure_hpa`, `wind_speed_m_s`, `wind_direction_deg`, `co2_ppm`, `battery_level_pct`, `signal_strength_dbm` (all `η² <= 0.0008` or `Cramér's V <= 0.021`).

### Proposed Phase 4 Experimental Scenarios (Design Only — Do NOT Train Models Yet)

| Scenario | Included Predictors | Excluded Predictors | Scientific Meaning | Valid / Invalid Conclusions |
|---|---|---|---|---|
| **Experiment A** *(full valid raw set)* | All `22` retained raw predictors in `data_clean.csv` | `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`, `row_id`, `timestamp` | Tests standard end-to-end classification pipeline without actuator leakage | **Valid:** Measures recovery of the rule-defined condition from concurrent measurements. **Invalid:** Cannot claim generalizable ML discovery or future forecasting skill (expect near-100% accuracy via trivial 3-variable threshold recovery). |
| **Experiment B** *(ablation of rule inputs)* | `19` predictors (`22` minus `T, RH, SM`) | Direct irrigation leaks + `soil_moisture_pct`, `air_temperature_c`, `relative_humidity_pct`, `row_id`, `timestamp` | Quantifies how well *secondary* sensors & diurnal proxies reconstruct `environmental_condition` without direct rule inputs | **Valid:** Measures indirect reconstructability via diurnal/microclimate coupling. **Invalid:** Still cannot claim independent physiological stress prediction, because `soil_temperature_c`, `evapotranspiration_mm`, `solar_radiation_w_m2`, `light_intensity_lux`, and `leaf_wetness_pct` strongly track `T`/`RH` (and `solar`/`light == 0` isolates nighttime `High_Humidity`). |
| **Experiment C** *(strict proxy-free ablation)* | `13` (or `14` incl. `rainfall_mm`) low-association predictors (`soil_ph`, `soil_ec_ds_m`, NPK, pressure, wind, CO₂, battery, RSSI, crop, growth stage) | Direct irrigation leaks + `T, RH, SM` + the `5` strong proxies (`soil_temperature_c`, `evapotranspiration_mm`, `solar_radiation_w_m2`, `light_intensity_lux`, `leaf_wetness_pct`) [+ optionally `rainfall_mm`] | Tests whether non-thermal/non-humidity covariates carry any genuine predictive signal beyond chance (null/control diagnostic) | **Valid:** Directly tests the `η² <= 0.0008` / `V <= 0.021` hypothesis; near-majority/random performance confirms the label relies almost entirely on `(T, RH, SM)` and their diurnal correlates. **Note:** Justified strictly as an ablation diagnostic — dataset documentation does *not* prove the 5 proxies were used to compute the label. |

---

## 4. Spatial Validation Policy
- Per [spatial_group_decision.md](spatial_group_decision.md) and [spatial_diagnostics.csv](../results/tables/spatial_diagnostics.csv): `0/30` fixed-location sensors, `30/30` sensors appear in all `5` zones (`χ² = 140.478, p = 0.0607, V = 0.0484`), `10/10` zone bounding boxes overlap across `~266.8 × 195.75 km`, environmental ANOVA `field_zone p = 0.10–0.95`, `sensor_node_id p = 0.46–0.94`.
- **Policy:** Do **not** describe sensor-based or zone-based `GroupKFold` as geographic validation and do **not** fabricate spatial groups.
- Optional `sensor_only` / `sensor_and_zone` `GroupKFold(n_splits=5)` modes in [src/phase3_build_splits.py](../src/phase3_build_splits.py) remain strictly labeled `is_valid_spatial_cv: false` (`NON_SPATIAL_ID_ISOLATION_STRESS_TEST_ONLY`).

---

## 5. Phase 3 Controlled Code Improvements & Test Expansion (Implemented)

Approved minor improvements applied to [src/phase3_build_splits.py](../src/phase3_build_splits.py) without changing scientific rules, raw-feature scope, or the final split gate:
1. **Improvement A — Dynamic spatial validation counts:** `assess_and_build_spatial_splits()` now computes `n_sensors`, `n_zones`, `n_sensors_fixed_coords`, and `n_sensors_in_all_zones` dynamically from `meta_dev`, interpolates them into `decision`, and persists them in `spatial_cv_config.json`. `is_valid_spatial_cv` remains strictly `False`.
2. **Improvement B — Optional lookback-window gap guard:** Added `lookback_window_steps: int = 0` (CLI `--lookback-window-steps`, default `0`, inactive for current raw-feature Phase 3). Validation enforces `gap_rows >= max(48, prediction_horizon_steps + lookback_window_steps)` (global 30-min axis ONLY; negative values rejected). Current `h = 0, lookback = 0, gap = 48` behavior is unchanged; zero lag or rolling features were added. `lookback_window_steps` and `min_required_gap_rows` are recorded in `split_summary.json` and `temporal_cv_config.json`.
3. **Improvement C — Configuration consistency (`random_seed`):** Retained existing JSON field name `"random_seed"` unchanged because `instructions/All files_CSV.pdf` is missing and no authoritative schema document mandates a plural field name.
4. **Expanded automated test suite ([tests/test_phase3.py](../tests/test_phase3.py)):** Kept all 4 original tests intact and added 6 focused `tmp_path`-isolated tests covering `ratio:0.80` arithmetic & schemas (`split_summary.json`, `stratified_cv_config.json`, `temporal_cv_config.json`, `temporal_fold_summary.csv`), `cutoff:2024-09-05 23:30:00` rule, `"10x3"`, `"5fold"`, `"both"`, spatial `"none"`/`"sensor_only"`/`"sensor_and_zone"`, seed reproducibility across repeated runs, target class-count preservation, `lookback_window_steps` boundary enforcement, and rejection of injected direct irrigation leakage / `"PM2.5"` target columns.

---

## 6. Executed Working Configuration

All working methodological decisions (`ratio:0.80`, `h=0`, `10x3` primary, `TimeSeriesSplit(5, gap=48)`, `spatial_stress_test_mode="none"`, `lookback_window_steps=0`, `random_seed=42`) were executed via `src/phase3_build_splits.py` and verified by automated invariant tests. The final test set (`test_index.csv`, `2,990` rows) remains locked and untouched until Part 2 (Step B).
