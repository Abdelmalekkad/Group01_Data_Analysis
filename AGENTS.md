# Project Governance & Engineering Rules (`AGENTS.md`)

This file defines non-negotiable scientific, methodological, and engineering rules for the **ING2** Precision Agriculture Mini-Project *(teams of 2 — not Master 1)*. Every script, notebook, test, and report must comply with these rules.

## 1. Priority Order
**Scientific validity → Assignment compliance → Reproducibility → Software quality → Presentation.**

## 2. Dataset Integrity
- **Never modify `data/raw/precision_agriculture_dataset.csv`.**
- Verified baseline:
  - Rows × Columns: `15,000 × 32`
  - Size: `3,254,959` bytes
  - SHA-256: `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`
- Assign a permanent, unique integer `row_id` (`0..14999`) matching original CSV row order. Preserve it across every sort, filter, join, split, and feature transform.
- Record every cleaning, separation, or exclusion decision in `results/tables/cleaning_decisions.csv` (rule, action, reason, evidence, fixed vs learned).
- Keep the cleaned reference dataset (`data/processed/data_clean.csv`) strictly separate from any future predictive feature matrix.
- Phase 1 performs **zero** imputation, scaling, learned clipping, feature selection, resampling, or model training.

## 3. Target Leakage Rules
1. **Direct actuation/response leakage (EXCLUDED from predictive features):**
   - `irrigation_status`
   - `irrigation_amount_l`
   - `water_flow_rate_l_min`
   - Verified 100.00% (`15,000 / 15,000`) exact 1:1 identity with `environmental_condition == "Dry_Stress"`.
   - Must **never** enter `data_clean.csv` predictors or any model feature matrix.
   - Preserved untouched in `data/processed/excluded_irrigation_leakage_audit.csv` with explicit exclusion reasons for auditability.
2. **Deterministic label-generation variables (RETAINED in `data_clean.csv`, FLAGGED prominently):**
   - `soil_moisture_pct`, `air_temperature_c`, `relative_humidity_pct`.
   - Together these define `environmental_condition` via a deterministic threshold cascade:
     - `sm <= 35` → `Dry_Stress`; else `T >= 34` → `Heat_Stress`; else `RH >= 85` → `High_Humidity`; else `20 < T <= 32` AND `45 < RH < 80` AND `35 < sm <= 70` → `Optimal`; else `Adverse`.
     - **Mixed inequalities:** `14,991 / 15,000` (`99.94%`) exact match; `9` exceptions (`264, 1888, 1940, 6123, 6646, 7706, 7823, 8713, 9383`).
     - **Strict inequalities:** `14,994 / 15,000` (`99.96%`) exact match; `6` exceptions (`1183, 1491, 2118, 7586, 10711, 10929`).
     - **Union:** `15` unique rows (`0` overlap), all lying on exact 2-decimal rounding boundaries (`32.00`, `34.00`, `35.00`, `70.00`, `85.00`).
   - Do **not** discard these raw environmental measurements from `data_clean.csv`.
   - Do **not** claim that a model using simultaneous `(T, RH, SM)` demonstrates genuine future forecasting.
   - Working project decision: current-condition classification (`h = 0`); official instructor confirmation remains pending (keep flagged in reports).

## 4. Temporal & Spatial Validity
- The **global** timestamp axis (`2024-01-01 00:00:00` → `2024-11-08 11:30:00`) is strictly regular at **30-minute intervals** (`14,999 / 14,999` consecutive diffs = `30 min`, `0` missing slots).
- A **48-row gap represents 24 hours ONLY on the globally time-ordered axis**.
- Individual sensor series (`sensor_node_id`) are **irregular** (median consecutive diff `630 min` / 10.5 h; only `3.32%` are `30 min`). Never assume a within-sensor lag of 1 row equals 30 minutes.
- Do **not** fabricate spatial groups. Verified diagnostics show all `30` sensors appear in all `5` zones, `0 / 30` sensors have fixed physical coordinates, and `10 / 10` zone bounding boxes overlap completely. Neither `sensor_node_id` nor `field_zone` may be described as a valid geographical holdout group without contradicting the data.

## 5. Missing Reference Documents & Unresolved Assignment Ambiguities
Do **not** silently resolve or invent missing requirements. Keep these tracked until confirmed by the instructor:
- **Missing files (not present in `instructions/` at Phase 1 execution):**
  - `instructions/project_requirements.pdf`
  - `instructions/All files_CSV.pdf`
  - `Precision Agriculture Monitoring mini_project.pdf` (cited on p. 9 of `Detailled workfolw_Part1_Mini project.pdf`)
  - Available source of truth: `instructions/Detailled workfolw_Part1_Mini project.pdf` (9 pages). CSV schemas were validated against its tables and must be re-checked if `All files_CSV.pdf` is added later.
- **Unresolved ambiguities:**
  1. StratifiedKFold: `10 folds × 3 repetitions` (Step 6, p. 3) vs `5 folds` (Step 11.1, p. 5).
  2. Development / final-test split ratio & cutoff date (unspecified in Step 5).
  3. Prediction horizon / task framing: concurrent classification ($X_t \to y_t$) vs future forecasting ($X_{\le t} \to y_{t+h}$).
  4. Spatial GroupKFold conflict: omit per Step 8 rule 27 vs run as a labeled non-spatial ID-isolation stress test (Step 11.1).
  5. Part 2 deadline inconsistency: `14 Janvier 2026` vs Part 1 `24 December 2026` (p. 9).
  6. Leftover `"PM2.5"` template references in Step 11.1/11.2 (dataset target is `environmental_condition`).
  7. Assigned candidate models & preprocessing scope (likely inside missing companion PDF).
  8. Exact filename spellings from PDF (`seasonality_mesure.png`, `target_drift_mesure.png`).
  9. Step 10 within-sensor lag instruction vs irregular (~15 h) within-sensor sampling.

## 6. Reproducibility & Code Quality Standards
- Use the project virtual environment (`.venv`).
- Use relative/configurable paths rooted in `src/config.py`.
- Fix random seeds where applicable (`RANDOM_SEED = 42`).
- Compute all reported numbers dynamically from data; never hardcode data results.
- Preserve exact required output filenames and schemas.
- Run automated tests (`pytest -v`) and verify generated CSV/JSON/PNG outputs after every pipeline run.

## 7. Working Methodological Decisions & Current Phase Gate
- **Working methodological baseline** *(project decisions pending official instructor confirmation — NOT fabricated approval)*:
  - Primary task: supervised multi-class classification of current `environmental_condition` (`h = 0`).
  - Dev / Gap / Test working rule: `ratio:0.80` (`11,962` dev / `48` gap / `2,990` test; Step 5 omits ratio).
  - Primary CV: `RepeatedStratifiedKFold(10×3, seed=42)` (explicit Step 6 requirement; Step 11.1 `5-fold` discrepancy kept separate).
  - Temporal robustness CV: `TimeSeriesSplit(5, gap=48 global rows = 24 h)`; optional `lookback_window_steps=0` guard (`gap >= max(48, h + lookback_window_steps)`) inactive for raw-feature Phase 3.
  - Geographic `GroupKFold`: rejected; working `spatial_stress_test_mode = "none"`.
  - JSON seed key kept as `"random_seed"` (no authoritative schema PDF mandates plural).
- **Active authorized scope:** Phase 3 code/tests verified; final split generation **still gated** pending explicit execution authorization (see `docs/phase3_decision_report.md`).
- Do **not** generate final Phase 3 split files until explicitly authorized to run `src/phase3_build_splits.py`.
- Do **not** start Phase 4, engineer model features, perform feature selection, train models, tune hyperparameters, or deploy until explicitly instructed.
