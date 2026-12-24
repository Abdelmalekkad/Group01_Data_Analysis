# Phase 3 Readiness Recommendations

**Status:** Planning & advisory document ONLY. **Phase 3 has NOT been started.** No splits, indices, folds, features, or models have been created.  
**Purpose:** Explicitly separate **verbatim assignment requirements** from **independent auditor recommendations** so no unresolved choice is silently baked into Phase 3.

---

## 1. Concurrent Classification vs Future Prediction

- **Assignment status:** **UNRESOLVED.** `Detailled workfolw_Part1_Mini project.pdf` does not specify whether the target is concurrent $y_t$ from $X_t$ or future $y_{t+h}$ from $X_{\le t}$ (and refers to `"PM2.5"` in Steps 11.1–11.2, likely from a reused template). Missing companion PDF `Precision Agriculture Monitoring mini_project.pdf` may clarify this.
- **Verified dataset reality:**
  - `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` are **100.00% actuation leakage** for `Dry_Stress` — excluded permanently from all predictive feature matrices.
  - Simultaneous `(soil_moisture_pct, air_temperature_c, relative_humidity_pct)` deterministically define `environmental_condition` (up to 2-decimal rounding boundaries).
  - Deseasonalized residuals of all diurnal variables have `|lag-1 AC| ≤ 0.012`, and `soil_moisture_pct` is near-IID (`lag-1 = -0.005`), meaning a **future forecast** of `Dry_Stress` cannot rely on linear past soil moisture (`r = -0.017`).
- **Auditor recommendation:**
  1. Ask the instructor to confirm the exact task framing & horizon *h* (do **not** invent *h*).
  2. If concurrent classification ($X_t \to y_t$) is confirmed: report the full-predictor benchmark transparently (**noting it recovers a deterministic rule**, not genuine forecasting) **and** optionally include a separate clearly-labeled *"no-rule-inputs / proxy ablation"* (without `T, RH, SM`) to examine indirect predictability.
  3. If future forecasting ($X_{\le t} \to y_{t+h}$) is confirmed: fix *h* explicitly before Phase 3 so the inter-partition gap satisfies $\text{gap} \ge \max(48\text{ rows}, h)$.

---

## 2. Development / Final-Test Chronological Partition (Step 5)

- **Assignment requirement (p. 2):** Strict chronological order `[ DEVELOPMENT DATA ] [ 24-hour GAP ] [ FINAL TEST ]`. Save `dev_index.csv`, `gap_index.csv`, `test_index.csv`, and `split_summary.json`. CV folds strictly inside `DEVELOPMENT`. Never touch final test for feature selection, preprocessing tuning, thresholds, or model selection. **Split ratio / cutoff date is NOT specified.**
- **Auditor recommendation:**
  - Propose **80% / 24h gap / 20%** chronological split (`11,962` dev rows? Exact math: `12,000` dev + `48` gap + `2,952` test, OR `11,952` dev + `48` gap + `3,000` test = exact 80/20 on usable `14,952` rows — pick one deterministic rule, e.g. `dev = rows 0..11,951`, `gap = rows 11,952..11,999`, `test = rows 12,000..14,999`, giving exact 80%/20% of the 15,000-row span and putting **all 8 days of partial Nov 2024 inside Test**, which matches realistic deployment!).
  - Confirm `dev` and `test` have all 5 classes represented **using a read-only count assertion only** — do NOT tune cutoff date to optimize class balance or test score.
  - Explicitly note in `split_summary.json` that because the dataset has **no monthly drift** (`V = 0.0247`), a future-time test assesses temporal stability rather than seasonal shift, and does **NOT** evaluate unseen-location generalization.

---

## 3. The 24-Hour Gap (48 Global Rows)

- **Assignment requirement (pp. 2–3):** `24-hour gap = 48 observations` **only if 30-min frequency is verified**.
- **Verified dataset reality:** **100% verified on the global timeline** (`14,999 / 14,999` consecutive diffs = exact `30.0 min`, `0` missing slots). **FALSE within individual sensors** (median `630 min`; `3.32%` are `30 min`).
- **Auditor recommendation:** Enforce the **48-row gap strictly on the globally timestamp-sorted axis** for both `[DEV | 48-row GAP | TEST]` and every fold of `TimeSeriesSplit`. Verify programmatically that `min(val_ts) - max(train_ts) == pd.Timedelta(hours=24) + pd.Timedelta(minutes=30)` (i.e., exactly `48` full excluded 30-min slots between them: `48 × 30 min = 24 h` gap span, last train + 49 steps = first val!).

---

## 4. Two Contradictory StratifiedKFold Requirements (`10×3` vs `5` folds)

- **Assignment conflict (NOT silently resolved):**
  - **Step 6 (p. 3):** *"If following the diagram, use 10 folds × 3 repetitions (30 fold evaluations)."* → outputs `splits_stratified.{csv,json}`, `stratified_class_counts.csv`, `stratified_cv_config.json`.
  - **Step 11.1 (p. 5):** *"Use StratifiedKFold with 5 folds."*
- **Auditor recommendation:** Confirm with instructor. If no answer arrives before implementation:
  - Generate **Step 6's `10×3` (`RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)`)** as the canonical Phase 3 `splits_stratified.*` artifacts (richer variance estimate, especially for minority `Heat_Stress` ~4% ≈ 480 dev rows → ~48 val rows/fold vs ~96/fold at 5-fold), **AND** keep `5-fold StratifiedKFold` cleanly supported as a *separate clearly-named* config (`splits_stratified_5f.*`) if required strictly for Step 11.1 runtime parity. Never mix or overwrite the two!

---

## 5. TimeSeriesSplit (5 Folds, Expanding Window, 48-Row Gap)

- **Assignment requirement (Step 7, p. 3):** Sort `DEVELOPMENT` chronologically, `n_splits=5`, `gap=48`, expanding training window, gap rows excluded from both train and val, inspect class counts without breaking order.
- **Auditor recommendation:**
  - Use `sklearn.model_selection.TimeSeriesSplit(n_splits=5, gap=48)` directly on the sorted `dev` rows (`11,952` rows → each fold validation block ≈ `1,992` rows ≈ `41.5 days`, covering ~995 full diurnal cycles and ~80 `Heat_Stress` events per fold!).
  - Explicitly verify `train_row_ids`, `gap_row_ids`, and `val_row_ids` are **pairwise disjoint** for every fold, `len(gap_row_ids) == 48`, `max(train_ts) < min(gap_ts) <= max(gap_ts) < min(val_ts)`, and **all 5 target classes exist in every fold's train and val sets**.
  - Record exact boundary timestamps in `temporal_fold_summary.csv`.

---

## 6. Invalid Geographical GroupKFold Option (`field_zone`, `sensor_node_id`, coords)

- **Assignment conflict:**
  - **Step 8 rule 27 (p. 4):** *"If no reliable independent groups exist, do not fabricate them. Submit diagnostics and explain why spatial GroupKFold is not valid for this dataset."*
  - **Step 11.1 (p. 5):** Lists `GroupKFold by sensor_node_id` and `GroupKFold by field_zone` as required strategies #3 and #4.
- **Verified evidence (audit-confirmed):** `0/30` fixed-location sensors, `30/30` sensors in all `5` zones, `10/10` zone bbox overlaps, `435/435` sensor bbox overlaps, `field_zone` ANOVA `p = 0.10–0.95`, `sensor_node_id` ANOVA `p = 0.46–0.94`, `|r(lat)|, |r(lon)| < 0.02`.
- **Auditor recommendation:** **Reject geographical `GroupKFold` as a valid spatial holdout.** Do NOT claim unseen-site generalization. Document this decision in `spatial_cv_config.json` + updated `docs/spatial_group_decision.md` (with relative links per Issue L1).

---

## 7. Supplementary Non-Spatial Sensor-ID Isolation Stress Test

- **Auditor recommendation (ONLY if instructor insists on Step 11.1 entries #3–#4):**
  - Run `GroupKFold(n_splits=5)` by `sensor_node_id` (`6` sensors / ~`2,390` rows held out per fold) and optionally by `field_zone` (`1` zone / ~`2,390` rows held out per fold) **strictly labeled**: `"Non-Spatial ID-Isolation Stress Test (NOT valid geographical validation)"`.
  - Keep those files clearly segregated (e.g., `splits_id_isolation_sensor.*`) or flagged `is_valid_spatial_cv: false` inside `spatial_cv_config.json`.
  - Note beforehand that because `sensor_node_id` and `field_zone` are randomized with identical distributions, their CV metrics are expected to closely match random `StratifiedKFold` (a useful diagnostic sanity check!).

---

## 8. Prevention of Temporal and Target Leakage in Phases 3–4

1. **Strict fold isolation:** Use `sklearn.pipeline.Pipeline` (or `imblearn.pipeline.Pipeline` only if resampling train folds) so scalers, imputers, encoders, outlier clippers, feature selectors, PCA, and class weights are **fitted inside each fold's training rows only**.
2. **Causal feature construction:** Any temporal feature (`hour_sin`, `hour_cos`, `lag_1`, `lag_2`, past rolling stats) must be verified with a **future-perturbation unit test**: altering rows `t+1..N` must produce bit-identical features for rows `0..t`. Note our audit discovery **H1**: once `hour_sin`/`hour_cos` are included, expect global `lag_1`/`lag_2` to add near-zero incremental predictive gain (because deseasonalized residuals are near-IID!).
3. **Never re-introduce excluded columns:** Assert `{"irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"}` and `row_id`/`timestamp` never enter model feature matrix `X`.
4. **Prevent test peeking:** Lock `test_index.csv` until Part 2 Step B. Automated test must assert `set(test_row_ids).isdisjoint(cv_row_ids)`.
5. **Pre-Phase-3 housekeeping (optional before running Phase 3):** Fix Issue **H1** (cyclostationarity note), **H2** (6 vs 9 boundary convention), **L1** (relative links), **M1** (typed companion CSVs), **M3** (`"<1e-300"`), **M4** (`evapotranspiration_mm` daily-rate note), **M5** (value-level unit tests), and **M7** (pin non-dev `wrapt`).
