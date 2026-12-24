# Phase 3 Pre-Implementation Review — Splits & Cross-Validation Design

**Status:** **Phase 3 WORKING DECISIONS DOCUMENTED — EXECUTION STILL GATED** — Working methodological decisions (`h=0`, primary `10×3` Stratified CV, complementary `TimeSeriesSplit(5, gap=48)`, no geographic `GroupKFold`, `random_seed=42`) are recorded in [phase3_decision_report.md](phase3_decision_report.md) *(project working baseline, NOT fabricated instructor approval)*. No split indices, CV folds, predictive features, pipelines, or models have been created.  
**Authorization Gate:** Executing `src/phase3_build_splits.py` to generate final split files must wait until explicit execution settings (`dev_test_rule`, `stratified_mode`, `spatial_stress_test_mode`) are confirmed.

**Documentation-Only Correction Recorded (Prior to Review):**
- Updated `UNRESOLVED_AMBIGUITIES` item `A3` in [src/config.py](../src/config.py) and [data/processed/dataset_manifest.json](../data/processed/dataset_manifest.json), replacing `"(modulo 9 rounding-boundary rows)"` with `"(modulo 6 strict-rule and 9 mixed-rule 2-decimal rounding-boundary exceptions; 15 unique boundary rows total)"`. Target labels, `row_id`s, and historical analysis results were NOT modified.

---

## 1. Phase 3 Requirements Mapped to Planned Implementation & Outputs

Source of truth: [Detailled workfolw_Part1_Mini project.pdf](../instructions/Detailled%20workfolw_Part1_Mini%20project.pdf) (pp. 2–4, Step 5–8; p. 5, Step 11.1; p. 8, Mandatory Leakage Checks). *(Note: `instructions/project_requirements.pdf`, `instructions/All files_CSV.pdf`, and `Precision Agriculture Monitoring mini_project.pdf` remain absent and must be checked if supplied later.)*

| Assignment Step | Requirement | Planned Implementation | Expected Output File(s) & Required Schema |
|---|---|---|---|
| **Step 5** (p. 2) | Hold out final chronological test set separated by 24-hour gap before any model/feature decisions; CV inside `DEVELOPMENT` only | `build_dev_gap_test_partition()` in `src/phase3_build_splits.py` | `data/processed/dev_index.csv` (`row_id, timestamp, partition=development`)<br>`data/processed/gap_index.csv` (`row_id, timestamp, partition=gap`)<br>`data/processed/test_index.csv` (`row_id, timestamp, partition=test`)<br>`data/processed/split_summary.json` (split rule, date boundaries, row counts, gap size, dataset SHA/version, suitability note) |
| **Step 6** (p. 3) vs **Step 11.1** (p. 5) | Stratified K-Fold on `DEVELOPMENT` only (random-reference, exchangeable assumption — *not* future-prediction evaluation). Contradiction: `10×3` (Step 6) vs `5-fold` (Step 11.1) | `build_stratified_splits()` supporting explicit non-conflicting config(s) once clarified | `data/processed/splits_stratified.csv` (`repeat_id, fold_id, row_id, split`)<br>`data/processed/splits_stratified.json` (per repeat/fold `train_row_ids`, `validation_row_ids`)<br>`results/tables/stratified_class_counts.csv` (`repeat_id, fold_id, split, class, count, proportion`)<br>`data/processed/stratified_cv_config.json` (`n_splits, n_repeats, random_seeds, target_column, dataset_version`) |
| **Step 7** (p. 3) | Expanding-window `TimeSeriesSplit` on chronologically sorted `DEVELOPMENT` (`n_splits=5`, `gap=48` if 30-min verified); exclude gap from train & val; inspect class counts without forcing stratification | `build_temporal_splits()` in `src/phase3_build_splits.py` | `data/processed/splits_temporal.csv` (`fold_id, row_id, timestamp, split=train/gap/validation`)<br>`data/processed/splits_temporal.json` (per fold `train_row_ids, gap_row_ids, validation_row_ids`)<br>`results/tables/temporal_fold_summary.csv` (fold dates & row counts for train, gap, val)<br>`results/tables/temporal_class_counts.csv` (`fold_id, split, class, count, proportion`)<br>`data/processed/temporal_cv_config.json` (`n_splits=5, gap=48, timestamp_column, ordering_rule, dataset_version`) |
| **Step 8** (pp. 3–4) vs **Step 11.1** (p. 5) | Spatial `GroupKFold` investigation on `sensor_node_id` & `field_zone`. Rule 27: do NOT fabricate invalid spatial groups; submit diagnostics & decision | `evaluate_spatial_group_policy()` in `src/phase3_build_splits.py` | `results/tables/spatial_diagnostics.csv` *(already generated in Phase 2)*<br>`docs/spatial_group_decision.md` *(updated with Phase 3 gate decision)*<br>`data/processed/spatial_cv_config.json` (group decision, validity flag, grouping column, dataset version)<br>*Conditional (only if instructor confirms stress test):* segregated `splits_spatial.*` / `splits_id_isolation_*.{csv,json}` explicitly flagged non-spatial |

---

## 2. Proposed Chronological Development / Gap / Final-Test Architecture (Step 5)

- **Mandatory structure:**
  `[ DEVELOPMENT DATA ] → [ 24-hour GAP (48 global rows) ] → [ FINAL TEST ]`
- **Ordering rule:** Sort `data_clean.csv` strictly by parsed `timestamp` ascending (verified 100% monotonic & unique in Phase 2; `row_id` preserves original order identically).
- **Candidate split options (AWAITING EXPLICIT SELECTION — not silently chosen):**

| Candidate Option | Dev Rows (Date Span) | Gap Rows | Test Rows (Date Span) | Notes |
|---|---|---|---|---|
| **Option A — 80% / 20% of non-gap (`ratio:0.80` in code)** | `11,962` (`2024-01-01 00:00` → `2024-09-06 04:30`) | `48` (`2024-09-06 05:00` → `2024-09-07 04:30`) | `2,990` (`2024-09-07 05:00` → `2024-11-08 11:30`) | Matches `n_dev = round((15000 - 48) * 0.80) = 11,962` in [src/phase3_build_splits.py](../src/phase3_build_splits.py); `test_start - dev_end = 24h 30m` |
| **Option A (alt) — Fixed `3,000` test rows** | `11,952` (`2024-01-01 00:00` → `2024-09-05 23:30`) | `48` (`2024-09-06 00:00` → `2024-09-06 23:30`) | `3,000` (`2024-09-07 00:00` → `2024-11-08 11:30`) | Earlier draft misstated these dates by +1 day; exact midnight-aligned `cutoff:2024-09-05 23:30:00` |
| **Option B — 75% / 25% aligned** | `11,202` (`2024-01-01 00:00` → `2024-08-21 08:30`, 233.4 days) | `48` | `3,750` (`2024-08-22 09:00` → `2024-11-08 11:30`, 78.1 days) | Larger final test set (~151 `Heat_Stress` samples vs ~121 in Option A) |
| **Option C — Calendar cutoff** | e.g., `2024-01-01` → `2024-08-31` (`11,712` rows) | `48` (`2024-09-01`) | `2024-09-02` → `2024-11-08` (`3,240` rows) | Clean month-boundary cut (`Sep–Nov` held out) |

- **Fixed-test suitability across validation objectives (required by Step 5):**
  - **Future-time evaluation:** Suitable as a chronological holdout **given zero monthly drift** was observed (`V = 0.0247`), though it tests stability over the Sept–Nov period only (not unseen seasons).
  - **Random/Stratified evaluation:** Valid only as an untouched chronological holdout benchmark; exchangeable StratifiedKFold CV inside `DEVELOPMENT` evaluates a *different* question than a chronological final test.
  - **New-location (spatial) evaluation:** **NOT suitable** for testing unseen geographical locations, because both `DEVELOPMENT` and `FINAL TEST` contain all 30 sensors and all 5 overlapping field zones across the same bounding box.

---

## 3. Proposed StratifiedKFold Configurations (Step 6 vs Step 11.1)

The assignment contains an explicit internal contradiction that **must NOT be silently resolved**:
- **Track 1 — Step 6 specification (p. 3):** `RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)` → `30` fold evaluations (`90%` train / `10%` val per fold; ~`48` `Heat_Stress` validation samples/fold under an 80% dev split).
- **Track 2 — Step 11.1 specification (p. 5):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` → `5` fold evaluations (`80%` train / `20%` val per fold; ~`96` `Heat_Stress` validation samples/fold under an 80% dev split).

**Pre-implementation handling plan:**
- **Do NOT silently drop either configuration or merge them into one ambiguous file.**
- Upon instructor/user confirmation of which configuration is authoritative (or whether **both** should be produced separately for traceability):
  - Canonical `splits_stratified.{csv,json}`, `stratified_class_counts.csv`, `stratified_cv_config.json` will match the confirmed primary rule.
  - If Step 11.1 requires 5-fold benchmarking while Step 6 requires `10×3` files, the secondary split set will be saved under an explicit non-colliding filename (e.g., `splits_stratified_5f.{csv,json}`, `stratified_5f_cv_config.json`) so Phase 4 models are always compared on **identical fold indices** within each strategy.
- **Methodological caveat:** StratifiedKFold breaks chronological order and places adjacent 30-min diurnal observations into train and validation; it serves strictly as an exchangeable random-split reference, never as future forecasting evidence.

---

## 4. TimeSeriesSplit Design & Conditions for the 48-Row Gap (Step 7)

- **Configuration:** Expanding-window `TimeSeriesSplit(n_splits=5, gap=48)` applied strictly to `DEVELOPMENT` sorted ascending by `timestamp`.
- **Mathematical validity conditions for `gap = 48`:**
  1. **Global regular 30-min timeline ONLY:** Phase 2 verified `14,999 / 14,999` global consecutive intervals = `30.0 min` (`0` missing slots). Thus `48` excluded global rows = exactly `24.0 hours` (`min(val_ts) - max(train_ts) == 24h 30min`).
  2. **Within-sensor caveat:** Individual sensor intervals have median `630 min` (`3.32%` are 30 min). `gap = 48` is therefore strictly a **global temporal buffer** across all nodes, not a per-sensor buffer.
  3. **Forecasting horizon interaction (CRITICAL):** Under concurrent classification ($X_t \to y_t$) or lag-based features up to `≤ 24 h`, `gap = 48` prevents diurnal overlap across the boundary. **If the instructor specifies a future forecasting horizon $h > 48$ steps ($> 24\text{ h}$) or rolling windows $> 48$ steps**, then `gap` MUST satisfy $\text{gap} \ge \max(48, h + \text{window}_{\text{lookback}})$ to prevent target/feature boundary leakage!
- **Per-fold verification:**
  - Gap rows are stored explicitly in `splits_temporal.csv` (`split="gap"`) and `splits_temporal.json` (`gap_row_ids`) and **strictly excluded** from both `train` and `validation`.
  - Class counts are inspected per fold in `temporal_class_counts.csv` (without forcing stratification or reordering timestamps) to confirm all 5 target classes appear in every fold's training and validation windows.

---

## 5. GroupKFold Requirements & Why Geographical Spatial Validation Is Unsupported (Step 8 vs Step 11.1)

- **Verified Phase 2 evidence ([spatial_group_decision.md](spatial_group_decision.md), [spatial_diagnostics.csv](../results/tables/spatial_diagnostics.csv)):**
  - `0 / 30` sensors have constant coordinates (`lat_std ≈ 0.67–0.72°`, `lon_std ≈ 0.50–0.54°`).
  - `30 / 30` sensors appear in all `5` zones (`χ² = 140.478, p = 0.0607, Cramér's V = 0.0484`).
  - `10 / 10` zone bounding boxes and `435 / 435` sensor bounding boxes overlap completely (`~266.8 × 195.75 km`).
  - Independent environmental ANOVA shows zero zone/sensor spatial separation (`field_zone p = 0.10–0.95`, `sensor_node_id p = 0.46–0.94`, `|r(lat)|, |r(lon)| < 0.02`).
- **Why geographical spatial validation is unsupported:** Holding out a `sensor_node_id` or `field_zone` does **not** hold out a physical microclimate, soil region, or coordinate sub-domain. Furthermore, holding out a `field_zone` keeps all `30` sensors in both train and validation.
- **Step 8 Rule 27 vs Step 11.1 Conflict:**
  - *Primary recommendation (per Step 8 rule 27):* Do **NOT** fabricate spatial groups; record the evidence-based rejection in `spatial_cv_config.json` (`is_valid_spatial_cv: false`) and `docs/spatial_group_decision.md`.
  - *Optional supplementary stress test (ONLY if instructor insists on Step 11.1 strategies #3 and #4):* Generate `GroupKFold(n_splits=5)` on `sensor_node_id` (and/or `field_zone`) inside `DEVELOPMENT` saved under explicit non-spatial warning flags (`"Non-Spatial ID-Isolation Stress Test — NOT valid geographical holdout"`).

---

## 6. Complete Leakage-Prevention Strategy (Phases 3–4 Boundary)

1. **Raw & Phase 1–2 immutability:** `data_clean.csv` (`15,000 × 25`) and raw CSV (`SHA-256: f7129d10...beba2`) are read-only inputs to Phase 3.
2. **Test-set isolation:** `test_index.csv` is quarantined at creation; automated tests guarantee `test_row_ids` never appear in any CV CSV/JSON, and Phase 3 code never reads `environmental_condition` on test rows to tune split boundaries.
3. **Actuation leakage lock:** `irrigation_status`, `irrigation_amount_l`, and `water_flow_rate_l_min` remain permanently isolated in `excluded_irrigation_leakage_audit.csv`.
4. **Identifier exclusion:** `row_id` and raw `timestamp` are join/ordering keys ONLY and must never enter any future predictive feature matrix `X`.
5. **Deterministic rule transparency:** `soil_moisture_pct`, `air_temperature_c`, and `relative_humidity_pct` remain in `data_clean.csv` with explicit framing warnings so concurrent rule recovery is never misrepresented as genuine future prediction.
6. **Cyclostationarity & sensor-lag safeguard:** Because deseasonalized short-lag residual AC is `|r| <= 0.012` and within-sensor intervals average `898.35 min` (`median 630 min`), Phase 3 must NOT assume within-sensor lag-1 equals 30 min, and any global lags in Phase 4 must respect fold gaps.
7. **In-fold fit rule (enforced in Phase 4):** Imputers, scalers, encoders, outlier clippers, PCA/selectors, and resampling (`SMOTE`/weights) will fit strictly on fold training `row_id`s inside `Pipeline` objects—never on full `DEVELOPMENT` or validation/test rows.

---

## 7. Required Phase 3 Validation Tests & Expected Invariants (`tests/test_phase3.py`)

Every Phase 3 test must pass before Phase 4 begins:
1. **Partition completeness & disjointness:** `dev_row_ids ∩ gap_row_ids = ∅`, `dev ∩ test = ∅`, `gap ∩ test = ∅`, and `|dev| + |gap| + |test| == 15,000` (`set == {0..14999}`).
2. **Strict chronological partition order & 24h gap:** `max(dev_ts) < min(gap_ts) <= max(gap_ts) < min(test_ts)`, `len(gap) == 48`, and `min(test_ts) - max(dev_ts) == 24h 30min`.
3. **Zero test or gap leakage into CV:** Every `row_id` in `splits_stratified.*`, `splits_temporal.*`, and any optional ID-isolation file is strictly a subset of `dev_row_ids`.
4. **Stratified invariants:** Within every `(repeat_id, fold_id)`, `train ∩ val = ∅`, `train ∪ val == dev`, every dev `row_id` appears in `validation` **exactly once per repeat**, and fold class proportions match `dev` proportions within `±1` sample rounding tolerance.
5. **TimeSeriesSplit invariants:** Within every `fold_id ∈ {1..5}`, `train`, `gap`, and `val` are pairwise disjoint, `len(gap) == 48`, `max(train_ts) < min(gap_ts) <= max(gap_ts) < min(val_ts)`, `min(val_ts) - max(train_ts) == 24h 30min`, training sets expand monotonically (`len(train_k) < len(train_{k+1})`), and all 5 classes exist in every fold's `train` and `val`.
6. **Spatial policy invariant:** `spatial_cv_config.json` explicitly flags `is_valid_spatial_cv == False`; if ID-isolation stress folds are generated, `train_group_ids ∩ val_group_ids == ∅` in every fold.
7. **Schema & Phase 1–2 preservation:** Verify exact required CSV/JSON columns, raw SHA-256 unchanged, Phase 1–2 deliverables unaltered, and zero Phase 4/model artifacts created.

---

## 8. Dependencies & Required Project Files for Phase 3

- **Current `.venv` (`Python 3.14.3`):** `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `statsmodels==0.15.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `pytest==9.2.0`, `wrapt==2.5.2` (zero pre-release pins).
- **Additional Phase 3 dependency (installed in `.venv`):** `scikit-learn==1.10.0` (`StratifiedKFold`, `RepeatedStratifiedKFold`, `TimeSeriesSplit`, `GroupKFold`), frozen in `requirements.txt`.
- **Files to read (inputs):** `src/config.py`, `data/processed/data_clean.csv`, `data/processed/data_metadata.csv`, `data/processed/dataset_manifest.json`.
- **Files to create/update (ONLY after Phase 3 approval):**
  - `src/phase3_build_splits.py` (split generation + invariant verification)
  - `tests/test_phase3.py`
  - `data/processed/dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`
  - `data/processed/splits_stratified.{csv,json}`, `stratified_cv_config.json`, `results/tables/stratified_class_counts.csv` (+ optional `*_5f.*` if both kept)
  - `data/processed/splits_temporal.{csv,json}`, `temporal_cv_config.json`, `results/tables/temporal_fold_summary.csv`, `results/tables/temporal_class_counts.csv`
  - `data/processed/spatial_cv_config.json` (+ optional segregated ID-isolation files if approved)
  - `results/reports/phase3_verification_report.md`

---

## 9. Unresolved Questions Requiring Clarification Before Phase 3

1. **A1 — StratifiedKFold:** Use **10 folds × 3 repeats** (Step 6, p. 3), **5 folds** (Step 11.1, p. 5), or generate **both** separately (`splits_stratified.*` for `10×3` and `splits_stratified_5f.*` for `5-fold`)?
2. **A2 — Dev / Final-Test Ratio:** Which chronological split cutoff should Step 5 use (e.g., **Option A: 80% dev / 48-row gap / 20% test**, Option B: 75%/25%, or a specific calendar date)?
3. **A3 — Task Framing & Horizon:** Is the objective **concurrent classification ($X_t \to y_t$)** or **future forecasting ($X_{\le t} \to y_{t+h}$)** (and if forecasting, what exact horizon *h* — so `gap >= max(48, h)` can be enforced)? Also confirm `"PM2.5"` (`A7`) is a leftover template typo for `environmental_condition`.
4. **A4 — Spatial GroupKFold Policy:** Omit `splits_spatial.*` strictly per Step 8 rule 27, OR also generate GroupKFold by `sensor_node_id` (and `field_zone`) labeled strictly as a **non-spatial ID-isolation stress test** per Step 11.1?
5. **A6 / A5 / A8 (Downstream Phase 4 / Part 2 context):** Are `instructions/project_requirements.pdf`, `instructions/All files_CSV.pdf`, or `Precision Agriculture Monitoring mini_project.pdf` available (containing assigned candidate models, CSV schema authority, and clarifying `14 Janvier 2026` vs `24 December 2026`)?

---

## 10. Phase 3 GO / NO-GO Checklist

| Gate Item | Status | Notes |
|---|---|---|
| Raw dataset integrity (`SHA-256` verified) | **PASS** | Unchanged baseline |
| Phase 1 deliverables & `29` audit-corrected checks | **PASS** | `data_clean.csv` leak-free; `CD-10` = 22 predictors; `A3` wording harmonized |
| Phase 2 temporal, spatial, cyclostationarity & lead-lag checks | **PASS** | Verified global 30-min axis, irregular sensor axis, invalid spatial groups |
| Phase 3–4 artifacts absent (clean boundary) | **PASS** | Zero split, fold, feature, or model files exist |
| Dev / Test split ratio confirmed (**A2**) | **WORKING DECISION** | `ratio:0.80` (`11,962 / 48 / 2,990`); Step 5 omits ratio — awaiting execution authorization |
| StratifiedKFold `10×3` vs `5-fold` policy confirmed (**A1**) | **WORKING DECISION** | Primary = `10×3` (Step 6); Step 11.1 `5-fold` preserved separately |
| Prediction horizon / gap sufficiency confirmed (**A3**) | **WORKING DECISION** | `h = 0` concurrent classification; `gap = 48`; optional `lookback_window_steps = 0` inactive in raw-feature Phase 3 |
| Spatial GroupKFold vs stress-test policy confirmed (**A4**) | **WORKING DECISION** | Geographic `GroupKFold` rejected; `spatial_stress_test_mode = "none"` |

**Overall Pre-Implementation Gate:** **NO-GO for final split generation until explicit execution authorization is granted.** *(All working decisions above remain pending official instructor confirmation.)*
