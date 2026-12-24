# Independent Scientific Audit — Phases 1 and 2

**Role:** Independent Senior Data Scientist & ML Auditor  
**Audit Date:** 2026-12-24  
**Scope:** Read-only verification of Phase 1 & Phase 2 code, data, statistics, figures, tests, and documentation.  
**Mutations Performed:** **NONE** (raw data, processed data, tables, figures, source code, tests, and prior reports were NOT modified).  
**Companion Deliverables:** [audit_issues_and_corrections.md](audit_issues_and_corrections.md) | [phase3_readiness_recommendations.md](phase3_readiness_recommendations.md)

---

## 1. Executive Verdict

**PASS WITH METHODOLOGICAL & DOCUMENTATION FINDINGS (0 Critical, 2 High, 7 Medium, 4 Low).**

The core data integrity, leakage isolation, `row_id` tracking, exact time-axis checks, spatial rejection evidence, and **lead-lag sign convention & leakage flags** are **mathematically correct and independently reproduced**. No data corruption, no target leakage into `data_clean.csv`, no fabricated observations/groups, and no premature Phase 3/modelling artifacts were found.

However, the audit uncovered **two High-priority scientific nuances** that must be corrected in interpretation/documentation before modelling:
1. **Cyclostationarity omitted in Phase 2 narrative:** The 6 diurnal series pass ADF & KPSS only because bounded deterministic 24-hour cycles lack unit roots and long-term drift — **not** because they have constant conditional mean. Once the 48 half-hour slot means are removed, residual lag-1 autocorrelation collapses to `|r| ≤ 0.012` (pure noise!).
2. **Target-rule boundary count depends on inequality convention:** Testing strict (`<35, >34, >85, <32, <70`) gives **6** mismatches (`row_id`s `1183, 1491, 2118, 7586, 10711, 10929`); testing the script's mixed convention (`<=35, >=34, >=85, <=32, <=70`) gives **9** mismatches (`264, 1888, 1940, 6123, 6646, 7706, 7823, 8713, 9383`). All `15` lie on exact 2-decimal rounding boundaries — proving the generator evaluated thresholds **before rounding**.

---

## 2. Independent Verification — Phase 1

All checks were recomputed independently from `data/raw/precision_agriculture_dataset.csv`:

| Check | Independent Result | Matches Deliverable? |
|---|---|---|
| Raw SHA-256 | `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2` | **YES** (exact) |
| Raw byte size / shape | `3,254,959` bytes / `15,000 × 32` | **YES** (exact) |
| `data_clean.csv` shape / nulls | `15,000 × 25` / `0` NaNs | **YES** (exact) |
| `data_metadata.csv` shape / nulls | `15,000 × 7` / `0` NaNs | **YES** (exact) |
| `excluded_irrigation_leakage_audit.csv` | `15,000 × 10` / `0` NaNs | **YES** (exact) |
| `row_id` integrity | Sequential `0..14999`, identical across all 3 processed CSVs | **YES** (exact) |
| Irrigation leakage exclusion | `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` absent from `data_clean` and `data_metadata` | **YES** (exact) |
| Rule raw inputs preserved | `air_temperature_c`, `relative_humidity_pct`, `soil_moisture_pct` bit-identical to raw | **YES** (exact) |
| `Exploratory_Data.csv` values | Max abs diff across mean/std/min/max/median/skew = `4.93e-7` (rounding only) | **YES** (exact) |
| `correlation_matrix_pearson.csv` | `24 × 24`, symmetric, diagonal = `1.0`, max diff vs raw = `5.00e-7` | **YES** (exact) |
| Target-rule cascade | `6` strict mismatches vs `9` mixed-inequality mismatches (all on 2-decimal boundaries) | **Partial — see Issue H2** |
| Existing test suite | `.venv\Scripts\pytest.exe -v` → **`24 passed in 12.12s`** | **YES** (note test depth gap M5) |

### Additional Phase 1 Physical Plausibility Finding (Missed by `DOMAIN_RULES`)
- `evapotranspiration_mm`: `min = 0.0`, `mean = 1.976`, `max = 5.37`. Summing 48 half-hour rows for `2024-01-01` gives **`97.08 mm/day`** (realistic daily agricultural ET₀ is `~3–8 mm/day`). These values look like daily-rate ET₀ values placed on each 30-min timestamp rather than half-hourly accumulation. `DOMAIN_RULES` checked `[0, 50]` per row and passed without flagging the integrated daily total (**Issue M4**).

---

## 3. Independent Verification — Phase 2

### A. Temporal Structure
- Independently confirmed global axis (`2024-01-01 00:00:00` → `2024-11-08 11:30:00`) is strictly increasing, `0` duplicate timestamps, `0` missing 30-min slots (`14,999 / 14,999` consecutive diffs = `30.0 min`).
- Independently verified `per_sensor_intervals.csv` (spot-checked `SN_001`: `n_obs = 501`, median = `600.0 min`, max = `6,840.0 min` — exact match). Confirmed global 30-min spacing is **never** conflated with irregular within-sensor spacing (`3.32%` are 30 min; median `630 min`).
- No artificial rows were created.

### B. Spatial Validity
- Independently confirmed `sensor_zone_cross_tab.csv` matches `pd.crosstab` verbatim (`χ² = 140.4780`, `p = 0.0607`, `Cramér's V = 0.0484`).
- **Additional independent check (not in Phase 2 script):** One-way ANOVA of environmental variables across `field_zone` and `sensor_node_id`, plus Pearson correlation with `latitude`/`longitude`:

| Variable | `field_zone` ANOVA `p` | `sensor_node_id` ANOVA `p` | `r(lat)` | `r(lon)` |
|---|---:|---:|---:|---:|
| `air_temperature_c` | `0.1972` | `0.9167` | `-0.0067` | `-0.0107` |
| `relative_humidity_pct` | `0.1034` | `0.5317` | `+0.0025` | `+0.0101` |
| `soil_moisture_pct` | `0.9471` | `0.4575` | `+0.0034` | `+0.0062` |
| `nitrogen_mg_kg` | `0.2886` | `0.9172` | `+0.0121` | `+0.0159` |
| `rainfall_mm` | `0.8866` | `0.9412` | `-0.0197` | `+0.0105` |

- **Additional non-parametric check of `sensor_status`** (because `battery_level_pct` is heavily clipped with 1,266 values at `100.0`): Kruskal–Wallis confirms decoupling — battery `H = 0.6700, p = 0.7153`; RSSI `H = 0.1715, p = 0.9178` (**Issue L2**).
- **Verdict:** Evidence **overwhelmingly supports** rejecting geographical `GroupKFold`. However, note that `p = 0.0607` on the sensor×zone χ² test represents *failure to reject independence*, not mathematical proof of independence (**Issue M2**).

### C. Statistical Tests & Critical Cyclostationarity Check
Independently recomputed ADF, KPSS, and Ljung–Box (`lag=48`) on `air_temperature_c` and `soil_moisture_pct` — **exact match to every reported decimal**:
- `air_temperature_c`: ADF = `-16.9331`, KPSS = `0.0160`, LB(48) = `258,048.125`.
- `soil_moisture_pct`: ADF = `-123.1231`, KPSS = `0.0950`, LB(48) = `49.920`.

**Independent Deseasonalization Audit (subtracting the 48 half-hour slot means):**

| Variable | Diurnal Mean Range | Raw `lag1` / `lag48` | Deseasonalized Resid `lag1` / `lag2` / `lag48` |
|---|---:|---:|---:|
| `air_temperature_c` | `12.35 °C` | `+0.837` / `+0.848` | **`-0.0019` / `-0.0012` / `-0.0216`** |
| `relative_humidity_pct` | `30.11 %` | `+0.682` / `+0.693` | **`+0.0022` / `-0.0061` / `-0.0029`** |
| `soil_temperature_c` | `12.23 °C` | `+0.777` / `+0.788` | **`+0.0038` / `-0.0020` / `-0.0059`** |
| `solar_radiation_w_m2` | `721.79 W/m²` | `+0.921` / `+0.947` | **`-0.0017` / `+0.0102` / `-0.0371`** |
| `light_intensity_lux` | `72,007.74 lux` | `+0.902` / `+0.927` | **`-0.0057` / `+0.0094` / `-0.0246`** |
| `evapotranspiration_mm` | `3.59 mm` | `+0.936` / `+0.954` | **`+0.0118` / `+0.0035` / `-0.0239`** |
| `leaf_wetness_pct` | `18.37 %` | `+0.280` / `+0.276` | **`-0.0035` / `-0.0061` / `-0.0172`** |
| `soil_moisture_pct` | `4.15 %` | `-0.005` / `+0.007` | **`-0.0052` / `-0.0015` / `+0.0041`** |

**Critical scientific interpretation:** The 6 strongly autocorrelated variables are **cyclostationary = deterministic 24-hour curve + IID noise**. Once time-of-day is accounted for, short-term lags carry virtually **zero autoregressive signal**. (See **Issue H1**.)

**Target autocorrelation caveat (Issue M2):** Binary indicators show `Heat_Stress` lag-1 AC = `+0.1424`, `High_Humidity` lag-1 AC = `+0.1443`, `Dry_Stress` lag-1 AC = `+0.0053`. Thus the hourly χ² test violates the strict IID assumption (inflating the test statistic somewhat), though the large effect size (`Cramér's V = 0.3150`) clearly reflects real diurnal structure.

### D. Lead-Lag Analysis — Highest-Priority Mathematical Audit

**Source code inspected (`src/phase2_temporal_spatial.py`):**
```python
x_shifted = work[var_x].shift(-k)
```
In `pandas`:
- `.shift(+m)` pushes values **down** by `m` rows → index `t` receives `X[t - m]`.
- `.shift(-m)` pulls values **up** by `m` rows → index `t` receives `X[t + m]`.
- Therefore `.shift(-k)` puts **`X_{t+k}`** aligned with **`Y_t`**:
  - **`k < 0` (`-12..-1`):** `shift(+|k|)` ⇒ `corr(X_{t-|k|}, Y_t)` — **PAST-TO-PRESENT** (`X` precedes `Y`).
  - **`k = 0`:** `shift(0)` ⇒ `corr(X_t, Y_t)` — **CONTEMPORANEOUS**.
  - **`k > 0` (`+1..+12`):** `shift(-k)` ⇒ `corr(X_{t+k}, Y_t)` — **FUTURE-TO-PRESENT** (**LOOK-AHEAD LEAKAGE**).

**Hand-Verifiable Impulse Toy Example (`Y_t = X_{t-1}`, i.e., `X` strictly leads `Y` by 1 step):**
- `X = [0, 1, 0, 0, 0, 0]` (pulse at `t = 1`)
- `Y = [0, 0, 1, 0, 0, 0]` (pulse at `t = 2`)

| `k` | `shift(-k)` | Aligned `X_{t+k}` | Aligned `Y_t` | `n` | Pearson `r` | Direction |
|---:|---:|---|---|---:|---:|---|
| `-2` | `shift(+2)` | `[0, 1, 0, 0]` | `[1, 0, 0, 0]` | 4 | `-0.3333` | Past-to-present |
| **`-1`** | **`shift(+1)`** | **`[0, 1, 0, 0, 0]`** | **`[0, 1, 0, 0, 0]`** | **5** | **`+1.0000`** | **Past-to-present (TRUE LEAD!)** |
| `0` | `shift(0)` | `[0, 1, 0, 0, 0, 0]` | `[0, 0, 1, 0, 0, 0]` | 6 | `-0.2000` | Contemporaneous |
| `+1` | `shift(-1)` | `[1, 0, 0, 0, 0]` | `[0, 0, 1, 0, 0]` | 5 | `-0.2500` | Future-to-present (leakage) |
| `+2` | `shift(-2)` | `[0, 0, 0, 0]` | `[0, 0, 1, 0]` | 4 | `NaN` (const) | Future-to-present (leakage) |

**Full Independent Recomputation of `lead_lag_analysis.csv`:**
- All **`325 / 325`** rows recomputed independently: **`max |r_diff| = 5.00e-7`**, **`0` mismatches**, **`0` sample-size mismatches**.
- All **`156`** positive-lag rows (`k = +1..+12`) are **correctly** flagged `future_lookahead_leakage_flag = True`.
- **Phase-lock asymmetry check:** `solar → T` (`k=-1: +0.8055`, `k=+1: +0.8047`, diff `+0.0008`), `solar → ET` (diff `-0.0002`), `T → soil_T` (diff `-0.0002`). Diurnal variables peak simultaneously at `12:00–12:30` (`solar` & `ET` at `12:00`, `light`, `T`, `soil_T` at `12:30`) with virtually symmetric curves — **zero genuine multi-hour thermal inertia lag**.
- **Independent within-sensor lag-1 check** (irregular spacing, `n = 14,970`): `rain → SM` `r = -0.0133`, `T → Heat_Stress` `r = +0.0088`, `SM → Dry_Stress` `r = -0.0019` — confirms global and within-sensor behaviours are completely distinct and zero hidden sensor-level lag signal exists.

---

## 4. Reproducibility & Test Verification

- `.venv\Scripts\pytest.exe -v`: **`24 passed, 0 failed` in `12.12s`**.
- Raw dataset unchanged before/during/after audit.
- Zero Phase 3, split, feature-engineering, or modelling artifacts exist.
- See [audit_issues_and_corrections.md](audit_issues_and_corrections.md) for the complete issue table, severity ratings, test coverage gaps, dependency check (`wrapt==2.6.0.dev1`), and schema notes.
