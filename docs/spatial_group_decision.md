# Spatial Group Validation Decision (`spatial_group_decision.md`)

**Status:** Phase 2 Diagnostic Complete — **No valid geographical spatial group exists in this dataset.**  
**Scope Note:** This document reports objective diagnostics only. Phase 3 splits (`splits_spatial.*`) have **NOT** been created yet and await instructor clarification of the Step 8 vs Step 11.1 conflict.

---

## 1. Evidence Summary (Computed Dynamically from `data_clean.csv` + `data_metadata.csv`)

| Diagnostic Check | Result | Interpretation |
|---|---:|---|
| Distinct `sensor_node_id` values | `30` | Balanced (~453–553 obs/sensor) |
| Distinct `field_zone` values | `5` | Balanced (~2,924–3,055 obs/zone) |
| Sensors with constant `(latitude, longitude)` | **`0 / 30`** | Zero sensors occupy a fixed physical site |
| Sensors appearing in ALL 5 zones | **`30 / 30`** | Complete many-to-many mixing |
| Zones containing ALL 30 sensors | **`5 / 5`** | Zone holdout does NOT isolate sensor IDs |
| Sensor × Zone independence (χ² test) | χ² = `140.478`, p = `0.0607`, V = `0.0484` | Failure to reject independence (not proof of independence); negligible Cramér's V confirms minimal association |
| Zone bounding-box pairwise overlaps | **`10 / 10`** | 100% overlapping geographic envelopes |
| Sensor bounding-box pairwise overlaps | **`435 / 435`** | 100% overlapping geographic envelopes |
| Overall geographic extent | `~266.8 km × 195.75 km` | All sensors & zones span this full box |
| Unique exact `(latitude, longitude)` pairs | `15000 / 15,000` | Every row receives a distinct random point |
| Unique rounded `(lat, lon)` (2 dec / 1 dec) | `12683` / `475` | Rounding cannot recover fixed stations |
| `battery_level_pct` vs `sensor_status` (ANOVA / Kruskal) | F = `0.2637` (p = `0.7682`); H = `0.67` (p = `0.7153`) | Non-parametric Kruskal–Wallis confirms decoupling (`Low_Battery`: `4/49` `<25%`) |
| `signal_strength_dbm` vs `sensor_status` (ANOVA / Kruskal) | F = `0.1426` (p = `0.8671`); H = `0.1715` (p = `0.9178`) | Non-parametric Kruskal–Wallis confirms decoupling (`Weak_Signal`: `16/287` `<-90 dBm`) |

*(See supporting tables: [spatial_diagnostics.csv](../results/tables/spatial_diagnostics.csv) and [sensor_zone_cross_tab.csv](../results/tables/sensor_zone_cross_tab.csv); supporting figure: [spatial_overlap_map.png](../results/figures/spatial_overlap_map.png).)*

---

## 2. Distinction: Sensor Identity Isolation vs Geographical Spatial Validation

- **Genuine geographical spatial validation** tests whether a model trained at physical locations A, B, C generalizes to an unseen physical site D with distinct microclimate/soil properties. **Neither `sensor_node_id`, `field_zone`, nor rounded `(latitude, longitude)` satisfies this requirement** because all labels are spatially mixed across the exact same `~266.8 × 195.75 km` region.
- **Sensor ID isolation** (`GroupKFold` on `sensor_node_id`) merely verifies that a model does not memorize an arbitrary string ID. Because all 30 sensors share identical zone, crop, time, and coordinate distributions, holding out a `sensor_node_id` behaves statistically like a clustered random split rather than true unseen-site validation.
- **Zone ID isolation** (`GroupKFold` on `field_zone`) does **not** hold out any sensor IDs (all 30 sensors appear in both train and validation in every fold) and does **not** hold out any geographical area (10/10 overlapping bounding boxes).

---

## 3. Decision & Unresolved Assignment Conflict

- **Scientific recommendation (per Step 8, rule 27):** Do **NOT** fabricate spatial groups and do **NOT** claim spatial generalization in any report or presentation.
- **Unresolved conflict awaiting instructor confirmation:**
  - *Step 8 rule 27 (p. 4):* *"If no reliable independent groups exist, do not fabricate them. Submit diagnostics and explain why spatial GroupKFold is not valid for this dataset."*
  - *Step 11.1 (p. 5):* lists `GroupKFold by sensor_node_id` and `GroupKFold by field_zone` as validation strategies #3 and #4.
- If the instructor later requires GroupKFold runs for completeness, they must be explicitly labeled as **"Non-Spatial ID-Isolation Stress Tests (NOT valid geographical holdouts)"**.
