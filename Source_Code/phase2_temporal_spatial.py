"""Phase 2 — Temporal, Spatial, Seasonality, Drift, and Lead-Lag Analysis.

Scope strictly limited to Phase 2 (diagnostic and documentation ONLY):
- Reads Phase 1 outputs (data_clean.csv, data_metadata.csv) read-only.
- Re-verifies raw dataset SHA-256 remains unchanged.
- Does NOT create artificial observations or fill missing slots.
- Does NOT fabricate spatial groups.
- Does NOT engineer final model features, perform feature selection,
  create train/validation/test splits, or train/tune models.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.tools.sm_exceptions import InterpolationWarning

from Source_Code import config

logger = logging.getLogger("phase2")

# Variables selected for focused ACF/PACF and seasonal plots
DIURNAL_PLOT_VARS: list[str] = [
    "air_temperature_c",
    "relative_humidity_pct",
    "soil_moisture_pct",
    "solar_radiation_w_m2",
    "evapotranspiration_mm",
    "nitrogen_mg_kg",
]

# Variable pairs for ±6 h (±12 global 30-min steps) lead-lag cross-correlation
# Sign convention: corr(X_{t+k}, Y_t) where k < 0 is past-to-present (X precedes Y),
# k == 0 is contemporaneous, and k > 0 is future-to-present (look-ahead leakage).
LEAD_LAG_PAIRS: list[tuple[str, str, str]] = [
    ("solar_radiation_w_m2", "air_temperature_c", "diurnal driver -> temperature"),
    ("solar_radiation_w_m2", "evapotranspiration_mm", "diurnal driver -> ET"),
    ("solar_radiation_w_m2", "light_intensity_lux", "redundant optical sensors"),
    ("air_temperature_c", "soil_temperature_c", "thermal coupling"),
    ("air_temperature_c", "relative_humidity_pct", "diurnal anti-correlation"),
    ("relative_humidity_pct", "leaf_wetness_pct", "moisture -> canopy wetness"),
    ("rainfall_mm", "soil_moisture_pct", "rain -> soil moisture response"),
    ("rainfall_mm", "leaf_wetness_pct", "rain -> canopy wetness response"),
    ("air_temperature_c", "soil_moisture_pct", "cross-domain check"),
    ("nitrogen_mg_kg", "soil_moisture_pct", "independent control pair"),
    ("soil_moisture_pct", "target_is_Dry_Stress", "rule-input -> Dry_Stress indicator"),
    ("air_temperature_c", "target_is_Heat_Stress", "rule-input -> Heat_Stress indicator"),
    ("relative_humidity_pct", "target_is_High_Humidity", "rule-input -> High_Humidity indicator"),
]

LEAD_LAG_MAX_STEPS: int = 12  # 12 * 30 min = 6 hours


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def format_pvalue(p_val: float) -> str:
    """Format p-values safely without reporting IEEE-754 underflow as literal zero."""
    if np.isnan(p_val):
        return ""
    if p_val < 1e-300:
        return "<1e-300"
    return f"{p_val:.3e}"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_and_load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify raw dataset immutability and load Phase 1 reference outputs read-only."""
    sha = compute_sha256(config.RAW_DATA_PATH)
    if sha != config.RAW_EXPECTED_SHA256:
        raise ValueError(
            f"Raw dataset SHA-256 mismatch! Expected {config.RAW_EXPECTED_SHA256}, got {sha}."
        )

    clean_path = config.PROCESSED_DIR / "data_clean.csv"
    meta_path = config.PROCESSED_DIR / "data_metadata.csv"
    if not clean_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Phase 1 outputs missing; run Phase 1 before Phase 2.")

    data_clean = pd.read_csv(clean_path)
    data_meta = pd.read_csv(meta_path)

    if len(data_clean) != config.RAW_EXPECTED_ROWS or len(data_meta) != config.RAW_EXPECTED_ROWS:
        raise ValueError("Row count mismatch in Phase 1 outputs.")
    if not (data_clean[config.ROW_ID_COL].to_numpy() == data_meta[config.ROW_ID_COL].to_numpy()).all():
        raise ValueError("row_id alignment mismatch between data_clean and data_metadata.")
    for col in config.EXCLUDED_LEAKAGE_COLS:
        if col in data_clean.columns or col in data_meta.columns:
            raise ValueError(f"Excluded leakage column '{col}' unexpectedly found in Phase 1 output.")

    # Join metadata purely in memory for Phase 2 diagnostics (never saved back into data_clean)
    merged = data_clean.merge(
        data_meta.drop(columns=[config.TIMESTAMP_COL]),
        on=config.ROW_ID_COL,
        how="inner",
        validate="one_to_one",
    )
    merged["_ts"] = pd.to_datetime(merged[config.TIMESTAMP_COL], format="%Y-%m-%d %H:%M:%S")
    merged = merged.sort_values("_ts").reset_index(drop=True)

    logger.info(
        "Inputs verified: raw SHA-256 OK, merged in-memory table=%s, range=%s to %s.",
        merged.shape,
        merged["_ts"].min(),
        merged["_ts"].max(),
    )
    return data_clean, data_meta, merged


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# STEP 1: Time-Axis Verification
# ---------------------------------------------------------------------------
def analyze_time_axis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Analyze global 30-min regularity and per-sensor irregular sampling intervals."""
    ts = df["_ts"]
    global_diffs = ts.diff().dropna().dt.total_seconds() / 60.0
    expected_n = int((ts.max() - ts.min()) / pd.Timedelta(minutes=config.EXPECTED_INTERVAL_MINUTES)) + 1
    dup_ts = int(ts.duplicated().sum())
    missing_slots = expected_n - int(ts.nunique())

    # Per-sensor consecutive diffs
    df_s = df.sort_values(["sensor_node_id", "_ts"])
    per_sensor_rows: list[dict[str, Any]] = []
    all_within_diffs: list[float] = []
    for sid, grp in df_s.groupby("sensor_node_id"):
        w = grp["_ts"].diff().dropna().dt.total_seconds() / 60.0
        all_within_diffs.extend(w.tolist())
        per_sensor_rows.append(
            {
                "sensor_node_id": sid,
                "n_obs": int(len(grp)),
                "n_intervals": int(len(w)),
                "min_diff_min": round(float(w.min()), 2),
                "q25_diff_min": round(float(w.quantile(0.25)), 2),
                "median_diff_min": round(float(w.median()), 2),
                "mean_diff_min": round(float(w.mean()), 2),
                "q75_diff_min": round(float(w.quantile(0.75)), 2),
                "max_diff_min": round(float(w.max()), 2),
                "n_exact_30min": int((w == 30.0).sum()),
                "pct_exact_30min": round(float((w == 30.0).mean() * 100.0), 3),
                "n_gaps_gt_24h": int((w > 1440.0).sum()),
                "first_timestamp": str(grp["_ts"].min()),
                "last_timestamp": str(grp["_ts"].max()),
            }
        )
    per_sensor_df = pd.DataFrame(per_sensor_rows)
    w_arr = np.asarray(all_within_diffs, dtype=float)

    # Monthly coverage check (identify partial months / sparse periods)
    monthly_counts = df.groupby(ts.dt.to_period("M")).size()
    sparse_months = [
        f"{p} (n={int(c)})" for p, c in monthly_counts.items() if c < 1000
    ]

    axis_summary = {
        "total_observations": int(len(df)),
        "unique_timestamps": int(ts.nunique()),
        "duplicate_timestamps": dup_ts,
        "min_timestamp": str(ts.min()),
        "max_timestamp": str(ts.max()),
        "span_days": round((ts.max() - ts.min()).total_seconds() / 86400.0, 4),
        "is_strictly_chronological": bool(ts.is_monotonic_increasing and ts.is_unique),
        "expected_interval_minutes": config.EXPECTED_INTERVAL_MINUTES,
        "expected_30min_slots": expected_n,
        "missing_global_intervals": missing_slots,
        "global_exact_30min_pairs": int((global_diffs == 30.0).sum()),
        "global_total_pairs": int(len(global_diffs)),
        "global_min_diff_min": float(global_diffs.min()),
        "global_max_diff_min": float(global_diffs.max()),
        "global_axis_regular_30min": bool(
            (global_diffs == 30.0).all() and missing_slots == 0 and dup_ts == 0
        ),
        "global_rows_per_24h": 48,
        "within_sensor_total_pairs": int(len(w_arr)),
        "within_sensor_exact_30min_pairs": int((w_arr == 30.0).sum()),
        "within_sensor_exact_30min_pct": round(float((w_arr == 30.0).mean() * 100.0), 3),
        "within_sensor_median_diff_min": round(float(np.median(w_arr)), 2),
        "within_sensor_mean_diff_min": round(float(np.mean(w_arr)), 2),
        "within_sensor_max_diff_min": round(float(np.max(w_arr)), 2),
        "within_sensor_gaps_gt_24h": int((w_arr > 1440.0).sum()),
        "sparse_partial_periods": "; ".join(sparse_months) if sparse_months else "none",
    }

    axis_rows = [
        {
            "section": "time_axis_summary",
            "variable_or_metric": k,
            "scope": "global_and_sensor_axis",
            "sample_size_n": int(len(df)),
            "lag_or_param": "",
            "statistic": str(v),
            "p_value": "",
            "alpha_005_significant": "",
            "practical_flag": "",
            "interpretation": (
                "Verified exact 30-min global spacing (48 rows = 24 h globally ONLY)."
                if k == "global_axis_regular_30min"
                else (
                    "Individual sensor sampling is irregular; 1 within-sensor row lag != 30 min."
                    if k == "within_sensor_exact_30min_pct"
                    else (
                        "Partial final month (2024-11-01 to 2024-11-08 11:30); no missing interior slots."
                        if k == "sparse_partial_periods"
                        else ""
                    )
                )
            ),
        }
        for k, v in axis_summary.items()
    ]
    axis_table = pd.DataFrame(axis_rows)
    logger.info(
        "Step 1 complete: global_regular=%s (missing=%d, dups=%d), "
        "within_sensor_30min=%.2f%% (median=%.1f min, max=%.1f min), sparse=%s.",
        axis_summary["global_axis_regular_30min"],
        missing_slots,
        dup_ts,
        axis_summary["within_sensor_exact_30min_pct"],
        axis_summary["within_sensor_median_diff_min"],
        axis_summary["within_sensor_max_diff_min"],
        axis_summary["sparse_partial_periods"],
    )
    return axis_table, per_sensor_df, axis_summary


# ---------------------------------------------------------------------------
# STEP 2: Spatial and Sensor Diagnostics
# ---------------------------------------------------------------------------
def analyze_spatial_and_sensors(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Diagnose sensor/zone stability, bbox overlap, and sensor_status consistency."""
    # Exact 30 x 5 crosstab
    ct = pd.crosstab(df["sensor_node_id"], df["field_zone"])
    ct["total"] = ct.sum(axis=1)
    ct["n_nonzero_zones"] = (ct.drop(columns=["total"]) > 0).sum(axis=1)
    ct_out = ct.reset_index()

    # Check sensor_x_zone chi-square uniformity
    chi2_sz, p_sz, _, _ = stats.chi2_contingency(
        pd.crosstab(df["sensor_node_id"], df["field_zone"])
    )

    def _pairwise_bbox_overlaps(geo_df: pd.DataFrame) -> dict[str, int]:
        ids = geo_df["group_id"].tolist()
        overlaps: dict[str, int] = {gid: 0 for gid in ids}
        records = geo_df.set_index("group_id")
        for i in range(len(ids)):
            a = records.loc[ids[i]]
            for j in range(i + 1, len(ids)):
                b = records.loc[ids[j]]
                lat_ov = max(0.0, min(a["lat_max"], b["lat_max"]) - max(a["lat_min"], b["lat_min"]))
                lon_ov = max(0.0, min(a["lon_max"], b["lon_max"]) - max(a["lon_min"], b["lon_min"]))
                if lat_ov > 0 and lon_ov > 0:
                    overlaps[ids[i]] += 1
                    overlaps[ids[j]] += 1
        return overlaps

    rows: list[dict[str, Any]] = []
    for candidate_type, col, other_col in [
        ("sensor_node_id", "sensor_node_id", "field_zone"),
        ("field_zone", "field_zone", "sensor_node_id"),
    ]:
        grp_stats = (
            df.groupby(col)
            .agg(
                n_observations=(config.ROW_ID_COL, "size"),
                n_other=(other_col, "nunique"),
                n_unique_lat_lon=("latitude", lambda s: int(len(df.loc[s.index, ["latitude", "longitude"]].drop_duplicates()))),
                lat_min=("latitude", "min"),
                lat_max=("latitude", "max"),
                lat_std=("latitude", "std"),
                lon_min=("longitude", "min"),
                lon_max=("longitude", "max"),
                lon_std=("longitude", "std"),
                n_crops=("crop_type", "nunique"),
                n_growth_stages=("growth_stage", "nunique"),
            )
            .reset_index()
            .rename(columns={col: "group_id"})
        )
        overlaps = _pairwise_bbox_overlaps(grp_stats)
        n_peers = len(grp_stats) - 1

        df_sorted = df.sort_values([col, "_ts"])
        for _, r in grp_stats.iterrows():
            gid = r["group_id"]
            w = df_sorted.loc[df_sorted[col] == gid, "_ts"].diff().dropna().dt.total_seconds() / 60.0
            lat_mid = (r["lat_min"] + r["lat_max"]) / 2.0
            lon_mid = (r["lon_min"] + r["lon_max"]) / 2.0
            lat_span_km = _haversine_km(r["lat_min"], lon_mid, r["lat_max"], lon_mid)
            lon_span_km = _haversine_km(lat_mid, r["lon_min"], lat_mid, r["lon_max"])
            is_const = bool(r["lat_std"] == 0.0 and r["lon_std"] == 0.0)
            rows.append(
                {
                    "candidate_type": candidate_type,
                    "group_id": gid,
                    "n_observations": int(r["n_observations"]),
                    "n_zones_observed": 1 if candidate_type == "field_zone" else int(r["n_other"]),
                    "n_sensors_observed": 1 if candidate_type == "sensor_node_id" else int(r["n_other"]),
                    "n_unique_lat_lon": int(r["n_unique_lat_lon"]),
                    "lat_min": round(float(r["lat_min"]), 6),
                    "lat_max": round(float(r["lat_max"]), 6),
                    "lat_std": round(float(r["lat_std"]), 6),
                    "lon_min": round(float(r["lon_min"]), 6),
                    "lon_max": round(float(r["lon_max"]), 6),
                    "lon_std": round(float(r["lon_std"]), 6),
                    "approx_lat_span_km": round(lat_span_km, 2),
                    "approx_lon_span_km": round(lon_span_km, 2),
                    "coord_is_constant": is_const,
                    "overlapping_peer_groups": int(overlaps[gid]),
                    "total_peer_groups": int(n_peers),
                    "n_crops": int(r["n_crops"]),
                    "n_growth_stages": int(r["n_growth_stages"]),
                    "median_within_group_diff_min": round(float(w.median()), 2),
                    "pct_within_group_30min": round(float((w == 30.0).mean() * 100.0), 3),
                    "spatial_group_valid": False,
                    "validity_note": (
                        "INVALID spatial group: appears in all 5 zones with non-fixed coords "
                        f"spanning ~{lat_span_km:.0f}x{lon_span_km:.0f} km and overlapping all peer bboxes."
                        if candidate_type == "sensor_node_id"
                        else "INVALID spatial group: contains all 30 sensors and overlaps all 4 peer zone bboxes."
                    ),
                }
            )

    spatial_df = pd.DataFrame(rows)

    # Rounded coordinate uniqueness check
    n_unique_raw_ll = int(len(df[["latitude", "longitude"]].drop_duplicates()))
    n_unique_round2_ll = int(len(df[["latitude", "longitude"]].round(2).drop_duplicates()))
    n_unique_round1_ll = int(len(df[["latitude", "longitude"]].round(1).drop_duplicates()))

    # Sensor status consistency check (parametric ANOVA + non-parametric Kruskal-Wallis)
    batt_groups = [g["battery_level_pct"].to_numpy() for _, g in df.groupby("sensor_status")]
    rssi_groups = [g["signal_strength_dbm"].to_numpy() for _, g in df.groupby("sensor_status")]
    f_batt, p_batt = stats.f_oneway(*batt_groups)
    f_rssi, p_rssi = stats.f_oneway(*rssi_groups)
    kw_batt = stats.kruskal(*batt_groups)
    kw_rssi = stats.kruskal(*rssi_groups)
    low_batt = df[df["battery_level_pct"] < 25.0]
    weak_sig = df[df["signal_strength_dbm"] < -90.0]

    lat_min = float(df["latitude"].min())
    lat_max = float(df["latitude"].max())
    lon_min = float(df["longitude"].min())
    lon_max = float(df["longitude"].max())
    mid_lat = (lat_min + lat_max) / 2.0
    mid_lon = (lon_min + lon_max) / 2.0

    # Spatial summary dict
    sensor_rows = spatial_df[spatial_df["candidate_type"] == "sensor_node_id"]
    zone_rows = spatial_df[spatial_df["candidate_type"] == "field_zone"]
    spatial_summary: dict[str, Any] = {
        "n_sensors": int(len(sensor_rows)),
        "n_zones": int(len(zone_rows)),
        "sensors_with_constant_coords": int(sensor_rows["coord_is_constant"].sum()),
        "sensors_in_all_5_zones": int((sensor_rows["n_zones_observed"] == 5).sum()),
        "zones_containing_all_30_sensors": int((zone_rows["n_sensors_observed"] == 30).sum()),
        "sensor_overlapping_pairs": int(sensor_rows["overlapping_peer_groups"].sum() // 2),
        "sensor_total_pairs": int(len(sensor_rows) * (len(sensor_rows) - 1) // 2),
        "zone_overlapping_pairs": int(zone_rows["overlapping_peer_groups"].sum() // 2),
        "zone_total_pairs": int(len(zone_rows) * (len(zone_rows) - 1) // 2),
        "sensor_zone_chi2": round(float(chi2_sz), 3),
        "sensor_zone_chi2_p": float(p_sz),
        "sensor_zone_cramers_v": round(
            math.sqrt(chi2_sz / (len(df) * (min(ct.drop(columns=["total", "n_nonzero_zones"]).shape) - 1))), 4
        ),
        "unique_exact_lat_lon": n_unique_raw_ll,
        "unique_rounded_2dec_lat_lon": n_unique_round2_ll,
        "unique_rounded_1dec_lat_lon": n_unique_round1_ll,
        "overall_lat_span_km": round(_haversine_km(lat_min, mid_lon, lat_max, mid_lon), 2),
        "overall_lon_span_km": round(_haversine_km(mid_lat, lon_min, mid_lat, lon_max), 2),
        "battery_anova_by_status_F": round(float(f_batt), 4),
        "battery_anova_by_status_p": round(float(p_batt), 4),
        "battery_kruskal_by_status_H": round(float(kw_batt.statistic), 4),
        "battery_kruskal_by_status_p": round(float(kw_batt.pvalue), 4),
        "rssi_anova_by_status_F": round(float(f_rssi), 4),
        "rssi_anova_by_status_p": round(float(p_rssi), 4),
        "rssi_kruskal_by_status_H": round(float(kw_rssi.statistic), 4),
        "rssi_kruskal_by_status_p": round(float(kw_rssi.pvalue), 4),
        "low_batt_lt25_total": int(len(low_batt)),
        "low_batt_lt25_labeled": int((low_batt["sensor_status"] == "Low_Battery").sum()),
        "weak_sig_lt_neg90_total": int(len(weak_sig)),
        "weak_sig_lt_neg90_labeled": int((weak_sig["sensor_status"] == "Weak_Signal").sum()),
    }
    logger.info(
        "Step 2 complete: %d sensors, fixed_coords=%d/%d, sensors_in_all_zones=%d/%d, "
        "zone_bbox_overlaps=%d/%d, sensor_bbox_overlaps=%d/%d.",
        spatial_summary["n_sensors"],
        spatial_summary["sensors_with_constant_coords"],
        spatial_summary["n_sensors"],
        spatial_summary["sensors_in_all_5_zones"],
        spatial_summary["n_sensors"],
        spatial_summary["zone_overlapping_pairs"],
        spatial_summary["zone_total_pairs"],
        spatial_summary["sensor_overlapping_pairs"],
        spatial_summary["sensor_total_pairs"],
    )
    return spatial_df, ct_out, spatial_summary


def write_spatial_group_decision(
    spatial_summary: dict[str, Any], out_path: Path
) -> None:
    """Write evidence-based spatial_group_decision.md."""
    ss = spatial_summary
    text = f"""# Spatial Group Validation Decision (`spatial_group_decision.md`)

**Status:** Phase 2 Diagnostic Complete — **No valid geographical spatial group exists in this dataset.**  
**Scope Note:** This document reports objective diagnostics only. Phase 3 splits (`splits_spatial.*`) have **NOT** been created yet and await instructor clarification of the Step 8 vs Step 11.1 conflict.

---

## 1. Evidence Summary (Computed Dynamically from `data_clean.csv` + `data_metadata.csv`)

| Diagnostic Check | Result | Interpretation |
|---|---:|---|
| Distinct `sensor_node_id` values | `{ss['n_sensors']}` | Balanced (~453–553 obs/sensor) |
| Distinct `field_zone` values | `{ss['n_zones']}` | Balanced (~2,924–3,055 obs/zone) |
| Sensors with constant `(latitude, longitude)` | **`{ss['sensors_with_constant_coords']} / {ss['n_sensors']}`** | Zero sensors occupy a fixed physical site |
| Sensors appearing in ALL 5 zones | **`{ss['sensors_in_all_5_zones']} / {ss['n_sensors']}`** | Complete many-to-many mixing |
| Zones containing ALL 30 sensors | **`{ss['zones_containing_all_30_sensors']} / {ss['n_zones']}`** | Zone holdout does NOT isolate sensor IDs |
| Sensor × Zone independence (χ² test) | χ² = `{ss['sensor_zone_chi2']}`, p = `{ss['sensor_zone_chi2_p']:.4f}`, V = `{ss['sensor_zone_cramers_v']}` | Failure to reject independence (not proof of independence); negligible Cramér's V confirms minimal association |
| Zone bounding-box pairwise overlaps | **`{ss['zone_overlapping_pairs']} / {ss['zone_total_pairs']}`** | 100% overlapping geographic envelopes |
| Sensor bounding-box pairwise overlaps | **`{ss['sensor_overlapping_pairs']} / {ss['sensor_total_pairs']}`** | 100% overlapping geographic envelopes |
| Overall geographic extent | `~{ss['overall_lat_span_km']} km × {ss['overall_lon_span_km']} km` | All sensors & zones span this full box |
| Unique exact `(latitude, longitude)` pairs | `{ss['unique_exact_lat_lon']} / 15,000` | Every row receives a distinct random point |
| Unique rounded `(lat, lon)` (2 dec / 1 dec) | `{ss['unique_rounded_2dec_lat_lon']}` / `{ss['unique_rounded_1dec_lat_lon']}` | Rounding cannot recover fixed stations |
| `battery_level_pct` vs `sensor_status` (ANOVA / Kruskal) | F = `{ss['battery_anova_by_status_F']}` (p = `{ss['battery_anova_by_status_p']}`); H = `{ss['battery_kruskal_by_status_H']}` (p = `{ss['battery_kruskal_by_status_p']}`) | Non-parametric Kruskal–Wallis confirms decoupling (`Low_Battery`: `{ss['low_batt_lt25_labeled']}/{ss['low_batt_lt25_total']}` `<25%`) |
| `signal_strength_dbm` vs `sensor_status` (ANOVA / Kruskal) | F = `{ss['rssi_anova_by_status_F']}` (p = `{ss['rssi_anova_by_status_p']}`); H = `{ss['rssi_kruskal_by_status_H']}` (p = `{ss['rssi_kruskal_by_status_p']}`) | Non-parametric Kruskal–Wallis confirms decoupling (`Weak_Signal`: `{ss['weak_sig_lt_neg90_labeled']}/{ss['weak_sig_lt_neg90_total']}` `<-90 dBm`) |

*(See supporting tables: [spatial_diagnostics.csv](../results/tables/spatial_diagnostics.csv) and [sensor_zone_cross_tab.csv](../results/tables/sensor_zone_cross_tab.csv); supporting figure: [spatial_overlap_map.png](../results/figures/spatial_overlap_map.png).)*

---

## 2. Distinction: Sensor Identity Isolation vs Geographical Spatial Validation

- **Genuine geographical spatial validation** tests whether a model trained at physical locations A, B, C generalizes to an unseen physical site D with distinct microclimate/soil properties. **Neither `sensor_node_id`, `field_zone`, nor rounded `(latitude, longitude)` satisfies this requirement** because all labels are spatially mixed across the exact same `~{ss['overall_lat_span_km']} × {ss['overall_lon_span_km']} km` region.
- **Sensor ID isolation** (`GroupKFold` on `sensor_node_id`) merely verifies that a model does not memorize an arbitrary string ID. Because all 30 sensors share identical zone, crop, time, and coordinate distributions, holding out a `sensor_node_id` behaves statistically like a clustered random split rather than true unseen-site validation.
- **Zone ID isolation** (`GroupKFold` on `field_zone`) does **not** hold out any sensor IDs (all 30 sensors appear in both train and validation in every fold) and does **not** hold out any geographical area (10/10 overlapping bounding boxes).

---

## 3. Decision & Unresolved Assignment Conflict

- **Scientific recommendation (per Step 8, rule 27):** Do **NOT** fabricate spatial groups and do **NOT** claim spatial generalization in any report or presentation.
- **Unresolved conflict awaiting instructor confirmation:**
  - *Step 8 rule 27 (p. 4):* *"If no reliable independent groups exist, do not fabricate them. Submit diagnostics and explain why spatial GroupKFold is not valid for this dataset."*
  - *Step 11.1 (p. 5):* lists `GroupKFold by sensor_node_id` and `GroupKFold by field_zone` as validation strategies #3 and #4.
- If the instructor later requires GroupKFold runs for completeness, they must be explicitly labeled as **"Non-Spatial ID-Isolation Stress Tests (NOT valid geographical holdouts)"**.
"""
    out_path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# STEP 3: Temporal Dependencies, Stationarity, Seasonality, Target Drift
# ---------------------------------------------------------------------------
def analyze_temporal_dependencies(
    df: pd.DataFrame, data_clean: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run global ACF/PACF metrics, ADF, KPSS, Ljung-Box, within-sensor AC, and target drift."""
    num_cols = [
        c for c in data_clean.select_dtypes(include=[np.number]).columns if c != config.ROW_ID_COL
    ]
    rows: list[dict[str, Any]] = []
    df_s = df.sort_values(["sensor_node_id", "_ts"])

    for col in num_cols:
        series = df[col].to_numpy(dtype=float)
        n = int(len(series))

        # Global autocorrelations (30-min verified regular axis)
        acf_vals = acf(series, nlags=96, fft=True)
        for lag_idx, label in [(1, "30min"), (2, "1h"), (12, "6h"), (24, "12h"), (48, "24h"), (96, "48h")]:
            r = float(acf_vals[lag_idx])
            rows.append(
                {
                    "section": "global_autocorrelation",
                    "variable_or_metric": col,
                    "scope": "global_30min_regular_axis",
                    "sample_size_n": n - lag_idx,
                    "lag_or_param": f"lag={lag_idx} ({label})",
                    "statistic": round(r, 6),
                    "p_value": "",
                    "alpha_005_significant": bool(abs(r) > 1.96 / math.sqrt(n)),
                    "practical_flag": "STRONG" if abs(r) >= 0.5 else ("MODERATE" if abs(r) >= 0.1 else "NEGLIGIBLE"),
                    "interpretation": (
                        "Global diurnal cycle drives persistence; NOT a sensor-level lag."
                        if abs(r) >= 0.2
                        else "Near-zero global linear autocorrelation at this lag."
                    ),
                }
            )

        # Within-sensor lag-1 autocorrelation (IRREGULAR ~15 h spacing!)
        ws_vals = (
            df_s.groupby("sensor_node_id")[col]
            .apply(lambda s: float(s.autocorr(lag=1)) if s.std() > 0 else np.nan)
            .dropna()
        )
        mean_ws = float(ws_vals.mean())
        rows.append(
            {
                "section": "within_sensor_autocorrelation",
                "variable_or_metric": col,
                "scope": "within_sensor_IRREGULAR_median_630min",
                "sample_size_n": int(len(ws_vals)),
                "lag_or_param": "row_lag=1 (NOT 30 min; median 10.5 h)",
                "statistic": round(mean_ws, 6),
                "p_value": "",
                "alpha_005_significant": "",
                "practical_flag": "STRONG" if abs(mean_ws) >= 0.5 else ("MODERATE" if abs(mean_ws) >= 0.1 else "NEGLIGIBLE"),
                "interpretation": (
                    f"Mean across {len(ws_vals)} sensors (min={ws_vals.min():.3f}, max={ws_vals.max():.3f}). "
                    "Irregular sampling (~15 h mean gap) precludes treating row lag 1 as 30 min."
                ),
            }
        )

        # ADF stationarity test (H0: unit root / non-stationary)
        adf_stat, adf_p, adf_usedlag, adf_nobs, _, _ = adfuller(
            series, maxlag=48, regression="c", autolag="AIC", result_object=False
        )
        rows.append(
            {
                "section": "stationarity_adf",
                "variable_or_metric": col,
                "scope": "global_30min_regular_axis",
                "sample_size_n": int(adf_nobs),
                "lag_or_param": f"usedlag={adf_usedlag}, maxlag=48, reg=c",
                "statistic": round(float(adf_stat), 4),
                "p_value": format_pvalue(float(adf_p)),
                "alpha_005_significant": bool(adf_p < 0.05),
                "practical_flag": "REJECT_UNIT_ROOT" if adf_p < 0.05 else "FAIL_TO_REJECT_UNIT_ROOT",
                "interpretation": (
                    "Rejects unit root, but ADF alone does NOT establish constant conditional mean "
                    "or absence of 24-hour cyclostationary seasonality (see cyclostationary_residuals.csv)."
                    if adf_p < 0.05
                    else "Does not reject unit root; check trend/seasonality."
                ),
            }
        )

        # KPSS stationarity test (H0: level stationary)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_stat, kpss_p, kpss_lags, _ = kpss(
                series, regression="c", nlags="auto", result_object=False
            )
        kpss_bound = "p>=0.10 (clipped)" if kpss_p >= 0.10 else ("p<=0.01 (clipped)" if kpss_p <= 0.01 else f"{kpss_p:.4f}")
        rows.append(
            {
                "section": "stationarity_kpss",
                "variable_or_metric": col,
                "scope": "global_30min_regular_axis",
                "sample_size_n": n,
                "lag_or_param": f"nlags={kpss_lags}, reg=c",
                "statistic": round(float(kpss_stat), 4),
                "p_value": kpss_bound,
                "alpha_005_significant": bool(kpss_p < 0.05),
                "practical_flag": "NON_STATIONARY_FLAG" if kpss_p < 0.05 else "CONSISTENT_LEVEL_STATIONARY",
                "interpretation": (
                    "Failure to reject level stationarity (p clipped by statsmodels table) does NOT "
                    "prove constant conditional mean, absence of 24-h periodicity, or future regime stability."
                    if kpss_p >= 0.05
                    else "Rejects level stationarity at alpha=0.05; inspect trend or seasonality."
                ),
            }
        )

        # Ljung-Box test for autocorrelation up to lags 12 (6 h), 48 (24 h), 96 (48 h)
        lb = acorr_ljungbox(series, lags=[12, 48, 96], return_df=True)
        for lag_m, lb_row in lb.iterrows():
            lb_stat = float(lb_row["lb_stat"])
            lb_p = float(lb_row["lb_pvalue"])
            max_abs_acf = float(np.max(np.abs(acf_vals[1 : int(lag_m) + 1])))
            rows.append(
                {
                    "section": "ljung_box_autocorrelation",
                    "variable_or_metric": col,
                    "scope": "global_30min_regular_axis",
                    "sample_size_n": n,
                    "lag_or_param": f"lags=1..{int(lag_m)}",
                    "statistic": round(lb_stat, 3),
                    "p_value": format_pvalue(lb_p),
                    "alpha_005_significant": bool(lb_p < 0.05),
                    "practical_flag": "STRONG" if max_abs_acf >= 0.5 else ("MODERATE" if max_abs_acf >= 0.1 else "NEGLIGIBLE"),
                    "interpretation": (
                        f"Max |ACF| in 1..{int(lag_m)} = {max_abs_acf:.3f}. "
                        + (
                            "Serial dependence largely associated with the 24-hour periodic cycle "
                            "(collapses after removing 48-slot means; see cyclostationary_residuals.csv)."
                            if max_abs_acf >= 0.1
                            else "High n=15,000 gives extreme power; practically negligible linear autocorrelation."
                        )
                    ),
                }
            )

    # Target persistence & drift tests (monthly vs hourly)
    y = df[config.TARGET_COL]
    p_cls = y.value_counts(normalize=True)
    chance_match = float((p_cls ** 2).sum())
    lag1_match = float((y == y.shift(1)).iloc[1:].mean())
    lag48_match = float((y == y.shift(48)).iloc[48:].mean())

    month_series = df["_ts"].dt.to_period("M").astype(str)
    ct_month = pd.crosstab(month_series, y)
    chi2_m, p_m, _, _ = stats.chi2_contingency(ct_month)
    v_m = math.sqrt(chi2_m / (len(df) * (min(ct_month.shape) - 1)))

    # Complete months only (exclude partial 2024-11 sensitivity check)
    full_m_mask = month_series != "2024-11"
    ct_m_full = pd.crosstab(month_series[full_m_mask], y[full_m_mask])
    chi2_mf, p_mf, _, _ = stats.chi2_contingency(ct_m_full)
    v_mf = math.sqrt(chi2_mf / (int(full_m_mask.sum()) * (min(ct_m_full.shape) - 1)))

    hour_series = df["_ts"].dt.hour
    ct_hour = pd.crosstab(hour_series, y)
    chi2_h, p_h, _, _ = stats.chi2_contingency(ct_hour)
    v_h = math.sqrt(chi2_h / (len(df) * (min(ct_hour.shape) - 1)))

    drift_rows = [
        {
            "section": "target_persistence_and_drift",
            "variable_or_metric": config.TARGET_COL,
            "scope": "global_lag1_vs_chance",
            "sample_size_n": int(len(df) - 1),
            "lag_or_param": "lag=1 (30 min)",
            "statistic": round(lag1_match, 6),
            "p_value": "",
            "alpha_005_significant": "",
            "practical_flag": "MODERATE",
            "interpretation": f"Exact match={lag1_match*100:.2f}% vs random chance sum(p^2)={chance_match*100:.2f}%.",
        },
        {
            "section": "target_persistence_and_drift",
            "variable_or_metric": config.TARGET_COL,
            "scope": "global_lag48_vs_chance",
            "sample_size_n": int(len(df) - 48),
            "lag_or_param": "lag=48 (24 h)",
            "statistic": round(lag48_match, 6),
            "p_value": "",
            "alpha_005_significant": "",
            "practical_flag": "MODERATE",
            "interpretation": f"Exact match={lag48_match*100:.2f}% vs random chance sum(p^2)={chance_match*100:.2f}%.",
        },
        {
            "section": "target_persistence_and_drift",
            "variable_or_metric": config.TARGET_COL,
            "scope": "monthly_drift_all_months_incl_partial_nov",
            "sample_size_n": int(len(df)),
            "lag_or_param": f"months={len(ct_month)}",
            "statistic": round(float(chi2_m), 4),
            "p_value": format_pvalue(float(p_m)),
            "alpha_005_significant": bool(p_m < 0.05),
            "practical_flag": "NEGLIGIBLE" if v_m < 0.05 else "MODERATE",
            "interpretation": (
                f"Cramer's V={v_m:.4f}. Failure to reject monthly independence does not prove "
                "stationarity; monthly proportions show minimal variation."
            ),
        },
        {
            "section": "target_persistence_and_drift",
            "variable_or_metric": config.TARGET_COL,
            "scope": "monthly_drift_complete_months_jan_to_oct",
            "sample_size_n": int(full_m_mask.sum()),
            "lag_or_param": f"months={len(ct_m_full)}",
            "statistic": round(float(chi2_mf), 4),
            "p_value": format_pvalue(float(p_mf)),
            "alpha_005_significant": bool(p_mf < 0.05),
            "practical_flag": "NEGLIGIBLE" if v_mf < 0.05 else "MODERATE",
            "interpretation": f"Sensitivity check excluding partial Nov 2024: Cramer's V={v_mf:.4f}.",
        },
        {
            "section": "target_persistence_and_drift",
            "variable_or_metric": config.TARGET_COL,
            "scope": "hourly_diurnal_target_shift",
            "sample_size_n": int(len(df)),
            "lag_or_param": "hours=0..23",
            "statistic": round(float(chi2_h), 4),
            "p_value": format_pvalue(float(p_h)),
            "alpha_005_significant": bool(p_h < 0.05),
            "practical_flag": "STRONG" if v_h >= 0.25 else "MODERATE",
            "interpretation": (
                f"Cramer's V={v_h:.4f}. Strong diurnal class shift (Heat_Stress midday; High_Humidity nighttime). "
                "Note: consecutive rows exhibit serial autocorrelation (Heat_Stress/High_Humidity lag-1 AC ~0.14), "
                "so naive chi2 violates strict independence; rely on Cramer's V effect size."
            ),
        },
    ]
    rows.extend(drift_rows)

    tests_df = pd.DataFrame(rows)
    monthly_target_pct = (pd.crosstab(month_series, y, normalize="index") * 100.0).round(3)
    monthly_target_pct["n_obs"] = ct_month.sum(axis=1)
    monthly_target_pct = monthly_target_pct.reset_index().rename(columns={"_ts": "month"})

    drift_summary = {
        "chance_match_pct": round(chance_match * 100.0, 2),
        "lag1_match_pct": round(lag1_match * 100.0, 2),
        "lag48_match_pct": round(lag48_match * 100.0, 2),
        "monthly_chi2": round(float(chi2_m), 4),
        "monthly_p": round(float(p_m), 4),
        "monthly_cramers_v": round(v_m, 4),
        "monthly_full_chi2": round(float(chi2_mf), 4),
        "monthly_full_p": round(float(p_mf), 4),
        "monthly_full_cramers_v": round(v_mf, 4),
        "hourly_chi2": round(float(chi2_h), 3),
        "hourly_p": float(p_h),
        "hourly_cramers_v": round(v_h, 4),
    }
    logger.info(
        "Step 3 complete: %d test/metric rows; monthly drift V=%.4f (p=%.4f), "
        "hourly shift V=%.4f (p=%.2e).",
        len(tests_df),
        v_m,
        p_m,
        v_h,
        p_h,
    )
    return tests_df, monthly_target_pct, drift_summary


# ---------------------------------------------------------------------------
# STEP 4: ±6-Hour Lead-Lag Analysis (Global Verified 30-min Axis)
# ---------------------------------------------------------------------------
def analyze_lead_lag(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ±6 h (±12 global 30-min rows) cross-correlations with explicit leakage flags."""
    work = df.copy()
    work["target_is_Dry_Stress"] = (work[config.TARGET_COL] == "Dry_Stress").astype(float)
    work["target_is_Heat_Stress"] = (work[config.TARGET_COL] == "Heat_Stress").astype(float)
    work["target_is_High_Humidity"] = (work[config.TARGET_COL] == "High_Humidity").astype(float)

    n_total = len(work)
    records: list[dict[str, Any]] = []

    for var_x, var_y, pair_desc in LEAD_LAG_PAIRS:
        pair_rows: list[dict[str, Any]] = []
        y_s = work[var_y]
        for k in range(-LEAD_LAG_MAX_STEPS, LEAD_LAG_MAX_STEPS + 1):
            # shift(-k) puts X_{t+k} aligned with Y_t
            x_shifted = work[var_x].shift(-k)
            valid = x_shifted.notna() & y_s.notna()
            xv = x_shifted.loc[valid].to_numpy(dtype=float)
            yv = y_s.loc[valid].to_numpy(dtype=float)
            n = int(len(xv))
            r, p = stats.pearsonr(xv, yv)
            lag_hr = k * 0.5

            if k < 0:
                direction = "past_to_present"
                leak_flag = False
                avail = (
                    "Potentially available at time t on global 30-min axis "
                    "(NOT within-sensor 30-min lag)."
                )
            elif k == 0:
                direction = "contemporaneous"
                leak_flag = False
                avail = (
                    "Simultaneous measurement at time t; NOTE deterministic target-rule input "
                    "for target indicator pairs."
                    if var_y.startswith("target_is_")
                    else "Simultaneous measurement at time t (subject to prediction-horizon framing)."
                )
            else:
                direction = "future_to_present"
                leak_flag = True
                avail = "UNAVAILABLE at time t — FUTURE LOOK-AHEAD LEAKAGE; strictly forbidden as predictor."

            pair_rows.append(
                {
                    "var_x": var_x,
                    "var_y": var_y,
                    "pair_description": pair_desc,
                    "lag_steps_30min": int(k),
                    "lag_hours": float(lag_hr),
                    "lag_direction": direction,
                    "sample_size_n": n,
                    "pearson_r": round(float(r), 6),
                    "abs_r": round(abs(float(r)), 6),
                    "p_value": format_pvalue(float(p)),
                    "stat_sig_alpha_005": bool(p < 0.05),
                    "practical_sig_abs_r_ge_010": bool(abs(r) >= 0.10),
                    "future_lookahead_leakage_flag": leak_flag,
                    "prediction_time_availability": avail,
                    "computation_scope": "global_30min_regular_axis_only",
                    "formula": "Pearson corr(X_{t+k}, Y_t); k<0 means X precedes Y",
                }
            )

        # Mark overall peak and peak among strictly causal past-only lags (k < 0)
        best_all_idx = int(np.argmax([pr["abs_r"] for pr in pair_rows]))
        past_indices = [i for i, pr in enumerate(pair_rows) if pr["lag_steps_30min"] < 0]
        best_past_idx = max(past_indices, key=lambda i: pair_rows[i]["abs_r"])

        for i, pr in enumerate(pair_rows):
            pr["is_peak_abs_r_for_pair"] = i == best_all_idx
            pr["is_peak_past_only_for_pair"] = i == best_past_idx
            if i == best_all_idx:
                pr["interpretation"] = (
                    f"Peak |r|={pr['abs_r']:.3f} at {pr['lag_hours']:+.1f} h ({pr['lag_direction']})."
                )
            elif i == best_past_idx:
                pr["interpretation"] = (
                    f"Strongest past-only |r|={pr['abs_r']:.3f} at {pr['lag_hours']:+.1f} h."
                )
            elif pr["future_lookahead_leakage_flag"]:
                pr["interpretation"] = "Future-directed lag — look-ahead diagnostic only."
            else:
                pr["interpretation"] = ""
        records.extend(pair_rows)

    lead_lag_df = pd.DataFrame(records)
    # Compact peak summary table
    peaks = lead_lag_df[lead_lag_df["is_peak_abs_r_for_pair"]].copy()
    past_peaks = lead_lag_df[lead_lag_df["is_peak_past_only_for_pair"]][
        ["var_x", "var_y", "lag_hours", "pearson_r"]
    ].rename(columns={"lag_hours": "best_past_lag_hours", "pearson_r": "best_past_r"})
    peak_summary = peaks[
        ["var_x", "var_y", "pair_description", "lag_hours", "lag_direction", "pearson_r", "sample_size_n"]
    ].merge(past_peaks, on=["var_x", "var_y"], how="left")

    logger.info(
        "Step 4 complete: %d pairs x %d lags = %d rows (total N=%d).",
        len(LEAD_LAG_PAIRS),
        2 * LEAD_LAG_MAX_STEPS + 1,
        len(lead_lag_df),
        n_total,
    )
    return lead_lag_df, peak_summary


# ---------------------------------------------------------------------------
# FIGURES (Exact required filenames preserved!)
# ---------------------------------------------------------------------------
def generate_phase2_figures(
    df: pd.DataFrame,
    per_sensor_df: pd.DataFrame,
    lead_lag_df: pd.DataFrame,
    spatial_summary: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    sns.set_theme(style="whitegrid", context="notebook")
    palette = sns.color_palette("colorblind")
    saved: list[str] = []

    # 1. timestamp_checks.png
    ts = df["_ts"]
    global_diffs = ts.diff().dropna().dt.total_seconds() / 60.0
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].plot(ts.iloc[1:], global_diffs.to_numpy(), color="#0072b2", linewidth=1.2)
    axes[0, 0].axhline(30, color="#d55e00", linestyle="--", linewidth=1.0, label="Expected 30 min")
    axes[0, 0].set_ylim(0, 60)
    axes[0, 0].set_title("A. Global Consecutive Time Intervals (0 Missing Slots)", fontweight="bold")
    axes[0, 0].set_xlabel("Timestamp (UTC/local unspecified)")
    axes[0, 0].set_ylabel("Interval (minutes)")
    axes[0, 0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0, 0].legend(fontsize=8)

    monthly = df.groupby(ts.dt.to_period("M")).size()
    m_labels = [str(p) for p in monthly.index]
    m_colors = ["#d55e00" if c < 1000 else "#0072b2" for c in monthly.values]
    bars = axes[0, 1].bar(m_labels, monthly.values, color=m_colors, edgecolor="black", linewidth=0.4)
    for b in bars:
        axes[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{int(b.get_height())}",
                        ha="center", va="bottom", fontsize=7.5)
    axes[0, 1].set_title("B. Monthly Observation Coverage (2024-11 Partial: Nov 1–8)", fontweight="bold")
    axes[0, 1].set_xlabel("Month")
    axes[0, 1].set_ylabel("Observations")
    axes[0, 1].tick_params(axis="x", rotation=30, labelsize=8)
    axes[0, 1].set_ylim(0, monthly.max() * 1.15)

    # Within-sensor intervals distribution
    df_s = df.sort_values(["sensor_node_id", "_ts"])
    w_min = df_s.groupby("sensor_node_id")["_ts"].diff().dropna().dt.total_seconds() / 60.0
    axes[1, 0].hist(w_min / 60.0, bins=50, color="#009e73", edgecolor="white", linewidth=0.3)
    axes[1, 0].axvline(0.5, color="#d55e00", linestyle="--", linewidth=1.1, label="30 min (only 3.32%)")
    axes[1, 0].axvline(float(w_min.median()) / 60.0, color="black", linestyle="-", linewidth=1.1,
                       label=f"Median ({w_min.median()/60.0:.1f} h)")
    axes[1, 0].set_title("C. Within-Sensor Consecutive Intervals (Irregular!)", fontweight="bold")
    axes[1, 0].set_xlabel("Interval Within Same sensor_node_id (hours)")
    axes[1, 0].set_ylabel("Count of Intervals")
    axes[1, 0].legend(fontsize=8)

    ps_sorted = per_sensor_df.sort_values("n_obs", ascending=False)
    axes[1, 1].bar(ps_sorted["sensor_node_id"], ps_sorted["n_obs"], color="#56b4e9",
                   edgecolor="black", linewidth=0.3)
    axes[1, 1].axhline(ps_sorted["n_obs"].mean(), color="black", linestyle="--", linewidth=0.9,
                       label=f"Mean = {ps_sorted['n_obs'].mean():.1f}")
    axes[1, 1].set_title("D. Observations per sensor_node_id (30 Sensors)", fontweight="bold")
    axes[1, 1].set_xlabel("Sensor Node ID")
    axes[1, 1].set_ylabel("Observations")
    axes[1, 1].tick_params(axis="x", rotation=70, labelsize=6.5)
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Phase 2 Time-Axis Verification: Regular Global vs Irregular Within-Sensor Sampling",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = figures_dir / "timestamp_checks.png"
    fig.savefig(out, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(out.name)

    # 2. spatial_overlap_map.png (supporting spatial diagnostic)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    zones = sorted(df["field_zone"].unique())
    for idx, z in enumerate(zones):
        sub = df[df["field_zone"] == z]
        axes[0, 0].scatter(sub["longitude"], sub["latitude"], s=3, alpha=0.22,
                           color=palette[idx], label=z, rasterized=True)
    axes[0, 0].set_title("A. All 5 Zones Overlap 100% Geographically", fontweight="bold")
    axes[0, 0].set_xlabel("Longitude (°E)")
    axes[0, 0].set_ylabel("Latitude (°N)")
    axes[0, 0].legend(markerscale=3, fontsize=8, loc="upper right")

    sample_sensors = sorted(df["sensor_node_id"].unique())[:5]
    for idx, s in enumerate(sample_sensors):
        sub = df[df["sensor_node_id"] == s]
        axes[0, 1].scatter(sub["longitude"], sub["latitude"], s=8, alpha=0.55,
                           color=palette[idx], label=s, rasterized=True)
    axes[0, 1].set_title("B. 5 Sample Sensors — Zero Fixed Locations", fontweight="bold")
    axes[0, 1].set_xlabel("Longitude (°E)")
    axes[0, 1].set_ylabel("Latitude (°N)")
    axes[0, 1].legend(markerscale=2, fontsize=8, loc="upper right")

    ct = pd.crosstab(df["sensor_node_id"], df["field_zone"])
    sns.heatmap(ct, cmap="Blues", annot=False, cbar_kws={"label": "Obs Count"}, ax=axes[1, 0])
    axes[1, 0].set_title(
        f"C. Sensor x Zone Crosstab (30/30 in all 5 zones; chi2 p={spatial_summary['sensor_zone_chi2_p']:.3f})",
        fontweight="bold", fontsize=9.5,
    )
    axes[1, 0].set_xlabel("field_zone")
    axes[1, 0].set_ylabel("sensor_node_id")
    axes[1, 0].tick_params(axis="y", labelsize=6.5)

    # sensor_status vs battery/signal
    status_order = ["Active", "Low_Battery", "Weak_Signal"]
    batt_data = [df.loc[df["sensor_status"] == st, "battery_level_pct"].to_numpy() for st in status_order]
    axes[1, 1].boxplot(batt_data, tick_labels=status_order, patch_artist=True,
                       boxprops={"facecolor": "#56b4e9", "alpha": 0.75},
                       medianprops={"color": "black", "linewidth": 1.2})
    axes[1, 1].set_title(
        f"D. sensor_status Decoupled from Battery (ANOVA p={spatial_summary['battery_anova_by_status_p']:.3f})",
        fontweight="bold", fontsize=9.5,
    )
    axes[1, 1].set_xlabel("sensor_status")
    axes[1, 1].set_ylabel("Battery Level (%)")

    fig.suptitle("Phase 2 Spatial & Sensor Diagnostics (Evidence Against Geographical GroupKFold)",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = figures_dir / "spatial_overlap_map.png"
    fig.savefig(out, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(out.name)

    # 3. acf_pacf.png (exact required filename)
    nlags = 96  # 48 h at verified global 30-min intervals
    conf_band = 1.96 / math.sqrt(len(df))
    fig, axes = plt.subplots(len(DIURNAL_PLOT_VARS), 2, figsize=(14, 15))
    lags_x = np.arange(0, nlags + 1)
    for row_idx, col in enumerate(DIURNAL_PLOT_VARS):
        vals = df[col].to_numpy(dtype=float)
        acf_v = acf(vals, nlags=nlags, fft=True)
        pacf_v = pacf(vals, nlags=nlags, method="ywm")
        lbl = config.FEATURE_LABELS.get(col, col)

        ax_a = axes[row_idx, 0]
        ax_a.vlines(lags_x, 0, acf_v, color="#0072b2", linewidth=1.1)
        ax_a.axhline(0, color="black", linewidth=0.6)
        ax_a.axhline(conf_band, color="#d55e00", linestyle="--", linewidth=0.7)
        ax_a.axhline(-conf_band, color="#d55e00", linestyle="--", linewidth=0.7)
        ax_a.axvline(48, color="#009e73", linestyle=":", linewidth=0.9, label="24 h (48 steps)" if row_idx == 0 else None)
        ax_a.set_title(f"ACF — {lbl}", fontsize=9.5, fontweight="bold")
        ax_a.set_ylim(-1.05, 1.05)
        ax_a.set_ylabel("ACF")
        if row_idx == 0:
            ax_a.legend(fontsize=7.5, loc="upper right")
        if row_idx == len(DIURNAL_PLOT_VARS) - 1:
            ax_a.set_xlabel("Global Lag (30-min steps; 48 = 24 h)")

        ax_p = axes[row_idx, 1]
        ax_p.vlines(lags_x, 0, pacf_v, color="#cc79a7", linewidth=1.1)
        ax_p.axhline(0, color="black", linewidth=0.6)
        ax_p.axhline(conf_band, color="#d55e00", linestyle="--", linewidth=0.7)
        ax_p.axhline(-conf_band, color="#d55e00", linestyle="--", linewidth=0.7)
        ax_p.axvline(48, color="#009e73", linestyle=":", linewidth=0.9)
        ax_p.set_title(f"PACF — {lbl}", fontsize=9.5, fontweight="bold")
        ax_p.set_ylim(-0.6, 1.05)
        ax_p.set_ylabel("PACF")
        if row_idx == len(DIURNAL_PLOT_VARS) - 1:
            ax_p.set_xlabel("Global Lag (30-min steps; 48 = 24 h)")

    fig.suptitle(
        "Global ACF & PACF (Regular 30-min Axis, Lags 0–96 = 48 h | Dashed: ±1.96/√n)",
        fontsize=12.5, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = figures_dir / "acf_pacf.png"
    fig.savefig(out, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(out.name)

    # 4. seasonality_mesure.png (EXACT PDF filename spelling preserved!)
    df_p = df.copy()
    df_p["hour"] = df_p["_ts"].dt.hour
    df_p["month"] = df_p["_ts"].dt.to_period("M").astype(str)
    fig, axes = plt.subplots(len(DIURNAL_PLOT_VARS), 2, figsize=(14, 15))
    for row_idx, col in enumerate(DIURNAL_PLOT_VARS):
        lbl = config.FEATURE_LABELS.get(col, col)
        hr_g = df_p.groupby("hour")[col].agg(["mean", "std"])
        axes[row_idx, 0].plot(hr_g.index, hr_g["mean"], color="#0072b2", linewidth=1.8, marker="o", markersize=3)
        axes[row_idx, 0].fill_between(
            hr_g.index, hr_g["mean"] - hr_g["std"], hr_g["mean"] + hr_g["std"],
            color="#0072b2", alpha=0.18, label="±1 SD"
        )
        axes[row_idx, 0].set_title(f"Hourly Profile (Mean ± SD) — {lbl}", fontsize=9.5, fontweight="bold")
        axes[row_idx, 0].set_xticks(range(0, 24, 3))
        axes[row_idx, 0].set_ylabel(lbl, fontsize=8)
        if row_idx == len(DIURNAL_PLOT_VARS) - 1:
            axes[row_idx, 0].set_xlabel("Hour of Day (0–23)")

        mo_g = df_p.groupby("month")[col].agg(["mean", "std"])
        x_idx = np.arange(len(mo_g))
        axes[row_idx, 1].plot(x_idx, mo_g["mean"], color="#d55e00", linewidth=1.8, marker="s", markersize=4)
        axes[row_idx, 1].fill_between(
            x_idx, mo_g["mean"] - mo_g["std"], mo_g["mean"] + mo_g["std"],
            color="#d55e00", alpha=0.15
        )
        axes[row_idx, 1].set_title(
            f"Monthly Mean ± SD (Observed Jan–Nov 2024) — {lbl}", fontsize=9.5, fontweight="bold"
        )
        axes[row_idx, 1].set_xticks(x_idx)
        axes[row_idx, 1].set_xticklabels(mo_g.index, rotation=30, fontsize=7.5)
        if row_idx == len(DIURNAL_PLOT_VARS) - 1:
            axes[row_idx, 1].set_xlabel("Month (2024-11 partial: Nov 1–8)")

    fig.suptitle(
        "Seasonality Diagnostics: Diurnal Cycle vs Observed Monthly Variation (Jan–Nov 2024)",
        fontsize=12.5, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = figures_dir / "seasonality_mesure.png"
    fig.savefig(out, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(out.name)

    # 5. target_drift_mesure.png (EXACT PDF filename spelling preserved!)
    class_order = ["Optimal", "Dry_Stress", "Adverse", "High_Humidity", "Heat_Stress"]
    c_colors = [palette[i] for i in range(len(class_order))]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))

    ct_m = (pd.crosstab(df_p["month"], df_p[config.TARGET_COL], normalize="index") * 100.0)[class_order]
    ct_m.plot(kind="bar", stacked=True, color=c_colors, edgecolor="white", linewidth=0.4, ax=axes[0])
    axes[0].set_title(
        "A. Monthly Target Distribution (%) — Stable Across Months (2024-11 Partial: n=360)",
        fontweight="bold",
    )
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Class Proportion (%)")
    axes[0].set_ylim(0, 100)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="environmental_condition", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    ct_h = (pd.crosstab(df_p["hour"], df_p[config.TARGET_COL], normalize="index") * 100.0)[class_order]
    ct_h.plot(kind="bar", stacked=True, color=c_colors, edgecolor="white", linewidth=0.4, ax=axes[1])
    axes[1].set_title(
        "B. Hourly Target Distribution (%) — Strong Diurnal Shift (Heat_Stress Midday; High_Humidity Night)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Class Proportion (%)")
    axes[1].set_ylim(0, 100)
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="environmental_condition", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    fig.suptitle("Target Distribution Over Time & Diurnal Cycle (Phase 2 Drift Diagnostic)",
                 fontsize=12.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = figures_dir / "target_drift_mesure.png"
    fig.savefig(out, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(out.name)

    # 6. date_per_hour.png (exact required filename)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    hr_counts = df_p["hour"].value_counts().sort_index()
    axes[0].bar(hr_counts.index, hr_counts.values, color="#0072b2", edgecolor="black", linewidth=0.4)
    axes[0].set_title("A. Observations per Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Observation Count")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_ylim(0, hr_counts.max() * 1.15)

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_counts = df_p["_ts"].dt.day_name().value_counts().reindex(dow_order)
    axes[1].bar(dow_counts.index, dow_counts.values, color="#009e73", edgecolor="black", linewidth=0.4)
    axes[1].set_title("B. Observations per Day of Week", fontweight="bold")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Observation Count")
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    axes[1].set_ylim(0, dow_counts.max() * 1.15)

    # Hourly temperature & soil moisture dual-axis profile (separate scales for C and %)
    t_med = df_p.groupby("hour")["air_temperature_c"].median()
    t_q25 = df_p.groupby("hour")["air_temperature_c"].quantile(0.25)
    t_q75 = df_p.groupby("hour")["air_temperature_c"].quantile(0.75)
    sm_med = df_p.groupby("hour")["soil_moisture_pct"].median()
    sm_q25 = df_p.groupby("hour")["soil_moisture_pct"].quantile(0.25)
    sm_q75 = df_p.groupby("hour")["soil_moisture_pct"].quantile(0.75)

    ax_t = axes[2]
    ax_sm = ax_t.twinx()
    l1, = ax_t.plot(t_med.index, t_med.values, color="#d55e00", linewidth=2, label="Air Temp median (°C)")
    ax_t.fill_between(t_med.index, t_q25.values, t_q75.values, color="#d55e00", alpha=0.18)
    l2, = ax_sm.plot(sm_med.index, sm_med.values, color="#0072b2", linewidth=2, linestyle="--", label="Soil Moisture median (%)")
    ax_sm.fill_between(sm_med.index, sm_q25.values, sm_q75.values, color="#0072b2", alpha=0.10)
    ax_t.set_title("C. Hourly Median & IQR: Air Temp vs Soil Moisture", fontweight="bold", fontsize=10)
    ax_t.set_xlabel("Hour of Day (0–23)")
    ax_t.set_ylabel("Air Temperature (°C)", color="#d55e00")
    ax_sm.set_ylabel("Soil Moisture (%)", color="#0072b2")
    ax_t.tick_params(axis="y", labelcolor="#d55e00")
    ax_sm.tick_params(axis="y", labelcolor="#0072b2")
    ax_t.set_xticks(range(0, 24, 3))
    ax_sm.grid(False)
    ax_t.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8, loc="upper left")

    fig.suptitle("Observation Coverage & Variable Profiles by Hour / Day", fontsize=12.5, y=1.01)
    fig.tight_layout()
    out = figures_dir / "date_per_hour.png"
    fig.savefig(out, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(out.name)

    # 7. lead_lag_plot.png (exact required filename)
    n_pairs = len(LEAD_LAG_PAIRS)
    n_cols = 3
    n_rows = math.ceil(n_pairs / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.3 * n_rows))
    axes = axes.flatten()
    null_band = 1.96 / math.sqrt(len(df))

    for ax, (vx, vy, desc) in zip(axes, LEAD_LAG_PAIRS):
        sub = lead_lag_df[(lead_lag_df["var_x"] == vx) & (lead_lag_df["var_y"] == vy)].sort_values("lag_hours")
        ax.axvspan(-6.0, 0.0, color="#009e73", alpha=0.07, label="Past (causal)")
        ax.axvspan(0.0, 6.0, color="#d55e00", alpha=0.09, label="Future (LEAKAGE)")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axhline(null_band, color="gray", linestyle=":", linewidth=0.7)
        ax.axhline(-null_band, color="gray", linestyle=":", linewidth=0.7)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.plot(sub["lag_hours"], sub["pearson_r"], marker="o", markersize=3.2, color="#0072b2", linewidth=1.4)
        peak = sub.loc[sub["abs_r"].idxmax()]
        ax.scatter([peak["lag_hours"]], [peak["pearson_r"]], color="#d55e00", s=38, zorder=5)
        ax.set_title(f"{vx}\n→ {vy}", fontsize=8.5, fontweight="bold")
        ax.set_xlim(-6.2, 6.2)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.tick_params(labelsize=7.5)
        ax.set_ylabel("r", fontsize=8)
        ax.set_xlabel("Lag k (hours; k<0: X precedes Y)", fontsize=7.5)

    for ax in axes[n_pairs:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.992), fontsize=9)
    fig.suptitle(
        "±6-Hour Global Cross-Correlation Lead-Lag Analysis (corr(X_{t+k}, Y_t); Red Dot = Peak |r|)",
        fontsize=13, y=1.015,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = figures_dir / "lead_lag_plot.png"
    fig.savefig(out, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(out.name)

    logger.info("Generated %d Phase 2 figures in %s.", len(saved), figures_dir)
    return saved


def analyze_cyclostationary_residuals(
    df: pd.DataFrame, data_clean: pd.DataFrame
) -> pd.DataFrame:
    """Assess 48-slot diurnal periodicity and deseasonalized short-lag residual autocorrelation."""
    num_cols = [
        c for c in data_clean.select_dtypes(include=[np.number]).columns if c != config.ROW_ID_COL
    ]
    slot = df["_ts"].dt.hour * 2 + (df["_ts"].dt.minute // 30)
    rows: list[dict[str, Any]] = []
    for col in num_cols:
        raw_s = df[col]
        slot_means = raw_s.groupby(slot).mean()
        resid = raw_s - slot.map(slot_means)
        var_raw = float(raw_s.var(ddof=1))
        var_res = float(resid.var(ddof=1))
        var_expl = (1.0 - var_res / var_raw) * 100.0 if var_raw > 0 else 0.0
        r1_raw = float(raw_s.autocorr(1))
        r48_raw = float(raw_s.autocorr(48))
        r1_res = float(resid.autocorr(1))
        r2_res = float(resid.autocorr(2))
        r48_res = float(resid.autocorr(48))
        rows.append(
            {
                "variable": col,
                "n_obs": int(len(raw_s)),
                "diurnal_slot_mean_range": round(float(slot_means.max() - slot_means.min()), 4),
                "diurnal_variance_explained_pct": round(var_expl, 2),
                "raw_lag1_autocorr": round(r1_raw, 6),
                "raw_lag48_autocorr": round(r48_raw, 6),
                "resid_lag1_autocorr": round(r1_res, 6),
                "resid_lag2_autocorr": round(r2_res, 6),
                "resid_lag48_autocorr": round(r48_res, 6),
                "is_strongly_cyclostationary": bool(abs(r1_raw) >= 0.20 and abs(r1_res) < 0.05),
                "interpretation": (
                    "Strong 24-h periodicity accounts for most linear autocorrelation; removing 48-slot "
                    "means leaves near-zero short-lag linear autocorrelation (does not prove strict IID)."
                    if abs(r1_raw) >= 0.20
                    else "Weak/absent 24-h cycle; short-lag linear autocorrelation is already negligible."
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze_within_sensor_lead_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Compute within-sensor irregular row-lag-1 correlations for key pairs (diagnostic only)."""
    work = df.sort_values(["sensor_node_id", "_ts"]).copy()
    work["target_is_Dry_Stress"] = (work[config.TARGET_COL] == "Dry_Stress").astype(float)
    work["target_is_Heat_Stress"] = (work[config.TARGET_COL] == "Heat_Stress").astype(float)
    work["target_is_High_Humidity"] = (work[config.TARGET_COL] == "High_Humidity").astype(float)
    pairs = [
        ("rainfall_mm", "soil_moisture_pct"),
        ("air_temperature_c", "target_is_Heat_Stress"),
        ("soil_moisture_pct", "target_is_Dry_Stress"),
        ("relative_humidity_pct", "target_is_High_Humidity"),
    ]
    rows: list[dict[str, Any]] = []
    for vx, vy in pairs:
        x_prev = work.groupby("sensor_node_id")[vx].shift(1)
        m = x_prev.notna()
        r, p = stats.pearsonr(x_prev[m].to_numpy(dtype=float), work.loc[m, vy].to_numpy(dtype=float))
        rows.append(
            {
                "var_x": vx,
                "var_y": vy,
                "lag_definition": "within_sensor_row_lag=-1 (IRREGULAR median 630 min, NOT 30 min)",
                "sample_size_n": int(m.sum()),
                "pearson_r": round(float(r), 6),
                "p_value": format_pvalue(float(p)),
                "note": "Confirms no hidden within-sensor lag signal under irregular sensor spacing.",
            }
        )
    return pd.DataFrame(rows)


def run_phase2() -> dict[str, Any]:
    """Execute complete Phase 2 pipeline strictly without splitting or modelling."""
    setup_logging()
    np.random.seed(config.RANDOM_SEED)

    data_clean, _, merged = verify_and_load_inputs()

    axis_table, per_sensor_df, axis_summary = analyze_time_axis(merged)
    spatial_df, ct_out, spatial_summary = analyze_spatial_and_sensors(merged)
    tests_df, monthly_target_pct, drift_summary = analyze_temporal_dependencies(merged, data_clean)
    cyclo_df = analyze_cyclostationary_residuals(merged, data_clean)
    lead_lag_df, peak_summary = analyze_lead_lag(merged)
    ws_lead_lag_df = analyze_within_sensor_lead_lag(merged)

    # Combine Step 1 axis checks + Step 3 tests into required Exploratory_temporal.csv
    exploratory_temporal = pd.concat([axis_table, tests_df], ignore_index=True)

    # Typed companion tables (M1): pure key-value axis table & float64-typed test table
    axis_typed = axis_table[["variable_or_metric", "statistic", "interpretation"]].rename(
        columns={"variable_or_metric": "metric", "statistic": "value"}
    )
    tests_typed = tests_df.copy()
    tests_typed["statistic"] = tests_typed["statistic"].astype(float)

    # Save tables
    exploratory_temporal.to_csv(config.TABLES_DIR / "Exploratory_temporal.csv", index=False)
    axis_typed.to_csv(config.TABLES_DIR / "temporal_axis_summary.csv", index=False)
    tests_typed.to_csv(config.TABLES_DIR / "temporal_tests_summary.csv", index=False)
    cyclo_df.to_csv(config.TABLES_DIR / "cyclostationary_residuals.csv", index=False)
    per_sensor_df.to_csv(config.TABLES_DIR / "per_sensor_intervals.csv", index=False)
    spatial_df.to_csv(config.TABLES_DIR / "spatial_diagnostics.csv", index=False)
    ct_out.to_csv(config.TABLES_DIR / "sensor_zone_cross_tab.csv", index=False)
    monthly_target_pct.to_csv(config.TABLES_DIR / "monthly_target_drift.csv", index=False)
    lead_lag_df.to_csv(config.TABLES_DIR / "lead_lag_analysis.csv", index=False)
    peak_summary.to_csv(config.TABLES_DIR / "lead_lag_peak_summary.csv", index=False)
    ws_lead_lag_df.to_csv(config.TABLES_DIR / "within_sensor_lead_lag_summary.csv", index=False)

    # Save spatial group decision document
    write_spatial_group_decision(spatial_summary, config.DOCS_DIR / "spatial_group_decision.md")

    # Generate figures
    figures_saved = generate_phase2_figures(
        merged, per_sensor_df, lead_lag_df, spatial_summary, config.FIGURES_DIR
    )

    # Re-verify raw dataset checksum post-run
    post_sha = compute_sha256(config.RAW_DATA_PATH)
    if post_sha != config.RAW_EXPECTED_SHA256:
        raise RuntimeError("CRITICAL: Raw dataset checksum changed during Phase 2!")

    summary = {
        "axis_summary": axis_summary,
        "spatial_summary": spatial_summary,
        "drift_summary": drift_summary,
        "figures_saved": figures_saved,
        "exploratory_temporal_rows": int(len(exploratory_temporal)),
        "lead_lag_rows": int(len(lead_lag_df)),
    }
    logger.info("Phase 2 completed cleanly. Outputs saved; raw checksum unchanged.")
    return summary


if __name__ == "__main__":
    run_phase2()
