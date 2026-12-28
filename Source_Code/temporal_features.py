"""Step 10 — Reproducible deterministic temporal features (development rows only).

Generates `hour_sin` and `hour_cos` strictly for the 11,962 development rows
listed in `data/processed/dev_index.csv` (excluding all 48 gap rows and all
2,990 final-test rows), without target leakage, lookback history, or
modification of `data_clean.csv` or any Phase 1–4.2 artifact.

Explicit scientific omission:
- `lag_1` and `lag_2` are NOT generated because:
  1. Individual sensor series are irregularly sampled (median consecutive diff
     630.0 min; only 3.32% of 14,970 pairs equal 30 min; within-sensor lag-1
     diagnostic |r| <= 0.0226).
  2. On the global 30-min axis, consecutive rows come from different sensors,
     and after removing the 48 half-hour slot means, residual linear lag-1/lag-2
     autocorrelations collapse to |r| <= 0.0118 / <= 0.0102 across all top diurnal
     predictors.

Never reads `test_index.csv`, `gap_index.csv`, target values, or final-test features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from Source_Code import config

SCRIPT_VERSION = "1.1.0"
DEV_INDEX_CSV = config.PROCESSED_DIR / "dev_index.csv"
TEMPORAL_FEATURES_CSV = config.PROCESSED_DIR / "temporal_features.csv"
TEMPORAL_FEATURES_MANIFEST = config.PROCESSED_DIR / "temporal_feature_manifest.json"
TEMPORAL_FEATURE_COLS: tuple[str, ...] = ("hour_sin", "hour_cos")
EXPECTED_DEV_ROWS = 11962
EXPECTED_GAP_ROWS_EXCLUDED = 48
EXPECTED_TEST_ROWS_EXCLUDED = 2990


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute contemporaneous cyclical hour-of-day features from row_id + timestamp.

    Uses continuous fractional hour ``hour + minute / 60 + second / 3600``
    (exact 48-slot resolution on the verified 30-minute timeline; identical to
    integer ``hour`` at ``:00``). Stateless, zero target access, zero lookback
    rows, zero NaNs.
    """
    required = [config.ROW_ID_COL, config.TIMESTAMP_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s) for temporal features: {missing}")

    row_ids = df[config.ROW_ID_COL]
    if row_ids.isna().any():
        raise ValueError("row_id contains missing values.")
    if row_ids.duplicated().any():
        raise ValueError("row_id contains duplicate values.")

    ts = pd.to_datetime(df[config.TIMESTAMP_COL], errors="raise")
    if ts.isna().any():
        raise ValueError("timestamp contains unparseable or missing values.")

    hour_fraction = (
        ts.dt.hour.to_numpy(dtype=np.float64)
        + (ts.dt.minute.to_numpy(dtype=np.float64) / 60.0)
        + (ts.dt.second.to_numpy(dtype=np.float64) / 3600.0)
    )

    angle = (2.0 * np.pi * hour_fraction) / 24.0
    hour_sin = np.sin(angle)
    hour_cos = np.cos(angle)

    if not np.isfinite(hour_sin).all() or not np.isfinite(hour_cos).all():
        raise ValueError("Non-finite value produced in hour_sin or hour_cos.")
    norm_err = np.max(np.abs((hour_sin ** 2 + hour_cos ** 2) - 1.0))
    if norm_err > 1e-12:
        raise ValueError(f"Unit-circle identity violated (max error {norm_err:.3e}).")

    out = pd.DataFrame(
        {
            config.ROW_ID_COL: row_ids.astype(np.int64).to_numpy(),
            config.TIMESTAMP_COL: df[config.TIMESTAMP_COL].astype(str).to_numpy(),
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
        }
    )
    return out


def _read_phase2_evidence() -> dict[str, Any]:
    """Read verified Phase 2 diagnostic summaries dynamically for the manifest."""
    evidence: dict[str, Any] = {}
    axis_p = config.TABLES_DIR / "temporal_axis_summary.csv"
    if axis_p.exists():
        ax = pd.read_csv(axis_p).set_index("metric")["value"].to_dict()
        evidence["global_axis_regular_30min"] = str(ax.get("global_axis_regular_30min"))
        evidence["within_sensor_median_diff_min"] = float(ax["within_sensor_median_diff_min"])
        evidence["within_sensor_exact_30min_pct"] = float(ax["within_sensor_exact_30min_pct"])

    ws_p = config.TABLES_DIR / "within_sensor_lead_lag_summary.csv"
    if ws_p.exists():
        ws = pd.read_csv(ws_p)
        evidence["within_sensor_lag1_max_abs_r"] = float(ws["pearson_r"].abs().max())

    cyc_p = config.TABLES_DIR / "cyclostationary_residuals.csv"
    if cyc_p.exists():
        cyc = pd.read_csv(cyc_p)
        strong = cyc[cyc["is_strongly_cyclostationary"].astype(bool)]
        evidence["strongly_cyclostationary_vars_count"] = int(len(strong))
        evidence["diurnal_var_explained_pct_min"] = float(
            strong["diurnal_variance_explained_pct"].min()
        )
        evidence["diurnal_var_explained_pct_max"] = float(
            strong["diurnal_variance_explained_pct"].max()
        )
        evidence["deseasonalized_resid_lag1_max_abs_r"] = float(
            strong["resid_lag1_autocorr"].abs().max()
        )
        evidence["deseasonalized_resid_lag2_max_abs_r"] = float(
            strong["resid_lag2_autocorr"].abs().max()
        )

    tt_p = config.TABLES_DIR / "temporal_tests_summary.csv"
    if tt_p.exists():
        tt = pd.read_csv(tt_p)
        hr = tt[
            (tt["section"] == "target_persistence_and_drift")
            & (tt["lag_or_param"] == "hours=0..23")
        ]
        if not hr.empty:
            evidence["target_hourly_chi2_stat"] = float(hr["statistic"].iloc[0])
            evidence["target_hourly_p_value_display"] = str(hr["p_value"].iloc[0])
            evidence["target_hourly_note"] = str(hr["interpretation"].iloc[0])
    return evidence


def generate_temporal_features(
    *,
    input_csv: Path = config.PROCESSED_DIR / "data_clean.csv",
    dev_index_csv: Path = DEV_INDEX_CSV,
    output_csv: Path = TEMPORAL_FEATURES_CSV,
    manifest_path: Path = TEMPORAL_FEATURES_MANIFEST,
    raw_csv: Path = config.RAW_DATA_PATH,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build and write development-only Step 10 temporal features CSV and manifest."""
    if not overwrite and output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_csv}")
    if not overwrite and manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")

    raw_sha = _sha256_file(raw_csv)
    if raw_sha != config.RAW_EXPECTED_SHA256:
        raise ValueError(
            f"Raw dataset SHA-256 mismatch: {raw_sha} != {config.RAW_EXPECTED_SHA256}"
        )

    input_sha = _sha256_file(input_csv)
    dev_index_sha = _sha256_file(dev_index_csv)

    # Read only row_id and timestamp from dev_index.csv and verify against data_clean.csv
    dev_idx = pd.read_csv(dev_index_csv, usecols=[config.ROW_ID_COL, config.TIMESTAMP_COL])
    if len(dev_idx) != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_DEV_ROWS} development rows in {dev_index_csv}, found {len(dev_idx)}."
        )
    if dev_idx[config.ROW_ID_COL].isna().any() or dev_idx[config.ROW_ID_COL].duplicated().any():
        raise ValueError("dev_index.csv contains missing or duplicate row_id values.")

    # Cross-check timestamps strictly on dev row_ids (never reads target or non-dev features)
    clean_ids_ts = pd.read_csv(input_csv, usecols=[config.ROW_ID_COL, config.TIMESTAMP_COL])
    clean_dev_ts = clean_ids_ts[
        clean_ids_ts[config.ROW_ID_COL].isin(set(dev_idx[config.ROW_ID_COL].astype(int)))
    ].copy()
    merged_check = dev_idx.merge(
        clean_dev_ts,
        on=config.ROW_ID_COL,
        how="inner",
        validate="one_to_one",
        suffixes=("_dev", "_clean"),
    )
    if len(merged_check) != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"dev_index.csv / data_clean.csv row_id alignment mismatch: {len(merged_check)} != {EXPECTED_DEV_ROWS}."
        )
    if (
        merged_check[f"{config.TIMESTAMP_COL}_dev"].astype(str)
        != merged_check[f"{config.TIMESTAMP_COL}_clean"].astype(str)
    ).any():
        raise ValueError("Timestamp mismatch between dev_index.csv and data_clean.csv on dev rows.")

    dev_df_for_features = dev_idx.sort_values(config.ROW_ID_COL).reset_index(drop=True)
    feats_df = build_temporal_features(dev_df_for_features)
    if len(feats_df) != EXPECTED_DEV_ROWS:
        raise ValueError(f"Expected {EXPECTED_DEV_ROWS} feature rows, got {len(feats_df)}.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "w" if overwrite else "x"
    with output_csv.open(write_mode, encoding="utf-8", newline="") as f:
        feats_df.to_csv(f, index=False, float_format="%.12f")

    output_sha = _sha256_file(output_csv)
    phase2_evidence = _read_phase2_evidence()

    manifest: dict[str, Any] = {
        "step": "Step 10 — Temporal Feature Engineering (Development Rows Only)",
        "script": "Source_Code/temporal_features.py",
        "script_version": SCRIPT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "development_only",
        "source_index": str(dev_index_csv.relative_to(config.PROJECT_ROOT).as_posix())
        if dev_index_csv.is_relative_to(config.PROJECT_ROOT)
        else str(dev_index_csv),
        "source_index_sha256": dev_index_sha,
        "source_csv": str(input_csv.relative_to(config.PROJECT_ROOT).as_posix())
        if input_csv.is_relative_to(config.PROJECT_ROOT)
        else str(input_csv),
        "source_csv_sha256": input_sha,
        "raw_dataset_sha256": raw_sha,
        "output_csv": str(output_csv.relative_to(config.PROJECT_ROOT).as_posix())
        if output_csv.is_relative_to(config.PROJECT_ROOT)
        else str(output_csv),
        "output_csv_sha256": output_sha,
        "row_count": int(len(feats_df)),
        "gap_rows_excluded": EXPECTED_GAP_ROWS_EXCLUDED,
        "test_rows_excluded": EXPECTED_TEST_ROWS_EXCLUDED,
        "columns": list(feats_df.columns),
        "target_accessed": False,
        "final_test_accessed": False,
        "source_columns_used": [config.ROW_ID_COL, config.TIMESTAMP_COL],
        "generated_features": [
            {
                "name": "hour_sin",
                "formula": "sin(2 * pi * (hour + minute / 60 + second / 3600) / 24)",
                "range": [float(feats_df["hour_sin"].min()), float(feats_df["hour_sin"].max())],
                "dtype": "float64",
                "n_missing": int(feats_df["hour_sin"].isna().sum()),
            },
            {
                "name": "hour_cos",
                "formula": "cos(2 * pi * (hour + minute / 60 + second / 3600) / 24)",
                "range": [float(feats_df["hour_cos"].min()), float(feats_df["hour_cos"].max())],
                "dtype": "float64",
                "n_missing": int(feats_df["hour_cos"].isna().sum()),
            },
        ],
        "fractional_hour_note": (
            "Uses continuous fractional hour (hour + minute/60 + second/3600) to distinguish "
            "all 48 half-hour slots smoothly on the verified 30-minute timeline; agrees "
            "identically with integer sin(2*pi*hour/24) and cos(2*pi*hour/24) at :00 timestamps."
        ),
        "lag_direction": "none (contemporaneous deterministic function of current timestamp t)",
        "lookback_window_steps": 0,
        "temporal_gap_impact": "None — 48-row (24 h) global gap requirement remains fully valid.",
        "grouping_by_sensor": (
            "Not applicable to hour_sin/hour_cos (timestamp-only deterministic transform). "
            "No sensor-grouped lags were created."
        ),
        "boundary_handling": "Zero initial dev rows dropped; zero NaN values; zero cross-fold shifting.",
        "availability_assumption": (
            "Current observation timestamp t is always known at prediction time (h = 0 "
            "concurrent classification). Zero future information, zero gap rows, and zero "
            "final-test rows are included in temporal_features.csv."
        ),
        "omitted_lag_features": {
            "omitted": ["lag_1", "lag_2", "rolling_statistics"],
            "status": "SCIENTIFICALLY_JUSTIFIED_OMISSION",
            "reasons": [
                "Individual sensor observations are irregularly spaced (median 630.0 min; "
                "only 3.32% of consecutive pairs are 30 min), invalidating fixed-step "
                "within-sensor lag-1/lag-2 semantics.",
                "Within-sensor lag-1 diagnostic associations are negligible (|r| <= 0.0226).",
                "On the global 30-min axis, consecutive rows originate from different sensor "
                "nodes, and after removing the 48 half-hour slot means, residual linear "
                "autocorrelations drop to |r| <= 0.0118 (lag-1) and <= 0.0102 (lag-2).",
            ],
        },
        "phase2_justification_evidence": phase2_evidence,
    }

    with manifest_path.open(write_mode, encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate development-only Step 10 temporal features.")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing temporal_features.csv and temporal_feature_manifest.json.",
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    m = generate_temporal_features(overwrite=args.overwrite)
    print(
        f"Generated dev-only Step 10 temporal features: {m['output_csv']} "
        f"({m['row_count']} rows, scope={m['scope']}, sha256={m['output_csv_sha256'][:12]}...)"
    )
