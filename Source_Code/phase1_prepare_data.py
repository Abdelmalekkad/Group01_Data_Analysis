"""Phase 1 — Initial Data Preparation, Integrity Audit, and EDA.

Scope strictly limited to Phase 1:
- NO imputation, scaling, learned clipping, feature selection, resampling
- NO train/validation/test splitting
- NO model training or hyperparameter tuning
- Raw dataset is opened read-only and verified against baseline SHA-256
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive headless backend for reproducible rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import scipy
from scipy import stats

from Source_Code import config

logger = logging.getLogger("phase1")


def setup_logging() -> None:
    """Configure concise structured logging."""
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
    """Compute SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_integrity(raw_path: Path) -> dict[str, Any]:
    """Verify raw dataset exists, byte size and SHA-256 match baseline."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    byte_size = raw_path.stat().st_size
    sha256 = compute_sha256(raw_path)

    with raw_path.open("r", encoding="utf-8") as fh:
        raw_line_count = sum(1 for _ in fh)

    if sha256 != config.RAW_EXPECTED_SHA256:
        raise ValueError(
            f"Raw dataset SHA-256 mismatch! Expected {config.RAW_EXPECTED_SHA256}, "
            f"got {sha256}. Refusing to proceed."
        )
    if byte_size != config.RAW_EXPECTED_BYTES:
        raise ValueError(
            f"Raw dataset byte size mismatch! Expected {config.RAW_EXPECTED_BYTES}, "
            f"got {byte_size}."
        )

    logger.info(
        "Raw dataset integrity verified: %s (%d bytes, %d lines, SHA-256=%s...)",
        raw_path.name,
        byte_size,
        raw_line_count,
        sha256[:12],
    )
    return {
        "filename": raw_path.name,
        "relative_path": str(raw_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
        "byte_size": byte_size,
        "raw_line_count_incl_header": raw_line_count,
        "sha256": sha256,
        "sha256_matches_audit_baseline": True,
    }


def load_raw_data(raw_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSV read-only and attach permanent row_id preserving original order."""
    df = pd.read_csv(raw_path)
    df_str = pd.read_csv(raw_path, dtype=str, keep_default_na=False)

    if df.shape != (config.RAW_EXPECTED_ROWS, config.RAW_EXPECTED_COLS):
        raise ValueError(
            f"Unexpected raw shape {df.shape}; expected "
            f"({config.RAW_EXPECTED_ROWS}, {config.RAW_EXPECTED_COLS})."
        )
    if list(df.columns) != list(df_str.columns):
        raise ValueError("Column mismatch between typed and raw-string loads.")
    if config.ROW_ID_COL in df.columns:
        raise ValueError(f"Column '{config.ROW_ID_COL}' unexpectedly already exists in raw CSV.")

    row_ids = np.arange(len(df), dtype=np.int64)
    df.insert(0, config.ROW_ID_COL, row_ids)
    df_str.insert(0, config.ROW_ID_COL, row_ids.astype(str))
    logger.info("Loaded %d rows x %d raw columns; assigned permanent row_id [0..%d].",
                len(df), config.RAW_EXPECTED_COLS, len(df) - 1)
    return df, df_str


def _semantic_role(col: str) -> str:
    if col == config.ROW_ID_COL:
        return "row_identifier"
    if col == config.TIMESTAMP_COL:
        return "timestamp"
    if col == config.TARGET_COL:
        return "target"
    if col in config.EXCLUDED_LEAKAGE_COLS:
        return "excluded_leakage_audit_only"
    if col in config.METADATA_COLS:
        return "audit_spatial_device_metadata"
    if col in config.TARGET_RULE_COLS:
        return "retained_raw_predictor_target_rule_input"
    return "retained_raw_predictor"


def run_data_quality_audit(
    df: pd.DataFrame, df_str: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit missing values, sentinels, whitespace, duplicates, timestamps, domain bounds."""
    raw_cols = [c for c in df.columns if c != config.ROW_ID_COL]

    exact_dups = int(df.duplicated(subset=raw_cols).sum())
    dups_excl_ts = int(
        df.duplicated(subset=[c for c in raw_cols if c != config.TIMESTAMP_COL]).sum()
    )
    dup_ts = int(df.duplicated(subset=[config.TIMESTAMP_COL]).sum())
    dup_ts_sensor = int(
        df.duplicated(subset=[config.TIMESTAMP_COL, "sensor_node_id"]).sum()
    )

    # Timestamp checks (global and within-sensor summary)
    ts_str = df_str[config.TIMESTAMP_COL]
    regex_valid = int(ts_str.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$").sum())
    ts = pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    ts_parse_failures = int(ts.isna().sum())
    ts_sorted = ts.sort_values().reset_index(drop=True)
    global_diffs_min = ts_sorted.diff().dropna().dt.total_seconds() / 60.0
    exact_30min_global = int((global_diffs_min == config.EXPECTED_INTERVAL_MINUTES).sum())
    expected_slots = int(
        (ts.max() - ts.min()) / pd.Timedelta(minutes=config.EXPECTED_INTERVAL_MINUTES)
    ) + 1
    missing_global_slots = expected_slots - int(ts.nunique())

    # Within-sensor irregularity snapshot (documented, full analysis deferred to Phase 2)
    tmp = pd.DataFrame({"sensor_node_id": df["sensor_node_id"], "ts": ts}).sort_values(
        ["sensor_node_id", "ts"]
    )
    within_diffs_min = tmp.groupby("sensor_node_id")["ts"].diff().dropna().dt.total_seconds() / 60.0

    timestamp_summary: dict[str, Any] = {
        "format_expected": "YYYY-MM-DD HH:MM:SS",
        "format_valid_count": regex_valid,
        "parse_failures": ts_parse_failures,
        "min_timestamp": str(ts.min()),
        "max_timestamp": str(ts.max()),
        "duration": str(ts.max() - ts.min()),
        "is_monotonically_increasing": bool(ts.is_monotonic_increasing),
        "is_strictly_increasing": bool(ts.is_monotonic_increasing and ts.is_unique),
        "expected_interval_minutes": config.EXPECTED_INTERVAL_MINUTES,
        "global_consecutive_pairs": int(len(global_diffs_min)),
        "global_exact_30min_pairs": exact_30min_global,
        "expected_30min_slots": expected_slots,
        "observed_unique_timestamps": int(ts.nunique()),
        "missing_global_30min_slots": missing_global_slots,
        "global_axis_regular_30min": bool(
            exact_30min_global == len(global_diffs_min) and missing_global_slots == 0
        ),
        "within_sensor_consecutive_pairs": int(len(within_diffs_min)),
        "within_sensor_exact_30min_pairs": int((within_diffs_min == 30.0).sum()),
        "within_sensor_exact_30min_pct": round(float((within_diffs_min == 30.0).mean() * 100.0), 3),
        "within_sensor_diff_min_minutes": float(within_diffs_min.min()),
        "within_sensor_diff_median_minutes": float(within_diffs_min.median()),
        "within_sensor_diff_mean_minutes": round(float(within_diffs_min.mean()), 2),
        "within_sensor_diff_max_minutes": float(within_diffs_min.max()),
    }

    records: list[dict[str, Any]] = []
    for col in raw_cols:
        series = df[col]
        raw_s = df_str[col]
        n_rows = len(series)
        n_null = int(series.isna().sum())
        lowered = raw_s.str.strip().str.lower()
        n_sentinel = int(lowered.isin(config.MISSING_SENTINELS).sum())
        n_ws = int((raw_s != raw_s.str.strip()).sum())
        nunique = int(series.nunique(dropna=False))

        invalid_dtype_count = 0
        invalid_value_count = 0
        domain_rule_desc = "valid string/categorical label"
        notes = ""

        if col == config.TIMESTAMP_COL:
            invalid_dtype_count = ts_parse_failures
            invalid_value_count = n_rows - regex_valid
            domain_rule_desc = "ISO YYYY-MM-DD HH:MM:SS; regular 30-min global axis"
            notes = (
                f"range={timestamp_summary['min_timestamp']} to "
                f"{timestamp_summary['max_timestamp']}; "
                f"missing_global_slots={missing_global_slots}"
            )
        elif col in config.DOMAIN_RULES:
            domain_rule_desc, lo, hi, hi_incl = config.DOMAIN_RULES[col]
            coerced = pd.to_numeric(raw_s, errors="coerce")
            invalid_dtype_count = int(coerced.isna().sum())
            if hi_incl:
                bad = (series < lo) | (series > hi)
            else:
                bad = (series < lo) | (series >= hi)
            invalid_value_count = int(bad.sum())
            n_exact_min = int((series == series.min()).sum())
            n_exact_max = int((series == series.max()).sum())
            if n_exact_min > 10 or n_exact_max > 10:
                notes = (
                    f"boundary_clustering: exact_min({series.min()})={n_exact_min}, "
                    f"exact_max({series.max()})={n_exact_max}"
                )
        elif col in config.EXCLUDED_LEAKAGE_COLS:
            notes = "direct target leakage (1:1 Dry_Stress identity); excluded from data_clean.csv"
        elif col == config.TARGET_COL:
            notes = "5-class categorical target variable"

        if col in config.TARGET_RULE_COLS:
            extra = "retained raw measurement; input to deterministic target rule"
            notes = f"{notes}; {extra}" if notes else extra

        if col == "evapotranspiration_mm":
            daily_sums = (
                df.assign(_date=ts.dt.date)
                .groupby("_date")["evapotranspiration_mm"]
                .agg(["count", "sum"])
            )
            full_days = daily_sums[daily_sums["count"] == 48]["sum"]
            et_note = (
                f"unresolved_unit_plausibility_anomaly: complete-day 48-slot sums range "
                f"{full_days.min():.2f}-{full_days.max():.2f} mm/day "
                f"(mean {full_days.mean():.2f} mm/day), exceeding typical daily ET magnitudes "
                f"without authoritative unit documentation; raw values retained unmodified"
            )
            notes = f"{notes}; {et_note}" if notes else et_note

        records.append(
            {
                "column_name": col,
                "inferred_dtype": str(series.dtype),
                "semantic_role": _semantic_role(col),
                "row_count": n_rows,
                "non_null_count": n_rows - n_null,
                "missing_count": n_null,
                "missing_pct": round(n_null / n_rows * 100.0, 4),
                "sentinel_missing_count": n_sentinel,
                "whitespace_issue_count": n_ws,
                "nunique": nunique,
                "exact_duplicate_rows_global": exact_dups,
                "duplicate_rows_excl_timestamp_global": dups_excl_ts,
                "duplicate_timestamps_global": dup_ts,
                "duplicate_timestamp_sensor_pairs_global": dup_ts_sensor,
                "invalid_dtype_count": invalid_dtype_count,
                "domain_rule": domain_rule_desc,
                "invalid_value_count": invalid_value_count,
                "timestamp_parse_failures": ts_parse_failures if col == config.TIMESTAMP_COL else 0,
                "notes": notes,
            }
        )

    dq_df = pd.DataFrame(records)
    logger.info(
        "Data quality audit complete: nulls=%d, sentinels=%d, exact_dups=%d, dup_ts=%d, "
        "global_30min_regular=%s, within_sensor_30min_pct=%.2f%%",
        int(dq_df["missing_count"].sum()),
        int(dq_df["sentinel_missing_count"].sum()),
        exact_dups,
        dup_ts,
        timestamp_summary["global_axis_regular_30min"],
        timestamp_summary["within_sensor_exact_30min_pct"],
    )
    return dq_df, timestamp_summary


def build_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact count and percentage distribution of target classes."""
    vc = df[config.TARGET_COL].value_counts(dropna=False)
    total = len(df)
    majority_count = int(vc.max())

    rows = []
    for rank, (label, count) in enumerate(vc.items(), start=1):
        count_int = int(count)
        rows.append(
            {
                "target_column": config.TARGET_COL,
                "class_label": str(label),
                "count": count_int,
                "percentage": round(count_int / total * 100.0, 4),
                "proportion": round(count_int / total, 6),
                "rank": rank,
                "majority_to_class_ratio": round(majority_count / count_int, 4),
            }
        )
    return pd.DataFrame(rows)


def build_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for all numeric raw columns."""
    raw_num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != config.ROW_ID_COL
    ]
    rows = []
    for col in raw_num_cols:
        s = df[col]
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        lo_fence = q25 - 1.5 * iqr
        hi_fence = q75 + 1.5 * iqr
        iqr_outliers = int(((s < lo_fence) | (s > hi_fence)).sum())
        mn = float(s.min())
        mx = float(s.max())
        rows.append(
            {
                "column_name": col,
                "dataset_role": _semantic_role(col),
                "count": int(s.count()),
                "n_missing": int(s.isna().sum()),
                "mean": round(float(s.mean()), 6),
                "std": round(float(s.std(ddof=1)), 6),
                "min": round(mn, 6),
                "p01": round(float(s.quantile(0.01)), 6),
                "p05": round(float(s.quantile(0.05)), 6),
                "q25": round(q25, 6),
                "median": round(float(s.median()), 6),
                "q75": round(q75, 6),
                "p95": round(float(s.quantile(0.95)), 6),
                "p99": round(float(s.quantile(0.99)), 6),
                "max": round(mx, 6),
                "iqr": round(iqr, 6),
                "skewness": round(float(s.skew()), 6),
                "kurtosis": round(float(s.kurtosis()), 6),
                "n_zero": int((s == 0).sum()),
                "n_negative": int((s < 0).sum()),
                "n_iqr_outliers": iqr_outliers,
                "iqr_outlier_pct": round(iqr_outliers / len(s) * 100.0, 4),
                "n_exact_min": int((s == mn).sum()),
                "n_exact_max": int((s == mx).sum()),
            }
        )
    return pd.DataFrame(rows)


def _cramers_v(ct: pd.DataFrame) -> tuple[float, float, float]:
    """Compute Cramér's V, chi2 statistic, and p-value from a contingency table."""
    chi2, p_val, _, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    r, k = ct.shape
    denom = max(min(r - 1, k - 1), 1)
    v = float(np.sqrt(chi2 / (n * denom)))
    return v, float(chi2), float(p_val)


def evaluate_target_rule(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate the deterministic threshold cascade under both strict and mixed conventions.

    Mixed inequality baseline:
      1. soil_moisture_pct <= 35.0 -> Dry_Stress
      2. else air_temperature_c >= 34.0 -> Heat_Stress
      3. else relative_humidity_pct >= 85.0 -> High_Humidity
      4. else (20.0 < T <= 32.0) & (45.0 < RH < 80.0) & (35.0 < SM <= 70.0) -> Optimal
      5. else -> Adverse

    Strict inequality variant:
      1. soil_moisture_pct < 35.0 -> Dry_Stress
      2. else air_temperature_c > 34.0 -> Heat_Stress
      3. else relative_humidity_pct > 85.0 -> High_Humidity
      4. else (20.0 < T < 32.0) & (45.0 < RH < 80.0) & (35.0 < SM < 70.0) -> Optimal
      5. else -> Adverse
    """
    sm = df["soil_moisture_pct"]
    at = df["air_temperature_c"]
    rh = df["relative_humidity_pct"]
    y = df[config.TARGET_COL]

    # Mixed inequalities
    m_dry = sm <= 35.0
    m_heat = (~m_dry) & (at >= 34.0)
    m_hum = (~m_dry) & (~m_heat) & (rh >= 85.0)
    m_opt = (
        (~m_dry)
        & (~m_heat)
        & (~m_hum)
        & (at > 20.0)
        & (at <= 32.0)
        & (rh > 45.0)
        & (rh < 80.0)
        & (sm > 35.0)
        & (sm <= 70.0)
    )
    mixed_pred = np.where(
        m_dry,
        "Dry_Stress",
        np.where(
            m_heat,
            "Heat_Stress",
            np.where(m_hum, "High_Humidity", np.where(m_opt, "Optimal", "Adverse")),
        ),
    )

    # Strict inequalities
    s_dry = sm < 35.0
    s_heat = (~s_dry) & (at > 34.0)
    s_hum = (~s_dry) & (~s_heat) & (rh > 85.0)
    s_opt = (
        (~s_dry)
        & (~s_heat)
        & (~s_hum)
        & (at > 20.0)
        & (at < 32.0)
        & (rh > 45.0)
        & (rh < 80.0)
        & (sm > 35.0)
        & (sm < 70.0)
    )
    strict_pred = np.where(
        s_dry,
        "Dry_Stress",
        np.where(
            s_heat,
            "Heat_Stress",
            np.where(s_hum, "High_Humidity", np.where(s_opt, "Optimal", "Adverse")),
        ),
    )

    y_arr = y.to_numpy()
    mixed_mismatch = mixed_pred != y_arr
    strict_mismatch = strict_pred != y_arr
    any_mismatch = mixed_mismatch | strict_mismatch

    exc_df = df.loc[
        any_mismatch,
        [
            config.ROW_ID_COL,
            config.TIMESTAMP_COL,
            "soil_moisture_pct",
            "air_temperature_c",
            "relative_humidity_pct",
            config.TARGET_COL,
        ],
    ].copy()
    exc_df["mismatch_under_strict"] = strict_mismatch[any_mismatch]
    exc_df["mismatch_under_mixed"] = mixed_mismatch[any_mismatch]
    exc_df["strict_prediction"] = strict_pred[any_mismatch]
    exc_df["mixed_prediction"] = mixed_pred[any_mismatch]
    # Keep legacy column alias for backward compatibility
    exc_df["cascade_prediction"] = mixed_pred[any_mismatch]

    boundary_cols: list[str] = []
    boundary_notes: list[str] = []
    for _, row in exc_df.iterrows():
        hits = []
        if row["soil_moisture_pct"] in (35.0, 70.0):
            hits.append(f"soil_moisture_pct=={row['soil_moisture_pct']:.2f}")
        if row["air_temperature_c"] in (20.0, 32.0, 34.0):
            hits.append(f"air_temperature_c=={row['air_temperature_c']:.2f}")
        if row["relative_humidity_pct"] in (45.0, 80.0, 85.0):
            hits.append(f"relative_humidity_pct=={row['relative_humidity_pct']:.2f}")
        boundary_cols.append("; ".join(hits) if hits else "NON_BOUNDARY")
        boundary_notes.append(
            "Exact 2-decimal rounding boundary; synthetic generator likely evaluated "
            "the threshold before 2-decimal rounding, so strict vs mixed inequalities "
            "disagree only on these boundary points."
            if hits
            else "Unexpected non-boundary mismatch — requires investigation!"
        )

    exc_df["matched_threshold_boundary"] = boundary_cols
    exc_df["explanation"] = boundary_notes
    exc_df = exc_df.sort_values(config.ROW_ID_COL).reset_index(drop=True)

    # Also verify irrigation 1:1 exact matches
    dry_mask = y == "Dry_Stress"
    irr_matches = {
        "irrigation_status_on_equals_dry_stress": bool(
            ((df["irrigation_status"] == "On") == dry_mask).all()
        ),
        "irrigation_amount_pos_equals_dry_stress": bool(
            ((df["irrigation_amount_l"] > 0.0) == dry_mask).all()
        ),
        "water_flow_pos_equals_dry_stress": bool(
            ((df["water_flow_rate_l_min"] > 0.0) == dry_mask).all()
        ),
        "dry_stress_count": int(dry_mask.sum()),
        "irrigation_on_count": int((df["irrigation_status"] == "On").sum()),
    }

    all_on_rounding_boundary = bool(
        (exc_df["matched_threshold_boundary"] != "NON_BOUNDARY").all()
    )
    summary: dict[str, Any] = {
        "cascade_exact_matches": int((~mixed_mismatch).sum()),
        "cascade_total_rows": int(len(df)),
        "cascade_match_pct": round(float((~mixed_mismatch).mean() * 100.0), 4),
        "cascade_exceptions_count": int(mixed_mismatch.sum()),
        "strict_exact_matches": int((~strict_mismatch).sum()),
        "strict_match_pct": round(float((~strict_mismatch).mean() * 100.0), 4),
        "strict_exceptions_count": int(strict_mismatch.sum()),
        "total_unique_boundary_exception_rows": int(any_mismatch.sum()),
        "strict_exception_row_ids": df.loc[strict_mismatch, config.ROW_ID_COL].astype(int).tolist(),
        "mixed_exception_row_ids": df.loc[mixed_mismatch, config.ROW_ID_COL].astype(int).tolist(),
        "all_exceptions_on_2dec_rounding_boundary": all_on_rounding_boundary,
        "irrigation_actuation_leakage": irr_matches,
    }
    logger.info(
        "Target-rule audit: mixed=%d/%d (%.4f%%, %d exc), strict=%d/%d (%.4f%%, %d exc), "
        "union=%d boundary rows (all on 2-dec boundary=%s). Irrigation 1:1 Dry_Stress identity=%s.",
        summary["cascade_exact_matches"],
        summary["cascade_total_rows"],
        summary["cascade_match_pct"],
        summary["cascade_exceptions_count"],
        summary["strict_exact_matches"],
        summary["cascade_total_rows"],
        summary["strict_match_pct"],
        summary["strict_exceptions_count"],
        summary["total_unique_boundary_exception_rows"],
        all_on_rounding_boundary,
        all([
            irr_matches["irrigation_status_on_equals_dry_stress"],
            irr_matches["irrigation_amount_pos_equals_dry_stress"],
            irr_matches["water_flow_pos_equals_dry_stress"],
        ]),
    )
    return exc_df, summary


def build_leakage_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute classical association & leakage risk metrics (zero ML fitting)."""
    target = df[config.TARGET_COL]
    rule_df = df[config.TARGET_RULE_COLS]
    classes = sorted(target.unique())
    dry_mask = target == "Dry_Stress"

    rows: list[dict[str, Any]] = []
    for col in df.columns:
        if col in (config.ROW_ID_COL, config.TIMESTAMP_COL, config.TARGET_COL):
            continue

        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        exact_dry_match = False
        if col == "irrigation_status":
            exact_dry_match = bool(((s == "On") == dry_mask).all())
        elif col in ("irrigation_amount_l", "water_flow_rate_l_min"):
            exact_dry_match = bool(((s > 0.0) == dry_mask).all())

        eta_sq = np.nan
        stat_val = np.nan
        p_val = np.nan
        cramers_v = np.nan
        max_abs_corr_rule = np.nan
        corr_with_sm = np.nan
        corr_with_t = np.nan
        corr_with_rh = np.nan

        if is_num:
            groups = [s.loc[target == c].to_numpy() for c in classes]
            grand_mean = float(s.mean())
            ss_between = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups))
            ss_total = float(((s - grand_mean) ** 2).sum())
            eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
            f_stat, p_val = stats.f_oneway(*groups)
            stat_val = float(f_stat)
            corr_with_sm = float(s.corr(rule_df["soil_moisture_pct"]))
            corr_with_t = float(s.corr(rule_df["air_temperature_c"]))
            corr_with_rh = float(s.corr(rule_df["relative_humidity_pct"]))
            max_abs_corr_rule = max(abs(corr_with_sm), abs(corr_with_t), abs(corr_with_rh))
        else:
            ct = pd.crosstab(s, target)
            cramers_v, stat_val, p_val = _cramers_v(ct)

        if exact_dry_match:
            risk = "CRITICAL_DIRECT_ACTUATION_LEAKAGE"
        elif col in config.TARGET_RULE_COLS:
            risk = "HIGH_DETERMINISTIC_TARGET_RULE_INPUT"
        elif is_num and max_abs_corr_rule >= 0.60:
            risk = "MODERATE_STRONG_PROXY_OF_RULE_VAR"
        elif col in config.METADATA_COLS:
            risk = "METADATA_SEPARATED"
        else:
            risk = "LOW_OR_NONE"

        rows.append(
            {
                "column_name": col,
                "dataset_role": _semantic_role(col),
                "is_numeric": bool(is_num),
                "exact_1to1_dry_stress_match": exact_dry_match,
                "eta_squared_target": round(float(eta_sq), 6) if not np.isnan(eta_sq) else "",
                "cramers_v_target": round(float(cramers_v), 6) if not np.isnan(cramers_v) else "",
                "test_statistic": round(float(stat_val), 4) if not np.isnan(stat_val) else "",
                "p_value": format_pvalue(p_val),
                "corr_soil_moisture": round(corr_with_sm, 4) if not np.isnan(corr_with_sm) else "",
                "corr_air_temp": round(corr_with_t, 4) if not np.isnan(corr_with_t) else "",
                "corr_relative_humidity": round(corr_with_rh, 4) if not np.isnan(corr_with_rh) else "",
                "max_abs_corr_with_rule_vars": (
                    round(max_abs_corr_rule, 4) if not np.isnan(max_abs_corr_rule) else ""
                ),
                "leakage_risk_flag": risk,
            }
        )

    out = pd.DataFrame(rows)
    return out


def build_preliminary_spatial_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Preliminary Phase 1 spatial/sensor snapshot (formal diagnostics in Phase 2)."""
    sensor_stats = df.groupby("sensor_node_id").agg(
        obs_count=(config.ROW_ID_COL, "size"),
        n_distinct_zones=("field_zone", "nunique"),
        n_distinct_crops=("crop_type", "nunique"),
        n_distinct_growth_stages=("growth_stage", "nunique"),
        lat_min=("latitude", "min"),
        lat_max=("latitude", "max"),
        lat_std=("latitude", "std"),
        lon_min=("longitude", "min"),
        lon_max=("longitude", "max"),
        lon_std=("longitude", "std"),
    ).reset_index()
    sensor_stats["group_type"] = "sensor_node_id"
    sensor_stats = sensor_stats.rename(columns={"sensor_node_id": "group_id"})
    sensor_stats["is_fixed_location"] = (sensor_stats["lat_std"] == 0.0) & (
        sensor_stats["lon_std"] == 0.0
    )

    zone_stats = df.groupby("field_zone").agg(
        obs_count=(config.ROW_ID_COL, "size"),
        n_distinct_sensors=("sensor_node_id", "nunique"),
        n_distinct_crops=("crop_type", "nunique"),
        n_distinct_growth_stages=("growth_stage", "nunique"),
        lat_min=("latitude", "min"),
        lat_max=("latitude", "max"),
        lat_std=("latitude", "std"),
        lon_min=("longitude", "min"),
        lon_max=("longitude", "max"),
        lon_std=("longitude", "std"),
    ).reset_index()
    zone_stats["group_type"] = "field_zone"
    zone_stats = zone_stats.rename(columns={"field_zone": "group_id"})
    zone_stats["is_fixed_location"] = False

    combined = pd.concat([sensor_stats, zone_stats], ignore_index=True, sort=False)
    return combined[
        [
            "group_type",
            "group_id",
            "obs_count",
            "n_distinct_zones",
            "n_distinct_sensors",
            "n_distinct_crops",
            "n_distinct_growth_stages",
            "lat_min",
            "lat_max",
            "lat_std",
            "lon_min",
            "lon_max",
            "lon_std",
            "is_fixed_location",
        ]
    ]


def build_sensor_status_check(df: pd.DataFrame) -> dict[str, Any]:
    """Document decoupled relationship between sensor_status and battery/RSSI."""
    low_batt_df = df[df["battery_level_pct"] < 25.0]
    weak_sig_df = df[df["signal_strength_dbm"] < -90.0]
    return {
        "sensor_status_counts": {k: int(v) for k, v in df["sensor_status"].value_counts().items()},
        "battery_mean_by_status": {
            k: round(float(v), 2)
            for k, v in df.groupby("sensor_status")["battery_level_pct"].mean().items()
        },
        "signal_mean_by_status": {
            k: round(float(v), 2)
            for k, v in df.groupby("sensor_status")["signal_strength_dbm"].mean().items()
        },
        "low_battery_lt25_total": int(len(low_batt_df)),
        "low_battery_lt25_labeled_low_battery": int(
            (low_batt_df["sensor_status"] == "Low_Battery").sum()
        ),
        "weak_signal_lt_neg90_total": int(len(weak_sig_df)),
        "weak_signal_lt_neg90_labeled_weak_signal": int(
            (weak_sig_df["sensor_status"] == "Weak_Signal").sum()
        ),
    }


def build_output_datasets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct clean reference dataset, metadata table, and audit-only leakage table."""
    retained_predictors = [
        c
        for c in df.columns
        if c not in (
            [config.ROW_ID_COL, config.TIMESTAMP_COL, config.TARGET_COL]
            + config.METADATA_COLS
            + config.EXCLUDED_LEAKAGE_COLS
        )
    ]
    clean_cols = [config.ROW_ID_COL, config.TIMESTAMP_COL] + retained_predictors + [config.TARGET_COL]
    data_clean = df[clean_cols].copy()

    meta_cols = [config.ROW_ID_COL, config.TIMESTAMP_COL] + config.METADATA_COLS
    data_metadata = df[meta_cols].copy()

    dry_mask = df[config.TARGET_COL] == "Dry_Stress"
    irr_audit = df[
        [
            config.ROW_ID_COL,
            config.TIMESTAMP_COL,
            config.TARGET_COL,
            "soil_moisture_pct",
            "irrigation_status",
            "irrigation_amount_l",
            "water_flow_rate_l_min",
        ]
    ].copy()
    irr_audit["dry_stress_exact_match"] = (
        ((df["irrigation_status"] == "On") == dry_mask)
        & ((df["irrigation_amount_l"] > 0.0) == dry_mask)
        & ((df["water_flow_rate_l_min"] > 0.0) == dry_mask)
    )
    irr_audit["exclusion_rule"] = "EXCLUDED_DIRECT_ACTUATION_LEAKAGE"
    irr_audit["exclusion_reason"] = (
        "Direct post-condition/concurrent actuation signal: irrigation_status=='On', "
        "irrigation_amount_l>0, and water_flow_rate_l_min>0 match "
        "environmental_condition=='Dry_Stress' on 100.00% of rows. Preserved here "
        "for audit only; never use as predictive features."
    )
    return data_clean, data_metadata, irr_audit


def build_cleaning_decisions(
    dq_df: pd.DataFrame,
    ts_summary: dict[str, Any],
    rule_summary: dict[str, Any],
    sensor_status_check: dict[str, Any],
    spatial_summary: pd.DataFrame,
    data_clean: pd.DataFrame,
) -> pd.DataFrame:
    """Create auditable cleaning_decisions.csv strictly from computed evidence."""
    n_rows = len(data_clean)
    n_retained_predictors = len(data_clean.columns) - 3  # exclude row_id, timestamp, target
    total_nulls = int(dq_df["missing_count"].sum())
    total_sentinels = int(dq_df["sentinel_missing_count"].sum())
    total_ws = int(dq_df["whitespace_issue_count"].sum())
    total_invalid = int(dq_df["invalid_value_count"].sum())
    exact_dups = int(dq_df["exact_duplicate_rows_global"].iloc[0])
    dup_ts = int(dq_df["duplicate_timestamps_global"].iloc[0])

    sensor_rows = spatial_summary[spatial_summary["group_type"] == "sensor_node_id"]
    n_sensors = int(len(sensor_rows))
    n_fixed = int(sensor_rows["is_fixed_location"].sum())
    n_zones_all = int((sensor_rows["n_distinct_zones"] == 5).sum())

    decisions = [
        {
            "decision_id": "CD-01",
            "column_or_scope": "raw_dataset",
            "rule_name": "preserve_raw_copy",
            "action": "Keep data/raw/precision_agriculture_dataset.csv read-only and unchanged",
            "reason": "Reproducibility and academic audit trail",
            "evidence": f"SHA-256 verified == {config.RAW_EXPECTED_SHA256}; rows={n_rows}",
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-02",
            "column_or_scope": "row_id",
            "rule_name": "assign_permanent_row_id",
            "action": "Create sequential integer row_id [0..14999] matching raw CSV order",
            "reason": "Permanent row identity across future sorts, joins, splits, and feature builds",
            "evidence": f"{n_rows} unique sequential integers created; raw CSV had no row_id",
            "rule_type": "fixed",
            "rows_affected": n_rows,
        },
        {
            "decision_id": "CD-03",
            "column_or_scope": "all_columns",
            "rule_name": "missing_and_sentinel_check",
            "action": "No rows dropped and no imputation performed",
            "reason": "Zero missing values or sentinel strings present; Phase 1 forbids learned imputation",
            "evidence": f"nulls={total_nulls}; sentinels={total_sentinels}; whitespace_issues={total_ws}",
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-04",
            "column_or_scope": "all_columns",
            "rule_name": "duplicate_check",
            "action": "No rows removed",
            "reason": "No duplicate observations or duplicate timestamps exist",
            "evidence": f"exact_dups={exact_dups}; duplicate_timestamps={dup_ts}",
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-05",
            "column_or_scope": "timestamp",
            "rule_name": "timestamp_format_and_regularity_check",
            "action": "Retain ISO timestamp unchanged; record global vs within-sensor intervals",
            "reason": "Verify chronological ordering and whether 30-min regularity holds",
            "evidence": (
                f"parse_failures={ts_summary['parse_failures']}; "
                f"global_exact_30min={ts_summary['global_exact_30min_pairs']}/"
                f"{ts_summary['global_consecutive_pairs']}; "
                f"missing_slots={ts_summary['missing_global_30min_slots']}; "
                f"within_sensor_30min_pct={ts_summary['within_sensor_exact_30min_pct']}%"
            ),
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-06",
            "column_or_scope": "all_numeric_columns",
            "rule_name": "physical_domain_bounds_check",
            "action": "No values clipped, modified, or removed",
            "reason": "All readings satisfy physical domain bounds; Phase 1 forbids learned outlier clipping",
            "evidence": (
                f"total_domain_violations={total_invalid}; synthetic boundary clustering and "
                "unresolved evapotranspiration_mm unit/plausibility anomaly documented in data_quality_report.csv"
            ),
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-07",
            "column_or_scope": "irrigation_status; irrigation_amount_l; water_flow_rate_l_min",
            "rule_name": "exclude_direct_actuation_leakage",
            "action": "Exclude from data_clean.csv; preserve unmodified in excluded_irrigation_leakage_audit.csv",
            "reason": "Direct post-condition/concurrent actuation signal revealing Dry_Stress target class",
            "evidence": (
                f"status_On==Dry_Stress: {rule_summary['irrigation_actuation_leakage']['irrigation_status_on_equals_dry_stress']}; "
                f"amount>0==Dry_Stress: {rule_summary['irrigation_actuation_leakage']['irrigation_amount_pos_equals_dry_stress']}; "
                f"flow>0==Dry_Stress: {rule_summary['irrigation_actuation_leakage']['water_flow_pos_equals_dry_stress']} "
                f"({rule_summary['irrigation_actuation_leakage']['dry_stress_count']} Dry_Stress rows)"
            ),
            "rule_type": "fixed",
            "rows_affected": n_rows,
        },
        {
            "decision_id": "CD-08",
            "column_or_scope": "soil_moisture_pct; air_temperature_c; relative_humidity_pct",
            "rule_name": "retain_target_rule_raw_measurements",
            "action": "Retain raw columns unmodified in data_clean.csv; flag deterministic target rule prominently",
            "reason": (
                "Core physical environmental measurements must not be silently discarded from the "
                "reference clean dataset; concurrent classification vs future forecasting remains "
                "an unresolved assignment question."
            ),
            "evidence": (
                f"Mixed inequalities match {rule_summary['cascade_exact_matches']}/"
                f"{rule_summary['cascade_total_rows']} ({rule_summary['cascade_match_pct']}%, "
                f"{rule_summary['cascade_exceptions_count']} exceptions); strict inequalities match "
                f"{rule_summary['strict_exact_matches']}/{rule_summary['cascade_total_rows']} "
                f"({rule_summary['strict_match_pct']}%, {rule_summary['strict_exceptions_count']} exceptions); "
                f"all {rule_summary['total_unique_boundary_exception_rows']} unique boundary rows lie on "
                f"2-decimal rounding boundaries={rule_summary['all_exceptions_on_2dec_rounding_boundary']} "
                "(see target_rule_boundary_exceptions.csv)"
            ),
            "rule_type": "fixed",
            "rows_affected": 0,
        },
        {
            "decision_id": "CD-09",
            "column_or_scope": "sensor_node_id; field_zone; latitude; longitude; sensor_status",
            "rule_name": "separate_audit_spatial_device_metadata",
            "action": "Move to data_metadata.csv; exclude from predictive columns in data_clean.csv",
            "reason": "Assignment separates audit/spatial metadata from clean predictors; metadata show non-physical randomization",
            "evidence": (
                f"{n_sensors} sensors, fixed_coords={n_fixed}/{n_sensors}, "
                f"sensors_in_all_5_zones={n_zones_all}/{n_sensors}; "
                f"battery<25 labeled Low_Battery={sensor_status_check['low_battery_lt25_labeled_low_battery']}/"
                f"{sensor_status_check['low_battery_lt25_total']}"
            ),
            "rule_type": "fixed",
            "rows_affected": n_rows,
        },
        {
            "decision_id": "CD-10",
            "column_or_scope": "retained_raw_predictors",
            "rule_name": "no_feature_selection_scaling_or_resampling",
            "action": (
                f"Retain all {n_retained_predictors} raw predictors unmodified "
                "(3 target-rule inputs + 19 additional crop/soil/weather/device predictors)"
            ),
            "reason": "Phase 1 forbids feature selection, scaling, encoding, PCA, learned clipping, or resampling",
            "evidence": f"data_clean.csv retains {len(data_clean.columns)} cols total (row_id, timestamp, {n_retained_predictors} raw predictors, target)",
            "rule_type": "fixed",
            "rows_affected": 0,
        },
    ]
    return pd.DataFrame(decisions)


def build_manifest(
    raw_info: dict[str, Any],
    data_clean: pd.DataFrame,
    data_metadata: pd.DataFrame,
    irr_audit: pd.DataFrame,
    ts_summary: dict[str, Any],
    rule_summary: dict[str, Any],
    class_dist: pd.DataFrame,
) -> dict[str, Any]:
    """Build machine-readable dataset_manifest.json."""
    return {
        "manifest_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 1 — Initial Data Preparation Only",
        "script": "Source_Code/phase1_prepare_data.py",
        "script_version": config.SCRIPT_VERSION,
        "random_seed": config.RANDOM_SEED,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
            "seaborn_version": sns.__version__,
        },
        "source_dataset": raw_info,
        "row_id_definition": (
            "Sequential 0-indexed integer [0..14999] matching original raw CSV row order "
            "(excluding header). Immutable across all downstream steps."
        ),
        "target_column": config.TARGET_COL,
        "target_classes": class_dist[["class_label", "count", "percentage"]].to_dict(
            orient="records"
        ),
        "outputs": {
            "data_clean_csv": {
                "path": "data/processed/data_clean.csv",
                "rows": int(len(data_clean)),
                "cols": int(len(data_clean.columns)),
                "columns": list(data_clean.columns),
                "contains_learned_transforms": False,
            },
            "data_metadata_csv": {
                "path": "data/processed/data_metadata.csv",
                "rows": int(len(data_metadata)),
                "cols": int(len(data_metadata.columns)),
                "columns": list(data_metadata.columns),
            },
            "excluded_irrigation_leakage_audit_csv": {
                "path": "data/processed/excluded_irrigation_leakage_audit.csv",
                "rows": int(len(irr_audit)),
                "cols": int(len(irr_audit.columns)),
                "columns": list(irr_audit.columns),
                "audit_only_never_use_as_features": True,
            },
        },
        "excluded_leakage_columns": config.EXCLUDED_LEAKAGE_COLS,
        "metadata_columns_separated": config.METADATA_COLS,
        "target_rule_raw_columns_retained": config.TARGET_RULE_COLS,
        "timestamp_audit": ts_summary,
        "target_rule_and_leakage_audit": rule_summary,
        "available_instruction_pdf": config.AVAILABLE_INSTRUCTION_PDF,
        "missing_reference_documents": config.MISSING_REFERENCE_DOCS,
        "unresolved_assignment_ambiguities": config.UNRESOLVED_AMBIGUITIES,
    }


def generate_phase1_figures(
    df: pd.DataFrame, class_dist: pd.DataFrame, figures_dir: Path
) -> list[str]:
    """Generate clean, labeled, unit-annotated Phase 1 exploratory figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    palette = sns.color_palette("colorblind")
    saved: list[str] = []

    # 1. Target class distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        class_dist["class_label"],
        class_dist["count"],
        color=palette[: len(class_dist)],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, (_, row) in zip(bars, class_dist.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 90,
            f"{int(row['count']):,}\n({row['percentage']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Target Variable Distribution: environmental_condition (n = 15,000)", pad=12)
    ax.set_xlabel("Environmental Condition Class")
    ax.set_ylabel("Observation Count")
    ax.set_ylim(0, class_dist["count"].max() * 1.18)
    fig.tight_layout()
    p1 = figures_dir / "eda_target_distribution.png"
    fig.savefig(p1, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Numeric histograms (24 raw numeric variables)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != config.ROW_ID_COL]
    fig, axes = plt.subplots(6, 4, figsize=(16, 18))
    axes = axes.flatten()
    for ax, col in zip(axes, num_cols):
        color = "#d55e00" if col in config.EXCLUDED_LEAKAGE_COLS else (
            "#009e73" if col in config.TARGET_RULE_COLS else "#0072b2"
        )
        ax.hist(df[col], bins=30, color=color, alpha=0.8, edgecolor="white", linewidth=0.3)
        tag = ""
        if col in config.EXCLUDED_LEAKAGE_COLS:
            tag = " [EXCL. LEAK]"
        elif col in config.TARGET_RULE_COLS:
            tag = " [RULE INPUT]"
        ax.set_title(f"{config.FEATURE_LABELS.get(col, col)}{tag}", fontsize=9, fontweight="bold")
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(num_cols) :]:
        ax.axis("off")
    fig.suptitle(
        "Distributions of Raw Numeric Variables (Blue: Retained | Green: Rule Input | Orange: Excluded Leakage)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    p2 = figures_dir / "eda_numeric_histograms.png"
    fig.savefig(p2, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Numeric boxplots (individual scales so units remain interpretable)
    fig, axes = plt.subplots(6, 4, figsize=(16, 16))
    axes = axes.flatten()
    for ax, col in zip(axes, num_cols):
        color = "#d55e00" if col in config.EXCLUDED_LEAKAGE_COLS else (
            "#009e73" if col in config.TARGET_RULE_COLS else "#56b4e9"
        )
        ax.boxplot(
            df[col].to_numpy(),
            orientation="horizontal",
            patch_artist=True,
            boxprops={"facecolor": color, "alpha": 0.75},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.4},
            medianprops={"color": "black", "linewidth": 1.2},
        )
        ax.set_title(config.FEATURE_LABELS.get(col, col), fontsize=9, fontweight="bold")
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
    for ax in axes[len(num_cols) :]:
        ax.axis("off")
    fig.suptitle("Boxplots of Raw Numeric Variables (Individual Physical Scales)", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    p3 = figures_dir / "eda_numeric_boxplots.png"
    fig.savefig(p3, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Pearson correlation heatmap (raw numeric variables, exploratory only)
    corr = df[num_cols].corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.5},
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title(
        "Exploratory Pearson Correlation Matrix — Raw Numeric Variables (Global, No Fitting)",
        pad=12,
        fontsize=12,
    )
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    p4 = figures_dir / "eda_correlation_heatmap.png"
    fig.savefig(p4, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Categorical distributions
    cat_cols = ["field_zone", "crop_type", "growth_stage", "irrigation_status", "sensor_status"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, cat_cols):
        vc = df[col].value_counts()
        c = "#d55e00" if col == "irrigation_status" else "#0072b2"
        bars = ax.bar(vc.index.astype(str), vc.values, color=c, alpha=0.82, edgecolor="black", linewidth=0.5)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(vc.values) * 0.015,
                f"{int(b.get_height()):,}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        title_suffix = " [EXCL. LEAKAGE]" if col == "irrigation_status" else ""
        ax.set_title(f"{col}{title_suffix}", fontsize=10, fontweight="bold")
        ax.set_ylabel("Count", fontsize=8.5)
        ax.set_ylim(0, max(vc.values) * 1.16)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
    axes[-1].axis("off")
    fig.suptitle("Distributions of Non-Target Categorical Columns", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p5 = figures_dir / "eda_categorical_distributions.png"
    fig.savefig(p5, dpi=config.FIGURE_DPI)
    plt.close(fig)
    saved.append(p5.name)

    # 6. Leakage & deterministic target-rule diagnostic plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel A: irrigation_status vs environmental_condition (exact 1:1 Dry_Stress)
    ct = pd.crosstab(df[config.TARGET_COL], df["irrigation_status"])
    ct.plot(
        kind="bar",
        stacked=True,
        color=["#999999", "#d55e00"],
        edgecolor="black",
        linewidth=0.5,
        ax=axes[0],
    )
    axes[0].set_title("A. Direct Leakage: irrigation_status vs Target", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("environmental_condition")
    axes[0].set_ylabel("Observation Count")
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].legend(title="irrigation_status", fontsize=8)

    # Panel B: soil_moisture_pct vs air_temperature_c by target (rule boundaries)
    class_order = ["Optimal", "Dry_Stress", "Adverse", "High_Humidity", "Heat_Stress"]
    color_map = dict(zip(class_order, palette[:5]))
    for cls in class_order:
        sub = df[df[config.TARGET_COL] == cls]
        axes[1].scatter(
            sub["soil_moisture_pct"],
            sub["air_temperature_c"],
            s=5,
            alpha=0.35,
            color=color_map[cls],
            label=cls,
            rasterized=True,
        )
    axes[1].axvline(35, color="black", linestyle="--", linewidth=0.9, label="Rule thresholds")
    axes[1].axvline(70, color="black", linestyle=":", linewidth=0.8)
    axes[1].axhline(34, color="black", linestyle="--", linewidth=0.9)
    axes[1].axhline(32, color="black", linestyle=":", linewidth=0.8)
    axes[1].axhline(20, color="black", linestyle=":", linewidth=0.8)
    axes[1].set_title("B. Rule Separation: Soil Moisture vs Air Temp", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Soil Moisture (%)")
    axes[1].set_ylabel("Air Temperature (°C)")
    axes[1].legend(fontsize=6.5, markerscale=2.5, loc="lower right")

    # Panel C: relative_humidity_pct vs air_temperature_c (non-Dry_Stress)
    non_dry = df[df[config.TARGET_COL] != "Dry_Stress"]
    for cls in ["Optimal", "Adverse", "High_Humidity", "Heat_Stress"]:
        sub = non_dry[non_dry[config.TARGET_COL] == cls]
        axes[2].scatter(
            sub["relative_humidity_pct"],
            sub["air_temperature_c"],
            s=6,
            alpha=0.4,
            color=color_map[cls],
            label=cls,
            rasterized=True,
        )
    axes[2].axvline(85, color="black", linestyle="--", linewidth=0.9)
    axes[2].axvline(80, color="black", linestyle=":", linewidth=0.8)
    axes[2].axvline(45, color="black", linestyle=":", linewidth=0.8)
    axes[2].axhline(34, color="black", linestyle="--", linewidth=0.9)
    axes[2].axhline(32, color="black", linestyle=":", linewidth=0.8)
    axes[2].axhline(20, color="black", linestyle=":", linewidth=0.8)
    axes[2].set_title("C. Rule Separation (SM > 35%): RH vs Air Temp", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Relative Humidity (%)")
    axes[2].set_ylabel("Air Temperature (°C)")
    axes[2].legend(fontsize=7, markerscale=2.5, loc="upper right")

    fig.suptitle(
        "Target Leakage & Deterministic Label-Generation Diagnostics (Phase 1 Audit)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    p6 = figures_dir / "eda_leakage_diagnostic.png"
    fig.savefig(p6, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6.name)

    logger.info("Generated %d Phase 1 figures in %s.", len(saved), figures_dir)
    return saved


def run_phase1() -> dict[str, Any]:
    """Execute complete Phase 1 pipeline and save all required deliverables."""
    setup_logging()
    np.random.seed(config.RANDOM_SEED)

    for directory in (
        config.PROCESSED_DIR,
        config.TABLES_DIR,
        config.FIGURES_DIR,
        config.REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    raw_info = verify_raw_integrity(config.RAW_DATA_PATH)
    df, df_str = load_raw_data(config.RAW_DATA_PATH)

    dq_df, ts_summary = run_data_quality_audit(df, df_str)
    class_dist = build_class_distribution(df)
    exploratory_df = build_descriptive_stats(df)
    exc_df, rule_summary = evaluate_target_rule(df)
    leakage_df = build_leakage_diagnostics(df)
    spatial_summary = build_preliminary_spatial_summary(df)
    sensor_status_check = build_sensor_status_check(df)

    # Raw numeric correlation matrix (exploratory only)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != config.ROW_ID_COL]
    corr_df = df[num_cols].corr(method="pearson").round(6)

    data_clean, data_metadata, irr_audit = build_output_datasets(df)
    cleaning_decisions = build_cleaning_decisions(
        dq_df, ts_summary, rule_summary, sensor_status_check, spatial_summary, data_clean
    )
    manifest = build_manifest(
        raw_info, data_clean, data_metadata, irr_audit, ts_summary, rule_summary, class_dist
    )

    # Persist CSV & JSON deliverables with exact assignment filenames
    data_clean.to_csv(config.PROCESSED_DIR / "data_clean.csv", index=False)
    data_metadata.to_csv(config.PROCESSED_DIR / "data_metadata.csv", index=False)
    irr_audit.to_csv(
        config.PROCESSED_DIR / "excluded_irrigation_leakage_audit.csv", index=False
    )
    cleaning_decisions.to_csv(config.TABLES_DIR / "cleaning_decisions.csv", index=False)
    exploratory_df.to_csv(config.TABLES_DIR / "Exploratory_Data.csv", index=False)
    class_dist.to_csv(config.TABLES_DIR / "class_distribution.csv", index=False)
    dq_df.to_csv(config.TABLES_DIR / "data_quality_report.csv", index=False)
    exc_df.to_csv(config.TABLES_DIR / "target_rule_boundary_exceptions.csv", index=False)
    leakage_df.to_csv(config.TABLES_DIR / "leakage_diagnostics.csv", index=False)
    corr_df.to_csv(config.TABLES_DIR / "correlation_matrix_pearson.csv")
    spatial_summary.to_csv(config.TABLES_DIR / "sensor_spatial_summary_p1.csv", index=False)

    manifest_path = config.PROCESSED_DIR / "dataset_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    figures_saved = generate_phase1_figures(df, class_dist, config.FIGURES_DIR)

    # Re-verify raw dataset hash post-execution to prove zero modification
    post_sha = compute_sha256(config.RAW_DATA_PATH)
    if post_sha != config.RAW_EXPECTED_SHA256:
        raise RuntimeError("CRITICAL: Raw dataset checksum changed during execution!")

    logger.info(
        "Phase 1 finished successfully. data_clean=%s, data_metadata=%s, "
        "excluded_irrigation_audit=%s, figures=%d.",
        data_clean.shape,
        data_metadata.shape,
        irr_audit.shape,
        len(figures_saved),
    )
    return {
        "raw_info": raw_info,
        "ts_summary": ts_summary,
        "rule_summary": rule_summary,
        "sensor_status_check": sensor_status_check,
        "figures_saved": figures_saved,
    }


if __name__ == "__main__":
    run_phase1()
