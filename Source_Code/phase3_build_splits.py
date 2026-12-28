"""Phase 3 — Gated Split Generation & Cross-Validation Verification.

Strictly limited to Phase 3 (partitioning and CV fold generation ONLY):
- Reads Phase 1 outputs (data_clean.csv, data_metadata.csv) read-only.
- Re-verifies raw dataset SHA-256 and global 30-min regularity before splitting.
- Refuses to silently invent unresolved assignment decisions (dev/test ratio,
  StratifiedKFold 10x3 vs 5-fold, prediction horizon, or Spatial GroupKFold policy).
- Performs ZERO preprocessing fitting, imputation, scaling, feature engineering,
  feature selection, resampling, or model training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from Source_Code import config

logger = logging.getLogger("phase3")


class UnresolvedPhase3DecisionError(RuntimeError):
    """Raised when required unresolved assignment decisions have not been explicitly provided."""


@dataclass(frozen=True)
class Phase3DecisionConfig:
    """Explicit configuration requiring user/instructor sign-off before generating splits."""

    dev_test_rule: Optional[str] = None  # e.g. "ratio:0.80" or "cutoff:2024-09-07 23:30:00"
    stratified_mode: Optional[str] = None  # "10x3", "5fold", or "both"
    prediction_horizon_steps: Optional[int] = None  # 0 (concurrent) or h >= 1 (future steps)
    spatial_stress_test_mode: Optional[str] = None  # "none", "sensor_only", or "sensor_and_zone"
    gap_rows: int = 48
    lookback_window_steps: int = 0  # Optional future Phase 4 rolling/lag lookback buffer (inactive at 0)
    n_temporal_splits: int = 5
    n_spatial_splits: int = 5
    random_seed: int = config.RANDOM_SEED

    def validate(self) -> None:
        unresolved: list[str] = []
        if not self.dev_test_rule:
            unresolved.append(
                "dev_test_rule is unset (Step 5 does not specify dev/test ratio or cutoff date)."
            )
        if self.stratified_mode not in ("10x3", "5fold", "both"):
            unresolved.append(
                "stratified_mode must be explicitly set to '10x3', '5fold', or 'both' "
                "(Step 6 requires 10x3; Step 11.1 mentions 5-fold)."
            )
        if self.prediction_horizon_steps is None or self.prediction_horizon_steps < 0:
            unresolved.append(
                "prediction_horizon_steps is unset (concurrent X_t->y_t [0] vs future X_<=t->y_{t+h} [h>=1])."
            )
        if self.spatial_stress_test_mode not in ("none", "sensor_only", "sensor_and_zone"):
            unresolved.append(
                "spatial_stress_test_mode must be 'none', 'sensor_only', or 'sensor_and_zone' "
                "(Step 8 rule 27 vs Step 11.1 conflict)."
            )
        if unresolved:
            raise UnresolvedPhase3DecisionError(
                "Refusing to generate Phase 3 split files because unresolved assignment decisions remain:\n- "
                + "\n- ".join(unresolved)
            )
        if self.gap_rows < 48:
            raise ValueError(f"gap_rows must be >= 48 (24 h at 30-min intervals); got {self.gap_rows}.")
        if self.lookback_window_steps < 0:
            raise ValueError(
                f"lookback_window_steps must be >= 0; got {self.lookback_window_steps}."
            )
        min_required_gap = max(48, self.prediction_horizon_steps + self.lookback_window_steps)
        if self.gap_rows < min_required_gap:
            raise ValueError(
                f"gap_rows ({self.gap_rows}) must be >= max(48, "
                f"prediction_horizon_steps={self.prediction_horizon_steps} + "
                f"lookback_window_steps={self.lookback_window_steps}) = {min_required_gap} "
                "to prevent temporal boundary leakage."
            )


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_phase1_phase2_inputs(
    clean_path: Path = config.PROCESSED_DIR / "data_clean.csv",
    meta_path: Path = config.PROCESSED_DIR / "data_metadata.csv",
    raw_path: Path = config.RAW_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify raw immutability, Phase 1 integrity, target name, and global 30-min axis."""
    raw_sha = compute_sha256(raw_path)
    if raw_sha != config.RAW_EXPECTED_SHA256:
        raise ValueError(f"Raw SHA-256 mismatch: {raw_sha}")

    if not clean_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Phase 1 outputs missing; run Phase 1 first.")

    data_clean = pd.read_csv(clean_path)
    data_meta = pd.read_csv(meta_path)

    if len(data_clean) != config.RAW_EXPECTED_ROWS or len(data_meta) != config.RAW_EXPECTED_ROWS:
        raise ValueError("Unexpected row count in Phase 1 outputs.")
    if not (data_clean[config.ROW_ID_COL].to_numpy() == np.arange(config.RAW_EXPECTED_ROWS)).all():
        raise ValueError("row_id in data_clean.csv is not sequential 0..14999.")
    if not (data_clean[config.ROW_ID_COL].to_numpy() == data_meta[config.ROW_ID_COL].to_numpy()).all():
        raise ValueError("row_id mismatch between data_clean.csv and data_metadata.csv.")
    if config.TARGET_COL not in data_clean.columns or "PM2.5" in data_clean.columns:
        raise ValueError("Target verification failed; expected environmental_condition.")
    for leak_col in config.EXCLUDED_LEAKAGE_COLS:
        if leak_col in data_clean.columns or leak_col in data_meta.columns:
            raise ValueError(f"Excluded leakage column {leak_col} found in Phase 1 outputs.")

    ts = pd.to_datetime(data_clean[config.TIMESTAMP_COL], format="%Y-%m-%d %H:%M:%S")
    if not (ts.is_monotonic_increasing and ts.is_unique):
        raise ValueError("Global timestamp axis is not strictly increasing and unique.")
    diffs = ts.diff().dropna().dt.total_seconds() / 60.0
    if not (diffs == config.EXPECTED_INTERVAL_MINUTES).all():
        raise ValueError("Global timestamp axis does not maintain exact 30-minute intervals.")

    return data_clean, data_meta


def build_dev_gap_test_partition(
    data_clean: pd.DataFrame, cfg: Phase3DecisionConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Step 5: Partition globally time-ordered data into disjoint dev, gap, and test sets."""
    df = data_clean[[config.ROW_ID_COL, config.TIMESTAMP_COL, config.TARGET_COL]].copy()
    df["_ts"] = pd.to_datetime(df[config.TIMESTAMP_COL], format="%Y-%m-%d %H:%M:%S")
    df = df.sort_values("_ts").reset_index(drop=True)
    n_total = len(df)
    gap_n = cfg.gap_rows

    assert cfg.dev_test_rule is not None
    if cfg.dev_test_rule.startswith("ratio:"):
        dev_frac = float(cfg.dev_test_rule.split(":", 1)[1])
        if not (0.5 <= dev_frac <= 0.9):
            raise ValueError(f"Dev ratio must be in [0.5, 0.9]; got {dev_frac}.")
        usable = n_total - gap_n
        n_dev = int(round(usable * dev_frac))
    elif cfg.dev_test_rule.startswith("cutoff:"):
        cutoff_ts = pd.to_datetime(cfg.dev_test_rule.split(":", 1)[1].strip())
        n_dev = int((df["_ts"] <= cutoff_ts).sum())
    else:
        raise ValueError(f"Unsupported dev_test_rule: {cfg.dev_test_rule}")

    n_test = n_total - n_dev - gap_n
    if n_dev <= 0 or n_test <= 0:
        raise ValueError(f"Invalid partition sizes: dev={n_dev}, gap={gap_n}, test={n_test}.")

    dev_df = df.iloc[:n_dev].copy()
    gap_df = df.iloc[n_dev : n_dev + gap_n].copy()
    test_df = df.iloc[n_dev + gap_n :].copy()

    dev_index = dev_df[[config.ROW_ID_COL, config.TIMESTAMP_COL]].assign(partition="development")
    gap_index = gap_df[[config.ROW_ID_COL, config.TIMESTAMP_COL]].assign(partition="gap")
    test_index = test_df[[config.ROW_ID_COL, config.TIMESTAMP_COL]].assign(partition="test")

    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": config.RAW_EXPECTED_SHA256,
        "dataset_version": config.SCRIPT_VERSION,
        "target_column": config.TARGET_COL,
        "split_rule": cfg.dev_test_rule,
        "prediction_horizon_steps": cfg.prediction_horizon_steps,
        "lookback_window_steps": cfg.lookback_window_steps,
        "min_required_gap_rows": max(48, cfg.prediction_horizon_steps + cfg.lookback_window_steps),
        "gap_rows": gap_n,
        "gap_hours_verified_global_30min": round(gap_n * 0.5, 2),
        "counts": {"total": n_total, "development": int(len(dev_index)), "gap": int(len(gap_index)), "test": int(len(test_index))},
        "date_boundaries": {
            "development_start": str(dev_df["_ts"].min()),
            "development_end": str(dev_df["_ts"].max()),
            "gap_start": str(gap_df["_ts"].min()),
            "gap_end": str(gap_df["_ts"].max()),
            "test_start": str(test_df["_ts"].min()),
            "test_end": str(test_df["_ts"].max()),
        },
        "suitability_assessment": {
            "future_time_test": "Suitable as chronological holdout over observed span (no monthly drift observed).",
            "random_stratified_cv": "StratifiedKFold inside development tests exchangeable accuracy, not future generalization.",
            "spatial_new_location_test": "NOT suitable: all 30 sensors and 5 overlapping zones appear in both dev and test.",
        },
    }
    return dev_index, gap_index, test_index, summary


def _compute_stratified_outputs(
    dev_df: pd.DataFrame,
    n_splits: int,
    n_repeats: int,
    random_seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Generate stratified CV split tables and config without touching test/gap rows."""
    row_ids = dev_df[config.ROW_ID_COL].to_numpy(dtype=np.int64)
    y = dev_df[config.TARGET_COL].to_numpy()
    classes = sorted(np.unique(y).tolist())

    if n_repeats > 1:
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_seed)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    long_rows: list[dict[str, Any]] = []
    json_folds: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []

    for split_idx, (tr_pos, va_pos) in enumerate(splitter.split(row_ids, y)):
        repeat_id = (split_idx // n_splits) + 1
        fold_id = (split_idx % n_splits) + 1
        tr_ids = row_ids[tr_pos]
        va_ids = row_ids[va_pos]

        for rid in tr_ids:
            long_rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "row_id": int(rid), "split": "train"})
        for rid in va_ids:
            long_rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "row_id": int(rid), "split": "validation"})

        json_folds.append(
            {
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "train_row_ids": [int(x) for x in tr_ids],
                "validation_row_ids": [int(x) for x in va_ids],
            }
        )

        for split_name, pos in [("train", tr_pos), ("validation", va_pos)]:
            sub_y = pd.Series(y[pos])
            vc = sub_y.value_counts()
            n_sub = len(sub_y)
            for cls in classes:
                c = int(vc.get(cls, 0))
                count_rows.append(
                    {
                        "repeat_id": repeat_id,
                        "fold_id": fold_id,
                        "split": split_name,
                        "class": cls,
                        "count": c,
                        "proportion": round(c / n_sub, 6),
                    }
                )

    cv_config = {
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "total_fold_evaluations": n_splits * n_repeats,
        "random_seed": random_seed,
        "target_column": config.TARGET_COL,
        "dataset_sha256": config.RAW_EXPECTED_SHA256,
        "dataset_version": config.SCRIPT_VERSION,
        "development_rows": int(len(dev_df)),
    }
    return pd.DataFrame(long_rows), {"folds": json_folds}, pd.DataFrame(count_rows), cv_config


def build_temporal_splits(
    dev_df: pd.DataFrame, cfg: Phase3DecisionConfig
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Step 7: Expanding-window TimeSeriesSplit on sorted development rows with exact gap exclusion."""
    df_s = dev_df.copy()
    df_s["_ts"] = pd.to_datetime(df_s[config.TIMESTAMP_COL], format="%Y-%m-%d %H:%M:%S")
    df_s = df_s.sort_values("_ts").reset_index(drop=True)

    row_ids = df_s[config.ROW_ID_COL].to_numpy(dtype=np.int64)
    timestamps = df_s[config.TIMESTAMP_COL].to_numpy()
    y = df_s[config.TARGET_COL].to_numpy()
    classes = sorted(np.unique(y).tolist())

    tscv = TimeSeriesSplit(n_splits=cfg.n_temporal_splits, gap=cfg.gap_rows)
    long_rows: list[dict[str, Any]] = []
    json_folds: list[dict[str, Any]] = []
    fold_summary_rows: list[dict[str, Any]] = []
    class_count_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_pos, va_pos) in enumerate(tscv.split(row_ids), start=1):
        gap_start = int(tr_pos[-1]) + 1
        gap_end = int(va_pos[0])
        gap_pos = np.arange(gap_start, gap_end, dtype=np.int64)
        if len(gap_pos) != cfg.gap_rows:
            raise AssertionError(f"Expected {cfg.gap_rows} gap rows in fold {fold_idx}, got {len(gap_pos)}.")

        for split_name, pos in [("train", tr_pos), ("gap", gap_pos), ("validation", va_pos)]:
            for p in pos:
                long_rows.append(
                    {
                        "fold_id": fold_idx,
                        "row_id": int(row_ids[p]),
                        "timestamp": str(timestamps[p]),
                        "split": split_name,
                    }
                )

        json_folds.append(
            {
                "fold_id": fold_idx,
                "train_row_ids": [int(x) for x in row_ids[tr_pos]],
                "gap_row_ids": [int(x) for x in row_ids[gap_pos]],
                "validation_row_ids": [int(x) for x in row_ids[va_pos]],
            }
        )

        fold_summary_rows.append(
            {
                "fold_id": fold_idx,
                "train_n": int(len(tr_pos)),
                "gap_n": int(len(gap_pos)),
                "validation_n": int(len(va_pos)),
                "train_start": str(timestamps[tr_pos[0]]),
                "train_end": str(timestamps[tr_pos[-1]]),
                "gap_start": str(timestamps[gap_pos[0]]),
                "gap_end": str(timestamps[gap_pos[-1]]),
                "validation_start": str(timestamps[va_pos[0]]),
                "validation_end": str(timestamps[va_pos[-1]]),
            }
        )

        for split_name, pos in [("train", tr_pos), ("gap", gap_pos), ("validation", va_pos)]:
            sub_y = pd.Series(y[pos])
            vc = sub_y.value_counts()
            n_sub = len(sub_y)
            for cls in classes:
                c = int(vc.get(cls, 0))
                class_count_rows.append(
                    {
                        "fold_id": fold_idx,
                        "split": split_name,
                        "class": cls,
                        "count": c,
                        "proportion": round(c / n_sub, 6),
                    }
                )

    cv_config = {
        "n_splits": cfg.n_temporal_splits,
        "gap": cfg.gap_rows,
        "prediction_horizon_steps": cfg.prediction_horizon_steps,
        "lookback_window_steps": cfg.lookback_window_steps,
        "min_required_gap_rows": max(48, cfg.prediction_horizon_steps + cfg.lookback_window_steps),
        "timestamp_column": config.TIMESTAMP_COL,
        "ordering_rule": "ascending_global_timestamp_verified_30min",
        "target_column": config.TARGET_COL,
        "dataset_sha256": config.RAW_EXPECTED_SHA256,
        "dataset_version": config.SCRIPT_VERSION,
        "development_rows": int(len(df_s)),
    }
    return (
        pd.DataFrame(long_rows),
        {"folds": json_folds},
        pd.DataFrame(fold_summary_rows),
        pd.DataFrame(class_count_rows),
        cv_config,
    )


def assess_and_build_spatial_splits(
    dev_df: pd.DataFrame,
    data_meta: pd.DataFrame,
    cfg: Phase3DecisionConfig,
) -> tuple[dict[str, Any], dict[str, tuple[pd.DataFrame, dict[str, Any]]]]:
    """Step 8: Verify spatial invalidity and optionally build non-spatial ID-isolation folds."""
    meta_dev = dev_df[[config.ROW_ID_COL]].merge(
        data_meta, on=config.ROW_ID_COL, how="inner", validate="one_to_one"
    )
    n_sensors = int(meta_dev["sensor_node_id"].nunique())
    n_zones = int(meta_dev["field_zone"].nunique())
    sensor_coord_stds = meta_dev.groupby("sensor_node_id")[["latitude", "longitude"]].std()
    n_fixed = int(((sensor_coord_stds["latitude"] == 0.0) & (sensor_coord_stds["longitude"] == 0.0)).sum())
    n_all_zones = int((meta_dev.groupby("sensor_node_id")["field_zone"].nunique() == n_zones).sum())

    # Always false for geographical validity unless fixed physical coordinates and zone exclusivity exist
    is_valid_spatial = bool(n_sensors > 0 and n_zones > 0 and n_fixed > 0 and n_all_zones == 0)
    if is_valid_spatial:
        raise AssertionError("Unexpected fixed spatial structure; re-check Phase 2 diagnostics.")

    spatial_cfg: dict[str, Any] = {
        "is_valid_spatial_cv": False,
        "n_sensors": n_sensors,
        "n_zones": n_zones,
        "n_sensors_fixed_coords": n_fixed,
        "n_sensors_in_all_zones": n_all_zones,
        "decision": (
            f"REJECT_GEOGRAPHICAL_GROUPKFOLD: {n_fixed}/{n_sensors} sensors have fixed coordinates and "
            f"{n_all_zones}/{n_sensors} appear across all {n_zones} overlapping field zones. "
            "Geographical spatial generalization cannot be assessed with this dataset."
        ),
        "stress_test_mode": cfg.spatial_stress_test_mode,
        "n_folds": cfg.n_spatial_splits if cfg.spatial_stress_test_mode != "none" else 0,
        "grouping_columns_evaluated": ["sensor_node_id", "field_zone"],
        "dataset_sha256": config.RAW_EXPECTED_SHA256,
        "dataset_version": config.SCRIPT_VERSION,
    }

    artifacts: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    group_cols: list[str] = []
    if cfg.spatial_stress_test_mode == "sensor_only":
        group_cols = ["sensor_node_id"]
    elif cfg.spatial_stress_test_mode == "sensor_and_zone":
        group_cols = ["sensor_node_id", "field_zone"]

    row_ids = meta_dev[config.ROW_ID_COL].to_numpy(dtype=np.int64)
    y = dev_df[config.TARGET_COL].to_numpy()
    for gcol in group_cols:
        groups = meta_dev[gcol].to_numpy()
        gkf = GroupKFold(n_splits=cfg.n_spatial_splits)
        long_rows: list[dict[str, Any]] = []
        json_folds: list[dict[str, Any]] = []
        for fold_idx, (tr_pos, va_pos) in enumerate(gkf.split(row_ids, y, groups=groups), start=1):
            tr_groups = sorted(np.unique(groups[tr_pos]).tolist())
            va_groups = sorted(np.unique(groups[va_pos]).tolist())
            for p in tr_pos:
                long_rows.append(
                    {"fold_id": fold_idx, "row_id": int(row_ids[p]), "group_id": str(groups[p]), "split": "train"}
                )
            for p in va_pos:
                long_rows.append(
                    {"fold_id": fold_idx, "row_id": int(row_ids[p]), "group_id": str(groups[p]), "split": "validation"}
                )
            json_folds.append(
                {
                    "fold_id": fold_idx,
                    "grouping_column": gcol,
                    "is_valid_spatial_cv": False,
                    "warning": "NON_SPATIAL_ID_ISOLATION_STRESS_TEST_ONLY",
                    "train_group_ids": tr_groups,
                    "validation_group_ids": va_groups,
                    "train_row_ids": [int(x) for x in row_ids[tr_pos]],
                    "validation_row_ids": [int(x) for x in row_ids[va_pos]],
                }
            )
        artifacts[gcol] = (pd.DataFrame(long_rows), {"folds": json_folds})

    return spatial_cfg, artifacts


def run_phase3(
    cfg: Phase3DecisionConfig,
    processed_dir: Path = config.PROCESSED_DIR,
    tables_dir: Path = config.TABLES_DIR,
    clean_path: Path = config.PROCESSED_DIR / "data_clean.csv",
    meta_path: Path = config.PROCESSED_DIR / "data_metadata.csv",
    raw_path: Path = config.RAW_DATA_PATH,
) -> dict[str, Any]:
    """Execute Phase 3 split generation ONLY after explicit decision validation."""
    setup_logging()
    cfg.validate()

    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    data_clean, data_meta = verify_phase1_phase2_inputs(clean_path, meta_path, raw_path)

    # Step 5
    dev_idx, gap_idx, test_idx, split_summary = build_dev_gap_test_partition(data_clean, cfg)
    dev_idx.to_csv(processed_dir / "dev_index.csv", index=False)
    gap_idx.to_csv(processed_dir / "gap_index.csv", index=False)
    test_idx.to_csv(processed_dir / "test_index.csv", index=False)
    (processed_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    dev_df = dev_idx[[config.ROW_ID_COL]].merge(
        data_clean[[config.ROW_ID_COL, config.TIMESTAMP_COL, config.TARGET_COL]],
        on=config.ROW_ID_COL,
        how="inner",
        validate="one_to_one",
    )

    # Step 6 (Stratified K-Fold — keep 10x3 and 5-fold strictly separate!)
    if cfg.stratified_mode in ("10x3", "both"):
        s_df, s_json, s_counts, s_cfg = _compute_stratified_outputs(dev_df, 10, 3, cfg.random_seed)
        s_df.to_csv(processed_dir / "splits_stratified.csv", index=False)
        (processed_dir / "splits_stratified.json").write_text(json.dumps(s_json, indent=2), encoding="utf-8")
        s_counts.to_csv(tables_dir / "stratified_class_counts.csv", index=False)
        (processed_dir / "stratified_cv_config.json").write_text(json.dumps(s_cfg, indent=2), encoding="utf-8")
    if cfg.stratified_mode == "5fold":
        s5_df, s5_json, s5_counts, s5_cfg = _compute_stratified_outputs(dev_df, 5, 1, cfg.random_seed)
        s5_df.to_csv(processed_dir / "splits_stratified.csv", index=False)
        (processed_dir / "splits_stratified.json").write_text(json.dumps(s5_json, indent=2), encoding="utf-8")
        s5_counts.to_csv(tables_dir / "stratified_class_counts.csv", index=False)
        (processed_dir / "stratified_cv_config.json").write_text(json.dumps(s5_cfg, indent=2), encoding="utf-8")
    elif cfg.stratified_mode == "both":
        s5_df, s5_json, s5_counts, s5_cfg = _compute_stratified_outputs(dev_df, 5, 1, cfg.random_seed)
        s5_df.to_csv(processed_dir / "splits_stratified_5f.csv", index=False)
        (processed_dir / "splits_stratified_5f.json").write_text(json.dumps(s5_json, indent=2), encoding="utf-8")
        s5_counts.to_csv(tables_dir / "stratified_5f_class_counts.csv", index=False)
        (processed_dir / "stratified_5f_cv_config.json").write_text(json.dumps(s5_cfg, indent=2), encoding="utf-8")

    # Step 7 (TimeSeriesSplit)
    t_df, t_json, t_summary, t_counts, t_cfg = build_temporal_splits(dev_df, cfg)
    t_df.to_csv(processed_dir / "splits_temporal.csv", index=False)
    (processed_dir / "splits_temporal.json").write_text(json.dumps(t_json, indent=2), encoding="utf-8")
    t_summary.to_csv(tables_dir / "temporal_fold_summary.csv", index=False)
    t_counts.to_csv(tables_dir / "temporal_class_counts.csv", index=False)
    (processed_dir / "temporal_cv_config.json").write_text(json.dumps(t_cfg, indent=2), encoding="utf-8")

    # Step 8 (Spatial GroupKFold assessment)
    sp_cfg, sp_artifacts = assess_and_build_spatial_splits(dev_df, data_meta, cfg)
    (processed_dir / "spatial_cv_config.json").write_text(json.dumps(sp_cfg, indent=2), encoding="utf-8")
    for gcol, (g_df, g_json) in sp_artifacts.items():
        suffix = "sensor" if gcol == "sensor_node_id" else "zone"
        g_df.to_csv(processed_dir / f"splits_id_isolation_{suffix}.csv", index=False)
        (processed_dir / f"splits_id_isolation_{suffix}.json").write_text(
            json.dumps(g_json, indent=2), encoding="utf-8"
        )

    # Re-verify raw dataset checksum post-run
    post_sha = compute_sha256(raw_path)
    if post_sha != config.RAW_EXPECTED_SHA256:
        raise RuntimeError("CRITICAL: Raw dataset checksum changed during Phase 3!")

    logger.info("Phase 3 splits written cleanly to %s and %s.", processed_dir, tables_dir)
    return {"split_summary": split_summary, "spatial_config": sp_cfg}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3 Gated Split Generator")
    p.add_argument("--dev-test-rule", type=str, default=None)
    p.add_argument("--stratified-mode", type=str, default=None, choices=["10x3", "5fold", "both"])
    p.add_argument("--prediction-horizon-steps", type=int, default=None)
    p.add_argument(
        "--spatial-stress-test-mode",
        type=str,
        default=None,
        choices=["none", "sensor_only", "sensor_and_zone"],
    )
    p.add_argument("--gap-rows", type=int, default=48)
    p.add_argument("--lookback-window-steps", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = Phase3DecisionConfig(
        dev_test_rule=args.dev_test_rule,
        stratified_mode=args.stratified_mode,
        prediction_horizon_steps=args.prediction_horizon_steps,
        spatial_stress_test_mode=args.spatial_stress_test_mode,
        gap_rows=args.gap_rows,
        lookback_window_steps=args.lookback_window_steps,
    )
    run_phase3(cfg)
