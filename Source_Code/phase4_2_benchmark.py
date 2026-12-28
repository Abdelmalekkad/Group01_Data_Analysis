"""Phase 4.2 — Controlled Model Benchmarking Infrastructure (ING2).

Implements the approved 40-configuration (1,400-fit) controlled CV benchmark
using the immutable Phase 4.1 feature sets (A=22, B=19, C=13), exact Phase 3
frozen splits (RepeatedStratifiedKFold 10x3 and TimeSeriesSplit 5, gap=48), and
strict fold-safe sklearn Pipelines.

Key safeguards:
- Never opens, reads, or references the final holdout test index file.
- Validates raw split files for duplicate row_ids BEFORE any set conversion.
- Cross-checks stratified & temporal CSV splits against frozen JSON/summary
  Phase 3 artifacts, timestamps, chronology, nested expanding windows, and gaps.
- Preflight validates exact 5 approved target classes in every training fold.
- Validates output paths strictly within approved Phase 4.2 roots, checks for
  collisions BEFORE creating directories or fitting models, and uses exclusive
  file creation (mode="x"/"xb") on every CSV, gzip CSV, JSON, and PNG writer.
- Fresh unfitted Pipeline instantiated inside every fold loop.
- Captures warning counts, convergence flags, categories, and concise messages
  without silently suppressing them.
- Separates train_time_s, predict_time_s, and predict_proba_time_s.
- Records HistGradientBoostingClassifier `do_early_stopping_` and `n_iter_`.
- Aligns probabilities explicitly via `estimator.classes_` to TARGET_CLASSES,
  validates unrounded sums (atol=1e-9), stores %.10f in .csv.gz, and verifies
  reloaded sums (atol=1e-7).
- Guarded behind explicit `--confirm-execute` CLI flag; importing or running
  tests never executes project-data training or CV.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import logging
import os
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from Source_Code import config
from Source_Code import phase4_config as p4c
from Source_Code import preprocessing as prep

logger = logging.getLogger("phase4_2")

# Approved nested Phase 4.2 output paths (preserves all Phase 1-4.1 guards)
PHASE4_2_TABLES_DIR: Path = config.TABLES_DIR / "phase4_2"
PHASE4_2_STRAT_DIR: Path = PHASE4_2_TABLES_DIR / "stratified"
PHASE4_2_TEMP_DIR: Path = PHASE4_2_TABLES_DIR / "temporal"
PHASE4_2_FIGURES_DIR: Path = config.FIGURES_DIR / "phase4_2"
PHASE4_2_REPORT_PATH: Path = config.REPORTS_DIR / "phase4_2_benchmark_report.md"

# Approved probability precision & validation tolerances
PROBA_FLOAT_FORMAT: str = "%.10f"
PROBA_MEM_ATOL: float = 1e-9
PROBA_RELOAD_ATOL: float = 1e-7

# Short labels for compact deterministic config_id strings
_MODEL_SHORT: dict[p4c.ModelName, str] = {
    "dummy": "dummy",
    "logistic_regression": "lr",
    "decision_tree": "dt",
    "random_forest": "rf",
    "hist_gradient_boosting": "hgb",
    "knn": "knn",
}

_EXPECTED_FIGURE_FILES: tuple[str, ...] = (
    "cv_results_comparison_stratified.png",
    "cv_results_comparison_temporal.png",
    "confusion_matrices_set_A_B_C.png",
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable specification for one controlled benchmark configuration."""

    config_id: str
    feature_set: p4c.FeatureSetName
    model_name: p4c.ModelName
    scaling_mode: p4c.ScalingMode
    use_class_weight: bool
    imputer_strategy: p4c.ImputerStrategy = "median"
    outlier_mode: p4c.OutlierMode = "none"
    random_seed: int = p4c.RANDOM_SEED

    def to_preprocessing_config(self) -> p4c.PreprocessingConfig:
        cfg = p4c.PreprocessingConfig(
            imputer_strategy=self.imputer_strategy,
            scaling_mode=self.scaling_mode,
            outlier_mode=self.outlier_mode,
            use_class_weight=self.use_class_weight,
        )
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class FoldSpec:
    """Validated index specification for a single CV fold."""

    validation_strategy: str
    repeat_id: int
    fold_id: int
    train_row_ids: tuple[int, ...]
    val_row_ids: tuple[int, ...]
    gap_row_ids: tuple[int, ...] = ()

    @property
    def n_train(self) -> int:
        return len(self.train_row_ids)

    @property
    def n_val(self) -> int:
        return len(self.val_row_ids)

    @property
    def n_gap_excluded(self) -> int:
        return len(self.gap_row_ids)


def _make_config(
    feature_set: p4c.FeatureSetName,
    model_name: p4c.ModelName,
    scaling_mode: p4c.ScalingMode,
    use_class_weight: bool,
) -> ExperimentConfig:
    cw_tag = "cw" if use_class_weight else "unw"
    cid = f"{_MODEL_SHORT[model_name]}__set{feature_set}__{scaling_mode}__{cw_tag}"
    return ExperimentConfig(
        config_id=cid,
        feature_set=feature_set,
        model_name=model_name,
        scaling_mode=scaling_mode,
        use_class_weight=use_class_weight,
    )


def build_experiment_matrix() -> list[ExperimentConfig]:
    """Construct the exact approved 40-configuration core matrix (1,400 fits)."""
    matrix: list[ExperimentConfig] = []
    sets: tuple[p4c.FeatureSetName, ...] = ("A", "B", "C")

    # Dummy baseline once (ignores X, scaling, and class weights)
    matrix.append(_make_config("A", "dummy", "none", False))

    # Logistic Regression: 3 sets x (none/unw, standard/unw, robust/unw, standard/cw) = 12
    for fs in sets:
        for sc in ("none", "standard", "robust"):
            matrix.append(_make_config(fs, "logistic_regression", sc, False))
        matrix.append(_make_config(fs, "logistic_regression", "standard", True))

    # KNN: 3 sets x (none/unw, standard/unw, robust/unw) = 9
    for fs in sets:
        for sc in ("none", "standard", "robust"):
            matrix.append(_make_config(fs, "knn", sc, False))

    # Tree-based models: 3 sets x (none/unw, none/cw) = 6 each (18 total)
    for model_name in ("decision_tree", "random_forest", "hist_gradient_boosting"):
        for fs in sets:
            matrix.append(_make_config(fs, model_name, "none", False))
            matrix.append(_make_config(fs, model_name, "none", True))

    ids = [c.config_id for c in matrix]
    if len(matrix) != 40 or len(set(ids)) != 40:
        raise AssertionError(
            f"Expected 40 unique configs, got {len(matrix)} ({len(set(ids))} unique)."
        )
    for c in matrix:
        c.to_preprocessing_config()
    return matrix


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_matrix_sha256(matrix: list[ExperimentConfig]) -> str:
    """Deterministic SHA-256 over the serialized experiment matrix."""
    payload = json.dumps([asdict(c) for c in matrix], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check_no_traversal_and_within_root(path: Path, allowed_root: Path, label: str) -> Path:
    """Reject '..' path traversal components and paths escaping allowed_root."""
    if ".." in path.parts:
        raise ValueError(f"Path traversal ('..') is forbidden for {label}: {path}")
    resolved_path = path.resolve()
    resolved_root = allowed_root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Output path for {label} ({resolved_path}) is outside approved root ({resolved_root})."
        ) from exc
    return resolved_path


def validate_and_check_output_paths(
    out_tables_dir: Path,
    out_figures_dir: Path,
) -> dict[str, Path]:
    """Validate output paths against fixed approved roots and reject collisions.

    Roots are intentionally fixed internally to PHASE4_2_TABLES_DIR and
    PHASE4_2_FIGURES_DIR so callers cannot weaken path restrictions.
    """
    resolved_tables = _check_no_traversal_and_within_root(
        out_tables_dir, PHASE4_2_TABLES_DIR, "out_tables_dir"
    )
    resolved_figures = _check_no_traversal_and_within_root(
        out_figures_dir, PHASE4_2_FIGURES_DIR, "out_figures_dir"
    )

    strat_dir = resolved_tables / "stratified"
    temp_dir = resolved_tables / "temporal"

    intended_dirs = [resolved_tables, strat_dir, temp_dir, resolved_figures]
    intended_files: dict[str, Path] = {
        "strat_fold_metrics": strat_dir / "fold_metrics.csv",
        "strat_fold_predictions": strat_dir / "fold_predictions.csv.gz",
        "strat_repeat_oof": strat_dir / "repeat_oof_metrics.csv",
        "strat_compare_cv": strat_dir / "compare_cv_results.csv",
        "strat_confusion": strat_dir / "confusion_matrices.csv",
        "temp_fold_metrics": temp_dir / "fold_metrics.csv",
        "temp_fold_predictions": temp_dir / "fold_predictions.csv.gz",
        "temp_compare_cv": temp_dir / "compare_cv_results.csv",
        "temp_confusion": temp_dir / "confusion_matrices.csv",
        "combined_compare_cv": resolved_tables / "compare_cv_combined.csv",
        "manifest": resolved_tables / "phase4_2_manifest.json",
    }
    for fname in _EXPECTED_FIGURE_FILES:
        intended_files[f"fig_{fname}"] = resolved_figures / fname

    collisions: list[str] = []
    for d in intended_dirs:
        if d.exists():
            collisions.append(str(d))
    for fpath in intended_files.values():
        if fpath.exists():
            collisions.append(str(fpath))

    if collisions:
        raise FileExistsError(
            "Aborting before model fitting to prevent overwriting existing Phase 4.2 outputs:\n- "
            + "\n- ".join(collisions)
        )
    return {
        "tables_dir": resolved_tables,
        "strat_dir": strat_dir,
        "temp_dir": temp_dir,
        "figures_dir": resolved_figures,
        **intended_files,
    }


def _write_csv_exclusive(df: pd.DataFrame, out_path: Path, **kwargs: Any) -> None:
    """Write a DataFrame to CSV using exclusive creation mode ('x')."""
    try:
        with out_path.open("x", encoding="utf-8", newline="") as fh:
            df.to_csv(fh, index=False, **kwargs)
    except Exception as exc:
        logger.error("Write failed at %s (no automatic deletion performed): %s", out_path, exc)
        raise


def _write_text_exclusive(content: str, out_path: Path) -> None:
    """Write UTF-8 text using exclusive creation mode ('x')."""
    try:
        with out_path.open("x", encoding="utf-8") as fh:
            fh.write(content)
    except Exception as exc:
        logger.error("Write failed at %s (no automatic deletion performed): %s", out_path, exc)
        raise


class StreamingPredictionsGzipWriter:
    """Incrementally stream fold prediction DataFrames to an exclusive .csv.gz file.

    Avoids accumulating all folds in RAM while preserving exact column order,
    row order, %.10f probability precision, deterministic gzip header (mtime=0),
    and exclusive file creation (mode='xb').
    """

    def __init__(self, out_path: Path, *, float_format: str = PROBA_FLOAT_FORMAT) -> None:
        self.out_path = out_path
        self.float_format = float_format
        self._raw_fh: Any = None
        self._gz_fh: Any = None
        self._header_written: bool = False
        self._expected_columns: Optional[list[str]] = None
        self.rows_written: int = 0

    def __enter__(self) -> "StreamingPredictionsGzipWriter":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._raw_fh = self.out_path.open("xb")
            self._gz_fh = gzip.GzipFile(fileobj=self._raw_fh, mode="wb", mtime=0)
        except Exception as exc:
            if self._raw_fh is not None:
                self._raw_fh.close()
                self._raw_fh = None
            logger.error("Failed to open streaming gzip output %s (no deletion performed): %s", self.out_path, exc)
            raise
        return self

    def write_chunk(self, pred_df: pd.DataFrame) -> None:
        if self._gz_fh is None:
            raise RuntimeError("StreamingPredictionsGzipWriter is not open.")
        cols = list(pred_df.columns)
        if self._expected_columns is None:
            self._expected_columns = cols
        elif cols != self._expected_columns:
            raise ValueError(
                f"Streamed prediction schema mismatch: got {cols}, expected {self._expected_columns}."
            )
        csv_bytes = pred_df.to_csv(
            index=False,
            header=not self._header_written,
            float_format=self.float_format,
        ).encode("utf-8")
        self._gz_fh.write(csv_bytes)
        self._header_written = True
        self.rows_written += int(len(pred_df))

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._gz_fh is not None:
                self._gz_fh.close()
        finally:
            self._gz_fh = None
            if self._raw_fh is not None:
                self._raw_fh.close()
                self._raw_fh = None
        if exc is not None:
            logger.error("Streaming gzip write aborted at %s (no automatic deletion performed): %s", self.out_path, exc)


def write_predictions_gzip(pred_df: pd.DataFrame, out_path: Path) -> None:
    """Write predictions deterministically to gzip CSV with %.10f and exclusive creation."""
    with StreamingPredictionsGzipWriter(out_path, float_format=PROBA_FLOAT_FORMAT) as writer:
        writer.write_chunk(pred_df)


def validate_reloaded_probabilities_chunked(
    pred_path: Path,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
    *,
    atol: float = PROBA_RELOAD_ATOL,
    chunksize: int = 50000,
) -> int:
    """Validate probability sums on a serialized .csv.gz file in bounded RAM."""
    proba_cols = [f"proba_{c}" for c in target_classes]
    total_rows = 0
    for chunk in pd.read_csv(pred_path, usecols=proba_cols, chunksize=chunksize):
        validate_reloaded_probabilities(chunk, target_classes=target_classes, atol=atol)
        total_rows += int(len(chunk))
    return total_rows


def _save_figure_exclusive(fig: Any, out_path: Path, dpi: int = config.FIGURE_DPI) -> None:
    """Save a matplotlib figure using exclusive binary creation mode ('xb')."""
    try:
        with out_path.open("xb") as fh:
            fig.savefig(fh, format="png", dpi=dpi)
    except Exception as exc:
        logger.error("Figure write failed at %s (no automatic deletion performed): %s", out_path, exc)
        raise


def load_development_data(
    clean_path: Path = config.PROCESSED_DIR / "data_clean.csv",
    dev_index_path: Path = config.PROCESSED_DIR / "dev_index.csv",
    gap_index_path: Optional[Path] = config.PROCESSED_DIR / "gap_index.csv",
) -> pd.DataFrame:
    """Load data_clean.csv filtered strictly to development row_ids only.

    Never opens or accesses the final holdout test index file.
    """
    if not clean_path.exists() or not dev_index_path.exists():
        raise FileNotFoundError("Phase 1/3 development inputs are missing.")

    dev_idx = pd.read_csv(dev_index_path)
    if dev_idx[[config.ROW_ID_COL, config.TIMESTAMP_COL, "partition"]].isna().any().any():
        raise ValueError("dev_index.csv contains missing values.")
    if (dev_idx["partition"] != "development").any():
        raise ValueError("dev_index.csv contains non-development partition rows.")
    if dev_idx[config.ROW_ID_COL].duplicated().any():
        raise ValueError("dev_index.csv contains duplicate row_ids.")
    if len(dev_idx) != p4c.DEV_EXPECTED_ROWS:
        raise ValueError(
            f"Expected {p4c.DEV_EXPECTED_ROWS} development rows, got {len(dev_idx)}."
        )

    dev_ts = pd.to_datetime(dev_idx[config.TIMESTAMP_COL])
    if not (dev_ts.is_monotonic_increasing and dev_ts.is_unique):
        raise ValueError("dev_index.csv timestamps are not strictly increasing and unique.")

    if gap_index_path is not None:
        if not gap_index_path.exists():
            raise FileNotFoundError(f"Missing Phase 3 gap index file: {gap_index_path}")
        gap_idx = pd.read_csv(gap_index_path)
        if gap_idx[config.ROW_ID_COL].duplicated().any():
            raise ValueError("gap_index.csv contains duplicate row_ids.")
        if not set(dev_idx[config.ROW_ID_COL].astype(int)).isdisjoint(
            set(gap_idx[config.ROW_ID_COL].astype(int))
        ):
            raise ValueError("dev_index.csv overlaps with gap_index.csv.")

    clean_df = pd.read_csv(clean_path)
    if config.TARGET_COL not in clean_df.columns or "PM2.5" in clean_df.columns:
        raise ValueError("Target column check failed; expected environmental_condition.")
    for leak_col in config.EXCLUDED_LEAKAGE_COLS:
        if leak_col in clean_df.columns:
            raise ValueError(f"Direct leakage column {leak_col!r} found in data_clean.csv.")

    dev_df = dev_idx[[config.ROW_ID_COL]].merge(
        clean_df, on=config.ROW_ID_COL, how="inner", validate="one_to_one"
    )
    if len(dev_df) != p4c.DEV_EXPECTED_ROWS:
        raise ValueError("Row-count mismatch after joining dev_index.csv with data_clean.csv.")
    if dev_df[config.TARGET_COL].isna().any():
        raise ValueError("Missing target values found in development data.")

    # Verify timestamp consistency between dev_index.csv and data_clean.csv
    if not (
        dev_idx[config.TIMESTAMP_COL].to_numpy() == dev_df[config.TIMESTAMP_COL].to_numpy()
    ).all():
        raise ValueError("Timestamp mismatch between dev_index.csv and data_clean.csv.")

    return dev_df.set_index(config.ROW_ID_COL, drop=False)


def _assert_integer_series(series: pd.Series, col_name: str, file_label: str) -> pd.Series:
    """Validate non-null integer identifiers before any set conversion."""
    if series.isna().any():
        raise ValueError(f"{file_label} contains missing values in {col_name!r}.")
    if not pd.api.types.is_integer_dtype(series):
        raise ValueError(f"{file_label} column {col_name!r} must have integer dtype, got {series.dtype}.")
    return series.astype(int)


def load_stratified_folds(
    dev_row_ids: set[int],
    splits_path: Path = config.PROCESSED_DIR / "splits_stratified.csv",
    *,
    splits_json_path: Optional[Path] = config.PROCESSED_DIR / "splits_stratified.json",
    expected_repeats: tuple[int, ...] = (1, 2, 3),
    expected_folds: tuple[int, ...] = tuple(range(1, 11)),
) -> list[FoldSpec]:
    """Load and rigorously validate Phase 3 RepeatedStratifiedKFold splits.

    Checks duplicates BEFORE set conversion, exact repeat/fold identities,
    allowed split labels, exact complement membership, once-per-repeat
    validation coverage, and exact agreement with splits_stratified.json.
    """
    df = pd.read_csv(splits_path)
    required_cols = {"repeat_id", "fold_id", "row_id", "split"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"splits_stratified.csv missing columns: {sorted(missing_cols)}")

    _assert_integer_series(df["repeat_id"], "repeat_id", "splits_stratified.csv")
    _assert_integer_series(df["fold_id"], "fold_id", "splits_stratified.csv")
    _assert_integer_series(df["row_id"], "row_id", "splits_stratified.csv")
    if df["split"].isna().any():
        raise ValueError("splits_stratified.csv contains missing split labels.")

    invalid_splits = set(df["split"].unique()) - {"train", "validation"}
    if invalid_splits:
        raise ValueError(f"Invalid split label(s) in splits_stratified.csv: {sorted(invalid_splits)}")

    # Duplicate check BEFORE any set() conversion
    if df.duplicated(subset=["repeat_id", "fold_id", "split", "row_id"]).any():
        raise ValueError("Duplicate (repeat_id, fold_id, split, row_id) record(s) in splits_stratified.csv.")

    actual_repeats = sorted(df["repeat_id"].unique().tolist())
    if actual_repeats != list(expected_repeats):
        raise ValueError(f"Expected repeat_ids {list(expected_repeats)}, got {actual_repeats}.")

    expected_pairs = {(r, f) for r in expected_repeats for f in expected_folds}
    actual_pairs = set(zip(df["repeat_id"].tolist(), df["fold_id"].tolist()))
    if actual_pairs != expected_pairs:
        missing_p = sorted(expected_pairs - actual_pairs)
        extra_p = sorted(actual_pairs - expected_pairs)
        raise ValueError(
            f"Stratified fold identity mismatch: missing={missing_p}, extra={extra_p}."
        )

    json_lookup: Optional[dict[tuple[int, int], dict[str, list[int]]]] = None
    if splits_json_path is not None:
        if not splits_json_path.exists():
            raise FileNotFoundError(f"Authoritative stratified JSON missing: {splits_json_path}")
        raw_json = json.loads(splits_json_path.read_text(encoding="utf-8"))
        json_folds = raw_json.get("folds")
        if not isinstance(json_folds, list) or len(json_folds) != len(expected_pairs):
            raise ValueError("splits_stratified.json has unexpected fold count or structure.")
        json_lookup = {}
        for entry in json_folds:
            key = (int(entry["repeat_id"]), int(entry["fold_id"]))
            if key in json_lookup:
                raise ValueError(f"Duplicate fold entry in splits_stratified.json: {key}.")
            json_lookup[key] = {
                "train": [int(x) for x in entry["train_row_ids"]],
                "validation": [int(x) for x in entry["validation_row_ids"]],
            }
        if set(json_lookup.keys()) != expected_pairs:
            raise ValueError("splits_stratified.json fold keys do not match expected repeats/folds.")

    folds: list[FoldSpec] = []
    for (rep_id, fold_id), fdf in df.groupby(["repeat_id", "fold_id"], sort=True):
        tr_series = fdf.loc[fdf["split"] == "train", "row_id"]
        va_series = fdf.loc[fdf["split"] == "validation", "row_id"]
        if tr_series.empty or va_series.empty:
            raise ValueError(f"Missing train or validation partition in repeat={rep_id}, fold={fold_id}.")
        if tr_series.duplicated().any():
            raise ValueError(f"Duplicate train row_id in repeat={rep_id}, fold={fold_id}.")
        if va_series.duplicated().any():
            raise ValueError(f"Duplicate validation row_id in repeat={rep_id}, fold={fold_id}.")

        tr_list = tr_series.astype(int).tolist()
        va_list = va_series.astype(int).tolist()

        if json_lookup is not None:
            j_entry = json_lookup[(int(rep_id), int(fold_id))]
            if tr_list != j_entry["train"] or va_list != j_entry["validation"]:
                raise ValueError(
                    f"CSV/JSON membership mismatch in stratified repeat={rep_id}, fold={fold_id}."
                )

        s_tr, s_va = set(tr_list), set(va_list)
        if not s_tr.issubset(dev_row_ids) or not s_va.issubset(dev_row_ids):
            raise ValueError(
                f"Stratified repeat={rep_id}, fold={fold_id} contains non-development row_ids."
            )
        if not s_tr.isdisjoint(s_va):
            raise ValueError(f"Train/val overlap in stratified repeat={rep_id}, fold={fold_id}.")
        if s_tr != (dev_row_ids - s_va):
            raise ValueError(
                f"Training partition is not the exact complement of validation in repeat={rep_id}, fold={fold_id}."
            )

        folds.append(
            FoldSpec(
                validation_strategy=p4c.STRATIFIED_CV_NAME,
                repeat_id=int(rep_id),
                fold_id=int(fold_id),
                train_row_ids=tuple(tr_list),
                val_row_ids=tuple(va_list),
                gap_row_ids=(),
            )
        )

    for rep_id in expected_repeats:
        rep_vals = [rid for f in folds if f.repeat_id == rep_id for rid in f.val_row_ids]
        if len(rep_vals) != len(dev_row_ids) or set(rep_vals) != dev_row_ids:
            raise ValueError(f"Repeat {rep_id} does not validate every dev row exactly once.")
    return folds


def load_temporal_folds(
    dev_row_ids: set[int],
    splits_path: Path = config.PROCESSED_DIR / "splits_temporal.csv",
    *,
    dev_timestamps: Optional[dict[int, str]] = None,
    dev_ordered_row_ids: Optional[list[int]] = None,
    splits_json_path: Optional[Path] = config.PROCESSED_DIR / "splits_temporal.json",
    fold_summary_path: Optional[Path] = config.TABLES_DIR / "temporal_fold_summary.csv",
    expected_folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    expected_gap_rows: int = p4c.TEMPORAL_GAP_ROWS,
) -> tuple[list[FoldSpec], dict[str, int]]:
    """Load and rigorously validate Phase 3 TimeSeriesSplit folds.

    Validates duplicate-free raw records BEFORE set conversion, exact fold IDs,
    allowed split labels, chronological row & timestamp ordering, exact gap
    placement, genuinely nested expanding training windows, pairwise disjoint
    validation folds, and cross-file equality with JSON & summary artifacts.
    """
    df = pd.read_csv(splits_path)
    required_cols = {"fold_id", "row_id", "timestamp", "split"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"splits_temporal.csv missing columns: {sorted(missing_cols)}")

    _assert_integer_series(df["fold_id"], "fold_id", "splits_temporal.csv")
    _assert_integer_series(df["row_id"], "row_id", "splits_temporal.csv")
    if df[["timestamp", "split"]].isna().any().any():
        raise ValueError("splits_temporal.csv contains missing timestamp or split values.")

    invalid_splits = set(df["split"].unique()) - {"train", "gap", "validation"}
    if invalid_splits:
        raise ValueError(f"Invalid split label(s) in splits_temporal.csv: {sorted(invalid_splits)}")

    # Duplicate check BEFORE any set() conversion
    if df.duplicated(subset=["fold_id", "split", "row_id"]).any():
        raise ValueError("Duplicate (fold_id, split, row_id) record(s) in splits_temporal.csv.")

    actual_folds = sorted(df["fold_id"].unique().tolist())
    if actual_folds != list(expected_folds):
        raise ValueError(f"Expected temporal fold_ids {list(expected_folds)}, got {actual_folds}.")

    json_lookup: Optional[dict[int, dict[str, list[int]]]] = None
    if splits_json_path is not None:
        if not splits_json_path.exists():
            raise FileNotFoundError(f"Authoritative temporal JSON missing: {splits_json_path}")
        raw_json = json.loads(splits_json_path.read_text(encoding="utf-8"))
        j_folds = raw_json.get("folds")
        if not isinstance(j_folds, list) or len(j_folds) != len(expected_folds):
            raise ValueError("splits_temporal.json has unexpected fold count or structure.")
        json_lookup = {}
        for entry in j_folds:
            fid = int(entry["fold_id"])
            if fid in json_lookup:
                raise ValueError(f"Duplicate fold entry in splits_temporal.json: {fid}.")
            json_lookup[fid] = {
                "train": [int(x) for x in entry["train_row_ids"]],
                "gap": [int(x) for x in entry["gap_row_ids"]],
                "validation": [int(x) for x in entry["validation_row_ids"]],
            }
        if set(json_lookup.keys()) != set(expected_folds):
            raise ValueError("splits_temporal.json fold IDs do not match expected folds.")

    summary_lookup: Optional[dict[int, pd.Series]] = None
    if fold_summary_path is not None:
        if not fold_summary_path.exists():
            raise FileNotFoundError(f"Authoritative temporal summary missing: {fold_summary_path}")
        sum_df = pd.read_csv(fold_summary_path)
        if sum_df["fold_id"].duplicated().any():
            raise ValueError("Duplicate fold_id in temporal_fold_summary.csv.")
        summary_lookup = {int(r["fold_id"]): r for _, r in sum_df.iterrows()}
        if set(summary_lookup.keys()) != set(expected_folds):
            raise ValueError("temporal_fold_summary.csv fold IDs do not match expected folds.")

    dev_pos_map: Optional[dict[int, int]] = None
    if dev_ordered_row_ids is not None:
        if len(dev_ordered_row_ids) != len(set(dev_ordered_row_ids)):
            raise ValueError("dev_ordered_row_ids contains duplicates.")
        dev_pos_map = {int(rid): idx for idx, rid in enumerate(dev_ordered_row_ids)}

    folds: list[FoldSpec] = []
    prev_train_set: set[int] = set()
    seen_val_ids: set[int] = set()

    for fold_id, fdf in df.groupby("fold_id", sort=True):
        fid = int(fold_id)
        tr_df = fdf[fdf["split"] == "train"]
        gp_df = fdf[fdf["split"] == "gap"]
        va_df = fdf[fdf["split"] == "validation"]
        if tr_df.empty or gp_df.empty or va_df.empty:
            raise ValueError(f"Missing train, gap, or validation partition in temporal fold={fid}.")

        for part_name, part_df in (("train", tr_df), ("gap", gp_df), ("validation", va_df)):
            if part_df["row_id"].duplicated().any():
                raise ValueError(f"Duplicate {part_name} row_id in temporal fold={fid}.")

        tr_list = tr_df["row_id"].astype(int).tolist()
        gp_list = gp_df["row_id"].astype(int).tolist()
        va_list = va_df["row_id"].astype(int).tolist()

        if json_lookup is not None:
            je = json_lookup[fid]
            if tr_list != je["train"] or gp_list != je["gap"] or va_list != je["validation"]:
                raise ValueError(f"CSV/JSON membership mismatch in temporal fold={fid}.")

        s_tr, s_gp, s_va = set(tr_list), set(gp_list), set(va_list)
        if not (s_tr.issubset(dev_row_ids) and s_gp.issubset(dev_row_ids) and s_va.issubset(dev_row_ids)):
            raise ValueError(f"Temporal fold={fid} contains non-development row_ids (possible gap/test leak).")
        if not (s_tr.isdisjoint(s_gp) and s_tr.isdisjoint(s_va) and s_gp.isdisjoint(s_va)):
            raise ValueError(f"Overlap among train/gap/val in temporal fold={fid}.")
        if len(gp_list) != expected_gap_rows:
            raise ValueError(f"Expected {expected_gap_rows} gap rows in fold={fid}, got {len(gp_list)}.")

        # Pairwise disjoint validation folds across the entire CV scheme
        if not seen_val_ids.isdisjoint(s_va):
            raise ValueError(f"Temporal validation fold={fid} overlaps with an earlier validation fold.")
        seen_val_ids.update(s_va)

        # Genuinely nested expanding training windows
        if prev_train_set:
            if not prev_train_set.issubset(s_tr) or len(s_tr) <= len(prev_train_set):
                raise ValueError(f"Temporal fold={fid} training window does not strictly nest previous training set.")
        prev_train_set = s_tr

        # Strict chronological ordering & authoritative timestamp checks
        tr_ts = pd.to_datetime(tr_df["timestamp"])
        gp_ts = pd.to_datetime(gp_df["timestamp"])
        va_ts = pd.to_datetime(va_df["timestamp"])
        if not (tr_ts.is_monotonic_increasing and tr_ts.is_unique):
            raise ValueError(f"Temporal fold={fid} training timestamps are not strictly chronological.")
        if not (gp_ts.is_monotonic_increasing and gp_ts.is_unique):
            raise ValueError(f"Temporal fold={fid} gap timestamps are not strictly chronological.")
        if not (va_ts.is_monotonic_increasing and va_ts.is_unique):
            raise ValueError(f"Temporal fold={fid} validation timestamps are not strictly chronological.")
        if not (tr_ts.max() < gp_ts.min() <= gp_ts.max() < va_ts.min()):
            raise ValueError(f"Temporal fold={fid} gap is not strictly positioned between train and validation.")

        if dev_timestamps is not None:
            for part_name, part_df in (("train", tr_df), ("gap", gp_df), ("validation", va_df)):
                for rid, ts_str in zip(part_df["row_id"].astype(int), part_df["timestamp"].astype(str)):
                    if dev_timestamps.get(rid) != ts_str:
                        raise ValueError(
                            f"Timestamp mismatch in temporal fold={fid} {part_name} row_id={rid}."
                        )

        if dev_pos_map is not None:
            tr_pos = [dev_pos_map[r] for r in tr_list]
            gp_pos = [dev_pos_map[r] for r in gp_list]
            va_pos = [dev_pos_map[r] for r in va_list]
            if tr_pos != sorted(tr_pos) or va_pos != sorted(va_pos) or gp_pos != sorted(gp_pos):
                raise ValueError(f"Temporal fold={fid} row positions are not monotonically ordered.")
            if tr_pos != list(range(0, tr_pos[-1] + 1)):
                raise ValueError(
                    f"Temporal fold={fid} training positions must form a complete prefix starting at 0."
                )
            if gp_pos != list(range(tr_pos[-1] + 1, tr_pos[-1] + 1 + expected_gap_rows)):
                raise ValueError(f"Temporal fold={fid} gap positions are not contiguous after training end.")
            if va_pos != list(range(gp_pos[-1] + 1, gp_pos[-1] + 1 + len(va_pos))):
                raise ValueError(
                    f"Temporal fold={fid} validation positions must be contiguous starting immediately after the gap."
                )

        if summary_lookup is not None:
            sr = summary_lookup[fid]
            if (
                int(sr["train_n"]) != len(tr_list)
                or int(sr["gap_n"]) != len(gp_list)
                or int(sr["validation_n"]) != len(va_list)
                or str(sr["train_start"]) != str(tr_df["timestamp"].iloc[0])
                or str(sr["train_end"]) != str(tr_df["timestamp"].iloc[-1])
                or str(sr["gap_start"]) != str(gp_df["timestamp"].iloc[0])
                or str(sr["gap_end"]) != str(gp_df["timestamp"].iloc[-1])
                or str(sr["validation_start"]) != str(va_df["timestamp"].iloc[0])
                or str(sr["validation_end"]) != str(va_df["timestamp"].iloc[-1])
            ):
                raise ValueError(f"temporal_fold_summary.csv mismatch at fold={fid}.")

        folds.append(
            FoldSpec(
                validation_strategy=p4c.TEMPORAL_CV_NAME,
                repeat_id=1,
                fold_id=fid,
                train_row_ids=tuple(tr_list),
                val_row_ids=tuple(va_list),
                gap_row_ids=tuple(gp_list),
            )
        )

    val_union = {rid for f in folds for rid in f.val_row_ids}
    never_val = dev_row_ids - val_union
    later_gaps = {rid for f in folds if f.fold_id >= 2 for rid in f.gap_row_ids}
    coverage_summary = {
        "dev_rows": len(dev_row_ids),
        "validated_at_least_once": len(val_union),
        "globally_never_validated": len(never_val),
        "fold1_train_rows": folds[0].n_train,
        "fold1_gap_rows": folds[0].n_gap_excluded,
        "later_folds_gap_rows_total": len(later_gaps),
        "later_folds_gap_rows_previously_validated": len(later_gaps & val_union),
    }
    return folds, coverage_summary


def validate_target_classes_preflight(
    df_indexed: pd.DataFrame,
    strat_folds: list[FoldSpec],
    temp_folds: list[FoldSpec],
    *,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
) -> list[dict[str, Any]]:
    """Preflight check that exact approved classes exist in EVERY training fold."""
    expected_set = set(target_classes)
    actual_labels = set(df_indexed[p4c.TARGET_COL].dropna().astype(str).unique().tolist())
    if df_indexed[p4c.TARGET_COL].isna().any():
        raise ValueError("Missing target labels found during preflight validation.")
    if actual_labels != expected_set:
        raise ValueError(
            f"Unexpected target labels: actual={sorted(actual_labels)}, expected={sorted(expected_set)}."
        )

    report_rows: list[dict[str, Any]] = []
    for fold in [*strat_folds, *temp_folds]:
        y_tr = df_indexed.loc[list(fold.train_row_ids), p4c.TARGET_COL].astype(str)
        y_va = df_indexed.loc[list(fold.val_row_ids), p4c.TARGET_COL].astype(str)

        tr_classes = set(y_tr.unique().tolist())
        va_classes = set(y_va.unique().tolist())
        missing_tr = sorted(expected_set - tr_classes)
        extra_tr = sorted(tr_classes - expected_set)
        extra_va = sorted(va_classes - expected_set)
        if missing_tr or extra_tr:
            raise ValueError(
                f"Preflight failed: {fold.validation_strategy} repeat={fold.repeat_id} "
                f"fold={fold.fold_id} training classes missing={missing_tr}, extra={extra_tr}."
            )
        if extra_va:
            raise ValueError(
                f"Preflight failed: {fold.validation_strategy} repeat={fold.repeat_id} "
                f"fold={fold.fold_id} validation has unexpected classes={extra_va}."
            )

        tr_vc = y_tr.value_counts()
        va_vc = y_va.value_counts()
        row: dict[str, Any] = {
            "validation_strategy": fold.validation_strategy,
            "repeat_id": fold.repeat_id,
            "fold_id": fold.fold_id,
        }
        for cls in target_classes:
            row[f"train_{cls}"] = int(tr_vc.get(cls, 0))
            row[f"val_{cls}"] = int(va_vc.get(cls, 0))
        report_rows.append(row)
    return report_rows


def align_and_validate_probabilities(
    proba_raw: np.ndarray,
    estimator_classes: np.ndarray,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
    *,
    atol: float = PROBA_MEM_ATOL,
) -> np.ndarray:
    """Explicitly align probabilities to target_classes and validate unrounded sums."""
    cls_list = [str(c) for c in estimator_classes]
    if set(cls_list) != set(target_classes):
        raise ValueError(
            f"Estimator classes {sorted(cls_list)} do not match expected {sorted(target_classes)}."
        )
    proba = np.asarray(proba_raw, dtype=np.float64)
    if proba.ndim != 2 or proba.shape[1] != len(target_classes):
        raise ValueError(f"Unexpected probability matrix shape: {proba.shape}.")

    idx_map = [cls_list.index(c) for c in target_classes]
    aligned = proba[:, idx_map]
    if not np.isfinite(aligned).all():
        raise ValueError("Non-finite probability values detected.")
    if np.any(aligned < -1e-12) or np.any(aligned > 1.0 + 1e-12):
        raise ValueError("Probability values outside [0, 1].")
    row_sums = aligned.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(f"Unrounded probability sums violate tolerance {atol}: max_err={max_err}.")
    return aligned


def validate_reloaded_probabilities(
    pred_df: pd.DataFrame,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
    *,
    atol: float = PROBA_RELOAD_ATOL,
) -> None:
    """Verify probability sums after reloading serialized .csv.gz predictions."""
    proba_cols = [f"proba_{c}" for c in target_classes]
    vals = pred_df[proba_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("Reloaded predictions contain non-finite probabilities.")
    row_sums = vals.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(f"Reloaded probability sums violate tolerance {atol}: max_err={max_err}.")


def _extract_hgb_diagnostics(estimator: ClassifierMixin) -> tuple[bool | None, int | None]:
    """Read sklearn 1.10 HistGradientBoosting diagnostics safely."""
    if hasattr(estimator, "do_early_stopping_") and hasattr(estimator, "n_iter_"):
        return bool(getattr(estimator, "do_early_stopping_")), int(getattr(estimator, "n_iter_"))
    return None, None


def _validate_and_select_features(
    df: pd.DataFrame,
    feature_set: p4c.FeatureSetName,
) -> pd.DataFrame:
    """Validate duplicate columns, required predictors, dtypes, and forbidden exclusions."""
    if df.columns.duplicated().any():
        dups = sorted(df.columns[df.columns.duplicated()].unique().tolist())
        raise ValueError(f"Duplicate column name(s) detected in input DataFrame: {dups}")

    selected = prep.validate_feature_frame(df, feature_set)
    spec = prep.get_feature_set(feature_set)

    overlap = set(selected.columns) & p4c.FORBIDDEN_FEATURE_COLS
    if overlap:
        raise AssertionError(f"Forbidden column(s) entered feature selection: {sorted(overlap)}")

    for col in spec.numeric_cols:
        s = selected[col]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            raise TypeError(
                f"Numeric predictor {col!r} has incompatible dtype {s.dtype}; expected numeric."
            )
    for col in spec.categorical_cols:
        s = selected[col]
        is_cat_like = (
            pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        )
        if not is_cat_like:
            raise TypeError(
                f"Categorical predictor {col!r} has incompatible dtype {s.dtype}; expected string/object/category."
            )
    return selected


def run_single_fold(
    exp_cfg: ExperimentConfig,
    fold: FoldSpec,
    df_indexed: pd.DataFrame,
    *,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    """Fit a fresh fold-safe Pipeline on one fold and return metrics, predictions, CM."""
    if not set(fold.train_row_ids).isdisjoint(set(fold.val_row_ids)):
        raise ValueError("Train and validation row_ids overlap.")
    if fold.gap_row_ids and (
        not set(fold.gap_row_ids).isdisjoint(set(fold.train_row_ids))
        or not set(fold.gap_row_ids).isdisjoint(set(fold.val_row_ids))
    ):
        raise ValueError("Gap row_ids leaked into train or validation.")

    train_slice = df_indexed.loc[list(fold.train_row_ids)]
    val_slice = df_indexed.loc[list(fold.val_row_ids)]

    X_train = _validate_and_select_features(train_slice, exp_cfg.feature_set)
    y_train = train_slice[p4c.TARGET_COL].to_numpy()
    X_val = _validate_and_select_features(val_slice, exp_cfg.feature_set)
    y_val = val_slice[p4c.TARGET_COL].to_numpy()
    val_row_ids = val_slice[config.ROW_ID_COL].to_numpy(dtype=np.int64)

    pipeline = prep.build_model_pipeline(
        feature_set=exp_cfg.feature_set,
        model_name=exp_cfg.model_name,
        prep_cfg=exp_cfg.to_preprocessing_config(),
        random_seed=exp_cfg.random_seed,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipeline.predict(X_val)
        predict_time_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        proba_raw = pipeline.predict_proba(X_val)
        predict_proba_time_s = time.perf_counter() - t2

    n_warnings = len(caught)
    conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    warn_cats = ";".join(sorted({w.category.__name__ for w in caught}))
    warn_msgs = " | ".join(
        dict.fromkeys(str(w.message).replace("\n", " ")[:180] for w in caught)
    )

    estimator = pipeline.named_steps["classifier"]
    proba_aligned = align_and_validate_probabilities(
        proba_raw, estimator.classes_, target_classes=target_classes, atol=PROBA_MEM_ATOL
    )
    do_es, n_iter = _extract_hgb_diagnostics(estimator)

    labels = list(target_classes)
    acc = float(accuracy_score(y_val, y_pred))
    bal_acc = float(balanced_accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_val, y_pred, labels=labels, average="weighted", zero_division=0))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_val, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_val, y_pred, labels=labels)

    metric_row: dict[str, Any] = {
        "validation_strategy": fold.validation_strategy,
        "config_id": exp_cfg.config_id,
        "feature_set": exp_cfg.feature_set,
        "model_name": exp_cfg.model_name,
        "scaling_mode": exp_cfg.scaling_mode,
        "use_class_weight": exp_cfg.use_class_weight,
        "repeat_id": fold.repeat_id,
        "fold_id": fold.fold_id,
        "n_train": fold.n_train,
        "n_val": fold.n_val,
        "n_gap_excluded": fold.n_gap_excluded,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "train_time_s": train_time_s,
        "predict_time_s": predict_time_s,
        "predict_proba_time_s": predict_proba_time_s,
        "n_warnings": n_warnings,
        "convergence_warning": conv_warn,
        "warning_categories": warn_cats,
        "warning_messages": warn_msgs,
        "do_early_stopping_": do_es if do_es is not None else np.nan,
        "n_iter_": n_iter if n_iter is not None else np.nan,
    }
    for i, cls in enumerate(target_classes):
        metric_row[f"precision_{cls}"] = float(prec[i])
        metric_row[f"recall_{cls}"] = float(rec[i])
        metric_row[f"f1_{cls}"] = float(f1_cls[i])
        metric_row[f"support_{cls}"] = int(sup[i])

    pred_data: dict[str, Any] = {
        "validation_strategy": fold.validation_strategy,
        "config_id": exp_cfg.config_id,
        "feature_set": exp_cfg.feature_set,
        "model_name": exp_cfg.model_name,
        "scaling_mode": exp_cfg.scaling_mode,
        "use_class_weight": exp_cfg.use_class_weight,
        "repeat_id": fold.repeat_id,
        "fold_id": fold.fold_id,
        "row_id": val_row_ids,
        "y_true": y_val,
        "y_pred": y_pred,
    }
    for i, cls in enumerate(target_classes):
        pred_data[f"proba_{cls}"] = proba_aligned[:, i]

    pred_df = pd.DataFrame(pred_data)
    del pipeline, estimator, X_train, X_val, proba_raw, proba_aligned, train_slice, val_slice
    return metric_row, pred_df, cm


def aggregate_stratified_repeat_oof(
    pred_df: pd.DataFrame,
    expected_row_ids: set[int] | int,
    *,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
) -> pd.DataFrame:
    """Compute exact non-duplicated OOF metrics per (config_id, repeat_id).

    Rejects missing IDs, extra IDs, and duplicate predictions before computing
    repeat-level metrics (so repeated folds are never treated as independent).
    """
    expected_set: Optional[set[int]] = None
    expected_count: int
    if isinstance(expected_row_ids, set):
        expected_set = {int(x) for x in expected_row_ids}
        expected_count = len(expected_set)
    else:
        expected_count = int(expected_row_ids)

    labels = list(target_classes)
    rows: list[dict[str, Any]] = []
    for (cid, rep_id), rdf in pred_df.groupby(["config_id", "repeat_id"], sort=True):
        if rdf["row_id"].duplicated().any():
            raise ValueError(f"Duplicate OOF row_id(s) for {cid} repeat={rep_id}.")
        if len(rdf) != expected_count:
            raise ValueError(
                f"Repeat OOF count mismatch for {cid} repeat={rep_id}: "
                f"got {len(rdf)} rows (expected {expected_count})."
            )
        if expected_set is not None:
            actual_set = set(rdf["row_id"].astype(int).tolist())
            if actual_set != expected_set:
                missing_ids = len(expected_set - actual_set)
                extra_ids = len(actual_set - expected_set)
                raise ValueError(
                    f"Repeat OOF row_id set mismatch for {cid} repeat={rep_id}: "
                    f"missing={missing_ids}, extra={extra_ids}."
                )

        y_t = rdf["y_true"].to_numpy()
        y_p = rdf["y_pred"].to_numpy()
        meta0 = rdf.iloc[0]
        rows.append(
            {
                "validation_strategy": meta0["validation_strategy"],
                "config_id": cid,
                "feature_set": meta0["feature_set"],
                "model_name": meta0["model_name"],
                "scaling_mode": meta0["scaling_mode"],
                "use_class_weight": bool(meta0["use_class_weight"]),
                "repeat_id": int(rep_id),
                "n_unique_rows": int(len(rdf)),
                "accuracy": float(accuracy_score(y_t, y_p)),
                "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
                "macro_f1": float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_compare_cv(
    fold_metrics_df: pd.DataFrame,
    repeat_oof_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Aggregate fold metrics cleanly without treating repeated folds as independent samples."""
    rows: list[dict[str, Any]] = []
    for cid, g in fold_metrics_df.groupby("config_id", sort=True):
        m0 = g.iloc[0]
        ddof = 1 if len(g) > 1 else 0
        row: dict[str, Any] = {
            "validation_strategy": m0["validation_strategy"],
            "config_id": cid,
            "feature_set": m0["feature_set"],
            "model_name": m0["model_name"],
            "scaling_mode": m0["scaling_mode"],
            "use_class_weight": bool(m0["use_class_weight"]),
            "n_folds": int(len(g)),
            "n_repeats": int(g["repeat_id"].nunique()),
            "accuracy_mean": float(g["accuracy"].mean()),
            "accuracy_std": float(g["accuracy"].std(ddof=ddof)),
            "balanced_accuracy_mean": float(g["balanced_accuracy"].mean()),
            "balanced_accuracy_std": float(g["balanced_accuracy"].std(ddof=ddof)),
            "macro_f1_mean": float(g["macro_f1"].mean()),
            "macro_f1_std": float(g["macro_f1"].std(ddof=ddof)),
            "macro_f1_min": float(g["macro_f1"].min()),
            "macro_f1_max": float(g["macro_f1"].max()),
            "weighted_f1_mean": float(g["weighted_f1"].mean()),
            "weighted_f1_std": float(g["weighted_f1"].std(ddof=ddof)),
            "train_time_s_mean": float(g["train_time_s"].mean()),
            "train_time_s_total": float(g["train_time_s"].sum()),
            "predict_time_s_mean": float(g["predict_time_s"].mean()),
            "predict_time_s_total": float(g["predict_time_s"].sum()),
            "predict_proba_time_s_mean": float(g["predict_proba_time_s"].mean()),
            "predict_proba_time_s_total": float(g["predict_proba_time_s"].sum()),
            "n_warnings_total": int(g["n_warnings"].sum()),
            "any_convergence_warning": bool(g["convergence_warning"].any()),
        }
        if repeat_oof_df is not None:
            rg = repeat_oof_df[repeat_oof_df["config_id"] == cid]
            rddof = 1 if len(rg) > 1 else 0
            row["oof_macro_f1_repeat_mean"] = float(rg["macro_f1"].mean())
            row["oof_macro_f1_repeat_std"] = float(rg["macro_f1"].std(ddof=rddof))
            row["oof_balanced_acc_repeat_mean"] = float(rg["balanced_accuracy"].mean())
            row["oof_balanced_acc_repeat_std"] = float(rg["balanced_accuracy"].std(ddof=rddof))
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_matrix_long_form(
    config_id: str,
    validation_strategy: str,
    feature_set: str,
    cm_matrix: np.ndarray,
    *,
    aggregation_note: str,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
) -> list[dict[str, Any]]:
    """Serialize a 5x5 confusion matrix with raw/avg counts and row-normalized recall."""
    rows: list[dict[str, Any]] = []
    row_totals = cm_matrix.sum(axis=1)
    for i, true_cls in enumerate(target_classes):
        denom = float(row_totals[i])
        for j, pred_cls in enumerate(target_classes):
            val = float(cm_matrix[i, j])
            rows.append(
                {
                    "validation_strategy": validation_strategy,
                    "config_id": config_id,
                    "feature_set": feature_set,
                    "y_true": true_cls,
                    "y_pred": pred_cls,
                    "count": val,
                    "row_normalized": (val / denom) if denom > 0 else 0.0,
                    "aggregation_note": aggregation_note,
                }
            )
    return rows


def select_best_config_per_feature_set(compare_df: pd.DataFrame) -> pd.DataFrame:
    """Apply predefined figure selection rule: max macro_f1_mean, tie balanced_accuracy_mean."""
    winners: list[pd.Series] = []
    for (_, _), grp in compare_df.groupby(
        ["validation_strategy", "feature_set"], sort=True
    ):
        ranked = grp.sort_values(
            by=["macro_f1_mean", "balanced_accuracy_mean", "config_id"],
            ascending=[False, False, True],
        )
        winners.append(ranked.iloc[0])
    return pd.DataFrame(winners).reset_index(drop=True)


def _generate_figures(
    strat_cmp: pd.DataFrame,
    temp_cmp: pd.DataFrame,
    strat_cm_df: pd.DataFrame,
    temp_cm_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    out_paths: dict[str, Path],
) -> list[str]:
    """Generate benchmark comparison and confusion-matrix PNG figures exclusively."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created: list[str] = []

    for label, cmp_df, fname in (
        ("Repeated Stratified CV (10x3)", strat_cmp, "cv_results_comparison_stratified.png"),
        ("Temporal CV (TimeSeriesSplit 5, gap=48)", temp_cmp, "cv_results_comparison_temporal.png"),
    ):
        ordered = cmp_df.sort_values(["feature_set", "macro_f1_mean"], ascending=[True, True])
        fig, ax = plt.subplots(figsize=(11, 10))
        y_pos = np.arange(len(ordered))
        ax.barh(y_pos, ordered["macro_f1_mean"], xerr=ordered["macro_f1_std"], alpha=0.8, label="Macro-F1")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ordered["config_id"], fontsize=7)
        ax.set_xlabel("Score (mean ± SD across folds)")
        ax.set_xlim(0.0, 1.05)
        ax.set_title(f"Phase 4.2 Benchmark — {label} (h=0 concurrent)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        _save_figure_exclusive(fig, out_paths[f"fig_{fname}"], dpi=config.FIGURE_DPI)
        plt.close(fig)
        created.append(fname)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    classes = list(p4c.TARGET_CLASSES)
    for r_idx, (strat_name, cm_src) in enumerate(
        ((p4c.STRATIFIED_CV_NAME, strat_cm_df), (p4c.TEMPORAL_CV_NAME, temp_cm_df))
    ):
        for c_idx, fset in enumerate(("A", "B", "C")):
            ax = axes[r_idx, c_idx]
            win = selected_df[
                (selected_df["validation_strategy"] == strat_name)
                & (selected_df["feature_set"] == fset)
            ]
            if win.empty:
                ax.axis("off")
                continue
            cid = str(win.iloc[0]["config_id"])
            sub = cm_src[cm_src["config_id"] == cid]
            mat = (
                sub.pivot(index="y_true", columns="y_pred", values="row_normalized")
                .reindex(index=classes, columns=classes, fill_value=0.0)
                .to_numpy()
            )
            ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="Blues")
            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=7)
            ax.set_yticklabels(classes, fontsize=7)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6)
            short_strat = "Strat 10x3" if r_idx == 0 else "TS-5 gap=48"
            ax.set_title(f"{short_strat} | Set {fset}\n{cid}", fontsize=8)
    fig.suptitle(
        "Row-Normalized Confusion Matrices (Selected by Macro-F1, Tie: Balanced Acc)",
        fontsize=11,
    )
    fig.tight_layout()
    cm_fname = "confusion_matrices_set_A_B_C.png"
    _save_figure_exclusive(fig, out_paths[f"fig_{cm_fname}"], dpi=config.FIGURE_DPI)
    plt.close(fig)
    created.append(cm_fname)
    return created


def run_phase4_2_benchmark(
    *,
    confirm_execute: bool = False,
    out_tables_dir: Path = PHASE4_2_TABLES_DIR,
    out_figures_dir: Path = PHASE4_2_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute the full 40-config (1,400-fit) Phase 4.2 benchmark ONLY when confirmed.

    Performs ALL path/collision checks against fixed approved roots, split
    validations, and target-class preflight checks BEFORE creating any output
    directory or fitting any model.
    """
    if not confirm_execute:
        raise RuntimeError(
            "Refusing to execute Phase 4.2 1,400-fit benchmark without explicit confirm_execute=True."
        )

    # 1. Path safety & collision check BEFORE creating directories or touching models
    out_paths = validate_and_check_output_paths(
        out_tables_dir,
        out_figures_dir,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()

    raw_sha_pre = compute_sha256(config.RAW_DATA_PATH)
    if raw_sha_pre != config.RAW_EXPECTED_SHA256:
        raise ValueError(f"Raw dataset SHA-256 mismatch before benchmark: {raw_sha_pre}")

    # 2. Load & rigorously validate ALL inputs and splits BEFORE any fitting
    matrix = build_experiment_matrix()
    dev_df = load_development_data()
    dev_ordered_ids = dev_df[config.ROW_ID_COL].astype(int).tolist()
    dev_ids = set(dev_ordered_ids)
    dev_timestamps = dict(zip(dev_ordered_ids, dev_df[config.TIMESTAMP_COL].astype(str).tolist()))

    strat_folds = load_stratified_folds(dev_ids)
    temp_folds, temp_coverage = load_temporal_folds(
        dev_ids,
        dev_timestamps=dev_timestamps,
        dev_ordered_row_ids=dev_ordered_ids,
    )

    # 3. Preflight verify exact 5 approved target classes exist in EVERY training fold
    preflight_class_counts = validate_target_classes_preflight(dev_df, strat_folds, temp_folds)

    # 4. Create output directories ONLY after all preflight checks pass
    for key in ("tables_dir", "strat_dir", "temp_dir", "figures_dir"):
        out_paths[key].mkdir(parents=True, exist_ok=False)

    def _exec_strategy(
        folds: list[FoldSpec],
        is_stratified: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        metric_rows: list[dict[str, Any]] = []
        repeat_oof_parts: list[pd.DataFrame] = []
        cm_rows: list[dict[str, Any]] = []
        oof_cols = [
            "validation_strategy",
            "config_id",
            "feature_set",
            "model_name",
            "scaling_mode",
            "use_class_weight",
            "repeat_id",
            "row_id",
            "y_true",
            "y_pred",
        ]
        pred_path = out_paths["strat_fold_predictions" if is_stratified else "temp_fold_predictions"]

        with StreamingPredictionsGzipWriter(pred_path, float_format=PROBA_FLOAT_FORMAT) as pred_writer:
            for idx, exp_cfg in enumerate(matrix, start=1):
                logger.info(
                    "[%s] (%d/%d) Running %s",
                    "stratified" if is_stratified else "temporal",
                    idx,
                    len(matrix),
                    exp_cfg.config_id,
                )
                cm_accum = np.zeros((len(p4c.TARGET_CLASSES), len(p4c.TARGET_CLASSES)), dtype=np.float64)
                cfg_oof_parts: list[pd.DataFrame] = []

                for fold in folds:
                    mrow, pdf, cm = run_single_fold(exp_cfg, fold, dev_df)
                    metric_rows.append(mrow)
                    pred_writer.write_chunk(pdf)
                    if is_stratified:
                        cfg_oof_parts.append(pdf.loc[:, oof_cols].copy())
                    cm_accum += cm
                    del pdf, cm

                if is_stratified:
                    cfg_oof_df = pd.concat(cfg_oof_parts, ignore_index=True)
                    repeat_oof_parts.append(aggregate_stratified_repeat_oof(cfg_oof_df, dev_ids))
                    del cfg_oof_parts, cfg_oof_df

                denom = 3.0 if is_stratified else 1.0
                agg_note = (
                    "mean_count_per_repeat_n11962"
                    if is_stratified
                    else "sum_over_5_non_overlapping_folds_n9965"
                )
                cm_rows.extend(
                    confusion_matrix_long_form(
                        exp_cfg.config_id,
                        folds[0].validation_strategy,
                        exp_cfg.feature_set,
                        cm_accum / denom,
                        aggregation_note=agg_note,
                    )
                )
                # Release temporary buffers aggressively, especially after Random Forest configs
                if exp_cfg.model_name == "random_forest":
                    gc.collect()

        gc.collect()
        reloaded_rows = validate_reloaded_probabilities_chunked(
            pred_path, atol=PROBA_RELOAD_ATOL, chunksize=50000
        )
        if reloaded_rows != pred_writer.rows_written:
            raise ValueError(
                f"Reloaded prediction row count mismatch: reloaded={reloaded_rows}, written={pred_writer.rows_written}."
            )

        metrics_df = pd.DataFrame(metric_rows)
        cm_df = pd.DataFrame(cm_rows)

        repeat_oof_df: Optional[pd.DataFrame] = None
        if is_stratified:
            repeat_oof_df = pd.concat(repeat_oof_parts, ignore_index=True)
            _write_csv_exclusive(repeat_oof_df, out_paths["strat_repeat_oof"])

        cmp_df = aggregate_compare_cv(metrics_df, repeat_oof_df=repeat_oof_df)
        _write_csv_exclusive(
            metrics_df,
            out_paths["strat_fold_metrics" if is_stratified else "temp_fold_metrics"],
        )
        _write_csv_exclusive(
            cmp_df,
            out_paths["strat_compare_cv" if is_stratified else "temp_compare_cv"],
        )
        _write_csv_exclusive(
            cm_df,
            out_paths["strat_confusion" if is_stratified else "temp_confusion"],
        )
        return metrics_df, cmp_df, cm_df

    strat_metrics, strat_cmp, strat_cm = _exec_strategy(strat_folds, is_stratified=True)
    temp_metrics, temp_cmp, temp_cm = _exec_strategy(temp_folds, is_stratified=False)

    combined_cmp = pd.concat([strat_cmp, temp_cmp], ignore_index=True)
    _write_csv_exclusive(combined_cmp, out_paths["combined_compare_cv"])

    selected = select_best_config_per_feature_set(combined_cmp)
    figures_created = _generate_figures(strat_cmp, temp_cmp, strat_cm, temp_cm, selected, out_paths)

    raw_sha_post = compute_sha256(config.RAW_DATA_PATH)
    if raw_sha_post != config.RAW_EXPECTED_SHA256:
        raise RuntimeError("CRITICAL: Raw dataset SHA-256 changed during Phase 4.2!")

    manifest: dict[str, Any] = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "python_version": platform.python_version(),
        "package_versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "blas_env": {
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "random_seed": p4c.RANDOM_SEED,
        "n_configs": len(matrix),
        "n_stratified_fits": int(len(strat_metrics)),
        "n_temporal_fits": int(len(temp_metrics)),
        "total_fits": int(len(strat_metrics) + len(temp_metrics)),
        "matrix_sha256": compute_matrix_sha256(matrix),
        "raw_dataset_sha256": raw_sha_post,
        "data_clean_sha256": compute_sha256(config.PROCESSED_DIR / "data_clean.csv"),
        "splits_stratified_sha256": compute_sha256(config.PROCESSED_DIR / "splits_stratified.csv"),
        "splits_temporal_sha256": compute_sha256(config.PROCESSED_DIR / "splits_temporal.csv"),
        "final_test_accessed": False,
        "temporal_coverage": temp_coverage,
        "preflight_class_counts": preflight_class_counts,
        "probability_format": PROBA_FLOAT_FORMAT,
        "probability_mem_atol": PROBA_MEM_ATOL,
        "probability_reload_atol": PROBA_RELOAD_ATOL,
        "selection_rule": "max macro_f1_mean, tie-breaker max balanced_accuracy_mean, fallback config_id asc",
        "selected_for_figures": selected[
            ["validation_strategy", "feature_set", "config_id", "macro_f1_mean", "balanced_accuracy_mean"]
        ].to_dict(orient="records"),
        "figures_created": figures_created,
        "experiment_matrix": [asdict(c) for c in matrix],
        "feature_sets": {k: asdict(v) for k, v in p4c.FEATURE_SETS.items()},
        "model_defaults": p4c.MODEL_DEFAULTS,
        "scientific_limitations": [
            "Set A retains T, RH, SM (99.94% mixed / 99.96% strict rule match); high scores reflect rule recovery.",
            "Set B retains strong diurnal proxies (solar/light==0 isolates High_Humidity); not proxy-free.",
            "Set C is a diagnostic low-association control, not claimed leakage-free.",
            "No valid spatial independence (0/30 fixed sensors, 30/30 in all 5 overlapping zones).",
            "Concurrent classification (h=0), not future forecasting.",
            "HGB early_stopping='auto' triggers at n>10,000 (True on 10x3 folds, False on TS-5 folds).",
        ],
    }
    _write_text_exclusive(json.dumps(manifest, indent=2), out_paths["manifest"])
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4.2 Controlled Benchmark Runner")
    parser.add_argument(
        "--confirm-execute",
        action="store_true",
        help="Explicitly authorize executing the 40-config (1,400-fit) benchmark.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_phase4_2_benchmark(confirm_execute=args.confirm_execute)
