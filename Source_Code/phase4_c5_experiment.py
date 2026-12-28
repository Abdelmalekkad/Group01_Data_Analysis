"""Step 11.2 C5 — Controlled diurnal feature-engineering comparison (Set B vs Set B + diurnal).

One-change-at-a-time experiment:
- Baseline: frozen Phase 4.2 Set B (`no_rule_inputs`, 19 raw predictors), read
  directly from `results/tables/phase4_2/` (ZERO rerun of the 1,400-fit baseline).
- Variant: Set B + `{hour_sin, hour_cos}` (`21` predictors), loaded from
  `data/processed/temporal_features.csv` aligned strictly on `row_id`.
- Models: 9 representative configs across all 5 non-dummy approved model families:
    * LogisticRegression (`standard`, unw & cw)
    * DecisionTree (`none`, unw & cw)
    * RandomForest (`none`, unw & cw)
    * HistGradientBoosting (`none`, unw & cw)
    * KNeighbors (`standard`, unw)
- Validation: exact frozen Phase 3 folds (30 stratified 10x3 + 5 temporal TS-5 gap=48)
  = 9 x 35 = 315 fits total.
- Outputs isolated strictly under `results/tables/phase4_c5/` and
  `results/figures/phase4_c5/`.
- Never modifies Phase 1–4.2 artifacts and never accesses `test_index.csv`.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from Source_Code import config
from Source_Code import phase4_2_benchmark as bm
from Source_Code import phase4_config as p4c
from Source_Code import preprocessing as prep
from Source_Code import temporal_features as tf

PHASE4_C5_TABLES_DIR = config.TABLES_DIR / "phase4_c5"
PHASE4_C5_FIGURES_DIR = config.FIGURES_DIR / "phase4_c5"

DIURNAL_COLS: tuple[str, ...] = tf.TEMPORAL_FEATURE_COLS  # ("hour_sin", "hour_cos")
C5_NUMERIC_COLS: tuple[str, ...] = p4c.FEATURE_SETS["B"].numeric_cols + DIURNAL_COLS
C5_CATEGORICAL_COLS: tuple[str, ...] = p4c.FEATURE_SETS["B"].categorical_cols
C5_ALL_COLS: tuple[str, ...] = C5_NUMERIC_COLS + C5_CATEGORICAL_COLS


@dataclass(frozen=True)
class C5Config:
    """Controlled comparison config paired 1:1 with a frozen Phase 4.2 Set B config."""

    baseline_config_id: str
    c5_config_id: str
    model_name: p4c.ModelName
    scaling_mode: p4c.ScalingMode
    use_class_weight: bool
    random_seed: int = p4c.RANDOM_SEED


def build_c5_matrix() -> tuple[C5Config, ...]:
    """Return the exact 9-configuration Set B vs Set B+diurnal comparison matrix."""
    specs: list[tuple[p4c.ModelName, p4c.ScalingMode, bool, str]] = [
        ("logistic_regression", "standard", False, "lr"),
        ("logistic_regression", "standard", True, "lr"),
        ("decision_tree", "none", False, "dt"),
        ("decision_tree", "none", True, "dt"),
        ("random_forest", "none", False, "rf"),
        ("random_forest", "none", True, "rf"),
        ("hist_gradient_boosting", "none", False, "hgb"),
        ("hist_gradient_boosting", "none", True, "hgb"),
        ("knn", "standard", False, "knn"),
    ]
    out: list[C5Config] = []
    for model_name, scaling, use_cw, prefix in specs:
        cw_tag = "cw" if use_cw else "unw"
        base_id = f"{prefix}__setB__{scaling}__{cw_tag}"
        c5_id = f"{prefix}__setB_diurnal__{scaling}__{cw_tag}"
        out.append(
            C5Config(
                baseline_config_id=base_id,
                c5_config_id=c5_id,
                model_name=model_name,
                scaling_mode=scaling,
                use_class_weight=use_cw,
            )
        )
    return tuple(out)


def build_c5_pipeline(cfg: C5Config) -> Pipeline:
    """Build an unfitted fold-safe Pipeline for Set B + {hour_sin, hour_cos}."""
    overlap = set(C5_ALL_COLS) & p4c.FORBIDDEN_FEATURE_COLS
    if overlap:
        raise AssertionError(f"Forbidden columns leaked into C5 feature list: {sorted(overlap)}")

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_clip", "passthrough"),
            ("scaler", prep.build_scaler(cfg.scaling_mode)),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, list(C5_NUMERIC_COLS)),
            ("cat", cat_pipeline, list(C5_CATEGORICAL_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    estimator = prep.build_model(
        model_name=cfg.model_name,
        use_class_weight=cfg.use_class_weight,
        random_seed=cfg.random_seed,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])


def load_dev_with_temporal_features(
    temporal_csv: Path = tf.TEMPORAL_FEATURES_CSV,
) -> pd.DataFrame:
    """Load development data and left-join Step 10 diurnal features on row_id."""
    dev_df = bm.load_development_data()
    t_df = pd.read_csv(temporal_csv)
    req = {config.ROW_ID_COL, config.TIMESTAMP_COL, *DIURNAL_COLS}
    missing = req - set(t_df.columns)
    if missing:
        raise KeyError(f"Missing column(s) in {temporal_csv}: {sorted(missing)}")
    if t_df[config.ROW_ID_COL].duplicated().any():
        raise ValueError("Duplicate row_id values in temporal_features.csv.")

    merged = dev_df.reset_index(drop=True).merge(
        t_df[[config.ROW_ID_COL, config.TIMESTAMP_COL, *DIURNAL_COLS]],
        on=config.ROW_ID_COL,
        how="left",
        validate="one_to_one",
        suffixes=("", "_tf"),
    )
    if (merged[config.TIMESTAMP_COL].astype(str) != merged[f"{config.TIMESTAMP_COL}_tf"].astype(str)).any():
        raise ValueError("Timestamp mismatch between development data and temporal_features.csv.")
    merged = merged.drop(columns=[f"{config.TIMESTAMP_COL}_tf"])

    if merged[list(DIURNAL_COLS)].isna().any().any():
        raise ValueError("Missing hour_sin or hour_cos after merging onto development data.")

    merged = merged.set_index(config.ROW_ID_COL, drop=False)
    return merged


def run_c5_single_fold(
    cfg: C5Config,
    fold: bm.FoldSpec,
    df_indexed: pd.DataFrame,
    *,
    target_classes: tuple[str, ...] = p4c.TARGET_CLASSES,
) -> dict[str, Any]:
    """Fit one fold-safe C5 pipeline and return its metric record."""
    if not set(fold.train_row_ids).isdisjoint(set(fold.val_row_ids)):
        raise ValueError("Train and validation row_ids overlap.")
    if fold.gap_row_ids and (
        not set(fold.gap_row_ids).isdisjoint(set(fold.train_row_ids))
        or not set(fold.gap_row_ids).isdisjoint(set(fold.val_row_ids))
    ):
        raise ValueError("Gap row_ids leaked into train or validation.")

    train_slice = df_indexed.loc[list(fold.train_row_ids)]
    val_slice = df_indexed.loc[list(fold.val_row_ids)]
    X_train = train_slice.loc[:, list(C5_ALL_COLS)].copy()
    y_train = train_slice[p4c.TARGET_COL].to_numpy()
    X_val = val_slice.loc[:, list(C5_ALL_COLS)].copy()
    y_val = val_slice[p4c.TARGET_COL].to_numpy()

    pipeline = build_c5_pipeline(cfg)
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

    estimator = pipeline.named_steps["classifier"]
    bm.align_and_validate_probabilities(
        proba_raw, estimator.classes_, target_classes=target_classes, atol=bm.PROBA_MEM_ATOL
    )
    do_es, n_iter = bm._extract_hgb_diagnostics(estimator)

    labels = list(target_classes)
    acc = float(accuracy_score(y_val, y_pred))
    bal_acc = float(balanced_accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_val, y_pred, labels=labels, average="weighted", zero_division=0))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_val, y_pred, labels=labels, average=None, zero_division=0
    )

    conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    row: dict[str, Any] = {
        "validation_strategy": fold.validation_strategy,
        "config_id": cfg.c5_config_id,
        "baseline_config_id": cfg.baseline_config_id,
        "feature_set": "B_diurnal",
        "model_name": cfg.model_name,
        "scaling_mode": cfg.scaling_mode,
        "use_class_weight": cfg.use_class_weight,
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
        "n_warnings": len(caught),
        "convergence_warning": conv_warn,
        "warning_categories": ";".join(sorted({w.category.__name__ for w in caught})),
        "do_early_stopping_": do_es if do_es is not None else np.nan,
        "n_iter_": n_iter if n_iter is not None else np.nan,
    }
    for i, cls in enumerate(target_classes):
        row[f"precision_{cls}"] = float(prec[i])
        row[f"recall_{cls}"] = float(rec[i])
        row[f"f1_{cls}"] = float(f1_cls[i])
        row[f"support_{cls}"] = int(sup[i])

    del pipeline, estimator, X_train, X_val, proba_raw, train_slice, val_slice
    return row


def _build_delta_table(
    c5_fold_df: pd.DataFrame,
    c5_cmp_df: pd.DataFrame,
    baseline_configs: tuple[C5Config, ...],
) -> pd.DataFrame:
    """Pair each C5 aggregated result with its exact frozen Phase 4.2 Set B baseline."""
    id_map = {c.c5_config_id: c.baseline_config_id for c in baseline_configs}
    base_strat_cmp = pd.read_csv(bm.PHASE4_2_STRAT_DIR / "compare_cv_results.csv")
    base_temp_cmp = pd.read_csv(bm.PHASE4_2_TEMP_DIR / "compare_cv_results.csv")
    base_cmp = pd.concat([base_strat_cmp, base_temp_cmp], ignore_index=True)

    base_strat_fm = pd.read_csv(bm.PHASE4_2_STRAT_DIR / "fold_metrics.csv")
    base_temp_fm = pd.read_csv(bm.PHASE4_2_TEMP_DIR / "fold_metrics.csv")
    base_fm = pd.concat([base_strat_fm, base_temp_fm], ignore_index=True)

    focus_classes = ("Heat_Stress", "High_Humidity", "Dry_Stress")
    rows: list[dict[str, Any]] = []
    for _, r in c5_cmp_df.iterrows():
        strat = r["validation_strategy"]
        c5_id = r["config_id"]
        base_id = id_map[c5_id]

        b_match = base_cmp[
            (base_cmp["validation_strategy"] == strat) & (base_cmp["config_id"] == base_id)
        ]
        if len(b_match) != 1:
            raise ValueError(f"Expected 1 baseline row for ({strat}, {base_id}), got {len(b_match)}.")
        b = b_match.iloc[0]

        bf_sub = base_fm[
            (base_fm["validation_strategy"] == strat) & (base_fm["config_id"] == base_id)
        ]
        cf_sub = c5_fold_df[
            (c5_fold_df["validation_strategy"] == strat) & (c5_fold_df["config_id"] == c5_id)
        ]

        out: dict[str, Any] = {
            "validation_strategy": strat,
            "model_name": r["model_name"],
            "scaling_mode": r["scaling_mode"],
            "use_class_weight": bool(r["use_class_weight"]),
            "baseline_config_id": base_id,
            "c5_config_id": c5_id,
            "n_folds": int(r["n_folds"]),
            "base_macro_f1_mean": float(b["macro_f1_mean"]),
            "c5_macro_f1_mean": float(r["macro_f1_mean"]),
            "delta_macro_f1": float(r["macro_f1_mean"] - b["macro_f1_mean"]),
            "base_bal_acc_mean": float(b["balanced_accuracy_mean"]),
            "c5_bal_acc_mean": float(r["balanced_accuracy_mean"]),
            "delta_bal_acc": float(r["balanced_accuracy_mean"] - b["balanced_accuracy_mean"]),
            "base_accuracy_mean": float(b["accuracy_mean"]),
            "c5_accuracy_mean": float(r["accuracy_mean"]),
            "delta_accuracy": float(r["accuracy_mean"] - b["accuracy_mean"]),
            "base_weighted_f1_mean": float(b["weighted_f1_mean"]),
            "c5_weighted_f1_mean": float(r["weighted_f1_mean"]),
            "delta_weighted_f1": float(r["weighted_f1_mean"] - b["weighted_f1_mean"]),
            "base_train_time_s_mean": float(b["train_time_s_mean"]),
            "c5_train_time_s_mean": float(r["train_time_s_mean"]),
            "c5_warnings_total": int(r["n_warnings_total"]),
        }
        for cls in focus_classes:
            b_rec = float(bf_sub[f"recall_{cls}"].mean())
            c_rec = float(cf_sub[f"recall_{cls}"].mean())
            out[f"base_recall_{cls}"] = b_rec
            out[f"c5_recall_{cls}"] = c_rec
            out[f"delta_recall_{cls}"] = c_rec - b_rec
        rows.append(out)
    return pd.DataFrame(rows)


def _plot_c5_comparison(delta_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar comparison of Macro-F1 (Set B vs Set B + diurnal)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    strategies = [
        ("repeated_stratified_10x3", "Stratified 10×3 (Exchangeable)"),
        ("time_series_split_5_gap48", "Temporal TS-5, gap=48 (24 h)"),
    ]
    short_labels = {
        "lr__setB__standard__unw": "LR-std\nunw",
        "lr__setB__standard__cw": "LR-std\ncw",
        "dt__setB__none__unw": "DT\nunw",
        "dt__setB__none__cw": "DT\ncw",
        "rf__setB__none__unw": "RF\nunw",
        "rf__setB__none__cw": "RF\ncw",
        "hgb__setB__none__unw": "HGB\nunw",
        "hgb__setB__none__cw": "HGB\ncw",
        "knn__setB__standard__unw": "KNN-std\nunw",
    }

    for ax, (strat, title) in zip(axes, strategies):
        sub = delta_df[delta_df["validation_strategy"] == strat].copy()
        x = np.arange(len(sub))
        w = 0.37
        b_vals = sub["base_macro_f1_mean"].to_numpy()
        c_vals = sub["c5_macro_f1_mean"].to_numpy()

        ax.bar(x - w / 2, b_vals, width=w, label="Set B (19 raw)", color="#4C72B0")
        ax.bar(x + w / 2, c_vals, width=w, label="Set B + hour_sin/cos (21)", color="#DD8452")
        for i, dval in enumerate(sub["delta_macro_f1"].to_numpy()):
            top = max(b_vals[i], c_vals[i])
            sign = "+" if dval >= 0 else ""
            ax.text(i, top + 0.012, f"{sign}{dval:.3f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([short_labels.get(k, k) for k in sub["baseline_config_id"]], fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 0.72)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
        if ax is axes[0]:
            ax.set_ylabel("Mean Macro-F1", fontsize=10)

    axes[1].legend(loc="upper right", frameon=True, fontsize=9)
    fig.suptitle(
        "Step 11.2 (C5): Effect of Cyclical Diurnal Features on Set B (No T, RH, SM)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Baseline metrics read from frozen Phase 4.2 outputs; identical Phase 3 folds & seeds (42). Final test set untouched.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_c5_experiment() -> dict[str, Any]:
    """Execute the complete C5 comparison (315 fits) with exclusive output guards."""
    out_files = [
        PHASE4_C5_TABLES_DIR / "c5_fold_metrics.csv",
        PHASE4_C5_TABLES_DIR / "c5_compare_cv_results.csv",
        PHASE4_C5_TABLES_DIR / "c5_delta_vs_setB_baseline.csv",
        PHASE4_C5_TABLES_DIR / "c5_manifest.json",
        PHASE4_C5_FIGURES_DIR / "c5_setB_vs_diurnal_comparison.png",
    ]
    for p in out_files:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing C5 output: {p}")

    # Verify raw baseline & Step 10 inputs before fitting
    raw_sha = bm.compute_sha256(config.RAW_DATA_PATH)
    if raw_sha != config.RAW_EXPECTED_SHA256:
        raise ValueError(f"Raw SHA-256 mismatch: {raw_sha}")
    clean_sha = bm.compute_sha256(config.PROCESSED_DIR / "data_clean.csv")
    tf_sha = bm.compute_sha256(tf.TEMPORAL_FEATURES_CSV)

    df_indexed = load_dev_with_temporal_features()
    dev_ordered_ids = df_indexed[config.ROW_ID_COL].astype(int).tolist()
    dev_ids = set(dev_ordered_ids)
    dev_timestamps = dict(zip(dev_ordered_ids, df_indexed[config.TIMESTAMP_COL].astype(str).tolist()))

    strat_folds = bm.load_stratified_folds(dev_ids)
    temp_folds, temp_cov = bm.load_temporal_folds(
        dev_ids,
        dev_timestamps=dev_timestamps,
        dev_ordered_row_ids=dev_ordered_ids,
    )
    bm.validate_target_classes_preflight(df_indexed, strat_folds, temp_folds)

    matrix = build_c5_matrix()
    started_utc = datetime.now(timezone.utc).isoformat()
    t_start = time.perf_counter()

    all_fold_rows: list[dict[str, Any]] = []
    for strat_label, folds in (
        (p4c.STRATIFIED_CV_NAME, strat_folds),
        (p4c.TEMPORAL_CV_NAME, temp_folds),
    ):
        for i, cfg in enumerate(matrix, 1):
            c0 = time.perf_counter()
            for fold in folds:
                all_fold_rows.append(run_c5_single_fold(cfg, fold, df_indexed))
            elapsed_cfg = time.perf_counter() - c0
            print(
                f"[C5 | {strat_label}] ({i}/{len(matrix)}) {cfg.c5_config_id} "
                f"— {len(folds)} folds in {elapsed_cfg:.1f}s",
                flush=True,
            )
            if cfg.model_name == "random_forest":
                gc.collect()

    elapsed_total = time.perf_counter() - t_start
    fold_df = pd.DataFrame(all_fold_rows)

    cmp_parts = [
        bm.aggregate_compare_cv(fold_df[fold_df["validation_strategy"] == p4c.STRATIFIED_CV_NAME]),
        bm.aggregate_compare_cv(fold_df[fold_df["validation_strategy"] == p4c.TEMPORAL_CV_NAME]),
    ]
    cmp_df = pd.concat(cmp_parts, ignore_index=True)
    delta_df = _build_delta_table(fold_df, cmp_df, matrix)

    PHASE4_C5_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PHASE4_C5_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with (PHASE4_C5_TABLES_DIR / "c5_fold_metrics.csv").open("x", encoding="utf-8", newline="") as f:
        fold_df.to_csv(f, index=False)
    with (PHASE4_C5_TABLES_DIR / "c5_compare_cv_results.csv").open("x", encoding="utf-8", newline="") as f:
        cmp_df.to_csv(f, index=False)
    with (PHASE4_C5_TABLES_DIR / "c5_delta_vs_setB_baseline.csv").open("x", encoding="utf-8", newline="") as f:
        delta_df.to_csv(f, index=False)

    fig_path = PHASE4_C5_FIGURES_DIR / "c5_setB_vs_diurnal_comparison.png"
    _plot_c5_comparison(delta_df, fig_path)

    manifest: dict[str, Any] = {
        "experiment": "Step 11.2 C5 — Controlled Set B vs Set B + Diurnal Features",
        "script": "Source_Code/phase4_c5_experiment.py",
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_total, 3),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "random_seed": p4c.RANDOM_SEED,
        "raw_dataset_sha256": raw_sha,
        "data_clean_sha256": clean_sha,
        "temporal_features_sha256": tf_sha,
        "baseline_source": "results/tables/phase4_2 (read-only; zero rerun)",
        "final_test_accessed": False,
        "n_configs": len(matrix),
        "n_stratified_fits": len(matrix) * len(strat_folds),
        "n_temporal_fits": len(matrix) * len(temp_folds),
        "total_fits": len(fold_df),
        "c5_feature_cols": list(C5_ALL_COLS),
        "n_c5_features": len(C5_ALL_COLS),
        "added_features": list(DIURNAL_COLS),
        "temporal_coverage": temp_cov,
        "n_warnings_total": int(fold_df["n_warnings"].sum()),
        "scientific_interpretation": (
            "Tests whether adding deterministic hour_sin/hour_cos (lookback=0) improves "
            "Set B (no T, RH, SM) classification across 5 model families. "
            "Does NOT remove indirect diurnal proxy association, does NOT recover "
            "missing soil_moisture_pct for Dry_Stress, and does NOT claim future forecasting."
        ),
    }
    with (PHASE4_C5_TABLES_DIR / "c5_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Step 11.2 C5 diurnal comparison.")
    ap.add_argument(
        "--confirm-execute",
        action="store_true",
        help="Explicit safeguard required to run the 315-fit C5 experiment.",
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.confirm_execute:
        raise SystemExit(
            "Refusing to execute C5 experiment without --confirm-execute."
        )
    mf = run_c5_experiment()
    print(
        f"C5 complete: {mf['total_fits']} fits in {mf['elapsed_seconds']}s "
        f"| warnings={mf['n_warnings_total']} | final_test_accessed={mf['final_test_accessed']}"
    )
