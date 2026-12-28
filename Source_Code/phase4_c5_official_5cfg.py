"""Finalize the official 5-configuration C5 comparison (read-only extraction).

Extracts the exact 5 approved configurations from the preserved historical
315-fit C5 experiment outputs (`results/tables/phase4_c5/c5_*.csv`) and pairs
them with the frozen Phase 4.2 Set B baseline — ZERO model refitting, ZERO
modification of historical 315-fit outputs, ZERO final-test access.

Official 5 approved C5 configurations:
1. LR:  StandardScaler + class_weight='balanced'          (`lr__setB__standard__cw`)
2. KNN: StandardScaler + unweighted                       (`knn__setB__standard__unw`)
3. DT:  unscaled       + class_weight='balanced'          (`dt__setB__none__cw`)
4. RF:  unscaled       + class_weight='balanced_subsample'(`rf__setB__none__cw`)
5. HGB: unscaled       + class_weight='balanced'          (`hgb__setB__none__cw`)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Source_Code import config
from Source_Code import phase4_2_benchmark as bm
from Source_Code import preprocessing as prep

TABLES_DIR = config.TABLES_DIR / "phase4_c5"
FIGURES_DIR = config.FIGURES_DIR / "phase4_c5"

OFFICIAL_5_SPECS: tuple[dict[str, Any], ...] = (
    {
        "order": 1,
        "label": "LR (StandardScaler + balanced)",
        "model_name": "logistic_regression",
        "scaling_mode": "standard",
        "use_class_weight": True,
        "class_weight_policy": "balanced",
        "baseline_config_id": "lr__setB__standard__cw",
        "c5_config_id": "lr__setB_diurnal__standard__cw",
    },
    {
        "order": 2,
        "label": "KNN (StandardScaler + unweighted)",
        "model_name": "knn",
        "scaling_mode": "standard",
        "use_class_weight": False,
        "class_weight_policy": "none",
        "baseline_config_id": "knn__setB__standard__unw",
        "c5_config_id": "knn__setB_diurnal__standard__unw",
    },
    {
        "order": 3,
        "label": "DT (unscaled + balanced)",
        "model_name": "decision_tree",
        "scaling_mode": "none",
        "use_class_weight": True,
        "class_weight_policy": "balanced",
        "baseline_config_id": "dt__setB__none__cw",
        "c5_config_id": "dt__setB_diurnal__none__cw",
    },
    {
        "order": 4,
        "label": "RF (unscaled + balanced_subsample)",
        "model_name": "random_forest",
        "scaling_mode": "none",
        "use_class_weight": True,
        "class_weight_policy": "balanced_subsample",
        "baseline_config_id": "rf__setB__none__cw",
        "c5_config_id": "rf__setB_diurnal__none__cw",
    },
    {
        "order": 5,
        "label": "HGB (unscaled + balanced)",
        "model_name": "hist_gradient_boosting",
        "scaling_mode": "none",
        "use_class_weight": True,
        "class_weight_policy": "balanced",
        "baseline_config_id": "hgb__setB__none__cw",
        "c5_config_id": "hgb__setB_diurnal__none__cw",
    },
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_factory_class_weight_policies() -> None:
    """Confirm preprocessing.build_model matches every declared class_weight policy."""
    for spec in OFFICIAL_5_SPECS:
        est = prep.build_model(spec["model_name"], use_class_weight=spec["use_class_weight"])
        actual = getattr(est, "class_weight", "none")
        expected = spec["class_weight_policy"]
        if actual != expected:
            raise ValueError(
                f"Policy mismatch for {spec['model_name']}: actual={actual!r}, expected={expected!r}"
            )


def _plot_official_5cfg(delta_df: pd.DataFrame, out_path: Path) -> None:
    """Save clean grouped Macro-F1 comparison figure for the 5 official C5 configs."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    strategies = [
        ("repeated_stratified_10x3", "Stratified 10×3 (Exchangeable)"),
        ("time_series_split_5_gap48", "Temporal TS-5, gap=48 (24 h)"),
    ]
    short = {
        "lr__setB__standard__cw": "LR-std\n(balanced)",
        "knn__setB__standard__unw": "KNN-std\n(unweighted)",
        "dt__setB__none__cw": "DT\n(balanced)",
        "rf__setB__none__cw": "RF\n(bal_sub)",
        "hgb__setB__none__cw": "HGB\n(balanced)",
    }
    order = [s["baseline_config_id"] for s in OFFICIAL_5_SPECS]

    for ax, (strat, title) in zip(axes, strategies):
        sub = delta_df[delta_df["validation_strategy"] == strat].copy()
        sub["_ord"] = sub["baseline_config_id"].map({k: i for i, k in enumerate(order)})
        sub = sub.sort_values("_ord")

        x = np.arange(len(sub))
        w = 0.36
        b_vals = sub["base_macro_f1_mean"].to_numpy()
        c_vals = sub["c5_macro_f1_mean"].to_numpy()

        ax.bar(x - w / 2, b_vals, width=w, label="Set B (19 raw)", color="#4C72B0")
        ax.bar(x + w / 2, c_vals, width=w, label="Set B + hour_sin/cos (21)", color="#DD8452")
        for i, dval in enumerate(sub["delta_macro_f1"].to_numpy()):
            top = max(b_vals[i], c_vals[i])
            sign = "+" if dval >= 0 else ""
            ax.text(i, top + 0.012, f"{sign}{dval:.4f}", ha="center", va="bottom", fontsize=8.2)

        ax.set_xticks(x)
        ax.set_xticklabels([short[k] for k in sub["baseline_config_id"]], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 0.62)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
        if ax is axes[0]:
            ax.set_ylabel("Mean Macro-F1", fontsize=10)

    axes[1].legend(loc="upper right", frameon=True, fontsize=9)
    fig.suptitle(
        "Official Step 11.2 (C5): Five Approved Configurations — Set B vs Set B + Diurnal",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Extracted read-only from historical 315-fit C5 run & frozen Phase 4.2 Set B baseline (zero refit; final test untouched).",
        ha="center",
        fontsize=8.3,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def extract_official_5cfg(*, overwrite: bool = False) -> dict[str, Any]:
    """Extract official 5-config tables, figure, and manifest without refitting."""
    _verify_factory_class_weight_policies()

    hist_fold_p = TABLES_DIR / "c5_fold_metrics.csv"
    hist_cmp_p = TABLES_DIR / "c5_compare_cv_results.csv"
    hist_delta_p = TABLES_DIR / "c5_delta_vs_setB_baseline.csv"
    hist_mf_p = TABLES_DIR / "c5_manifest.json"
    base_strat_p = bm.PHASE4_2_STRAT_DIR / "compare_cv_results.csv"
    base_temp_p = bm.PHASE4_2_TEMP_DIR / "compare_cv_results.csv"

    out_fold_p = TABLES_DIR / "c5_official_5cfg_fold_metrics.csv"
    out_cmp_p = TABLES_DIR / "c5_official_5cfg_compare.csv"
    out_delta_p = TABLES_DIR / "c5_official_5cfg_delta.csv"
    out_mf_p = TABLES_DIR / "c5_official_5cfg_manifest.json"
    out_fig_p = FIGURES_DIR / "c5_official_5cfg_comparison.png"

    for p in (out_fold_p, out_cmp_p, out_delta_p, out_mf_p, out_fig_p):
        if not overwrite and p.exists():
            raise FileExistsError(f"Refusing to overwrite existing official C5 output: {p}")

    base_ids = [s["baseline_config_id"] for s in OFFICIAL_5_SPECS]
    c5_ids = [s["c5_config_id"] for s in OFFICIAL_5_SPECS]
    order_map = {bid: s["order"] for s, bid in zip(OFFICIAL_5_SPECS, base_ids)}
    policy_map = {bid: s["class_weight_policy"] for s, bid in zip(OFFICIAL_5_SPECS, base_ids)}

    hist_fold = pd.read_csv(hist_fold_p)
    hist_cmp = pd.read_csv(hist_cmp_p)
    hist_delta = pd.read_csv(hist_delta_p)

    # Strict membership verification before writing
    missing_base = set(base_ids) - set(hist_delta["baseline_config_id"])
    missing_c5 = set(c5_ids) - set(hist_cmp["config_id"])
    if missing_base or missing_c5:
        raise ValueError(
            f"Missing approved configs in historical C5 files: base={sorted(missing_base)}, c5={sorted(missing_c5)}"
        )

    fold_5 = hist_fold[hist_fold["baseline_config_id"].isin(base_ids)].copy()
    cmp_5 = hist_cmp[hist_cmp["config_id"].isin(c5_ids)].copy()
    delta_5 = hist_delta[hist_delta["baseline_config_id"].isin(base_ids)].copy()

    if len(fold_5) != 175:
        raise ValueError(f"Expected 175 fold-metric rows (5×35), got {len(fold_5)}.")
    if len(cmp_5) != 10:
        raise ValueError(f"Expected 10 compare rows (5×2), got {len(cmp_5)}.")
    if len(delta_5) != 10:
        raise ValueError(f"Expected 10 delta rows (5×2), got {len(delta_5)}.")

    # Sort deterministically by official order 1..5 within each validation strategy
    strat_order = {"repeated_stratified_10x3": 0, "time_series_split_5_gap48": 1}
    fold_5["_so"] = fold_5["validation_strategy"].map(strat_order)
    fold_5["_co"] = fold_5["baseline_config_id"].map(order_map)
    fold_5 = fold_5.sort_values(["_so", "_co", "repeat_id", "fold_id"]).drop(columns=["_so", "_co"])

    c5_to_base = {s["c5_config_id"]: s["baseline_config_id"] for s in OFFICIAL_5_SPECS}
    cmp_5["_so"] = cmp_5["validation_strategy"].map(strat_order)
    cmp_5["_co"] = cmp_5["config_id"].map(lambda x: order_map[c5_to_base[x]])
    cmp_5 = cmp_5.sort_values(["_so", "_co"]).drop(columns=["_so", "_co"])

    delta_5["_so"] = delta_5["validation_strategy"].map(strat_order)
    delta_5["_co"] = delta_5["baseline_config_id"].map(order_map)
    delta_5.insert(4, "class_weight_policy", delta_5["baseline_config_id"].map(policy_map))
    delta_5 = delta_5.sort_values(["_so", "_co"]).drop(columns=["_so", "_co"])

    mode = "w" if overwrite else "x"
    with out_fold_p.open(mode, encoding="utf-8", newline="") as f:
        fold_5.to_csv(f, index=False)
    with out_cmp_p.open(mode, encoding="utf-8", newline="") as f:
        cmp_5.to_csv(f, index=False)
    with out_delta_p.open(mode, encoding="utf-8", newline="") as f:
        delta_5.to_csv(f, index=False)

    _plot_official_5cfg(delta_5, out_fig_p)

    manifest: dict[str, Any] = {
        "title": "Official Step 11.2 (C5) — Five Approved Configurations",
        "script": "Source_Code/phase4_c5_official_5cfg.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "refit_performed": False,
        "final_test_accessed": False,
        "historical_315_fit_outputs_preserved": True,
        "n_official_configs": 5,
        "n_validation_strategies": 2,
        "n_stratified_fold_rows": int((fold_5["validation_strategy"] == "repeated_stratified_10x3").sum()),
        "n_temporal_fold_rows": int((fold_5["validation_strategy"] == "time_series_split_5_gap48").sum()),
        "total_fold_rows_extracted": int(len(fold_5)),
        "official_configurations": list(OFFICIAL_5_SPECS),
        "source_artifacts_sha256": {
            "historical_c5_fold_metrics": _sha256(hist_fold_p),
            "historical_c5_compare_cv": _sha256(hist_cmp_p),
            "historical_c5_delta": _sha256(hist_delta_p),
            "historical_c5_manifest": _sha256(hist_mf_p),
            "phase4_2_stratified_compare_cv": _sha256(base_strat_p),
            "phase4_2_temporal_compare_cv": _sha256(base_temp_p),
        },
        "metric_provenance": (
            "Baseline Set B (19 features) metrics originate from frozen Phase 4.2 outputs "
            "(results/tables/phase4_2/{stratified,temporal}/{compare_cv_results,fold_metrics}.csv). "
            "Variant Set B + {hour_sin, hour_cos} (21 features) metrics originate from the "
            "preserved historical 315-fit C5 experiment outputs (results/tables/phase4_c5/c5_*.csv)."
        ),
    }
    with out_mf_p.open(mode, encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = extract_official_5cfg(overwrite=False)
    print(
        f"Official 5-config C5 extracted: {m['n_official_configs']} configs x "
        f"{m['n_validation_strategies']} strategies ({m['total_fold_rows_extracted']} fold rows), "
        f"refit_performed={m['refit_performed']}"
    )
