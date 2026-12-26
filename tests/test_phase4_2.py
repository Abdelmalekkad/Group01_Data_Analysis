"""Unit and synthetic smoke tests for Phase 4.2 benchmarking infrastructure.

STRICT ISOLATION:
- Zero project-data training or CV execution.
- Zero access to test_index.csv.
- Zero Phase 4.2 benchmark outputs written to repo directories (tmp_path only).
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src import phase4_2_benchmark as bm
from src import phase4_config as p4c


def _synthetic_dev_df(n: int = 80, seed: int = 7) -> pd.DataFrame:
    """Create a tiny synthetic frame with all 22 predictors, target, and forbidden cols."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {config.ROW_ID_COL: np.arange(n, dtype=np.int64)}
    for col in p4c.NUMERIC_PREDICTORS_ALL:
        data[col] = rng.normal(loc=50.0, scale=15.0, size=n)
    # Give one numeric feature wide range to test scaling/warning capture paths
    data["light_intensity_lux"] = rng.uniform(0.0, 100000.0, size=n)
    data["crop_type"] = rng.choice(["Wheat", "Corn", "Rice"], size=n)
    data["growth_stage"] = rng.choice(["Seedling", "Flowering"], size=n)
    # Forbidden columns must never enter fitted pipelines
    data["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="30min").astype(str)
    data["sensor_node_id"] = rng.choice(["S01", "S02"], size=n)
    data["irrigation_status"] = "Off"
    data["irrigation_amount_l"] = 0.0
    data["water_flow_rate_l_min"] = 0.0
    # Guarantee all 5 target classes appear in both halves (40 train / 40 val)
    classes = list(p4c.TARGET_CLASSES)
    y = np.tile(classes, n // len(classes) + 1)[:n]
    data[p4c.TARGET_COL] = y
    return pd.DataFrame(data).set_index(config.ROW_ID_COL, drop=False)


class TestPhase42MatrixAndGuards:
    def test_exact_40_config_core_matrix_and_per_model_counts(self) -> None:
        matrix = bm.build_experiment_matrix()
        assert len(matrix) == 40
        assert len({c.config_id for c in matrix}) == 40

        counts: dict[str, int] = {}
        for c in matrix:
            counts[c.model_name] = counts.get(c.model_name, 0) + 1

        assert counts == {
            "dummy": 1,
            "logistic_regression": 12,
            "knn": 9,
            "decision_tree": 6,
            "random_forest": 6,
            "hist_gradient_boosting": 6,
        }
        assert sum(counts.values()) * 35 == 1400

        # Ensure LR class-weighted variants always use standard scaling (no confound)
        lr_cw = [c for c in matrix if c.model_name == "logistic_regression" and c.use_class_weight]
        assert len(lr_cw) == 3
        assert all(c.scaling_mode == "standard" for c in lr_cw)
        # Ensure Dummy and KNN never use class_weight
        assert all(not c.use_class_weight for c in matrix if c.model_name in ("dummy", "knn"))
        # Ensure winsorization remains inactive across every config
        assert all(c.outlier_mode == "none" for c in matrix)
        # Ensure reproducible matrix hash
        assert bm.compute_matrix_sha256(matrix) == bm.compute_matrix_sha256(bm.build_experiment_matrix())

    def test_execution_refused_without_confirm_flag(self, tmp_path) -> None:
        with pytest.raises(RuntimeError, match="confirm_execute=True"):
            bm.run_phase4_2_benchmark(
                confirm_execute=False,
                out_tables_dir=tmp_path / "tables",
                out_figures_dir=tmp_path / "figs",
            )
        assert not (tmp_path / "tables").exists()

    def test_runner_source_never_references_test_index_csv(self) -> None:
        src_text = Path(inspect.getfile(bm)).read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        # Collect module/class/function docstring Constant nodes so prose comments do not false-positive
        docstring_nodes: set[ast.AST] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_nodes.add(node.body[0].value)

        code_literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node not in docstring_nodes
        ]
        assert not any("test_index" in s for s in code_literals)

    def test_nested_output_paths_isolate_from_phase1_to_41_guards(self) -> None:
        assert bm.PHASE4_2_TABLES_DIR == config.TABLES_DIR / "phase4_2"
        assert bm.PHASE4_2_STRAT_DIR == config.TABLES_DIR / "phase4_2" / "stratified"
        assert bm.PHASE4_2_TEMP_DIR == config.TABLES_DIR / "phase4_2" / "temporal"
        assert bm.PHASE4_2_FIGURES_DIR == config.FIGURES_DIR / "phase4_2"
        # Phase 4.2 benchmark was authorized and executed; outputs must stay inside nested dirs
        assert bm.PHASE4_2_TABLES_DIR.is_dir()
        assert bm.PHASE4_2_STRAT_DIR.is_dir()
        assert bm.PHASE4_2_TEMP_DIR.is_dir()
        assert bm.PHASE4_2_FIGURES_DIR.is_dir()
        for flat_forbidden in (
            config.TABLES_DIR / "fold_metrics.csv",
            config.TABLES_DIR / "fold_predictions.csv",
            config.TABLES_DIR / "compare_cv_results.csv",
            config.FIGURES_DIR / "confusion_matrix.png",
            config.FIGURES_DIR / "cv_results_comparison.png",
        ):
            assert not flat_forbidden.exists(), f"Phase 4.2 leaked to flat path: {flat_forbidden}"


class TestPhase42FoldValidationAndLeakage:
    def test_fold_loaders_validate_exact_membership_and_temporal_gap(self) -> None:
        dev_df = bm.load_development_data()
        dev_ordered_ids = dev_df[config.ROW_ID_COL].astype(int).tolist()
        dev_ids = set(dev_ordered_ids)
        dev_timestamps = dict(zip(dev_ordered_ids, dev_df[config.TIMESTAMP_COL].astype(str).tolist()))
        assert len(dev_ids) == 11962

        s_folds = bm.load_stratified_folds(dev_ids)
        assert len(s_folds) == 30
        assert all(f.n_gap_excluded == 0 for f in s_folds)

        t_folds, coverage = bm.load_temporal_folds(
            dev_ids,
            dev_timestamps=dev_timestamps,
            dev_ordered_row_ids=dev_ordered_ids,
        )
        assert len(t_folds) == 5
        assert all(f.n_gap_excluded == 48 for f in t_folds)
        assert coverage == {
            "dev_rows": 11962,
            "validated_at_least_once": 9965,
            "globally_never_validated": 1997,
            "fold1_train_rows": 1949,
            "fold1_gap_rows": 48,
            "later_folds_gap_rows_total": 192,
            "later_folds_gap_rows_previously_validated": 192,
        }

        # Preflight class check on real dev target labels only (ZERO model fitting!)
        preflight_rows = bm.validate_target_classes_preflight(dev_df, s_folds, t_folds)
        assert len(preflight_rows) == 35
        for row in preflight_rows:
            for cls in p4c.TARGET_CLASSES:
                assert row[f"train_{cls}"] > 0

    def test_probability_alignment_and_reload_validation(self, tmp_path) -> None:
        # Shuffled estimator.classes_ order must align strictly to TARGET_CLASSES
        shuffled_cls = np.array(["Optimal", "Adverse", "Heat_Stress", "Dry_Stress", "High_Humidity"])
        raw_p = np.array(
            [
                [0.40, 0.20, 0.05, 0.25, 0.10],
                [0.10, 0.30, 0.15, 0.35, 0.10],
            ]
        )
        aligned = bm.align_and_validate_probabilities(raw_p, shuffled_cls)
        # Canonical order: Adverse, Dry_Stress, Heat_Stress, High_Humidity, Optimal
        expected_row0 = [0.20, 0.25, 0.05, 0.10, 0.40]
        assert np.allclose(aligned[0], expected_row0, atol=1e-12)

        # Bad probability sum rejected before serialization
        bad_p = raw_p.copy()
        bad_p[0, 0] += 0.01
        with pytest.raises(ValueError, match="violate tolerance"):
            bm.align_and_validate_probabilities(bad_p, shuffled_cls)

        # Gzip serialization at %.10f passes reload tolerance 1e-7
        pdf = pd.DataFrame(aligned, columns=[f"proba_{c}" for c in p4c.TARGET_CLASSES])
        gz_path = tmp_path / "preds.csv.gz"
        bm.write_predictions_gzip(pdf, gz_path)
        reloaded = pd.read_csv(gz_path)
        bm.validate_reloaded_probabilities(reloaded, atol=bm.PROBA_RELOAD_ATOL)


class TestPhase42SyntheticSmokeAndAggregation:
    def test_single_fold_smoke_all_model_types_and_hgb_diagnostics(self) -> None:
        df = _synthetic_dev_df(n=80, seed=42)
        fold = bm.FoldSpec(
            validation_strategy="synthetic_temporal",
            repeat_id=1,
            fold_id=1,
            train_row_ids=tuple(range(0, 40)),
            val_row_ids=tuple(range(50, 80)),
            gap_row_ids=tuple(range(40, 50)),
        )
        # Test HGB (cw + unw), LR (standard+cw), and Dummy on synthetic data ONLY
        configs = [
            bm._make_config("B", "hist_gradient_boosting", "none", True),
            bm._make_config("B", "hist_gradient_boosting", "none", False),
            bm._make_config("B", "logistic_regression", "standard", True),
            bm._make_config("A", "dummy", "none", False),
        ]
        for cfg in configs:
            mrow, pdf, cm = bm.run_single_fold(cfg, fold, df)
            assert mrow["n_train"] == 40
            assert mrow["n_val"] == 30
            assert mrow["n_gap_excluded"] == 10
            assert mrow["train_time_s"] >= 0.0
            assert mrow["predict_time_s"] >= 0.0
            assert mrow["predict_proba_time_s"] >= 0.0
            assert 0.0 <= mrow["accuracy"] <= 1.0
            assert 0.0 <= mrow["balanced_accuracy"] <= 1.0
            assert 0.0 <= mrow["macro_f1"] <= 1.0
            assert cm.shape == (5, 5) and cm.sum() == 30
            assert len(pdf) == 30
            assert pdf["row_id"].tolist() == list(range(50, 80))
            assert set(pdf["row_id"]).isdisjoint(set(fold.gap_row_ids))
            assert set(pdf["row_id"]).isdisjoint(set(fold.train_row_ids))
            if cfg.model_name == "hist_gradient_boosting":
                assert isinstance(mrow["do_early_stopping_"], bool)
                assert isinstance(mrow["n_iter_"], int) and mrow["n_iter_"] >= 1
            else:
                assert pd.isna(mrow["do_early_stopping_"])
                assert pd.isna(mrow["n_iter_"])

    def test_single_fold_reproducibility_and_overlap_guard(self) -> None:
        df = _synthetic_dev_df(n=60, seed=11)
        bad_fold = bm.FoldSpec(
            validation_strategy="syn",
            repeat_id=1,
            fold_id=1,
            train_row_ids=tuple(range(0, 35)),
            val_row_ids=tuple(range(30, 60)),
        )
        cfg = bm._make_config("C", "random_forest", "none", False)
        with pytest.raises(ValueError, match="overlap"):
            bm.run_single_fold(cfg, bad_fold, df)

        good_fold = bm.FoldSpec(
            validation_strategy="syn",
            repeat_id=1,
            fold_id=1,
            train_row_ids=tuple(range(0, 30)),
            val_row_ids=tuple(range(30, 60)),
        )
        m1, p1, c1 = bm.run_single_fold(cfg, good_fold, df)
        m2, p2, c2 = bm.run_single_fold(cfg, good_fold, df)
        assert m1["macro_f1"] == m2["macro_f1"]
        assert p1["y_pred"].tolist() == p2["y_pred"].tolist()
        assert np.array_equal(c1, c2)

    def test_repeat_oof_aggregation_and_model_selection_tiebreak(self) -> None:
        df = _synthetic_dev_df(n=40, seed=5)
        cfg_a = bm._make_config("B", "dummy", "none", False)
        f1 = bm.FoldSpec("syn", 1, 1, tuple(range(20, 40)), tuple(range(0, 20)))
        f2 = bm.FoldSpec("syn", 1, 2, tuple(range(0, 20)), tuple(range(20, 40)))
        m1, p1, _ = bm.run_single_fold(cfg_a, f1, df)
        m2, p2, _ = bm.run_single_fold(cfg_a, f2, df)
        preds = pd.concat([p1, p2], ignore_index=True)
        oof = bm.aggregate_stratified_repeat_oof(preds, expected_row_ids=set(range(40)))
        assert len(oof) == 1 and int(oof.iloc[0]["n_unique_rows"]) == 40
        cmp_df = bm.aggregate_compare_cv(pd.DataFrame([m1, m2]), repeat_oof_df=oof)
        assert "oof_macro_f1_repeat_mean" in cmp_df.columns

        # Tie-breaking rule: macro_f1_mean desc, balanced_accuracy_mean desc, config_id asc
        tie_df = pd.DataFrame(
            [
                {
                    "validation_strategy": "s",
                    "feature_set": "B",
                    "config_id": "z_cfg",
                    "macro_f1_mean": 0.80,
                    "balanced_accuracy_mean": 0.75,
                },
                {
                    "validation_strategy": "s",
                    "feature_set": "B",
                    "config_id": "a_cfg",
                    "macro_f1_mean": 0.80,
                    "balanced_accuracy_mean": 0.78,
                },
            ]
        )
        winner = bm.select_best_config_per_feature_set(tie_df)
        assert winner.iloc[0]["config_id"] == "a_cfg"

    def test_single_fold_smoke_dt_rf_knn_and_class_weights(self) -> None:
        df = _synthetic_dev_df(n=80, seed=99)
        fold = bm.FoldSpec(
            validation_strategy="synthetic_temporal",
            repeat_id=1,
            fold_id=1,
            train_row_ids=tuple(range(0, 40)),
            val_row_ids=tuple(range(50, 80)),
            gap_row_ids=tuple(range(40, 50)),
        )
        configs = [
            bm._make_config("A", "decision_tree", "none", False),
            bm._make_config("A", "decision_tree", "none", True),
            bm._make_config("B", "random_forest", "none", False),
            bm._make_config("B", "random_forest", "none", True),
            bm._make_config("C", "knn", "standard", False),
            bm._make_config("C", "knn", "robust", False),
        ]
        for cfg in configs:
            mrow, pdf, cm = bm.run_single_fold(cfg, fold, df)
            assert mrow["n_train"] == 40
            assert mrow["n_val"] == 30
            assert mrow["n_gap_excluded"] == 10
            assert 0.0 <= mrow["accuracy"] <= 1.0
            assert 0.0 <= mrow["balanced_accuracy"] <= 1.0
            assert 0.0 <= mrow["macro_f1"] <= 1.0
            assert cm.shape == (5, 5) and cm.sum() == 30
            assert len(pdf) == 30
            assert pd.isna(mrow["do_early_stopping_"])
            assert pd.isna(mrow["n_iter_"])

    def test_authorized_phase4_2_benchmark_outputs_exist_and_valid(self) -> None:
        expected_files = [
            bm.PHASE4_2_TABLES_DIR / "phase4_2_manifest.json",
            bm.PHASE4_2_TABLES_DIR / "compare_cv_combined.csv",
            bm.PHASE4_2_STRAT_DIR / "fold_metrics.csv",
            bm.PHASE4_2_STRAT_DIR / "fold_predictions.csv.gz",
            bm.PHASE4_2_STRAT_DIR / "repeat_oof_metrics.csv",
            bm.PHASE4_2_STRAT_DIR / "compare_cv_results.csv",
            bm.PHASE4_2_STRAT_DIR / "confusion_matrices.csv",
            bm.PHASE4_2_TEMP_DIR / "fold_metrics.csv",
            bm.PHASE4_2_TEMP_DIR / "fold_predictions.csv.gz",
            bm.PHASE4_2_TEMP_DIR / "compare_cv_results.csv",
            bm.PHASE4_2_TEMP_DIR / "confusion_matrices.csv",
            bm.PHASE4_2_FIGURES_DIR / "confusion_matrices_set_A_B_C.png",
            bm.PHASE4_2_FIGURES_DIR / "cv_results_comparison_stratified.png",
            bm.PHASE4_2_FIGURES_DIR / "cv_results_comparison_temporal.png",
            bm.PHASE4_2_REPORT_PATH,
        ]
        for path in expected_files:
            assert path.exists(), f"Missing authorized Phase 4.2 artifact: {path}"
            assert path.stat().st_size > 0, f"Empty authorized Phase 4.2 artifact: {path}"

        manifest = json.loads((bm.PHASE4_2_TABLES_DIR / "phase4_2_manifest.json").read_text(encoding="utf-8"))
        assert manifest["final_test_accessed"] is False
        assert manifest["n_configs"] == 40
        assert manifest["n_stratified_fits"] == 1200
        assert manifest["n_temporal_fits"] == 200
        assert manifest["total_fits"] == 1400


def _make_syn_stratified_csv(tmp_path: Path) -> tuple[set[int], Path]:
    """Build valid minimal synthetic stratified CSV (repeat=1, folds=1..2, dev=0..9)."""
    dev_ids = set(range(10))
    rows = [
        # fold 1: val 0..4, train 5..9
        *[{"repeat_id": 1, "fold_id": 1, "row_id": r, "split": "train"} for r in range(5, 10)],
        *[{"repeat_id": 1, "fold_id": 1, "row_id": r, "split": "validation"} for r in range(0, 5)],
        # fold 2: val 5..9, train 0..4
        *[{"repeat_id": 1, "fold_id": 2, "row_id": r, "split": "train"} for r in range(0, 5)],
        *[{"repeat_id": 1, "fold_id": 2, "row_id": r, "split": "validation"} for r in range(5, 10)],
    ]
    p = tmp_path / "strat.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return dev_ids, p


def _make_syn_temporal_csv(
    tmp_path: Path,
) -> tuple[set[int], list[int], dict[int, str], Path]:
    """Build valid minimal synthetic temporal CSV (folds=1..2, gap=2, dev=0..15)."""
    dev_ordered = list(range(16))
    dev_ids = set(dev_ordered)
    ts_list = pd.date_range("2024-01-01", periods=16, freq="30min").strftime("%Y-%m-%d %H:%M:%S").tolist()
    dev_ts = dict(zip(dev_ordered, ts_list))
    rows: list[dict[str, object]] = []
    # Fold 1: train 0..3, gap 4..5, val 6..9
    for r in range(0, 4):
        rows.append({"fold_id": 1, "row_id": r, "timestamp": dev_ts[r], "split": "train"})
    for r in range(4, 6):
        rows.append({"fold_id": 1, "row_id": r, "timestamp": dev_ts[r], "split": "gap"})
    for r in range(6, 10):
        rows.append({"fold_id": 1, "row_id": r, "timestamp": dev_ts[r], "split": "validation"})
    # Fold 2: train 0..7 (strictly nests 0..3), gap 8..9, val 10..13 (disjoint from 6..9)
    for r in range(0, 8):
        rows.append({"fold_id": 2, "row_id": r, "timestamp": dev_ts[r], "split": "train"})
    for r in range(8, 10):
        rows.append({"fold_id": 2, "row_id": r, "timestamp": dev_ts[r], "split": "gap"})
    for r in range(10, 14):
        rows.append({"fold_id": 2, "row_id": r, "timestamp": dev_ts[r], "split": "validation"})
    p = tmp_path / "temp.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return dev_ids, dev_ordered, dev_ts, p


class TestPhase42RemediationSplitIntegrity:
    def test_stratified_rejects_duplicates_bad_ids_labels_and_membership(self, tmp_path) -> None:
        import json

        dev_ids, csv_p = _make_syn_stratified_csv(tmp_path)
        base_df = pd.read_csv(csv_p)

        # Valid baseline passes
        folds = bm.load_stratified_folds(
            dev_ids, csv_p, splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
        )
        assert len(folds) == 2

        # Duplicate row_id in train partition
        dup_tr = pd.concat([base_df, base_df[(base_df["fold_id"] == 1) & (base_df["split"] == "train")].iloc[[0]]])
        dup_tr.to_csv(tmp_path / "dup_tr.csv", index=False)
        with pytest.raises(ValueError, match="Duplicate"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "dup_tr.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Duplicate row_id in validation partition
        dup_va = pd.concat([base_df, base_df[(base_df["fold_id"] == 1) & (base_df["split"] == "validation")].iloc[[0]]])
        dup_va.to_csv(tmp_path / "dup_va.csv", index=False)
        with pytest.raises(ValueError, match="Duplicate"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "dup_va.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Missing fold ID
        miss_f = base_df[base_df["fold_id"] == 1]
        miss_f.to_csv(tmp_path / "miss_f.csv", index=False)
        with pytest.raises(ValueError, match="mismatch"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "miss_f.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Unexpected fold ID
        extra_f = pd.concat([base_df, pd.DataFrame([{"repeat_id": 1, "fold_id": 99, "row_id": 0, "split": "train"}])])
        extra_f.to_csv(tmp_path / "extra_f.csv", index=False)
        with pytest.raises(ValueError, match="mismatch"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "extra_f.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Invalid split label
        bad_lbl = base_df.copy()
        bad_lbl.loc[0, "split"] = "holdout"
        bad_lbl.to_csv(tmp_path / "bad_lbl.csv", index=False)
        with pytest.raises(ValueError, match="Invalid split label"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "bad_lbl.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Missing validation ID (dropped row 0 from val fold 1)
        miss_va = base_df[~((base_df["fold_id"] == 1) & (base_df["split"] == "validation") & (base_df["row_id"] == 0))]
        miss_va.to_csv(tmp_path / "miss_va.csv", index=False)
        with pytest.raises(ValueError, match="complement"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "miss_va.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Extra validation ID (non-dev row 999)
        extra_va = pd.concat([base_df, pd.DataFrame([{"repeat_id": 1, "fold_id": 1, "row_id": 999, "split": "validation"}])])
        extra_va.to_csv(tmp_path / "extra_va.csv", index=False)
        with pytest.raises(ValueError, match="non-development"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "extra_va.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # Train/validation overlap
        overlap = pd.concat([base_df, pd.DataFrame([{"repeat_id": 1, "fold_id": 1, "row_id": 0, "split": "train"}])])
        overlap.to_csv(tmp_path / "overlap.csv", index=False)
        with pytest.raises(ValueError, match="overlap"):
            bm.load_stratified_folds(
                dev_ids, tmp_path / "overlap.csv", splits_json_path=None, expected_repeats=(1,), expected_folds=(1, 2)
            )

        # CSV vs JSON mismatch
        bad_json = tmp_path / "bad_strat.json"
        bad_json.write_text(
            json.dumps(
                {
                    "folds": [
                        {"repeat_id": 1, "fold_id": 1, "train_row_ids": [5, 6, 7, 8, 9], "validation_row_ids": [0, 1, 2, 3, 4]},
                        {"repeat_id": 1, "fold_id": 2, "train_row_ids": [0, 1, 2, 3, 4], "validation_row_ids": [9, 8, 7, 6, 5]},
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="CSV/JSON membership mismatch"):
            bm.load_stratified_folds(
                dev_ids, csv_p, splits_json_path=bad_json, expected_repeats=(1,), expected_folds=(1, 2)
            )


class TestPhase42RemediationTemporalIntegrity:
    def test_temporal_rejects_chronology_nesting_gap_and_test_leaks(self, tmp_path) -> None:
        import json

        dev_ids, dev_ord, dev_ts, csv_p = _make_syn_temporal_csv(tmp_path)
        base_df = pd.read_csv(csv_p)

        def _check(df_in: pd.DataFrame, name: str, j_path=None):
            p = tmp_path / name
            df_in.to_csv(p, index=False)
            return bm.load_temporal_folds(
                dev_ids,
                p,
                dev_timestamps=dev_ts,
                dev_ordered_row_ids=dev_ord,
                splits_json_path=j_path,
                fold_summary_path=None,
                expected_folds=(1, 2),
                expected_gap_rows=2,
            )

        # Baseline valid temporal file passes
        t_folds, _ = _check(base_df, "valid_t.csv")
        assert len(t_folds) == 2

        # Duplicate temporal gap ID
        dup_gp = pd.concat([base_df, base_df[(base_df["fold_id"] == 1) & (base_df["split"] == "gap")].iloc[[0]]])
        with pytest.raises(ValueError, match="Duplicate"):
            _check(dup_gp, "dup_gp.csv")

        # Non-chronological training rows
        rev_tr = base_df.copy()
        tr_idx = rev_tr[(rev_tr["fold_id"] == 1) & (rev_tr["split"] == "train")].index
        rev_tr.loc[tr_idx, ["row_id", "timestamp"]] = rev_tr.loc[tr_idx[::-1], ["row_id", "timestamp"]].to_numpy()
        with pytest.raises(ValueError, match="not strictly chronological"):
            _check(rev_tr, "rev_tr.csv")

        # Non-chronological validation rows
        rev_va = base_df.copy()
        va_idx = rev_va[(rev_va["fold_id"] == 1) & (rev_va["split"] == "validation")].index
        rev_va.loc[va_idx, ["row_id", "timestamp"]] = rev_va.loc[va_idx[::-1], ["row_id", "timestamp"]].to_numpy()
        with pytest.raises(ValueError, match="not strictly chronological"):
            _check(rev_va, "rev_va.csv")

        # Incorrect gap placement (swap gap 4..5 with val 6..7 -> gap after val start)
        bad_gp = base_df.copy()
        g_idx = bad_gp[(bad_gp["fold_id"] == 1) & (bad_gp["split"] == "gap")].index
        v_idx = bad_gp[(bad_gp["fold_id"] == 1) & (bad_gp["split"] == "validation")].index[:2]
        tmp_vals = bad_gp.loc[g_idx, ["row_id", "timestamp"]].to_numpy().copy()
        bad_gp.loc[g_idx, ["row_id", "timestamp"]] = bad_gp.loc[v_idx, ["row_id", "timestamp"]].to_numpy()
        bad_gp.loc[v_idx, ["row_id", "timestamp"]] = tmp_vals
        with pytest.raises(ValueError, match="not strictly positioned"):
            _check(bad_gp, "bad_gp.csv")

        # Non-nested expanding training window (Fold 2 drops row 0, replaces with row 14)
        non_nest = base_df.copy()
        mask_f2_0 = (non_nest["fold_id"] == 2) & (non_nest["split"] == "train") & (non_nest["row_id"] == 0)
        non_nest.loc[mask_f2_0, "row_id"] = 14
        non_nest.loc[mask_f2_0, "timestamp"] = dev_ts[14]
        non_nest = non_nest.sort_values(["fold_id", "split", "timestamp"]).reset_index(drop=True)
        with pytest.raises(ValueError, match="does not strictly nest"):
            _check(non_nest, "non_nest.csv")

        # Overlapping validation folds (Fold 2 validation includes row 9 from Fold 1 validation)
        ov_va = base_df.copy()
        ov_va = pd.concat(
            [ov_va, pd.DataFrame([{"fold_id": 2, "row_id": 9, "timestamp": dev_ts[9], "split": "validation"}])]
        )
        with pytest.raises(ValueError, match="Overlap among train/gap/val"):
            _check(ov_va, "ov_va.csv")

        # Gap row entering training
        gp_in_tr = pd.concat(
            [base_df, pd.DataFrame([{"fold_id": 1, "row_id": 4, "timestamp": dev_ts[4], "split": "train"}])]
        )
        with pytest.raises(ValueError, match="Overlap among train/gap/val"):
            _check(gp_in_tr, "gp_in_tr.csv")

        # Final-test / non-dev ID entering temporal fold
        test_leak = pd.concat(
            [base_df, pd.DataFrame([{"fold_id": 2, "row_id": 12010, "timestamp": "2024-09-07 05:00:00", "split": "validation"}])]
        )
        with pytest.raises(ValueError, match="non-development"):
            _check(test_leak, "test_leak.csv")

        # Training window with internal missing position (drop row 1 from Fold 1 train)
        tr_gap_internal = base_df[
            ~((base_df["fold_id"] == 1) & (base_df["split"] == "train") & (base_df["row_id"] == 1))
        ]
        with pytest.raises(ValueError, match="complete prefix starting at 0"):
            _check(tr_gap_internal, "tr_gap_internal.csv")

        # Training window not beginning at first development position (drop row 0 from Fold 1 train)
        tr_no_zero = base_df[
            ~((base_df["fold_id"] == 1) & (base_df["split"] == "train") & (base_df["row_id"] == 0))
        ]
        with pytest.raises(ValueError, match="complete prefix starting at 0"):
            _check(tr_no_zero, "tr_no_zero.csv")

        # Validation window with internal missing position (drop row 7 from Fold 1 validation)
        va_gap_internal = base_df[
            ~((base_df["fold_id"] == 1) & (base_df["split"] == "validation") & (base_df["row_id"] == 7))
        ]
        with pytest.raises(ValueError, match="validation positions must be contiguous"):
            _check(va_gap_internal, "va_gap_internal.csv")

        # Incorrect fold membership vs JSON
        bad_j = tmp_path / "bad_temp.json"
        bad_j.write_text(
            json.dumps(
                {
                    "folds": [
                        {"fold_id": 1, "train_row_ids": [0, 1, 2, 3], "gap_row_ids": [4, 5], "validation_row_ids": [6, 7, 8, 9]},
                        {"fold_id": 2, "train_row_ids": [0, 1, 2, 3, 4, 5, 6], "gap_row_ids": [8, 9], "validation_row_ids": [10, 11, 12, 13]},
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="CSV/JSON membership mismatch"):
            _check(base_df, "valid_t_j.csv", j_path=bad_j)


class TestPhase42RemediationPreflightAndOOF:
    def test_preflight_target_class_validation(self) -> None:
        df = _synthetic_dev_df(n=40, seed=1)
        f_strat = bm.FoldSpec(p4c.STRATIFIED_CV_NAME, 1, 1, tuple(range(0, 30)), tuple(range(30, 40)))
        f_temp = bm.FoldSpec(p4c.TEMPORAL_CV_NAME, 1, 1, tuple(range(0, 25)), tuple(range(30, 40)), tuple(range(25, 30)))

        # Valid when all 5 classes present in both train folds
        rows = bm.validate_target_classes_preflight(df, [f_strat], [f_temp])
        assert len(rows) == 2

        # Missing class in stratified training fold
        df_miss_s = df.copy()
        df_miss_s.loc[df_miss_s.index.isin(range(0, 30)) & (df_miss_s[p4c.TARGET_COL] == "Heat_Stress"), p4c.TARGET_COL] = "Optimal"
        with pytest.raises(ValueError, match="missing=\\['Heat_Stress'\\]"):
            bm.validate_target_classes_preflight(df_miss_s, [f_strat], [f_temp])

        # Missing class in temporal training fold
        df_miss_t = df.copy()
        df_miss_t.loc[df_miss_t.index.isin(range(0, 25)) & (df_miss_t[p4c.TARGET_COL] == "High_Humidity"), p4c.TARGET_COL] = "Adverse"
        with pytest.raises(ValueError, match="missing=\\['High_Humidity'\\]"):
            bm.validate_target_classes_preflight(df_miss_t, [f_strat], [f_temp])

        # Unexpected target label
        df_extra = df.copy()
        df_extra.loc[0, p4c.TARGET_COL] = "Unknown_Stress"
        with pytest.raises(ValueError, match="Unexpected target labels"):
            bm.validate_target_classes_preflight(df_extra, [f_strat], [f_temp])

    def test_oof_validation_rejects_missing_extra_and_duplicate_ids(self) -> None:
        df = _synthetic_dev_df(n=40, seed=5)
        cfg = bm._make_config("B", "dummy", "none", False)
        f1 = bm.FoldSpec("syn", 1, 1, tuple(range(20, 40)), tuple(range(0, 20)))
        f2 = bm.FoldSpec("syn", 1, 2, tuple(range(0, 20)), tuple(range(20, 40)))
        _, p1, _ = bm.run_single_fold(cfg, f1, df)
        _, p2, _ = bm.run_single_fold(cfg, f2, df)
        full_p = pd.concat([p1, p2], ignore_index=True)

        # Complete repeat passes
        oof = bm.aggregate_stratified_repeat_oof(full_p, expected_row_ids=set(range(40)))
        assert len(oof) == 1 and int(oof.iloc[0]["n_unique_rows"]) == 40

        # Missing dev ID
        with pytest.raises(ValueError, match="count mismatch"):
            bm.aggregate_stratified_repeat_oof(full_p.iloc[1:], expected_row_ids=set(range(40)))

        # Extra dev ID (same count, wrong row_id set)
        extra_p = full_p.copy()
        extra_p.loc[0, "row_id"] = 999
        with pytest.raises(ValueError, match="row_id set mismatch"):
            bm.aggregate_stratified_repeat_oof(extra_p, expected_row_ids=set(range(40)))

        # Duplicate OOF prediction
        dup_p = pd.concat([full_p, full_p.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="Duplicate OOF"):
            bm.aggregate_stratified_repeat_oof(dup_p, expected_row_ids=set(range(40)))


class TestPhase42RemediationFeatureValidation:
    def test_rejects_duplicate_columns_missing_predictors_and_bad_dtypes(self) -> None:
        df = _synthetic_dev_df(n=40, seed=13)
        fold = bm.FoldSpec("syn", 1, 1, tuple(range(0, 25)), tuple(range(25, 40)))
        cfg = bm._make_config("C", "dummy", "none", False)

        # Duplicate DataFrame column names
        dup_df = pd.concat([df, df[["soil_ph"]]], axis=1)
        with pytest.raises(ValueError, match="Duplicate column name"):
            bm._validate_and_select_features(dup_df, "C")
        with pytest.raises(ValueError, match="Duplicate column name"):
            bm.run_single_fold(cfg, fold, dup_df)

        # Missing approved predictor
        with pytest.raises(KeyError, match="Missing required column"):
            bm._validate_and_select_features(df.drop(columns=["soil_ph"]), "C")

        # Incompatible numeric column dtype (string/object and bool)
        bad_num_str = df.copy()
        bad_num_str["soil_ph"] = "not_a_number"
        with pytest.raises(TypeError, match="Numeric predictor 'soil_ph'"):
            bm._validate_and_select_features(bad_num_str, "C")

        bad_num_bool = df.copy()
        bad_num_bool["soil_ph"] = True
        with pytest.raises(TypeError, match="Numeric predictor 'soil_ph'"):
            bm._validate_and_select_features(bad_num_bool, "C")

        # Incompatible categorical column dtype (numeric float)
        bad_cat = df.copy()
        bad_cat["crop_type"] = 1.23
        with pytest.raises(TypeError, match="Categorical predictor 'crop_type'"):
            bm._validate_and_select_features(bad_cat, "C")

        # Verify forbidden columns never enter the fitted preprocessing pipeline
        from src import preprocessing as prep

        for fs in ("A", "B", "C"):
            X_sel = bm._validate_and_select_features(df, fs)
            pre = prep.build_preprocessor(fs)
            pre.fit(X_sel)
            seen_cols = set(pre.feature_names_in_)
            assert seen_cols == set(prep.get_feature_set(fs).all_cols)
            assert seen_cols.isdisjoint(p4c.FORBIDDEN_FEATURE_COLS)


class TestPhase42RemediationOutputSafety:
    def test_rejects_caller_root_override_escape_traversal_and_collisions(
        self, tmp_path, monkeypatch
    ) -> None:
        # Callers can no longer override allowed roots
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            bm.validate_and_check_output_paths(
                tmp_path / "t", tmp_path / "f", allowed_tables_root=tmp_path
            )
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            bm.run_phase4_2_benchmark(
                confirm_execute=True,
                out_tables_dir=tmp_path / "t",
                out_figures_dir=tmp_path / "f",
                allowed_tables_root=tmp_path,
                allowed_figures_root=tmp_path,
            )

        # Paths outside the fixed approved project roots are rejected
        with pytest.raises(ValueError, match="outside approved root"):
            bm.validate_and_check_output_paths(
                tmp_path / "escape_tables",
                bm.PHASE4_2_FIGURES_DIR,
            )
        with pytest.raises(ValueError, match="outside approved root"):
            bm.validate_and_check_output_paths(
                bm.PHASE4_2_TABLES_DIR,
                tmp_path / "escape_figs",
            )
        with pytest.raises(ValueError, match="outside approved root"):
            bm.run_phase4_2_benchmark(
                confirm_execute=True,
                out_tables_dir=tmp_path / "escape_tables",
                out_figures_dir=tmp_path / "escape_figs",
            )

        # Path traversal ('..') attempt against fixed roots is rejected
        with pytest.raises(ValueError, match="traversal"):
            bm.validate_and_check_output_paths(
                bm.PHASE4_2_TABLES_DIR / ".." / "phase4_2",
                bm.PHASE4_2_FIGURES_DIR,
            )

        # Simulate pre-existing collision strictly inside tmp_path via monkeypatch
        tables_root = tmp_path / "fixed_tables"
        figs_root = tmp_path / "fixed_figs"
        monkeypatch.setattr(bm, "PHASE4_2_TABLES_DIR", tables_root)
        monkeypatch.setattr(bm, "PHASE4_2_FIGURES_DIR", figs_root)

        t_dir = tables_root / "run1"
        f_dir = figs_root / "run1"
        t_dir.mkdir(parents=True)
        sentinel = t_dir / "keep_me.txt"
        sentinel.write_bytes(b"UNCHANGED_BYTES")
        with pytest.raises(FileExistsError, match="prevent overwriting"):
            bm.run_phase4_2_benchmark(
                confirm_execute=True,
                out_tables_dir=t_dir,
                out_figures_dir=f_dir,
            )
        assert sentinel.read_bytes() == b"UNCHANGED_BYTES"
        assert not f_dir.exists()

        # Exclusive writers reject pre-existing metrics, gzip predictions, manifest, and figure files
        for rel_name in (
            "fold_metrics.csv",
            "fold_predictions.csv.gz",
            "phase4_2_manifest.json",
            "cv_results_comparison_stratified.png",
        ):
            existing = t_dir / rel_name
            existing.write_bytes(b"ORIGINAL")
            if rel_name.endswith(".gz"):
                with pytest.raises(FileExistsError):
                    bm.write_predictions_gzip(pd.DataFrame({"a": [1]}), existing)
            elif rel_name.endswith(".json"):
                with pytest.raises(FileExistsError):
                    bm._write_text_exclusive("{}", existing)
            elif rel_name.endswith(".csv"):
                with pytest.raises(FileExistsError):
                    bm._write_csv_exclusive(pd.DataFrame({"a": [1]}), existing)
            elif rel_name.endswith(".png"):
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, _ = plt.subplots()
                try:
                    with pytest.raises(FileExistsError):
                        bm._save_figure_exclusive(fig, existing)
                finally:
                    plt.close(fig)
            assert existing.read_bytes() == b"ORIGINAL"


class TestPhase42StreamingMemoryRemediation:
    def test_streaming_gzip_writer_header_once_order_precision_and_exclusive(self, tmp_path) -> None:
        import gzip

        df = _synthetic_dev_df(n=40, seed=21)
        cfg = bm._make_config("B", "dummy", "none", False)
        f1 = bm.FoldSpec("syn_strat", 1, 1, tuple(range(20, 40)), tuple(range(0, 20)))
        f2 = bm.FoldSpec("syn_strat", 1, 2, tuple(range(0, 20)), tuple(range(20, 40)))
        _, p1, cm1 = bm.run_single_fold(cfg, f1, df)
        _, p2, cm2 = bm.run_single_fold(cfg, f2, df)

        gz_path = tmp_path / "streamed_preds.csv.gz"
        with bm.StreamingPredictionsGzipWriter(gz_path) as writer:
            writer.write_chunk(p1)
            writer.write_chunk(p2)
            assert writer.rows_written == 40

        # Header written strictly once
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln]
        expected_header = ",".join(p1.columns)
        assert lines[0] == expected_header
        assert sum(1 for ln in lines if ln == expected_header) == 1
        assert len(lines) == 41  # 1 header + 40 rows

        # Combined reloaded records match exact schema, row order, and values
        combined = pd.read_csv(gz_path)
        expected_combined = pd.concat([p1, p2], ignore_index=True)
        assert list(combined.columns) == list(expected_combined.columns)
        assert combined["row_id"].tolist() == expected_combined["row_id"].tolist()
        assert combined["y_true"].tolist() == expected_combined["y_true"].tolist()
        assert combined["y_pred"].tolist() == expected_combined["y_pred"].tolist()
        for cls in p4c.TARGET_CLASSES:
            assert np.allclose(
                combined[f"proba_{cls}"].to_numpy(),
                expected_combined[f"proba_{cls}"].to_numpy(),
                atol=1e-9,
            )

        # Bounded chunked probability reload check passes at atol=1e-7
        assert bm.validate_reloaded_probabilities_chunked(gz_path, atol=bm.PROBA_RELOAD_ATOL, chunksize=7) == 40

        # Schema mismatch rejected mid-stream
        gz_bad = tmp_path / "bad_schema.csv.gz"
        with pytest.raises(ValueError, match="schema mismatch"):
            with bm.StreamingPredictionsGzipWriter(gz_bad) as writer:
                writer.write_chunk(p1)
                writer.write_chunk(p2.drop(columns=["y_pred"]))

        # Exclusive creation prevents overwriting existing file
        orig_bytes = gz_path.read_bytes()
        with pytest.raises(FileExistsError):
            with bm.StreamingPredictionsGzipWriter(gz_path):
                pass
        assert gz_path.read_bytes() == orig_bytes

        # Per-config OOF slice matches full DataFrame OOF aggregation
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
        oof_full = bm.aggregate_stratified_repeat_oof(expected_combined, set(range(40)))
        oof_slim = bm.aggregate_stratified_repeat_oof(
            pd.concat([p1.loc[:, oof_cols], p2.loc[:, oof_cols]], ignore_index=True),
            set(range(40)),
        )
        pd.testing.assert_frame_equal(oof_full, oof_slim)

        # Temporal confusion-matrix aggregation matches summed non-overlapping counts
        cm_rows = bm.confusion_matrix_long_form(
            cfg.config_id,
            "time_series_split_5_gap48",
            cfg.feature_set,
            (cm1 + cm2).astype(np.float64),
            aggregation_note="sum_over_non_overlapping_folds",
        )
        cm_df = pd.DataFrame(cm_rows)
        assert len(cm_df) == 25
        assert cm_df["count"].sum() == 40.0

    def test_exec_strategy_streams_instead_of_retaining_pred_parts(self) -> None:
        import inspect

        src = inspect.getsource(bm.run_phase4_2_benchmark)
        assert "StreamingPredictionsGzipWriter" in src
        assert "pred_parts" not in src
        assert "gc.collect()" in src
