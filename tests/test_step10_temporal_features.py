"""Unit, integrity, leakage, and C5 verification tests for Step 10 & Step 11.2 C5."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src import phase4_c5_experiment as c5
from src import phase4_c5_official_5cfg as c5_off
from src import phase4_config as p4c
from src import temporal_features as tf


def _assert_no_test_index_literal(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    docstrings: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstrings.add(node.body[0].value)
    literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node not in docstrings
    ]
    assert not any("test_index" in s for s in literals), f"test_index leaked into {py_path}"


class TestStep10TemporalFeatures:
    def test_exact_cyclical_formulas_and_periodicity(self) -> None:
        df = pd.DataFrame(
            {
                config.ROW_ID_COL: [0, 1, 2, 3, 4, 5, 6],
                config.TIMESTAMP_COL: [
                    "2024-01-01 00:00:00",
                    "2024-01-01 00:30:00",
                    "2024-01-01 06:00:00",
                    "2024-01-01 12:00:00",
                    "2024-01-01 18:00:00",
                    "2024-01-01 23:30:00",
                    "2024-01-02 00:00:00",
                ],
            }
        )
        out = tf.build_temporal_features(df)
        assert list(out.columns) == ["row_id", "timestamp", "hour_sin", "hour_cos"]
        assert np.allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1.0, atol=1e-12)

        # Cardinal hours match exact unit-circle values
        assert np.isclose(out.loc[0, "hour_sin"], 0.0, atol=1e-12)
        assert np.isclose(out.loc[0, "hour_cos"], 1.0, atol=1e-12)
        assert np.isclose(out.loc[2, "hour_sin"], 1.0, atol=1e-12)
        assert np.isclose(out.loc[2, "hour_cos"], 0.0, atol=1e-12)
        assert np.isclose(out.loc[3, "hour_sin"], 0.0, atol=1e-12)
        assert np.isclose(out.loc[3, "hour_cos"], -1.0, atol=1e-12)
        assert np.isclose(out.loc[4, "hour_sin"], -1.0, atol=1e-12)
        assert np.isclose(out.loc[4, "hour_cos"], 0.0, atol=1e-12)

        # Half-hour continuity & 24h periodicity
        assert np.isclose(out.loc[1, "hour_sin"], np.sin(2 * np.pi * 0.5 / 24), atol=1e-12)
        assert np.isclose(out.loc[1, "hour_cos"], np.cos(2 * np.pi * 0.5 / 24), atol=1e-12)
        assert np.isclose(out.loc[0, "hour_sin"], out.loc[6, "hour_sin"], atol=1e-12)
        assert np.isclose(out.loc[0, "hour_cos"], out.loc[6, "hour_cos"], atol=1e-12)
        assert out.loc[5, "hour_sin"] < 0.0

    def test_zero_target_or_future_leakage_invariance(self) -> None:
        df1 = pd.DataFrame(
            {
                config.ROW_ID_COL: [10, 11],
                config.TIMESTAMP_COL: ["2024-03-01 09:30:00", "2024-03-01 10:00:00"],
                config.TARGET_COL: ["Optimal", "Dry_Stress"],
            }
        )
        df2 = pd.DataFrame(
            {
                config.ROW_ID_COL: [10, 11],
                config.TIMESTAMP_COL: ["2024-03-01 09:30:00", "2024-09-15 22:30:00"],
                config.TARGET_COL: ["Heat_Stress", "High_Humidity"],
            }
        )
        o1 = tf.build_temporal_features(df1)
        o2 = tf.build_temporal_features(df2)
        assert np.isclose(o1.loc[0, "hour_sin"], o2.loc[0, "hour_sin"], atol=1e-15)
        assert np.isclose(o1.loc[0, "hour_cos"], o2.loc[0, "hour_cos"], atol=1e-15)

    def test_rejects_duplicate_ids_and_bad_timestamps(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            tf.build_temporal_features(
                pd.DataFrame(
                    {
                        config.ROW_ID_COL: [0, 0],
                        config.TIMESTAMP_COL: ["2024-01-01 00:00:00", "2024-01-01 00:30:00"],
                    }
                )
            )
        with pytest.raises(ValueError):
            tf.build_temporal_features(
                pd.DataFrame(
                    {
                        config.ROW_ID_COL: [0],
                        config.TIMESTAMP_COL: ["not-a-timestamp"],
                    }
                )
            )

    def test_no_test_index_reference_in_step10_and_c5_sources(self) -> None:
        _assert_no_test_index_literal(config.PROJECT_ROOT / "src" / "temporal_features.py")
        _assert_no_test_index_literal(config.PROJECT_ROOT / "src" / "phase4_c5_experiment.py")
        _assert_no_test_index_literal(config.PROJECT_ROOT / "src" / "phase4_c5_official_5cfg.py")

    def test_generated_dev_only_temporal_features_and_manifest_integrity(self) -> None:
        assert tf.TEMPORAL_FEATURES_CSV.exists()
        assert tf.TEMPORAL_FEATURES_MANIFEST.exists()

        tdf = pd.read_csv(tf.TEMPORAL_FEATURES_CSV)
        assert tdf.shape == (11962, 4)
        assert list(tdf.columns) == ["row_id", "timestamp", "hour_sin", "hour_cos"]
        assert tdf["row_id"].nunique() == 11962
        assert tdf.isna().sum().sum() == 0
        assert (tdf["hour_sin"].between(-1.0, 1.0)).all()
        assert (tdf["hour_cos"].between(-1.0, 1.0)).all()
        assert np.allclose(tdf["hour_sin"] ** 2 + tdf["hour_cos"] ** 2, 1.0, atol=1e-11)

        # Verify exact development-row membership & zero gap/test row IDs (IDs only)
        dev_idx = pd.read_csv(
            config.PROCESSED_DIR / "dev_index.csv",
            usecols=[config.ROW_ID_COL, config.TIMESTAMP_COL],
        ).sort_values(config.ROW_ID_COL).reset_index(drop=True)
        gap_ids = set(pd.read_csv(config.PROCESSED_DIR / "gap_index.csv", usecols=[config.ROW_ID_COL])["row_id"])
        test_ids = set(pd.read_csv(config.PROCESSED_DIR / "test_index.csv", usecols=[config.ROW_ID_COL])["row_id"])
        tf_ids = set(tdf["row_id"].astype(int))
        assert tf_ids == set(dev_idx["row_id"].astype(int))
        assert tf_ids.isdisjoint(gap_ids)
        assert tf_ids.isdisjoint(test_ids)
        assert (tdf["row_id"].astype(int).tolist() == dev_idx["row_id"].astype(int).tolist())
        assert (tdf["timestamp"].astype(str).tolist() == dev_idx["timestamp"].astype(str).tolist())

        # Recompute formulas directly and verify exact numeric match
        ts = pd.to_datetime(tdf["timestamp"])
        hour_frac = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
        assert np.allclose(tdf["hour_sin"], np.sin(2.0 * np.pi * hour_frac / 24.0), atol=1e-11)
        assert np.allclose(tdf["hour_cos"], np.cos(2.0 * np.pi * hour_frac / 24.0), atol=1e-11)

        # Verify manifest fields, dev-only scope, & omitted lag rationale
        mf = json.loads(tf.TEMPORAL_FEATURES_MANIFEST.read_text(encoding="utf-8"))
        assert mf["scope"] == "development_only"
        assert mf["row_count"] == 11962
        assert mf["gap_rows_excluded"] == 48
        assert mf["test_rows_excluded"] == 2990
        assert mf["lookback_window_steps"] == 0
        assert mf["target_accessed"] is False
        assert mf["final_test_accessed"] is False
        assert mf["raw_dataset_sha256"] == config.RAW_EXPECTED_SHA256
        assert mf["omitted_lag_features"]["status"] == "SCIENTIFICALLY_JUSTIFIED_OMISSION"
        assert "lag_1" in mf["omitted_lag_features"]["omitted"]
        assert "lag_2" in mf["omitted_lag_features"]["omitted"]


class TestPhase4C5DiurnalComparison:
    def test_c5_feature_list_and_fold_safe_pipeline(self) -> None:
        assert len(c5.C5_ALL_COLS) == 21
        assert len(c5.C5_NUMERIC_COLS) == 19  # 17 Set B numeric + hour_sin + hour_cos
        assert len(c5.C5_CATEGORICAL_COLS) == 2
        assert set(c5.C5_ALL_COLS).isdisjoint(p4c.FORBIDDEN_FEATURE_COLS)
        assert set(p4c.TARGET_RULE_INPUT_COLS).isdisjoint(set(c5.C5_ALL_COLS))

        matrix = c5.build_c5_matrix()
        assert len(matrix) == 9
        rng = np.random.default_rng(11)
        data = {col: rng.normal(10.0, 2.0, size=30) for col in c5.C5_NUMERIC_COLS}
        data["crop_type"] = ["Wheat"] * 15 + ["Corn"] * 15
        data["growth_stage"] = ["Seedling"] * 30
        data["irrigation_status"] = ["On"] * 30
        df = pd.DataFrame(data)
        train_df, val_df = df.iloc[:20].copy(), df.iloc[20:].copy()
        val_df.loc[:, "hour_sin"] = 1000.0
        y_train = np.array(list(p4c.TARGET_CLASSES) * 4)

        pipe = c5.build_c5_pipeline(matrix[0])
        pipe.fit(train_df, y_train)
        scaler = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
        expected_mean = train_df[list(c5.C5_NUMERIC_COLS)].mean().to_numpy()
        assert np.allclose(scaler.mean_, expected_mean)
        feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
        assert "irrigation_status" not in feat_names

    def test_historical_315_fit_c5_outputs_preserved(self) -> None:
        tables = c5.PHASE4_C5_TABLES_DIR
        figs = c5.PHASE4_C5_FIGURES_DIR
        assert (tables / "c5_fold_metrics.csv").exists()
        assert (tables / "c5_compare_cv_results.csv").exists()
        assert (tables / "c5_delta_vs_setB_baseline.csv").exists()
        assert (tables / "c5_manifest.json").exists()
        assert (figs / "c5_setB_vs_diurnal_comparison.png").exists()

        fm = pd.read_csv(tables / "c5_fold_metrics.csv")
        assert len(fm) == 315
        cmp_df = pd.read_csv(tables / "c5_compare_cv_results.csv")
        assert len(cmp_df) == 18
        delta = pd.read_csv(tables / "c5_delta_vs_setB_baseline.csv")
        assert len(delta) == 18
        assert np.allclose(
            delta["delta_macro_f1"],
            delta["c5_macro_f1_mean"] - delta["base_macro_f1_mean"],
            atol=1e-12,
        )

        mf = json.loads((tables / "c5_manifest.json").read_text(encoding="utf-8"))
        assert mf["final_test_accessed"] is False
        assert mf["total_fits"] == 315
        assert mf["raw_dataset_sha256"] == config.RAW_EXPECTED_SHA256
        assert mf["n_c5_features"] == 21

    def test_official_5cfg_c5_outputs_exact_and_reconciled(self) -> None:
        tables = c5_off.TABLES_DIR
        figs = c5_off.FIGURES_DIR
        fold_5 = pd.read_csv(tables / "c5_official_5cfg_fold_metrics.csv")
        cmp_5 = pd.read_csv(tables / "c5_official_5cfg_compare.csv")
        delta_5 = pd.read_csv(tables / "c5_official_5cfg_delta.csv")
        mf = json.loads((tables / "c5_official_5cfg_manifest.json").read_text(encoding="utf-8"))
        assert (figs / "c5_official_5cfg_comparison.png").exists()

        expected_base_ids = {s["baseline_config_id"] for s in c5_off.OFFICIAL_5_SPECS}
        expected_c5_ids = {s["c5_config_id"] for s in c5_off.OFFICIAL_5_SPECS}

        assert len(fold_5) == 175
        assert set(fold_5["baseline_config_id"]) == expected_base_ids
        assert len(cmp_5) == 10
        assert set(cmp_5["config_id"]) == expected_c5_ids
        assert len(delta_5) == 10
        assert set(delta_5["baseline_config_id"]) == expected_base_ids

        # Exact 5 configs per strategy with verified class_weight policies
        for strat in ("repeated_stratified_10x3", "time_series_split_5_gap48"):
            sub = delta_5[delta_5["validation_strategy"] == strat]
            assert len(sub) == 5
            policies = dict(zip(sub["baseline_config_id"], sub["class_weight_policy"]))
            assert policies == {
                "lr__setB__standard__cw": "balanced",
                "knn__setB__standard__unw": "none",
                "dt__setB__none__cw": "balanced",
                "rf__setB__none__cw": "balanced_subsample",
                "hgb__setB__none__cw": "balanced",
            }

        # Reconcile every official delta row identically against historical 315-fit CSV
        hist_delta = pd.read_csv(tables / "c5_delta_vs_setB_baseline.csv")
        for _, r in delta_5.iterrows():
            h = hist_delta[
                (hist_delta["validation_strategy"] == r["validation_strategy"])
                & (hist_delta["baseline_config_id"] == r["baseline_config_id"])
            ]
            assert len(h) == 1
            assert np.isclose(r["c5_macro_f1_mean"], h.iloc[0]["c5_macro_f1_mean"], atol=1e-12)
            assert np.isclose(r["base_macro_f1_mean"], h.iloc[0]["base_macro_f1_mean"], atol=1e-12)
            assert np.isclose(r["delta_macro_f1"], h.iloc[0]["delta_macro_f1"], atol=1e-12)

        assert mf["refit_performed"] is False
        assert mf["final_test_accessed"] is False
        assert mf["historical_315_fit_outputs_preserved"] is True
        assert mf["n_official_configs"] == 5
        assert mf["total_fold_rows_extracted"] == 175
