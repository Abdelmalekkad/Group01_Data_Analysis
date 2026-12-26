"""Automated verification tests for Phase 1 deliverables and safeguards."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import config


def _sha256(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestRawDatasetIntegrity:
    def test_raw_file_unchanged(self) -> None:
        assert config.RAW_DATA_PATH.exists()
        assert config.RAW_DATA_PATH.stat().st_size == config.RAW_EXPECTED_BYTES
        assert _sha256(config.RAW_DATA_PATH) == config.RAW_EXPECTED_SHA256

    def test_raw_dimensions(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        assert raw.shape == (config.RAW_EXPECTED_ROWS, config.RAW_EXPECTED_COLS)
        assert int(raw.isna().sum().sum()) == 0
        assert int(raw.duplicated().sum()) == 0


class TestPhase1ProcessedOutputs:
    def test_required_files_exist_and_nonempty(self) -> None:
        required = [
            config.PROCESSED_DIR / "data_clean.csv",
            config.PROCESSED_DIR / "data_metadata.csv",
            config.PROCESSED_DIR / "excluded_irrigation_leakage_audit.csv",
            config.PROCESSED_DIR / "dataset_manifest.json",
            config.TABLES_DIR / "cleaning_decisions.csv",
            config.TABLES_DIR / "Exploratory_Data.csv",
            config.TABLES_DIR / "class_distribution.csv",
            config.TABLES_DIR / "data_quality_report.csv",
            config.TABLES_DIR / "target_rule_boundary_exceptions.csv",
            config.TABLES_DIR / "leakage_diagnostics.csv",
            config.TABLES_DIR / "correlation_matrix_pearson.csv",
            config.TABLES_DIR / "sensor_spatial_summary_p1.csv",
            config.FIGURES_DIR / "eda_target_distribution.png",
            config.FIGURES_DIR / "eda_numeric_histograms.png",
            config.FIGURES_DIR / "eda_numeric_boxplots.png",
            config.FIGURES_DIR / "eda_correlation_heatmap.png",
            config.FIGURES_DIR / "eda_categorical_distributions.png",
            config.FIGURES_DIR / "eda_leakage_diagnostic.png",
        ]
        for path in required:
            assert path.exists(), f"Missing deliverable: {path}"
            assert path.stat().st_size > 0, f"Empty deliverable: {path}"

    def test_data_clean_schema_and_safeguards(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        clean = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")

        assert len(clean) == config.RAW_EXPECTED_ROWS
        assert clean[config.ROW_ID_COL].is_unique
        assert list(clean[config.ROW_ID_COL]) == list(range(config.RAW_EXPECTED_ROWS))
        assert int(clean.isna().sum().sum()) == 0
        assert config.TIMESTAMP_COL in clean.columns
        assert config.TARGET_COL in clean.columns

        # Excluded direct actuation leakage columns MUST NOT be in data_clean.csv
        for col in config.EXCLUDED_LEAKAGE_COLS:
            assert col not in clean.columns, f"Leakage col {col} leaked into data_clean.csv!"

        # Audit/spatial metadata columns separated into data_metadata.csv
        for col in config.METADATA_COLS:
            assert col not in clean.columns, f"Metadata col {col} should be in data_metadata.csv"

        # Raw environmental predictors involved in target rule MUST be retained unmodified
        for col in config.TARGET_RULE_COLS:
            assert col in clean.columns, f"Raw rule col {col} must be retained in data_clean.csv"
            pd.testing.assert_series_equal(clean[col], raw[col], check_names=True)

        # Target and timestamp unchanged from raw
        pd.testing.assert_series_equal(clean[config.TARGET_COL], raw[config.TARGET_COL])
        pd.testing.assert_series_equal(clean[config.TIMESTAMP_COL], raw[config.TIMESTAMP_COL])

        # Expected exact column count: row_id + timestamp + 22 raw predictors + target = 25
        assert clean.shape[1] == 25

    def test_data_metadata_alignment(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        meta = pd.read_csv(config.PROCESSED_DIR / "data_metadata.csv")
        assert len(meta) == config.RAW_EXPECTED_ROWS
        expected_cols = [config.ROW_ID_COL, config.TIMESTAMP_COL] + config.METADATA_COLS
        assert list(meta.columns) == expected_cols
        assert list(meta[config.ROW_ID_COL]) == list(range(config.RAW_EXPECTED_ROWS))
        for col in config.METADATA_COLS:
            pd.testing.assert_series_equal(meta[col], raw[col])

    def test_excluded_irrigation_audit_file(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        audit = pd.read_csv(config.PROCESSED_DIR / "excluded_irrigation_leakage_audit.csv")
        assert len(audit) == config.RAW_EXPECTED_ROWS
        assert list(audit[config.ROW_ID_COL]) == list(range(config.RAW_EXPECTED_ROWS))
        for col in config.EXCLUDED_LEAKAGE_COLS:
            assert col in audit.columns
            pd.testing.assert_series_equal(audit[col], raw[col])
        assert audit["dry_stress_exact_match"].all()
        assert audit["exclusion_reason"].str.len().gt(20).all()


class TestPhase1TablesAndManifest:
    def test_class_distribution_consistency(self) -> None:
        cd = pd.read_csv(config.TABLES_DIR / "class_distribution.csv")
        assert len(cd) == 5
        assert int(cd["count"].sum()) == config.RAW_EXPECTED_ROWS
        assert cd["percentage"].sum() == pytest.approx(100.0, abs=0.01)
        assert cd["proportion"].sum() == pytest.approx(1.0, abs=1e-4)

    def test_exploratory_data_covers_all_numeric_cols(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        num_cols = list(raw.select_dtypes(include="number").columns)
        ed = pd.read_csv(config.TABLES_DIR / "Exploratory_Data.csv").set_index("column_name")
        assert len(ed) == len(num_cols) == 24
        assert set(ed.index) == set(num_cols)
        assert (ed["count"] == config.RAW_EXPECTED_ROWS).all()
        assert (ed["n_missing"] == 0).all()

        # Value-level verification against independent raw recomputation (M5)
        for col in num_cols:
            s = raw[col]
            assert ed.loc[col, "mean"] == pytest.approx(float(s.mean()), abs=1e-5)
            assert ed.loc[col, "std"] == pytest.approx(float(s.std(ddof=1)), abs=1e-5)
            assert ed.loc[col, "min"] == pytest.approx(float(s.min()), abs=1e-5)
            assert ed.loc[col, "median"] == pytest.approx(float(s.median()), abs=1e-5)
            assert ed.loc[col, "max"] == pytest.approx(float(s.max()), abs=1e-5)
            assert ed.loc[col, "skewness"] == pytest.approx(float(s.skew()), abs=1e-5)

    def test_correlation_matrix_exact_values(self) -> None:
        raw = pd.read_csv(config.RAW_DATA_PATH)
        num_cols = list(raw.select_dtypes(include="number").columns)
        corr_file = pd.read_csv(config.TABLES_DIR / "correlation_matrix_pearson.csv", index_col=0)
        corr_true = raw[num_cols].corr(method="pearson")
        assert corr_file.shape == (24, 24)
        assert np.allclose(np.diag(corr_file.to_numpy()), 1.0, atol=1e-6)
        assert np.allclose(corr_file.to_numpy(), corr_file.to_numpy().T, atol=1e-6)
        assert np.nanmax(np.abs(corr_file.to_numpy() - corr_true.to_numpy())) < 1e-5

    def test_data_quality_report_consistency(self) -> None:
        dq = pd.read_csv(config.TABLES_DIR / "data_quality_report.csv")
        assert len(dq) == config.RAW_EXPECTED_COLS
        assert (dq["row_count"] == config.RAW_EXPECTED_ROWS).all()
        assert int(dq["missing_count"].sum()) == 0
        assert int(dq["sentinel_missing_count"].sum()) == 0
        assert int(dq["whitespace_issue_count"].sum()) == 0
        assert int(dq["exact_duplicate_rows_global"].iloc[0]) == 0
        assert int(dq["duplicate_timestamps_global"].iloc[0]) == 0
        assert int(dq["invalid_value_count"].sum()) == 0

    def test_boundary_exceptions_documented(self) -> None:
        exc = pd.read_csv(config.TABLES_DIR / "target_rule_boundary_exceptions.csv")
        assert len(exc) == 15
        assert int(exc["mismatch_under_strict"].sum()) == 6
        assert int(exc["mismatch_under_mixed"].sum()) == 9
        assert (exc["matched_threshold_boundary"] != "NON_BOUNDARY").all()
        assert exc["row_id"].is_unique

    def test_leakage_diagnostics_flags(self) -> None:
        ld = pd.read_csv(config.TABLES_DIR / "leakage_diagnostics.csv")
        # 32 raw cols - timestamp - target = 30
        assert len(ld) == 30
        assert not (ld["p_value"].astype(str) == "0.000e+00").any()
        crit = set(ld.loc[ld["leakage_risk_flag"] == "CRITICAL_DIRECT_ACTUATION_LEAKAGE", "column_name"])
        assert crit == set(config.EXCLUDED_LEAKAGE_COLS)
        rule_vars = set(
            ld.loc[ld["leakage_risk_flag"] == "HIGH_DETERMINISTIC_TARGET_RULE_INPUT", "column_name"]
        )
        assert rule_vars == set(config.TARGET_RULE_COLS)

    def test_cleaning_decisions_schema(self) -> None:
        cd = pd.read_csv(config.TABLES_DIR / "cleaning_decisions.csv")
        required_cols = {
            "decision_id",
            "column_or_scope",
            "rule_name",
            "action",
            "reason",
            "evidence",
            "rule_type",
            "rows_affected",
        }
        assert required_cols.issubset(set(cd.columns))
        assert (cd["rule_type"] == "fixed").all()
        assert len(cd) >= 8

    def test_cleaning_decisions_predictor_count_and_et_anomaly(self) -> None:
        cd = pd.read_csv(config.TABLES_DIR / "cleaning_decisions.csv").set_index("decision_id")
        clean = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")
        expected_predictors = clean.shape[1] - 3
        assert expected_predictors == 22
        assert "all 22 raw predictors" in cd.loc["CD-10", "action"]
        assert "19 raw predictors" not in cd.loc["CD-10", "action"]
        assert "unresolved" in cd.loc["CD-06", "evidence"].lower()
        assert "daily-rate et0" not in cd.loc["CD-06", "evidence"].lower()

        dq = pd.read_csv(config.TABLES_DIR / "data_quality_report.csv").set_index("column_name")
        et_notes = str(dq.loc["evapotranspiration_mm", "notes"])
        assert "unresolved_unit_plausibility_anomaly" in et_notes
        assert "consistent with daily-rate et0" not in et_notes.lower()

    def test_manifest_completeness_and_integrity(self) -> None:
        with (config.PROCESSED_DIR / "dataset_manifest.json").open("r", encoding="utf-8") as fh:
            m = json.load(fh)
        assert m["source_dataset"]["sha256"] == config.RAW_EXPECTED_SHA256
        assert m["outputs"]["data_clean_csv"]["contains_learned_transforms"] is False
        assert m["timestamp_audit"]["global_axis_regular_30min"] is True
        assert m["timestamp_audit"]["missing_global_30min_slots"] == 0
        assert m["timestamp_audit"]["within_sensor_exact_30min_pct"] < 5.0
        assert m["target_rule_and_leakage_audit"]["cascade_exceptions_count"] == 9
        assert m["target_rule_and_leakage_audit"]["strict_exceptions_count"] == 6
        assert m["target_rule_and_leakage_audit"]["total_unique_boundary_exception_rows"] == 15
        assert m["target_rule_and_leakage_audit"]["all_exceptions_on_2dec_rounding_boundary"] is True
        assert len(m["missing_reference_documents"]) >= 3
        assert len(m["unresolved_assignment_ambiguities"]) >= 5

    def test_no_phase2_or_split_or_model_artifacts_created(self) -> None:
        # Phase 3 splits were subsequently authorized; verify exact expected processed files
        authorized_phase3 = [
            config.PROCESSED_DIR / "dev_index.csv",
            config.PROCESSED_DIR / "gap_index.csv",
            config.PROCESSED_DIR / "test_index.csv",
            config.PROCESSED_DIR / "split_summary.json",
            config.PROCESSED_DIR / "splits_stratified.csv",
            config.PROCESSED_DIR / "splits_stratified.json",
            config.PROCESSED_DIR / "stratified_cv_config.json",
            config.PROCESSED_DIR / "splits_temporal.csv",
            config.PROCESSED_DIR / "splits_temporal.json",
            config.PROCESSED_DIR / "temporal_cv_config.json",
            config.PROCESSED_DIR / "spatial_cv_config.json",
            config.TABLES_DIR / "stratified_class_counts.csv",
            config.TABLES_DIR / "temporal_class_counts.csv",
            config.TABLES_DIR / "temporal_fold_summary.csv",
        ]
        for path in authorized_phase3:
            assert path.exists(), f"Missing authorized Phase 3 artifact: {path}"
            assert path.stat().st_size > 0, f"Empty authorized Phase 3 artifact: {path}"

        # Step 10 temporal features (hour_sin, hour_cos) were subsequently authorized
        authorized_step10 = [
            config.PROCESSED_DIR / "temporal_features.csv",
            config.PROCESSED_DIR / "temporal_feature_manifest.json",
        ]
        for path in authorized_step10:
            assert path.exists(), f"Missing authorized Step 10 artifact: {path}"
            assert path.stat().st_size > 0, f"Empty authorized Step 10 artifact: {path}"

        # Unauthorized Phase 3 variants and flat Phase 4 / model artifacts must still be absent
        forbidden = [
            config.PROCESSED_DIR / "splits_spatial.csv",
            config.PROCESSED_DIR / "splits_spatial.json",
            config.PROCESSED_DIR / "splits_stratified_5f.csv",
            config.PROCESSED_DIR / "splits_stratified_5f.json",
            config.PROCESSED_DIR / "splits_id_isolation_sensor.csv",
            config.PROCESSED_DIR / "splits_id_isolation_zone.csv",
            config.TABLES_DIR / "fold_metrics.csv",
            config.TABLES_DIR / "fold_predictions.csv",
            config.TABLES_DIR / "compare_cv_results.csv",
            config.FIGURES_DIR / "confusion_matrix.png",
            config.FIGURES_DIR / "cv_results_comparison.png",
        ]
        for path in forbidden:
            assert not path.exists(), f"Unauthorized artifact found: {path}"
