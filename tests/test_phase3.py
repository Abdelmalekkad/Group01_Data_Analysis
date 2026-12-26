"""Automated verification tests for Phase 3 split logic, invariants, and decision gate."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from src import config
from src.phase3_build_splits import (
    Phase3DecisionConfig,
    UnresolvedPhase3DecisionError,
    run_phase3,
    verify_phase1_phase2_inputs,
)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase3DecisionGate:
    def test_refuses_to_generate_splits_when_decisions_unresolved(self, tmp_path) -> None:
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        with pytest.raises(UnresolvedPhase3DecisionError):
            run_phase3(Phase3DecisionConfig(), processed_dir=proc, tables_dir=tabs)
        assert not proc.exists()
        assert not tabs.exists()

    def test_refuses_gap_smaller_than_horizon(self) -> None:
        bad_cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="both",
            prediction_horizon_steps=72,
            spatial_stress_test_mode="none",
            gap_rows=48,
        )
        with pytest.raises(ValueError, match="prevent temporal boundary leakage"):
            bad_cfg.validate()

    def test_authorized_phase3_split_artifacts_exist_and_valid(self) -> None:
        assert _sha256(config.RAW_DATA_PATH) == config.RAW_EXPECTED_SHA256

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

        # Validate partition index integrity on authorized Phase 3 artifacts
        dev = pd.read_csv(config.PROCESSED_DIR / "dev_index.csv")
        gap = pd.read_csv(config.PROCESSED_DIR / "gap_index.csv")
        test = pd.read_csv(config.PROCESSED_DIR / "test_index.csv")
        assert (len(dev), len(gap), len(test)) == (11962, 48, 2990)
        dev_ids, gap_ids, test_ids = set(dev["row_id"]), set(gap["row_id"]), set(test["row_id"])
        assert dev_ids.isdisjoint(gap_ids)
        assert dev_ids.isdisjoint(test_ids)
        assert gap_ids.isdisjoint(test_ids)
        assert dev_ids | gap_ids | test_ids == set(range(15000))
        assert (
            pd.to_datetime(test["timestamp"]).min() - pd.to_datetime(dev["timestamp"]).max()
            == pd.Timedelta(hours=24, minutes=30)
        )

        # Validate JSON config identity & approved working parameters
        split_summary = json.loads((config.PROCESSED_DIR / "split_summary.json").read_text(encoding="utf-8"))
        strat_cfg = json.loads((config.PROCESSED_DIR / "stratified_cv_config.json").read_text(encoding="utf-8"))
        temp_cfg = json.loads((config.PROCESSED_DIR / "temporal_cv_config.json").read_text(encoding="utf-8"))
        sp_cfg = json.loads((config.PROCESSED_DIR / "spatial_cv_config.json").read_text(encoding="utf-8"))

        for obj in (split_summary, strat_cfg, temp_cfg, sp_cfg):
            assert obj["dataset_sha256"] == config.RAW_EXPECTED_SHA256
            assert obj["dataset_version"] == "1.0.0"

        assert split_summary["target_column"] == "environmental_condition"
        assert split_summary["split_rule"] == "ratio:0.80"
        assert split_summary["counts"] == {"total": 15000, "development": 11962, "gap": 48, "test": 2990}
        assert split_summary["prediction_horizon_steps"] == 0
        assert split_summary["lookback_window_steps"] == 0
        assert split_summary["gap_rows"] == 48

        assert (strat_cfg["n_splits"], strat_cfg["n_repeats"], strat_cfg["total_fold_evaluations"]) == (10, 3, 30)
        assert strat_cfg["random_seed"] == 42
        assert strat_cfg["development_rows"] == 11962

        assert (temp_cfg["n_splits"], temp_cfg["gap"], temp_cfg["development_rows"]) == (5, 48, 11962)
        assert sp_cfg["is_valid_spatial_cv"] is False
        assert sp_cfg["stress_test_mode"] == "none"
        assert sp_cfg["n_folds"] == 0

        t_summary = pd.read_csv(config.TABLES_DIR / "temporal_fold_summary.csv")
        assert len(t_summary) == 5
        assert (t_summary["gap_n"] == 48).all()
        assert t_summary["train_n"].is_monotonic_increasing


class TestPhase3SplitInvariantsIsolated:
    """Verify full Phase 3 mathematical invariants inside isolated tmp_path without touching repo data."""

    def test_full_phase3_invariants_with_explicit_config(self, tmp_path) -> None:
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="both",
            prediction_horizon_steps=0,
            spatial_stress_test_mode="sensor_and_zone",
            gap_rows=48,
        )
        run_phase3(cfg, processed_dir=proc, tables_dir=tabs)

        # 1. Step 5: Row identity, disjointness, union completeness, exact 24h gap
        dev = pd.read_csv(proc / "dev_index.csv")
        gap = pd.read_csv(proc / "gap_index.csv")
        test = pd.read_csv(proc / "test_index.csv")

        dev_ids = set(dev["row_id"])
        gap_ids = set(gap["row_id"])
        test_ids = set(test["row_id"])
        assert dev_ids.isdisjoint(gap_ids)
        assert dev_ids.isdisjoint(test_ids)
        assert gap_ids.isdisjoint(test_ids)
        assert dev_ids | gap_ids | test_ids == set(range(15000))
        assert len(gap) == 48

        dev_ts = pd.to_datetime(dev["timestamp"])
        gap_ts = pd.to_datetime(gap["timestamp"])
        test_ts = pd.to_datetime(test["timestamp"])
        assert dev_ts.max() < gap_ts.min() <= gap_ts.max() < test_ts.min()
        assert test_ts.min() - dev_ts.max() == pd.Timedelta(hours=24, minutes=30)

        # 2. Step 6: Both 10x3 and 5-fold kept strictly separate, dev-only, disjoint, once per repeat
        s10 = pd.read_csv(proc / "splits_stratified.csv")
        s5 = pd.read_csv(proc / "splits_stratified_5f.csv")
        assert set(s10["row_id"]).issubset(dev_ids)
        assert set(s5["row_id"]).issubset(dev_ids)
        assert s10["repeat_id"].nunique() == 3 and s10["fold_id"].nunique() == 10
        assert s5["repeat_id"].nunique() == 1 and s5["fold_id"].nunique() == 5

        for rep, rep_df in s10.groupby("repeat_id"):
            val_rows = rep_df[rep_df["split"] == "validation"]["row_id"]
            assert len(val_rows) == len(dev_ids)
            assert set(val_rows) == dev_ids
            for _, fdf in rep_df.groupby("fold_id"):
                tr = set(fdf.loc[fdf["split"] == "train", "row_id"])
                va = set(fdf.loc[fdf["split"] == "validation", "row_id"])
                assert tr.isdisjoint(va)
                assert tr | va == dev_ids

        sc = pd.read_csv(tabs / "stratified_class_counts.csv")
        assert len(sc) == 3 * 10 * 2 * 5

        # 3. Step 7: TimeSeriesSplit chronological order, exact 48 gap exclusion, all 5 classes
        tp = pd.read_csv(proc / "splits_temporal.csv")
        assert set(tp["row_id"]).issubset(dev_ids)
        assert tp["fold_id"].nunique() == 5
        prev_tr_n = 0
        for fold_id, fdf in tp.groupby("fold_id"):
            tr = fdf[fdf["split"] == "train"]
            gp = fdf[fdf["split"] == "gap"]
            va = fdf[fdf["split"] == "validation"]
            assert len(gp) == 48
            assert len(tr) > prev_tr_n
            prev_tr_n = len(tr)
            assert set(tr["row_id"]).isdisjoint(set(gp["row_id"]))
            assert set(tr["row_id"]).isdisjoint(set(va["row_id"]))
            assert set(gp["row_id"]).isdisjoint(set(va["row_id"]))
            tr_t = pd.to_datetime(tr["timestamp"])
            gp_t = pd.to_datetime(gp["timestamp"])
            va_t = pd.to_datetime(va["timestamp"])
            assert tr_t.max() < gp_t.min() <= gp_t.max() < va_t.min()
            assert va_t.min() - tr_t.max() == pd.Timedelta(hours=24, minutes=30)

        tc = pd.read_csv(tabs / "temporal_class_counts.csv")
        assert (tc[tc["split"].isin(["train", "validation"])]["count"] > 0).all()

        # 4. Step 8: Geographical spatial rejection & stress-test group isolation
        sp_cfg = json.loads((proc / "spatial_cv_config.json").read_text(encoding="utf-8"))
        assert sp_cfg["is_valid_spatial_cv"] is False

        for suffix in ("sensor", "zone"):
            gjson = json.loads((proc / f"splits_id_isolation_{suffix}.json").read_text(encoding="utf-8"))
            assert len(gjson["folds"]) == 5
            for fold in gjson["folds"]:
                assert fold["is_valid_spatial_cv"] is False
                assert set(fold["train_group_ids"]).isdisjoint(set(fold["validation_group_ids"]))
                assert set(fold["train_row_ids"]).isdisjoint(set(fold["validation_row_ids"]))
                assert set(fold["train_row_ids"]) | set(fold["validation_row_ids"]) == dev_ids

    def test_ratio_080_arithmetic_and_working_baseline_outputs(self, tmp_path) -> None:
        """Working baseline: ratio:0.80, 10x3 primary only, h=0, gap=48, lookback=0, spatial=none."""
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="10x3",
            prediction_horizon_steps=0,
            spatial_stress_test_mode="none",
            gap_rows=48,
            lookback_window_steps=0,
            random_seed=42,
        )
        run_phase3(cfg, processed_dir=proc, tables_dir=tabs)

        # Partition arithmetic: round((15000 - 48) * 0.80) = 11,962 / 48 / 2,990
        dev = pd.read_csv(proc / "dev_index.csv")
        gap = pd.read_csv(proc / "gap_index.csv")
        test = pd.read_csv(proc / "test_index.csv")
        assert len(dev) == 11962
        assert len(gap) == 48
        assert len(test) == 2990
        assert dev["timestamp"].min() == "2024-01-01 00:00:00"
        assert dev["timestamp"].max() == "2024-09-06 04:30:00"
        assert gap["timestamp"].min() == "2024-09-06 05:00:00"
        assert gap["timestamp"].max() == "2024-09-07 04:30:00"
        assert test["timestamp"].min() == "2024-09-07 05:00:00"
        assert test["timestamp"].max() == "2024-11-08 11:30:00"

        # split_summary.json schema & required fields
        split_summary = json.loads((proc / "split_summary.json").read_text(encoding="utf-8"))
        for key in (
            "generated_utc",
            "dataset_sha256",
            "dataset_version",
            "target_column",
            "split_rule",
            "prediction_horizon_steps",
            "lookback_window_steps",
            "min_required_gap_rows",
            "gap_rows",
            "gap_hours_verified_global_30min",
            "counts",
            "date_boundaries",
            "suitability_assessment",
        ):
            assert key in split_summary
        assert split_summary["dataset_sha256"] == config.RAW_EXPECTED_SHA256
        assert split_summary["target_column"] == "environmental_condition"
        assert split_summary["split_rule"] == "ratio:0.80"
        assert split_summary["prediction_horizon_steps"] == 0
        assert split_summary["lookback_window_steps"] == 0
        assert split_summary["min_required_gap_rows"] == 48
        assert split_summary["counts"] == {
            "total": 15000,
            "development": 11962,
            "gap": 48,
            "test": 2990,
        }

        # 10x3-only mode: canonical files created, NO 5f files created
        assert (proc / "splits_stratified.csv").exists()
        assert (proc / "splits_stratified.json").exists()
        assert not (proc / "splits_stratified_5f.csv").exists()
        assert not (proc / "splits_stratified_5f.json").exists()
        assert not (tabs / "stratified_5f_class_counts.csv").exists()
        assert not (proc / "stratified_5f_cv_config.json").exists()

        strat_cfg = json.loads((proc / "stratified_cv_config.json").read_text(encoding="utf-8"))
        assert strat_cfg["n_splits"] == 10
        assert strat_cfg["n_repeats"] == 3
        assert strat_cfg["total_fold_evaluations"] == 30
        assert strat_cfg["random_seed"] == 42
        assert strat_cfg["target_column"] == "environmental_condition"
        assert strat_cfg["development_rows"] == 11962
        assert strat_cfg["dataset_sha256"] == config.RAW_EXPECTED_SHA256

        # Target class count consistency against data_clean.csv (dev only)
        clean_df = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")
        dev_target_vc = (
            dev[["row_id"]]
            .merge(clean_df[["row_id", "environmental_condition"]], on="row_id", how="inner")
            ["environmental_condition"]
            .value_counts()
            .to_dict()
        )
        sc = pd.read_csv(tabs / "stratified_class_counts.csv")
        for (_, _), grp in sc.groupby(["repeat_id", "fold_id"]):
            totals = grp.groupby("class")["count"].sum().to_dict()
            assert totals == dev_target_vc

        # temporal_cv_config.json & temporal_fold_summary.csv schema checks
        temp_cfg = json.loads((proc / "temporal_cv_config.json").read_text(encoding="utf-8"))
        for key in (
            "n_splits",
            "gap",
            "prediction_horizon_steps",
            "lookback_window_steps",
            "min_required_gap_rows",
            "timestamp_column",
            "ordering_rule",
            "target_column",
            "dataset_sha256",
            "dataset_version",
            "development_rows",
        ):
            assert key in temp_cfg
        assert temp_cfg["n_splits"] == 5
        assert temp_cfg["gap"] == 48
        assert temp_cfg["lookback_window_steps"] == 0
        assert temp_cfg["development_rows"] == 11962

        t_summary = pd.read_csv(tabs / "temporal_fold_summary.csv")
        expected_cols = [
            "fold_id",
            "train_n",
            "gap_n",
            "validation_n",
            "train_start",
            "train_end",
            "gap_start",
            "gap_end",
            "validation_start",
            "validation_end",
        ]
        assert list(t_summary.columns) == expected_cols
        assert len(t_summary) == 5
        assert (t_summary["gap_n"] == 48).all()
        assert t_summary["train_n"].is_monotonic_increasing
        assert (t_summary["train_n"] + t_summary["gap_n"] + t_summary["validation_n"] <= 11962).all()
        for _, row in t_summary.iterrows():
            assert pd.to_datetime(row["train_end"]) < pd.to_datetime(row["gap_start"])
            assert pd.to_datetime(row["gap_end"]) < pd.to_datetime(row["validation_start"])
            assert (
                pd.to_datetime(row["validation_start"]) - pd.to_datetime(row["train_end"])
                == pd.Timedelta(hours=24, minutes=30)
            )

        # spatial mode "none": dynamic counts verified, NO id-isolation files generated
        sp_cfg = json.loads((proc / "spatial_cv_config.json").read_text(encoding="utf-8"))
        assert sp_cfg["is_valid_spatial_cv"] is False
        assert sp_cfg["stress_test_mode"] == "none"
        assert sp_cfg["n_folds"] == 0
        assert sp_cfg["n_sensors"] == 30
        assert sp_cfg["n_zones"] == 5
        assert sp_cfg["n_sensors_fixed_coords"] == 0
        assert sp_cfg["n_sensors_in_all_zones"] == 30
        assert "0/30 sensors have fixed coordinates" in sp_cfg["decision"]
        assert "30/30 appear across all 5 overlapping field zones" in sp_cfg["decision"]
        assert not (proc / "splits_id_isolation_sensor.csv").exists()
        assert not (proc / "splits_id_isolation_zone.csv").exists()

    def test_cutoff_rule_and_5fold_and_sensor_only_modes(self, tmp_path) -> None:
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        cfg = Phase3DecisionConfig(
            dev_test_rule="cutoff:2024-09-05 23:30:00",
            stratified_mode="5fold",
            prediction_horizon_steps=0,
            spatial_stress_test_mode="sensor_only",
            gap_rows=48,
            random_seed=42,
        )
        run_phase3(cfg, processed_dir=proc, tables_dir=tabs)

        # Exact cutoff partition: 11,952 / 48 / 3,000
        dev = pd.read_csv(proc / "dev_index.csv")
        gap = pd.read_csv(proc / "gap_index.csv")
        test = pd.read_csv(proc / "test_index.csv")
        assert len(dev) == 11952
        assert len(gap) == 48
        assert len(test) == 3000
        assert dev["timestamp"].max() == "2024-09-05 23:30:00"
        assert gap["timestamp"].min() == "2024-09-06 00:00:00"
        assert gap["timestamp"].max() == "2024-09-06 23:30:00"
        assert test["timestamp"].min() == "2024-09-07 00:00:00"
        dev_ids = set(dev["row_id"])
        assert dev_ids.isdisjoint(set(gap["row_id"]))
        assert dev_ids.isdisjoint(set(test["row_id"]))
        assert set(gap["row_id"]).isdisjoint(set(test["row_id"]))
        assert dev_ids | set(gap["row_id"]) | set(test["row_id"]) == set(range(15000))

        # 5fold mode: canonical files hold 5x1; no separate 5f files
        s5 = pd.read_csv(proc / "splits_stratified.csv")
        assert s5["repeat_id"].nunique() == 1
        assert s5["fold_id"].nunique() == 5
        assert set(s5["row_id"]).issubset(dev_ids)
        val_rows = s5[s5["split"] == "validation"]["row_id"]
        assert len(val_rows) == len(dev_ids) and set(val_rows) == dev_ids
        assert not (proc / "splits_stratified_5f.csv").exists()

        strat_cfg = json.loads((proc / "stratified_cv_config.json").read_text(encoding="utf-8"))
        assert strat_cfg["n_splits"] == 5
        assert strat_cfg["n_repeats"] == 1
        assert strat_cfg["total_fold_evaluations"] == 5

        # sensor_only stress test: sensor file written, zone file NOT written
        assert (proc / "splits_id_isolation_sensor.csv").exists()
        assert (proc / "splits_id_isolation_sensor.json").exists()
        assert not (proc / "splits_id_isolation_zone.csv").exists()
        assert not (proc / "splits_id_isolation_zone.json").exists()
        gjson = json.loads((proc / "splits_id_isolation_sensor.json").read_text(encoding="utf-8"))
        assert len(gjson["folds"]) == 5
        for fold in gjson["folds"]:
            assert fold["is_valid_spatial_cv"] is False
            assert fold["grouping_column"] == "sensor_node_id"
            assert set(fold["train_group_ids"]).isdisjoint(set(fold["validation_group_ids"]))
            assert set(fold["train_row_ids"]) | set(fold["validation_row_ids"]) == dev_ids

    def test_reproducibility_with_same_seed(self, tmp_path) -> None:
        cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="10x3",
            prediction_horizon_steps=0,
            spatial_stress_test_mode="none",
            gap_rows=48,
            random_seed=42,
        )
        run_a_proc, run_a_tabs = tmp_path / "a_proc", tmp_path / "a_tabs"
        run_b_proc, run_b_tabs = tmp_path / "b_proc", tmp_path / "b_tabs"
        run_phase3(cfg, processed_dir=run_a_proc, tables_dir=run_a_tabs)
        run_phase3(cfg, processed_dir=run_b_proc, tables_dir=run_b_tabs)

        for fname in (
            "dev_index.csv",
            "gap_index.csv",
            "test_index.csv",
            "splits_stratified.csv",
            "splits_stratified.json",
            "splits_temporal.csv",
            "splits_temporal.json",
            "stratified_cv_config.json",
            "temporal_cv_config.json",
            "spatial_cv_config.json",
        ):
            assert (run_a_proc / fname).read_text(encoding="utf-8") == (
                run_b_proc / fname
            ).read_text(encoding="utf-8"), f"Non-deterministic output in {fname}"

    def test_both_mode_keeps_10x3_and_5fold_strictly_separate(self, tmp_path) -> None:
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="both",
            prediction_horizon_steps=0,
            spatial_stress_test_mode="none",
            gap_rows=48,
        )
        run_phase3(cfg, processed_dir=proc, tables_dir=tabs)

        c10 = json.loads((proc / "stratified_cv_config.json").read_text(encoding="utf-8"))
        c5 = json.loads((proc / "stratified_5f_cv_config.json").read_text(encoding="utf-8"))
        assert (c10["n_splits"], c10["n_repeats"], c10["total_fold_evaluations"]) == (10, 3, 30)
        assert (c5["n_splits"], c5["n_repeats"], c5["total_fold_evaluations"]) == (5, 1, 5)
        assert (proc / "splits_stratified.csv").exists()
        assert (proc / "splits_stratified_5f.csv").exists()
        assert (tabs / "stratified_class_counts.csv").exists()
        assert (tabs / "stratified_5f_class_counts.csv").exists()

    def test_optional_lookback_window_gap_guard(self, tmp_path) -> None:
        # Negative lookback rejected
        with pytest.raises(ValueError, match="lookback_window_steps must be >= 0"):
            Phase3DecisionConfig(
                dev_test_rule="ratio:0.80",
                stratified_mode="10x3",
                prediction_horizon_steps=0,
                spatial_stress_test_mode="none",
                gap_rows=48,
                lookback_window_steps=-1,
            ).validate()

        # h=0 + lookback=60 requires gap >= 60
        with pytest.raises(ValueError, match=r"max\(48, prediction_horizon_steps=0 \+ lookback_window_steps=60\) = 60"):
            Phase3DecisionConfig(
                dev_test_rule="ratio:0.80",
                stratified_mode="10x3",
                prediction_horizon_steps=0,
                spatial_stress_test_mode="none",
                gap_rows=48,
                lookback_window_steps=60,
            ).validate()

        # h=24 + lookback=30 requires gap >= 54
        with pytest.raises(ValueError, match="= 54"):
            Phase3DecisionConfig(
                dev_test_rule="ratio:0.80",
                stratified_mode="10x3",
                prediction_horizon_steps=24,
                spatial_stress_test_mode="none",
                gap_rows=48,
                lookback_window_steps=30,
            ).validate()

        # Exact boundary h=24 + lookback=30 with gap=54 succeeds and records config
        proc = tmp_path / "processed"
        tabs = tmp_path / "tables"
        valid_cfg = Phase3DecisionConfig(
            dev_test_rule="ratio:0.80",
            stratified_mode="10x3",
            prediction_horizon_steps=24,
            spatial_stress_test_mode="none",
            gap_rows=54,
            lookback_window_steps=30,
        )
        run_phase3(valid_cfg, processed_dir=proc, tables_dir=tabs)
        sp_sum = json.loads((proc / "split_summary.json").read_text(encoding="utf-8"))
        t_cfg = json.loads((proc / "temporal_cv_config.json").read_text(encoding="utf-8"))
        assert sp_sum["lookback_window_steps"] == 30
        assert sp_sum["min_required_gap_rows"] == 54
        assert sp_sum["gap_rows"] == 54
        assert t_cfg["lookback_window_steps"] == 30
        assert t_cfg["min_required_gap_rows"] == 54
        assert t_cfg["gap"] == 54

    def test_verify_inputs_rejects_irrigation_leakage_and_wrong_target(self, tmp_path) -> None:
        clean_df = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")
        meta_df = pd.read_csv(config.PROCESSED_DIR / "data_metadata.csv")
        meta_path = tmp_path / "meta.csv"
        meta_df.to_csv(meta_path, index=False)

        # Real data_clean.csv must contain zero excluded direct irrigation leakage columns
        for col in config.EXCLUDED_LEAKAGE_COLS:
            assert col not in clean_df.columns
            assert col not in meta_df.columns

        # Injecting direct irrigation leakage into clean copy must raise ValueError
        leak_clean = tmp_path / "clean_leak.csv"
        clean_df.assign(irrigation_status="Off").to_csv(leak_clean, index=False)
        with pytest.raises(ValueError, match="Excluded leakage column irrigation_status"):
            verify_phase1_phase2_inputs(clean_path=leak_clean, meta_path=meta_path)

        # Injecting PM2.5 target column must raise ValueError
        pm_clean = tmp_path / "clean_pm25.csv"
        clean_df.assign(**{"PM2.5": 0.0}).to_csv(pm_clean, index=False)
        with pytest.raises(ValueError, match="Target verification failed"):
            verify_phase1_phase2_inputs(clean_path=pm_clean, meta_path=meta_path)
