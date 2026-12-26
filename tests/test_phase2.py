"""Automated verification tests for Phase 2 deliverables and safeguards."""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from src import config
from src.phase2_temporal_spatial import LEAD_LAG_MAX_STEPS, LEAD_LAG_PAIRS, format_pvalue


def _sha256(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase2OutputsAndIntegrity:
    def test_raw_dataset_and_phase1_clean_untouched(self) -> None:
        assert _sha256(config.RAW_DATA_PATH) == config.RAW_EXPECTED_SHA256
        clean = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")
        assert clean.shape == (15000, 25)
        for col in config.EXCLUDED_LEAKAGE_COLS:
            assert col not in clean.columns

    def test_required_phase2_files_exist_with_exact_names(self) -> None:
        required = [
            config.TABLES_DIR / "Exploratory_temporal.csv",
            config.TABLES_DIR / "temporal_axis_summary.csv",
            config.TABLES_DIR / "temporal_tests_summary.csv",
            config.TABLES_DIR / "cyclostationary_residuals.csv",
            config.TABLES_DIR / "per_sensor_intervals.csv",
            config.TABLES_DIR / "spatial_diagnostics.csv",
            config.TABLES_DIR / "sensor_zone_cross_tab.csv",
            config.TABLES_DIR / "monthly_target_drift.csv",
            config.TABLES_DIR / "lead_lag_analysis.csv",
            config.TABLES_DIR / "lead_lag_peak_summary.csv",
            config.TABLES_DIR / "within_sensor_lead_lag_summary.csv",
            config.DOCS_DIR / "spatial_group_decision.md",
            config.FIGURES_DIR / "timestamp_checks.png",
            config.FIGURES_DIR / "spatial_overlap_map.png",
            config.FIGURES_DIR / "acf_pacf.png",
            config.FIGURES_DIR / "seasonality_mesure.png",
            config.FIGURES_DIR / "target_drift_mesure.png",
            config.FIGURES_DIR / "date_per_hour.png",
            config.FIGURES_DIR / "lead_lag_plot.png",
        ]
        for p in required:
            assert p.exists(), f"Missing Phase 2 output: {p}"
            assert p.stat().st_size > 0, f"Empty Phase 2 output: {p}"

    def test_no_phase3_or_model_artifacts_created(self) -> None:
        # Phase 3 splits were subsequently authorized; verify exact expected artifacts exist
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
        for p in authorized_phase3:
            assert p.exists(), f"Missing authorized Phase 3 artifact: {p}"
            assert p.stat().st_size > 0, f"Empty authorized Phase 3 artifact: {p}"

        # Step 10 temporal features (hour_sin, hour_cos) were subsequently authorized
        authorized_step10 = [
            config.PROCESSED_DIR / "temporal_features.csv",
            config.PROCESSED_DIR / "temporal_feature_manifest.json",
        ]
        for p in authorized_step10:
            assert p.exists(), f"Missing authorized Step 10 artifact: {p}"
            assert p.stat().st_size > 0, f"Empty authorized Step 10 artifact: {p}"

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
        for p in forbidden:
            assert not p.exists(), f"Unauthorized artifact found: {p}"


class TestTimeAxisAndTemporalTests:
    def test_exploratory_temporal_contains_all_sections(self) -> None:
        et = pd.read_csv(config.TABLES_DIR / "Exploratory_temporal.csv")
        sections = set(et["section"].unique())
        expected = {
            "time_axis_summary",
            "global_autocorrelation",
            "within_sensor_autocorrelation",
            "stationarity_adf",
            "stationarity_kpss",
            "ljung_box_autocorrelation",
            "target_persistence_and_drift",
        }
        assert expected.issubset(sections)

        # Verify global regular 30-min axis with zero missing slots and no artificial rows
        axis = et[et["section"] == "time_axis_summary"].set_index("variable_or_metric")["statistic"]
        assert axis["total_observations"] == "15000"
        assert axis["missing_global_intervals"] == "0"
        assert axis["duplicate_timestamps"] == "0"
        assert axis["global_axis_regular_30min"] == "True"
        assert float(axis["within_sensor_exact_30min_pct"]) < 5.0

    def test_per_sensor_intervals_irregularity(self) -> None:
        psi = pd.read_csv(config.TABLES_DIR / "per_sensor_intervals.csv")
        assert len(psi) == 30
        assert int(psi["n_obs"].sum()) == 15000
        assert int(psi["n_intervals"].sum()) == 14970
        assert (psi["pct_exact_30min"] < 10.0).all()

        # Value-level check against raw CSV for SN_001 and SN_015 (M5)
        raw = pd.read_csv(config.RAW_DATA_PATH)
        raw["_ts"] = pd.to_datetime(raw["timestamp"])
        for sid in ("SN_001", "SN_015"):
            w = raw.loc[raw["sensor_node_id"] == sid].sort_values("_ts")["_ts"].diff().dropna().dt.total_seconds() / 60.0
            row = psi.set_index("sensor_node_id").loc[sid]
            assert int(row["n_obs"]) == int((raw["sensor_node_id"] == sid).sum())
            assert row["median_diff_min"] == pytest.approx(float(w.median()), abs=1e-2)
            assert row["mean_diff_min"] == pytest.approx(float(w.mean()), abs=1e-2)
            assert row["max_diff_min"] == pytest.approx(float(w.max()), abs=1e-2)

    def test_stationarity_tests_cover_all_20_retained_numeric_predictors(self) -> None:
        et = pd.read_csv(config.TABLES_DIR / "Exploratory_temporal.csv")
        tt = pd.read_csv(config.TABLES_DIR / "temporal_tests_summary.csv")
        assert pd.api.types.is_numeric_dtype(tt["statistic"])
        assert not (et["p_value"].astype(str) == "0.000e+00").any()
        assert not (tt["p_value"].astype(str) == "0.000e+00").any()
        assert format_pvalue(0.0) == "<1e-300"

        adf_rows = tt[tt["section"] == "stationarity_adf"]
        kpss_rows = tt[tt["section"] == "stationarity_kpss"]
        lb_rows = tt[tt["section"] == "ljung_box_autocorrelation"]
        assert len(adf_rows) == 20
        assert len(kpss_rows) == 20
        assert len(lb_rows) == 20 * 3  # lags 12, 48, 96
        assert adf_rows["statistic"].notna().all()
        assert kpss_rows["statistic"].notna().all()

        # Value-level recomputation for air_temperature_c & soil_moisture_pct (M5)
        clean = pd.read_csv(config.PROCESSED_DIR / "data_clean.csv")
        for col in ("air_temperature_c", "soil_moisture_pct"):
            s = clean[col].to_numpy(dtype=float)
            adf_stat = float(adfuller(s, maxlag=48, regression="c", autolag="AIC", result_object=False)[0])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kpss_stat = float(kpss(s, regression="c", nlags="auto", result_object=False)[0])
            lb48_stat = float(acorr_ljungbox(s, lags=[48], return_df=True)["lb_stat"].iloc[0])
            assert tt.loc[(tt["section"] == "stationarity_adf") & (tt["variable_or_metric"] == col), "statistic"].iloc[0] == pytest.approx(adf_stat, abs=1e-3)
            assert tt.loc[(tt["section"] == "stationarity_kpss") & (tt["variable_or_metric"] == col), "statistic"].iloc[0] == pytest.approx(kpss_stat, abs=1e-3)
            assert tt.loc[(tt["section"] == "ljung_box_autocorrelation") & (tt["variable_or_metric"] == col) & (tt["lag_or_param"] == "lags=1..48"), "statistic"].iloc[0] == pytest.approx(lb48_stat, abs=1e-2)

    def test_cyclostationary_residuals_table(self) -> None:
        cr = pd.read_csv(config.TABLES_DIR / "cyclostationary_residuals.csv").set_index("variable")
        assert len(cr) == 20
        for col in ("air_temperature_c", "relative_humidity_pct", "solar_radiation_w_m2", "evapotranspiration_mm"):
            assert cr.loc[col, "raw_lag1_autocorr"] > 0.65
            assert abs(cr.loc[col, "resid_lag1_autocorr"]) < 0.05
            assert bool(cr.loc[col, "is_strongly_cyclostationary"]) is True


class TestSpatialDiagnostics:
    def test_sensor_zone_crosstab_integrity(self) -> None:
        ct = pd.read_csv(config.TABLES_DIR / "sensor_zone_cross_tab.csv")
        assert len(ct) == 30
        assert int(ct["total"].sum()) == 15000
        assert (ct["n_nonzero_zones"] == 5).all()

    def test_spatial_diagnostics_no_valid_groups(self) -> None:
        sd = pd.read_csv(config.TABLES_DIR / "spatial_diagnostics.csv")
        assert len(sd) == 35  # 30 sensors + 5 zones
        assert (~sd["spatial_group_valid"]).all()
        sensors = sd[sd["candidate_type"] == "sensor_node_id"]
        zones = sd[sd["candidate_type"] == "field_zone"]
        assert (~sensors["coord_is_constant"]).all()
        assert (sensors["n_zones_observed"] == 5).all()
        assert (zones["n_sensors_observed"] == 30).all()
        assert (zones["overlapping_peer_groups"] == 4).all()
        assert (sensors["overlapping_peer_groups"] == 29).all()

    def test_spatial_decision_doc_explicit_and_truthful(self) -> None:
        txt = (config.DOCS_DIR / "spatial_group_decision.md").read_text(encoding="utf-8")
        assert "No valid geographical spatial group exists" in txt
        assert "Sensor ID isolation" in txt
        assert "Step 8" in txt and "Step 11.1" in txt
        assert "Kruskal" in txt
        assert "Failure to reject independence" in txt
        assert "file:///" not in txt  # L1: no hardcoded Windows URLs

    def test_spatial_span_uses_actual_midpoint_and_neutral_seasonality_title(self) -> None:
        from src.phase2_temporal_spatial import _haversine_km

        raw = pd.read_csv(config.RAW_DATA_PATH)
        lat_min, lat_max = float(raw["latitude"].min()), float(raw["latitude"].max())
        lon_min, lon_max = float(raw["longitude"].min()), float(raw["longitude"].max())
        mid_lat = (lat_min + lat_max) / 2.0
        mid_lon = (lon_min + lon_max) / 2.0
        expected_lat_span = round(_haversine_km(lat_min, mid_lon, lat_max, mid_lon), 2)
        expected_lon_span = round(_haversine_km(mid_lat, lon_min, mid_lat, lon_max), 2)

        txt = (config.DOCS_DIR / "spatial_group_decision.md").read_text(encoding="utf-8")
        assert f"~{expected_lat_span} km × {expected_lon_span} km" in txt

        src_txt = (config.PROJECT_ROOT / "src" / "phase2_temporal_spatial.py").read_text(encoding="utf-8")
        assert "_haversine_km(12.0" not in src_txt
        assert "79.4)" not in src_txt
        assert "No Annual Cycle" not in src_txt


class TestLeadLagAnalysis:
    def test_lead_lag_schema_window_and_leakage_flags(self) -> None:
        ll = pd.read_csv(config.TABLES_DIR / "lead_lag_analysis.csv")
        expected_lags = list(range(-LEAD_LAG_MAX_STEPS, LEAD_LAG_MAX_STEPS + 1))
        assert len(ll) == len(LEAD_LAG_PAIRS) * len(expected_lags)
        assert sorted(ll["lag_steps_30min"].unique().tolist()) == expected_lags
        assert ll["lag_hours"].min() == pytest.approx(-6.0)
        assert ll["lag_hours"].max() == pytest.approx(6.0)

        # Every positive lag MUST be flagged as future look-ahead leakage
        pos = ll[ll["lag_steps_30min"] > 0]
        non_pos = ll[ll["lag_steps_30min"] <= 0]
        assert (pos["lag_direction"] == "future_to_present").all()
        assert pos["future_lookahead_leakage_flag"].all()
        assert (~non_pos["future_lookahead_leakage_flag"]).all()

        # Check sample size accounts for lag shift exactly
        for _, row in ll.iterrows():
            assert row["sample_size_n"] == 15000 - abs(int(row["lag_steps_30min"]))

        # Verify each pair has exactly one overall peak and one past-only peak
        for vx, vy, _ in LEAD_LAG_PAIRS:
            sub = ll[(ll["var_x"] == vx) & (ll["var_y"] == vy)]
            assert int(sub["is_peak_abs_r_for_pair"].sum()) == 1
            assert int(sub["is_peak_past_only_for_pair"].sum()) == 1
        assert not (ll["p_value"].astype(str) == "0.000e+00").any()

        # Value-level lead-lag recomputation (M5)
        raw = pd.read_csv(config.RAW_DATA_PATH)
        raw["_ts"] = pd.to_datetime(raw["timestamp"])
        raw = raw.sort_values("_ts").reset_index(drop=True)
        for vx, vy, k in [
            ("solar_radiation_w_m2", "air_temperature_c", -1),
            ("solar_radiation_w_m2", "air_temperature_c", 1),
            ("rainfall_mm", "soil_moisture_pct", 0),
            ("rainfall_mm", "soil_moisture_pct", -2),
        ]:
            xs = raw[vx].shift(-k)
            ys = raw[vy]
            m = xs.notna() & ys.notna()
            r_true = float(np.corrcoef(xs[m], ys[m])[0, 1])
            r_file = float(
                ll.loc[
                    (ll["var_x"] == vx) & (ll["var_y"] == vy) & (ll["lag_steps_30min"] == k),
                    "pearson_r",
                ].iloc[0]
            )
            assert r_file == pytest.approx(r_true, abs=1e-5)

    def test_hand_verifiable_impulse_toy_lag_convention(self) -> None:
        """Verify shift(-k) aligns X_{t+k} with Y_t on an impulse where Y_t = X_{t-1}."""
        toy = pd.DataFrame(
            {
                "X": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                "Y": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            }
        )
        # k = -1 (past-to-present): X_{t-1} via shift(+1) must match Y_t exactly (r = +1.0)
        xs_past = toy["X"].shift(-(-1))
        m_p = xs_past.notna()
        r_past = float(np.corrcoef(xs_past[m_p], toy.loc[m_p, "Y"])[0, 1])
        assert r_past == pytest.approx(1.0, abs=1e-12)

        # k = +1 (future-to-present): X_{t+1} via shift(-1) must NOT match pulse (r = -0.25)
        xs_fut = toy["X"].shift(-1)
        m_f = xs_fut.notna()
        r_fut = float(np.corrcoef(xs_fut[m_f], toy.loc[m_f, "Y"])[0, 1])
        assert r_fut == pytest.approx(-0.25, abs=1e-12)
