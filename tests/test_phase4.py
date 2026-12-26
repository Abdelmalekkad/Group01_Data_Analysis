"""Unit tests for Phase 4.1 configuration and fold-safe preprocessing architecture.

Strictly isolated:
- Uses synthetic in-memory DataFrames (does NOT train on project data, does NOT
  run CV, does NOT read test_index.csv, and writes ZERO repo artifacts).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src import phase4_config as p4c
from src import preprocessing as prep


def _synthetic_frame(n: int = 40, seed: int = 0, include_forbidden: bool = True) -> pd.DataFrame:
    """Create a small synthetic frame matching exact retained + forbidden column names."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for col in p4c.NUMERIC_PREDICTORS_ALL:
        data[col] = rng.normal(loc=10.0, scale=2.0, size=n)
    data["crop_type"] = rng.choice(["Wheat", "Corn", "Rice"], size=n)
    data["growth_stage"] = rng.choice(["Seedling", "Vegetative"], size=n)

    if include_forbidden:
        data["row_id"] = np.arange(n)
        data["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="30min").astype(str)
        data["sensor_node_id"] = rng.choice(["S01", "S02"], size=n)
        data["field_zone"] = rng.choice(["Zone_A", "Zone_B"], size=n)
        data["latitude"] = rng.uniform(11.0, 13.0, size=n)
        data["longitude"] = rng.uniform(78.5, 80.3, size=n)
        data["sensor_status"] = "Active"
        data["irrigation_status"] = "Off"
        data["irrigation_amount_l"] = 0.0
        data["water_flow_rate_l_min"] = 0.0
        data["environmental_condition"] = rng.choice(list(p4c.TARGET_CLASSES), size=n)
        data["PM2.5"] = rng.uniform(0.0, 50.0, size=n)
    return pd.DataFrame(data)


class TestFeatureSetDefinitions:
    def test_exact_feature_set_counts_and_membership(self) -> None:
        set_a = prep.get_feature_set("A")
        set_b = prep.get_feature_set("B")
        set_c = prep.get_feature_set("C")

        assert set_a.n_features == 22
        assert len(set_a.numeric_cols) == 20
        assert len(set_a.categorical_cols) == 2

        assert set_b.n_features == 19
        assert len(set_b.numeric_cols) == 17
        assert len(set_b.categorical_cols) == 2
        assert set(set_a.all_cols) - set(set_b.all_cols) == {
            "soil_moisture_pct",
            "air_temperature_c",
            "relative_humidity_pct",
        }

        assert set_c.n_features == 13
        assert len(set_c.numeric_cols) == 11
        assert len(set_c.categorical_cols) == 2
        assert set(set_b.all_cols) - set(set_c.all_cols) == {
            "soil_temperature_c",
            "evapotranspiration_mm",
            "solar_radiation_w_m2",
            "light_intensity_lux",
            "leaf_wetness_pct",
            "rainfall_mm",
        }
        assert set(set_c.all_cols).issubset(set(set_b.all_cols))
        assert set(set_b.all_cols).issubset(set(set_a.all_cols))

    def test_set_a_matches_data_clean_retained_predictors_exactly(self) -> None:
        # Schema-only header read (zero target/test inspection)
        clean_cols = list(pd.read_csv(config.PROCESSED_DIR / "data_clean.csv", nrows=0).columns)
        expected_predictors = set(clean_cols) - {"row_id", "timestamp", "environmental_condition"}
        assert set(prep.get_feature_set("A").all_cols) == expected_predictors

    def test_no_forbidden_or_target_columns_in_any_feature_set(self) -> None:
        required_forbidden = {
            "row_id",
            "timestamp",
            "sensor_node_id",
            "field_zone",
            "latitude",
            "longitude",
            "sensor_status",
            "irrigation_status",
            "irrigation_amount_l",
            "water_flow_rate_l_min",
            "environmental_condition",
            "PM2.5",
        }
        assert required_forbidden.issubset(p4c.FORBIDDEN_FEATURE_COLS)
        for name in ("A", "B", "C"):
            spec = prep.get_feature_set(name)
            assert set(spec.all_cols).isdisjoint(required_forbidden)

    def test_validate_feature_frame_drops_forbidden_and_checks_missing(self) -> None:
        df = _synthetic_frame(n=10, include_forbidden=True)
        for name, expected_n in (("A", 22), ("B", 19), ("C", 13)):
            sel = prep.validate_feature_frame(df, name)
            assert sel.shape == (10, expected_n)
            assert set(sel.columns).isdisjoint(p4c.FORBIDDEN_FEATURE_COLS)

        with pytest.raises(KeyError, match="Missing required column"):
            prep.validate_feature_frame(df.drop(columns=["soil_ph"]), "C")


class TestModelFactoryAndReproducibility:
    def test_all_approved_models_instantiate_with_reproducible_seeds(self) -> None:
        expected_types = {
            "dummy": DummyClassifier,
            "logistic_regression": LogisticRegression,
            "decision_tree": DecisionTreeClassifier,
            "random_forest": RandomForestClassifier,
            "hist_gradient_boosting": HistGradientBoostingClassifier,
            "knn": KNeighborsClassifier,
        }
        assert set(p4c.APPROVED_MODELS) == set(expected_types)
        assert "svc" not in p4c.APPROVED_MODELS

        for name, cls in expected_types.items():
            model = prep.build_model(name, use_class_weight=False, random_seed=42)
            assert isinstance(model, cls)
            if name in ("logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"):
                assert model.random_state == 42

    def test_class_weight_handling_supported_and_rejected_appropriately(self) -> None:
        assert prep.build_model("logistic_regression", use_class_weight=True).class_weight == "balanced"
        assert prep.build_model("decision_tree", use_class_weight=True).class_weight == "balanced"
        assert prep.build_model("random_forest", use_class_weight=True).class_weight == "balanced_subsample"
        assert prep.build_model("hist_gradient_boosting", use_class_weight=True).class_weight == "balanced"

        with pytest.raises(ValueError, match="does not support native class_weight"):
            prep.build_model("dummy", use_class_weight=True)
        with pytest.raises(ValueError, match="does not support native class_weight"):
            prep.build_model("knn", use_class_weight=True)
        with pytest.raises(ValueError, match="incompatible with model"):
            prep.build_model_pipeline("B", "knn", p4c.PreprocessingConfig(use_class_weight=True))

        # Balanced sample weights helper works strictly on provided training labels
        y_tr = np.array(["A", "A", "A", "B"])
        w = prep.compute_training_sample_weights(y_tr)
        assert np.isclose(w[:3].sum(), w[3])

    def test_model_pipeline_builds_unfitted_for_all_scalers(self) -> None:
        for mode in ("none", "standard", "robust"):
            cfg = p4c.PreprocessingConfig(scaling_mode=mode)
            pipe = prep.build_model_pipeline("B", "logistic_regression", cfg)
            assert list(pipe.named_steps.keys()) == ["preprocessor", "classifier"]
            assert not hasattr(pipe.named_steps["preprocessor"], "transformers_")


class TestFoldSafePreprocessing:
    def test_winsorization_hook_is_present_but_inactive(self) -> None:
        with pytest.raises(ValueError, match="deferred"):
            p4c.PreprocessingConfig(outlier_mode="winsor").validate()
        with pytest.raises(ValueError, match="deferred"):
            prep.build_preprocessor("B", outlier_transformer=StandardScaler())

        pre = prep.build_preprocessor("B")
        num_pipe = dict((n, t) for n, t, _ in pre.transformers)["num"]
        assert num_pipe.named_steps["outlier_clip"] == "passthrough"

    def test_numeric_and_categorical_preprocessing_with_unseen_categories_and_imputation(self) -> None:
        train = _synthetic_frame(n=30, seed=1, include_forbidden=True)
        val = _synthetic_frame(n=10, seed=2, include_forbidden=True)

        # Inject missing numeric & categorical values plus an unseen category in validation
        train.loc[0, "soil_ph"] = np.nan
        train.loc[1, "crop_type"] = np.nan
        val.loc[0, "soil_ph"] = np.nan
        val.loc[0, "crop_type"] = "UnseenCrop_XYZ"
        val.loc[1, "growth_stage"] = "UnseenStage_99"

        for mode, expected_scaler in (
            ("none", str),
            ("standard", StandardScaler),
            ("robust", RobustScaler),
        ):
            pre = prep.build_preprocessor("C", p4c.PreprocessingConfig(scaling_mode=mode))
            x_tr = pre.fit_transform(train)
            x_va = pre.transform(val)
            assert not np.isnan(x_tr).any()
            assert not np.isnan(x_va).any()
            assert x_tr.shape[1] == x_va.shape[1]

            # Check scaler type and ensure unseen categories become all-zero one-hot rows
            scaler = pre.named_transformers_["num"].named_steps["scaler"]
            assert isinstance(scaler, expected_scaler)
            n_num = len(prep.get_feature_set("C").numeric_cols)
            ohe = pre.named_transformers_["cat"].named_steps["encoder"]
            n_crop_cats = len(ohe.categories_[0])
            # Row 0 has UnseenCrop_XYZ -> its crop one-hot slice must be all zeros
            assert np.all(x_va[0, n_num : n_num + n_crop_cats] == 0.0)

    def test_scaling_and_imputation_fit_only_on_training_data(self) -> None:
        train = _synthetic_frame(n=25, seed=10, include_forbidden=True)
        val_normal = _synthetic_frame(n=15, seed=20, include_forbidden=True)
        val_extreme = val_normal.copy()
        # Extreme validation shift must have ZERO effect on fitted training parameters
        val_extreme["soil_ph"] = val_extreme["soil_ph"] + 1e6
        val_extreme["co2_ppm"] = val_extreme["co2_ppm"] * 1e5

        for mode in ("standard", "robust"):
            cfg = p4c.PreprocessingConfig(scaling_mode=mode)
            pre = prep.build_preprocessor("B", cfg)
            pre.fit(train)

            num_pipe = pre.named_transformers_["num"]
            imp_stats_before = num_pipe.named_steps["imputer"].statistics_.copy()
            scaler = num_pipe.named_steps["scaler"]
            if mode == "standard":
                center_before = scaler.mean_.copy()
                scale_before = scaler.scale_.copy()
            else:
                center_before = scaler.center_.copy()
                scale_before = scaler.scale_.copy()

            # Transform both normal and extreme validation data without refitting
            _ = pre.transform(val_normal)
            _ = pre.transform(val_extreme)

            assert np.array_equal(num_pipe.named_steps["imputer"].statistics_, imp_stats_before)
            if mode == "standard":
                assert np.array_equal(scaler.mean_, center_before)
                assert np.array_equal(scaler.scale_, scale_before)
            else:
                assert np.array_equal(scaler.center_, center_before)
                assert np.array_equal(scaler.scale_, scale_before)

            # Verify StandardScaler center/scale match TRAIN alone (not train+val)
            if mode == "standard":
                expected_mean = train[list(prep.get_feature_set("B").numeric_cols)].mean().to_numpy()
                assert np.allclose(scaler.mean_, expected_mean)

    def test_no_phase4_experiment_outputs_created(self) -> None:
        # Step 10 temporal features (hour_sin, hour_cos) were subsequently authorized
        for path in (
            config.PROCESSED_DIR / "temporal_features.csv",
            config.PROCESSED_DIR / "temporal_feature_manifest.json",
        ):
            assert path.exists(), f"Missing authorized Step 10 artifact: {path}"
            assert path.stat().st_size > 0, f"Empty authorized Step 10 artifact: {path}"

        forbidden_outputs = [
            config.PROCESSED_DIR / "phase4_experiment_config.json",
            config.TABLES_DIR / "fold_metrics.csv",
            config.TABLES_DIR / "fold_predictions.csv",
            config.TABLES_DIR / "compare_cv_results.csv",
            config.FIGURES_DIR / "confusion_matrix.png",
            config.FIGURES_DIR / "cv_results_comparison.png",
        ]
        for path in forbidden_outputs:
            assert not path.exists(), f"Out-of-scope Phase 4 output exists: {path}"
