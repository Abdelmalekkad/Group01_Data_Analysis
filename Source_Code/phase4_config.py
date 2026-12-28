"""Centralized Phase 4 experiment configuration (ING2 Precision Agriculture Mini-Project).

Phase 4.1 foundation only:
- Defines approved working parameters, exact feature sets (A=22, B=19, C=13),
  forbidden column exclusions, model shortlist, and preprocessing options.
- Performs ZERO model training, cross-validation, feature generation, or file writes.
- Final test set (test_index.csv, 2,990 rows) remains strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from Source_Code import config

# Approved Phase 4 working baseline (synced with verified Phase 3 configs)
TASK_FRAMING: str = "concurrent_multiclass_classification"
TARGET_COL: str = config.TARGET_COL  # "environmental_condition"
TARGET_CLASSES: tuple[str, ...] = (
    "Adverse",
    "Dry_Stress",
    "Heat_Stress",
    "High_Humidity",
    "Optimal",
)
PREDICTION_HORIZON_STEPS: int = 0
LOOKBACK_WINDOW_STEPS: int = 0
TEMPORAL_GAP_ROWS: int = 48
DEV_EXPECTED_ROWS: int = 11962
TEST_EXPECTED_ROWS: int = 2990
RANDOM_SEED: int = config.RANDOM_SEED  # 42

# Validation configuration identifiers (pre-generated Phase 3 files; spatial disabled)
STRATIFIED_CV_NAME: str = "repeated_stratified_10x3"
TEMPORAL_CV_NAME: str = "time_series_split_5_gap48"
SPATIAL_CV_ENABLED: bool = False

# Forbidden columns that must NEVER enter any predictive feature matrix
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    [
        config.ROW_ID_COL,
        config.TIMESTAMP_COL,
        config.TARGET_COL,
        "PM2.5",
        *config.METADATA_COLS,
        *config.EXCLUDED_LEAKAGE_COLS,
    ]
)

# Exact retained raw categorical predictors in data_clean.csv (2 columns)
CATEGORICAL_PREDICTORS: tuple[str, ...] = (
    "crop_type",
    "growth_stage",
)

# Exact retained raw numeric predictors in data_clean.csv (20 columns)
NUMERIC_PREDICTORS_ALL: tuple[str, ...] = (
    "air_temperature_c",
    "relative_humidity_pct",
    "soil_temperature_c",
    "soil_moisture_pct",
    "soil_ph",
    "soil_ec_ds_m",
    "nitrogen_mg_kg",
    "phosphorus_mg_kg",
    "potassium_mg_kg",
    "atmospheric_pressure_hpa",
    "solar_radiation_w_m2",
    "light_intensity_lux",
    "wind_speed_m_s",
    "wind_direction_deg",
    "rainfall_mm",
    "leaf_wetness_pct",
    "co2_ppm",
    "evapotranspiration_mm",
    "battery_level_pct",
    "signal_strength_dbm",
)

# Rule-input variables retained in data_clean.csv (excluded in Sets B and C)
TARGET_RULE_INPUT_COLS: frozenset[str] = frozenset(config.TARGET_RULE_COLS)

# Strong diurnal/physical proxies & rainfall link (excluded in conservative Set C)
SET_C_EXCLUDED_PROXY_COLS: frozenset[str] = frozenset(
    (
        "soil_temperature_c",
        "evapotranspiration_mm",
        "solar_radiation_w_m2",
        "light_intensity_lux",
        "leaf_wetness_pct",
        "rainfall_mm",
    )
)

FeatureSetName = Literal["A", "B", "C"]
ScalingMode = Literal["none", "standard", "robust"]
ImputerStrategy = Literal["median", "mean"]
OutlierMode = Literal["none"]  # Clipping/winsorization deferred; inactive in Phase 4.1
ModelName = Literal[
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "hist_gradient_boosting",
    "knn",
]


@dataclass(frozen=True)
class FeatureSetSpec:
    """Immutable specification for an experimental predictor set."""

    name: FeatureSetName
    label: str
    numeric_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    description: str

    @property
    def all_cols(self) -> tuple[str, ...]:
        return self.numeric_cols + self.categorical_cols

    @property
    def n_features(self) -> int:
        return len(self.all_cols)


_SET_B_NUMERIC = tuple(
    c for c in NUMERIC_PREDICTORS_ALL if c not in TARGET_RULE_INPUT_COLS
)
_SET_C_NUMERIC = tuple(
    c for c in _SET_B_NUMERIC if c not in SET_C_EXCLUDED_PROXY_COLS
)

FEATURE_SETS: dict[FeatureSetName, FeatureSetSpec] = {
    "A": FeatureSetSpec(
        name="A",
        label="full_retained",
        numeric_cols=NUMERIC_PREDICTORS_ALL,
        categorical_cols=CATEGORICAL_PREDICTORS,
        description=(
            "All 22 retained raw predictors from data_clean.csv (excludes direct "
            "irrigation leakage, IDs, timestamp, and metadata). Retains T, RH, SM "
            "which nearly recover the label deterministically."
        ),
    ),
    "B": FeatureSetSpec(
        name="B",
        label="no_rule_inputs",
        numeric_cols=_SET_B_NUMERIC,
        categorical_cols=CATEGORICAL_PREDICTORS,
        description=(
            "19 predictors excluding soil_moisture_pct, air_temperature_c, and "
            "relative_humidity_pct. Still retains strong diurnal/physical proxies "
            "(does NOT claim complete elimination of indirect target reconstruction)."
        ),
    ),
    "C": FeatureSetSpec(
        name="C",
        label="conservative_low_assoc",
        numeric_cols=_SET_C_NUMERIC,
        categorical_cols=CATEGORICAL_PREDICTORS,
        description=(
            "13 low-association predictors excluding target-rule inputs, the 5 "
            "strong diurnal proxies, and rainfall_mm. Used strictly as a "
            "null/control diagnostic."
        ),
    ),
}

# Approved initial model shortlist (no SVC, no extra packages)
APPROVED_MODELS: tuple[ModelName, ...] = (
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "hist_gradient_boosting",
    "knn",
)

# Models supporting native training-fold class_weight balancing
CLASS_WEIGHT_SUPPORTED_MODELS: frozenset[ModelName] = frozenset(
    (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "hist_gradient_boosting",
    )
)

# Reproducible default hyperparameters for the approved model shortlist
MODEL_DEFAULTS: dict[ModelName, dict[str, object]] = {
    "dummy": {"strategy": "most_frequent"},
    "logistic_regression": {"max_iter": 1000, "random_state": RANDOM_SEED},
    "decision_tree": {"max_depth": 6, "random_state": RANDOM_SEED},
    "random_forest": {
        "n_estimators": 200,
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
    },
    "hist_gradient_boosting": {"random_state": RANDOM_SEED},
    "knn": {"n_neighbors": 15, "weights": "distance"},
}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Fold-safe preprocessing configuration (winsorization hook inactive in 4.1)."""

    imputer_strategy: ImputerStrategy = "median"
    scaling_mode: ScalingMode = "none"
    outlier_mode: OutlierMode = "none"
    use_class_weight: bool = False

    def validate(self) -> None:
        if self.imputer_strategy not in ("median", "mean"):
            raise ValueError(f"Unsupported imputer_strategy: {self.imputer_strategy!r}")
        if self.scaling_mode not in ("none", "standard", "robust"):
            raise ValueError(f"Unsupported scaling_mode: {self.scaling_mode!r}")
        if self.outlier_mode != "none":
            raise ValueError(
                "Outlier clipping/winsorization is deferred and must remain 'none' in Phase 4.1."
            )
