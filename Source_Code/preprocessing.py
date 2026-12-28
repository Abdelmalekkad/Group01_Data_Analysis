"""Fold-safe preprocessing and model factory utilities for Phase 4.1.

Guarantees:
- Uses sklearn Pipeline and ColumnTransformer with remainder="drop".
- All data-dependent operations (imputation, optional future outlier clipping,
  scaling, categorical encoding, class weights) fit strictly on training folds.
- Excludes row_id, timestamp, metadata, direct irrigation leakage, target, and PM2.5.
- Outlier clipping / winsorization is NOT implemented or activated in Phase 4.1,
  but an inactive transformer hook slot is preserved in the numeric branch.
- Zero model training, CV execution, feature engineering, or artifact generation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from Source_Code import phase4_config as p4c


def get_feature_set(name: p4c.FeatureSetName) -> p4c.FeatureSetSpec:
    """Return a validated FeatureSetSpec ensuring zero forbidden columns enter."""
    if name not in p4c.FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set {name!r}; expected one of {tuple(p4c.FEATURE_SETS)}."
        )
    spec = p4c.FEATURE_SETS[name]
    overlap = set(spec.all_cols) & p4c.FORBIDDEN_FEATURE_COLS
    if overlap:
        raise ValueError(
            f"Forbidden column(s) found in feature set {name!r}: {sorted(overlap)}"
        )
    return spec


def validate_feature_frame(
    X: pd.DataFrame,
    feature_set: p4c.FeatureSetName,
) -> pd.DataFrame:
    """Select exact approved columns for `feature_set` and reject missing required cols.

    Extra non-predictor columns (e.g., row_id, timestamp, metadata, leakage cols)
    are NOT returned. Fails loudly if any approved predictor column is missing.
    """
    spec = get_feature_set(feature_set)
    missing = [c for c in spec.all_cols if c not in X.columns]
    if missing:
        raise KeyError(
            f"Missing required column(s) for feature set {feature_set!r}: {missing}"
        )
    selected = X.loc[:, list(spec.all_cols)].copy()
    overlap = set(selected.columns) & p4c.FORBIDDEN_FEATURE_COLS
    if overlap:
        raise AssertionError(f"Forbidden column leaked into selection: {sorted(overlap)}")
    return selected


def build_scaler(scaling_mode: p4c.ScalingMode) -> BaseEstimator | str:
    """Construct the requested numeric scaler step without fitting it."""
    if scaling_mode == "none":
        return "passthrough"
    if scaling_mode == "standard":
        return StandardScaler()
    if scaling_mode == "robust":
        return RobustScaler()
    raise ValueError(
        f"Unsupported scaling_mode {scaling_mode!r}; expected 'none', 'standard', or 'robust'."
    )


def build_preprocessor(
    feature_set: p4c.FeatureSetName,
    prep_cfg: Optional[p4c.PreprocessingConfig] = None,
    *,
    outlier_transformer: Optional[BaseEstimator] = None,
) -> ColumnTransformer:
    """Build an unfitted, fold-safe ColumnTransformer for the given feature set.

    Parameters
    ----------
    feature_set:
        One of "A" (22 cols), "B" (19 cols), or "C" (13 cols).
    prep_cfg:
        Preprocessing configuration controlling imputation and scaling modes.
    outlier_transformer:
        Reserved inactive hook for a future training-only winsorization step.
        Must remain None during Phase 4.1.
    """
    cfg = prep_cfg if prep_cfg is not None else p4c.PreprocessingConfig()
    cfg.validate()
    if outlier_transformer is not None:
        raise ValueError(
            "Outlier clipping/winsorization is deferred and must not be activated in Phase 4.1."
        )

    spec = get_feature_set(feature_set)

    # Numeric branch: imputation safeguard -> [reserved outlier hook] -> scaler
    num_steps: list[tuple[str, BaseEstimator | str]] = [
        ("imputer", SimpleImputer(strategy=cfg.imputer_strategy)),
        ("outlier_clip", "passthrough"),
        ("scaler", build_scaler(cfg.scaling_mode)),
    ]
    num_pipeline = Pipeline(steps=num_steps)

    # Categorical branch: imputation safeguard -> safe OneHotEncoder for unseen categories
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, list(spec.numeric_cols)),
            ("cat", cat_pipeline, list(spec.categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def compute_training_sample_weights(y_train: pd.Series | np.ndarray) -> np.ndarray:
    """Compute balanced sample weights strictly from training-fold labels."""
    return compute_sample_weight(class_weight="balanced", y=y_train)


def build_model(
    model_name: p4c.ModelName,
    *,
    use_class_weight: bool = False,
    random_seed: int = p4c.RANDOM_SEED,
) -> ClassifierMixin:
    """Instantiate an unfitted approved classifier with reproducible defaults."""
    if model_name not in p4c.APPROVED_MODELS:
        raise ValueError(
            f"Unsupported model {model_name!r}; expected one of {p4c.APPROVED_MODELS}."
        )
    if use_class_weight and model_name not in p4c.CLASS_WEIGHT_SUPPORTED_MODELS:
        raise ValueError(
            f"Model {model_name!r} does not support native class_weight balancing."
        )

    if model_name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
            class_weight="balanced" if use_class_weight else None,
        )
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=6,
            random_state=random_seed,
            class_weight="balanced" if use_class_weight else None,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            random_state=random_seed,
            n_jobs=1,
            class_weight="balanced_subsample" if use_class_weight else None,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            random_state=random_seed,
            class_weight="balanced" if use_class_weight else None,
        )
    if model_name == "knn":
        return KNeighborsClassifier(n_neighbors=15, weights="distance")

    raise ValueError(f"Unhandled model_name: {model_name!r}")  # pragma: no cover


def build_model_pipeline(
    feature_set: p4c.FeatureSetName,
    model_name: p4c.ModelName,
    prep_cfg: Optional[p4c.PreprocessingConfig] = None,
    *,
    random_seed: int = p4c.RANDOM_SEED,
) -> Pipeline:
    """Assemble an unfitted fold-safe sklearn Pipeline (preprocessor + classifier)."""
    cfg = prep_cfg if prep_cfg is not None else p4c.PreprocessingConfig()
    cfg.validate()

    use_cw = cfg.use_class_weight and model_name in p4c.CLASS_WEIGHT_SUPPORTED_MODELS
    if cfg.use_class_weight and model_name not in p4c.CLASS_WEIGHT_SUPPORTED_MODELS:
        raise ValueError(
            f"use_class_weight=True is incompatible with model {model_name!r}; "
            f"supported models: {sorted(p4c.CLASS_WEIGHT_SUPPORTED_MODELS)}."
        )

    preprocessor = build_preprocessor(feature_set=feature_set, prep_cfg=cfg)
    estimator = build_model(
        model_name=model_name,
        use_class_weight=use_cw,
        random_seed=random_seed,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )
