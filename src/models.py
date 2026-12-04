"""Build fresh raw-input pipelines for the approved classifiers."""

from collections.abc import Mapping
from types import MappingProxyType

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import RANDOM_STATE
from src.features import FEATURE_CONFIGURATIONS
from src.preprocessing import build_preprocessor

_BASELINE_CLASSIFIERS: dict[str, tuple[type[BaseEstimator], dict[str, object]]] = {
    "dummy": (DummyClassifier, {"strategy": "most_frequent"}),
    "logistic": (
        LogisticRegression,
        {
            "C": 1.0,
            "class_weight": None,
            "l1_ratio": 0.0,
            "max_iter": 2000,
            "random_state": RANDOM_STATE,
            "solver": "lbfgs",
        },
    ),
    "knn": (
        KNeighborsClassifier,
        {
            "n_neighbors": 5,
            "weights": "uniform",
            "metric": "minkowski",
            "p": 2,
            "n_jobs": 1,
        },
    ),
    "nearest_centroid": (
        NearestCentroid,
        {"metric": "euclidean", "shrink_threshold": None, "priors": "uniform"},
    ),
    "decision_tree": (
        DecisionTreeClassifier,
        {
            "max_depth": None,
            "min_samples_leaf": 1,
            "class_weight": None,
            "random_state": RANDOM_STATE,
        },
    ),
}
MODEL_NAMES = tuple(_BASELINE_CLASSIFIERS)
MODEL_LABELS = MappingProxyType(
    {name: estimator.__name__ for name, (estimator, _) in _BASELINE_CLASSIFIERS.items()}
)
DEFAULT_SCALE_NUMERIC = MappingProxyType(
    {name: name in {"logistic", "knn", "nearest_centroid"} for name in MODEL_NAMES}
)


def build_classifier(
    model: str,
    feature_configuration: str = "FS-002",
    *,
    parameters: Mapping[str, object] | None = None,
    scale_numeric: bool | None = None,
) -> Pipeline:
    """Return an unfitted pipeline with the chosen baseline and study overrides.

    The pinned LogisticRegression API expresses L2 regularization with
    ``l1_ratio=0``. Minkowski distance with ``p=2`` is Euclidean.
    """
    if model not in _BASELINE_CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {model!r}.")
    estimator, defaults = _BASELINE_CLASSIFIERS[model]
    classifier = estimator(**{**defaults, **(parameters or {})})
    scaling = DEFAULT_SCALE_NUMERIC[model] if scale_numeric is None else scale_numeric
    preprocessor = build_preprocessor(feature_configuration, scale_numeric=scaling)
    return Pipeline([("preprocessing", preprocessor), ("classifier", classifier)])


def select_model_inputs(
    frame: pd.DataFrame, feature_configuration: str = "FS-002"
) -> pd.DataFrame:
    """Select only the ordered raw inputs needed by the approved feature set."""
    if feature_configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {feature_configuration!r}.")
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Model input must be a DataFrame with unique column names.")
    columns = FEATURE_CONFIGURATIONS[feature_configuration].raw_columns
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required inputs for {feature_configuration}: {', '.join(missing)}."
        )
    return frame.loc[:, list(columns)]
