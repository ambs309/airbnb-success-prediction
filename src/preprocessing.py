"""Build a fold-local preprocessing pipeline for a reviewed feature set."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import FEATURE_CONFIGURATIONS, engineer_features

MISSING_CATEGORY = "__airbnb_missing_category__"
MIN_CATEGORY_FREQUENCY = 20
_INFREQUENT_LABEL = "infrequent_sklearn"


def _prepare_features(frame: pd.DataFrame, configuration: str) -> pd.DataFrame:
    """Apply the allowlist and protect the encoder's special category names."""
    features = engineer_features(frame, configuration=configuration)
    categorical = FEATURE_CONFIGURATIONS[configuration].categorical_columns
    if features.loc[:, list(categorical)].eq(MISSING_CATEGORY).any().any():
        raise ValueError(f"{MISSING_CATEGORY} is reserved for missing categories.")
    # Escape the whole prefix so a literal level and the fitted rare bucket stay distinct.
    for field in categorical:
        levels = features[field]
        reserved = levels.str.startswith(_INFREQUENT_LABEL, na=False)
        features.loc[reserved, field] = levels[reserved] + "_"
    return features


def _engineered_names(
    transformer: FunctionTransformer, _input_features: np.ndarray | None
) -> np.ndarray:
    configuration = transformer.kw_args["configuration"]
    return np.asarray(FEATURE_CONFIGURATIONS[configuration].columns, dtype=object)


def build_preprocessor(
    configuration: str = "FS-002", *, scale_numeric: bool = True
) -> Pipeline:
    """Return a fresh pipeline accepting raw listing rows.

    Fit on the current fold's training rows and use transform on validation
    rows. Median imputation uses zero for a numeric column that is entirely
    missing in the fitting rows. Missing categories receive a reserved token
    and may be pooled with other rare levels. An unseen category maps to the
    fitted infrequent bucket for its field when available, or to all zeros
    for that field. The output is a dense float64 matrix.
    """
    if configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration!r}.")
    schema = FEATURE_CONFIGURATIONS[configuration]

    feature_step = FunctionTransformer(
        _prepare_features,
        kw_args={"configuration": configuration},
        feature_names_out=_engineered_names,
    )
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler() if scale_numeric else "passthrough"),
        ]
    )
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=MISSING_CATEGORY,
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_CATEGORY_FREQUENCY,
                    sparse_output=False,
                ),
            ),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, list(schema.numeric_columns)),
            ("categorical", categorical, list(schema.categorical_columns)),
        ],
        remainder="drop",
    )
    return Pipeline([("features", feature_step), ("columns", columns)])
