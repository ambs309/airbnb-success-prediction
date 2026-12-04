from collections import UserDict

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import FEATURE_CONFIGURATIONS
from src.models import (
    DEFAULT_SCALE_NUMERIC,
    MODEL_LABELS,
    MODEL_NAMES,
    build_classifier,
    select_model_inputs,
)


@pytest.fixture
def raw_listings() -> tuple[pd.DataFrame, pd.Series]:
    position = np.arange(80)
    positive = (position >= 48).astype(int)
    frame = pd.DataFrame(
        {
            "id": 800 + position,
            "review_scores_rating": 4 + positive,
            "number_of_reviews": 50 * positive,
            "review_scores_accuracy": 4 + positive,
            "reviews_per_month": positive,
            "last_review": "2026-01-01",
            "label": positive,
            "accommodates": 2 + 5 * positive + position % 3,
            "bedrooms": 1 + 3 * positive + position % 2,
            "beds": 1 + 4 * positive + position % 3,
            "minimum_nights": 1 + position % 4,
            "maximum_nights": 40 + position % 5,
            "room_type": np.where(position % 2, "Private room", "Entire home/apt"),
            "property_type": np.where(position % 4 < 2, "Flat", "House"),
            "neighbourhood_group_cleansed": np.where(position % 2, "North", "South"),
            "bathrooms_text": np.where(
                position % 2, "1 shared bath", "2 private baths"
            ),
            "amenities": np.where(position % 2, '["Wifi"]', '["Wifi", "TV"]'),
            "price": np.where(position % 2, "$90.00", "$130.00"),
        },
        index=pd.Index(1000 + 2 * position, name="source_row"),
        dtype="string",
    )
    return frame, pd.Series(positive, index=frame.index, name="success")


BASELINES = {
    "dummy": (DummyClassifier, {"strategy": "most_frequent"}, False),
    "logistic": (
        LogisticRegression,
        {
            "C": 1.0,
            "class_weight": None,
            "l1_ratio": 0.0,
            "max_iter": 2000,
            "random_state": 42,
            "solver": "lbfgs",
        },
        True,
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
        True,
    ),
    "nearest_centroid": (
        NearestCentroid,
        {"metric": "euclidean", "shrink_threshold": None, "priors": "uniform"},
        True,
    ),
    "decision_tree": (
        DecisionTreeClassifier,
        {
            "max_depth": None,
            "min_samples_leaf": 1,
            "class_weight": None,
            "random_state": 42,
        },
        False,
    ),
}


def test_model_registry_contains_the_five_approved_classifiers() -> None:
    assert MODEL_NAMES == tuple(BASELINES)
    assert dict(MODEL_LABELS) == {
        name: classifier.__name__ for name, (classifier, _, _) in BASELINES.items()
    }
    assert dict(DEFAULT_SCALE_NUMERIC) == {
        name: scaling for name, (_, _, scaling) in BASELINES.items()
    }


@pytest.mark.parametrize("model", BASELINES)
def test_baseline_classifier_parameters_and_scaling(model: str) -> None:
    classifier, baseline_parameters, scaling = BASELINES[model]
    pipeline = build_classifier(model)
    assert isinstance(pipeline.named_steps["classifier"], classifier)
    assert pipeline.named_steps["classifier"].get_params(deep=False) == classifier(
        **baseline_parameters
    ).get_params(deep=False)
    scaler = pipeline.get_params()["preprocessing__columns__numeric__scaler"]
    assert isinstance(scaler, StandardScaler) if scaling else scaler == "passthrough"


@pytest.mark.parametrize("model", BASELINES)
def test_fresh_clone_fits_the_same_raw_data_independently(
    model: str, raw_listings: tuple[pd.DataFrame, pd.Series]
) -> None:
    raw, labels = raw_listings
    inputs = select_model_inputs(raw)
    pipeline = build_classifier(model).fit(inputs, labels)
    cloned = clone(pipeline)
    separate = build_classifier(model)
    for candidate in (cloned, separate):
        assert (
            candidate.named_steps["classifier"]
            is not pipeline.named_steps["classifier"]
        )
        assert (
            candidate.named_steps["preprocessing"]
            is not pipeline.named_steps["preprocessing"]
        )
        with pytest.raises(NotFittedError):
            candidate.predict(inputs)
        candidate.fit(inputs, labels)
        np.testing.assert_array_equal(
            candidate.predict(inputs), pipeline.predict(inputs)
        )


@pytest.mark.parametrize("feature_configuration", FEATURE_CONFIGURATIONS)
def test_model_inputs_select_only_ordered_raw_allowlist(
    feature_configuration: str, raw_listings: tuple[pd.DataFrame, pd.Series]
) -> None:
    raw, labels = raw_listings
    original = raw.copy(deep=True)
    columns = list(FEATURE_CONFIGURATIONS[feature_configuration].raw_columns)
    inputs = select_model_inputs(raw.loc[:, raw.columns[::-1]], feature_configuration)
    assert_frame_equal(inputs, raw.loc[:, columns])
    model = build_classifier("logistic", feature_configuration).fit(inputs, labels)
    extra_columns = raw.columns.difference(columns)
    altered = raw.copy(deep=True)
    altered.loc[:, extra_columns] = "altered value"
    np.testing.assert_array_equal(model.predict(raw), model.predict(altered))
    assert_frame_equal(raw, original)


def test_explicit_overrides_round_trip_and_leave_default_pipeline_fresh() -> None:
    baseline = build_classifier("knn")
    parameters = UserDict(baseline.named_steps["classifier"].get_params(deep=False))
    parameters.update(n_neighbors=15, weights="distance", p=1)
    modified = build_classifier("knn", parameters=parameters, scale_numeric=False)
    assert modified.named_steps["classifier"].get_params(deep=False) == dict(parameters)
    assert (
        modified.get_params()["preprocessing__columns__numeric__scaler"]
        == "passthrough"
    )
    assert build_classifier("knn").named_steps["classifier"].n_neighbors == 5


def test_invalid_model_and_raw_schema_produce_clear_errors(
    raw_listings: tuple[pd.DataFrame, pd.Series],
) -> None:
    raw, _ = raw_listings
    with pytest.raises(ValueError, match="Unknown classifier"):
        build_classifier("unknown")
    with pytest.raises(ValueError, match="Unknown feature configuration"):
        build_classifier("knn", "FS-000")
    with pytest.raises(ValueError, match="Unknown feature configuration"):
        select_model_inputs(raw, "FS-000")
    with pytest.raises(ValueError, match="Missing required inputs.*amenities"):
        select_model_inputs(raw.drop(columns="amenities"))
    with pytest.raises(ValueError, match="unique column names"):
        select_model_inputs(pd.concat([raw, raw[["beds"]]], axis=1))
