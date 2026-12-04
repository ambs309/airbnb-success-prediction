import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.features import FEATURE_CONFIGURATIONS
from src.preprocessing import MISSING_CATEGORY, build_preprocessor


def _listings(size: int = 50) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "accommodates": ["2"] * size,
            "bedrooms": ["1"] * size,
            "beds": ["1"] * size,
            "minimum_nights": ["1"] * size,
            "maximum_nights": ["1125"] * size,
            "room_type": ["Entire home/apt"] * size,
            "property_type": ["Common property"] * size,
            "neighbourhood_group_cleansed": ["Central"] * size,
            "bathrooms_text": ["1 bath"] * size,
            "amenities": ['["WiFi"]'] * size,
            "price": ["$125.00"] * size,
        },
        dtype="string",
        index=pd.Index(range(100, 100 + size), name="source_row"),
    )


def _fitted_steps(pipeline):
    groups = pipeline.named_steps["columns"].named_transformers_
    return groups["numeric"].named_steps, groups["categorical"].named_steps


def _column_indices(names, prefix: str) -> np.ndarray:
    return np.flatnonzero([name.startswith(prefix) for name in names])


def test_validation_values_cannot_change_training_statistics_or_vocabulary():
    train = _listings().assign(
        accommodates=["2"] * 30 + ["8"] * 10 + [None] * 10,
        property_type=["Common property"] * 45 + ["Rare property"] * 5,
    )
    validation = _listings(2).assign(
        accommodates=["600", "900"],
        property_type=["Unknown property", "Rare property"],
    )
    original_train = train.copy(deep=True)
    original_validation = validation.copy(deep=True)
    pipeline = build_preprocessor("FS-001").fit(train)
    numeric, categorical = _fitted_steps(pipeline)
    imputer = numeric["imputer"]
    scaler = numeric["scaler"]
    encoder = categorical["encoder"]
    medians = imputer.statistics_.copy()
    means = scaler.mean_.copy()
    variances = scaler.var_.copy()
    vocabularies = [category.copy() for category in encoder.categories_]

    original = pipeline.transform(validation)
    altered = pipeline.transform(
        validation.assign(
            accommodates=["65500", "1000000"],
            property_type=["Another unseen property", "Unknown property"],
        )
    )

    assert medians[0] == 2
    assert means[0] == pytest.approx(3.2)
    assert variances[0] == pytest.approx(5.76)
    np.testing.assert_array_equal(imputer.statistics_, medians)
    np.testing.assert_array_equal(scaler.mean_, means)
    np.testing.assert_array_equal(scaler.var_, variances)
    for actual, expected in zip(encoder.categories_, vocabularies, strict=True):
        np.testing.assert_array_equal(actual, expected)
    property_index = FEATURE_CONFIGURATIONS["FS-001"].categorical_columns.index(
        "property_type"
    )
    assert set(encoder.categories_[property_index]) == {
        "Common property",
        "Rare property",
    }
    np.testing.assert_array_equal(original[:, 1:], altered[:, 1:])
    assert np.isfinite(original).all() and np.isfinite(altered).all()
    assert_frame_equal(train, original_train)
    assert_frame_equal(validation, original_validation)


def test_frequency_twenty_is_kept_and_validation_counts_cannot_change_pooling():
    train = _listings(69).assign(
        property_type=["Common property"] * 30
        + ["Exact threshold"] * 20
        + ["Rare property"] * 19
    )
    pipeline = build_preprocessor("FS-001").fit(train)
    _, categorical = _fitted_steps(pipeline)
    encoder = categorical["encoder"]
    property_index = FEATURE_CONFIGURATIONS["FS-001"].categorical_columns.index(
        "property_type"
    )
    names = pipeline.get_feature_names_out()
    assert encoder.infrequent_categories_[property_index].tolist() == ["Rare property"]
    assert "categorical__property_type_Exact threshold" in names
    assert "categorical__property_type_Rare property" not in names

    validation = _listings(80).assign(
        property_type=["Rare property"] * 40 + ["Unseen property"] * 40
    )
    transformed = pipeline.transform(validation)
    props = _column_indices(names, "categorical__property_type_")
    bucket_index = names.tolist().index("categorical__property_type_infrequent_sklearn")

    assert transformed[:, bucket_index].tolist() == [1.0] * 80
    np.testing.assert_array_equal(transformed[:, props].sum(axis=1), np.ones(80))
    assert encoder.infrequent_categories_[property_index].tolist() == ["Rare property"]


def test_unknown_category_without_a_fitted_bucket_gives_all_zeros_for_its_field():
    train = _listings()
    pipeline = build_preprocessor("FS-001").fit(train)
    _, categorical = _fitted_steps(pipeline)
    encoder = categorical["encoder"]
    property_index = FEATURE_CONFIGURATIONS["FS-001"].categorical_columns.index(
        "property_type"
    )
    names = pipeline.get_feature_names_out()

    output = pipeline.transform(_listings(1).assign(property_type="Unseen"))
    assert encoder.infrequent_categories_[property_index] is None
    props = _column_indices(names, "categorical__property_type_")
    rooms = _column_indices(names, "categorical__room_type_")
    np.testing.assert_array_equal(output[:, props], [[0]])
    np.testing.assert_array_equal(output[:, rooms], [[1]])


def test_observed_levels_cannot_duplicate_the_infrequent_output_name():
    literal = "infrequent_sklearn"
    train = _listings().assign(
        property_type=[literal] * 22 + [literal + "_"] * 22 + ["Rare property"] * 6
    )
    pipeline = build_preprocessor("FS-001").fit(train)
    validation = _listings(3).assign(property_type=[literal, literal + "_", "Unseen"])

    names = pipeline.get_feature_names_out().tolist()
    observed = pipeline.transform(validation)
    positions = [
        names.index(f"categorical__property_type_{suffix}")
        for suffix in (literal + "_", literal + "__", literal)
    ]
    assert len(set(names)) == len(names) == observed.shape[1]
    np.testing.assert_array_equal(observed[:, positions], np.eye(3))


def test_all_missing_numeric_columns_and_missing_category_stay_in_the_matrix():
    train = _listings().assign(
        bedrooms=None,
        bathrooms_text=None,
        amenities=None,
        price=None,
        property_type=None,
    )
    pipeline = build_preprocessor("FS-003").fit(train)
    numeric, categorical = _fitted_steps(pipeline)
    schema = FEATURE_CONFIGURATIONS["FS-003"]
    names = pipeline.get_feature_names_out()
    empty_fields = ("bedrooms", "bathroom_count", "amenities_count", "log_price")
    empty_positions = [schema.numeric_columns.index(field) for field in empty_fields]
    np.testing.assert_array_equal(
        numeric["imputer"].statistics_[empty_positions], [0.0] * 4
    )
    np.testing.assert_array_equal(numeric["scaler"].var_[empty_positions], [0.0] * 4)
    np.testing.assert_array_equal(numeric["scaler"].scale_[empty_positions], [1.0] * 4)
    assert all(f"numeric__{name}" in names for name in empty_fields)
    property_index = schema.categorical_columns.index("property_type")
    assert categorical["imputer"].statistics_[property_index] == MISSING_CATEGORY
    assert categorical["encoder"].categories_[property_index].tolist() == [
        MISSING_CATEGORY
    ]
    property_output = names.tolist().index(
        f"categorical__property_type_{MISSING_CATEGORY}"
    )

    observed = _listings(1).assign(
        bedrooms="3", bathrooms_text="2 baths", amenities='["WiFi", "Kitchen"]'
    )
    observed_output = pipeline.transform(observed)
    missing_output = pipeline.transform(train)
    assert np.isfinite(observed_output).all() and np.isfinite(missing_output).all()
    np.testing.assert_allclose(
        observed_output[0, empty_positions], [3, 2, 2, np.log1p(125)]
    )
    np.testing.assert_array_equal(missing_output[:, empty_positions], np.zeros((50, 4)))
    np.testing.assert_array_equal(missing_output[:, property_output], np.ones(50))
    assert observed_output[0, property_output] == 0.0


def test_reserved_missing_token_cannot_alias_an_observed_category():
    pipeline = build_preprocessor("FS-001")
    with pytest.raises(ValueError, match="reserved for missing categories"):
        pipeline.fit(_listings().assign(room_type=MISSING_CATEGORY))


def test_scaled_and_unscaled_share_encoding_and_preserve_legitimate_extremes():
    train = _listings().assign(
        accommodates=["2"] * 25 + ["4"] * 24 + [None],
        maximum_nights=["1125"] * 49 + ["10000"],
    )
    scaled = build_preprocessor("FS-001")
    unscaled = build_preprocessor("FS-001", scale_numeric=False)
    scaled_values = scaled.fit_transform(train)
    unscaled_values = unscaled.fit_transform(train)
    schema = FEATURE_CONFIGURATIONS["FS-001"]
    numeric_count = len(schema.numeric_columns)
    max_position = schema.numeric_columns.index("maximum_nights")

    assert scaled_values.dtype == unscaled_values.dtype == np.float64
    assert isinstance(scaled_values, np.ndarray)
    assert (
        scaled_values.shape
        == unscaled_values.shape
        == (50, len(scaled.get_feature_names_out()))
    )
    np.testing.assert_array_equal(
        scaled.get_feature_names_out(), unscaled.get_feature_names_out()
    )
    assert np.isfinite(scaled_values).all() and np.isfinite(unscaled_values).all()
    assert _fitted_steps(unscaled)[0]["scaler"] == "passthrough"
    assert unscaled_values[-1, max_position] == 10000
    np.testing.assert_allclose(
        scaled_values[:, :numeric_count].mean(axis=0), 0.0, atol=1e-12
    )
    np.testing.assert_array_equal(
        scaled_values[:, numeric_count:], unscaled_values[:, numeric_count:]
    )


def test_clones_and_fresh_pipelines_have_independent_fit_state():
    original = build_preprocessor("FS-002", scale_numeric=False).fit(_listings())
    independent = build_preprocessor("FS-002", scale_numeric=False)
    cloned = clone(original)
    assert cloned.get_params()["features__kw_args"] == {"configuration": "FS-002"}
    assert cloned.get_params()["columns__numeric__scaler"] == "passthrough"
    for fresh in (independent, cloned):
        assert not hasattr(fresh.named_steps["columns"], "transformers_")
        with pytest.raises(NotFittedError):
            fresh.transform(_listings(1))

    cloned.fit(_listings().assign(accommodates="8"))
    old_medians = _fitted_steps(original)[0]["imputer"].statistics_
    new_medians = _fitted_steps(cloned)[0]["imputer"].statistics_
    assert old_medians[0] == 2
    assert new_medians[0] == 8
    assert not hasattr(independent.named_steps["columns"], "transformers_")


@pytest.mark.parametrize("configuration", ("FS-001", "FS-002", "FS-003"))
def test_pipeline_uses_only_the_allowlist_with_raw_training_and_inference(
    configuration,
):
    train = _listings().assign(
        target="forbidden",
        review_scores_rating="4.91",
        number_of_reviews="25",
        estimated_revenue_l365d="1000",
        host_id="123",
        listing_url="https://example.test/123",
        exact_location="synthetic location",
    )
    before = train.copy(deep=True)
    labels = np.tile([0, 1], 25)
    pipeline = build_preprocessor(configuration)
    original = pipeline.fit_transform(train, labels)
    schema = FEATURE_CONFIGURATIONS[configuration]
    engineered = pipeline.named_steps["features"].transform(train)
    changed = train.assign(
        target="different label",
        review_scores_rating="1",
        number_of_reviews="0",
        estimated_revenue_l365d="0",
    )
    fitted_with_changed_exclusions = build_preprocessor(configuration).fit_transform(
        changed, 1 - labels
    )
    inference = _listings(50).loc[:, list(reversed(schema.raw_columns))]

    assert tuple(engineered.columns) == schema.columns
    assert engineered.index.equals(train.index)
    assert all(
        "target" not in name
        and "review" not in name
        and "host_id" not in name
        and "estimated_revenue" not in name
        for name in pipeline.get_feature_names_out()
    )
    assert original.shape[1] == len(pipeline.get_feature_names_out())
    np.testing.assert_array_equal(pipeline.transform(changed), original)
    np.testing.assert_array_equal(fitted_with_changed_exclusions, original)
    np.testing.assert_array_equal(pipeline.transform(inference), original)
    assert_frame_equal(train, before)


def test_unknown_configuration_is_rejected():
    with pytest.raises(ValueError, match="Unknown feature configuration"):
        build_preprocessor("unreviewed")
