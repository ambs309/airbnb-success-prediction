import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.features import FEATURE_CONFIGURATIONS, engineer_features

_STRUCTURAL_NUMERIC = (
    "accommodates",
    "bedrooms",
    "beds",
    "minimum_nights",
    "maximum_nights",
)
_STRUCTURAL_CATEGORICAL = ("room_type", "property_type", "neighbourhood_group_cleansed")
_STRUCTURAL_RAW = _STRUCTURAL_NUMERIC + _STRUCTURAL_CATEGORICAL
_ENGINEERED_RAW = (*_STRUCTURAL_RAW, "bathrooms_text", "amenities")
_ENGINEERED_NUMERIC = (*_STRUCTURAL_NUMERIC, "bathroom_count", "amenities_count")
_ENGINEERED_CATEGORICAL = (*_STRUCTURAL_CATEGORICAL, "bathroom_sharing")


def _raw_rows(size: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "accommodates": "2",
            "bedrooms": "0",
            "beds": "0",
            "minimum_nights": "1",
            "maximum_nights": "365",
            "room_type": "Entire home/apt",
            "property_type": "Entire rental unit",
            "neighbourhood_group_cleansed": "Lisboa",
            "bathrooms_text": "1 bath",
            "amenities": '["Kitchen"]',
            "price": "$125.00",
        },
        index=pd.RangeIndex(size),
    )


@pytest.mark.parametrize(
    ("configuration", "raw_columns", "numeric_columns", "categorical_columns"),
    [
        ("FS-001", _STRUCTURAL_RAW, _STRUCTURAL_NUMERIC, _STRUCTURAL_CATEGORICAL),
        ("FS-002", _ENGINEERED_RAW, _ENGINEERED_NUMERIC, _ENGINEERED_CATEGORICAL),
        (
            "FS-003",
            (*_ENGINEERED_RAW, "price"),
            (*_ENGINEERED_NUMERIC, "log_price"),
            _ENGINEERED_CATEGORICAL,
        ),
    ],
)
def test_configurations_enforce_exact_ordered_allowlists(
    configuration: str,
    raw_columns: tuple[str, ...],
    numeric_columns: tuple[str, ...],
    categorical_columns: tuple[str, ...],
) -> None:
    schema = FEATURE_CONFIGURATIONS[configuration]
    assert schema.raw_columns == raw_columns
    assert schema.numeric_columns == numeric_columns
    assert schema.categorical_columns == categorical_columns
    assert schema.columns == numeric_columns + categorical_columns

    raw = _raw_rows(2).loc[:, list(reversed(raw_columns))]
    output = engineer_features(raw, configuration)

    assert tuple(output.columns) == numeric_columns + categorical_columns
    assert all(
        output[column].dtype == np.dtype("float64") for column in numeric_columns
    )
    assert all(
        output[column].dtype == np.dtype("object") for column in categorical_columns
    )


def test_engineering_preserves_row_order_index_and_input() -> None:
    raw = _raw_rows(4).assign(accommodates=["5", "2", "1", "3"])
    raw.index = pd.Index([40, 2, 40, 17], name="source_row")
    before = raw.copy(deep=True)

    output = engineer_features(raw)

    assert len(output) == len(before)
    assert output.index.identical(before.index)
    assert output["accommodates"].tolist() == [5, 2, 1, 3]
    assert_frame_equal(raw, before)


@pytest.mark.parametrize(
    ("configuration", "column"),
    [("FS-001", "property_type"), ("FS-002", "amenities"), ("FS-003", "price")],
)
def test_missing_required_inputs_are_reported(configuration: str, column: str) -> None:
    with pytest.raises(
        ValueError, match=rf"Missing required inputs for {configuration}: {column}"
    ):
        engineer_features(_raw_rows(1).drop(columns=column), configuration)


def test_ambiguous_columns_and_unknown_configuration_are_reported() -> None:
    frame = _raw_rows(1)
    duplicated = pd.concat([frame, frame[["beds"]]], axis=1)

    with pytest.raises(ValueError, match="unique column names"):
        engineer_features(duplicated)
    with pytest.raises(ValueError, match="Unknown feature configuration"):
        engineer_features(frame, "FS-099")


@pytest.mark.parametrize("configuration", ["FS-001", "FS-002", "FS-003"])
def test_excluded_targets_proxies_and_extra_fields_cannot_influence_output(
    configuration: str,
) -> None:
    raw = _raw_rows(2)
    excluded = (
        "target",
        "review_scores_rating",
        "number_of_reviews",
        "review_scores_accuracy",
        "number_of_reviews_ltm",
        "reviews_per_month",
        "first_review",
        "last_review",
        "rating_missing",
        "estimated_occupancy_l365d",
        "estimated_revenue_l365d",
        "host_is_superhost",
        "id",
        "host_id",
        "listing_url",
        "host_url",
        "name",
        "description",
        "host_about",
        "last_scraped",
        "scrape_id",
        "longitude",
        "latitude",
        "price_quote_price_per_night",
        "availability_365",
        "host_since",
        "host_listings_count",
        "instant_bookable",
        "minimum_minimum_nights",
        "neighbourhood_cleansed",
        "extra_field",
    )
    version_a = raw.assign(**dict.fromkeys(excluded, "unexpected"))
    version_b = raw.assign(**dict.fromkeys(excluded, "changed"))
    expected = engineer_features(raw, configuration)

    assert_frame_equal(engineer_features(version_a, configuration), expected)
    assert_frame_equal(engineer_features(version_b, configuration), expected)


def test_structural_counts_allow_legitimate_zero_and_high_stay_limits() -> None:
    raw = _raw_rows(3).assign(
        minimum_nights=["30", "2e0", "3000"],
        maximum_nights=["7", "4000", "3000"],
        bedrooms=["0.0", "0", "0"],
        beds=[0, 0, 0],
    )

    output = engineer_features(raw, "FS-001")

    assert output["bedrooms"].eq(0).all()
    assert output["beds"].eq(0).all()
    assert output.loc[0, ["minimum_nights", "maximum_nights"]].isna().all()
    assert output["minimum_nights"].iloc[1:].tolist() == [2, 3000]
    assert output["maximum_nights"].iloc[1:].tolist() == [4000, 3000]


def test_invalid_structural_values_become_missing_without_removing_rows() -> None:
    raw = _raw_rows(7).assign(
        accommodates=["0", "1.000000000000000001", "bad", "Inf", "1e9999", "2_0", None],
        bedrooms=["-1", "0.5", "NaN", "-Inf", None, "no beds", "-0.1"],
        beds=[True, "-2", "0.5", "", None, "bed", "-1"],
        minimum_nights=["0", "0", "0", "0", "0", "0", "0"],
    )

    output = engineer_features(raw, "FS-001")

    assert len(output) == 7
    assert (
        output[["accommodates", "bedrooms", "beds", "minimum_nights"]]
        .isna()
        .all()
        .all()
    )
    assert output["maximum_nights"].eq(365).all()


def test_categories_keep_spelling_and_use_nan_for_blank_or_nonstring_values() -> None:
    raw = _raw_rows(4).assign(room_type=["Future category", "  ", 3, pd.NA])

    output = engineer_features(raw, "FS-001")

    assert output["room_type"].iloc[0] == "Future category"
    assert all(np.isnan(value) for value in output["room_type"].iloc[1:])


def test_bathrooms_and_amenities_produce_only_derived_numeric_and_privacy_values() -> (
    None
):
    raw = _raw_rows(7).assign(
        bathrooms_text=[
            "1 bath",
            "1.5 private baths",
            "Shared half-bath",
            "Half bath",
            "2 shared bathrooms",
            None,
            "unknown layout",
        ],
        amenities=[
            '["Wifi", "TV"]',
            "[]",
            None,
            "broken",
            '["Wifi", 7]',
            '"Wifi"',
            "{}",
        ],
    )

    output = engineer_features(raw)

    np.testing.assert_allclose(
        output["bathroom_count"], [1, 1.5, 0.5, 0.5, 2, np.nan, np.nan]
    )
    assert output["bathroom_sharing"].iloc[:5].tolist() == [
        "Sharing unspecified",
        "Private",
        "Shared",
        "Sharing unspecified",
        "Shared",
    ]
    assert all(np.isnan(value) for value in output["bathroom_sharing"].iloc[5:])
    np.testing.assert_allclose(
        output["amenities_count"], [2, 0, np.nan, np.nan, np.nan, np.nan, np.nan]
    )
    assert "bathrooms_text" not in output and "amenities" not in output


def test_price_requires_positive_valid_amounts_and_emits_log1p() -> None:
    raw = _raw_rows(7).assign(
        price=[
            "$1,234.56",
            "$2.50",
            "$0.00",
            "-$2.00",
            "$1,2.50",
            "$" + "9" * 400 + ".00",
            None,
        ],
        price_quote_price_per_night="$50.00",
    )

    output = engineer_features(raw, "FS-003")

    np.testing.assert_allclose(
        output["log_price"], [np.log1p(1234.56), np.log1p(2.5), *([np.nan] * 5)]
    )
    assert "price" not in output and "price_missing" not in output
