import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.profiling import profile_training_features


def test_training_inventory_is_ordered_and_contains_only_aggregates():
    train = pd.DataFrame(
        {
            "host_id": ["001", "002", "002"],
            "host_profile_id": ["001", "002", "002"],
            "description": ["synthetic-private-excerpt", None, None],
            "room_type": ["example room", None, "example room"],
            "calendar_updated": [None, None, None],
            "review_scores_rating": ["4.9", None, "4.5"],
            "number_of_reviews": ["10", "0", "3"],
            "reviews_per_month": ["1.5", None, "2"],
        },
        dtype="string",
    )
    original = train.copy(deep=True)

    inventory = profile_training_features(train)

    assert inventory["column"].tolist() == train.columns.tolist()
    assert_frame_equal(train, original)
    assert "synthetic-private-excerpt" not in inventory.to_csv(index=False)
    assert "example room" not in inventory.to_csv(index=False)
    assert "001" not in inventory.to_csv(index=False)

    fields = inventory.set_index("column")
    assert fields.loc["description", "missing_count"] == 2
    assert fields.loc["description", "missing_pct"] == pytest.approx(200 / 3)
    assert fields.loc["description", "unique_count"] == 1
    assert fields.loc["description", "investigation_status"] == "review_privacy"
    assert (
        "exact training match with host_profile_id"
        in fields.loc["host_id", "quality_issues"]
    )
    assert (
        "constant among nonmissing values" in fields.loc["room_type", "quality_issues"]
    )
    assert fields.loc["calendar_updated", "quality_issues"] == "all values missing"
    assert fields.loc["calendar_updated", "logical_type"] == "undetermined"
    assert (
        fields.loc["review_scores_rating", "investigation_status"]
        == "prohibited_predictor"
    )
    assert (
        fields.loc["number_of_reviews", "investigation_status"]
        == "prohibited_predictor"
    )
    assert (
        fields.loc["reviews_per_month", "investigation_status"]
        == "review_outcome_provenance"
    )


def test_profile_recognizes_csv_formats_without_converting_data():
    train = pd.DataFrame(
        {
            "price": ["$1,229.50", "€79,10", None],
            "host_response_rate": ["98%", "100%", None],
            "host_acceptance_rate": ["98%", "unknown", None],
            "has_availability": ["t", "f", None],
            "instant_bookable": ["true", "0", None],
            "host_identity_verified": ["yes", "invalid", None],
            "bedrooms": ["1", "3", None],
            "last_scraped": ["2026-02-01T12:15:00Z", "2026-02-03 15:10:05", None],
            "calendar_last_scraped": ["2026-02-01", "2026-02-02", None],
            "amenities": ['["synthetic-α"]', '[\n"synthetic-β"\n]', None],
            "name": ["listing name", " ", None],
        },
        dtype="string",
    )

    fields = profile_training_features(train).set_index("column")

    assert fields.loc["price", "logical_type"] == "currency_text"
    assert fields.loc["host_response_rate", "logical_type"] == "percentage_text"
    assert (
        "percentage representation needs validation"
        in fields.loc["host_acceptance_rate", "quality_issues"]
    )
    assert "Boolean encoding t/f" in fields.loc["has_availability", "quality_issues"]
    assert "mixed Boolean encodings" in fields.loc["instant_bookable", "quality_issues"]
    assert (
        "unexpected Boolean representation"
        in fields.loc["host_identity_verified", "quality_issues"]
    )
    assert fields.loc["bedrooms", "storage_dtype"] == "string"
    assert fields.loc["bedrooms", "logical_type"] == "integer"
    assert "numeric values stored as text" in fields.loc["bedrooms", "quality_issues"]
    assert fields.loc["last_scraped", "logical_type"] == "iso_datetime_text"
    assert fields.loc["calendar_last_scraped", "logical_type"] == "iso_date_text"
    assert fields.loc["amenities", "logical_type"] == "list_like_text"
    assert "blank-looking values stored as text" in fields.loc["name", "quality_issues"]


def test_category_structure_and_provisional_checks():
    train = pd.DataFrame(
        {
            "property_type": [f"category {i}" for i in range(50)],
            "host_is_superhost": ["f"] * 50,
            "availability_90": ["40"] * 50,
            "estimated_revenue_l365d": ["108.00"] * 50,
        },
        dtype="string",
    )

    fields = profile_training_features(train).set_index("column")

    assert fields.loc["property_type", "unique_count"] == 50
    assert "high-cardinality category" in fields.loc["property_type", "quality_issues"]
    assert fields.loc["property_type", "investigation_status"] == "review_candidate"
    assert (
        fields.loc["host_is_superhost", "investigation_status"]
        == "review_outcome_provenance"
    )
    assert (
        fields.loc["availability_90", "investigation_status"]
        == "review_snapshot_timing"
    )
    assert (
        fields.loc["estimated_revenue_l365d", "semantic_category"]
        == "outcome_estimates"
    )


@pytest.mark.parametrize(
    "frame", [pd.DataFrame(), pd.DataFrame([[1, 2]], columns=["x", "x"])]
)
def test_inventory_rejects_empty_or_ambiguous_frames(frame):
    with pytest.raises(ValueError, match="requires"):
        profile_training_features(frame)
