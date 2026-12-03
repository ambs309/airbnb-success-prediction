import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.target import (
    TargetThresholds,
    assign_target,
    fit_target_thresholds,
    summarize_training_target,
)


def test_linear_quantiles_include_zero_counts_and_skip_missing_ratings() -> None:
    train = pd.DataFrame(
        {
            "review_scores_rating": ["3", "4", None, "5"],
            "number_of_reviews": ["0", "0", "3", "7"],
        }
    )
    original = train.copy()

    assert fit_target_thresholds(train) == TargetThresholds(
        rating_q3=4.5, reviews_q2=1.5
    )
    assert_frame_equal(train, original)


def test_inclusive_rule_preserves_index_and_assigns_zero_to_missing_ratings() -> None:
    rows = pd.DataFrame(
        {
            "review_scores_rating": [4.5, 5, 4.49, None, 4.5, 5],
            "number_of_reviews": [2, 1, 7, 9, 3, 2],
        },
        index=[101, 105, 121, 145, 180, 191],
    )

    labels = assign_target(rows, TargetThresholds(rating_q3=4.5, reviews_q2=2))

    expected = pd.Series(
        [1, 0, 0, 0, 1, 1], index=rows.index, dtype="int8", name="target"
    )
    assert_series_equal(labels, expected)


def test_summary_counts_both_criteria_and_ties_without_double_counting() -> None:
    train = pd.DataFrame(
        {
            "review_scores_rating": [4.5, 5, 4, None, 4.5, 5],
            "number_of_reviews": [2, 1, 2, 0, 3, 2],
        }
    )

    summary = summarize_training_target(
        train, TargetThresholds(rating_q3=4.5, reviews_q2=2)
    )

    assert summary == {
        "training_rows": 6,
        "class_0": 3,
        "class_1": 3,
        "class_0_fraction": 0.5,
        "class_1_fraction": 0.5,
        "majority_to_minority_ratio": 1,
        "missing_ratings": 1,
        "zero_reviews": 1,
        "meets_rating": 4,
        "meets_reviews": 4,
        "meets_both": 3,
        "at_rating_cutoff": 2,
        "at_reviews_cutoff": 3,
        "at_both_cutoffs": 1,
        "positive_at_rating_cutoff": 2,
        "positive_at_reviews_cutoff": 2,
        "positives_at_any_cutoff": 3,
    }


def test_single_class_has_no_finite_majority_to_minority_ratio() -> None:
    train = pd.DataFrame({"review_scores_rating": [5], "number_of_reviews": [8]})
    summary = summarize_training_target(train, fit_target_thresholds(train))

    assert summary["class_0"] == 0
    assert summary["class_1"] == 1
    assert summary["majority_to_minority_ratio"] is None


@pytest.mark.parametrize("column", ["review_scores_rating", "number_of_reviews"])
def test_missing_source_columns_are_reported(column: str) -> None:
    train = pd.DataFrame({"review_scores_rating": [4.5], "number_of_reviews": [3]})

    with pytest.raises(ValueError, match=column):
        fit_target_thresholds(train.drop(columns=column))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("review_scores_rating", "unparseable"),
        ("review_scores_rating", "NaN"),
        ("review_scores_rating", float("inf")),
        ("review_scores_rating", -1),
        ("review_scores_rating", "0.99"),
        ("review_scores_rating", "0.999999999999999999"),
        ("review_scores_rating", 5.01),
        ("review_scores_rating", "5.000000000000000001"),
        ("review_scores_rating", True),
        ("number_of_reviews", None),
        ("number_of_reviews", "2.5"),
        ("number_of_reviews", "1.0000000000000001"),
        ("number_of_reviews", "1e-1000"),
        ("number_of_reviews", float("inf")),
        ("number_of_reviews", -1),
        ("number_of_reviews", True),
    ],
)
def test_invalid_source_values_are_rejected(column: str, value: object) -> None:
    train = pd.DataFrame({"review_scores_rating": [4.5], "number_of_reviews": [3]})
    train[column] = [value]

    with pytest.raises(ValueError, match=column):
        fit_target_thresholds(train)
    with pytest.raises(ValueError, match=column):
        assign_target(train, TargetThresholds(rating_q3=4.5, reviews_q2=2))


def test_training_requires_at_least_one_observed_rating() -> None:
    train = pd.DataFrame(
        {"review_scores_rating": [None, None], "number_of_reviews": [0, 0]}
    )

    with pytest.raises(ValueError, match="at least one observed review_scores_rating"):
        fit_target_thresholds(train)


def test_exact_whole_counts_allow_decimal_and_exponent_formats() -> None:
    train = pd.DataFrame(
        {"review_scores_rating": [5, 5, 5], "number_of_reviews": ["0", "25.0", "3e1"]}
    )

    assert fit_target_thresholds(train) == TargetThresholds(5, 25)


def test_training_cannot_be_empty() -> None:
    train = pd.DataFrame(columns=["review_scores_rating", "number_of_reviews"])

    with pytest.raises(ValueError, match="at least one observation"):
        fit_target_thresholds(train)


@pytest.mark.parametrize(
    "thresholds",
    [(float("nan"), 2), (0.99, 2), (5.01, 2), (4.5, -1), (4.5, float("inf"))],
)
def test_invalid_fixed_thresholds_are_rejected(thresholds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="threshold"):
        TargetThresholds(*thresholds)


def test_rating_domain_accepts_both_star_boundaries() -> None:
    train = pd.DataFrame(
        {"review_scores_rating": ["1", "5"], "number_of_reviews": [0, 2]}
    )

    assert fit_target_thresholds(train) == TargetThresholds(4, 1)
    assert assign_target(train, TargetThresholds(1, 0)).tolist() == [1, 1]
    assert assign_target(train, TargetThresholds(5, 0)).tolist() == [0, 1]


def test_changed_held_out_values_cannot_change_training_thresholds() -> None:
    from src.data_loader import split_listings

    listings = pd.DataFrame(
        {
            "id": range(1, 11),
            "review_scores_rating": [3.2, 4.4, 3.8, 4.2, 3.5, 4.7, 4.6, 4.1, 4.3, 3.3],
            "number_of_reviews": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )
    train, held_out = split_listings(listings)
    thresholds = fit_target_thresholds(train)
    changed = listings.copy()
    held_out_rows = changed["id"].isin(held_out["id"])
    changed.loc[held_out_rows, "review_scores_rating"] = 5.0
    changed.loc[held_out_rows, "number_of_reviews"] = 5000

    changed_train, changed_held_out = split_listings(changed)

    assert_frame_equal(changed_train, train)
    assert fit_target_thresholds(changed_train) == thresholds
    assert assign_target(changed_held_out, thresholds).tolist() == [1, 1]
