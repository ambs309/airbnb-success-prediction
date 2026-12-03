"""Fit and apply the project's review-based recommendation rule."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite

import numpy as np
import pandas as pd

RATING_COLUMN = "review_scores_rating"
REVIEWS_COLUMN = "number_of_reviews"
MIN_RATING = 1
MAX_RATING = 5


@dataclass(frozen=True)
class TargetThresholds:
    """Immutable rating Q3 and review-count Q2 estimated on training rows."""

    rating_q3: float
    reviews_q2: float

    def __post_init__(self) -> None:
        if (
            not isfinite(self.rating_q3)
            or not MIN_RATING <= self.rating_q3 <= MAX_RATING
        ):
            raise ValueError("The rating threshold must be between 1 and 5 stars.")
        if not isfinite(self.reviews_q2) or self.reviews_q2 < 0:
            raise ValueError(
                "The review-count threshold must be finite and nonnegative."
            )


def _read_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    raw = frame[column]
    values = pd.to_numeric(raw.astype("string"), errors="coerce")
    invalid = raw.notna() & (values.isna() | ~np.isfinite(values) | values.lt(0))
    if invalid.any():
        raise ValueError(
            f"{column} contains invalid values. Expected finite nonnegative numbers."
        )
    return values


def _is_whole_count(text: str) -> bool:
    try:
        value = Decimal(text)
    except InvalidOperation:
        return False
    return value.is_finite() and value >= 0 and value == value.to_integral_value()


def _target_sources(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if not frame.columns.is_unique:
        raise ValueError("Target source data must have unique column names.")
    missing_columns = [
        column for column in (RATING_COLUMN, REVIEWS_COLUMN) if column not in frame
    ]
    if missing_columns:
        raise ValueError(
            f"Missing target source columns: {', '.join(missing_columns)}."
        )

    ratings = _read_numeric(frame, RATING_COLUMN)
    rating_text = frame[RATING_COLUMN].dropna().astype("string")
    if any(not MIN_RATING <= Decimal(text) <= MAX_RATING for text in rating_text):
        raise ValueError(f"{RATING_COLUMN} must be between 1 and 5 stars when present.")
    reviews = _read_numeric(frame, REVIEWS_COLUMN)
    count_text = frame[REVIEWS_COLUMN].astype("string")
    if reviews.isna().any() or not all(map(_is_whole_count, count_text)):
        raise ValueError(f"{REVIEWS_COLUMN} must contain a whole count for every row.")
    return ratings, reviews


def fit_target_thresholds(train_df: pd.DataFrame) -> TargetThresholds:
    """Estimate both cutoffs on the supplied training partition after splitting."""
    ratings, reviews = _target_sources(train_df)
    if train_df.empty:
        raise ValueError("Training data must contain at least one observation.")
    if not ratings.notna().any():
        raise ValueError(
            f"Training data must contain at least one observed {RATING_COLUMN}."
        )
    return TargetThresholds(
        rating_q3=float(ratings.quantile(0.75, interpolation="linear")),
        reviews_q2=float(reviews.quantile(0.50, interpolation="linear")),
    )


def _criteria(
    ratings: pd.Series, reviews: pd.Series, thresholds: TargetThresholds
) -> tuple[pd.Series, pd.Series]:
    return ratings.ge(thresholds.rating_q3).fillna(False), reviews.ge(
        thresholds.reviews_q2
    )


def assign_target(frame: pd.DataFrame, thresholds: TargetThresholds) -> pd.Series:
    """Apply fixed inclusive cutoffs and return binary labels on the input index."""
    ratings, reviews = _target_sources(frame)
    meets_rating, meets_reviews = _criteria(ratings, reviews, thresholds)
    return (meets_rating & meets_reviews).astype("int8").rename("target")


def summarize_training_target(
    train_df: pd.DataFrame, thresholds: TargetThresholds
) -> dict[str, int | float | None]:
    """Report training-only class frequencies, criteria counts and exact cutoff ties."""
    rows = len(train_df)
    if rows == 0:
        raise ValueError("Training data must contain at least one observation.")
    ratings, reviews = _target_sources(train_df)
    meets_rating, meets_reviews = _criteria(ratings, reviews, thresholds)
    meets_both = meets_rating & meets_reviews
    at_rating_cutoff = ratings.eq(thresholds.rating_q3).fillna(False)
    at_reviews_cutoff = reviews.eq(thresholds.reviews_q2)
    class_1 = int(meets_both.sum())
    class_0 = rows - class_1
    minority = min(class_0, class_1)

    return {
        "training_rows": rows,
        "class_0": class_0,
        "class_1": class_1,
        "class_0_fraction": class_0 / rows,
        "class_1_fraction": class_1 / rows,
        "majority_to_minority_ratio": max(class_0, class_1) / minority
        if minority
        else None,
        "missing_ratings": int(ratings.isna().sum()),
        "zero_reviews": int(reviews.eq(0).sum()),
        "meets_rating": int(meets_rating.sum()),
        "meets_reviews": int(meets_reviews.sum()),
        "meets_both": class_1,
        "at_rating_cutoff": int(at_rating_cutoff.sum()),
        "at_reviews_cutoff": int(at_reviews_cutoff.sum()),
        "at_both_cutoffs": int((at_rating_cutoff & at_reviews_cutoff).sum()),
        "positive_at_rating_cutoff": int((meets_both & at_rating_cutoff).sum()),
        "positive_at_reviews_cutoff": int((meets_both & at_reviews_cutoff).sum()),
        "positives_at_any_cutoff": int(
            (meets_both & (at_rating_cutoff | at_reviews_cutoff)).sum()
        ),
    }
