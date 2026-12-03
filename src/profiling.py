"""Summarize training column formats, data quality and availability risks."""

import pandas as pd

_COLUMN_GROUPS = {
    "property_characteristics": (
        "property_type",
        "room_type",
        "accommodates",
        "bathrooms",
        "bathrooms_text",
        "bedrooms",
        "beds",
        "amenities",
    ),
    "listing_characteristics": (
        "minimum_nights",
        "maximum_nights",
        "minimum_minimum_nights",
        "maximum_minimum_nights",
        "minimum_maximum_nights",
        "maximum_maximum_nights",
        "minimum_nights_avg_ntm",
        "maximum_nights_avg_ntm",
        "instant_bookable",
    ),
    "pricing": (
        "price",
        "price_quote_checkin_date",
        "price_quote_checkout_date",
        "price_quote_total_price",
        "price_quote_price_per_night",
        "price_quote_raw",
    ),
    "geography": (
        "neighbourhood",
        "neighbourhood_cleansed",
        "neighbourhood_group_cleansed",
        "latitude",
        "longitude",
    ),
    "host_characteristics": (
        "hosts_time_as_user_years",
        "hosts_time_as_user_months",
        "hosts_time_as_host_years",
        "hosts_time_as_host_months",
        "host_location",
        "host_response_time",
        "host_response_rate",
        "host_acceptance_rate",
        "host_is_superhost",
        "host_neighbourhood",
        "host_listings_count",
        "host_total_listings_count",
        "host_verifications",
        "host_has_profile_pic",
        "host_identity_verified",
        "calculated_host_listings_count",
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
    ),
    "availability": (
        "has_availability",
        "availability_30",
        "availability_60",
        "availability_90",
        "availability_365",
        "availability_eoy",
    ),
    "review_related": (
        "number_of_reviews",
        "number_of_reviews_ltm",
        "number_of_reviews_l30d",
        "number_of_reviews_ly",
        "first_review",
        "last_review",
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
        "reviews_per_month",
    ),
    "outcome_estimates": ("estimated_occupancy_l365d", "estimated_revenue_l365d"),
    "identifiers": (
        "id",
        "listing_url",
        "picture_url",
        "host_id",
        "host_url",
        "host_profile_id",
        "host_profile_url",
        "host_thumbnail_url",
        "host_picture_url",
        "license",
    ),
    "metadata": ("scrape_id", "source"),
    "temporal": (
        "last_scraped",
        "host_since",
        "calendar_updated",
        "calendar_last_scraped",
    ),
    "free_text": (
        "name",
        "description",
        "neighborhood_overview",
        "host_name",
        "host_about",
    ),
}
_GROUP_BY_COLUMN = {
    column: group for group, columns in _COLUMN_GROUPS.items() for column in columns
}
_TARGET_INPUTS = {"review_scores_rating", "number_of_reviews"}
_BOOLEAN_COLUMNS = {
    "host_is_superhost",
    "host_has_profile_pic",
    "host_identity_verified",
    "has_availability",
    "instant_bookable",
}
_PERCENTAGE_COLUMNS = {"host_response_rate", "host_acceptance_rate"}
_CATEGORICAL_COLUMNS = {
    "source",
    "host_location",
    "host_response_time",
    "host_neighbourhood",
    "neighbourhood",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "property_type",
    "room_type",
    "bathrooms_text",
}
_RELATED_FIELDS = (
    ("host_id", "host_profile_id"),
    ("host_url", "host_profile_url"),
    ("host_listings_count", "host_total_listings_count"),
    ("host_listings_count", "calculated_host_listings_count"),
    ("hosts_time_as_user_years", "hosts_time_as_user_months"),
    ("hosts_time_as_host_years", "hosts_time_as_host_months"),
    ("neighbourhood", "neighbourhood_cleansed"),
    ("bathrooms", "bathrooms_text"),
    ("price", "price_quote_price_per_night"),
    ("minimum_nights", "minimum_minimum_nights"),
    ("maximum_nights", "maximum_maximum_nights"),
    ("availability_365", "availability_eoy"),
    ("number_of_reviews_ltm", "number_of_reviews_ly"),
    ("last_scraped", "calendar_last_scraped"),
)
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_CURRENCY_AMOUNT = r"[+-]?(?:[0-9]+(?:[ ,.\u00a0][0-9]+)*|[.,][0-9]+)"
_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_DATETIME = (
    rf"{_DATE}[ T][0-9]{{2}}:[0-9]{{2}}(?::[0-9]{{2}}(?:\.[0-9]+)?)?"
    r"(?:Z|[+-][0-9]{2}:?[0-9]{2})?"
)
_BOOLEAN_FORMATS = {
    "t/f": {"t", "f"},
    "true/false": {"true", "false"},
    "yes/no": {"yes", "no"},
    "0/1": {"0", "1"},
}
_PATTERNS = (
    ("percentage_text", rf"{_NUMBER}\s*%", "percentage sign stored in text"),
    (
        "currency_text",
        rf"(?:[$€£]\s*{_CURRENCY_AMOUNT}|{_CURRENCY_AMOUNT}\s*[$€£])",
        "currency symbol stored in text",
    ),
    ("iso_date_text", _DATE, ""),
    ("iso_datetime_text", _DATETIME, ""),
    ("integer", r"[+-]?[0-9]+", ""),
    ("number", _NUMBER, ""),
)
_HIGH_CARDINALITY_COUNT = 50


def _column_type(column: str, values: pd.Series) -> tuple[str, str]:
    """Infer a logical format without converting or reporting field values."""
    if values.empty:
        return "undetermined", ""
    if _GROUP_BY_COLUMN.get(column) == "identifiers" or column == "scrape_id":
        return "identifier", ""
    if _GROUP_BY_COLUMN.get(column) == "free_text" or column == "price_quote_raw":
        return "text", ""

    text = values.astype("string").str.strip()
    if column in _BOOLEAN_COLUMNS:
        tokens = set(text.str.casefold())
        if not tokens <= set().union(*_BOOLEAN_FORMATS.values()):
            return "text", "unexpected Boolean representation"
        formats = [
            name for name, members in _BOOLEAN_FORMATS.items() if tokens & members
        ]
        if len(formats) == 1:
            return "boolean", f"Boolean encoding {formats[0]}"
        return "boolean", "mixed Boolean encodings"

    for logical_type, pattern, issue in _PATTERNS:
        if text.str.fullmatch(pattern).all():
            if logical_type in {
                "integer",
                "number",
            } and not pd.api.types.is_numeric_dtype(values.dtype):
                issue = "numeric values stored as text"
            return logical_type, issue

    if (
        column in {"amenities", "host_verifications"}
        and text.str.fullmatch(r"(?s)\[.*\]").all()
    ):
        return "list_like_text", "list-like text representation needs validation"
    if column in _PERCENTAGE_COLUMNS:
        return "text", "percentage representation needs validation"
    if column in _CATEGORICAL_COLUMNS:
        return "category", ""
    return "text", ""


def _leakage_assessment(column: str, group: str) -> tuple[str, str]:
    if column in _TARGET_INPUTS:
        return "Direct input to the recommendation label", "prohibited_predictor"
    if group == "review_related":
        return "Observed reviews may proxy the label", "review_outcome_provenance"
    if group == "outcome_estimates":
        return (
            "Estimated listing outcome with unverified inputs",
            "review_outcome_provenance",
        )
    if column == "host_is_superhost":
        return (
            "Host status may reflect prior ratings and activity",
            "review_outcome_provenance",
        )
    if group == "identifiers" or column == "scrape_id":
        return (
            "May identify a listing, host, or scrape",
            "review_privacy_and_dependency",
        )
    if group == "free_text" or column in {
        "host_location",
        "host_neighbourhood",
        "latitude",
        "longitude",
        "price_quote_raw",
    }:
        return (
            "May contain identifying information or references to listing outcomes",
            "review_privacy",
        )
    if group == "availability":
        return (
            "Calendar snapshot may encode reservations and host blocks",
            "review_snapshot_timing",
        )
    if group in {"temporal", "host_characteristics", "metadata"} or column.startswith(
        "price_quote_"
    ):
        return (
            "Availability at prediction time requires verification",
            "review_snapshot_timing",
        )
    return (
        "Check provenance and availability at the intended prediction time",
        "review_candidate",
    )


def _related_field_issues(train_df: pd.DataFrame) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = {}
    for left, right in _RELATED_FIELDS:
        if left not in train_df or right not in train_df:
            continue
        has_values = train_df[left].notna().any() and train_df[right].notna().any()
        relationship = (
            "exact training match with"
            if has_values and train_df[left].equals(train_df[right])
            else "review semantic overlap with"
        )
        issues.setdefault(left, []).append(f"{relationship} {right}")
        issues.setdefault(right, []).append(f"{relationship} {left}")
    return issues


def profile_training_features(train_df: pd.DataFrame) -> pd.DataFrame:
    """Return one aggregate record per training column, in input column order.

    Unique counts exclude missing values. Logical types describe observed
    lexemes. Investigation statuses are provisional except for the two
    mandatory target-input exclusions. The input is left unchanged.
    """
    if train_df.empty:
        raise ValueError("Training feature profiling requires rows and columns.")
    if not train_df.columns.is_unique or not all(
        isinstance(name, str) for name in train_df.columns
    ):
        raise ValueError(
            "Training feature profiling requires distinct string column names."
        )

    related_issues = _related_field_issues(train_df)
    records = []
    for column, series in train_df.items():
        present = series.dropna()
        missing_count = len(series) - len(present)
        unique_count = present.nunique()
        group = _GROUP_BY_COLUMN.get(column, "unclassified")
        logical_type, formatting_issue = _column_type(column, present)
        concern, status = _leakage_assessment(column, group)

        issues = []
        if present.empty:
            issues.append("all values missing")
        elif unique_count == 1:
            issues.append("constant among nonmissing values")
        if logical_type == "category" and unique_count >= _HIGH_CARDINALITY_COUNT:
            issues.append("high-cardinality category")
        if formatting_issue:
            issues.append(formatting_issue)
        if present.astype("string").str.fullmatch(r"\s*").any():
            issues.append("blank-looking values stored as text")
        issues.extend(related_issues.get(column, ()))

        records.append(
            {
                "column": column,
                "storage_dtype": str(series.dtype),
                "logical_type": logical_type,
                "missing_count": missing_count,
                "missing_pct": 100 * missing_count / len(series),
                "unique_count": unique_count,
                "semantic_category": group,
                "quality_issues": " | ".join(issues),
                "leakage_concern": concern,
                "investigation_status": status,
            }
        )

    return pd.DataFrame.from_records(records)
