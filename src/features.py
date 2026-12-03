"""Build the approved predictors with deterministic, row-local transformations."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import partial
from math import isfinite
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.parsing import count_amenities, parse_bathrooms, parse_price


@dataclass(frozen=True)
class FeatureConfiguration:
    """Required raw columns and ordered numerical and categorical outputs."""

    raw_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def columns(self) -> tuple[str, ...]:
        return self.numeric_columns + self.categorical_columns


_STRUCTURAL_MINIMUMS = {
    "accommodates": 1,
    "bedrooms": 0,
    "beds": 0,
    "minimum_nights": 1,
    "maximum_nights": 1,
}
_STRUCTURAL_NUMERIC = tuple(_STRUCTURAL_MINIMUMS)
_STRUCTURAL_CATEGORICAL = ("room_type", "property_type", "neighbourhood_group_cleansed")
_STRUCTURAL_RAW = _STRUCTURAL_NUMERIC + _STRUCTURAL_CATEGORICAL
_ENGINEERED_RAW = (*_STRUCTURAL_RAW, "bathrooms_text", "amenities")
_ENGINEERED_NUMERIC = (*_STRUCTURAL_NUMERIC, "bathroom_count", "amenities_count")
_ENGINEERED_CATEGORICAL = (*_STRUCTURAL_CATEGORICAL, "bathroom_sharing")

FEATURE_CONFIGURATIONS: Mapping[str, FeatureConfiguration] = MappingProxyType(
    {
        "FS-001": FeatureConfiguration(
            _STRUCTURAL_RAW, _STRUCTURAL_NUMERIC, _STRUCTURAL_CATEGORICAL
        ),
        "FS-002": FeatureConfiguration(
            _ENGINEERED_RAW, _ENGINEERED_NUMERIC, _ENGINEERED_CATEGORICAL
        ),
        "FS-003": FeatureConfiguration(
            (*_ENGINEERED_RAW, "price"),
            (*_ENGINEERED_NUMERIC, "log_price"),
            _ENGINEERED_CATEGORICAL,
        ),
    }
)


def _count_from_text(text: str, minimum: int) -> float:
    if "_" in text:
        return np.nan
    try:
        amount = Decimal(text)
    except InvalidOperation:
        return np.nan
    if (
        not amount.is_finite()
        or amount < minimum
        or amount != amount.to_integral_value()
    ):
        return np.nan
    value = float(amount)
    return value if isfinite(value) else np.nan


def _category_values(values: pd.Series) -> pd.Series:
    categories = values.map(
        lambda value: value if isinstance(value, str) and value.strip() else np.nan
    ).astype("object")
    return categories.where(categories.notna(), np.nan)


def engineer_features(
    frame: pd.DataFrame, configuration: str = "FS-002"
) -> pd.DataFrame:
    """Return approved predictors in schema order and preserve the input index.

    Structural counts require finite whole numbers and their respective minimums.
    Invalid values and conflicting stay limits become missing. Valid category
    strings retain their original spelling. Blank or nonstring categories become
    missing. Raw descriptions, review fields and identifiers cannot reach the
    output. The same row-local rules apply to training and future raw input.
    """
    if configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration!r}.")
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Feature input must be a DataFrame with unique column names.")
    schema = FEATURE_CONFIGURATIONS[configuration]
    missing = [name for name in schema.raw_columns if name not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required inputs for {configuration}: {', '.join(missing)}."
        )

    raw = frame.loc[:, list(schema.raw_columns)]
    output = pd.DataFrame(index=raw.index)
    for column, minimum in _STRUCTURAL_MINIMUMS.items():
        counts = (
            raw[column]
            .astype("string")
            .map(partial(_count_from_text, minimum=minimum), na_action="ignore")
        )
        output[column] = counts.astype("Float64").astype("float64")

    stay_columns = ["minimum_nights", "maximum_nights"]
    conflicts = output["minimum_nights"].gt(output["maximum_nights"])
    output.loc[conflicts, stay_columns] = np.nan

    for column in _STRUCTURAL_CATEGORICAL:
        output[column] = _category_values(raw[column])
    if "bathrooms_text" in schema.raw_columns:
        count, sharing = parse_bathrooms(raw["bathrooms_text"])
        output["bathroom_count"] = count.astype("float64")
        output["bathroom_sharing"] = _category_values(sharing)
        output["amenities_count"] = (
            raw["amenities"].map(count_amenities).astype("float64")
        )
    if "price" in schema.raw_columns:
        amount = parse_price(raw["price"])
        output["log_price"] = np.log1p(amount.where(amount.gt(0)).astype("float64"))
    return output.loc[:, list(schema.columns)]
