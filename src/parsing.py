"""Deterministic parsers shared by exploratory analysis and features."""

import json

import numpy as np
import pandas as pd

_PRICE_FORMAT = r"(?:-?\$|\$-)(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)\.[0-9]{2}"
_BATHROOM_COUNT = (
    r"(?P<count>[0-9]+(?:\.[0-9]+)?)\s+"
    r"(?:(?P<privacy>shared|private)\s+)?bath(?:s|rooms?)?"
)
_HALF_BATH = r"(?:(?P<privacy>shared|private)\s+)?half[- ]bath"


def parse_finite_numbers(values: pd.Series) -> pd.Series:
    """Return finite numeric values with invalid or missing values left missing."""
    numeric = pd.to_numeric(values.astype("string"), errors="coerce").astype("Float64")
    return numeric.where(np.isfinite(numeric))


def parse_price(values: pd.Series) -> pd.Series:
    """Parse the export's dollar-marked amounts with exactly two decimal places.

    Groups after a thousands comma contain three digits. An optional minus may
    appear directly before or after the dollar mark. Missing and malformed
    amounts remain missing. The symbol is an export convention and establishes
    no transaction currency.
    """
    text = values.astype("string")
    formatted = text.where(text.str.fullmatch(_PRICE_FORMAT, na=False))
    return parse_finite_numbers(formatted.str.replace(r"[$,]", "", regex=True))


def parse_bathrooms(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return a bathroom count and its sharing status from supported descriptions."""
    normalized = values.astype("string").str.strip().str.casefold()
    counts = normalized.str.extract(rf"^{_BATHROOM_COUNT}$")
    halves = normalized.str.extract(rf"^{_HALF_BATH}$")
    half_matches = normalized.str.fullmatch(_HALF_BATH, na=False)
    amount = parse_finite_numbers(counts["count"]).mask(half_matches, 0.5)
    privacy = counts["privacy"].fillna(halves["privacy"]).str.capitalize()
    privacy = privacy.fillna("Sharing unspecified").where(amount.notna())
    return amount, privacy


def count_amenities(text: str) -> float:
    """Count items in a JSON string array and return missing for invalid input."""
    try:
        values = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return np.nan
    if not isinstance(values, list) or not all(
        isinstance(value, str) for value in values
    ):
        return np.nan
    return len(values)
