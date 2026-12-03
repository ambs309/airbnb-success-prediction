from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.eda import (
    exploratory_numeric,
    parse_price,
    plot_numeric_distributions,
    plot_price_distribution,
)


def test_price_parser_preserves_index_and_handles_thousands_and_sign() -> None:
    raw = pd.Series(
        ["$0.00", "$10.50", "$1,234.56", "$10000.25", "-$25.00", "$-2.00", None],
        index=range(5, 12),
        name="price",
    )

    expected = pd.Series(
        [0, 10.50, 1234.56, 10000.25, -25, -2, None],
        index=raw.index,
        dtype="Float64",
        name="price",
    )
    assert_series_equal(parse_price(raw), expected)


@pytest.mark.parametrize(
    "value",
    [
        "25.00",
        "$12,34.00",
        "$0,123.45",
        "$25",
        "$25.1",
        "$25.123",
        "EUR 25.00",
        "$1.234,56",
        " $25.00",
        "$25.00 extra",
        "$25.00\n",
        "-$-25.00",
        "$1e2.00",
        "$" + "9" * 400 + ".00",
    ],
)
def test_price_parser_rejects_bad_formats_or_non_finite_amounts(value: str) -> None:
    assert pd.isna(parse_price(pd.Series([value])).iloc[0])


def test_numeric_summary_reports_sample_statistics_and_both_outlier_tails() -> None:
    values = [0, 5, 6, 7, 8, 9, 10, 35]
    raw = pd.DataFrame({"minimum_nights": [*values, None, "invalid"]})

    _, stats = exploratory_numeric(raw)
    result = stats.loc["minimum_nights"]

    assert result["observed_count"] == 9
    assert result["missing_count"] == 1
    assert result["invalid_count"] == 1
    assert result["parsed_count"] == 8
    assert result["domain_flag_count"] == 1
    assert result["mean"] == 10
    assert result["median"] == 7.5
    assert result["std"] == pytest.approx(np.std(values, ddof=1))
    assert result["min"] == 0
    assert result["max"] == 35
    assert result["q1"] == 5.75
    assert result["q3"] == 9.25
    assert result["iqr"] == 3.5
    assert result["p01"] == pytest.approx(0.35)
    assert result["p95"] == pytest.approx(26.25)
    assert result["p99"] == pytest.approx(33.25)
    assert result["lower_bound"] == 0.5
    assert result["upper_bound"] == 14.5
    assert result["lower_outlier_count"] == result["upper_outlier_count"] == 1
    assert result["skewness"] > 0


def test_zero_iqr_constant_and_all_missing_columns_have_distinct_notes() -> None:
    raw = pd.DataFrame(
        {
            "minimum_nights": [1, 1, 1, 1, 5],
            "bedrooms": [2, 2, 2, 2, None],
            "bathrooms": [None] * 5,
        }
    )

    _, stats = exploratory_numeric(raw)

    assert stats.at["minimum_nights", "iqr"] == 0
    assert stats.at["minimum_nights", "upper_outlier_count"] == 1
    assert stats.at["minimum_nights", "iqr_note"].startswith("zero IQR")
    assert stats.at["bedrooms", "iqr"] == 0
    assert stats.at["bedrooms", "upper_outlier_count"] == 0
    assert stats.at["bedrooms", "iqr_note"] == "constant observed values"
    assert stats.at["bathrooms", "missing_count"] == 5
    assert pd.isna(stats.at["bathrooms", "iqr"])
    assert stats.at["bathrooms", "iqr_note"] == "no parsed values"


def test_price_availability_and_rating_flags_are_separate_from_parse_failures() -> None:
    raw = pd.DataFrame(
        {
            "price": ["$0.00", "-$3.00", "$5.00", "malformed", None],
            "availability_30": [0, 29, 31, 1.5, float("inf")],
            "review_scores_rating": [1, 5, 6, 0, None],
        },
        index=[1, 4, 9, 10, 12],
    )
    original = raw.copy(deep=True)

    numeric, stats = exploratory_numeric(raw)

    assert_frame_equal(raw, original)
    assert numeric.index.equals(raw.index)
    assert list(stats["invalid_count"]) == [1, 1, 0]
    assert list(stats["domain_flag_count"]) == [2, 2, 2]
    assert stats.at["price", "zero_count"] == stats.at["price", "negative_count"] == 1
    assert numeric.loc[4, "price"] == -3


def test_figures_render_as_aggregates() -> None:
    raw = pd.DataFrame(
        {
            "price": ["$25.00", "$200.00", "$10,000.00", None],
            "accommodates": [1, 2, 3, 10],
            "bedrooms": [0, 1, 2, 3],
            "minimum_nights": [1, 2, 1, 100],
            "number_of_reviews": [0, 25, 30, 200],
        }
    )
    numeric, _ = exploratory_numeric(raw)

    price_figure = plot_price_distribution(numeric)
    assert [axis.get_xscale() for axis in price_figure.axes] == [
        "linear",
        "log",
        "log",
    ]
    for figure in [price_figure, plot_numeric_distributions(numeric)]:
        image = BytesIO()
        figure.savefig(image, format="png")
        assert image.getvalue().startswith(b"\x89PNG")
