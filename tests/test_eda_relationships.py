import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.eda_relationships import (
    categorical_distributions,
    missingness_by_class,
    numeric_by_class,
    price_coverage,
    selected_rank_correlations,
    structural_diagnostics,
)


def test_missingness_uses_class_denominators_and_preserves_input() -> None:
    training = pd.DataFrame(
        {"price": [None, "$20.00", None, "$42.00"]}, index=[8, 2, 7, 1]
    )
    labels = pd.Series([0, 0, 0, 1], index=training.index)
    before = training.copy(deep=True)

    summary = missingness_by_class(training, labels).set_index(["field", "class"])

    assert summary.loc[("price", 0), "class_n"] == 3
    assert summary.loc[("price", 0), "missing_n"] == 2
    assert summary.loc[("price", 0), "missing_pct"] == pytest.approx(200 / 3)
    assert summary.loc[("price", 1), "class_n"] == 1
    assert summary.loc[("price", 1), "missing_pct"] == 0
    assert_frame_equal(training, before)


@pytest.mark.parametrize("labels", [pd.Series([0, 1], index=[1, 0]), pd.Series([0, 2])])
def test_class_diagnostics_reject_misaligned_or_nonbinary_labels(
    labels: pd.Series,
) -> None:
    training = pd.DataFrame({"price": ["$10.00", "$20.00"]})

    with pytest.raises(ValueError, match="Training"):
        missingness_by_class(training, labels)


def test_categorical_tables_pool_rare_and_unrecognized_labels() -> None:
    training = pd.DataFrame(
        {
            "room_type": [
                "Private room",
                "Private room",
                "Hotel room",
                None,
                "NAME",
                "NAME",
            ],
            "host_is_superhost": ["t", "TRUE", "f", "f", "private", None],
            "host_name": ["Private example"] * 6,
        }
    )
    labels = pd.Series([1, 0, 1, 0, 0, 1], index=training.index)

    levels, fields = categorical_distributions(training, labels, min_count=2)

    grouped = levels.set_index(["field", "category"])
    assert set(levels["field"]) == {"room_type", "host_is_superhost"}
    assert grouped.loc[("room_type", "Private room"), "group_n"] == 2
    assert grouped.loc[("room_type", "Private room"), "positive_rate_pct"] == 50
    assert grouped.loc[("room_type", "<Other / suppressed>"), "group_n"] == 3
    assert pd.isna(grouped.loc[("room_type", "<Other / suppressed>"), "positive_n"])
    assert grouped.loc[("host_is_superhost", "True"), "group_n"] == 2
    assert not {"Hotel room", "NAME", "Private example"} & set(levels["category"])
    assert fields.set_index("field").loc["room_type", "rare_raw_levels_n"] == 1


def test_price_coverage_uses_field_presence_and_discards_unsafe_group_labels() -> None:
    training = pd.DataFrame(
        {
            "price": ["$10.00", None, "$20.00", None],
            "room_type": ["Private room", "Private room", "Exact address", None],
            "last_scraped": ["2026-09-20", "2026-09-20", "Other text", None],
            "price_quote_price_per_night": ["quote", "quote", None, None],
        }
    )

    groups, quotes = price_coverage(training)

    assert set(groups["group"]) == {
        "Private room",
        "2026-09-20",
        "<Other / suppressed>",
    }
    assert (
        groups.set_index(["field", "group"]).loc[
            ("room_type", "Private room"), "price_missing_pct"
        ]
        == 50
    )
    assert quotes.iloc[0, 1:].to_list() == [1, 1, 1, 1]


def test_structural_checks_report_aggregate_bathrooms_amenities_and_tenure() -> None:
    training = pd.DataFrame(
        {
            "bathrooms": [None] * 5,
            "bathrooms_text": [
                "1.5 baths",
                "Private half-bath",
                "1 shared bath",
                "private example",
                None,
            ],
            "amenities": ['["Wi-Fi", "Kitchen"]', "[]", "invalid", "[1]", None],
            "hosts_time_as_host_years": [1, 2, 3, 4, 5],
            "hosts_time_as_host_months": [0, 1, 11, 12, None],
            "minimum_nights": [1, 2, None, 1, 3],
            "minimum_minimum_nights": [1, 2, None, None, 3],
            "maximum_nights": [5, 1, 4, 5, 5],
            "bedrooms": [1, 3, 0, None, 2],
            "beds": [1, 2, 0, 3, None],
        }
    )
    before = training.copy(deep=True)

    diagnostics = structural_diagnostics(training).set_index(["area", "measure"])[
        "value"
    ]

    assert diagnostics.loc[("bathrooms", "parsed_count_n")] == 3
    assert diagnostics.loc[("bathrooms", "private_n")] == 1
    assert diagnostics.loc[("bathrooms", "shared_n")] == 1
    assert diagnostics.loc[("bathrooms", "median_count")] == 1
    assert diagnostics.loc[("bathrooms", "unsupported_text_n")] == 1
    assert diagnostics.loc[("amenities", "valid_json_string_array_n")] == 2
    assert diagnostics.loc[("amenities", "empty_array_n")] == 1
    assert diagnostics.loc[("amenities", "unsupported_format_n")] == 2
    assert diagnostics.loc[("tenure_host", "valid_year_and_month_component_n")] == 3
    assert diagnostics.loc[("tenure_host", "unsupported_pair_n")] == 1
    assert (
        diagnostics.loc[
            ("minimum_nights / minimum_minimum_nights", "equal_when_present_n")
        ]
        == 3
    )
    assert (
        diagnostics.loc[
            ("minimum_nights / minimum_minimum_nights", "differing_missingness_n")
        ]
        == 1
    )
    assert diagnostics.loc[("minimum_nights / maximum_nights", "both_parsed_n")] == 4
    assert (
        diagnostics.loc[
            ("minimum_nights / maximum_nights", "lower_field_exceeds_upper_n")
        ]
        == 1
    )
    assert diagnostics.loc[("bedrooms / beds", "both_parsed_n")] == 3
    assert diagnostics.loc[("bedrooms / beds", "lower_field_exceeds_upper_n")] == 1
    assert_frame_equal(training, before)


def test_half_bath_parses_when_other_counts_are_integers() -> None:
    training = pd.DataFrame(
        {
            "bathrooms": [None, None],
            "bathrooms_text": ["1 bath", "Shared half-bath"],
            "amenities": ["[]", "[]"],
        }
    )

    diagnostics = structural_diagnostics(training).set_index(["area", "measure"])[
        "value"
    ]

    assert diagnostics.loc[("bathrooms", "parsed_count_n")] == 2
    assert diagnostics.loc[("bathrooms", "median_count")] == 0.75


def test_numeric_class_summary_counts_observed_rows_and_reports_quantiles() -> None:
    numeric = pd.DataFrame({"price": [10, 30, None, 50, 80], "host_id": range(5)})
    labels = pd.Series([0, 0, 0, 1, 1])

    summary = numeric_by_class(numeric, labels).set_index(["field", "class"])

    assert list(summary.index.get_level_values("field").unique()) == ["price"]
    assert summary.loc[("price", 0), "class_n"] == 3
    assert summary.loc[("price", 0), "observed_n"] == 2
    assert summary.loc[("price", 0), "median"] == 20
    assert summary.loc[("price", 1), "q3"] == 72.5


def test_rank_correlations_report_pairwise_support_and_undefined_constants() -> None:
    numeric = pd.DataFrame(
        {
            "price": [10.0, 20.0, 60.0, None],
            "accommodates": [1, 3, 7, 99],
            "bedrooms": [2, 2, 2, 2],
        }
    )

    pairs = selected_rank_correlations(numeric).set_index(
        ["first_field", "second_field"]
    )

    assert pairs.loc[("price", "accommodates"), "pair_n"] == 3
    assert pairs.loc[("price", "accommodates"), "spearman_rho"] == pytest.approx(1)
    assert pairs.loc[("accommodates", "bedrooms"), "pair_n"] == 4
    assert pd.isna(pairs.loc[("accommodates", "bedrooms"), "spearman_rho"])
