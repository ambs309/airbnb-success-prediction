"""Aggregate training relationships without exposing individual records."""

import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

_ROOM_TYPES = {"Entire home/apt", "Private room", "Shared room", "Hotel room"}
# Selected broad source categories for display. Other values are pooled, including
# unrecognized input. These labels preserve the extract's spelling.
_PROPERTY_TYPES = {
    "Entire rental unit",
    "Private room in rental unit",
    "Entire home",
    "Entire condo",
    "Private room in home",
    "Entire villa",
    "Private room in guesthouse",
    "Room in hotel",
    "Entire serviced apartment",
    "Private room in bed and breakfast",
    "Entire loft",
    "Entire townhouse",
}
_NEIGHBOURHOODS = {
    "Santa Maria Maior",
    "Misericrdia",
    "Arroios",
    "Cascais e Estoril",
    "Santo Antnio",
    "So Vicente",
    "Estrela",
    "Avenidas Novas",
    "Ericeira",
    "S.Maria, S.Miguel, S.Martinho, S.Pedro Penaferrim",
    "Penha de Frana",
    "Colares",
}
_CATEGORY_LABELS = {
    "room_type": _ROOM_TYPES,
    "property_type": _PROPERTY_TYPES,
    "neighbourhood_cleansed": _NEIGHBOURHOODS,
}
_BOOLEAN_FIELDS = (
    "has_availability",
    "host_has_profile_pic",
    "host_identity_verified",
    "host_is_superhost",
    "instant_bookable",
)
_BOOLEAN_LABELS = {
    "t": "True",
    "true": "True",
    "yes": "True",
    "1": "True",
    "f": "False",
    "false": "False",
    "no": "False",
    "0": "False",
}
_QUOTE_FIELDS = (
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "price_quote_total_price",
    "price_quote_price_per_night",
    "price_quote_raw",
)
_CLASS_NUMERICS = ("price", "accommodates", "bedrooms", "beds", "minimum_nights")
_RANK_PAIRS = (
    ("price", "accommodates"),
    ("price", "price_quote_price_per_night"),
    ("accommodates", "bedrooms"),
    ("accommodates", "beds"),
    ("bedrooms", "beds"),
    ("host_listings_count", "calculated_host_listings_count"),
)
_STAY_PAIRS = (
    ("minimum_nights", "minimum_minimum_nights"),
    ("maximum_nights", "maximum_maximum_nights"),
)
_BATHROOM_COUNT = (
    r"(?P<count>[0-9]+(?:\.[0-9]+)?)\s+"
    r"(?:(?P<privacy>shared|private)\s+)?bath(?:s|rooms?)?"
)
_HALF_BATH = r"(?:(?P<privacy>shared|private)\s+)?half[- ]bath"
_MISSING = "<Missing>"
_POOLED = "<Other / suppressed>"


def _validate_labels(frame: pd.DataFrame, labels: pd.Series) -> None:
    if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Training data must have rows and unique row and column keys.")
    if not frame.index.equals(labels.index):
        raise ValueError("Training rows and label index must match in the same order.")
    if not labels.isin([0, 1]).all():
        raise ValueError("Training labels must be binary and present on every row.")


def missingness_by_class(training: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Return per-column missingness with a denominator for each training class."""
    _validate_labels(training, labels)
    records = []
    for label in (0, 1):
        rows = training.loc[labels.eq(label)]
        n = len(rows)
        for field, missing in rows.isna().sum().items():
            records.append(
                (field, label, n, missing, 100 * missing / n if n else np.nan)
            )
    return pd.DataFrame(
        records, columns=["field", "class", "class_n", "missing_n", "missing_pct"]
    )


def _bathroom_parts(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    normalized = text.astype("string").str.strip().str.casefold()
    counts = normalized.str.extract(rf"^{_BATHROOM_COUNT}$")
    halves = normalized.str.extract(rf"^{_HALF_BATH}$")
    half_matches = normalized.str.fullmatch(_HALF_BATH, na=False)
    amount = pd.to_numeric(counts["count"], errors="coerce").astype("Float64")
    amount = amount.mask(half_matches, 0.5)
    amount = amount.where(np.isfinite(amount))
    privacy = counts["privacy"].fillna(halves["privacy"]).str.capitalize()
    privacy = privacy.fillna("Sharing unspecified").where(amount.notna())
    return amount, privacy


def categorical_distributions(
    training: pd.DataFrame, labels: pd.Series, *, min_count: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize approved labels and counts for rare or unrecognized levels.

    ``min_count`` controls aggregate reporting only. Raw labels outside the
    curated vocabulary are always pooled. Class rates describe displayed groups
    with adequate support. The returned tables are not encoded predictors.
    """
    _validate_labels(training, labels)
    if min_count < 2:
        raise ValueError(
            "Categorical reporting requires a minimum count of at least two."
        )

    levels, fields = [], []
    for field in (*_CATEGORY_LABELS, "bathrooms_text", *_BOOLEAN_FIELDS):
        if field not in training:
            continue
        raw = training[field].astype("string")
        if field in _CATEGORY_LABELS:
            display = raw.where(raw.isin(_CATEGORY_LABELS[field]))
        elif field == "bathrooms_text":
            _, display = _bathroom_parts(raw)
        else:
            display = raw.str.strip().str.casefold().map(_BOOLEAN_LABELS)
        display = display.astype("string")
        display_counts = display.value_counts()
        shown = set(display_counts[display_counts.ge(min_count)].index)
        groups = display.where(display.isin(shown), _POOLED).mask(raw.isna(), _MISSING)
        raw_counts = raw.value_counts()
        fields.append(
            (
                field,
                len(raw),
                int(raw.isna().sum()),
                len(raw_counts),
                int(raw_counts.lt(min_count).sum()),
                len(shown),
                int(groups.eq(_POOLED).sum()),
            )
        )
        for category, group in labels.groupby(groups, sort=True):
            count = len(group)
            positives = int(group.sum()) if category in shown else pd.NA
            levels.append(
                (
                    field,
                    category,
                    count,
                    100 * count / len(raw),
                    positives,
                    100 * positives / count if category in shown else np.nan,
                )
            )

    return (
        pd.DataFrame(
            levels,
            columns=[
                "field",
                "category",
                "group_n",
                "share_pct",
                "positive_n",
                "positive_rate_pct",
            ],
        ),
        pd.DataFrame(
            fields,
            columns=[
                "field",
                "training_n",
                "missing_n",
                "observed_cardinality",
                "rare_raw_levels_n",
                "displayed_levels_n",
                "pooled_n",
            ],
        ),
    )


def price_coverage(training: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare price coverage across collection groups and available quote fields."""
    observed = training["price"].notna()
    room_types = training["room_type"].astype("string")
    room_types = room_types.where(room_types.isin(_ROOM_TYPES))
    date_text = training["last_scraped"].astype("string")
    date_text = date_text.where(date_text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"))
    dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")
    dates = dates.dt.strftime("%Y-%m-%d")
    group_rows = []
    for field, groups in (("room_type", room_types), ("last_scraped", dates)):
        for group, values in observed.groupby(groups.fillna(_POOLED), sort=True):
            missing = int((~values).sum())
            group_rows.append(
                (field, group, len(values), missing, 100 * missing / len(values))
            )

    quote_rows = []
    for field in _QUOTE_FIELDS:
        if field not in training:
            continue
        quote_present = training[field].notna()
        quote_rows.append(
            (
                field,
                int((observed & quote_present).sum()),
                int((observed & ~quote_present).sum()),
                int((~observed & quote_present).sum()),
                int((~observed & ~quote_present).sum()),
            )
        )
    return (
        pd.DataFrame(
            group_rows,
            columns=[
                "field",
                "group",
                "group_n",
                "price_missing_n",
                "price_missing_pct",
            ],
        ),
        pd.DataFrame(
            quote_rows,
            columns=[
                "quote_field",
                "both_present_n",
                "price_only_n",
                "quote_only_n",
                "neither_present_n",
            ],
        ),
    )


def _amenity_count(text: str) -> float:
    try:
        values = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return np.nan
    if not isinstance(values, list) or not all(
        isinstance(value, str) for value in values
    ):
        return np.nan
    return len(values)


def structural_diagnostics(training: pd.DataFrame) -> pd.DataFrame:
    """Check feasibility of bathroom, amenities and tenure parsing as aggregates."""
    records = []

    def record(area: str, **counts: float) -> None:
        records.extend((area, measure, value) for measure, value in counts.items())

    text = training["bathrooms_text"]
    amount, privacy = _bathroom_parts(text)
    record(
        "bathrooms",
        numeric_missing_n=int(training["bathrooms"].isna().sum()),
        text_missing_n=int(text.isna().sum()),
        parsed_count_n=int(amount.notna().sum()),
        unsupported_text_n=int((text.notna() & amount.isna()).sum()),
        shared_n=int(privacy.eq("Shared").sum()),
        private_n=int(privacy.eq("Private").sum()),
        sharing_unspecified_n=int(privacy.eq("Sharing unspecified").sum()),
        zero_count_n=int(amount.eq(0).sum()),
        median_count=amount.median(),
    )

    text = training["amenities"]
    amenities = text.dropna().map(_amenity_count)
    record(
        "amenities",
        present_n=len(amenities),
        valid_json_string_array_n=int(amenities.notna().sum()),
        unsupported_format_n=int(amenities.isna().sum()),
        empty_array_n=int(amenities.eq(0).sum()),
        median_entries=amenities.median(),
        maximum_entries=amenities.max(),
    )

    for role in ("user", "host"):
        fields = [f"hosts_time_as_{role}_years", f"hosts_time_as_{role}_months"]
        if not set(fields).issubset(training):
            continue
        observed = training[fields].notna().all(axis=1)
        years, months = (
            pd.to_numeric(training[field], errors="coerce") for field in fields
        )
        plausible = (
            years.ge(0)
            & years.mod(1).eq(0)
            & months.between(0, 11)
            & months.mod(1).eq(0)
        )
        record(
            f"tenure_{role}",
            pairs_present_n=int(observed.sum()),
            valid_year_and_month_component_n=int(plausible.sum()),
            unsupported_pair_n=int(observed.sum() - plausible.sum()),
            median_month_component=months.median(),
        )
    if "host_since" in training:
        record("host_since", observed_n=int(training["host_since"].notna().sum()))

    for first, second in _STAY_PAIRS:
        if first not in training or second not in training:
            continue
        both_present = training[first].notna() & training[second].notna()
        record(
            f"{first} / {second}",
            both_present_n=int(both_present.sum()),
            equal_when_present_n=int(
                (both_present & training[first].eq(training[second])).sum()
            ),
            differing_missingness_n=int(
                training[first].isna().ne(training[second].isna()).sum()
            ),
        )

    for lower, upper in (("minimum_nights", "maximum_nights"), ("bedrooms", "beds")):
        if lower not in training or upper not in training:
            continue
        lower_values = pd.to_numeric(training[lower], errors="coerce")
        upper_values = pd.to_numeric(training[upper], errors="coerce")
        observed = lower_values.notna() & upper_values.notna()
        record(
            f"{lower} / {upper}",
            both_parsed_n=int(observed.sum()),
            lower_field_exceeds_upper_n=int(lower_values.gt(upper_values).sum()),
        )
    return pd.DataFrame(records, columns=["area", "measure", "value"])


def numeric_by_class(numeric: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Summarize selected parsed numeric fields by class on training rows."""
    _validate_labels(numeric, labels)
    records = []
    for label in (0, 1):
        rows = numeric.loc[labels.eq(label)]
        for field in _CLASS_NUMERICS:
            if field in rows:
                observed = rows[field].dropna()
                q1, median, q3 = observed.quantile([0.25, 0.5, 0.75])
                records.append((field, label, len(rows), len(observed), q1, median, q3))
    return pd.DataFrame(
        records,
        columns=["field", "class", "class_n", "observed_n", "q1", "median", "q3"],
    )


def selected_rank_correlations(numeric: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise-complete Spearman correlations for selected training pairs."""
    records = []
    for first, second in _RANK_PAIRS:
        if first not in numeric or second not in numeric:
            continue
        pair = numeric[[first, second]].dropna()
        coefficient = np.nan
        if pair.nunique().ge(2).all():
            ranks = pair.rank()
            coefficient = ranks[first].corr(ranks[second])
        records.append((first, second, len(pair), coefficient))
    return pd.DataFrame(
        records, columns=["first_field", "second_field", "pair_n", "spearman_rho"]
    )


def plot_missingness_by_class(summary: pd.DataFrame) -> Figure:
    """Plot the training-class missingness percentages for selected fields."""
    fields = ["price", "bedrooms", "beds", "bathrooms_text"]
    selected = summary.loc[summary["field"].isin(fields)]
    table = selected.pivot(
        index="field", columns="class", values="missing_pct"
    ).reindex(fields)
    fig = Figure(figsize=(7.5, 3.8), layout="constrained")
    axis = fig.subplots()
    positions = np.arange(len(fields))
    for label, colour in ((0, "#285566"), (1, "#b44b20")):
        rates = table[label]
        bars = axis.barh(
            positions + (label - 0.5) * 0.36,
            rates,
            height=0.36,
            color=colour,
            label=f"Class {label}",
        )
        axis.bar_label(bars, fmt="%.2f%%", padding=3)
    axis.set_yticks(positions, ["Price", "Bedrooms", "Beds", "Bathroom text"])
    axis.invert_yaxis()
    axis.set_xlabel("Share missing within class (%)")
    axis.set_title("Missingness by recommendation class")
    axis.margins(x=0.20)
    axis.legend(frameon=False)
    return fig


def plot_room_type_rates(levels: pd.DataFrame) -> Figure:
    """Plot positive shares and sample sizes for displayed training room types."""
    rooms = levels.loc[levels["field"].eq("room_type")].dropna(
        subset=["positive_rate_pct"]
    )
    rooms = rooms.sort_values("group_n", ascending=False)
    fig = Figure(figsize=(7.2, 3.6), layout="constrained")
    axis = fig.subplots()
    bars = axis.barh(rooms["category"], rooms["positive_rate_pct"], color="#285566")
    axis.bar_label(
        bars,
        labels=[
            f"{rate:.1f}%  (n={n:,})"
            for rate, n in zip(rooms["positive_rate_pct"], rooms["group_n"])
        ],
        padding=4,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Share recommended within room type (%)")
    axis.set_title("Recommendation class by room type")
    axis.margins(x=0.34)
    return fig
