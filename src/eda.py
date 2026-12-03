"""Training-only numeric diagnostics without changing the source values."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

_PRICE_FORMAT = r"(?:-?\$|\$-)(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)\.[0-9]{2}"

# Minimum, maximum and whether whole numbers are expected. These checks flag
# questions for review. In particular, zero prices deserve investigation.
_DOMAIN_RULES = {
    "price": (0.01, None, False),
    "accommodates": (1, None, True),
    "bathrooms": (0, None, False),
    "bedrooms": (0, None, True),
    "beds": (0, None, True),
    "minimum_nights": (1, None, True),
    "maximum_nights": (1, None, True),
    "minimum_nights_avg_ntm": (1, None, False),
    "maximum_nights_avg_ntm": (1, None, False),
    "host_listings_count": (0, None, True),
    "host_total_listings_count": (0, None, True),
    "calculated_host_listings_count": (0, None, True),
    "calculated_host_listings_count_entire_homes": (0, None, True),
    "calculated_host_listings_count_private_rooms": (0, None, True),
    "calculated_host_listings_count_shared_rooms": (0, None, True),
    "hosts_time_as_user_years": (0, None, True),
    "hosts_time_as_user_months": (0, 11, True),
    "hosts_time_as_host_years": (0, None, True),
    "hosts_time_as_host_months": (0, 11, True),
    "availability_30": (0, 30, True),
    "availability_60": (0, 60, True),
    "availability_90": (0, 90, True),
    "availability_365": (0, 365, True),
    "availability_eoy": (0, None, True),
    "review_scores_rating": (1, 5, False),
    "number_of_reviews": (0, None, True),
    "price_quote_total_price": (0.01, None, False),
    "price_quote_price_per_night": (0.01, None, False),
}


def _finite_numbers(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values.astype("string"), errors="coerce").astype("Float64")
    return numeric.where(np.isfinite(numeric))


def parse_price(values: pd.Series) -> pd.Series:
    """Parse the export's dollar-marked amounts with exactly two decimal places.

    Groups after a thousands comma contain three digits. An optional minus may
    appear directly before or after the dollar mark. Missing and malformed
    amounts remain missing in the returned exploratory view. The symbol is an
    export convention and establishes no transaction currency.
    """
    text = values.astype("string")
    formatted = text.where(text.str.fullmatch(_PRICE_FORMAT, na=False))
    return _finite_numbers(formatted.str.replace(r"[$,]", "", regex=True))


def _numeric_summary(
    feature: str, raw: pd.Series, values: pd.Series
) -> dict[str, object]:
    low, high, whole = _DOMAIN_RULES[feature]
    finite = values.dropna().astype("float64")
    domain_flags = finite.lt(low)
    if high is not None:
        domain_flags |= finite.gt(high)
    if whole:
        domain_flags |= finite.mod(1).ne(0)

    quantiles = finite.quantile([0.01, 0.25, 0.50, 0.75, 0.95, 0.99])
    q1, q3 = quantiles.loc[0.25], quantiles.loc[0.75]
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    skewness = finite.skew()
    if finite.empty:
        note = "no parsed values"
    elif finite.nunique() == 1:
        note = "constant observed values"
    elif iqr == 0:
        note = "zero IQR; inspect ties and tail frequencies"
    elif abs(skewness) >= 2:
        note = "strong skew; inspect tail percentiles"
    elif whole:
        note = "discrete values; inspect frequencies and bounds"
    else:
        note = "statistical diagnostic"

    observed = int(raw.notna().sum())
    return {
        "feature": feature,
        "observed_count": observed,
        "missing_count": len(raw) - observed,
        "invalid_count": observed - len(finite),
        "parsed_count": len(finite),
        "domain_flag_count": int(domain_flags.sum()),
        "zero_count": int(finite.eq(0).sum()),
        "negative_count": int(finite.lt(0).sum()),
        "mean": finite.mean(),
        "median": quantiles.loc[0.50],
        "std": finite.std(),
        "min": finite.min(),
        "max": finite.max(),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "p01": quantiles.loc[0.01],
        "p95": quantiles.loc[0.95],
        "p99": quantiles.loc[0.99],
        "skewness": skewness,
        "lower_bound": lower,
        "upper_bound": upper,
        "lower_outlier_count": int(finite.lt(lower).sum()),
        "upper_outlier_count": int(finite.gt(upper).sum()),
        "iqr_note": note,
    }


def exploratory_numeric(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a row-aligned numeric view and per-feature training diagnostics.

    The view is for exploration. All finite parsed observations contribute to
    the summaries and Tukey bounds, including domain flags. Parse failures and
    domain flags are separate counts, and a domain flag can also be a Tukey
    outlier. Comparisons against the bounds are strict.
    """
    if train_df.empty or not train_df.columns.is_unique:
        raise ValueError("Training data requires rows and distinct column names.")
    parsed = {}
    summaries = []
    for column in _DOMAIN_RULES:
        if column in train_df:
            raw = train_df[column]
            values = parse_price(raw) if column == "price" else _finite_numbers(raw)
            parsed[column] = values
            summaries.append(_numeric_summary(column, raw, values))
    if not parsed:
        raise ValueError("No supported numerical training columns were supplied.")
    numeric = pd.DataFrame(parsed, index=train_df.index)
    summary = pd.DataFrame(summaries).set_index("feature")
    return numeric, summary


def plot_price_distribution(numeric: pd.DataFrame) -> Figure:
    """Plot the training price bulk and positive-price tail in local units."""
    if "price" not in numeric:
        raise ValueError("Price is required for the price figure.")
    values = numeric["price"].dropna().to_numpy(dtype=float)
    positive = values[values > 0]
    figure = Figure(figsize=(11, 3.8), layout="constrained")
    bulk_ax, tail_ax, box_ax = figure.subplots(1, 3)
    figure.suptitle("Training price distribution")

    if len(values):
        p99 = np.quantile(values, 0.99)
        bulk = values[values <= p99]
        bulk_ax.hist(bulk, bins=32, color="#0d766e")
        bulk_ax.set_title(f"Up to P99 ({len(values) - len(bulk):,} above)")
    if len(positive):
        low, high = positive.min(), positive.max()
        bins = np.geomspace(low, high, 39) if low < high else [low / 2, high * 2]
        tail_ax.hist(positive, bins=bins, color="#355070")
        tail_ax.set_xscale("log")
        box_ax.boxplot(positive, orientation="horizontal", showfliers=False)
        box_ax.set_xscale("log")
        box_ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=6))
        box_ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        box_ax.xaxis.set_minor_formatter(NullFormatter())
    tail_ax.set_title(f"Positive prices ({len(positive):,})")
    box_ax.set_title("Positive-price boxplot")
    box_ax.set_yticks([])
    for axis in (bulk_ax, tail_ax, box_ax):
        axis.set_xlabel("Price (local currency units)")
    bulk_ax.set_ylabel("Listings")
    tail_ax.set_ylabel("Listings per log-spaced bin")
    return figure


def plot_numeric_distributions(numeric: pd.DataFrame) -> Figure:
    """Plot selected capacity, stay and review distributions on training rows."""
    figure = Figure(figsize=(9, 6), layout="constrained")
    axes = figure.subplots(2, 2).flat
    panels = (
        ("accommodates", "Accommodation capacity", "Guests", False),
        ("bedrooms", "Bedroom count", "Bedrooms", False),
        ("minimum_nights", "Minimum stay rule", "Minimum nights", True),
        ("number_of_reviews", "Target input for explanation", "Review count", True),
    )
    figure.suptitle("Selected numerical distributions in training")
    for axis, (column, title, xlabel, use_log) in zip(axes, panels, strict=True):
        if column in numeric:
            values = numeric[column].dropna()
            if use_log:
                log_values = np.log1p(values[values.ge(0)].to_numpy(dtype=float))
                axis.hist(log_values, bins=30, color="#355070")
            else:
                counts = values.value_counts().sort_index()
                axis.bar(counts.index, counts, color="#0d766e")
        axis.set_title(title)
        axis.set_xlabel(f"log(1 + {xlabel.lower()})" if use_log else xlabel)
        axis.set_ylabel("Listings")
    return figure
