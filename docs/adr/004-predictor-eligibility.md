# ADR-004 — Approve explicit predictor configurations

- Date: 2026-12-03 (Lisbon)
- Status: Approved for LEVEL 004
- Related history: [LEVEL 004](../../LEVEL.md#level-004--feature-engineering--leakage-prevention)

## Decision

Select predictors through an explicit allowlist at the feature engineering boundary. Accept only the configuration's required raw inputs and emit only its declared output columns. Preserve source rows, order and index. Use the same row-local parsing for training and eventual inference.

| Configuration | Raw inputs | Predictor outputs |
| --- | --- | --- |
| FS-001 · Structural baseline | `accommodates`, `bedrooms`, `beds`, `minimum_nights`, `maximum_nights`, `room_type`, `property_type`, `neighbourhood_group_cleansed` | The same eight fields |
| FS-002 · Main-study configuration | FS-001 plus `bathrooms_text` and `amenities` | FS-001 plus `bathroom_count`, `bathroom_sharing` and `amenities_count` |
| FS-003 · Price extension | FS-002 plus `price` | FS-002 plus `log_price` |

Parse structural counts as nonnegative whole numbers for bedrooms and beds, and positive whole numbers for capacity and stay rules. Invalid or missing values enter preprocessing as missing. Preserve legitimate extremes. When an observed minimum exceeds its maximum, mark both fields missing in the model representation and preserve the original row. Map recognized half-baths to 0.5 and keep unspecified sharing distinct from explicit private or shared bathrooms. Count entries in valid JSON string arrays, including zero for an empty array. Missing, unsupported or malformed values stay missing. For FS-003, apply `log1p` to valid positive prices. The data card (p. 7) describes the dollar sign as an export artifact. Price coverage varies by collection date. The experiment retains missing prices for fold-local treatment and uses neither a price presence indicator nor quote replacement.

## Exclusions and evidence

| Reason | Excluded groups |
| --- | --- |
| Direct target definition | `review_scores_rating` and `number_of_reviews` |
| Historical outcome proxies | Other ratings, review counts and dates, `reviews_per_month`, review-derived missingness, estimated occupancy and revenue, and `host_is_superhost` |
| Identity and privacy | Listing and host identifiers, URLs, names, descriptions, biographies and exact coordinates. Host IDs remain available only for structural dependence diagnostics. |
| Conservative scope and data quality | Scrape metadata, collection dates, detailed neighbourhoods, availability, unverified quotes, unverified host tenure and portfolio fields, entirely missing raw fields and redundant calendar-derived stay fields |

The structural baseline uses the broader neighbourhood grouping to limit geographic granularity and dimensionality. The LEVEL 003 diagnostics support the candidate parsers and identify price as a separate experiment. Lecture 4 pp. 23–24 and `data_prep.ipynb` cells 13–14 distinguish deterministic row-local engineering from learned preparation. Assignment p. 2 and Lecture 4 pp. 27–30 require training-only fitting for any later imputation, scaling or encoding. [Provenance inventory](../feature_provenance.csv)
