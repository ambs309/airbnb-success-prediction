"""Read and partition the Lisbon listing records without altering CSV values."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = (
    "id",
    "host_id",
    "last_scraped",
    "review_scores_rating",
    "number_of_reviews",
)
TEST_FRACTION = 0.20
RANDOM_STATE = 42


def load_listings(path: str | Path) -> pd.DataFrame:
    """Load UTF-8 CSV records in source order using nullable string columns.

    An empty field becomes missing. Every other field retains its exact text.
    The returned index records zero-based source record positions.
    """
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            columns = next(reader, None)
            if not columns:
                raise ValueError("The listing CSV has no header.")
            if any(not column.strip() for column in columns):
                raise ValueError("The listing CSV has an empty column name.")
            if len(set(columns)) != len(columns):
                raise ValueError("The listing CSV has duplicate column names.")
            missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
            if missing:
                raise ValueError(
                    f"Missing required listing columns: {', '.join(missing)}."
                )

            for record in reader:
                if len(record) != len(columns):
                    raise ValueError(
                        f"CSV record ending on line {reader.line_num} has "
                        f"{len(record)} fields. Expected {len(columns)}."
                    )
                rows.append([value if value != "" else pd.NA for value in record])
        except csv.Error:
            raise ValueError(
                f"Malformed listing CSV near line {reader.line_num}."
            ) from None
        except UnicodeDecodeError:
            raise ValueError("The listing CSV must use UTF-8 encoding.") from None

    if not rows:
        raise ValueError("The listing CSV has no data records.")
    return pd.DataFrame(rows, columns=columns, dtype="string")


def split_listings(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the shuffled, unstratified 80/20 split with source indices intact."""
    _listing_ids(frame)
    if len(frame) < 2:
        raise ValueError("At least two listings are required for an 80/20 split.")

    train, test = train_test_split(
        frame,
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=None,
    )
    return train, test


def partition_fingerprint(frame: pd.DataFrame) -> str:
    """Hash the compact UTF-8 JSON list of exact listing IDs in partition order."""
    ids = _listing_ids(frame)
    payload = json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _listing_ids(frame: pd.DataFrame) -> pd.Series:
    if "id" not in frame.columns:
        raise ValueError("The listing data has no id column.")
    if (frame.columns == "id").sum() != 1:
        raise ValueError("The listing data has more than one id column.")

    ids = frame["id"].astype("string")
    if not ids.str.fullmatch(r"[0-9]+", na=False).all():
        raise ValueError("Listing IDs must be nonempty ASCII decimal strings.")
    # The dictionary defines integer IDs. Leading zeroes do not create a new listing.
    if ids.str.lstrip("0").duplicated().any():
        raise ValueError("Duplicate listing IDs require review before splitting.")
    return ids
