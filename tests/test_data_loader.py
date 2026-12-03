import csv
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import load_listings, partition_fingerprint, split_listings

CSV_HEADER = "id,host_id,last_scraped,review_scores_rating,number_of_reviews"


def test_loader_preserves_field_text_and_source_bytes(tmp_path: Path) -> None:
    source = tmp_path / "listings.csv"
    records = [
        ("0001", "001", "2026-09-01", "", "0", "$100.00", "NA"),
        ("0002", "001", "2026-09-01", "5.00", "3", "$1,025.50", "Café\nRoom"),
    ]
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*CSV_HEADER.split(","), "price", "name"])
        writer.writerows(records)
    original = source.read_bytes()

    listings = load_listings(source)
    train, test = split_listings(listings)

    assert source.read_bytes() == original
    assert all(dtype == pd.StringDtype() for dtype in listings.dtypes)
    assert listings.index.equals(pd.RangeIndex(2))
    assert listings["id"].tolist() == ["0001", "0002"]
    assert listings["host_id"].tolist() == ["001", "001"]
    assert listings["number_of_reviews"].tolist() == ["0", "3"]
    assert listings["price"].tolist() == ["$100.00", "$1,025.50"]
    assert listings["name"].tolist() == ["NA", "Café\nRoom"]
    assert pd.isna(listings.loc[0, "review_scores_rating"])
    assert listings.loc[1, "review_scores_rating"] == "5.00"
    assert set(train["id"]) | set(test["id"]) == {"0001", "0002"}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "no header"),
        ("id,host_id\n1,2\n", "Missing required listing columns"),
        (f"{CSV_HEADER},id\n", "duplicate column names"),
        (f"{CSV_HEADER},\n", "empty column name"),
        (f"{CSV_HEADER}\n", "no data records"),
        (f"{CSV_HEADER}\n1,2,2026-09-01,5\n", "has 4 fields. Expected 5"),
        (f"{CSV_HEADER}\n1,2,2026-09-01,5,0,9\n", "has 6 fields. Expected 5"),
        (f'{CSV_HEADER}\n1,2,"2026-09-01,5,0\n', "Malformed listing CSV"),
    ],
)
def test_loader_rejects_bad_schema_or_records(
    tmp_path: Path, content: str, message: str
) -> None:
    source = tmp_path / "listings.csv"
    source.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_listings(source)


def test_loader_rejects_invalid_utf8(tmp_path: Path) -> None:
    source = tmp_path / "listings.csv"
    source.write_bytes(b"\xff")

    with pytest.raises(ValueError, match="UTF-8 encoding"):
        load_listings(source)


def test_split_is_deterministic_disjoint_and_leaves_input_unchanged() -> None:
    listings = pd.DataFrame({"id": range(100), "price": ["$10.00"] * 100})
    original = listings.copy()

    train, test = split_listings(listings)
    repeated_train, repeated_test = split_listings(listings)

    assert (len(train), len(test)) == (80, 20)
    assert set(train.index).isdisjoint(test.index)
    assert set(train["id"]).isdisjoint(test["id"])
    assert set(train.index) | set(test.index) == set(listings.index)
    assert partition_fingerprint(train) == partition_fingerprint(repeated_train)
    assert partition_fingerprint(test) == partition_fingerprint(repeated_test)
    pd.testing.assert_frame_equal(train, repeated_train)
    pd.testing.assert_frame_equal(test, repeated_test)
    pd.testing.assert_frame_equal(listings, original)


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (["001", "001"], "Duplicate listing IDs"),
        (["001", "1"], "Duplicate listing IDs"),
        (["001", pd.NA], "nonempty ASCII decimal strings"),
        (["001", ""], "nonempty ASCII decimal strings"),
        (["001", "1.5"], "nonempty ASCII decimal strings"),
        (["001", "002 "], "nonempty ASCII decimal strings"),
        (["001"], "At least two listings"),
    ],
)
def test_split_rejects_invalid_listing_identifiers(
    ids: list[object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        split_listings(pd.DataFrame({"id": ids}))


def test_split_requires_listing_id_column() -> None:
    with pytest.raises(ValueError, match="no id column"):
        split_listings(pd.DataFrame({"another_column": [1, 2]}))


def test_split_rejects_ambiguous_listing_id_column() -> None:
    listings = pd.DataFrame([["001", "002"]], columns=["id", "id"])

    with pytest.raises(ValueError, match="more than one id column"):
        split_listings(listings)


def test_partition_fingerprint_uses_exact_ids_in_partition_order() -> None:
    listings = pd.DataFrame({"id": ["001", "2"], "price": ["$10.00", "$20.00"]})
    expected = hashlib.sha256(b'["001","2"]').hexdigest()

    assert partition_fingerprint(listings) == expected
    assert partition_fingerprint(listings.assign(price="$900")) == expected
    assert partition_fingerprint(listings.iloc[::-1]) != expected
    assert partition_fingerprint(listings.assign(id=["1", "2"])) != expected
