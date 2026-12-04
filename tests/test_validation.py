import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.model_selection import StratifiedKFold

from src.data_loader import split_listings
from src.validation import describe_validation_folds, make_validation_folds


@pytest.fixture
def outer_training() -> tuple[pd.DataFrame, pd.Series]:
    training = pd.DataFrame(
        {"id": [str(10000 + row) for row in range(40)]},
        index=pd.Index(range(205, 5, -5)),
    )
    labels = pd.Series([0] * 30 + [1] * 10, index=training.index)
    return training, labels


def test_folds_match_approved_stratification_and_cover_each_row_once(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    reference_frame = training.copy()
    reference_labels = labels.copy()

    folds = make_validation_folds(training, labels)
    repeated = make_validation_folds(training, labels)
    reference = tuple(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(
            training, labels
        )
    )
    assert isinstance(folds, tuple)
    assert len(folds) == 5

    for fold, same_fold, approved_fold in zip(folds, repeated, reference, strict=True):
        train_positions, validation_positions = fold
        assert np.intersect1d(train_positions, validation_positions).size == 0
        assert np.array_equal(np.union1d(*fold), np.arange(len(training)))
        assert np.bincount(labels.iloc[train_positions]).tolist() == [24, 8]
        assert np.bincount(labels.iloc[validation_positions]).tolist() == [6, 2]
        for actual, duplicate, expected in zip(
            fold, same_fold, approved_fold, strict=True
        ):
            np.testing.assert_array_equal(actual, duplicate)
            np.testing.assert_array_equal(actual, expected)
            assert not actual.flags.writeable

    all_validation = np.concatenate([validation for _, validation in folds])
    np.testing.assert_array_equal(np.sort(all_validation), np.arange(len(training)))
    assert_frame_equal(training, reference_frame)
    assert_series_equal(labels, reference_labels)


def test_fold_summary_contains_counts_and_ordered_id_hashes(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    folds = make_validation_folds(training, labels)
    summary = describe_validation_folds(training, labels, folds)

    assert summary["fold"].tolist() == [1, 2, 3, 4, 5]
    assert summary["train_size"].tolist() == [32] * 5
    assert summary["validation_size"].tolist() == [8] * 5
    assert summary["train_class_0"].tolist() == [24] * 5
    assert summary["train_class_1"].tolist() == [8] * 5
    assert summary["validation_class_0"].tolist() == [6] * 5
    assert summary["validation_class_1"].tolist() == [2] * 5
    assert summary["validation_fingerprint"].nunique() == 5
    for fold_number, (train_positions, validation_positions) in enumerate(folds):
        for indexes, key in (
            (train_positions, "train_fingerprint"),
            (validation_positions, "validation_fingerprint"),
        ):
            ordered_ids = training.iloc[indexes]["id"].tolist()
            payload = json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
            assert summary.loc[fold_number, key] == hashlib.sha256(payload).hexdigest()


def test_folds_never_include_rows_from_the_separate_holdout() -> None:
    listings = pd.DataFrame({"id": range(1000, 1050)})
    training, held_out = split_listings(listings)
    labels = pd.Series(np.arange(len(training)) % 2, index=training.index)
    holdout_ids = set(held_out["id"])

    folds = make_validation_folds(training, labels)
    for train_positions, validation_positions in folds:
        assert set(training.iloc[train_positions]["id"]).isdisjoint(holdout_ids)
        assert set(training.iloc[validation_positions]["id"]).isdisjoint(holdout_ids)


def test_folds_reject_out_of_order_labels(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    with pytest.raises(ValueError, match="outer-training index in order"):
        make_validation_folds(training, labels.iloc[::-1])


def test_folds_reject_duplicate_source_indices(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    training.index = labels.index = pd.Index([0] * len(training))
    with pytest.raises(ValueError, match="row indices must be unique"):
        make_validation_folds(training, labels)


def test_folds_reject_duplicate_listing_ids(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    training.loc[training.index[1], "id"] = "0" + training.iloc[0]["id"]
    with pytest.raises(ValueError, match="Duplicate listing IDs"):
        make_validation_folds(training, labels)


@pytest.mark.parametrize("invalid", [2, pd.NA])
def test_folds_reject_invalid_labels(
    outer_training: tuple[pd.DataFrame, pd.Series], invalid: object
) -> None:
    training, labels = outer_training
    labels = labels.astype("Int64")
    labels.iloc[-1] = invalid
    with pytest.raises(ValueError, match="only 0 and 1"):
        make_validation_folds(training, labels)


def test_folds_reject_a_class_with_too_few_rows(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    labels.iloc[:-4] = 0
    with pytest.raises(ValueError, match="At least 5 training rows per class"):
        make_validation_folds(training, labels)


def test_summary_rejects_repeated_validation_positions(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    first_fold = make_validation_folds(training, labels)[0]
    with pytest.raises(ValueError, match="appear once in validation"):
        describe_validation_folds(training, labels, (first_fold,) * 5)


def test_summary_rejects_overlap_within_a_fold(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    folds = make_validation_folds(training, labels)
    train_positions, validation_positions = folds[0]
    overlapping_first = (
        train_positions,
        np.append(validation_positions, train_positions[0]),
    )
    with pytest.raises(ValueError, match="without overlap"):
        describe_validation_folds(training, labels, (overlapping_first, *folds[1:]))


def test_summary_rejects_a_fold_without_both_classes(
    outer_training: tuple[pd.DataFrame, pd.Series],
) -> None:
    training, labels = outer_training
    folds = make_validation_folds(training, labels)
    first_fold_without_positives = (np.arange(8, len(training)), np.arange(8))
    with pytest.raises(ValueError, match="Both classes must be present"):
        describe_validation_folds(
            training, labels, (first_fold_without_positives, *folds[1:])
        )
