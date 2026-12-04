"""Generate and audit the shared validation folds on the outer training rows."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold

from src.data_loader import RANDOM_STATE, partition_fingerprint

N_SPLITS = 5

type ValidationFold = tuple[NDArray[np.intp], NDArray[np.intp]]
type ValidationFolds = tuple[ValidationFold, ...]


def _validated_labels(train_df: pd.DataFrame, y_train: pd.Series) -> NDArray[np.intp]:
    if not train_df.index.is_unique:
        raise ValueError("Outer-training row indices must be unique.")
    if not y_train.index.equals(train_df.index):
        raise ValueError(
            "Training labels must match the outer-training index in order."
        )
    if not y_train.isin([0, 1]).all():
        raise ValueError("Training labels must contain only 0 and 1.")
    labels = y_train.to_numpy(dtype=np.intp)
    if np.any(np.bincount(labels, minlength=2) < N_SPLITS):
        raise ValueError(f"At least {N_SPLITS} training rows per class are required.")
    # Use the same listing ID validation as the existing outer split.
    partition_fingerprint(train_df)
    return labels


def make_validation_folds(
    train_df: pd.DataFrame, y_train: pd.Series
) -> ValidationFolds:
    """Return reusable, read-only positional splits for supplied outer-training rows.

    The caller supplies the approved outer partition and its already computed
    labels. No feature or target-source values are used to generate the folds.
    """
    labels = _validated_labels(train_df, y_train)
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    folds = tuple(splitter.split(np.arange(len(train_df)), labels))
    for train_positions, validation_positions in folds:
        train_positions.setflags(write=False)
        validation_positions.setflags(write=False)
    return folds


def describe_validation_folds(
    train_df: pd.DataFrame, y_train: pd.Series, folds: ValidationFolds
) -> pd.DataFrame:
    """Validate fold coverage and report counts and hashes of ordered listing IDs."""
    labels = _validated_labels(train_df, y_train)
    if len(folds) != N_SPLITS:
        raise ValueError(f"Expected {N_SPLITS} validation folds.")

    positions = np.arange(len(train_df))
    validation_coverage = np.zeros(len(train_df), dtype=int)
    listing_ids = train_df[["id"]]
    records = []
    for fold_number, (train_positions, validation_positions) in enumerate(
        folds, start=1
    ):
        for indexes in (train_positions, validation_positions):
            if indexes.ndim != 1 or not np.issubdtype(indexes.dtype, np.integer):
                raise ValueError(
                    "Fold positions must be one-dimensional integer arrays."
                )
        joined = np.sort(np.concatenate((train_positions, validation_positions)))
        if not np.array_equal(joined, positions):
            raise ValueError(
                f"Fold {fold_number} must partition the supplied training rows "
                "without overlap or omissions."
            )

        train_counts = np.bincount(labels[train_positions], minlength=2)
        validation_counts = np.bincount(labels[validation_positions], minlength=2)
        if not train_counts.all() or not validation_counts.all():
            raise ValueError(f"Both classes must be present in fold {fold_number}.")
        validation_coverage[validation_positions] += 1
        records.append(
            {
                "fold": fold_number,
                "train_size": len(train_positions),
                "validation_size": len(validation_positions),
                "train_class_0": train_counts[0],
                "train_class_1": train_counts[1],
                "validation_class_0": validation_counts[0],
                "validation_class_1": validation_counts[1],
                "train_fingerprint": partition_fingerprint(
                    listing_ids.iloc[train_positions]
                ),
                "validation_fingerprint": partition_fingerprint(
                    listing_ids.iloc[validation_positions]
                ),
            }
        )

    if not np.all(validation_coverage == 1):
        raise ValueError("Each outer-training row must appear once in validation.")
    return pd.DataFrame.from_records(records)
