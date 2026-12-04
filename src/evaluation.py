"""Fit fresh pipelines and evaluate their out-of-fold predictions."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.validation import ValidationFold

type FoldLabels = tuple[pd.Series, pd.Series]
type _LabeledFold = tuple[ValidationFold, NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True)
class OOFResult:
    """Keep row-level arrays in memory in the supplied feature row order."""

    fold_metrics: pd.DataFrame
    metric_summary: pd.DataFrame
    pooled_metrics: dict[str, float]
    pooled_confusion: NDArray[np.intp]
    pooled_score_method: str | None
    pooled_score_reason: str | None
    oof_truth: NDArray[np.intp]
    oof_predictions: NDArray[np.intp]
    oof_scores: NDArray[np.float64] | None


def _validate_labels(labels: pd.Series, index: pd.Index) -> NDArray[np.intp]:
    if not labels.index.equals(index):
        raise ValueError("Labels must match the corresponding feature index in order.")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")
    return labels.to_numpy(dtype=np.intp)


def _validate_folds(
    index: pd.Index,
    labels: NDArray[np.intp],
    folds: Sequence[ValidationFold],
    fold_labels: Sequence[FoldLabels] | None,
) -> list[_LabeledFold]:
    if len(folds) < 2:
        raise ValueError("At least two validation folds are required.")
    if fold_labels is not None and len(fold_labels) != len(folds):
        raise ValueError("Supply one training and validation label pair per fold.")

    positions = np.arange(len(index))
    coverage = np.zeros(len(index), dtype=np.intp)
    validated = []
    for offset, fold in enumerate(folds):
        train, validation = fold
        for partition in fold:
            if (
                partition.ndim != 1
                or not np.issubdtype(partition.dtype, np.integer)
                or partition.size == 0
            ):
                raise ValueError("Fold positions must be nonempty 1D integer arrays.")
        if not np.array_equal(np.sort(np.concatenate(fold)), positions):
            raise ValueError(
                f"Fold {offset + 1} must partition the supplied rows without "
                "overlap or omissions."
            )
        if fold_labels is None:
            train_labels, validation_labels = labels[train], labels[validation]
        else:
            fold_train_labels, fold_validation_labels = fold_labels[offset]
            train_labels = _validate_labels(fold_train_labels, index.take(train))
            validation_labels = _validate_labels(
                fold_validation_labels, index.take(validation)
            )
        for partition_labels in (train_labels, validation_labels):
            if np.unique(partition_labels).size != 2:
                raise ValueError(f"Both classes must be present in fold {offset + 1}.")
        coverage[validation] += 1
        validated.append((fold, train_labels, validation_labels))
    if not np.all(coverage == 1):
        raise ValueError("Each supplied row must appear exactly once in validation.")
    return validated


def _positive_scores(
    model: Pipeline, features: pd.DataFrame
) -> tuple[NDArray[np.float64] | None, str | None, str | None]:
    reasons = []
    for method in ("predict_proba", "decision_function"):
        scorer = getattr(model, method, None)
        if scorer is None:
            continue
        classes = np.asarray(getattr(model, "classes_", ()))
        if classes.shape != (2,) or not np.array_equal(np.sort(classes), [0, 1]):
            return None, None, "Estimator has no verified binary class ordering."
        positive = int(np.flatnonzero(classes == 1)[0])
        try:
            output = scorer(features)
        except NotImplementedError:
            reasons.append(f"{method} is unavailable for this configuration.")
            continue
        try:
            output = np.asarray(output, dtype=np.float64)
        except (TypeError, ValueError):
            reasons.append(f"{method} did not supply numeric scores.")
            continue
        if output.shape == (len(features), 2):
            scores = output[:, positive]
        elif method == "decision_function" and output.shape == (len(features),):
            scores = output if positive == 1 else -output
        else:
            reasons.append(f"{method} returned an unsupported score shape.")
            continue
        if not np.isfinite(scores).all():
            reasons.append(f"{method} supplied nonfinite positive-class scores.")
        elif np.all(scores == scores[0]):
            reasons.append(f"{method} supplied constant positive-class scores.")
        elif method == "predict_proba" and np.any((scores < 0) | (scores > 1)):
            reasons.append(f"{method} supplied positive-class values outside [0, 1].")
        elif method == "predict_proba" and np.isin(scores, [0.0, 1.0]).all():
            reasons.append(f"{method} supplied only binary values.")
        else:
            return scores, method, None
    reason = (
        " ".join(reasons)
        or "Estimator supplies neither probability nor decision scores."
    )
    return None, None, reason


def _classification_metrics(
    truth: NDArray[np.intp],
    predictions: NDArray[np.intp],
    scores: NDArray[np.float64] | None,
) -> tuple[dict[str, float], NDArray[np.intp]]:
    metrics = {
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(
            precision_score(truth, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(truth, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(truth, predictions, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "average_precision": float("nan"),
        "roc_auc": float("nan"),
    }
    if scores is not None:
        metrics["average_precision"] = float(
            average_precision_score(truth, scores, pos_label=1)
        )
        metrics["roc_auc"] = float(roc_auc_score(truth, scores))
    return metrics, confusion_matrix(truth, predictions, labels=[0, 1])


def evaluate_oof(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: Sequence[ValidationFold],
    *,
    fold_labels: Sequence[FoldLabels] | None = None,
) -> OOFResult:
    """Evaluate shared positional folds with fixed or explicitly supplied labels.

    Pass raw, allowlisted predictors so every learned pipeline step is fitted
    within the fold. Fold summary standard deviations are descriptive (ddof=0).
    """
    if not X.index.is_unique:
        raise ValueError("Feature row indices must be unique.")
    labels = _validate_labels(y, X.index)
    labeled_folds = _validate_folds(X.index, labels, folds, fold_labels)
    oof_truth = np.empty(len(X), dtype=np.intp)
    oof_predictions = np.empty_like(oof_truth)
    scores_by_row = np.full(len(X), np.nan)
    records = []

    with threadpool_limits(limits=1):
        for fold_number, ((train, validation), train_y, validation_y) in enumerate(
            labeled_folds, start=1
        ):
            model = clone(pipeline)
            train_X, validation_X = X.iloc[train], X.iloc[validation]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                started = perf_counter()
                model.fit(train_X, train_y)
                fit_seconds = perf_counter() - started
                started = perf_counter()
                predictions = np.asarray(model.predict(validation_X))
                scores, score_method, score_reason = _positive_scores(
                    model, validation_X
                )
                predict_seconds = perf_counter() - started
            if (
                predictions.shape != validation_y.shape
                or not np.isin(predictions, [0, 1]).all()
            ):
                raise ValueError(
                    f"Fold {fold_number} requires one binary prediction per row."
                )
            metrics, confusion = _classification_metrics(
                validation_y, predictions, scores
            )
            tn, fp, fn, tp = confusion.ravel()
            train_0, train_1 = np.bincount(train_y, minlength=2)
            validation_0, validation_1 = np.bincount(validation_y, minlength=2)
            records.append(
                {
                    "fold": fold_number,
                    "n_train": len(train),
                    "n_validation": len(validation),
                    "train_class_0": train_0,
                    "train_class_1": train_1,
                    "validation_class_0": validation_0,
                    "validation_class_1": validation_1,
                    **metrics,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "score_method": score_method,
                    "score_reason": score_reason,
                    "warning_count": len(caught),
                    "warnings": " | ".join(
                        f"{warning.category.__name__}: {warning.message}"
                        for warning in caught
                    ),
                }
            )
            oof_truth[validation] = validation_y
            oof_predictions[validation] = predictions
            if scores is not None:
                scores_by_row[validation] = scores

    fold_metrics = pd.DataFrame.from_records(records)
    score_methods = fold_metrics["score_method"]
    pooled_scores, pooled_score_method, pooled_score_reason = None, None, None
    if score_methods.isna().any():
        reasons = fold_metrics["score_reason"].dropna().unique()
        pooled_score_reason = "At least one fold lacked a suitable score. " + " ".join(
            reasons
        )
    elif score_methods.nunique() != 1:
        pooled_score_reason = "Folds supplied different positive-class score methods."
    else:
        pooled_scores = scores_by_row
        pooled_score_method = score_methods.iloc[0]
    pooled_metrics, pooled_confusion = _classification_metrics(
        oof_truth, oof_predictions, pooled_scores
    )
    values = fold_metrics[[*pooled_metrics, "fit_seconds", "predict_seconds"]]
    metric_summary = pd.DataFrame(
        {"mean": values.mean(), "std": values.std(ddof=0), "n_folds": values.count()}
    )
    return OOFResult(
        fold_metrics=fold_metrics,
        metric_summary=metric_summary,
        pooled_metrics=pooled_metrics,
        pooled_confusion=pooled_confusion,
        pooled_score_method=pooled_score_method,
        pooled_score_reason=pooled_score_reason,
        oof_truth=oof_truth,
        oof_predictions=oof_predictions,
        oof_scores=pooled_scores,
    )
