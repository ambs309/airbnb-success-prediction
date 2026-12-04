"""Verify scoring and out-of-fold isolation using synthetic inputs."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline

from src.evaluation import evaluate_oof


class _TrackingTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        assert not hasattr(self, "fit_rows_")
        self.fit_rows_ = X.index.copy()
        self.fit_calls.append((X.index.tolist(), y.tolist()))
        return self

    def transform(self, X):
        fitted_rows = X.index.isin(self.fit_rows_)
        assert fitted_rows.all() or not fitted_rows.any()
        return X


class _KnownClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([1, 0])
        return self

    def predict(self, X):
        return (X["score"].to_numpy() > 0.5).astype(int)


class _ProbabilityClassifier(_KnownClassifier):
    def predict_proba(self, X):
        positive = X["score"].to_numpy()
        return np.column_stack((positive, 1 - positive))


class _DecisionClassifier(_ProbabilityClassifier):
    def predict_proba(self, X):
        raise NotImplementedError

    def decision_function(self, X):
        # A binary sklearn decision function is signed toward classes_[1].
        return -X["score"].to_numpy()


class _BinaryProbabilityClassifier(_ProbabilityClassifier):
    def predict_proba(self, X):
        labels = self.predict(X)
        return np.column_stack((labels, 1 - labels))


class _WarningClassifier(_KnownClassifier):
    def fit(self, X, y):
        warnings.warn(
            "Synthetic convergence warning.", ConvergenceWarning, stacklevel=2
        )
        return super().fit(X, y)


@pytest.fixture
def fold_inputs():
    X = pd.DataFrame(
        {"score": [0.1, 0.8, 0.4, 0.9, 0.2, 0.7, 0.6, 0.9]},
        index=[100, 105, 14, 113, 49, 163, 1001, 15],
    )
    y = pd.Series([0, 0, 1, 1, 0, 0, 1, 1], index=X.index)
    first, second = np.arange(4), np.arange(4, 8)
    folds = ((second, first), (first, second))
    return X, y, folds


@pytest.mark.parametrize(
    ("estimator", "score_method"),
    [
        (_ProbabilityClassifier(), "predict_proba"),
        (_DecisionClassifier(), "decision_function"),
    ],
)
def test_positive_scores_respect_reversed_class_order(
    fold_inputs, estimator, score_method
):
    result = evaluate_oof(make_pipeline(estimator), *fold_inputs)
    X, _, _ = fold_inputs
    np.testing.assert_array_equal(result.oof_scores, X["score"])
    assert result.fold_metrics["score_method"].tolist() == [score_method, score_method]
    assert result.pooled_score_method == score_method
    assert result.pooled_score_reason is None
    assert result.pooled_metrics["average_precision"] == pytest.approx(49 / 60)
    assert result.pooled_metrics["roc_auc"] == pytest.approx(0.75)


def test_confusion_metrics_and_descriptive_fold_summary(fold_inputs):
    result = evaluate_oof(make_pipeline(_ProbabilityClassifier()), *fold_inputs)
    np.testing.assert_array_equal(result.oof_predictions, [0, 1, 0, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(result.pooled_confusion, [[2, 2], [1, 3]])
    np.testing.assert_array_equal(
        result.fold_metrics[["tn", "fp", "fn", "tp"]], [[1, 1, 1, 1], [1, 1, 0, 2]]
    )
    assert result.pooled_metrics["accuracy"] == pytest.approx(0.625)
    assert result.pooled_metrics["balanced_accuracy"] == pytest.approx(0.625)
    assert result.pooled_metrics["recall"] == pytest.approx(0.75)
    assert result.pooled_metrics["precision"] == pytest.approx(0.6)
    assert result.pooled_metrics["f1"] == pytest.approx(2 / 3)
    assert result.fold_metrics["f1"].tolist() == pytest.approx([0.5, 0.8])
    assert result.metric_summary.loc["f1"].to_dict() == pytest.approx(
        {"mean": 0.65, "std": 0.15, "n_folds": 2}
    )
    assert result.fold_metrics[["fit_seconds", "predict_seconds"]].ge(0).all().all()


@pytest.mark.parametrize(
    ("estimator", "reason"),
    [
        (_KnownClassifier(), "neither"),
        (_BinaryProbabilityClassifier(), "only binary values"),
        (DummyClassifier(strategy="most_frequent"), "constant"),
    ],
)
def test_unavailable_ranking_metrics_keep_an_explicit_reason(
    fold_inputs, estimator, reason
):
    result = evaluate_oof(make_pipeline(estimator), *fold_inputs)
    assert result.oof_scores is None
    assert result.pooled_score_method is None
    assert reason in result.pooled_score_reason
    assert result.fold_metrics["score_reason"].str.contains(reason).all()
    for metric in ("average_precision", "roc_auc"):
        assert np.isnan(result.pooled_metrics[metric])
        assert result.fold_metrics[metric].isna().all()
        assert result.metric_summary.loc[metric, "n_folds"] == 0


def test_no_predicted_positives_uses_zero_division(fold_inputs):
    result = evaluate_oof(
        make_pipeline(DummyClassifier(strategy="most_frequent")), *fold_inputs
    )
    np.testing.assert_array_equal(result.pooled_confusion, [[4, 0], [4, 0]])
    assert result.pooled_metrics["precision"] == 0
    assert result.pooled_metrics["recall"] == 0
    assert result.pooled_metrics["f1"] == 0
    assert result.fold_metrics["warning_count"].eq(0).all()


def test_each_fold_fits_a_fresh_pipeline_on_training_rows_only(
    fold_inputs, monkeypatch
):
    X, y, folds = fold_inputs
    calls = []
    monkeypatch.setattr(_TrackingTransformer, "fit_calls", calls, raising=False)
    pipeline = make_pipeline(_TrackingTransformer(), _KnownClassifier())
    first_result = evaluate_oof(pipeline, *fold_inputs)
    second_result = evaluate_oof(pipeline, *fold_inputs)
    expected = [(X.index[train].tolist(), y.iloc[train].tolist()) for train, _ in folds]
    assert calls == expected * 2
    assert not hasattr(pipeline[0], "fit_rows_")
    assert not hasattr(pipeline[-1], "classes_")
    np.testing.assert_array_equal(first_result.oof_truth, y)
    np.testing.assert_array_equal(
        first_result.oof_predictions, second_result.oof_predictions
    )
    assert first_result.fold_metrics["n_validation"].sum() == len(X)


def test_fold_local_labels_are_used_for_both_fit_and_scoring(fold_inputs, monkeypatch):
    X, y, folds = fold_inputs
    calls = []
    monkeypatch.setattr(_TrackingTransformer, "fit_calls", calls, raising=False)
    fold_labels = tuple(
        (1 - y.iloc[train], 1 - y.iloc[validation]) for train, validation in folds
    )
    result = evaluate_oof(
        make_pipeline(_TrackingTransformer(), _KnownClassifier()),
        X,
        y,
        folds,
        fold_labels=fold_labels,
    )
    assert calls == [
        (labels.index.tolist(), labels.tolist()) for labels, _ in fold_labels
    ]
    np.testing.assert_array_equal(result.oof_truth, 1 - y)
    np.testing.assert_array_equal(result.pooled_confusion, [[1, 3], [2, 2]])


def test_alignment_is_validated_before_fitting(fold_inputs):
    X, y, folds = fold_inputs
    pipeline = make_pipeline(_KnownClassifier())
    with pytest.raises(ValueError, match="feature index in order"):
        evaluate_oof(pipeline, X, y.iloc[::-1], folds)
    misaligned_fold_labels = tuple(
        (y.iloc[train], y.iloc[validation[::-1]]) for train, validation in folds
    )
    with pytest.raises(ValueError, match="feature index in order"):
        evaluate_oof(pipeline, X, y, folds, fold_labels=misaligned_fold_labels)


def test_fold_overlap_and_incomplete_validation_coverage_are_rejected(fold_inputs):
    X, y, folds = fold_inputs
    pipeline = make_pipeline(_KnownClassifier())
    train, validation = folds[0]
    overlapping = (train, np.array([train[0], *validation[1:]]))
    with pytest.raises(ValueError, match="without overlap or omissions"):
        evaluate_oof(pipeline, X, y, (overlapping, folds[1]))
    with pytest.raises(ValueError, match="exactly once"):
        evaluate_oof(pipeline, X, y, (folds[0], folds[0]))


def test_convergence_warnings_are_visible_in_fold_results(fold_inputs):
    result = evaluate_oof(make_pipeline(_WarningClassifier()), *fold_inputs)
    assert result.fold_metrics["warning_count"].tolist() == [1, 1]
    assert (
        result.fold_metrics["warnings"].tolist()
        == ["ConvergenceWarning: Synthetic convergence warning."] * 2
    )
