"""Fit the frozen pipelines on outer training and evaluate the reserved rows."""

import hashlib
import platform
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline
from sklearn.tree import export_text
from threadpoolctl import threadpool_limits

from src.data_loader import (
    RANDOM_STATE,
    TEST_FRACTION,
    load_listings,
    partition_fingerprint,
    split_listings,
)
from src.evaluation import _classification_metrics, _positive_scores
from src.final_manifest import FrozenConfiguration, FrozenEvaluation
from src.models import build_classifier, select_model_inputs
from src.target import TargetThresholds, assign_target, fit_target_thresholds


@dataclass(frozen=True)
class FinalEvaluationResult:
    """Keep row-level truth and scores in memory for constructing curves."""

    summary: pd.DataFrame
    test_class_distribution: pd.DataFrame
    logistic_coefficients: pd.DataFrame
    tree_importances: pd.DataFrame
    tree_summary: dict[str, int | str | None]
    test_truth: NDArray[np.intp]
    test_scores: Mapping[str, NDArray[np.float64]]
    provenance: dict[str, object]


@dataclass(frozen=True)
class _FittedPipeline:
    configuration: FrozenConfiguration
    pipeline: Pipeline
    fit_seconds: float
    fit_warnings: list[warnings.WarningMessage]


def _check_partitions(
    train: pd.DataFrame, test: pd.DataFrame, frozen: FrozenEvaluation
) -> None:
    if not train.index.is_unique or not test.index.is_unique:
        raise ValueError("Both outer partitions must have unique source positions.")
    if not train.index.intersection(test.index).empty:
        raise ValueError("The outer partitions overlap in source positions.")
    if (len(train), len(test)) != (frozen.train_rows, frozen.test_rows):
        raise ValueError("Outer partition sizes disagree with the frozen manifest.")
    if (partition_fingerprint(train), partition_fingerprint(test)) != (
        frozen.train_fingerprint,
        frozen.test_fingerprint,
    ):
        raise ValueError(
            "Outer partition fingerprints disagree with the frozen manifest."
        )
    if (
        train["id"]
        .astype("string")
        .str.lstrip("0")
        .isin(test["id"].astype("string").str.lstrip("0"))
        .any()
    ):
        raise ValueError("The outer partitions overlap in listing IDs.")


def _training_target(
    train: pd.DataFrame, frozen: FrozenEvaluation
) -> tuple[TargetThresholds, NDArray[np.intp]]:
    thresholds = fit_target_thresholds(train)
    if thresholds != TargetThresholds(frozen.rating_q3, frozen.reviews_q2):
        raise ValueError(
            "Training-derived thresholds disagree with the frozen manifest."
        )
    labels = assign_target(train, thresholds)
    fingerprint = hashlib.sha256(labels.to_numpy(dtype=np.int8).tobytes()).hexdigest()
    truth = labels.to_numpy(dtype=np.intp)
    if (
        fingerprint != frozen.training_label_sha256
        or tuple(np.bincount(truth, minlength=2)) != frozen.training_class_counts
    ):
        raise ValueError("Training labels disagree with the frozen manifest.")
    return thresholds, truth


def _describe_fitted_models(
    fitted: Mapping[str, _FittedPipeline],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | str | None]]:
    logistic_fit = fitted["logistic"]
    logistic = logistic_fit.pipeline.named_steps["classifier"]
    logistic_features = logistic_fit.pipeline.named_steps[
        "preprocessing"
    ].get_feature_names_out()
    if not np.array_equal(logistic.classes_, [0, 1]):
        raise ValueError("Expected Logistic Regression to expose classes [0, 1].")
    coefficients = pd.DataFrame(
        {
            "candidate": logistic_fit.configuration.candidate,
            "training_scope": "outer_training",
            "feature": logistic_features,
            "coefficient": logistic.coef_[0],
            "absolute_coefficient": np.abs(logistic.coef_[0]),
        }
    ).sort_values(
        "absolute_coefficient", ascending=False, kind="stable", ignore_index=True
    )
    tree_fit = fitted["decision_tree"]
    tree = tree_fit.pipeline.named_steps["classifier"]
    tree_features = tree_fit.pipeline.named_steps[
        "preprocessing"
    ].get_feature_names_out()
    importances = pd.DataFrame(
        {
            "candidate": tree_fit.configuration.candidate,
            "training_scope": "outer_training",
            "feature": tree_features,
            "importance": tree.feature_importances_,
        }
    ).sort_values("importance", ascending=False, kind="stable", ignore_index=True)
    rule_depth = 3
    tree_summary = {
        "candidate": tree_fit.configuration.candidate,
        "training_scope": "outer_training",
        "depth": int(tree.get_depth()),
        "leaves": int(tree.get_n_leaves()),
        "rule_summary_max_depth": rule_depth,
        "rules": export_text(
            tree, feature_names=list(tree_features), max_depth=rule_depth
        ),
    }
    return coefficients, importances, tree_summary


def _fit_pipelines(
    frozen: FrozenEvaluation, inputs: pd.DataFrame, labels: NDArray[np.intp]
) -> dict[str, _FittedPipeline]:
    pipelines = []
    for configuration in frozen.configurations:
        pipeline = build_classifier(
            configuration.model,
            frozen.feature_configuration,
            parameters=configuration.parameters,
            scale_numeric=configuration.scale_numeric,
        )
        if pipeline.named_steps["classifier"].get_params(deep=False) != dict(
            configuration.parameters
        ):
            raise ValueError(f"Estimator parameters changed for {configuration.model}.")
        pipelines.append((configuration, pipeline))

    fitted = {}
    for configuration, pipeline in pipelines:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = perf_counter()
            pipeline.fit(inputs, labels)
            fit_seconds = perf_counter() - started
        fitted[configuration.model] = _FittedPipeline(
            configuration, pipeline, fit_seconds, caught
        )
    return fitted


def _evaluate_test(
    selected_model: str,
    fitted: Mapping[str, _FittedPipeline],
    inputs: pd.DataFrame,
    truth: NDArray[np.intp],
) -> tuple[pd.DataFrame, Mapping[str, NDArray[np.float64]]]:
    records = []
    test_scores = {}
    class_counts = np.bincount(truth, minlength=2)
    for model, fitted_model in fitted.items():
        configuration = fitted_model.configuration
        pipeline = fitted_model.pipeline
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = perf_counter()
            predictions = np.asarray(pipeline.predict(inputs))
            if (
                predictions.shape != truth.shape
                or not np.isin(predictions, [0, 1]).all()
            ):
                raise ValueError(
                    f"{model} must produce one binary prediction per test row."
                )
            if class_counts.all():
                scores, score_method, score_reason = _positive_scores(pipeline, inputs)
            else:
                scores, score_method = None, None
                score_reason = (
                    "Ranking metrics require both classes in the test partition."
                )
            predict_seconds = perf_counter() - started
            metrics, confusion = _classification_metrics(truth, predictions, scores)
        if not np.array_equal(confusion.sum(axis=1), class_counts):
            raise ValueError(
                f"Confusion counts disagree with test class sizes for {model}."
            )
        tn, fp, fn, tp = confusion.ravel()
        if scores is not None:
            test_scores[model] = scores
        model_warnings = [*fitted_model.fit_warnings, *caught]
        delta = metrics["f1"] - configuration.development_mean_f1
        records.append(
            {
                "model": model,
                "candidate": configuration.candidate,
                "rank": configuration.rank,
                "selected_in_development": model == selected_model,
                "baseline_mean_f1": configuration.baseline_mean_f1,
                "development_mean_f1": configuration.development_mean_f1,
                "f1_delta_vs_development": delta,
                "abs_f1_delta_vs_development": abs(delta),
                **metrics,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "fit_seconds": fitted_model.fit_seconds,
                "predict_seconds": predict_seconds,
                "score_method": score_method,
                "score_reason": score_reason,
                "warning_count": len(model_warnings),
                "warnings": " | ".join(
                    f"{item.category.__name__}: {item.message}"
                    for item in model_warnings
                ),
            }
        )
    summary = pd.DataFrame.from_records(records).astype({"rank": "Int64"})
    return summary, MappingProxyType(test_scores)


def evaluate_final(
    dataset_path: Path, frozen: FrozenEvaluation
) -> FinalEvaluationResult:
    """Reproduce the fixed final experiment after development verification.

    Pass the verified manifest before calling this evaluation. The five
    configurations and their development selection come solely from that manifest.
    """
    started_at = datetime.now(UTC)
    started = perf_counter()
    with dataset_path.open("rb") as source:
        dataset_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if dataset_sha256 != frozen.dataset_sha256:
        raise ValueError("Dataset SHA-256 disagrees with the frozen manifest.")

    train, test = split_listings(load_listings(dataset_path))
    _check_partitions(train, test, frozen)
    thresholds, y_train = _training_target(train, frozen)
    train_inputs = select_model_inputs(train, frozen.feature_configuration)
    with threadpool_limits(limits=1):
        fitted = _fit_pipelines(frozen, train_inputs, y_train)
        coefficients, importances, tree = _describe_fitted_models(fitted)
        y_test = assign_target(test, thresholds).to_numpy(dtype=np.intp)
        test_inputs = select_model_inputs(test, frozen.feature_configuration)
        summary, test_scores = _evaluate_test(
            frozen.selected_model, fitted, test_inputs, y_test
        )
    counts = np.bincount(y_test, minlength=2)
    distribution = pd.DataFrame(
        {"class_label": [0, 1], "count": counts, "prevalence": counts / len(y_test)}
    )
    provenance = {
        "status": "completed",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "dataset_sha256": dataset_sha256,
        "manifest_sha256": frozen.manifest_sha256,
        "development_manifest_sha256": frozen.development_manifest_sha256,
        "reviewed_source_commit": frozen.reviewed_source_commit,
        "selected_model": frozen.selected_model,
        "feature_configuration": frozen.feature_configuration,
        "selection_objective": frozen.selection_objective,
        "label_policy": frozen.label_policy,
        "prediction_rule": frozen.prediction_rule,
        "rating_q3": thresholds.rating_q3,
        "reviews_q2": thresholds.reviews_q2,
        "split_seed": RANDOM_STATE,
        "test_fraction": TEST_FRACTION,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_fingerprint": frozen.train_fingerprint,
        "test_fingerprint": frozen.test_fingerprint,
        "training_label_sha256": frozen.training_label_sha256,
        "training_class_counts": frozen.training_class_counts,
        "inner_fold_fingerprints": frozen.inner_fold_fingerprints,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }
    return FinalEvaluationResult(
        summary,
        distribution,
        coefficients,
        importances,
        tree,
        y_test,
        test_scores,
        provenance,
    )
