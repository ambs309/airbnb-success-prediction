"""Run the registered development comparisons on the shared training folds."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.tree import export_text

from src.evaluation import OOFResult, evaluate_oof
from src.models import (
    DEFAULT_SCALE_NUMERIC,
    MODEL_NAMES,
    build_classifier,
    select_model_inputs,
)
from src.target import assign_target, fit_target_thresholds
from src.validation import ValidationFolds

PRINCIPAL_FEATURES = "FS-002"
INTERPRETATION_FOLD = 1
TREE_RULE_DEPTH = 3

# Across-family ties prefer a linear boundary, then fewer distance prototypes,
# then instance-based neighborhoods, and finally recursive partitioning.
FAMILY_TIE_ORDER = ("logistic", "nearest_centroid", "knn", "decision_tree")
CLASS_WEIGHTS = (None, "balanced")

type Parameters = dict[str, str | int | float | None]


@dataclass(frozen=True)
class Candidate:
    """A complete, ordered estimator configuration registered for principal CV."""

    candidate: str
    model: str
    parameters: Parameters
    feature_configuration: str
    scale_numeric: bool
    in_search_grid: bool
    is_baseline: bool
    tie_order: int


@dataclass(frozen=True)
class CandidateRun:
    """Performance of one registered configuration."""

    configuration: Candidate
    result: OOFResult


@dataclass(frozen=True)
class Level007Results:
    """Development evidence and the four frozen principal configurations."""

    runs: tuple[CandidateRun, ...]
    candidates: pd.DataFrame
    candidate_folds: pd.DataFrame
    selected: pd.DataFrame
    selected_results: dict[str, OOFResult]
    hypotheses: dict[str, pd.DataFrame]
    sensitivity_folds: pd.DataFrame
    sensitivity: pd.DataFrame
    sensitivity_metrics: pd.DataFrame
    logistic_coefficients: pd.DataFrame
    tree_importances: pd.DataFrame
    tree_summary: dict[str, int | str]
    search_seconds: float


def _initial_parameters(model: str) -> Parameters:
    return build_classifier(model).named_steps["classifier"].get_params(deep=False)


def registered_candidates() -> tuple[Candidate, ...]:
    """Return all eligible principal candidates in the declared family tie order.

    Logistic order prefers stronger regularization then no class weighting.
    KNN prefers larger neighborhoods, uniform weights and Euclidean distance.
    Centroid prefers unshrunk prototypes, with Euclidean first, then stronger
    shrinkage among the Euclidean alternatives. Manhattan shrinkage is outside
    the approved grid. Trees prefer lower depth, larger leaves and no class
    weighting, with the original unconstrained default last.
    """
    grids = {
        "logistic": [
            {"C": c, "class_weight": weight}
            for c, weight in product((0.01, 0.1, 1.0, 10.0), CLASS_WEIGHTS)
        ],
        "knn": [
            {
                "n_neighbors": neighbors,
                "weights": weights,
                "p": p,
                "metric": "minkowski",
            }
            for neighbors, weights, p in product(
                (61, 31, 15, 5), ("uniform", "distance"), (2, 1)
            )
        ],
        "nearest_centroid": [
            {"metric": "euclidean", "shrink_threshold": None},
            {"metric": "manhattan", "shrink_threshold": None},
            *(
                {"metric": "euclidean", "shrink_threshold": amount}
                for amount in (1.0, 0.5, 0.1)
            ),
        ],
        "decision_tree": [
            {"max_depth": depth, "min_samples_leaf": leaf, "class_weight": weight}
            for depth, leaf, weight in product((4, 8, 16, None), (25, 5), CLASS_WEIGHTS)
        ],
    }
    candidates = []
    for model in FAMILY_TIE_ORDER:
        initial = _initial_parameters(model)
        configurations = [initial | overrides for overrides in grids[model]]
        if initial not in configurations:
            configurations.append(initial)
        for tie_order, parameters in enumerate(configurations, start=1):
            candidates.append(
                Candidate(
                    candidate=f"{model}-{tie_order:02}",
                    model=model,
                    parameters=parameters,
                    feature_configuration=PRINCIPAL_FEATURES,
                    scale_numeric=DEFAULT_SCALE_NUMERIC[model],
                    in_search_grid=tie_order <= len(grids[model]),
                    is_baseline=parameters == initial,
                    tie_order=tie_order,
                )
            )
    return tuple(candidates)


def _rank_key(run: CandidateRun) -> tuple[float, float, int, int]:
    metrics = run.result.metric_summary.loc["f1"]
    candidate = run.configuration
    return (
        -float(metrics["mean"]),
        float(metrics["std"]),
        FAMILY_TIE_ORDER.index(candidate.model),
        candidate.tie_order,
    )


def _select(runs: tuple[CandidateRun, ...]) -> tuple[CandidateRun, ...]:
    family_winners = [
        min((run for run in runs if run.configuration.model == model), key=_rank_key)
        for model in FAMILY_TIE_ORDER
    ]
    return tuple(sorted(family_winners, key=_rank_key))


def _metric_record(result: OOFResult) -> dict[str, float | int | str | None]:
    summaries = {
        f"{statistic}_{metric}": float(values[statistic])
        for metric, values in result.metric_summary.iterrows()
        for statistic in ("mean", "std")
    }
    return {
        **summaries,
        **{
            f"pooled_{metric}": value for metric, value in result.pooled_metrics.items()
        },
        **dict(
            zip(
                ("tn", "fp", "fn", "tp"),
                result.pooled_confusion.ravel().tolist(),
                strict=True,
            )
        ),
        "total_fit_seconds": float(result.fold_metrics["fit_seconds"].sum()),
        "total_predict_seconds": float(result.fold_metrics["predict_seconds"].sum()),
        "total_warnings": int(result.fold_metrics["warning_count"].sum()),
        "pooled_score_method": result.pooled_score_method,
        "pooled_score_reason": result.pooled_score_reason,
    }


def _candidate_record(configuration: Candidate) -> dict[str, int | str | bool]:
    return {
        "candidate": configuration.candidate,
        "model": configuration.model,
        "parameters": json.dumps(configuration.parameters, sort_keys=True),
        "feature_configuration": configuration.feature_configuration,
        "scale_numeric": configuration.scale_numeric,
        "in_search_grid": configuration.in_search_grid,
        "is_baseline": configuration.is_baseline,
        "tie_order": configuration.tie_order,
    }


def _search_tables(
    runs: tuple[CandidateRun, ...], selected_runs: tuple[CandidateRun, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame(
        _candidate_record(run.configuration) | _metric_record(run.result)
        for run in runs
    )
    per_fold = pd.concat(
        [
            run.result.fold_metrics.assign(**_candidate_record(run.configuration))
            for run in runs
        ],
        ignore_index=True,
    )
    selected = (
        summary.set_index("candidate", drop=False)
        .loc[[run.configuration.candidate for run in selected_runs]]
        .reset_index(drop=True)
    )
    selected.insert(0, "rank", range(1, len(selected) + 1))
    return summary, per_fold, selected


def _fold_local_targets(
    train_df: pd.DataFrame, y_train: pd.Series, folds: ValidationFolds
) -> tuple[tuple[tuple[pd.Series, pd.Series], ...], pd.DataFrame]:
    labels = []
    records = []
    for fold, (train_positions, validation_positions) in enumerate(folds, start=1):
        training = train_df.iloc[train_positions]
        validation = train_df.iloc[validation_positions]
        thresholds = fit_target_thresholds(training)
        local_train = assign_target(training, thresholds)
        local_validation = assign_target(validation, thresholds)
        labels.append((local_train, local_validation))

        record = {
            "fold": fold,
            "rating_q3": thresholds.rating_q3,
            "reviews_q2": thresholds.reviews_q2,
        }
        for part, fixed, local in (
            ("train", y_train.iloc[train_positions], local_train),
            ("validation", y_train.iloc[validation_positions], local_validation),
        ):
            record.update(
                {
                    f"{part}_rows": len(local),
                    f"fixed_{part}_class_1": int(fixed.sum()),
                    f"local_{part}_class_1": int(local.sum()),
                    f"fixed_{part}_positive_fraction": float(fixed.mean()),
                    f"local_{part}_positive_fraction": float(local.mean()),
                    f"{part}_labels_changed": int(fixed.ne(local).sum()),
                }
            )
        records.append(record)
    return tuple(labels), pd.DataFrame(records)


def _interpret_selected(
    selected_runs: tuple[CandidateRun, ...],
    inputs: pd.DataFrame,
    y_train: pd.Series,
    folds: ValidationFolds,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | str]]:
    fitted = {}
    train_positions = folds[INTERPRETATION_FOLD - 1][0]
    for run in selected_runs:
        entry = run.configuration
        if entry.model in ("logistic", "decision_tree"):
            pipeline = build_classifier(
                entry.model,
                entry.feature_configuration,
                parameters=entry.parameters,
                scale_numeric=entry.scale_numeric,
            )
            pipeline.fit(inputs.iloc[train_positions], y_train.iloc[train_positions])
            fitted[entry.model] = (
                entry.candidate,
                pipeline.named_steps["classifier"],
                pipeline.named_steps["preprocessing"].get_feature_names_out(),
            )

    logistic_candidate, logistic, logistic_features = fitted["logistic"]
    if not np.array_equal(logistic.classes_, [0, 1]):
        raise ValueError("Expected Logistic Regression to expose classes [0, 1].")
    coefficients = pd.DataFrame(
        {
            "candidate": logistic_candidate,
            "fold": INTERPRETATION_FOLD,
            "feature": logistic_features,
            "coefficient": logistic.coef_[0],
            "absolute_coefficient": np.abs(logistic.coef_[0]),
        }
    ).sort_values(
        "absolute_coefficient", ascending=False, kind="stable", ignore_index=True
    )

    tree_candidate, tree, tree_features = fitted["decision_tree"]
    importances = pd.DataFrame(
        {
            "candidate": tree_candidate,
            "fold": INTERPRETATION_FOLD,
            "feature": tree_features,
            "importance": tree.feature_importances_,
        }
    ).sort_values("importance", ascending=False, kind="stable", ignore_index=True)
    tree_summary = {
        "candidate": tree_candidate,
        "fold": INTERPRETATION_FOLD,
        "depth": tree.get_depth(),
        "leaves": tree.get_n_leaves(),
        "rule_summary_max_depth": TREE_RULE_DEPTH,
        "rules": export_text(
            tree, feature_names=list(tree_features), max_depth=TREE_RULE_DEPTH
        ),
    }
    return coefficients, importances, tree_summary


def run_level007(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    folds: ValidationFolds,
    baseline_results: Mapping[str, OOFResult],
) -> Level007Results:
    """Evaluate the search and controls on outer-training rows only.

    Supply the LEVEL 006 baseline results from the same raw inputs, fixed
    labels and fold positions so exact baseline configurations can be reused.
    """
    registered = registered_candidates()
    if set(baseline_results) != set(MODEL_NAMES):
        raise ValueError("Provide the complete approved LEVEL 006 baseline comparison.")
    if not train_df.index.equals(y_train.index) or any(
        not np.array_equal(result.oof_truth, y_train)
        or len(result.fold_metrics) != len(folds)
        for result in baseline_results.values()
    ):
        raise ValueError(
            "Baseline results must match the supplied label order and fold count."
        )

    inputs = {
        configuration: select_model_inputs(train_df, configuration)
        for configuration in ("FS-001", PRINCIPAL_FEATURES, "FS-003")
    }

    def run_fixed(
        model: str,
        parameters: Parameters,
        *,
        configuration: str = PRINCIPAL_FEATURES,
        scale_numeric: bool | None = None,
    ) -> OOFResult:
        scale = DEFAULT_SCALE_NUMERIC[model] if scale_numeric is None else scale_numeric
        key = (model, configuration, scale, tuple(sorted(parameters.items())))
        if key not in evaluated:
            pipeline = build_classifier(
                model, configuration, parameters=parameters, scale_numeric=scale
            )
            evaluated[key] = evaluate_oof(
                pipeline, inputs[configuration], y_train, folds
            )
        return evaluated[key]

    initial_parameters = {model: _initial_parameters(model) for model in MODEL_NAMES}
    evaluated = {
        (
            model,
            PRINCIPAL_FEATURES,
            DEFAULT_SCALE_NUMERIC[model],
            tuple(sorted(initial_parameters[model].items())),
        ): result
        for model, result in baseline_results.items()
    }
    started = perf_counter()
    runs = tuple(
        CandidateRun(
            entry,
            run_fixed(entry.model, entry.parameters, scale_numeric=entry.scale_numeric),
        )
        for entry in registered
    )
    search_seconds = perf_counter() - started
    selected_runs = _select(runs)
    candidates, candidate_folds, selected = _search_tables(runs, selected_runs)
    selected_results = {run.configuration.model: run.result for run in selected_runs}
    winner = selected_runs[0].configuration

    dummy_metrics = _metric_record(baseline_results["dummy"])
    h1 = pd.concat(
        [pd.DataFrame([{"model": "dummy", **dummy_metrics}]), selected],
        ignore_index=True,
    )
    h1["f1_improvement_vs_dummy"] = h1["mean_f1"] - dummy_metrics["mean_f1"]
    h2 = selected[selected["model"].isin(("logistic", "knn", "decision_tree"))].copy()
    h2["f1_difference_vs_logistic"] = (
        h2["mean_f1"] - h2.loc[h2["model"].eq("logistic"), "mean_f1"].iloc[0]
    )

    h3 = pd.DataFrame(
        {
            "model": model,
            "scale_numeric": scale,
            **_metric_record(
                run_fixed(model, initial_parameters[model], scale_numeric=scale)
            ),
        }
        for model, scale in product(("knn", "nearest_centroid"), (True, False))
    )
    h4 = pd.DataFrame(
        {
            "model": model,
            "class_weight": "none" if weight is None else weight,
            **_metric_record(
                run_fixed(model, initial_parameters[model] | {"class_weight": weight})
            ),
        }
        for model, weight in product(("logistic", "decision_tree"), CLASS_WEIGHTS)
    )
    h5 = pd.DataFrame(
        {
            "model": winner.model,
            "feature_configuration": configuration,
            "exploratory": configuration == "FS-003",
            **_metric_record(
                run_fixed(
                    winner.model,
                    winner.parameters,
                    configuration=configuration,
                    scale_numeric=winner.scale_numeric,
                )
            ),
        }
        for configuration in ("FS-001", PRINCIPAL_FEATURES, "FS-003")
    )
    h5["f1_change_from_previous"] = h5["mean_f1"].diff()

    labels, sensitivity_folds = _fold_local_targets(train_df, y_train, folds)
    sensitivity_records = []
    fold_metrics = []
    for model in ("dummy", winner.model):
        if model == "dummy":
            principal = baseline_results[model]
            parameters = initial_parameters[model]
            scale_numeric = DEFAULT_SCALE_NUMERIC[model]
        else:
            principal = selected_results[model]
            parameters = winner.parameters
            scale_numeric = winner.scale_numeric
        pipeline = build_classifier(
            model,
            PRINCIPAL_FEATURES,
            parameters=parameters,
            scale_numeric=scale_numeric,
        )
        local = evaluate_oof(
            pipeline, inputs[PRINCIPAL_FEATURES], y_train, folds, fold_labels=labels
        )
        fixed_metrics = _metric_record(principal)
        local_metrics = _metric_record(local)
        for policy, metrics, result in (
            ("fixed", fixed_metrics, principal),
            ("fold_local", local_metrics, local),
        ):
            sensitivity_records.append(
                {
                    "model": model,
                    "label_policy": policy,
                    **metrics,
                    "mean_f1_difference_vs_fixed": metrics["mean_f1"]
                    - fixed_metrics["mean_f1"],
                }
            )
            fold_metrics.append(
                result.fold_metrics.assign(model=model, label_policy=policy)
            )

    coefficients, importances, tree_summary = _interpret_selected(
        selected_runs, inputs[PRINCIPAL_FEATURES], y_train, folds
    )
    return Level007Results(
        runs=runs,
        candidates=candidates,
        candidate_folds=candidate_folds,
        selected=selected,
        selected_results=selected_results,
        hypotheses={"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5},
        sensitivity_folds=sensitivity_folds,
        sensitivity=pd.DataFrame(sensitivity_records),
        sensitivity_metrics=pd.concat(fold_metrics, ignore_index=True),
        logistic_coefficients=coefficients,
        tree_importances=importances,
        tree_summary=tree_summary,
        search_seconds=search_seconds,
    )
