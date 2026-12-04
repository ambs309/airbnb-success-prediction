from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from src import experiments
from src.evaluation import evaluate_oof
from src.features import FEATURE_CONFIGURATIONS
from src.models import MODEL_NAMES, build_classifier, select_model_inputs
from src.target import assign_target, fit_target_thresholds
from src.validation import make_validation_folds


@pytest.fixture
def study():
    size = 100
    positions = np.arange(size)
    frame = pd.DataFrame(
        {
            "id": 1000 + positions,
            "accommodates": 1 + positions % 6,
            "bedrooms": 1 + positions % 3,
            "beds": 1 + positions % 5,
            "minimum_nights": 1 + positions % 4,
            "maximum_nights": 90 + positions % 13,
            "room_type": np.where(positions % 2, "Private room", "Entire home/apt"),
            "property_type": np.where(positions % 3, "Apartment", "House"),
            "neighbourhood_group_cleansed": np.where(positions % 2, "North", "South"),
            "bathrooms_text": np.where(positions % 3, "1 bath", "2 shared baths"),
            "amenities": np.where(positions % 2, '["Wifi","Heating"]', '["Wifi"]'),
            "price": [f"${100 + row}" for row in positions],
            "review_scores_rating": 2 + (positions % 31) / 10,
            "number_of_reviews": (positions * 11) % 70,
        },
        dtype="string",
        index=500 + positions,
    )
    labels = assign_target(frame, fit_target_thresholds(frame))
    folds = make_validation_folds(frame, labels)
    dummy = evaluate_oof(
        build_classifier("dummy"), select_model_inputs(frame), labels, folds
    )
    return frame, labels, folds, dummy


def test_registration_covers_the_exact_spaces_and_initial_configurations():
    candidates = experiments.registered_candidates()
    assert Counter(entry.model for entry in candidates if entry.in_search_grid) == {
        "logistic": 8,
        "knn": 16,
        "nearest_centroid": 5,
        "decision_tree": 16,
    }
    assert len({entry.candidate for entry in candidates}) == len(candidates) == 46
    assert {entry.model for entry in candidates if entry.is_baseline} == set(
        MODEL_NAMES
    ) - {"dummy"}
    assert all(entry.feature_configuration == "FS-002" for entry in candidates)
    assert {
        (
            entry.parameters["n_neighbors"],
            entry.parameters["weights"],
            entry.parameters["p"],
        )
        for entry in candidates
        if entry.model == "knn" and entry.parameters["metric"] == "minkowski"
    } == set(product((5, 15, 31, 61), ("uniform", "distance"), (1, 2)))
    assert {
        (entry.parameters["metric"], entry.parameters["shrink_threshold"])
        for entry in candidates
        if entry.model == "nearest_centroid"
    } == {
        ("manhattan", None),
        ("euclidean", None),
        ("euclidean", 0.1),
        ("euclidean", 0.5),
        ("euclidean", 1.0),
    }
    (decision_tree_defaults,) = (
        entry for entry in candidates if not entry.in_search_grid
    )
    assert decision_tree_defaults.is_baseline
    assert decision_tree_defaults.parameters["min_samples_leaf"] == 1


def test_selection_uses_mean_then_std_then_predeclared_order(study):
    _, _, _, dummy = study
    runs = []
    for entry in reversed(experiments.registered_candidates()):
        metrics = dummy.metric_summary.copy()
        metrics.loc["f1", "mean"] = 0.5
        metrics.loc["f1", "std"] = 0.1
        if entry.model == "decision_tree" and entry.is_baseline:
            metrics.loc["f1", "mean"] = 0.6
        if entry.model == "logistic" and entry.tie_order == 2:
            metrics.loc["f1", "std"] = 0.05
        runs.append(
            experiments.CandidateRun(entry, replace(dummy, metric_summary=metrics))
        )

    selected = experiments._select(tuple(runs))
    assert [run.configuration.model for run in selected] == [
        "decision_tree",
        "logistic",
        "nearest_centroid",
        "knn",
    ]
    assert selected[0].configuration.is_baseline
    assert [run.configuration.tie_order for run in selected[1:]] == [2, 1, 1]


def test_fold_local_thresholds_do_not_depend_on_the_validation_rows(study):
    frame, labels, folds, _ = study
    _, validation = folds[0]
    changed = frame.copy()
    changed.loc[frame.index[validation], "review_scores_rating"] = "5"
    changed.loc[frame.index[validation], "number_of_reviews"] = "999"

    original_pairs, original_report = experiments._fold_local_targets(
        frame, labels, folds
    )
    changed_pairs, changed_report = experiments._fold_local_targets(
        changed, labels, folds
    )
    keys = ["rating_q3", "reviews_q2"]
    assert_series_equal(original_report.loc[0, keys], changed_report.loc[0, keys])
    assert_series_equal(original_pairs[0][0], changed_pairs[0][0])
    assert (changed_pairs[0][1] == 1).all()
    assert not (original_pairs[0][1] == 1).all()


def test_experiment_controls_reuse_equivalents_and_preserve_the_principal_winner(
    study, monkeypatch
):
    frame, labels, folds, dummy = study
    configurations = []
    local_folds = []

    def recording_evaluator(
        pipeline, inputs, y_train, shared_folds, *, fold_labels=None
    ):
        preprocessor = pipeline.named_steps["preprocessing"]
        config = preprocessor.named_steps["features"].kw_args["configuration"]
        assert tuple(inputs.columns) == FEATURE_CONFIGURATIONS[config].raw_columns
        assert y_train is labels
        assert shared_folds is folds
        assert inputs.index.equals(frame.index)
        configurations.append(config)
        if fold_labels is not None:
            local_folds.append(fold_labels)
        return dummy

    monkeypatch.setattr(experiments, "evaluate_oof", recording_evaluator)
    output = experiments.run_level007(
        frame, labels, folds, {model: dummy for model in MODEL_NAMES}
    )

    assert len(output.candidate_folds) == 46 * len(folds)
    assert Counter(configurations) == {"FS-001": 1, "FS-002": 47, "FS-003": 1}
    assert len(local_folds) == 2
    assert local_folds[0] is local_folds[1]
    assert set(output.selected["feature_configuration"]) == {"FS-002"}
    assert output.selected.iloc[0]["model"] == "logistic"
    assert output.hypotheses["H5"]["exploratory"].tolist() == [False, False, True]
    assert output.logistic_coefficients["fold"].unique().tolist() == [1]
    assert output.tree_importances["fold"].unique().tolist() == [1]
    assert output.tree_summary["rules"].startswith("|---")
