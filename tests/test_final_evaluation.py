"""Verify the frozen final evaluation on synthetic listing records only."""

import hashlib
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src import final_evaluation
from src.data_loader import partition_fingerprint, split_listings
from src.features import FEATURE_CONFIGURATIONS
from src.final_evaluation import evaluate_final
from src.final_manifest import FrozenConfiguration, FrozenEvaluation
from src.models import DEFAULT_SCALE_NUMERIC, build_classifier
from src.target import assign_target, fit_target_thresholds


@pytest.fixture
def artificial_study(tmp_path):
    rows = np.arange(120)
    review_group = rows % 3 == 0
    raw = pd.DataFrame(
        {
            "id": 1000 + rows,
            "host_id": 2000 + rows,
            "last_scraped": "2026-01-01",
            "review_scores_rating": np.where(review_group, 5, 4),
            "number_of_reviews": np.where(review_group, 50, 0),
            "accommodates": 1 + rows % 6,
            "bedrooms": 1 + rows % 3,
            "beds": 1 + rows % 5,
            "minimum_nights": 1 + rows % 4,
            "maximum_nights": 90 + rows % 13,
            "room_type": np.where(rows % 2, "Private room", "Entire home/apt"),
            "property_type": np.where(rows % 3, "Apartment", "House"),
            "neighbourhood_group_cleansed": np.where(rows % 2, "North", "South"),
            "bathrooms_text": np.where(rows % 3, "1 bath", "2 shared baths"),
            "amenities": np.where(rows % 2, '["Wifi","Heating"]', '["Wifi"]'),
        },
        dtype="string",
    )
    dataset = tmp_path / "synthetic.csv"
    raw.to_csv(dataset, index=False)
    train, test = split_listings(raw)
    thresholds = fit_target_thresholds(train)
    labels = assign_target(train, thresholds)
    entries = []
    for rank, (name, overrides) in enumerate(
        (
            (
                "decision_tree",
                {"max_depth": 8, "min_samples_leaf": 5, "class_weight": "balanced"},
            ),
            ("logistic", {"class_weight": "balanced"}),
            ("nearest_centroid", {"shrink_threshold": 0.5}),
            ("knn", {"weights": "distance", "p": 1}),
            ("dummy", {}),
        ),
        start=1,
    ):
        parameters = (
            build_classifier(name, parameters=overrides)
            .named_steps["classifier"]
            .get_params(deep=False)
        )
        entries.append(
            FrozenConfiguration(
                model=name,
                rank=None if name == "dummy" else rank,
                candidate=None if name == "dummy" else f"{name}-synthetic",
                parameters=parameters,
                scale_numeric=DEFAULT_SCALE_NUMERIC[name],
                development_mean_f1=0.0 if name == "dummy" else 0.30 - rank / 100,
                baseline_mean_f1=0.0 if name == "dummy" else 0.20,
            )
        )
    frozen = FrozenEvaluation(
        configurations=tuple(entries),
        feature_configuration="FS-002",
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        selected_model="decision_tree",
        manifest_sha256="b" * 64,
        reviewed_source_commit="a" * 40,
        development_manifest_sha256="c" * 64,
        selection_objective="mean positive-class F1",
        label_policy="fixed thresholds",
        prediction_rule="standard estimator rule",
        train_rows=len(train),
        test_rows=len(test),
        train_fingerprint=partition_fingerprint(train),
        test_fingerprint=partition_fingerprint(test),
        training_label_sha256=hashlib.sha256(labels.to_numpy().tobytes()).hexdigest(),
        training_class_counts=tuple(np.bincount(labels, minlength=2).tolist()),
        rating_q3=thresholds.rating_q3,
        reviews_q2=thresholds.reviews_q2,
        inner_fold_fingerprints=(),
    )
    return dataset, frozen, train, test, labels, thresholds


def test_real_pipelines_fit_only_training_and_never_reelect_on_test(
    artificial_study, monkeypatch
):
    dataset, frozen, train, test, y_train, thresholds = artificial_study
    expected_test_y = assign_target(test, thresholds).to_numpy()
    fitted_steps = []
    target_calls = []
    fit = Pipeline.fit
    predict = Pipeline.predict
    predict_proba = Pipeline.predict_proba
    scores = np.where(expected_test_y == 1, 0.8, 0.2)
    scores[np.flatnonzero(expected_test_y == 1)[0]] = 0.3
    scores[np.flatnonzero(expected_test_y == 0)[0]] = 0.7

    def track_fit(pipeline, X, y):
        classifier = pipeline.named_steps["classifier"]
        configuration = frozen.configurations[len(fitted_steps)]
        assert classifier.get_params(deep=False) == configuration.parameters
        assert X.index.equals(train.index)
        assert tuple(X.columns) == FEATURE_CONFIGURATIONS["FS-002"].raw_columns
        np.testing.assert_array_equal(y, y_train)
        fitted_steps.append(pipeline)
        if configuration.model == "logistic":
            warnings.warn("Synthetic fit notice", UserWarning, stacklevel=2)
        return fit(pipeline, X, y)

    def mock_predict(pipeline, X):
        assert X.index.equals(test.index)
        if pipeline is fitted_steps[0]:
            return np.zeros(len(X), dtype=int)
        if pipeline is fitted_steps[1]:
            return (scores > 0.5).astype(int)
        return predict(pipeline, X)

    def mock_predict_proba(pipeline, X):
        assert X.index.equals(test.index)
        if pipeline is fitted_steps[1]:
            return np.column_stack((1 - scores, scores))
        return predict_proba(pipeline, X)

    def track_thresholds(frame):
        assert frame.index.equals(train.index)
        return fit_target_thresholds(frame)

    def track_assign(frame, actual_thresholds):
        assert actual_thresholds == thresholds
        if target_calls:
            assert len(fitted_steps) == 5
        target_calls.append(frame.index.tolist())
        return assign_target(frame, actual_thresholds)

    monkeypatch.setattr(Pipeline, "fit", track_fit)
    monkeypatch.setattr(Pipeline, "predict", mock_predict)
    monkeypatch.setattr(Pipeline, "predict_proba", mock_predict_proba)
    monkeypatch.setattr(final_evaluation, "fit_target_thresholds", track_thresholds)
    monkeypatch.setattr(final_evaluation, "assign_target", track_assign)
    result = evaluate_final(dataset, frozen)

    assert len({id(pipeline) for pipeline in fitted_steps}) == 5
    assert target_calls == [train.index.tolist(), test.index.tolist()]
    summary = result.summary.set_index("model")
    assert summary.loc["decision_tree", "f1"] == 0
    assert summary["f1"].idxmax() != "decision_tree"
    assert summary.index[summary["selected_in_development"]].tolist() == [
        "decision_tree"
    ]
    assert result.provenance["selected_model"] == frozen.selected_model
    assert result.provenance["status"] == "completed"
    assert result.provenance["manifest_sha256"] == frozen.manifest_sha256
    assert result.provenance["test_fingerprint"] == frozen.test_fingerprint
    assert result.tree_summary["training_scope"] == "outer_training"
    assert result.logistic_coefficients["training_scope"].eq("outer_training").all()
    assert result.tree_importances["training_scope"].eq("outer_training").all()
    assert result.tree_summary["rules"]
    assert "dummy" not in result.test_scores
    assert "constant" in summary.loc["dummy", "score_reason"]
    assert np.isnan(summary.loc["dummy", "average_precision"])
    assert np.isnan(summary.loc["dummy", "roc_auc"])
    assert summary.loc["dummy", ["precision", "recall", "f1"]].eq(0).all()

    class_0, class_1 = np.bincount(expected_test_y)
    assert result.test_class_distribution["count"].tolist() == [class_0, class_1]
    assert np.all(summary["tn"] + summary["fp"] == class_0)
    assert np.all(summary["fn"] + summary["tp"] == class_1)
    logistic = summary.loc["logistic"]
    assert logistic[["tn", "fp", "fn", "tp"]].tolist() == [
        class_0 - 1,
        1,
        1,
        class_1 - 1,
    ]
    assert logistic["f1"] == pytest.approx((class_1 - 1) / class_1)
    assert logistic["roc_auc"] == pytest.approx(1 - 1 / (class_0 * class_1))
    assert logistic["average_precision"] == pytest.approx(
        average_precision_score(expected_test_y, scores)
    )
    assert logistic["abs_f1_delta_vs_development"] == abs(
        logistic["f1_delta_vs_development"]
    )
    assert logistic["warning_count"] == 1
    assert logistic["warnings"] == "UserWarning: Synthetic fit notice"
    np.testing.assert_array_equal(result.test_scores["logistic"], scores)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("dataset_sha256", "Dataset SHA-256"),
        ("test_fingerprint", "Outer partition fingerprints"),
        ("training_label_sha256", "Training labels"),
    ],
)
def test_wrong_fingerprint_stops_before_model_build(
    artificial_study, monkeypatch, field, message
):
    dataset, frozen, *_ = artificial_study

    def unexpected_build(*args, **kwargs):
        pytest.fail("A failed invariant must prevent final model construction.")

    monkeypatch.setattr(final_evaluation, "build_classifier", unexpected_build)
    with pytest.raises(ValueError, match=message):
        evaluate_final(dataset, replace(frozen, **{field: "0" * 64}))


def test_missing_estimator_default_stops_before_fit(artificial_study, monkeypatch):
    dataset, frozen, *_ = artificial_study
    first, *rest = frozen.configurations
    missing_default = {
        key: value for key, value in first.parameters.items() if key != "splitter"
    }

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A manifest mismatch must prevent model fitting.")

    monkeypatch.setattr(Pipeline, "fit", unexpected_fit)
    changed = replace(
        frozen, configurations=(replace(first, parameters=missing_default), *rest)
    )
    with pytest.raises(
        ValueError, match="Estimator parameters changed for decision_tree"
    ):
        evaluate_final(dataset, changed)
