"""Export aggregate evidence from a completed frozen held-out evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from src.final_evaluation import FinalEvaluationResult
from src.final_manifest import FrozenEvaluation
from src.model_reporting import write_aggregate_csv

_MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "logistic": "Logistic Regression",
    "nearest_centroid": "Nearest Centroid",
    "knn": "KNN",
    "dummy": "Majority Dummy",
}


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_tables(
    directory: Path, result: FinalEvaluationResult, frozen: FrozenEvaluation
) -> None:
    summary = result.summary.assign(
        observed_test_f1_rank=result.summary["f1"]
        .rank(ascending=False, method="min")
        .astype("Int64")
    )
    confusion_columns = [
        "model",
        "selected_in_development",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    comparison_columns = [
        "model",
        "candidate",
        "rank",
        "selected_in_development",
        "baseline_mean_f1",
        "development_mean_f1",
        "f1",
        "f1_delta_vs_development",
        "abs_f1_delta_vs_development",
        "observed_test_f1_rank",
    ]
    tables = {
        "final_evaluation_summary.csv": summary,
        "final_confusion_matrices.csv": summary[confusion_columns],
        "test_class_distribution.csv": result.test_class_distribution,
        "cv_test_comparison.csv": summary[comparison_columns],
        "logistic_coefficients.csv": result.logistic_coefficients,
        "tree_importances.csv": result.tree_importances,
    }
    for filename, table in tables.items():
        write_aggregate_csv(table, directory / filename)

    _write_json(directory / "execution_provenance.json", result.provenance)
    _write_json(
        directory / "frozen_manifest_reference.json",
        {
            "versioned_path": "configs/final_evaluation.json",
            "sha256": frozen.manifest_sha256,
            "reviewed_source_commit": frozen.reviewed_source_commit,
        },
    )
    tree = result.tree_summary.copy()
    rules = str(tree.pop("rules"))
    _write_json(directory / "tree_summary.json", tree)
    (directory / "tree_rules.txt").write_text(rules, encoding="utf-8")


def _save_figure(figure: Figure, directory: Path, filename: str) -> Path:
    path = directory / filename
    figure.savefig(path, dpi=150, backend="agg")
    return path


def _metric_comparison(directory: Path, summary: pd.DataFrame) -> Path:
    figure = Figure(figsize=(9.5, 5), layout="constrained")
    axes = figure.subplots()
    positions = np.arange(len(summary))
    for offset, metric, label, color in (
        (-0.24, "f1", "F1", "#126d73"),
        (-0.08, "precision", "Precision", "#395a8a"),
        (0.08, "recall", "Recall", "#93632d"),
        (0.24, "balanced_accuracy", "Balanced accuracy", "#69468b"),
    ):
        axes.bar(
            positions + offset, summary[metric], width=0.15, label=label, color=color
        )
    labels = [
        f"{_MODEL_LABELS[row.model]}{'*' if row.selected_in_development else ''}"
        for row in summary.itertuples()
    ]
    axes.set_xticks(positions, labels)
    axes.set(
        title="Frozen classifiers on the held-out test partition",
        ylabel="Test metric",
        xlabel="* Selected before the test by development F1",
        ylim=(0, 1),
    )
    axes.legend(ncols=2)
    return _save_figure(figure, directory, "final_metric_comparison.png")


def _confusion_matrices(directory: Path, summary: pd.DataFrame) -> Path:
    figure = Figure(figsize=(10.5, 7), layout="constrained")
    axes = figure.subplots(2, 3).ravel()
    maximum = summary[["tn", "fp", "fn", "tp"]].to_numpy().max()
    for ax, row in zip(axes, summary.itertuples(), strict=False):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ConfusionMatrixDisplay(matrix, display_labels=(0, 1)).plot(
            ax=ax,
            colorbar=False,
            cmap="Blues",
            values_format="d",
            im_kw={"vmin": 0, "vmax": maximum},
        )
        title = _MODEL_LABELS[row.model]
        if row.selected_in_development:
            title += "\nSelected in development"
        ax.set_title(title)
    for ax in axes[len(summary) :]:
        ax.set_axis_off()
    figure.suptitle("Held-out test confusion matrices")
    return _save_figure(figure, directory, "final_confusion_matrices.png")


def _ranking_curves(directory: Path, result: FinalEvaluationResult) -> list[Path]:
    if not result.test_scores:
        return []
    pr_figure = Figure(figsize=(7.8, 5.3), layout="constrained")
    roc_figure = Figure(figsize=(7.8, 5.3), layout="constrained")
    pr, roc = pr_figure.subplots(), roc_figure.subplots()
    prevalence = result.test_truth.mean()
    pr.axhline(prevalence, linestyle="--", color="0.5", label="Positive prevalence")
    roc.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Random ranking")
    for row in result.summary.itertuples():
        if row.model not in result.test_scores:
            continue
        scores = result.test_scores[row.model]
        precision, recall, _ = precision_recall_curve(
            result.test_truth, scores, pos_label=1
        )
        fpr, tpr, _ = roc_curve(result.test_truth, scores, pos_label=1)
        name = _MODEL_LABELS[row.model]
        pr.step(
            recall,
            precision,
            where="post",
            label=f"{name} (AP {row.average_precision:.3f})",
        )
        roc.plot(fpr, tpr, label=f"{name} (AUC {row.roc_auc:.3f})")
    pr.set(
        title="Held-out test precision–recall curves",
        xlabel="Recall",
        ylabel="Precision",
    )
    roc.set(
        title="Held-out test ROC curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    for ax in (pr, roc):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend()
    return [
        _save_figure(pr_figure, directory, "final_precision_recall.png"),
        _save_figure(roc_figure, directory, "final_roc.png"),
    ]


def write_final_evidence(
    directory: Path, result: FinalEvaluationResult, frozen: FrozenEvaluation
) -> list[Path]:
    """Write aggregate tables and figures without serializing row-level arrays."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_tables(directory, result, frozen)
    return [
        _metric_comparison(directory, result.summary),
        _confusion_matrices(directory, result.summary),
        *_ranking_curves(directory, result),
    ]
