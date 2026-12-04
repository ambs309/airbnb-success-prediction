"""Export and plot aggregate development evidence for the registered experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from src.experiments import Level007Results
from src.model_reporting import write_aggregate_csv
from src.models import MODEL_LABELS


def _write_json(directory: Path, name: str, values: object) -> None:
    (directory / name).write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_tables(directory: Path, results: Level007Results) -> None:
    search_columns = [
        "candidate",
        "model",
        "parameters",
        "feature_configuration",
        "scale_numeric",
        "in_search_grid",
        "is_baseline",
        "tie_order",
    ]
    tables = {
        "candidate_search_space.csv": results.candidates[search_columns],
        "candidate_summary.csv": results.candidates,
        "candidate_folds.csv": results.candidate_folds,
        "selected_configurations.csv": results.selected,
        "sensitivity_thresholds.csv": results.sensitivity_folds,
        "sensitivity_summary.csv": results.sensitivity,
        "sensitivity_fold_metrics.csv": results.sensitivity_metrics,
        "logistic_coefficients.csv": results.logistic_coefficients,
        "tree_importances.csv": results.tree_importances,
    }
    tables.update(
        {
            f"hypothesis_{name.lower()}.csv": table
            for name, table in results.hypotheses.items()
        }
    )
    for name, table in tables.items():
        write_aggregate_csv(table, directory / name)

    frozen_columns = [
        "rank",
        "model",
        "candidate",
        "feature_configuration",
        "scale_numeric",
        "parameters",
    ]
    frozen = results.selected[frozen_columns].to_dict(orient="records")
    for row in frozen:
        row["parameters"] = json.loads(row["parameters"])
    _write_json(
        directory,
        "frozen_configurations.json",
        {
            "selection_objective": "Mean inner validation F1 for positive class 1",
            "label_policy": "Fixed outer-training cutoffs",
            "configurations": frozen,
        },
    )
    candidates = results.candidates
    evaluated = candidates.loc[~candidates["is_baseline"]]
    _write_json(
        directory,
        "search_cost.json",
        {
            "registered_candidate_count": len(candidates),
            "grid_candidate_count": int(candidates["in_search_grid"].sum()),
            "reused_baseline_count": int(candidates["is_baseline"].sum()),
            "evaluated_candidate_count": len(evaluated),
            "search_wall_seconds": results.search_seconds,
            "total_fit_seconds_including_reused_baselines": float(
                candidates["total_fit_seconds"].sum()
            ),
            "total_predict_seconds_including_reused_baselines": float(
                candidates["total_predict_seconds"].sum()
            ),
            "new_candidate_fit_seconds": float(evaluated["total_fit_seconds"].sum()),
            "new_candidate_predict_seconds": float(
                evaluated["total_predict_seconds"].sum()
            ),
        },
    )
    tree = results.tree_summary.copy()
    rules = str(tree.pop("rules"))
    tree["depth"] = int(tree["depth"])
    tree["leaves"] = int(tree["leaves"])
    _write_json(directory, "tree_summary.json", tree)
    (directory / "tree_rules.txt").write_text(rules, encoding="utf-8")


def _save(figure: Figure, directory: Path, name: str) -> Path:
    path = directory / name
    figure.savefig(path, dpi=150)
    return path


def _plot_baseline_comparison(
    directory: Path, selected: pd.DataFrame, baseline_summary: pd.DataFrame
) -> Path:
    figure = Figure(figsize=(10.5, 4.7), layout="constrained")
    ax = figure.subplots()
    models = selected["model"].tolist()
    baseline = baseline_summary.set_index("model").loc[models]
    positions = np.arange(len(models))
    for offset, frame, name, color in (
        (-0.19, baseline, "Initial", "#6f829b"),
        (0.19, selected, "Selected", "#126d73"),
    ):
        ax.bar(
            positions + offset,
            frame["mean_f1"],
            yerr=frame["std_f1"],
            width=0.36,
            capsize=3,
            color=color,
            label=name,
        )
    ax.set_xticks(positions, [MODEL_LABELS[model] for model in models])
    ax.set(
        title="Development cross-validation: initial and selected models",
        ylabel="Mean positive-class F1 (± fold SD)",
        ylim=(0, None),
    )
    ax.legend(loc="upper right")
    return _save(figure, directory, "baseline_vs_tuned_f1.png")


def _plot_ranking_curves(directory: Path, results: Level007Results) -> list[Path]:
    scored = [
        (model, result)
        for model, result in results.selected_results.items()
        if result.oof_scores is not None
    ]
    if not scored:
        return []
    pr_figure = Figure(figsize=(7.8, 5.3), layout="constrained")
    roc_figure = Figure(figsize=(7.8, 5.3), layout="constrained")
    pr, roc = pr_figure.subplots(), roc_figure.subplots()
    prevalence = scored[0][1].oof_truth.mean()
    pr.axhline(prevalence, linestyle="--", color="0.5", label="Positive prevalence")
    roc.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Random ranking")
    for model, result in scored:
        precision, recall, _ = precision_recall_curve(
            result.oof_truth, result.oof_scores, pos_label=1
        )
        false_positive, true_positive, _ = roc_curve(
            result.oof_truth, result.oof_scores, pos_label=1
        )
        label = MODEL_LABELS[model]
        average_precision = result.pooled_metrics["average_precision"]
        roc_auc = result.pooled_metrics["roc_auc"]
        pr.step(
            recall,
            precision,
            where="post",
            label=f"{label} (AP {average_precision:.3f})",
        )
        roc.plot(false_positive, true_positive, label=f"{label} (AUC {roc_auc:.3f})")
    pr.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Development out-of-fold precision–recall",
    )
    roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Development out-of-fold ROC",
    )
    for ax in (pr, roc):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend()
    return [
        _save(pr_figure, directory, "precision_recall.png"),
        _save(roc_figure, directory, "roc.png"),
    ]


def _plot_confusion(directory: Path, results: Level007Results) -> Path:
    figure = Figure(figsize=(9.0, 7.7), layout="constrained")
    axes = figure.subplots(2, 2).flat
    matrices = [
        (model, result.pooled_confusion)
        for model, result in results.selected_results.items()
    ]
    maximum = max(matrix.max() for _, matrix in matrices)
    for ax, (model, matrix) in zip(axes, matrices, strict=True):
        ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=(0, 1)).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": maximum},
        )
        ax.set_title(MODEL_LABELS[model])
    figure.suptitle("Development out-of-fold confusion matrices")
    return _save(figure, directory, "pooled_confusion_matrices.png")


def _plot_feature_comparison(directory: Path, table: pd.DataFrame) -> Path:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    ax.bar(
        ["FS-001\nStructural", "FS-002\nEngineered", "FS-003\nPrice (exploratory)"],
        table["mean_f1"],
        yerr=table["std_f1"],
        capsize=4,
        color=["#6f829b", "#126d73", "#93632d"],
    )
    model = MODEL_LABELS[table["model"].iloc[0]]
    ax.set(
        title=f"Development cross-validation: {model} feature comparison",
        ylabel="Mean positive-class F1 (± fold SD)",
        ylim=(0, None),
    )
    return _save(figure, directory, "feature_configuration_f1.png")


def write_experiment_evidence(
    directory: Path, results: Level007Results, baseline_summary: pd.DataFrame
) -> list[Path]:
    """Write aggregate tables and return plot paths for notebook display."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_tables(directory, results)
    return [
        _plot_baseline_comparison(directory, results.selected, baseline_summary),
        *_plot_ranking_curves(directory, results),
        _plot_confusion(directory, results),
        _plot_feature_comparison(directory, results.hypotheses["H5"]),
    ]
