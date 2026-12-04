"""Export cross-validation evidence without persisting row-level results."""

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from src.evaluation import OOFResult
from src.models import DEFAULT_SCALE_NUMERIC


def write_aggregate_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def write_baseline_evidence(
    directory: Path,
    results: Mapping[str, OOFResult],
    parameters: Mapping[str, Mapping[str, object]],
) -> pd.DataFrame:
    """Save baseline fold metrics, pooled metrics and actual parameters."""
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    folds = []
    for model, result in results.items():
        record = {"model": model, "scale_numeric": DEFAULT_SCALE_NUMERIC[model]}
        for metric, summary in result.metric_summary.iterrows():
            record[f"mean_{metric}"] = summary["mean"]
            record[f"std_{metric}"] = summary["std"]
            record[f"available_folds_{metric}"] = int(summary["n_folds"])
        record.update(
            {
                f"pooled_{metric}": score
                for metric, score in result.pooled_metrics.items()
            }
        )
        record.update(
            dict(
                zip(
                    ("tn", "fp", "fn", "tp"),
                    result.pooled_confusion.ravel(),
                    strict=True,
                )
            )
        )
        record["total_fit_seconds"] = result.fold_metrics["fit_seconds"].sum()
        record["total_predict_seconds"] = result.fold_metrics["predict_seconds"].sum()
        record["pooled_score_method"] = result.pooled_score_method
        record["pooled_score_reason"] = result.pooled_score_reason
        records.append(record)
        folds.append(result.fold_metrics.assign(model=model))

    summary = pd.DataFrame(records)
    write_aggregate_csv(summary, directory / "baseline_summary.csv")
    write_aggregate_csv(
        pd.concat(folds, ignore_index=True), directory / "baseline_folds.csv"
    )
    (directory / "baseline_parameters.json").write_text(
        json.dumps(parameters, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
