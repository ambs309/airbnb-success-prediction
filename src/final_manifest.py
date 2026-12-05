"""Read the frozen evaluation plan and verify the reproduced development study."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from sklearn import __version__ as sklearn_version

from src.experiments import PRINCIPAL_FEATURES, registered_candidates
from src.models import build_classifier
from src.validation import N_SPLITS

REVIEWED_SOURCE_COMMIT = "e1acf9a5f110f1879aa1c883e45b90cc4df23a8a"
FROZEN_CANDIDATES = (
    "decision_tree-08",
    "logistic-06",
    "nearest_centroid-04",
    "knn-16",
)
REPRODUCTION_TOLERANCE = 1e-10


@dataclass(frozen=True)
class FrozenConfiguration:
    """A fixed estimator, with its previously measured development scores."""

    model: str
    candidate: str | None
    rank: int | None
    parameters: Mapping[str, object]
    scale_numeric: bool
    development_mean_f1: float
    baseline_mean_f1: float


@dataclass(frozen=True)
class FrozenEvaluation:
    """Reviewed inputs and model choices for the held-out experiment."""

    configurations: tuple[FrozenConfiguration, ...]
    feature_configuration: str
    dataset_sha256: str
    selected_model: str
    manifest_sha256: str
    reviewed_source_commit: str
    development_manifest_sha256: str
    selection_objective: str
    label_policy: str
    prediction_rule: str
    train_rows: int
    test_rows: int
    train_fingerprint: str
    test_fingerprint: str
    training_label_sha256: str
    training_class_counts: tuple[int, int]
    rating_q3: float
    reviews_q2: float
    inner_fold_fingerprints: tuple[tuple[str, str], ...]


def _validate_fingerprint(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(
            "Invalid SHA-256 fingerprint in the frozen evaluation manifest."
        )
    return value


def _configuration_from_record(record: dict) -> FrozenConfiguration:
    development_mean_f1 = record["development_mean_f1"]
    baseline_mean_f1 = record["baseline_mean_f1"]
    if not all(
        type(score) in (float, int) and 0 <= score <= 1
        for score in (development_mean_f1, baseline_mean_f1)
    ):
        raise ValueError("The frozen F1 scores must be between zero and one.")
    return FrozenConfiguration(
        model=record["model"],
        candidate=record["candidate"],
        rank=record["rank"],
        parameters=MappingProxyType(record["parameters"]),
        scale_numeric=record["scale_numeric"],
        development_mean_f1=development_mean_f1,
        baseline_mean_f1=baseline_mean_f1,
    )


def _validate_configurations(records: list[dict]) -> tuple[FrozenConfiguration, ...]:
    candidates = (*FROZEN_CANDIDATES, None)
    if len(records) != len(candidates):
        raise ValueError("Expected the four reviewed candidates and the dummy control.")
    registry = {row.candidate: row for row in registered_candidates()}
    dummy = build_classifier("dummy").named_steps["classifier"].get_params(deep=False)
    for rank, (record, candidate) in enumerate(
        zip(records, candidates, strict=True), 1
    ):
        if candidate is None:
            model, parameters, scale_numeric, expected_rank = (
                "dummy",
                dummy,
                False,
                None,
            )
        else:
            registered = registry[candidate]
            model = registered.model
            parameters = registered.parameters
            scale_numeric = registered.scale_numeric
            expected_rank = rank
        if (
            record["model"] != model
            or record["candidate"] != candidate
            or record["rank"] != expected_rank
            or type(record["rank"]) is not type(expected_rank)
            or record["parameters"] != parameters
            or record["scale_numeric"] is not scale_numeric
            or record["feature_configuration"] != PRINCIPAL_FEATURES
        ):
            raise ValueError(
                f"Frozen configuration differs from the reviewed {model} pipeline."
            )
    return tuple(_configuration_from_record(record) for record in records)


def load_frozen_evaluation(source: Path | bytes) -> FrozenEvaluation:
    """Load exact manifest bytes from the repository or the submission notebook."""
    manifest_bytes = source if isinstance(source, bytes) else source.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
        if (
            manifest["schema_version"] != 1
            or manifest["reviewed_source_commit"] != REVIEWED_SOURCE_COMMIT
            or manifest["scikit_learn_version"] != sklearn_version
            or manifest["feature_configuration"] != PRINCIPAL_FEATURES
            or manifest["selected_model"] != "decision_tree"
            or manifest["selection_objective"]
            != "Mean inner validation F1 for positive class 1"
            or manifest["label_policy"] != "Fixed outer-training cutoffs"
            or manifest["prediction_rule"] != "Standard estimator predict"
        ):
            raise ValueError(
                "The frozen manifest differs from the reviewed evaluation protocol."
            )
        configurations = _validate_configurations(manifest["configurations"])
        outer_split = manifest["outer_split"]
        target = manifest["training_target"]
        inner_folds = manifest["inner_fold_fingerprints"]
        if (
            outer_split["random_state"] != 42
            or outer_split["test_fraction"] != 0.2
            or outer_split["train_rows"] != 20016
            or outer_split["test_rows"] != 5004
            or target["class_counts"] != [18190, 1826]
            or target["rating_q3"] != 4.91
            or target["reviews_q2"] != 25
            or [row["fold"] for row in inner_folds] != list(range(1, N_SPLITS + 1))
        ):
            raise ValueError(
                "Dataset regression values differ from the approved experiment."
            )
        return FrozenEvaluation(
            configurations=configurations,
            feature_configuration=manifest["feature_configuration"],
            dataset_sha256=_validate_fingerprint(manifest["dataset_sha256"]),
            selected_model=manifest["selected_model"],
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            reviewed_source_commit=manifest["reviewed_source_commit"],
            development_manifest_sha256=_validate_fingerprint(
                manifest["development_manifest_sha256"]
            ),
            selection_objective=manifest["selection_objective"],
            label_policy=manifest["label_policy"],
            prediction_rule=manifest["prediction_rule"],
            train_rows=outer_split["train_rows"],
            test_rows=outer_split["test_rows"],
            train_fingerprint=_validate_fingerprint(outer_split["train_fingerprint"]),
            test_fingerprint=_validate_fingerprint(outer_split["test_fingerprint"]),
            training_label_sha256=_validate_fingerprint(target["label_sha256"]),
            training_class_counts=tuple(target["class_counts"]),
            rating_q3=target["rating_q3"],
            reviews_q2=target["reviews_q2"],
            inner_fold_fingerprints=tuple(
                (
                    _validate_fingerprint(row["train_fingerprint"]),
                    _validate_fingerprint(row["validation_fingerprint"]),
                )
                for row in inner_folds
            ),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(
            "The frozen evaluation manifest has invalid structure."
        ) from error


def _f1_matches(recorded: float, reproduced: float) -> bool:
    return isfinite(reproduced) and isclose(
        recorded,
        reproduced,
        rel_tol=REPRODUCTION_TOLERANCE,
        abs_tol=REPRODUCTION_TOLERANCE,
    )


def verify_reproduced_selections(
    frozen: FrozenEvaluation,
    selected: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    fold_diagnostics: pd.DataFrame,
) -> None:
    """Stop before test access if development metrics or choices materially differ."""
    ranked = [config for config in frozen.configurations if config.rank is not None]
    if list(selected["model"]) != [config.model for config in ranked]:
        raise ValueError(
            "Reproduced development ranks differ from the frozen manifest."
        )

    for config, row in zip(ranked, selected.itertuples(index=False), strict=True):
        if (
            (row.rank, row.candidate, row.feature_configuration, row.scale_numeric)
            != (
                config.rank,
                config.candidate,
                frozen.feature_configuration,
                config.scale_numeric,
            )
            or json.loads(row.parameters) != config.parameters
            or not _f1_matches(config.development_mean_f1, row.mean_f1)
        ):
            raise ValueError(
                f"Reproduced development result differs for {config.model}."
            )

    baseline_f1 = baseline_summary.set_index("model")["mean_f1"]
    if not baseline_f1.index.is_unique or set(baseline_f1.index) != {
        config.model for config in frozen.configurations
    }:
        raise ValueError(
            "Reproduced development baselines differ from the frozen models."
        )
    for config in frozen.configurations:
        if not _f1_matches(
            config.baseline_mean_f1, float(baseline_f1.loc[config.model])
        ):
            raise ValueError(
                f"Reproduced development baseline differs for {config.model}."
            )

    fold_rows = fold_diagnostics[
        ["fold", "train_fingerprint", "validation_fingerprint"]
    ]
    expected = tuple(
        (number, *pair) for number, pair in enumerate(frozen.inner_fold_fingerprints, 1)
    )
    if tuple(fold_rows.itertuples(index=False, name=None)) != expected:
        raise ValueError(
            "Reproduced inner fold fingerprints differ from the frozen manifest."
        )
