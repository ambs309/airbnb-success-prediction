import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.final_manifest import load_frozen_evaluation, verify_reproduced_selections

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "configs/final_evaluation.json"


@pytest.fixture
def reproduced_development():
    frozen = load_frozen_evaluation(MANIFEST_PATH)
    selected = pd.DataFrame(
        [
            {
                "model": config.model,
                "candidate": config.candidate,
                "rank": config.rank,
                "parameters": json.dumps(dict(config.parameters)),
                "feature_configuration": frozen.feature_configuration,
                "scale_numeric": config.scale_numeric,
                "mean_f1": config.development_mean_f1,
            }
            for config in frozen.configurations
            if config.rank is not None
        ]
    )
    baseline_summary = pd.DataFrame(
        [(config.model, config.baseline_mean_f1) for config in frozen.configurations],
        columns=["model", "mean_f1"],
    )
    fold_diagnostics = pd.DataFrame(
        [(fold, *pair) for fold, pair in enumerate(frozen.inner_fold_fingerprints, 1)],
        columns=["fold", "train_fingerprint", "validation_fingerprint"],
    )
    return frozen, selected, baseline_summary, fold_diagnostics


def test_frozen_plan_uses_exact_bytes_and_complete_immutable_parameters():
    manifest_bytes = MANIFEST_PATH.read_bytes()
    from_file = load_frozen_evaluation(MANIFEST_PATH)
    from_embedded_bytes = load_frozen_evaluation(manifest_bytes)
    assert from_file == from_embedded_bytes
    assert from_file.manifest_sha256 == hashlib.sha256(manifest_bytes).hexdigest()
    assert from_file.selected_model == "decision_tree"
    assert [entry.rank for entry in from_file.configurations] == [1, 2, 3, 4, None]
    with pytest.raises(TypeError):
        from_file.configurations[0].parameters["max_depth"] = 4


def test_freeze_rejects_missing_estimator_default():
    manifest = json.loads(MANIFEST_PATH.read_bytes())
    del manifest["configurations"][0]["parameters"]["splitter"]
    with pytest.raises(ValueError, match="reviewed decision_tree"):
        load_frozen_evaluation(json.dumps(manifest).encode())


def test_frozen_configurations_accept_rounding_at_recorded_tolerance(
    reproduced_development,
):
    frozen, selected, baseline_summary, fold_diagnostics = reproduced_development
    selected.loc[0, "mean_f1"] += 1e-12
    verify_reproduced_selections(frozen, selected, baseline_summary, fold_diagnostics)


@pytest.mark.parametrize(
    ("source", "column", "unexpected", "message"),
    [
        ("selected", "rank", 4, "Reproduced development result"),
        ("selected", "scale_numeric", True, "Reproduced development result"),
        ("selected", "mean_f1", 0.4, "Reproduced development result"),
        ("baseline", "mean_f1", 0.4, "Reproduced development baseline"),
        ("folds", "validation_fingerprint", "a" * 64, "inner fold fingerprints"),
    ],
)
def test_reproduction_rejects_meaningful_drift(
    reproduced_development, source, column, unexpected, message
):
    frozen, selected, baseline_summary, fold_diagnostics = reproduced_development
    tables = {
        "selected": selected,
        "baseline": baseline_summary,
        "folds": fold_diagnostics,
    }
    tables[source].loc[0, column] = unexpected
    with pytest.raises(ValueError, match=message):
        verify_reproduced_selections(
            frozen, selected, baseline_summary, fold_diagnostics
        )
