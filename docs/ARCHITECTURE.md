# Architecture

## Current repository

LEVEL 001 establishes the documentation, a Python environment specification and private storage conventions on `main`. In the initialization workspace, `references/` contains the 15 original inputs in their supplied flat layout. `.venv/` contains the local interpreter and installed dependencies. [ADR-001](adr/001-local-reference-layout.md) explains why reference files remain in place and how the analysis data will be staged locally.

## Proposed component boundaries

| Component | Responsibility when introduced |
| --- | --- |
| `data/raw/lisbon.csv` | Local, byte-for-byte working copy of the assigned data |
| `notebooks/airbnb_success.ipynb` | Executable study narrative, diagnostics and comparisons |
| `src/` | Reusable loading and validation, target creation, feature preparation, model configuration and evaluation, as the study needs them |
| `tests/` | Synthetic fixtures and checks for data contracts, leakage and reproducibility |
| `results/` | Local generated raw figures and metric files. Experimental evidence selected for version control belongs in documentation or an explicitly approved location |
| `report/` | Article draft and figures selected for submission |
| `.github/workflows/` | Lightweight checks that run without private inputs, once implementation exists |

Introduce each component as its approved use becomes concrete. Keep experiment settings such as path, seed, metrics and preprocessing options visible. Before submission, verify clean execution with the documented interpreter, and prove that the ZIP layout gives the notebook access to all necessary code. Confirm how the professor will supply the raw dataset and whether supporting files can be included if the notebook imports them. Notebook-contained code remains an option for a straightforward submission.

## Proposed data flow

1. Read a verified local CSV and check its required columns and formats. Keep the original file immutable.
2. Partition the original data under an approved split strategy before learning any target cutoffs. Reserve the held-out partition for the final protocol.
3. Keep the two target inputs as label inputs only. Apply an approved boundary for other fields that may reveal reviews or outcomes.
4. Compare classifiers using the approved label policy, validation design and primary metric. Keep learned feature transforms within training folds, using scikit-learn components such as `Pipeline` and `ColumnTransformer` where appropriate. Apply any approved sampling inside training only.
5. Freeze the selected configurations and decision rules. For the final refit, derive the cutoffs and labels from the outer training data. Apply those cutoffs to the held-out test labels and run final evaluation once. Record evidence with code and data provenance.

See [research design questions](RESEARCH.md#decisions-for-review) and the [academic traceability matrix](ACADEMIC_REQUIREMENTS.md#assignment-traceability) before implementing the flow.
