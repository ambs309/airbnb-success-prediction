# Airbnb Listing Success Prediction

**A Comparative Machine Learning Study**

This applied machine learning study compares supervised classifiers on Lisbon Airbnb listings. It asks how much recommendation information can be recovered from listing characteristics when the review values that define the label are withheld from the predictors. The project is part of the 2026/2027 coursework at Universidade Lusófona, supervised by Bruno Saraiva. The submission deadline is 5 December 2026 at 23:59 Lisbon time.

## Research question

To what extent can Airbnb listing characteristics predict listing success in Lisbon, and how do supervised classifiers compare under a reproducible evaluation that controls data leakage?

The study evaluates four taught classifiers and a majority-class control. The recommendation rule requires both a rating at or above the 75th percentile and a review count at or above the median. Both cutoffs come from training data and will be reused unchanged to label the held-out test data at final evaluation. A listing with a missing rating receives label `0`. [Research plan](docs/RESEARCH.md) · [Academic requirements](docs/ACADEMIC_REQUIREMENTS.md)

## Project status

FS-001 uses structural fields, FS-002 adds bathrooms and amenities for the main study, and FS-003 adds experimental log-price. The notebook verifies the target and folds, runs five initial classifiers, selects hyperparameters for the four taught classifiers and makes controlled comparisons within training. The held-out sample is reserved for final evaluation of the frozen configurations. [Predictor policy](docs/adr/004-predictor-eligibility.md) · [Preprocessing](docs/adr/005-fold-safe-preprocessing.md) · [Experiment evidence](docs/EXPERIMENTS.md)

The decision tree led the development comparison with mean positive-class F1 of 0.288714, followed by Logistic Regression at 0.287984. The majority control reached 90.88% accuracy with positive-class F1 of zero. These results describe the five inner validation folds. [Metrics and limitations](docs/EXPERIMENTS.md#hyperparameter-selection)

## Local setup

Use Python 3.12. The dependency pins were resolved for CPython 3.12.10 on Windows x64. If this checkout already has its `.venv`, use that interpreter. For a fresh checkout, create an environment once with `py -3.12 -m venv .venv`. From the repository root in PowerShell, run the following.

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The eight direct dependencies support the notebook, data processing, plotting, classification and development checks. `requirements.txt` lists these separately from the 103 transitive pins for the Windows x64 environment. [Validation record](LEVEL.md#level-005--preprocessing-pipelines)

Obtain the assigned Lisbon CSV from the professor. Keep academic originals under `references/` using the [reference inventory](docs/ACADEMIC_REQUIREMENTS.md#reviewed-source-inventory). Create the ignored local runtime copy on a fresh checkout and compare the SHA-256 values with the [recorded checksum](docs/ACADEMIC_REQUIREMENTS.md#dataset-files). Academic materials, raw data and identifying records stay outside Git.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
if (-not (Test-Path -LiteralPath 'data/raw/lisbon.csv')) {
    Copy-Item -LiteralPath 'references/lisbon.csv' -Destination 'data/raw/lisbon.csv'
}
Get-FileHash -Algorithm SHA256 -LiteralPath references/lisbon.csv,data/raw/lisbon.csv
```

Launch Jupyter from the project root and open [the study notebook](notebooks/airbnb_success.ipynb) with the `.venv` kernel. The supported kernel working directories are the root and `notebooks/`. The notebook checks the dataset, partition and label fingerprints before writing aggregate diagnostic tables, metrics and plots under `results/`. A full run includes the single-worker model comparisons. Run the synthetic tests and lint checks from the root. [Offline submission layout](docs/ARCHITECTURE.md#academic-packaging)

```powershell
.\.venv\Scripts\python.exe -m notebook
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests notebooks/airbnb_success.ipynb
```

## Repository guide

| Path | Purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Permanent development and review contract |
| [`LEVEL.md`](LEVEL.md) | Chronological record of engineering and research changes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Current layout, proposed data flow and component boundaries |
| [`docs/ACADEMIC_REQUIREMENTS.md`](docs/ACADEMIC_REQUIREMENTS.md) | Assignment requirements and reference traceability |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Research hypotheses, design questions and limitations |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Experiment index and evidence requirements |
| [`docs/training_feature_inventory.csv`](docs/training_feature_inventory.csv) | Aggregate inventory of all 90 original variables in training |
| [`docs/feature_provenance.csv`](docs/feature_provenance.csv) | Prediction-time availability, privacy and provisional recommendations for all 90 variables |
| [`docs/adr/`](docs/adr/) | Architecture and methodology decision records |
| `src/` and `tests/` | Reusable data preparation, classification, evaluation and experimentation with synthetic tests |
| [`requirements.txt`](requirements.txt) | Python dependency configuration |
| `references/` | Private local originals |

The recommendation label describes outcomes in the supplied dataset. Claims about future performance, causality or generalization to other cities would require additional evidence. The reproducibility goal is an executable notebook with recorded seeds, data provenance and an auditable validation protocol. The final academic package pairs that notebook with a four- to six-page PDF report in a ZIP submitted through the course Moodle.

After initialization, changes go through short-lived branches and reviewed pull requests. The [development contract](AGENTS.md#git-and-privacy) defines the approval and merge rules.
