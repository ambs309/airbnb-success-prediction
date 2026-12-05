# Airbnb Listing Success Prediction

**A Comparative Machine Learning Study**

This applied machine learning study compares supervised classifiers on Lisbon Airbnb listings. It asks how much recommendation information can be recovered from listing characteristics when the review values that define the label are withheld from the predictors. The project is part of the 2026/2027 coursework at Universidade Lusófona, supervised by Bruno Saraiva. The submission deadline is 5 December 2026 at 23:59 Lisbon time.

## Research question

To what extent can Airbnb listing characteristics predict listing success in Lisbon, and how do supervised classifiers compare under a reproducible evaluation that controls data leakage?

The study evaluates four taught classifiers and a majority-class control. The recommendation rule requires both a rating at or above the 75th percentile and a review count at or above the median. Both cutoffs come from training data and will be reused unchanged to label the held-out test data at final evaluation. A listing with a missing rating receives label `0`. [Research plan](docs/RESEARCH.md) · [Academic requirements](docs/ACADEMIC_REQUIREMENTS.md)

## Project status

FS-001 uses structural fields, FS-002 adds bathrooms and amenities for the main study, and FS-003 adds experimental log-price. The notebook verifies the target and folds, reproduces the development comparisons and checks the four selected configurations against the frozen manifest. The official evaluation ran those configurations and a majority control on the reserved 5,004 listings. [Predictor policy](docs/adr/004-predictor-eligibility.md) · [Final protocol](docs/adr/008-frozen-held-out-evaluation.md)

The Decision Tree was selected in development at mean positive-class F1 of 0.288714. It also led the held-out comparison at F1 0.286871, with 0.179921 precision and 0.707317 recall. The majority control reached 90.99% test accuracy and F1 zero. These results describe a cross-sectional Lisbon sample and show limited positive-class predictive performance. [Final metrics and limitations](docs/EXPERIMENTS.md#frozen-held-out-evaluation)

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

Launch Jupyter from the project root and open the study notebook with the `.venv` kernel. Supported kernel working directories are the root and `notebooks/`. The notebook checks the dataset, partition, label and manifest fingerprints and writes aggregate evidence under `results/`. Set `AIRBNB_TRAINING_ONLY=1` before starting the kernel for development reproduction. A full frozen evaluation requires a fresh output directory so the existing official evidence is preserved. Run the synthetic tests and lint checks from the root. [Study notebook](notebooks/airbnb_success.ipynb) · [Offline submission layout](docs/ARCHITECTURE.md#academic-packaging)

```powershell
.\.venv\Scripts\python.exe -m notebook
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests notebooks/airbnb_success.ipynb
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
| [`configs/final_evaluation.json`](configs/final_evaluation.json) | Frozen model configurations and validation identities |
| [`scripts/build_academic_notebook.py`](scripts/build_academic_notebook.py) | Build the standalone version of the academic notebook |
| `src/` and `tests/` | Reusable data preparation, classification, evaluation and experimentation with synthetic tests |
| [`requirements.txt`](requirements.txt) | Python dependency configuration |
| `references/` | Private local originals |

The recommendation label describes outcomes in the supplied dataset. Claims about future performance, causality or generalization to other cities would require additional evidence. The private academic archive pairs the standalone executed notebook with a six-page article and is kept under the ignored `results/level-009/` folder. The notebook explains where to place the professor-assigned CSV after extracting the archive. [Academic release](docs/adr/009-standalone-academic-release.md)

The statement advises against sharing code or reports with other people. This repository's public visibility poses an academic-integrity risk during submission. Private visibility before the submission period ends is recommended.

After initialization, changes go through short-lived branches and reviewed pull requests. The [development contract](AGENTS.md#git-and-privacy) defines the approval and merge rules.
