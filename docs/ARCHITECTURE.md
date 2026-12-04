# Architecture

## Current repository

The [reference layout](adr/001-local-reference-layout.md) keeps the 15 academic originals under local `references/`. `data/raw/lisbon.csv` is a byte-for-byte local copy of the assigned CSV. Both input directories and the dependency environment `.venv/` are excluded from Git.

## Implemented components

| Component | Responsibility |
| --- | --- |
| [`src/data_loader.py`](../src/data_loader.py) | Read the CSV from an explicit path, validate the schema and listing IDs, split rows and generate ordered fingerprints. |
| [`src/target.py`](../src/target.py) | Validate target source values, fit training cutoffs, assign binary labels with fixed cutoffs and summarize training labels. |
| [`src/profiling.py`](../src/profiling.py) | Produce an aggregate inventory of training column structure, formats and leakage concerns. |
| [`src/eda.py`](../src/eda.py) | Parse exploratory numeric views and summarize training distributions and Tukey outliers. |
| [`src/eda_relationships.py`](../src/eda_relationships.py) | Summarize training missingness, curated category groups, collection patterns, structure and relationships. |
| [`src/parsing.py`](../src/parsing.py) | Share row-local parsing across EDA and feature engineering. |
| [`src/features.py`](../src/features.py) | Enforce predictor allowlists and build the three deterministic, row-aligned feature matrices. |
| [`src/validation.py`](../src/validation.py) | Create reusable inner fold positions and verify coverage, classes and ordered fingerprints. |
| [`src/preprocessing.py`](../src/preprocessing.py) | Build fresh raw-input pipelines with fold-local imputation, scaling policy and nominal encoding. |
| [`src/models.py`](../src/models.py) | Select raw allowlisted inputs and compose a fresh preprocessor and classifier. |
| [`src/evaluation.py`](../src/evaluation.py) | Fit and score full pipeline clones per fold, enforce OOF coverage and summarize metrics, warnings and timings. |
| [`src/experiments.py`](../src/experiments.py) | Register and evaluate candidates, freeze the selected configurations and run controlled comparisons and inner-fold interpretations. |
| [`src/model_reporting.py`](../src/model_reporting.py) and [`src/experiment_reporting.py`](../src/experiment_reporting.py) | Write aggregate tables, frozen specifications and development figures to ignored result directories. |
| [`notebooks/airbnb_success.ipynb`](../notebooks/airbnb_success.ipynb) | Verify the dataset and training labels, then run diagnostics, baselines, candidate selection and controlled comparisons. |
| `tests/` | Use synthetic inputs for data contracts, reproducibility, target rules, evaluation and leakage checks. |

CSV files carry text and have no native column types. The strict reader checks record widths and stores each field as a nullable pandas string. Empty fields represent missing values. The reader preserves other text, including leading zeroes, literal missing-looking strings and currency symbols. The training inventory records logical formats separately from storage dtype. Threshold logic explicitly validates the two numeric target sources. Input files remain read-only during analysis.

## Data flow

1. Verify the input fingerprint and structural contracts. Split raw observations with the [approved protocol](adr/002-listing-split-and-target.md). Check disjoint listing IDs and record fingerprints computed from a compact UTF-8 JSON sequence of exact IDs in each partition's returned order.
2. Estimate both cutoffs on outer training and verify the approved expected values and the ordered label fingerprint. Restrict exploratory conversion, summaries and figures to training. The two target inputs may appear in explanatory plots and remain excluded from predictors.
3. Use the [approved feature policy](adr/004-predictor-eligibility.md) for deterministic engineering. Generate reusable folds from the verified outer-training rows and labels under the [approved validation protocol](adr/003-comparative-validation.md). Build a fresh [raw-input preprocessing pipeline](adr/005-fold-safe-preprocessing.md) for each configuration and fit it inside its applicable training fold. Validation uses that fold's fitted pipeline. Keep generated diagnostics under `results/` and publish only reviewed aggregate evidence.
4. Evaluate the five initial classifiers and the registered candidates on the common folds. Check coverage, summarize fold and pooled evidence separately, and freeze one fixed-rule FS-002 pipeline per taught family. Reuse an OOF result only when the folds, label policy, raw feature configuration, scaling and full estimator parameters agree. Keep per-row OOF arrays in memory for pooled metrics and curves. [Baseline protocol](adr/006-classifier-baselines.md) · [Selection protocol](adr/007-controlled-model-selection.md)
5. In final evaluation, refit the frozen pipelines on all outer-training rows. Use the outer-training cutoffs for the held-out labels and evaluate once.

## Academic packaging

Use a project folder in the submission ZIP with `notebooks/airbnb_success.ipynb`, the project Python modules under `src/`, `requirements.txt` and the PDF report. If authorized for the private course submission, provide the assigned `data/raw/lisbon.csv` with its exact checksum. Otherwise, give the evaluator the relative placement and checksum instructions for the assigned file. The notebook resolves only local project paths. The academic originals, Git metadata and a GitHub connection are unnecessary for execution.

Prepare compatible Python 3.12 dependencies before going offline. An evaluator can use an existing compatible environment or install the pinned packages from an approved wheelhouse for the target operating system. Verify the unpacked layout with the grading interpreter and a fresh kernel. Confirm the allowed ZIP contents and grading platform with the professor before packaging. If the evaluator requires a single self-contained notebook, integrate the necessary functions and retest that layout. [Academic traceability](ACADEMIC_REQUIREMENTS.md#assignment-traceability)
