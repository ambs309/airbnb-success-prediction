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
| [`configs/final_evaluation.json`](../configs/final_evaluation.json) and [`src/final_manifest.py`](../src/final_manifest.py) | Record and verify the reviewed configurations, data identifiers and reproduced development decisions. |
| [`src/final_evaluation.py`](../src/final_evaluation.py) and [`src/final_reporting.py`](../src/final_reporting.py) | Refit the five frozen pipelines on outer training and produce aggregate evidence from the held-out session. |
| [`notebooks/airbnb_success.ipynb`](../notebooks/airbnb_success.ipynb) | Verify the data, reproduce the development comparisons, match the manifest and evaluate the frozen models. |
| `tests/` | Use synthetic inputs for data contracts, reproducibility, target rules, evaluation and leakage checks. |

CSV files carry text and have no native column types. The strict reader checks record widths and stores each field as a nullable pandas string. Empty fields represent missing values. The reader preserves other text, including leading zeroes, literal missing-looking strings and currency symbols. The training inventory records logical formats separately from storage dtype. Threshold logic explicitly validates the two numeric target sources. Input files remain read-only during analysis.

## Data flow

1. Verify the input fingerprint and structural contracts. Split raw observations with the [approved protocol](adr/002-listing-split-and-target.md). Check disjoint listing IDs and record fingerprints computed from a compact UTF-8 JSON sequence of exact IDs in each partition's returned order.
2. Estimate both cutoffs on outer training and verify the approved expected values and the ordered label fingerprint. Restrict exploratory conversion, summaries and figures to training. The two target inputs may appear in explanatory plots and remain excluded from predictors.
3. Use the [approved feature policy](adr/004-predictor-eligibility.md) for deterministic engineering. Generate reusable folds from the verified outer-training rows and labels under the [approved validation protocol](adr/003-comparative-validation.md). Build a fresh [raw-input preprocessing pipeline](adr/005-fold-safe-preprocessing.md) for each configuration and fit it inside its applicable training fold. Validation uses that fold's fitted pipeline. Keep generated diagnostics under `results/` and publish only reviewed aggregate evidence.
4. Evaluate the five initial classifiers and the registered candidates on the common folds. Check coverage, summarize fold and pooled evidence separately, and freeze one fixed-rule FS-002 pipeline per taught family. Reuse an OOF result only when the folds, label policy, raw feature configuration, scaling and full estimator parameters agree. Keep per-row OOF arrays in memory for pooled metrics and curves. [Baseline protocol](adr/006-classifier-baselines.md) · [Selection protocol](adr/007-controlled-model-selection.md)
5. Match the reproduced development choices and fold fingerprints to the versioned manifest before opening a fresh final session. Refit the five pipelines on all outer-training rows and interpret the logistic and tree fits from that training scope. Apply the training-derived cutoffs to the original test rows and evaluate the five frozen rules. Persist aggregate metrics, figures and the receipt under `results/level-008/`. [Final protocol](adr/008-frozen-held-out-evaluation.md)

## Academic packaging

The academic ZIP holds the standalone executed `airbnb_success.ipynb` and `airbnb_success.pdf`. The notebook's embedded cells materialize the source, dependencies file and frozen configuration locally. The professor-assigned CSV is placed at `data/raw/lisbon.csv` after extraction. The folder must be writable and the kernel must start there. Execution uses local paths and the existing compatible packages. [Release decision](adr/009-standalone-academic-release.md)

Generate a fresh unexecuted standalone notebook from the root with the builder. The output path must be new.

```powershell
.\.venv\Scripts\python.exe scripts/build_academic_notebook.py results/standalone/airbnb_success.ipynb
```

The tested environment uses Python 3.12.10 and the repository pins. An evaluator can install those packages from a suitable wheelhouse before going offline. The reproduced development metrics and exact source layout were verified in training-only mode. The official execution started from a fresh kernel in the same standalone folder. A separate fresh extraction permits independent reproduction of the frozen experiment. [Academic traceability](ACADEMIC_REQUIREMENTS.md#assignment-traceability)
