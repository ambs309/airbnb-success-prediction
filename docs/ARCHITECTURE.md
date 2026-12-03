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
| [`notebooks/airbnb_success.ipynb`](../notebooks/airbnb_success.ipynb) | Explain and execute dataset, partition and label verification and training-only exploratory analysis. |
| `tests/` | Use synthetic inputs for data contracts, reproducibility, target rules and leakage checks. |

CSV files carry text and have no native column types. The strict reader checks record widths and stores each field as a nullable pandas string. Empty fields represent missing values. The reader preserves other text, including leading zeroes, literal missing-looking strings and currency symbols. The training inventory records logical formats separately from storage dtype. Threshold logic explicitly validates the two numeric target sources. Input files remain read-only during analysis.

## Data flow

1. Verify the input fingerprint and structural contracts. Split raw observations with the [approved protocol](adr/002-listing-split-and-target.md). Check disjoint listing IDs and record fingerprints computed from a compact UTF-8 JSON sequence of exact IDs in each partition's returned order.
2. Reuse the approved training cutoffs and verify the ordered training labels before exploratory work. Restrict exploratory conversion, summaries and figures to the training partition. The two target inputs may appear in explanatory plots and remain excluded from predictors. Keep generated outputs under `results/level-003/` and publish only reviewed aggregates.
3. In a later level, apply a reviewed feature policy and fit each learned transformation within its applicable training fold. Compare candidates with the [planned validation protocol](adr/003-comparative-validation.md). Introduce model and evaluation components when that work is approved.
4. Freeze selected models, feature configurations and decision rules, then refit on outer training. Use the outer-training cutoffs for the held-out labels and evaluate them once.

## Academic packaging

Use a project folder in the submission ZIP with `notebooks/airbnb_success.ipynb`, the five Python modules under `src/`, `requirements.txt` and the PDF report. If authorized for the private course submission, provide the assigned `data/raw/lisbon.csv` with its exact checksum. Otherwise, give the evaluator the relative placement and checksum instructions for the assigned file. The notebook resolves only local project paths. The academic originals, Git metadata and a GitHub connection are unnecessary for execution.

Prepare compatible Python 3.12 dependencies before going offline. An evaluator can use an existing compatible environment or install the pinned packages from an approved wheelhouse for the target operating system. Verify the unpacked layout with the grading interpreter and a fresh kernel. Confirm the allowed ZIP contents and grading platform with the professor before packaging. If the evaluator requires a single self-contained notebook, integrate the necessary functions and retest that layout. [Academic traceability](ACADEMIC_REQUIREMENTS.md#assignment-traceability)
