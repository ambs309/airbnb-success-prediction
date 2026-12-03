# Architecture

## Current repository

The [reference layout](adr/001-local-reference-layout.md) keeps the 15 academic originals under local `references/`. `data/raw/lisbon.csv` is a byte-for-byte local copy of the assigned CSV. Both input directories and the dependency environment `.venv/` are excluded from Git.

## Implemented components

| Component | Responsibility |
| --- | --- |
| [`src/data_loader.py`](../src/data_loader.py) | Read the CSV from an explicit path, validate the schema and listing IDs, split rows and generate ordered fingerprints. |
| [`src/target.py`](../src/target.py) | Validate target source values, fit training cutoffs, assign binary labels with fixed cutoffs and summarize training labels. |
| [`src/profiling.py`](../src/profiling.py) | Produce an aggregate inventory of training column structure, formats and leakage concerns. |
| [`notebooks/airbnb_success.ipynb`](../notebooks/airbnb_success.ipynb) | Explain and execute dataset verification, outer splitting, training labels and profiling. |
| `tests/` | Use synthetic inputs for data contracts, reproducibility, target rules and leakage checks. |

CSV files carry text and have no native column types. The strict reader checks record widths and stores each field as a nullable pandas string. Empty fields represent missing values. The reader preserves other text, including leading zeroes, literal missing-looking strings and currency symbols. The training inventory records logical formats separately from storage dtype. Threshold logic explicitly validates the two numeric target sources. Input files remain read-only during analysis.

## Data flow

1. Verify the input fingerprint and structural contracts. Split raw observations with the [approved protocol](adr/002-listing-split-and-target.md). Check disjoint listing IDs and record fingerprints computed from a compact UTF-8 JSON sequence of exact IDs in each partition's returned order.
2. Derive and apply training cutoffs before descriptive label analysis. Profile fields on the training partition only. Keep the two target inputs as label inputs only and reserve held-out label construction for final evaluation.
3. In a later level, apply a reviewed feature policy and fit each learned transformation within its applicable training fold. Compare candidates with the [planned validation protocol](adr/003-comparative-validation.md). Introduce model and evaluation components when that work is approved.
4. Freeze selected models, feature configurations and decision rules, then refit on outer training. Use the outer-training cutoffs for the held-out labels and evaluate them once.

## Academic packaging

The notebook locates project modules relative to the project root or its own working directory. The submission must provide those modules under `src/` with their relative paths, the documented environment and access to the professor-supplied CSV. Confirm the grading setup before submission. If supporting files are disallowed, integrate the required functions into the notebook and rerun it in the final submission layout. [Academic traceability](ACADEMIC_REQUIREMENTS.md#assignment-traceability)
