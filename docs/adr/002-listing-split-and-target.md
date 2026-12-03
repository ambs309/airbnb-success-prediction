# ADR-002 — Split listings before estimating the target

- Date: 2026-12-03 (Lisbon)
- Status: Approved and implemented in [LEVEL 002](../../LEVEL.md#level-002--dataset-profiling--experimental-design)

## Context

The assignment (pp. 1–2) defines recommendation as the joint condition on rating Q3 and review-count Q2 learned from training. Lecture 4 pp. 20–24 and `data_prep.ipynb` cells 15–16 support separating fit and test information. The teaching example already has labels for stratification.

## Decision

Load the assigned CSV with exact nonempty field text. Verify unique listing IDs, then create an 80/20 shuffled split with scikit-learn, seed 42 and no stratification. Check disjoint membership and record ordered ID fingerprints. Calculate Q3 of observed training ratings and Q2 of all training review counts with linear interpolation. Missing ratings receive class 0 and zero-review counts participate in the median. Validate data before threshold estimation and apply the inclusive comparisons with frozen thresholds.

## Alternatives and consequences

A split stratified on a label built from the full dataset would use held-out information in defining the label. An approved grouped split could instead measure transfer to unseen hosts. This split measures transfer to unseen listings with possible host overlap. The held-out labels remain deferred until the model and evaluation design are frozen. The fingerprint verifies membership and order for the pinned dataset and environment without publishing listing identifiers.
