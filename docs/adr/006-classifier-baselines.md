# ADR-006 — Comparable classifier baselines

- Date: 2026-12-04
- Status: Approved
- Related level: [LEVEL 006](../../LEVEL.md#level-006--baseline--classification-models)
- Related decisions: [ADR-003](003-comparative-validation.md), [ADR-004](004-predictor-eligibility.md) and [ADR-005](005-fold-safe-preprocessing.md)

## Context and decision

The assignment requires at least three eligible taught classifiers. Evaluate the four approved families on the same FS-002 inputs, five stratified folds and fixed labels under ADR-003. Fit a separate pipeline from raw allowed columns on every fold and use its validation partition once per configuration. An always-majority dummy accompanies the eligible models. Numerical scaling follows ADR-005. For the pinned scikit-learn, Logistic Regression uses LBFGS with `l1_ratio=0` for L2, KNN uses Minkowski with `p=2` for Euclidean distance, and Nearest Centroid uses the default uniform priors explicitly. The initial tree is unconstrained and seeded with 42.

Use the mean fold F1 of class 1 as the primary result. Undefined positive precision, recall and F1 use zero. Report mean fold metrics, population standard deviations and pooled out-of-fold metrics separately. Use the classifier's probabilities for class 1 or a correctly oriented decision score when available. Constant, hard-label-only or unavailable scores cannot support the ranking metrics. For the Euclidean Nearest Centroid, the pinned implementation's discriminant scores and its uniform-prior prediction rule can order examples differently. The confusion matrix always has true labels on the rows and predictions on the columns, in order 0, 1.

## Alternatives and consequences

A common numerical scale for every model simplifies setup, while model-specific scaling follows the distance-sensitive optimization policy and preserves simple tree splits in original numeric units. A single validation split would cost fewer fits and leave fewer positive examples for each comparison. This study reuses the already approved five folds for all variants.

The four taught baselines and the separate control give comparable development evidence. Outer-training observations used for validation contributed to the fixed label thresholds and eligibility decisions. Standard deviations across overlapping folds are descriptive. Keep row-level predictions, scores and fitted models out of artifacts. Reserve held-out labeling and evaluation for the frozen selection.

## Academic basis

Statement pp. 1–3 governs target construction, preparation, classifier eligibility and final evaluation. Lecture 3 pp. 13–14 and 17–24 motivate logistic regularization and complementary classification metrics. Lecture 4 pp. 20–24, 27–30 and Lecture 5 pp. 4–8, 23–29 support validation isolation and distance-based modeling. Decision Tree lecture pp. 23–35 supports split criteria and complexity discussion. The dummy, pooled evidence, model-specific decision specifications and score availability rules are project choices. [Academic mapping](../ACADEMIC_REQUIREMENTS.md)
