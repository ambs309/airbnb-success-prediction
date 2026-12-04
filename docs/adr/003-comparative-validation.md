# ADR-003 — Use a fixed operational label for classifier comparisons

- Date: 2026-12-03 (Lisbon)
- Status: Approved and implemented primary label policy, five-fold validation design and positive-class F1. The separate sensitivity comparison was approved for LEVEL 007.
- Related history: [LEVEL 002](../../LEVEL.md#level-002--dataset-profiling--experimental-design) and [LEVEL 003](../../LEVEL.md#level-003--exploratory-data-analysis)

## Context and decision

Use the outer-training thresholds for labels in the planned primary comparison so all models learn and predict the same operational outcome. Reuse the same five shuffled stratified folds with seed 42. Fit all learned transformations independently within fold training subsets. Use positive-class F1 for model selection because positives account for 9.12% of training labels and the majority/minority ratio is 9.96:1. An always-negative prediction would match 90.88% of training labels while recovering zero positives. Report complementary metrics as described in the [research plan](../RESEARCH.md#planned-validation-and-evaluation).

## Alternatives and consequences

Inner validation rows contributed to estimating the fixed cutoffs. The primary design measures models against a shared definition and does not provide fold-level independence of label estimation. In a separate sensitivity experiment, calculate thresholds on each inner training subset and apply them to its validation subset. This prevents those validation outcomes contributing to the cutoffs, with possible changes to class membership and prevalence across folds. Lecture 4 pp. 20–24 and 28–30 motivates the separation of fitting and evaluation. Lecture 3 pp. 17–27 motivates F1 and complementary metrics when accuracy can hide errors on the minority class. The assignment's held-out rule applies unchanged to the final evaluation in either design.

Outer-training EDA informed the approved feature configurations. The main inner CV therefore provides development evidence. LEVEL 005 implements the five reusable partitions and the training-fold preparation contract. LEVEL 007 reuses those positions for the fold-local sensitivity and retains the primary fixed-label ranking. [Preprocessing decision](005-fold-safe-preprocessing.md) · [Selection decision](007-controlled-model-selection.md)
