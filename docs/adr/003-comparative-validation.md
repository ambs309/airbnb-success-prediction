# ADR-003 — Use a fixed operational label for classifier comparisons

- Date: 2026-12-03 (Lisbon)
- Status: Primary label policy specified for the planned comparison. Fold configuration and primary metric are provisional.
- Related history: [LEVEL 002](../../LEVEL.md#level-002--dataset-profiling--experimental-design)

## Context and decision

Use the outer-training thresholds for labels in the planned primary comparison so all models learn and predict the same operational outcome. Reuse five shuffled stratified folds with seed 42 as the provisional validation design. Fit all learned transformations independently within fold training subsets. Use positive-class F1 provisionally because positive cases account for 9.12% of the training data and precision and recall both matter. Report complementary metrics as described in the [research plan](../RESEARCH.md#planned-validation-and-evaluation).

## Alternatives and consequences

Inner validation rows contributed to estimating the fixed cutoffs. The primary design measures models against a shared definition and does not provide fold-level independence of label estimation. In a separate sensitivity experiment, calculate thresholds on each inner training subset and apply them to its validation subset. This prevents those validation outcomes contributing to the cutoffs, with possible changes to class membership and prevalence across folds. Lecture 4 pp. 20–24 and 28–30 motivates the separation of fitting and evaluation. Lecture 3 pp. 17–27 motivates F1 and complementary metrics when accuracy can hide errors on the minority class. The assignment's held-out rule applies unchanged to the final evaluation in either design.
