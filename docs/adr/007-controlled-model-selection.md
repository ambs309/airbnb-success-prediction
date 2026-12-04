# ADR-007 — Controlled model selection and scientific comparisons

- Date: 2026-12-04
- Status: Approved
- Related level: [LEVEL 007](../../LEVEL.md#level-007--hyperparameter-optimization--scientific-comparisons)
- Related decisions: [ADR-003](003-comparative-validation.md) and [ADR-006](006-classifier-baselines.md)

## Context and decision

Select one configuration per taught family and rank these four configurations by highest mean positive-class F1 on FS-002 and the frozen five folds. Fit the complete pipeline inside each training fold. An explicit candidate registry gives every configuration an auditable identity and provides per-fold results without fitting an outer-training model. Reuse earlier fold evidence when the exact pipeline, target and folds match.

| Classifier | Approved search | Grid points |
| --- | --- | ---: |
| Logistic Regression | `C` in {0.01, 0.1, 1, 10} and `class_weight` in {None, balanced} | 8 |
| KNN | `n_neighbors` in {5, 15, 31, 61}, `weights` in {uniform, distance}, Minkowski `p` in {1, 2} | 16 |
| Nearest Centroid | Euclidean with `shrink_threshold` in {None, 0.1, 0.5, 1.0}, plus unshrunk Manhattan | 5 |
| Decision Tree | `max_depth` in {4, 8, 16, None}, `min_samples_leaf` in {5, 25} and `class_weight` in {None, balanced} | 16 |

Include each initial taught baseline. Three are already grid points, while the initial tree with leaf size 1 is an additional eligible reference. The most-frequent dummy remains a control. All five approved Nearest Centroid combinations fit with scikit-learn 1.9.1. Manhattan with shrinkage can fit on a synthetic sample and is outside the approved grid. Even unshrunk Manhattan lacks native probability and decision scores in this version. Standard estimator predictions define all hard decisions. Retain all other parameters, random seeds and scaling policies from LEVEL 006.

Use unrounded mean F1 followed by lower population fold standard deviation. For an exact tie between families, prefer Logistic Regression, then Nearest Centroid, KNN and Decision Tree, in order of a linear model, class prototypes, instance-based neighborhoods and recursive partitions. Within a family, follow the declared registry order. Logistic Regression prefers stronger regularization then no weights. KNN prefers larger neighborhoods, uniform weights and Euclidean distance. Nearest Centroid prefers unshrunk Euclidean then unshrunk Manhattan, then the stronger Euclidean shrinkage. Trees prefer lower depth, larger leaves and no weights, with the original unconstrained default last.

## Controlled comparisons

Compare all selected models with the same dummy (H1). Compare the selected Logistic Regression, KNN and Decision Tree under the same folds and features (H2). Compare scaling on and off for each initial distance model (H3), and class weights for initial Logistic Regression and Decision Tree (H4). Compare FS-001, FS-002 and exploratory FS-003 with one selected FS-002 configuration and its scaling policy fixed (H5). For sensitivity, repeat the dummy and overall winner with cutoffs estimated separately on each inner-training subset. Reuse the fixed-label folds, and apply each pair of cutoffs to both parts of its own fold. Use inner fold 1 for selected Logistic Regression and tree interpretation.

## Alternatives and limitations

An undifferentiated search over features, thresholds and other models would increase the number of development choices and impede controlled comparisons. Use the approved compact search and isolated comparisons. Different families have unequal search budgets and model and feature selection reuse development folds, so their best scores can be optimistic. The fold-local comparison changes the target in some partitions and uses folds stratified under the fixed rule. It does not change the primary protocol or the frozen feature policy. Preserve the held-out sample for one evaluation of the frozen configurations.

## Academic basis

Statement pp. 1–3 defines train-only fitting, the taught families and the final test boundary. Lecture 3 pp. 17–27 motivates complementary metrics and validation-only threshold selection. Lecture 4 pp. 16–18 and 20–24 covers weighting and fold isolation. Lecture 5 pp. 7–19, 23–29 covers scaling, neighborhoods and centroids. Decision Tree lecture pp. 29–34 and `decision_trees.ipynb` cells 13–18 support depth and leaf size selection with inner CV. The exact grids, tie order, hypotheses and sensitivity design are approved project choices. [Academic mapping](../ACADEMIC_REQUIREMENTS.md)
