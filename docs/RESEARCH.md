# Research plan

## Research question

**RQ1.** To what extent can Airbnb listing characteristics predict listing success in Lisbon, and how do different supervised machine learning algorithms compare under a reproducible, leakage-controlled evaluation framework?

The outcome is the professor's binary recommendation label defined from observed review scores and counts. It measures the supplied cross-sectional data. A forecast would require a prediction time, predictors available by that time, future outcomes and a temporal evaluation design. The present design cannot establish causal effects. City-specific sampling, Airbnb's review process, and the decision to label unrated listings as negative can influence apparent performance.

## Approved outer split and observed target

The original listings were shuffled and split 80/20 with seed 42, without stratification. The target did not exist before the split. Listing IDs are disjoint and 1,753 hosts have listings on both sides. Host identifiers are prohibited predictors. The design describes generalization to unseen listings in this snapshot. A study of unseen hosts would require a separately approved grouped design. [ADR-002](adr/002-listing-split-and-target.md)

In training, 1,826 of 20,016 listings are positive (9.12%). The rating cutoff is 4.91 and the number-of-reviews cutoff is 25. Class 0 makes up 90.88% of training labels, so overall accuracy can obscure poor detection of class 1. Include unrated listings as required and note that the resulting label combines rating quality with review volume. [LEVEL 002 evidence](../LEVEL.md#level-002--dataset-profiling--experimental-design)

## Proposed hypotheses

| ID | Proposed hypothesis | Potential comparison for review |
| --- | --- | --- |
| H1 | Listing characteristics carry useful predictive information for the recommendation label. | Compare approved candidates with a dummy control using the same validation partitions and primary metric. |
| H2 | At least one nonlinear candidate scores higher than Logistic Regression on the approved primary validation metric. | Compare candidates on the same validation partitions with a comparable feature protocol and tuning budget. Interpret differences as predictive evidence for the tested configurations. |
| H3 | Scaling improves distance-based classifiers. | Compare scaled and unscaled variants within KNN and Nearest Centroid, holding other choices fixed where feasible. |
| H4 | Imbalance treatment improves minority-class recall, potentially at a precision cost. | Compare untreated and approved treated variants within a single model. Inspect recall and precision together. |
| H5 | Feature selection or feature engineering improves generalization. | Test one approved change at a time against the same base feature pipeline. Fit any data-dependent selection within training folds. |

## Planned validation and evaluation

| Decision | Policy and trade-offs |
| --- | --- |
| Inner folds | Reuse the five shuffled `StratifiedKFold` splits generated with seed 42 on outer training. Every outer-training observation appears in exactly one validation fold. Fit learned preprocessing and any approved resampling within each fold's training subset. [Preprocessing decision](adr/005-fold-safe-preprocessing.md) |
| Labels during cross-validation | Use the fixed outer-training cutoffs in the primary comparison. Inner validation observations contributed to those cutoffs, so the definition is consistent across folds and is not estimated independently of inner validation. A proposed sensitivity experiment fits each fold's cutoffs on its training rows and applies them unchanged to validation, which changes the definition between folds. |
| Feature boundary | Use the approved allowlists for FS-001 (structural), FS-002 (main study, adding bathroom and amenity features) and FS-003 (experimental price extension). This boundary excludes direct inputs, historical outcome proxies, identifiers, private fields and unverified snapshot-derived variables. Outer-training EDA informed the eligible sets, so internal CV serves as development evidence. [Predictor policy](adr/004-predictor-eligibility.md) · [All-column assessment](feature_provenance.csv) |
| Primary metric | The Project Owner approved positive-class F1 to balance precision and recall for the rare recommended class. An always-negative prediction would match 90.88% of training labels while identifying zero positive cases. This is a deduction from class prevalence. Define score handling for folds with no predicted positives before model selection. |
| Secondary metrics | Report accuracy, precision, recall, balanced accuracy and confusion matrices. Report average precision and ROC-AUC when suitable scores exist, with class prevalence as context for average precision and attention to false positives in the precision–recall view. |
| Final evaluation | Reserve the held-out partition for evaluating frozen choices once. Use the same outer-training cutoffs when test labels are finally needed. |
| Baseline and comparisons | Consider a `DummyClassifier` baseline separately from the required taught models. Compare approved imbalance treatments with an untreated baseline before drawing conclusions. |

The hypotheses and future model comparisons are proposed. Logistic Regression, K-Nearest Neighbors, Nearest Centroid and Decision Tree are the taught candidates. Lecture 3 pp. 17–27 motivates complementary metrics and validation-only decision thresholds. Lecture 4 pp. 20–24 and 28–30 supports partition separation and train-only fitting. [Academic mapping](ACADEMIC_REQUIREMENTS.md) · [ADR-003](adr/003-comparative-validation.md) · [Experiment log](EXPERIMENTS.md)
