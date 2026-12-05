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
| Labels during cross-validation | The primary comparison uses the fixed outer-training cutoffs for a consistent definition across folds. Inner validation observations contributed to those cutoffs. The sensitivity experiment estimates each fold's cutoffs on its training rows and applies them unchanged to validation, which can change the definition between folds. |
| Feature boundary | Use the approved allowlists for FS-001 (structural), FS-002 (main study, adding bathroom and amenity features) and FS-003 (experimental price extension). This boundary excludes direct inputs, historical outcome proxies, identifiers, private fields and unverified snapshot-derived variables. Outer-training EDA informed the eligible sets, so internal CV serves as development evidence. [Predictor policy](adr/004-predictor-eligibility.md) · [All-column assessment](feature_provenance.csv) |
| Primary metric | The Project Owner approved positive-class F1 to balance precision and recall for the rare recommended class. The observed always-negative control reached 90.88% accuracy with zero positive recall and F1. Undefined positive precision, recall and F1 use zero. Ranking metrics are unavailable when the native score fails the suitability checks. |
| Secondary metrics | Report accuracy, precision, recall, balanced accuracy and confusion matrices. Report average precision and ROC-AUC when suitable scores exist, with class prevalence as context for average precision and attention to false positives in the precision–recall view. |
| Final evaluation | Reserve the held-out partition for evaluating frozen choices once. Use the same outer-training cutoffs when test labels are finally needed. |
| Baseline and comparisons | Compare the four taught models with a most-frequent `DummyClassifier`. Inspect balanced class weighting against the untreated Logistic Regression and Decision Tree, holding other parameters fixed. |

Lecture 3 pp. 17–27 motivates complementary metrics and validation-only decision thresholds. Lecture 4 pp. 20–24 and 28–30 supports partition separation and train-only fitting. [Academic mapping](ACADEMIC_REQUIREMENTS.md) · [ADR-003](adr/003-comparative-validation.md) · [Experiment log](EXPERIMENTS.md)

## Development evidence

H1 was supported under the frozen folds. All four selected families exceeded the majority control on F1. H2 was supported descriptively by the selected tree's 0.000730 lead over Logistic Regression, with unequal search budgets and a three-fold advantage. H3 was inconclusive across model families because scaling helped the initial Nearest Centroid and lowered the initial KNN's F1. H4 was supported for minority recall, with lower precision for both class-weighted classifiers. H5 was supported for the FS-002 expansion with the fixed tree. Exploratory price showed no F1 gain.

The fold-local sensitivity changed 20 training and seven validation labels in fold 5. The tree's mean F1 fell by about 0.0013. This comparison varies the label definition on the same previously stratified positions. Candidate selection and eligibility choices reused outer-training data, and the small tree–logistic difference offers limited evidence about their ordering on new samples. The four selected FS-002 configurations retain their standard decision rules and are frozen for held-out evaluation. [Full results](EXPERIMENTS.md#controlled-comparisons)

## Held-out evidence

The four taught classifiers exceeded the majority control in the official Lisbon holdout. The Decision Tree was preselected from development at F1 0.288714 and obtained 0.286871 on the reserved rows. The highest observed test F1 was 0.286871 for Decision Tree. All feature, model, hyperparameter and operating choices remained fixed. At 9.01% test prevalence, precision and sensitivity show trade-offs that accuracy alone obscures.

The outer split supports a conclusion about unseen listings in the snapshot, with overlap between hosts and training-informed development choices. The magnitude of test F1 and positive precision limits confidence in practical use. The reported rankings and relative importances are descriptive. [Final evaluation](EXPERIMENTS.md#frozen-held-out-evaluation)

The academic article records these limitations along with possible future research designs, including a temporal outcome, evaluation on unseen hosts and more consistent price acquisition. LEVEL 009 packages the documented evidence and the frozen notebook without new modeling experiments. [Academic release](adr/009-standalone-academic-release.md)
