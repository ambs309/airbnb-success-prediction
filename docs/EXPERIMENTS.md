# Experiment log

The [LEVEL 002 record](../LEVEL.md#level-002--dataset-profiling--experimental-design) contains dataset and training-label checks.

## Initial classifiers

EXP-001 through EXP-005 provide the reference for H1 and the later controlled scaling, weighting and tuning comparisons. All runs used the Lisbon snapshot with SHA-256 `4109f1077d3c7c0ec84e7f0ca2a6c2b51e3d71c27cc2174a1212c01a0a52e494`, 20,016 outer-training rows, fixed training cutoffs 4.91 and 25, and five identical stratified folds seeded with 42. Every fit started with fresh FS-002 feature engineering, imputation and encoding. Scaling was applied by model family. Code revision is the [LEVEL 006 baseline implementation](../LEVEL.md#level-006--baseline--classification-models) based on merge `13310e295b2f4a8db386a44b5bb31137c71d1b71`. [ADR-006](adr/006-classifier-baselines.md)

| Experiment and configuration | F1 mean ± SD | Precision | Recall | Accuracy | Bal. accuracy | AP | ROC-AUC | Fit / predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-001 Dummy, most frequent | 0.0000 ± 0.0000 | 0.0000 | 0.0000 | 0.9088 | 0.5000 | N/A | N/A | 2.23 / 1.00 |
| EXP-002 Logistic Regression, L2, C=1, no weights, scaled | 0.0231 ± 0.0096 | 0.2889 | 0.0120 | 0.9073 | 0.5046 | 0.2346 | 0.7478 | 3.28 / 1.14 |
| EXP-003 KNN, k=5, uniform vote, Euclidean, scaled | 0.1384 ± 0.0071 | 0.3033 | 0.0898 | 0.8981 | 0.5345 | 0.1660 | 0.6679 | 2.27 / 4.65 |
| EXP-004 Nearest Centroid, Euclidean, uniform priors, no shrinkage, scaled | 0.2718 ± 0.0115 | 0.1702 | 0.6741 | 0.6706 | 0.6722 | 0.1945 | 0.7094 | 2.62 / 1.32 |
| EXP-005 Decision Tree, unconstrained depth, leaf=1, no weights | 0.2241 ± 0.0214 | 0.2187 | 0.2300 | 0.8548 | 0.5738 | 0.1255 | 0.5811 | 2.62 / 1.00 |

Precision through ROC-AUC are fold means. Fit and predict times are sums across folds and include the corresponding pipeline preparation and score computations. The 25 fits took 13.03 s and prediction took 9.11 s in the recorded run. No fit or prediction warnings were recorded. Dummy ranking metrics are unavailable because its positive-class score is constant.

| Experiment | Pooled F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| EXP-001 | 0.0000 | 18,190 | 0 | 1,826 | 0 |
| EXP-002 | 0.0232 | 18,138 | 52 | 1,804 | 22 |
| EXP-003 | 0.1385 | 17,812 | 378 | 1,662 | 164 |
| EXP-004 | 0.2719 | 12,191 | 5,999 | 595 | 1,231 |
| EXP-005 | 0.2242 | 16,690 | 1,500 | 1,406 | 420 |

The high dummy accuracy accompanies zero recall. The initial Nearest Centroid leads F1 with a high false-positive count. Initial Logistic Regression has the highest mean AP and ROC-AUC and detects only 22 positives under its default decision rule. Ranking and hard-label metrics answer different questions. Fixed label cutoffs and feature eligibility were informed by all outer-training rows, and folds overlap in training. These estimates describe development on the Lisbon snapshot.

The notebook writes complete estimator defaults to `results/level-006/baseline_parameters.json`. The two companion CSVs contain per-fold metrics, warning summaries, timings, pooled metrics and standard deviations. Row-level outputs stay in memory.

## Hyperparameter selection

EXP-006 through EXP-009 share the input fingerprint, seed 42, fixed labels, FS-002 and five validation positions from the initial experiments. The complete model pipeline refits each fold. The registered comparison ranks candidates by highest mean positive-class F1, lowest population fold SD and the declared simplicity order. All four initial configurations remain eligible. The [approved search and ordering](adr/007-controlled-model-selection.md) gives the exact grid; actual per-candidate parameters and fold results are exported by the notebook.

| Experiment and frozen configuration | Candidates | F1 mean ± SD | Precision | Recall | Accuracy | Bal. accuracy | AP | ROC-AUC | Fit / predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-009 Decision Tree, depth=8, leaf=5, balanced, unscaled | 17 | 0.288714 ± 0.010412 | 0.182453 | 0.692236 | 0.689098 | 0.690510 | 0.220134 | 0.745565 | 2.79 / 1.28 |
| EXP-006 Logistic Regression, C=1, L2, balanced, scaled | 8 | 0.287984 ± 0.009478 | 0.181264 | 0.700439 | 0.684053 | 0.691423 | 0.232201 | 0.747764 | 3.73 / 1.13 |
| EXP-008 Nearest Centroid, Euclidean, shrinkage=0.5, uniform priors, scaled | 5 | 0.272295 ± 0.010880 | 0.170303 | 0.679076 | 0.668964 | 0.673513 | 0.197962 | 0.711179 | 2.46 / 1.12 |
| EXP-007 KNN, k=5, distance weights, Minkowski p=1, scaled | 16 | 0.173565 ± 0.018739 | 0.273674 | 0.127592 | 0.889338 | 0.546699 | 0.169335 | 0.660194 | 2.53 / 29.85 |

These are the family winners frozen for LEVEL 008 with FS-002, fixed labels, standard decision rules and the remaining LEVEL 006 estimator parameters. The tree uses Gini and seed 42. Logistic Regression uses LBFGS, `l1_ratio=0`, `max_iter=2000` and seed 42. KNN retains `algorithm="auto"` and `n_jobs=1`. The notebook-generated `frozen_configurations.json` contains all parameters and `selected_configurations.csv` also contains the pooled metrics. Unshrunk Manhattan Nearest Centroid supplies no native score in scikit-learn 1.9.1, so its AP and ROC-AUC are unavailable.

| Selected family | Pooled F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.288881 | 12,529 | 5,661 | 562 | 1,264 |
| Logistic Regression | 0.287998 | 12,413 | 5,777 | 547 | 1,279 |
| Nearest Centroid | 0.272348 | 12,150 | 6,040 | 586 | 1,240 |
| KNN | 0.173816 | 17,568 | 622 | 1,593 | 233 |

The 45 grid points and the initial tree give 46 eligible configurations and 230 candidate-fold records. The registry reused four taught baselines. The remaining 42 candidates required 210 fits, 118.55 s fitting and 309.87 s predicting and scoring. The principal search wall time was 434.79 s. Including the reused baselines, the corresponding fold costs were 128.45 s fitting and 317.51 s predicting. The additional controlled and label-sensitivity comparisons added 35 fits taking 19.02 s to fit and 12.52 s to predict and score. Two further inner-training fits produced interpretation evidence. The root notebook ran in 512.07 s, including EDA, all 272 fits, diagnostics, exports and figures. The 230 candidate-fold records contain zero fit and prediction warnings.

## Controlled comparisons

H1 and H2 use the selected results and majority control. EXP-010 and EXP-011 compare scaling within the initial KNN and Nearest Centroid. EXP-012 and EXP-013 compare balanced class weights with the initial Logistic Regression and Decision Tree. EXP-014 fixes the overall FS-002 winner and compares approved features. EXP-015 changes the label cutoff policy for the winner and the dummy on the same positions. All these comparisons use the [LEVEL 007 implementation](../LEVEL.md#level-007--hyperparameter-optimization--scientific-comparisons).

- **H1 supported.** All four winners improved positive F1 by 0.173565 to 0.288714 over the dummy. Precision remained below 0.28 for the four selected configurations.
- **H2 supported descriptively.** The selected tree led Logistic Regression by 0.000730 in mean F1 and led on three of five folds. KNN trailed Logistic Regression by 0.114420. The margin and unequal grid sizes limit the comparison to these tested configurations.
- **H3 inconclusive across the distance models.** Scaling changed initial KNN F1 from 0.148621 to 0.138418 and Nearest Centroid from 0.203707 to 0.271802. For the latter, balanced accuracy increased from 0.582403 to 0.672176 while the ranking metrics were identical at reported precision.
- **H4 supported for recall.** Balanced weighting increased recall at a precision cost for both initial classifiers. The tree's small recall gain accompanied a decrease in F1 and balanced accuracy.
- **H5 supported for the engineered FS-002 inputs in the fixed-tree comparison.** F1 increased from 0.235705 with FS-001 to 0.288714 with FS-002. F1 was 0.285382 with exploratory FS-003, so the addition of log-price had no observed F1 gain. FS-002 remains the principal configuration.

| H4 model and weights | Precision | Recall | F1 | Bal. accuracy | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, None | 0.288886 | 0.012046 | 0.023104 | 0.504594 | 52 | 1,804 |
| Logistic Regression, balanced | 0.181264 | 0.700439 | 0.287984 | 0.691423 | 5,777 | 547 |
| Decision Tree, None | 0.218731 | 0.230010 | 0.224142 | 0.573773 | 1,500 | 1,406 |
| Decision Tree, balanced | 0.187255 | 0.233841 | 0.207907 | 0.565876 | 1,857 | 1,399 |

Only fold 5 changed its cutoffs in EXP-015. Rating Q3 remained 4.91 in all folds. Review Q2 stayed at 25 in folds 1–4 and rose to 26 in fold 5. The fold 5 training positives fell from 1,461 to 1,441 (9.124% to 8.999%) and validation positives fell from 365 to 358 (9.118% to 8.943%). Dummy F1 remained 0 and its mean accuracy moved from 0.908773 to 0.909123. Tree F1 moved from 0.288714 to 0.287425 and sensitivity from 0.692236 to 0.697676. The folds remain stratified under the fixed rule, and the changed cutoffs assign a different outcome for some rows. The sensitivity comparison leaves the primary fixed-label decision in place.

### Inner-fold interpretation

The selected Logistic Regression and Decision Tree were fitted for interpretation on inner fold 1. The treated logistic variant assigns a negative coefficient to the `Private room in hostel` property-type indicator (−1.966) and a positive coefficient to `Shared room in hostel` (+1.371). These signs indicate conditional shifts in the fitted log-odds when the one-hot indicator changes. Numeric effects refer to imputed, standardized predictors. Regularization, encoding and correlated features influence coefficients.

The selected tree had depth 8 and 139 leaves. Impurity-based importance concentrated on amenity count (0.555), maximum nights (0.137) and minimum nights (0.095). The root split uses an amenity count of 40.5. The local rule summary shows the upper branches. The relative importances can favor fields with many candidate splits and are sensitive to correlated fields. These model descriptions are conditional and predictive.

### Reproduction

Run the academic notebook in a fresh kernel. The local Level 007 directory holds the registry, 230 candidate-fold rows, candidate summaries, frozen configurations, paired comparisons, cost records and five figures covering initial versus selected F1, precision–recall, ROC, pooled confusion and the feature comparison. The [validation record](../LEVEL.md#level-007--hyperparameter-optimization--scientific-comparisons) gives the layouts, numerical tolerance and preservation checks. All evidence is from development CV and is specific to the Lisbon snapshot, the approved eligibility policy and the tested grids.

## Frozen held-out evaluation

EXP-016 through EXP-020 use the exact Lisbon dataset and the seed-42 80/20 split previously verified. Level 007's reviewed revision is `e1acf9a5f110f1879aa1c883e45b90cc4df23a8a`. The [frozen manifest](../configs/final_evaluation.json) has SHA-256 `dba1d07ed45a9c2faf18791612b5c254878d1e7a458d8aecde4f80780542c3be`. All configurations use FS-002 and standard estimator predictions. Estimate Q3 and Q2 exclusively on the 20,016 training rows, fit each model there, then use the same cutoffs to label 5,004 test rows for the single official session. The reservation contains 4,553 class 0 and 451 class 1 (9.0128% positive). [LEVEL 008](../LEVEL.md#level-008--final-held-out-evaluation)

| Experiment | F1 | Accuracy | Precision | Recall | Bal. accuracy | AP | ROC-AUC | TN | FP | FN | TP | Fit / predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-016 Dummy | 0.000000 | 0.909872 | 0.000000 | 0.000000 | 0.500000 | N/A | N/A | 4,553 | 0 | 451 | 0 | 0.545 / 0.239 |
| EXP-017 Decision Tree | 0.286871 | 0.683054 | 0.179921 | 0.707317 | 0.693984 | 0.215674 | 0.749872 | 3,099 | 1,454 | 132 | 319 | 0.618 / 0.245 |
| EXP-018 Logistic Regression | 0.270035 | 0.665068 | 0.168022 | 0.687361 | 0.675111 | 0.217446 | 0.728393 | 3,018 | 1,535 | 141 | 310 | 1.236 / 0.241 |
| EXP-019 Nearest Centroid | 0.246141 | 0.648681 | 0.152578 | 0.636364 | 0.643132 | 0.178373 | 0.681125 | 2,959 | 1,594 | 164 | 287 | 0.575 / 0.335 |
| EXP-020 KNN | 0.191063 | 0.895084 | 0.313131 | 0.137472 | 0.553801 | 0.179065 | 0.667232 | 4,417 | 136 | 389 | 62 | 0.533 / 7.933 |

Confusion matrices use true labels on rows and predicted labels on columns, both ordered 0, 1. Every matrix contains 5,004 observations with common class denominators. The dummy's constant score makes AP and ROC-AUC unavailable under the reporting convention. Analytical constant-score values are AP 0.090128 and ROC-AUC 0.5. The five fits took 3.506 s and prediction and scoring took 8.994 s. The evaluator's full wall time was 14.200 s. The completed final session is recorded at 2026-12-05T08:46:19 UTC. Aggregate output hashes are retained locally with the official evidence.

| Model | Initial CV F1 | Selected CV F1 | Test F1 | Test minus selected CV | Absolute difference | Observed test rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.000000 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | 5 |
| Decision Tree | 0.224142 | 0.288714 | 0.286871 | -0.001844 | 0.001844 | 1 |
| Logistic Regression | 0.023104 | 0.287984 | 0.270035 | -0.017949 | 0.017949 | 2 |
| Nearest Centroid | 0.271802 | 0.272295 | 0.246141 | -0.026154 | 0.026154 | 3 |
| KNN | 0.138418 | 0.173565 | 0.191063 | +0.017499 | 0.017499 | 4 |

The Decision Tree was selected in development at F1 0.288714. The highest observed test F1 was 0.286871 for Decision Tree. The fixed development decision remains the study's selection. Similar development and test scores describe this particular split. The small development difference, extensive fold reuse and uneven search budgets preclude a claim of superiority between model families. The selected tree's test precision was 0.1799 at recall 0.7073, which limits practical use. The task involves a contemporaneous review-based label, listing-level holdout and possible shared hosts.

### Full-training interpretation

The Logistic Regression and Decision Tree were fitted on all 20,016 training rows. The leading absolute logistic coefficients were `categorical__neighbourhood_group_cleansed_Vila Franca De Xira` (-2.2015), `categorical__property_type_Private room in hostel` (-2.1491), `categorical__property_type_Private room in serviced apartment` (-2.0034). Interpret numeric coefficients per standardized unit after imputation. Category coefficients apply to the particular indicator representation. Joint associations and regularization affect signs and sizes.

The selected tree had depth 8 and 131 leaves. Its leading impurity importances were `numeric__amenities_count` (0.6314), `numeric__minimum_nights` (0.1064), `numeric__maximum_nights` (0.1030). The upper rule summary starts with `numeric__amenities_count <= 37.50`. Split opportunities and correlated predictors can influence this ranking. Interpret the coefficients and tree rules as fitted predictive associations.

The aggregate summary, class distribution, confusion matrices, development comparison, interpretation, figures, exact manifest reference and execution receipt are under the ignored `results/level-008/` directory.

The private article uses the recorded official evidence for its test tables, figures and discussion. The local archive preserves the execution outputs of the standalone notebook. The PDF, archive and separate defense guide remain in the ignored release directory. [Academic release](adr/009-standalone-academic-release.md)
