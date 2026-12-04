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
