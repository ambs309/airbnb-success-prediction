# ADR-008 — Evaluate the frozen models on the held-out partition

- Date: 2026-12-04
- Status: Approved
- Related level: [LEVEL 008](../../LEVEL.md#level-008--final-held-out-evaluation)
- Reviewed development code: `e1acf9a5f110f1879aa1c883e45b90cc4df23a8a`

## Context and decision

The [versioned manifest](../../configs/final_evaluation.json) records the data identities, label policy, selection criterion, the model chosen by development F1 and all five complete estimator specifications. The notebook verifies the reproduced ordered selections, development F1 and inner fold fingerprints before running the final section. The Decision Tree is the preselected model. All four taught configurations and the most-frequent control use FS-002 and the standard estimator decisions.

Recover the original train and test rows from the exact assigned CSV and verify disjointness and ordered fingerprints. Estimate the two thresholds from outer training, verify the expected values and training label fingerprint, and fit each pipeline on outer training. Use the same thresholds to label the held-out rows. The final session reports all five models side by side. The observed holdout ranking is descriptive and has no role in the frozen selection.

Report F1 for class 1, accuracy, precision, recall, balanced accuracy and confusion counts. Report AP and ROC-AUC when suitable native scores exist. The existing reporting convention leaves ranking measures unavailable for the always-majority control. For constant scores and two classes, the analytical values are ROC-AUC 0.5 and AP equal to positive prevalence.

## Execution and provenance

The reference notebook and the standalone submission copy run the same development and evaluation cells. Use the training-only mode and synthetic tests to check the layout, metrics, score extraction and fitting boundary before opening the holdout. The final session creates a new local evidence directory and records the manifest checksum and execution status. An existing session directory protects the evidence from replacement. A separate fresh extraction permits an evaluator to reproduce the frozen experiment. Keep row-level scores and fitted pipelines in memory.

## Alternatives and limitations

Test-driven thresholding, model selection or additional interventions would spend the reserved test information. The approved experiment instead reports the consequences of the frozen decisions, including an observed test ordering that may differ from development. Interpret Logistic Regression and Decision Tree from full-training fits. Coefficients and impurity importance describe model behavior under the chosen representation.

This holdout measures transfer to unseen Lisbon listings from a cross-sectional snapshot, with possible host overlap. Class imbalance, an outcome derived from observed reviews and outer-training-informed development decisions limit the interpretation of both validation and test estimates. [Outer split](002-listing-split-and-target.md) · [Validation](003-comparative-validation.md) · [Development selection](007-controlled-model-selection.md)

## Academic basis

Statement pp. 1–3 requires training-derived target cutoffs, learned preparation fitted on training, comparison of taught classifiers and final use of the held-out sample. Lecture 3 pp. 17–27 motivates complementary classification metrics and Lecture 4 pp. 20–24 separates training, validation and testing. The manifest, score-availability convention and execution receipt are reproducibility controls for this study.
