# ADR-005 — Fit raw-input preprocessing inside each fold

- Date: 2026-12-03 (Lisbon)
- Status: Approved and implemented for LEVEL 005
- Related history: [LEVEL 005](../../LEVEL.md#level-005--preprocessing-pipelines)

## Decision

Create an unfitted, cloneable scikit-learn `Pipeline` for each requested predictor configuration and scaling policy. The first step engineers the approved features from raw listing columns. A `ColumnTransformer` then prepares numeric and categorical fields and emits a dense `float64` matrix. Dense output serves Logistic Regression, KNN, Nearest Centroid and Decision Tree under one representation. Measure width and storage on an actual fold before adopting this representation in the planned experiments.

| Branch | Training-fold behavior |
| --- | --- |
| Numeric | Learn medians with `SimpleImputer(keep_empty_features=True)`. Retain entirely missing training columns using zero when no median is available. Apply `StandardScaler` after imputation for Logistic Regression, KNN and Nearest Centroid. For Decision Tree, pass imputed values through without scaling. |
| Categorical | Impute a reserved missing token, `__airbnb_missing_category__`, then fit `OneHotEncoder` with `min_frequency=20` and `handle_unknown="infrequent_if_exist"`. An observed category equal to the reserved token is rejected. |

An infrequent bucket pools levels below 20 fold-training observations, including the missing token if it falls below that cutoff. An unseen level maps to the bucket when one exists. If it does not, every indicator for that field is zero. Literal levels sharing the encoder's special infrequent prefix are escaped one-to-one so they have distinct output names. Category vocabularies and frequencies come from fold training. Validation uses only the fitted transformation.

## Rationale and limitations

Assignment p. 2 and Lecture 4 pp. 23–24 and 27–30 require training-only fitting and support a pipeline with separate column operations. The teaching notebook `data_prep.ipynb` cells 17–21 and 27–29 demonstrates medians, scaling, nominal encoding and composition. The fixed frequency cutoff and missing token are study choices. Lecture 5 p. 7 motivates scaling for distance-based models. Lecture 3 pp. 13–14 supplies the Logistic Regression and regularization context. The decision-tree deck, labeled Lecture 7, pp. 29–34 motivates an unscaled tree and later complexity control.

Use the five reusable, shuffled stratified folds and existing fixed labels from [ADR-003](003-comparative-validation.md). Hold the final test partition outside the workflow. Zero for an empty numeric column is a defined fallback when a fold has no observed training values. Numeric extremes are kept, and a distinct missing categorical level may be pooled. Preprocessing diagnostics describe fitted transformations and matrix sizes. They provide no estimate of predictive performance.
