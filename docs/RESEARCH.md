# Research plan

## Research question

**RQ1.** To what extent can Airbnb listing characteristics predict listing success in Lisbon, and how do different supervised machine learning algorithms compare under a reproducible, leakage-controlled evaluation framework?

The outcome is the professor's binary recommendation label defined from observed review scores and counts. It measures the supplied cross-sectional data. A forecast would require a prediction time, predictors available by that time, future outcomes and a temporal evaluation design. The present design cannot establish causal effects. City-specific sampling, Airbnb's review process, and the decision to label unrated listings as negative can influence apparent performance.

## Proposed hypotheses

| ID | Proposed hypothesis | Potential comparison for review |
| --- | --- | --- |
| H1 | Listing characteristics carry useful predictive information for the recommendation label. | Compare approved candidates with a dummy control using the same validation partitions and primary metric. |
| H2 | At least one nonlinear candidate scores higher than Logistic Regression on the approved primary validation metric. | Compare candidates on the same validation partitions with a comparable feature protocol and tuning budget. Interpret differences as predictive evidence for the tested configurations. |
| H3 | Scaling improves distance-based classifiers. | Compare scaled and unscaled variants within KNN and Nearest Centroid, holding other choices fixed where feasible. |
| H4 | Imbalance treatment improves minority-class recall, potentially at a precision cost. | Compare untreated and approved treated variants within a single model. Inspect recall and precision together. |
| H5 | Feature selection or feature engineering improves generalization. | Test one approved change at a time against the same base feature pipeline. Fit any data-dependent selection within training folds. |

## Decisions for review

| Decision | Alternatives and trade-offs |
| --- | --- |
| Initial split before labels exist | A seeded unstratified split is simple, with possible class imbalance across partitions. A host-grouped split could measure transfer to unseen hosts and reduce host overlap, with potentially different class proportions. Review prediction scope and repeated entities before approval. Label-based stratification built from full-data cutoffs would violate the statement. |
| Labels during cross-validation | Outer-training cutoffs give a shared definition across folds, while fold validation outcomes contribute to that definition. Fold-training cutoffs keep each fold's validation outcomes independent of the learned cutoff, while the definition and class balance can change across folds. Document fold construction, quantile interpolation, handling of missing counts if present, and how metrics would be interpreted. Final held-out labels use outer-training cutoffs in both cases. |
| Feature boundary | Define when predictors would be available. Review related review counts, subscores and dates, superhost status, occupancy and revenue estimates and availability snapshots. Their timing and derivation can compromise the intended interpretation. Approve an auditable feature policy before fitting. |
| Primary metric | Positive-class F1 is a candidate when both false positives and false negatives matter. Precision or recall may be preferred if an error type has priority. Agree on the primary metric, positive label and handling of undefined scores before optimization. |
| Baseline and comparisons | Review a `DummyClassifier` control separately from the required taught models. Use common validation partitions and record planned changes. Gate tuning, threshold changes and imbalance interventions on their expected methodological value and the submission timeline. |

All hypotheses and comparisons above are proposed for Tech Lead review and Project Owner approval. Logistic Regression, K-Nearest Neighbors, Nearest Centroid and Decision Tree are the taught candidates. Consult [the academic mapping](ACADEMIC_REQUIREMENTS.md) for rationale and examples. The [experiment log](EXPERIMENTS.md) will record successful, inconclusive and unsuccessful runs with their conditions and limitations.
