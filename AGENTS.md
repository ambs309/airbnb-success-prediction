# Development contract

## Project and roles

Airbnb Listing Success Prediction is a comparative applied machine learning study at Universidade Lusófona for academic year 2026/2027. Bruno Saraiva is the professor. Submission is due 5 December 2026 at 23:59 Lisbon time. Prioritize academic compliance and scientific correctness, then core reproducibility, engineering quality, additional experiments and portfolio presentation in that order. Follow the assignment's academic integrity requirements when sharing project work.

- The Project Owner understands, approves and defends the work. The student authors must be able to explain and modify every submitted component.
- The Tech Lead reviews architecture, research methodology and significant technical decisions.
- Codex implements the approved scope, maintains the repository and documentation, tests, debugs and verifies reproducibility. Identify and justify significant decisions before implementation. Obtain review from the Tech Lead and approval from the Project Owner for major methodology and architecture choices.

The professor's statement governs academic methodology. Use the original local files in `references/` and the page and cell mapping in [ACADEMIC_REQUIREMENTS.md](docs/ACADEMIC_REQUIREMENTS.md). Preserve the originals and flag conflicts or inaccessible materials. Treat lecture examples as teaching aids. Read both the code and Markdown of a reference notebook before adopting a method. Treat incomplete exercises, example datasets and cached outputs as teaching context.

## Academic and leakage rules

- Use the assigned Lisbon listing data for supervised binary classification. Split the raw rows before constructing labels. [ADR-002](docs/adr/002-listing-split-and-target.md) records the approved outer split. [ADR-003](docs/adr/003-comparative-validation.md) records the fixed outer-training label policy for the planned comparison and the proposed validation settings and sensitivity study.
- For the final refit and held-out evaluation, compute the rating Q3 and review-count Q2 only on the outer training rows. Use both inclusive comparisons with `review_scores_rating` and `number_of_reviews`. Assign `0` when the rating is missing or either condition fails. Apply the same outer training cutoffs to the held-out test labels. During model selection, construct labels according to the separately approved cross-validation protocol.
- Keep both target inputs out of the features. Review other review metrics, related missingness indicators, dates, status and estimated outcomes as leakage candidates. Document feature availability, provenance and any exclusion or inclusion decisions.
- Fit imputers, scalers, encoders, feature selection and any resampling only on the applicable training partition. Refitting learned preprocessing independently in each training fold is required. Resampling is confined to training folds during cross-validation and to the outer training partition for an approved final refit.
- Use the held-out test set once during final evaluation of the frozen selected models. Reserve model, feature, hyperparameter and operating-threshold selection for training and validation. Apply metrics, error conventions and an approved primary objective consistently. Discuss precision, recall, F1, accuracy and the confusion matrix as appropriate. Accuracy alone is insufficient.
- Compare at least three eligible taught classifiers. Logistic Regression, K-Nearest Neighbors, Nearest Centroid and Decision Tree are initial candidates. Consider a `DummyClassifier` control separately. Linear Regression is ineligible for the required count. Additional models and imbalance interventions need justification and review.
- Use fixed, recorded seeds wherever randomness applies. The final ZIP submitted through Moodle contains a reproducible notebook and a four- to six-page article-format PDF report with Introduction, Dataset, Preprocessing, Modeling, Results and Discussion, and Conclusions. The notebook must run from start to finish with all required code available in the approved submission layout. Keep the report and notebook explainable for the defense.
- The study classifies a label derived from observed reviews. Future forecasting and causal claims require further evidence. Keep hypotheses provisional until supported by controlled experiments. Report unsuccessful and negative results.

## Engineering and validation

Use English for new source, variable and function names, filenames, technical and notebook documentation, and commit messages. Original reference filenames retain their original spelling. Keep code simple, modular, typed where useful and easy to explain. Reuse scikit-learn estimators and pipelines where appropriate. Separate data access, target creation, preparation, modeling and evaluation as those responsibilities become necessary. Keep configuration explicit and dependencies minimal. Verify the existing `.venv` and use its Python for project installations and execution. Record installed versions and verify compatibility before introducing dependencies. MLflow, DVC, Docker and other optional infrastructure require explicit approval.

Introduce Pytest, Ruff, dependency checks, executable-notebook validation and lightweight GitHub Actions as implementation warrants them. Cover input validation, split isolation, target boundaries and missing ratings, leakage exclusions, fold-local fitting, reproducibility, evaluation behavior and notebook execution. Use synthetic fixtures so CI can run without private references or data. Report checks and outcomes as executed. Describe any check that could not run.

## Documentation and traceability

- [README.md](README.md) presents the project, setup, status, limitations and verified results when available.
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the current system, data flow and design constraints. [ACADEMIC_REQUIREMENTS.md](docs/ACADEMIC_REQUIREMENTS.md) maps academic obligations to sources and intended implementation.
- [RESEARCH.md](docs/RESEARCH.md) records the research question, proposed hypotheses, methodological choices and limitations. [EXPERIMENTS.md](docs/EXPERIMENTS.md) indexes actual runs and their evidence.
- [Decision records](docs/adr/) use sequential `ADR-001`, `ADR-002`, and later identifiers for significant engineering or scientific decisions. Include date, status, context, decision, alternatives, justification, consequences and limitations. Link each ADR to its LEVEL. Approved protocols should explain the academic source or identify an additional recommendation.
- [LEVEL.md](LEVEL.md) is append-only engineering and research history. Record each coherent development change, decision, correction, refactoring or experimental iteration as the next `LEVEL XXX`. Record date, status, category, linked ADRs and experiments, context, objective, alternatives, decision, academic basis, changed files, validation evidence, actual results, limitations, conclusion and next steps as applicable. Distinguish Proposed, Approved, Implemented, Validated, Rejected and Superseded. Record corrections as new entries linked to earlier levels.
- Assign sequential `EXP-001`, `EXP-002`, and later identifiers to experiments. Record hypothesis, dataset version or checksum, seed, features, preprocessing, model and hyperparameters, validation strategy, metrics, timing, code revision, observations, limitations and conclusion. Use Markdown with CSV or JSON where appropriate. Compare configurations on consistent validation partitions and isolate changes where feasible. Consult the decision and experiment histories before changing a protocol.

## Git and privacy

Keep `main` for stable versions. The initial LEVEL 001 commit is the direct-commit exception. For subsequent work, create a short-lived `feature/*`, `experiment/*` or `fix/*` branch and open a pull request. Merge after successful validation, review and Project Owner approval. Use small Conventional Commits in English with a LEVEL reference, for example `feat(target): implement train-only target calculation` followed by `Refs: LEVEL 003` in the body. Force pushes are prohibited. Introduce automated checks progressively and consider branch protection or rulesets when supported and appropriate for the team.

Preserve global Git identity and controls. Keep the virtual environment, original references, raw data, credentials, identifying records, notebook checkpoints and sensitive outputs out of tracking. Use the local placement instructions in [README.md](README.md). Obtain explicit authorization before creating a remote, pushing, publishing academic materials or performing destructive Git operations. Publish only approved project-owned work and aggregate evidence. The professor advises students against sharing project code or reports with others and adjudicates copying cases.

## Workflow and definition of done

1. Read this contract, the current architecture and relevant LEVEL and ADR entries. Identify the applicable academic requirements and inspect the implementation and source materials.
2. Record assumptions, alternatives and risks. Explain major decisions before implementation and obtain the required review and approval. Stay within the approved scope.
3. Implement and execute relevant tests or checks. Record actual results, scope limits and unresolved questions. Update LEVEL, ADRs, experiments and other documentation where applicable.
4. Confirm the implementation works in its normal entry point, is understandable and reproducible, respects academic rules and has no known leakage. Summarize evidence and prepare a Conventional Commit message. Treat implementation and validation as distinct states.
