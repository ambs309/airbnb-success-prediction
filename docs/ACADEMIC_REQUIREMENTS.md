# Academic requirements and reference mapping

## Source of authority

The project statement, *Projeto 1 - Previsão de Sucesso de Anúncios no Airbnb (2026_27).pdf*, governs the academic work. References use physical PDF pages and one-based notebook cell positions. The lecture and notebook mappings identify teaching support. Project-level controls such as ADRs, the candidate dummy baseline and the approval workflow are additional engineering and research practices.

## Assignment traceability

| Source | Requirement | Intended implementation or evidence |
| --- | --- | --- |
| Statement pp. 1–2 | Submission is mandatory. Missing the project means failing the practical component. Work in groups of two on the assigned city and compare classifiers trained from listing characteristics. | Use the professor-supplied Lisbon CSV. Explain the dataset and prediction question in the notebook and report. |
| Statement p. 1 | Recommended means `review_scores_rating >= Q3` **and** `number_of_reviews >= Q2`. Missing ratings are class `0`. | `src/target.py` validates input values, derives training cutoffs and assigns labels with inclusive comparisons. Tests cover missing ratings, zero counts and ties. |
| Statement pp. 1–2 | Split first and calculate both cutoffs on training data. Reuse those cutoffs for the test labels. | The notebook estimates the cutoffs from outer training and checks the expected values and label fingerprint before continuing. A synthetic regression verifies that perturbing held-out values leaves training thresholds unchanged. The final protocol will reuse the outer-training thresholds. See Lecture 4 pp. 20–24 and `data_prep.ipynb` cells 15–16. The teaching notebook starts with known labels and can stratify directly. |
| Statement p. 2 | Describe dataset size, variable types and missing values. Review numerical distributions and outliers, justify their treatment, and discuss training-label imbalance. | LEVEL 002 records integrity, structure and class balance. LEVEL 003 profiles training distributions, missingness, outliers and feature provenance. Lecture 4 pp. 6–9, especially p. 7, and `data_prep.ipynb` cells 6–12 support investigating an unusual value before choosing a treatment. |
| Statement p. 2 | Fit all learned prep after the split, including imputation, scaling, encoding, feature selection and any resampling. | LEVEL 005 fits medians, scaling, encoding and category frequencies inside an actual inner-training fold. Validation uses the fitted pipeline. Lecture 4 pp. 6–18, 20–24 and 27–30, and `data_prep.ipynb` cells 17–21 and 27–29, support this design. [Preprocessing decision](adr/005-fold-safe-preprocessing.md) |
| Statement p. 2 | Prepare suitable predictors while preserving the evaluation boundary. | LEVEL 004 restricts raw inputs and engineered outputs to the [approved allowlists](adr/004-predictor-eligibility.md). Lecture 4 pp. 23–24 and `data_prep.ipynb` cells 13–14 distinguish deterministic row-local transformations from learned fitting. |
| Statement p. 2 | Train at least three eligible classifiers taught through Lecture 7. Justify any other course algorithms in the report. | LEVELs 006 and 007 evaluate Logistic Regression, KNN, Nearest Centroid and Decision Tree. The experimental majority control does not count towards the required classifiers. Lecture 3 pp. 13–14 covers logistic modeling and regularization, Lecture 5 p. 7 motivates scaling for distance-based models, and the deck labeled Lecture 7 pp. 29–34 supports tree-complexity analysis. [Runs](EXPERIMENTS.md) |
| Statement p. 3 | Use test data once, at the end, for selected models. Compare performance and explain which model is most appropriate. | Select FS-002 configurations on mean positive-class F1 and report complementary metrics. Record the frozen choices before the final test and use the training-derived cutoffs and standard prediction rules throughout. Lecture 3 pp. 15–27 and `Lecture_3_LogReg_and_Evaluation.ipynb` cells 13–23 and 44–56 support the metric interpretation. [Selection protocol](adr/007-controlled-model-selection.md) · [Final protocol](adr/008-frozen-held-out-evaluation.md) |
| Statement p. 3 | Submit a four- to six-page article-format report with Introduction, Dataset, Preprocessing, Modeling, Results and Discussion, and Conclusions. Visualizations are recommended in both deliverables. | The private six-page article uses the six sections, development and test metrics, a selected-model confusion matrix and controlled comparisons. It includes the numerical results from the preserved evaluation. |
| Statement p. 3 | Submit a ZIP through the course Moodle by 5 December 2026 at 23:59 Lisbon time, with an executable `.ipynb` and PDF report. Late submissions are rejected. Fix random seeds throughout. | The verified ZIP contains the independently executable academic notebook and PDF. The professor sends the assigned CSV separately. The notebook includes checksum and relative placement instructions. The grading-machine details remain unverified. [Release decision](adr/009-standalone-academic-release.md) |
| Statement p. 4 and `L1.pdf` p. 10 | AI tools are permitted and authors remain responsible for their work. Inability to explain or modify elements of the work as requested can result in a zero. The professor adjudicates copying. Both copying and allowing others to copy result in a zero. | Keep the code understandable, preserve private materials and coursework, and review the implementation and report together before submission. |

## Reviewed source inventory

### Project statement and data card

The 10-page statement was reviewed in full. Pages 1–4 cover the project rules. Pages 5–10 cover the Inside Airbnb data card. The data card includes listing and scrape identifiers and host metadata (pp. 5–6), property, capacity, price and booking constraints (pp. 7–8), and availability, reviews and derived host counts (pp. 8–10). The table marks fields calculated by Inside Airbnb. In particular, `reviews_per_month` is derived from review count and review timing (p. 10), making it a direct proxy for a target input. The price is in local currency and the dollar symbol is an export artifact (p. 7). Availability can reflect both booked and host-blocked nights (pp. 8–9). Visual inspection confirmed that the PDF leaves some host and review field definitions blank (pp. 6 and 9) and lists `Hotel` among four `room_type` values while describing three in prose (p. 7). Validate actual CSV representations before finalizing parsing.

### Lecture PDFs

| Original file | Pages reviewed | Support and caveats |
| --- | --- | --- |
| `L1.pdf` | 13 | Pp. 3–5 course scope and model families. P. 6 shows a 45% course weight for Project 1. P. 10 covers academic integrity and restrictions on sharing project code across groups. |
| `L1CONTINUATIONpptx.pdf` | 19 | Pp. 8–10 and 15–18 classification, regression, supervised workflow, features and labels. P. 19 bias, privacy and interpretability. |
| `Copy of 3.pptx.pdf` | 14 | Cover labels this Lecture 2. Pp. 3–12 cover least squares, continuous outputs and regression metrics. Pp. 13–14 contrast linear and logistic models. Useful context for classifier eligibility. |
| `Lecture 3 - Logistic Regression and Evaluation.pptx.pdf` | 27 | Pp. 5–14 logistic model and regularization, pp. 15–23 confusion matrix, accuracy, precision, recall and F1, pp. 24–27 decision thresholds. P. 14 illustrates penalties using linear regression's squared error. P. 26 demonstrates application of a preset cutoff to test probabilities. Selection belongs on validation. |
| `Lecture 4.pptx.pdf` | 30 | Pp. 6–15 data cleaning, outliers, scaling, encoding, imputation and feature selection or engineering. Pp. 16–18 imbalance and training-only sampling. Pp. 20–24 partitioning, leakage and cross-validation, with group and time alternatives. Pp. 27–30 pipelines and mixed-column transforms. The generic graphic on p. 4 puts splitting after transformation. Follow the detailed train-only fit guidance on pp. 23–24 and 28 and the assignment's split-first rule. Stratified examples assume labels already exist. |
| `Lecture 5.pptx.pdf` | 29 | Pp. 4–8 and 11–22 KNN voting, distance, `k`, tuning and dimensionality. Pp. 23–29 Nearest Centroid and its limitations. P. 7 demonstrates training-only fitting for scaling. |
| `Lecture_6.pptx.pdf` | 40 | Cover labels this Lecture 7. Pp. 3–17 and 23–29 decision rules and splitting criteria, pp. 30–35 overfitting, pruning and train-only CV, pp. 36–40 optional Random Forest, out-of-bag evaluation and importance. P. 34 has shuffled folds without a seed and defaults to estimator scoring. Use an explicit seed and approved metric in this study. |

The lecture materials cover validation and leakage but do not specify a split protocol for a quartile-defined outcome. The [research plan](RESEARCH.md#planned-validation-and-evaluation) records the project's protocol and remaining choices.

### Teaching notebooks

The review covered all 179 source cells, including 74 code cells and 105 Markdown cells. The code review was static. The notebooks contain unfinished exercises. Preserve the originals and reimplement any selected methods against the project's approved evaluation design.

| Original file | Cells | Reusable guidance and incomplete examples |
| --- | --- | --- |
| `data_prep.ipynb` | 38 | Cells 4–12 cover leakage, duplicates and outliers, 13–14 row-local feature engineering, 15–21 splitting and train-fitted transforms, and 24–35 correlation, `ColumnTransformer`, pipelines, CV, imbalance and final evaluation. Eleven code cells have TODOs. Cells 11, 16, 18, 28, 32 and 35 have `pass` or `...`. The example uses `sns.load_dataset('titanic')` and assumes labels are available for stratification. |
| `decision_trees.ipynb` | 30 | Cells 4–11 cover prep and interpretation, 13–18 validation curves and pipeline `GridSearchCV`, and 20–29 bootstrap, Random Forest and importance. Nine code cells have TODOs. Cell 5 calls `.set_output` on `...`. Test permutation importance in cell 29 could only be a frozen final interpretation, with no feedback into selection. Forest out-of-bag scoring excludes a tree's bootstrap rows while shared upstream preprocessing can still see the full outer training data. |
| `KNN_NC.ipynb` | 23 | Cells 3–13 cover KNN with Iris and 14–21 Nearest Centroid with Wine. Both support investigating scaling using sklearn estimators on common Lisbon partitions. Split, scaling and prediction code have blanks, cells 9 and 17 have `pass` and misspelled metric defaults, and cell 23 has a syntax error. Its classifier examples use different datasets and cannot support a controlled comparison. |
| `Lecture_3_LogReg_and_Evaluation.ipynb` | 60 | Cells 6–12 cover model fitting and probabilities, 13–23 cover confusion matrices and metrics, 24–40 cover `titanic_clean.csv`, the majority-class baseline and Logistic Regression, and 44–56 illustrate decision thresholds. Cell 56 directs threshold selection to validation. `___` placeholders recur, including cells 7, 28, 33, 49 and 55. |
| `Linear_Regression.ipynb` | 28 | Cells 6–21 cover manual and sklearn regression and 24–27 cover MSE and R². Eleven code cells have TODOs. Cell 23 has incomplete assignments and a syntax error. This material illustrates continuous-outcome methods. |

### Classifier and evaluation implementation

| Study decision | Original references | Project-specific practice |
| --- | --- | --- |
| Logistic Regression and majority control | Lecture 3 pp. 13–14 and `Lecture_3_LogReg_and_Evaluation.ipynb` cells 6–12 and 29–30 | Use L2 logistic loss and the pinned sklearn API. Evaluate the majority rule on the exact same folds as the four eligible models. |
| Metrics and decision rules | Lecture 3 pp. 17–27 and `Lecture_3_LogReg_and_Evaluation.ipynb` cells 13–23 and 48–56 | Use mean positive-class F1, complementary metrics, and pooled out-of-fold matrices. The project keeps the estimators' standard decision rules and uses suitable native scores for ranking metrics. |
| Fold-local fitting and class weights | Lecture 4 pp. 16–18, 20–24, 28 and 30 and `data_prep.ipynb` cells 17–18, 27–32 and 34–35 | Refit preprocessing and classification together in every training fold. Compare balanced weights with fixed untreated parameters. The fold-local label sensitivity is additional to the primary fixed-label design. |
| Distance-based classifiers | Lecture 5 pp. 4–19 and 23–29 and `KNN_NC.ipynb` cells 3–4, 6–17 and 21 | Compare KNN and Nearest Centroid on the same features and frozen Lisbon folds. Control scaling and record candidate-specific score availability. |
| Tree depth, leaves and interpretation | `Lecture_6.pptx.pdf` pp. 23 and 29–34 and `decision_trees.ipynb` cells 7–11 and 13–18 | Control depth and leaf size, rank by F1 and show a depth-limited rule summary from an inner fold. The teaching grid uses accuracy. The four families, compact grid and related controls are documented in the [experiment index](EXPERIMENTS.md). |

### Dataset files

| Original file | Role | Format verification | SHA-256 |
| --- | --- | --- | --- |
| `lisbon.csv` | Assigned research input | UTF-8 CSV with a header, 25,020 data records and 90 fields. All records had the expected width. Both target inputs are present. | `4109f1077d3c7c0ec84e7f0ca2a6c2b51e3d71c27cc2174a1212c01a0a52e494` |
| `titanic_clean.csv` | Auxiliary input for the Logistic Regression teaching notebook | UTF-8 CSV with a header, 714 data records and seven fields. All records had the expected width. `survived` is the exercise label. | `a5bc18335a6e344607fbeb5076b3966e19d0d32a7d92957a955a52240956ae05` |

The header contains 15 columns beyond the 75 fields named in the supplied card. The additional fields are grouped below. Their meanings, timing and provenance require review before use.

| Group | Fields present only in the supplied CSV |
| --- | --- |
| Profile and tenure | `host_profile_id`, `host_profile_url`, `hosts_time_as_user_years`, `hosts_time_as_user_months`, `hosts_time_as_host_years`, `hosts_time_as_host_months` |
| Price quote | `price_quote_checkin_date`, `price_quote_checkout_date`, `price_quote_total_price`, `price_quote_price_per_night`, `price_quote_raw` |
| Availability and outcome proxies | `availability_eoy`, `number_of_reviews_ly`, `estimated_occupancy_l365d`, `estimated_revenue_l365d` |

The professor supplied the Lisbon extract for the assigned city. `last_scraped` and `calendar_last_scraped` each span 19–22 September 2026 in this file. The 69,886,974-byte copy under `data/raw/` matches the original hash. Source columns are retained as nullable strings. Observed logical formats, missingness and cardinality are reported for training only. The numeric `bathrooms` field is entirely missing in training, while the textual field is populated. The price field retains its export symbol. Review estimates and time-window fields need provenance review. [Training inventory](training_feature_inventory.csv)

The supplied card names the overall rating but leaves its scale blank (p. 9). Airbnb documents overall experience ratings on a 1–5 star scale and describes the listing rating as their mean. The observed training range is 1–5. LEVEL 003 therefore validates present target ratings in the inclusive 1–5 range. [Airbnb rating scale](https://www.airbnb.com/resources/hosting-homes/a/why-reviews-matter-41) · [Airbnb listing rating calculation](https://www.airbnb.com/help/article/13)
