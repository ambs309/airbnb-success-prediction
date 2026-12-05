# Development history

Each LEVEL records one coherent engineering or research change. Append subsequent entries and link corrections to the original LEVEL.

## LEVEL 001 — Project Initialization & Engineering Standards

### Metadata

- Date: 2026-12-02 (Lisbon)
- Status: Validated for LEVEL 001
- Category: Repository initialization and academic source review
- Related ADR: [ADR-001](docs/adr/001-local-reference-layout.md)
- Related experiments: None

### Context and objective

The workspace began with the existing isolated Python virtual environment and the complete academic reference bundle. Git was available with the owner's global configuration, and the workspace had no local repository. The objective was to verify the environment and sources, establish a reproducible engineering foundation and document the academic requirements and review gates.

### Alternatives and decision

Keep the original flat reference layout and use a local, ignored working copy only when loader implementation needs it. Organizing by reference type would require renaming or moving paths and could affect the teaching notebook that uses a sibling dataset. The documented layout introduces each component when its approved use is concrete. [ADR-001](docs/adr/001-local-reference-layout.md) records the rationale and limitations.

### Academic foundation

Reviewed all 10 pages of the project statement, including the data card, and used the assignment to resolve conflicts with the teaching examples. Reviewed the seven lecture decks and five notebooks for candidate models, validation, leakage and interpretation. The [academic mapping](docs/ACADEMIC_REQUIREMENTS.md) records page and cell evidence, unfinished exercises and schema differences. The [research plan](docs/RESEARCH.md) records proposed hypotheses and alternatives for future review.

### Implementation and changed files

- Initialized `main` locally after writing `.gitignore`. Kept the originals and the existing `.venv` in place.
- Added `README.md`, `AGENTS.md`, `LEVEL.md`, and `requirements.txt`.
- Added `docs/ARCHITECTURE.md`, `docs/ACADEMIC_REQUIREMENTS.md`, `docs/RESEARCH.md`, `docs/EXPERIMENTS.md`, and `docs/adr/001-local-reference-layout.md`.

### Validation and evidence

- Verified Windows PowerShell 5.1.26100.10068, 64-bit CPython 3.12.10 in the existing isolated `.venv`, pip 25.0.1 and Git 2.56.1.windows.1. Verified the configured Git author identity, default branch `main` and editor `code --wait`. VS Code reported 1.149.0 with the Python, Pylance, Jupyter and OpenAI Codex extensions. The initialization prompt listed VS Code 1.148.0. The CLI printed sandbox-related logging diagnostics while returning the version and extension list.
- Extracted text locally with `pdftotext -layout -enc UTF-8`. The reference review covered 182 PDF pages, with Windows PDF rendering for graphical slides and data-card layout checks. Parsed 179 notebook cells and used Python's `ast.parse` on the 74 code cells, which surfaced two syntax errors in unfinished examples. Teaching code was reviewed statically.
- Parsed both CSVs with Python's strict `csv.reader`. Verified UTF-8 decoding, headers and consistent row widths across 25,020 Lisbon and 714 Titanic records. The checks used no target calculations or distribution analysis. Recorded dataset SHA-256 values in the reference inventory.
- Compared all 15 originals against their initial SHA-256 values and verified all local links in the eight Markdown documents.
- Used `git status --short --branch --ignored`, `git ls-files --stage`, `git check-ignore -v` and `git remote -v` to confirm `main`, an empty index, ignored reference and environment inputs, and no configured remote. Verified the proposed raw path, notebook checkpoints, credentials, generated results and ZIPs against the ignore rules.
- Resolved the dependency graph with a wheel-only `pip install --dry-run` and installed it with the existing interpreter using `pip install --only-binary=:all: -r requirements.txt`. All 111 applicable pins matched installed metadata. `pip check` reported no broken requirements. The Notebook, Pytest and Ruff version commands returned the pinned versions. A single arithmetic cell executed in a Jupyter kernel running from `.venv`.
- Initial sandbox checks hit Windows Code Integrity errors while loading pandas and SciPy native modules. An approved out-of-sandbox retry imported `scipy.stats`, seaborn and scikit-learn and rendered a synthetic histogram to memory with pandas and Matplotlib's Agg backend. Subsequent ordinary sandbox imports passed. The checks used the installed pins, with Windows policy settings intact.

| Direct dependency | Verified installed version |
| --- | --- |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| scikit-learn | 1.9.1 |
| Notebook | 7.6.5 |
| Pytest | 9.2.0 |
| Ruff | 0.17.6 |

### Results and limitations

LEVEL 001 establishes the local engineering foundation and the academic traceability. The project still needs approval of the raw split, cross-validation cutoff policy, candidate feature boundary and primary metric. The final notebook packaging must be compatible with the grading environment's access to the assigned CSV and any supporting code. Dependency and runtime checks covered Windows x64 with CPython 3.12.10.

### Conclusion and next level

Review LEVEL 001 and the proposed decision gates with the Tech Lead and Project Owner. The proposed LEVEL 002 scope is read-only dataset schema and provenance validation, then a formal decision on the raw split, CV cutoff policy and feature availability. Carry only the explicitly approved implementation into a subsequent LEVEL.

Suggested first commit message: `chore(setup): initialize repository and engineering standards` with `Refs: LEVEL 001` in the body.

### Pre-commit audit

The audit took place on 2026-12-02 (Lisbon). Stage A examined the ten candidate files, the assignment and cited teaching materials, dependency metadata, the original-file fingerprints and Git state. Stage B corrected issues within LEVEL 001 and reran the relevant checks. Scientific decisions remain subject to the existing review gates.

| ID | Severity | Affected files and evidence | Correction and validation |
| --- | --- | --- | --- |
| ENG-01 | Major | `AGENTS.md` required outer-training cutoffs without qualifying their scope. The data flow in `docs/ARCHITECTURE.md` also placed outer-training labels before validation. | Scope the fixed cutoffs to final refit and held-out evaluation. Compare the revised flow to the separately proposed fold-label policy in `docs/RESEARCH.md`. |
| ENG-02 | Major | `AGENTS.md` listed branch names but omitted the requested reviewed PR flow, validation and owner approval for future merges. | Record the direct-commit exception for initialization, the subsequent PR merge gates, the prohibition on force pushes and progressive adoption of checks and protection. Verify the README link. |
| PRIV-01 | Minor | Git ignored the 15 originals in `references/`. `git check-ignore` probes showed that copies of the two named CSVs outside ignored directories and nested test and lint caches could be staged. | Ignore the exact dataset basenames and caches at any depth. Repeat the path probes and review what Git actually stages. |
| ACAD-01 | Minor | `docs/ACADEMIC_REQUIREMENTS.md` lacked some explicit rules from statement pp. 1–4. | Add the submission requirement and consequences, lecture cutoff, late policy, and defense and copying consequences. Compare with the statement. |
| SCI-01 | Minor | H2 in `docs/RESEARCH.md` interpreted a model comparison as evidence that the model captured particular relationships. | State a directional predictive comparison under the approved validation metric, common partitions and comparable feature and tuning protocols. |
| DOC-01 | Minor | The README could make the study motivation and the environment scope clearer. The initial architecture wording could imply that ignored local inputs arrive with a clone. | Explain the planned analysis, direct and transitive pins and workflow. Identify the private paths as local setup. |
| ENV-01 | Informational | The pinned environment is a Windows x64, CPython 3.12.10 snapshot. Runtime and resolution checks address different parts of reproducibility. | Preserve the pins and document the verified scope. An independent clean installation and other platforms remain outside the audit evidence. |
| GIT-01 | Informational | The existing configured author email is part of Git commit metadata. | Preserve the owner's identity. The email may become publicly visible if the repository is made public. Keep its value out of the documentation and audit report. |

| Gate | Checks and remediation evidence |
| --- | --- |
| 01 Academic compliance | Re-extracted the ten-page statement with `pdftotext -layout -enc UTF-8`. Cross-checked the revised requirements, named lecture references and notebook sections against their originals. Verified the target rules, minimum number and eligibility of classifiers, final evaluation and ZIP deliverables. ACAD-01 closed. |
| 02 Architecture and engineering | Read all ten candidate files, checked ADR-001 and reconciled the workflow in the contract, architecture and research plan. The validation label policy remains open. ENG-01 and ENG-02 closed. |
| 03 Privacy and publication | Recomputed and compared all 15 SHA-256 digests with the initialization fingerprints. Verified 32 ignored paths with `git check-ignore`. Reviewed the staged text and scanned it for credential patterns, personal email addresses, machine-specific paths, dataset records and notebook outputs. PRIV-01 closed. |
| 04 Environment | Verified the `.venv` interpreter, pip and the 111 installed pins. `pip check` passed. A `python3` kernel executed a synthetic cell with the project interpreter. Imports of the scientific libraries and candidate estimators succeeded, and a synthetic plot rendered to memory. The initial kernel check hit a sandbox denial on the default IPython directory. The approved retry used temporary runtime directories and passed. Resolver attempts with `--report -` returned an exception. The retry with `pip install --dry-run --ignore-installed --only-binary=:all: -r requirements.txt` passed without installing packages. |
| 05 Documentation | Verified UTF-8 content and 33 relative links, including heading anchors. Checked the setup instructions, private file placement, proposed components and the README's status against the workspace. DOC-01 closed. |
| 06 Scientific integrity | Reconciled the hypotheses, validation plans and experiment log. Reframed H2 as a directional predictive comparison. The ten staged text files contain no study execution or performance claims. SCI-01 closed. |
| 07 Git and staged content | Verified `git status`, `git branch --show-current`, `git config`, `git remote -v` and `git ls-files`. Explicitly staged the ten approved text files. Inspected their diff and blobs via `git diff --cached --check`, `--stat`, `--name-status` and `git show :<path>`. The initial sandbox write hit the protected index. The permitted retry used a command-scoped trust setting for this repository because the sandbox account created `.git`. |

**Audit verdict — PASS.** All seven pre-commit gates passed. Both Major and all four Minor findings were resolved. The runtime and wheel resolution checks cover Windows x64 with CPython 3.12.10. A separate clean installation was outside this audit. GitHub integration is subject to independent authentication, visibility and history checks after the local commit.

## LEVEL 002 — Dataset Profiling & Experimental Design

- Date: 2026-12-03 (Lisbon)
- Branch: `feature/level-002-dataset`
- Decisions: [ADR-002](docs/adr/002-listing-split-and-target.md) and [ADR-003](docs/adr/003-comparative-validation.md)
- Related model experiments: None

### Scope and academic foundation

The Project Owner and Tech Lead approved progression from LEVEL 001. The feature branch starts at the synchronized `origin/main` commit `9a7dd7c349fc56604c039f378161b476ef776cee`. This level establishes reproducible input loading, partitioning, training labels and structural diagnostics. The assignment pp. 1–3 governs train-only cutoffs, missing ratings and the held-out evaluation. Lecture 4 pp. 20–24, 28–30 and `data_prep.ipynb` cells 15–16 and 24–35 support splitting and fold-local fitting. Lecture 3 pp. 17–27 and `Lecture_3_LogReg_and_Evaluation.ipynb` cells 13–23 and 44–56 support metric interpretation and validation-only decision thresholds.

### Provenance and schema

The professor-supplied `references/lisbon.csv` contains 25,020 records and 90 columns. Its 69,886,974 bytes match the [recorded SHA-256](docs/ACADEMIC_REQUIREMENTS.md#dataset-files). `data/raw/lisbon.csv` is a byte-for-byte local copy. Strict CSV inspection found no malformed widths, missing listing IDs, duplicate listing IDs or exact duplicate records. The observed scrape and calendar-scrape dates span 19–22 September 2026, with a single scrape identifier. The extract contains 9,484 distinct hosts, of which 3,250 have multiple listings covering 18,786 records. The partitions share 1,753 distinct hosts, which is structural evidence of potential dependence across listings.

The CSV carries 15 fields beyond those named in the assignment's data card. The [academic mapping](docs/ACADEMIC_REQUIREMENTS.md#dataset-files) identifies them. The loader preserves nonempty CSV values as nullable strings and interprets empty fields as missing. [The training inventory](docs/training_feature_inventory.csv) documents 90 fields with logical type, missingness, cardinality, category, quality and leakage flags.

### Partition and label evidence

The approved shuffle uses 80% training and 20% test, seed 42, without initial stratification. The initial label is learned after splitting. The returned partitions preserve source row positions and have disjoint listing IDs. Their ordered ID SHA-256 fingerprints were independently reproduced.

| Partition | Rows | SHA-256 |
| --- | ---: | --- |
| Training | 20,016 | `992d5b7033bbdd7b03516e0224cd7e382f4f34bc761f47aae9a86863b1ccf623` |
| Held-out test | 5,004 | `ebc99113852c62fcbc9f87ebf3a2714d92174edc7de2dbcdc89eca96c7bcce3f` |

| Training statistic | Result |
| --- | ---: |
| Rating Q3 | 4.91 |
| Review-count Q2 | 25 |
| Class 0 | 18,190 (90.88%) |
| Class 1 | 1,826 (9.12%) |
| Majority-to-minority ratio | 9.96:1 |
| Missing ratings | 2,268 |
| Zero-review listings | 2,268 |
| Meet the rating criterion | 4,501 |
| Meet the count criterion | 10,119 |
| Meet both criteria | 1,826 |
| Tied at rating cutoff | 279, including 236 positives |
| Tied at count cutoff | 140, including 27 positives |
| Tied at both cutoffs | 0 |
| Positives tied at either cutoff | 263 |

Using strict comparisons for both criteria would exclude those 263 positives. The [notebook](notebooks/airbnb_success.ipynb) presents the class table and bar chart. Training label analysis, including these tie diagnostics, uses the training partition only.

### Training feature quality and planned evaluation

The inventory found 12 entirely missing columns, three columns constant among observed values and three high-cardinality categorical fields using a heuristic of at least 50 distinct observed values. The numeric `bathrooms` field is empty and `bathrooms_text` carries information. `price` uses a currency symbol and is missing for 2,339 training listings. Both host rate fields are entirely missing, so training provides no evidence of the percent representation. The `minimum_nights` and `minimum_minimum_nights` pair and the `maximum_nights` and `maximum_maximum_nights` pair are exactly equal in training. Each flag calls for inspection before any feature decision.

The two target columns are prohibited predictors. Review scores, counts, dates and rate proxies, status, availability and estimated revenue or occupancy require a provenance and prediction-time review. Raw identifiers, URLs and free text present privacy or memorization concerns. The feature boundary remains provisional. The main validation design uses fixed outer-training labels in a planned five-fold stratified comparison. The cutoffs include inner validation outcomes. Fold-local cutoff estimation is a proposed sensitivity check and changes the label definition across folds. Positive-class F1 remains provisional, with the [planned complementary metrics](docs/RESEARCH.md#planned-validation-and-evaluation).

### Implementation and validation

- Added the three data modules, three synthetic test files, the initial study notebook, two decision records and the aggregate feature inventory. Updated the project guide, development contract, architecture, research and academic documentation, experiment index and this history.
- Ran `python -m pytest -q` in `.venv`: **51 passed**, with no test warnings reported. The synthetic held-out mutation regression reruns the split and verifies unchanged training thresholds. Both Ruff lint and format checks passed for all seven code and notebook files after correcting the initial notebook formatting finding. `pip check` reported no broken requirements.
- Executed all six notebook code cells through `nbclient` with temporary runtime directories, once from the repository root and once from `notebooks/`, each with a fresh kernel. Both runs rendered the class chart and displayed the full aggregate inventory. Jupyter reported the Windows Proactor selector fallback and a warning about unencrypted local kernel TCP. Outputs stayed in memory. The notebook file remained unchanged.
- Recomputed split membership and ordered fingerprints, the training quantiles and diagnostic counts. Recreated the training inventory and compared all 90 rows byte for byte with the published CSV. Rechecked the runtime and original Lisbon checksums.

### Pre-commit technical audit

| Quality gate | Evidence |
| --- | --- |
| Academic compliance | Revisited the project statement, data dictionary, Lecture 3, Lecture 4 and their teaching notebooks. Verified the target rule, split order and held-out boundary. |
| Scientific integrity | Reviewed the training-only code paths and the fixed threshold reuse test on synthetic unseen rows. The real held-out partition is used only for structural verification. |
| Software engineering | Reviewed the data loader, column inventory and target components independently. The modules use explicit paths and release checks cover syntactic and data boundary cases. |
| Reproducibility | Verified the assigned dataset and runtime copy, seed, partition disjointness, ordered fingerprints and exact aggregate CSV reproduction in the existing environment. |
| Automated validation | The 51 tests, Ruff lint and formatting and both fresh-kernel runs passed. |
| Documentation | Checked methodology and publication wording against the code, output behavior and assigned scope. Ran a local Markdown link and anchor check. |
| Security and publication | Compared all original reference SHA-256 values with LEVEL 001 and reviewed the intended publication paths. The only CSV in scope contains per-column aggregates and static assessment text. The notebook contains no saved notebook outputs, and original data, references and the environment remain ignored. |

| Finding | Severity | Resolution |
| --- | --- | --- |
| DATA-01 | Major | Integer ID aliases such as leading-zero variants could cross partitions under exact-text equality. Compare canonical integer IDs for duplicate detection while preserving original text for output and fingerprints. Added a synthetic regression and verified the dataset split is unchanged. |
| DATA-02 | Major | Binary floating-point conversion could round a noninteger count before validation. Check whole-count semantics against exact decimal source text. Added regressions for precision and underflow cases and verified the reported target is unchanged. |
| NB-01 | Minor | Corrected a root-detection edge case when the checkout itself is named `notebooks`, and applied Ruff formatting. Both kernel working directory checks passed. |
| DOC-01 | Minor | Reconciled held-out wording and updated the obsolete research heading reference. Verified the documentation links. |
| DESIGN-01 | Informational | The listing split permits host overlap. Fixed labels also allow inner validation outcomes to contribute to the outer cutoffs. The ADRs record these limitations and the proposed fold-local sensitivity check. |
| SUBMISSION-01 | Informational | Confirm that the grading environment can provide the `src/` modules alongside the notebook and has access to the assigned CSV. |

**Audit verdict — PASS WITH NON-BLOCKING FINDINGS.** The seven gates passed. Both Major findings and the two Minor findings were resolved. An explicit staging audit verified the 17 changed paths and all 20 index blobs, `git diff --cached --check`, 59 documentation links and anchors, the empty notebook outputs, and the 90-row aggregate inventory. All 15 originals match the LEVEL 001 fingerprints and both Lisbon copies remain ignored. The informational limitations above remain relevant for review.

Potential LEVEL 003 scope is training-only numerical distribution and outlier diagnostics, plus a reviewed feature boundary based on prediction-time availability. Preserve the outer partitions and cutoffs for the later comparisons.

## LEVEL 003 — Exploratory Data Analysis

- Date: 2026-12-03 (Lisbon)
- Branch: `feature/level-003-eda`
- Scope: Training-only distributions, data quality, provenance and risk assessment
- Related decision: [ADR-003](docs/adr/003-comparative-validation.md)

### Integration and academic scope

Verified PR #1 was open and mergeable at the reviewed SHA `b92e1f225c8d8ac79fe3c4d402f8257aa78926ec`. The 17 changed paths matched the reviewed implementation. Merged as `9a2e767ebb750f6f13f61c6623ec8b0ee6f14637`, preserving the reviewed commit as its second parent. Fast-forwarded local `main` and created the LEVEL 003 branch from that merge.

The assignment p. 2, Lecture 4 pp. 6–9, and `data_prep.ipynb` cells 6–12 support describing distributions and missingness, then inspecting outliers before deciding their treatment. The notebook keeps the original SHA-256, seed 42, 80/20 split, both ordered partition fingerprints and cutoffs of 4.91 and 25. An independent CSV and NumPy check reproduced the 20,016/5,004 split and the ordered training-label SHA-256 `ecced6371f5075fb9185a17656d54aa7ef7d6b39422758b4f13f6c4e5eb1c184` with 1,826 positives. Descriptive quantiles do not enter the label rule. After structural verification, the notebook releases the held-out frame before the EDA cells.

### Observed training evidence

| Area | Finding |
| --- | --- |
| Price | 17,677 observed, 2,339 missing and all observed values match the full dollar-marked export format with two decimal places. Of those, 194 use thousands commas. Zero and negative counts are both zero. Median 140, mean 194.62, sample SD 362.91, Q1 97, Q3 206.20, P99 1,019.63 and maximum 13,610.67 in local currency units. Sample skewness 19.86 indicates a strong right tail. The export symbol establishes no transaction currency. |
| Price coverage | Missing prices account for 2,211/18,190 (12.16%) of class 0 and 128/1,826 (7.01%) of class 1. The share varies from 2.36% on 19 September to 78.95% on 22 September, and from 9.87% for entire homes to 17.64% for private rooms. All 17,669 paired nightly quote amounts match price. Numeric quote amounts supply zero of the missing prices. Raw quote text and date fields can be present without amounts. |
| Numerical distributions | Medians are 4 guests, 1 bedroom, 2 beds, 2 minimum nights, 365 maximum nights, 6 host listings, 8 user tenure years, 7 host tenure years and 275 days of `availability_365`. There are zero parse failures and zero univariate domain flags across the 28 profiled fields. Two fields have no numeric observations. |
| Outliers and cross-field checks | Price has 1,285 observations above the upper Tukey fence of 370 and zero below the lower fence. Minimum nights has 1,361 upper flags and one row has a minimum exceeding its maximum. Maximum nights has no Tukey flags, with substantial spikes at 365 and 1,125 and a maximum of 2,125. The shared-room host listing count has IQR zero and flags all 309 nonzero values. These are diagnostics. Review the conflicting stay rule and the tail provenance before any treatment. |
| Missing fields and constants | Twelve fields are entirely missing, including numeric bathrooms, host response fields, `host_since` and `instant_bookable`. `scrape_id` and `host_verifications` are constant across observed training rows. `source` is constant among the 2,272 observed values. Bedrooms and beds have 41 and 295 missing values respectively. |
| Categories and row-local feasibility | Entire homes contain 1,592/14,931 positive labels (10.66%) and private rooms 229/4,846 (4.73%). Hotel and shared rooms have just two and three positives, so their rates are imprecise. Property type has 82 levels and cleansed neighbourhood 128, with 59 and 85 levels respectively below 50 rows. Bathroom text is parseable on 20,005 rows, with 2,892 explicit shared, 1,631 explicit private and 15,482 unspecified. All amenities cells are JSON arrays of strings, with median 33 entries. Both observed tenure pairs fit a nonnegative year and 0–11 month representation. Their origin and timing still need confirmation. |
| Redundancy and class relationships | Both stay-bound pairs identified in LEVEL 002 remain exact matches. Capacity and bed count have pairwise Spearman rho 0.833 (n=19,721), and supplied and calculated host listing counts have rho 0.959 (n=20,016). Observed median price is 136.50 for class 0 (n=15,979) and 184.67 for class 1 (n=1,698). These associations describe the snapshot. |

Keep the existing rows and preserve raw values. Investigate skew and tails without automatically deleting or clipping values. Consider a logged price view or robust preprocessing only after provenance review and comparative validation. Keep future learned rules inside training folds. Distinguish missingness related to acquisition from a stable predictor. Check bath count and sharing, amenity count and tenure semantics before authorizing engineered features. Treat rare group rates and pairs of strongly associated fields as review evidence.

### Technical review follow-up

- **TR-001.** The assignment card leaves the scale blank. The official Airbnb description, documented in the [academic mapping](docs/ACADEMIC_REQUIREMENTS.md#dataset-files), establishes the 1–5 star domain. Training values span exactly that range. The target module and synthetic tests apply inclusive bounds with exact source-text validation near floating-point boundaries.
- **TR-002.** The approved main study uses five shuffled stratified folds, seed 42, fixed outer-training labels and positive-class F1. Inner validation observations contributed to the fixed cutoffs. The fold-local sensitivity proposal remains separate.
- **TR-003.** Host identifiers are prohibited predictors. The 1,753 hosts shared across partitions limit conclusions about unseen hosts.
- **TR-004.** The [offline layout](docs/ARCHITECTURE.md#academic-packaging) provides the relative notebook, source modules and authorized CSV paths. A fresh-kernel run succeeded in an isolated copy without Git metadata or original academic references.

The [feature provenance assessment](docs/feature_provenance.csv) records a preliminary decision, rationale and confidence for all 90 columns. It distinguishes direct target inputs, historical proxies, privacy identifiers, and availability uncertainty. Capacity, room and property characteristics and suitable neighbourhood categories are candidates. Price, bathroom text, amenities, host tenure and calendar fields require further review.

### Artifacts, validation and audit

Added `src/eda.py`, `src/eda_relationships.py` and synthetic tests. Extended the notebook and target validation and added the aggregate-only feature provenance table. The notebook is kept with empty outputs and is configured to create review tables and four figures under the ignored `results/level-003/` directory. Independent CSV, NumPy and Matplotlib calculations reproduced the findings above and generated a 28-row numerical summary, a 180-row missingness table, room-type class rates and four standalone figures under `results/level-003/independent/`.

Ruff lint and formatting passed. `pip check` reported no broken requirements. Static review verified training-only EDA, the verified partition and label guards, output-free notebook cells, the 90-entry catalog and the absence of private row data in candidate outputs. The notebook at the approved merge was revised to remove inherited full-snapshot duplicate-record and host frequency calculations from its EDA entry point. Pre-split checks now use the checksum, shape and listing ID integrity.

**ENV-001 — Major, resolved.** Before the restart, Windows Code Integrity blocked the pinned pandas 3.1.2 native `_ujson` extension even outside the sandbox. The installed binary matched its package record. Pytest stopped with five collection errors and fresh kernels stopped at the same import. After the Project Owner resolved the environment blockers, validation resumed with the existing `.venv` and the same dependency pins.

**ENV-002 — Minor, resolved.** The ignored working CSV retained a protected access list from its original temporary staging directory. Restored parent access inheritance on the copy, preserving its exact SHA-256 and the original file.

### Validation after restart

- Confirmed Python 3.12.10 and successful imports of pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2 and Seaborn 0.13.2. `pip check` found no broken requirements. The validation left dependency pins and Windows security settings untouched.
- Ran the full Pytest suite with a fresh writable `--basetemp` and `-p no:cacheprovider`. **86 passed in 4.58 s** with no warnings. Ruff lint and format checks passed for all 11 paths with cache disabled.
- Ran all 10 code cells from fresh kernels at the repository root, `notebooks/` and the isolated submission layout. All three runs produced byte-identical copies of the 10 CSV tables and four figures. Jupyter reported its Windows Proactor selector fallback and local TCP notices. The versioned notebook retained empty outputs.
- Verified the 15 original reference hashes, both Lisbon CSV copies, the frozen partition fingerprints, the ordered training-label hash, cutoffs of 4.91 and 25 and class counts of 18,190 and 1,826.
- Compared the notebook CSVs with the independent CSV and NumPy evidence. All 644 numerical summary cells, 540 missingness cells and 12 room-type cells agreed within six-decimal CSV precision. The 25 IQR annotation differences were checked and reflect expanded diagnostic wording. Spot checks confirmed the price, missingness, quote, bathroom, amenities, stay-rule and correlation findings.

**Audit verdict — PASS.** The staged release audit verified all 15 changes, the 25 text blobs in the Git index, 69 documentation links, the output-free notebook and the 90 provenance entries. The backup retained its SHA-256 and all 22 entries passed archive validation. The backup, raw inputs, academic originals and generated figures and tables remain ignored.

Potential LEVEL 004 scope is to agree the predictor eligibility rules and design fold-local preprocessing for missing data, categorical encoding and heavy-tailed eligible variables after LEVEL 003 is validated and reviewed.

## LEVEL 004 — Feature Engineering & Leakage Prevention

- Date: 2026-12-03 (Lisbon)
- Branch: `feature/level-004-005-preprocessing`
- Related decision: [ADR-004](docs/adr/004-predictor-eligibility.md)

### Integration and implementation

Verified PR #2 was open and mergeable at `3ddc900a76624ae75945f684fdbdaff72654b4da` with a clean worktree. Merged as `dac520e6c417b61bbfd6fd86ba43c719bb222fab`, preserving the reviewed commit as its second parent. Fast-forwarded local `main` and created the shared development branch from the verified merge.

The notebook now calls `fit_target_thresholds(train_df)` after splitting. The expected values 4.91 and 25 are regression assertions. Label assignment uses the estimated values, and the original dataset, partition and ordered training-label fingerprints are checked before EDA. The checks preserve 20,016 training rows, 5,004 held-out rows and training class counts of 18,190 and 1,826.

Implemented explicit, immutable allowlists and row-local feature engineering in `src/features.py`. Shared parsers preserve the EDA behavior and are used for bathrooms, amenities and price. Valid zero bedroom and bed counts stay zero. Invalid numeric and unsupported text inputs become missing. A row whose minimum stay exceeds its maximum has both stay values marked missing in the model representation. Original rows and legitimate highs are preserved. No fitting or target input is needed by feature engineering. The [approved policy](docs/adr/004-predictor-eligibility.md) separates leakage, historical outcomes, privacy and conservative provenance exclusions.

### Verified outer-training diagnostics

| Configuration | Raw inputs | Engineered outputs | Numerical | Categorical |
| --- | ---: | ---: | ---: | ---: |
| FS-001 · Structural | 8 | 8 | 5 | 3 |
| FS-002 · Main study | 10 | 11 | 7 | 4 |
| FS-003 · Price extension | 11 | 12 | 8 | 4 |

All three matrices preserve 20,016 rows and their order. The broad geography contains 16 observed groups. There are 41 missing bedrooms, 295 missing bed counts and 43 missing values in each stay field after flagging one conflicting pair. The bathroom count and sharing fields each have 11 missing values. Sharing is unspecified in 15,482 rows, explicit shared in 2,892 and explicit private in 1,631. Amenities counts are present for all rows. `log_price` has 2,339 missing values and retains the separation between the main study and the price extension. The notebook writes the feature inventory and quality counts under `results/level-004/`.

### Validation and audit

- **102 Pytest cases passed**, including 16 feature tests for exact allowlists, preservation of inputs, domain rules, parser behavior and invariance to changes in the excluded target and proxy columns. Ruff lint and formatting and `pip check` passed.
- A fresh kernel ran all 11 code cells from the repository root. The 14 LEVEL 003 files matched their previous bytes, including all EDA figures, and the two new tables were generated. Jupyter reported the Windows Proactor selector fallback and a local TCP notice.
- Verified the dataset, split and training-label invariants and reviewed the predictor boundary against the assignment, provenance inventory and ADR. The notebook retains empty outputs. Generated artifacts, raw inputs, academic originals and local backups stay outside Git.

**LEVEL 004 validation verdict — PASS.** The next level adds fold-safe preparation while preserving these feature inputs and rules.

## LEVEL 005 — Preprocessing Pipelines

- Date: 2026-12-03 (Lisbon)
- Branch: `feature/level-004-005-preprocessing`
- Feature commit: `17c5e0735a4fa958caf836a6defdadb2cfa205d9`
- Related decisions: [ADR-003](docs/adr/003-comparative-validation.md) and [ADR-005](docs/adr/005-fold-safe-preprocessing.md)

### Fold design and leakage boundary

Added five reusable `StratifiedKFold` splits with shuffling and seed 42. Every outer-training observation occurs once in validation, validation subsets are disjoint, and both classes occur in all training and validation subsets. Identical inputs produce identical fold positions. The outer-training fingerprints and label checksum still match. Inner validation observations contributed to the fixed outer-training label thresholds, and outer-training EDA informed the allowed predictors. Internal CV therefore provides development evidence. The fold-local label sensitivity analysis remains proposed.

| Fold | Train | Validation | Train class 0 / 1 | Validation class 0 / 1 | Ordered train / validation SHA-256 prefixes |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 16,012 | 4,004 | 14,552 / 1,460 | 3,638 / 366 | `4fc516589019` / `d8c63656d10b` |
| 2 | 16,013 | 4,003 | 14,552 / 1,461 | 3,638 / 365 | `d02a05df8e7c` / `4effd084abd2` |
| 3 | 16,013 | 4,003 | 14,552 / 1,461 | 3,638 / 365 | `d5628b1fbbff` / `9056eefa5aa1` |
| 4 | 16,013 | 4,003 | 14,552 / 1,461 | 3,638 / 365 | `9982a20c440c` / `510039c88c8d` |
| 5 | 16,013 | 4,003 | 14,552 / 1,461 | 3,638 / 365 | `d57450b7869b` / `6156d5ff0c43` |

### Pipeline and engineering measurements

The cloneable raw-input pipeline contains the deterministic allowlist transformer and a `ColumnTransformer`. Numeric columns use fold-training medians and a stable zero fallback for an entirely missing numeric field. The initial Logistic Regression, KNN and Nearest Centroid variants scale numeric values after imputation. The Decision Tree starts without scaling. Categorical columns use the dedicated missing token and learn nominal one-hot vocabularies and pooling from fold-training counts. Levels observed fewer than 20 times can be pooled. Unknown levels use a fitted infrequent bucket or yield all-zero indicators for that field when a bucket is absent. The fold 1 demonstration fits each fresh pipeline only on 16,012 rows, then transforms the corresponding 4,004 validation rows.

| Configuration | Raw → engineered → output columns | Dense training bytes | Dense validation bytes |
| --- | --- | ---: | ---: |
| FS-001 | 8 → 8 → 55 | 7,045,280 | 1,761,760 |
| FS-002 | 10 → 11 → 61 | 7,813,856 | 1,953,952 |
| FS-003 | 11 → 12 → 62 | 7,941,952 | 1,985,984 |

The scaled and unscaled variants have the same widths, with unique feature names and finite values. The largest first-fold training matrix is about 7.57 MiB. This makes a shared dense representation practical for the four planned classifiers. In fold 1, the encoder observes 81 property types and pools 50 of them, and groups three of the 16 observed broad neighbourhood levels. The bathroom sharing missing token occurs 10 times in fold training, so it is pooled. The notebook saves field-level missingness, imputation and scaling diagnostics, category counts, fold fingerprints and matrix measurements under `results/level-005/`.

Assignment p. 2, Lecture 4 pp. 23–24 and 27–30, and `data_prep.ipynb` cells 17–21 and 27–29 support fitting and using the pipeline at the fold boundary. The [preprocessing decision](docs/adr/005-fold-safe-preprocessing.md) records the distance scaling, Logistic Regression and decision tree references. These checks cover engineering preparation before later predictive experiments.

### Validation and audit

- **126 Pytest cases passed in 5.55 s** with a fresh writable temporary directory and cache disabled. The 24 additional cases verify fold coverage and separation, cloning and independent fit state, immutable inputs, feature allowlists, all-missing fallback, training-only imputer and scaler state, validation vocabulary isolation and rare and unseen category behavior. An audit identified a synthetic collision between a literal category and scikit-learn's infrequent-bucket name. Reversible escaping keeps the names distinct, with a regression test covering that case.
- Ruff lint and formatting passed for all 18 paths with cache disabled. `pip check` found no broken requirements in the existing Python 3.12.10 environment. Dependency pins and Windows security settings were preserved.
- All 13 code cells completed from fresh kernels in the repository root, `notebooks/` and an isolated academic submission layout. All 20 generated artifacts were byte-identical across layouts. The 14 LEVEL 003 files and both LEVEL 004 tables also match their earlier bytes. Jupyter reported the Windows Proactor selector fallback and a local TCP notice. The source notebook retains empty outputs.
- Independently checked fold sizes and class counts, all six matrix widths and byte counts, 40 numeric and 11 categorical diagnostic records and finite outputs. The largest absolute mean among scaled numeric columns was `1.74e-16`. The recorded standard deviations matched zero for constant fields and one for the other fields at output precision.
- The notebook estimates the target only on outer training and fits preprocessing only on inner fold training. The held-out frame is released before exploratory and feature sections. The audit checks the original reference hashes, runtime CSV, preserved backup and exact changed files. Generated tables and figures, raw inputs, academic originals and backups stay outside Git.

**LEVEL 005 validation verdict — PASS.** Host overlap, outer-training-informed eligibility and the fixed-label dependency remain limitations for interpreting later internal CV. The proposed next steps are a controlled dummy and Logistic Regression comparison under the frozen protocol in LEVEL 006, followed by KNN, Nearest Centroid and Decision Tree comparisons in LEVEL 007. Final held-out evaluation is reserved for frozen choices.

## LEVEL 006 — Baseline & Classification Models

- Date: 2026-12-04 (Lisbon)
- Branch: `feature/level-006-007-modeling`
- Status: Implemented and validated
- Integrated base: PR #3 merge `13310e295b2f4a8db386a44b5bb31137c71d1b71`, preserving `17c5e0735a4fa958caf836a6defdadb2cfa205d9` and `8b6f82a074652ebc73d59b52f8a15529125cc51b`
- Related decision: [ADR-006](docs/adr/006-classifier-baselines.md)
- Experiments: [EXP-001 through EXP-005](docs/EXPERIMENTS.md#initial-classifiers)

### Implementation and evidence

`src/models.py` combines the approved FS-002 preprocessing pipeline with fresh Dummy, Logistic Regression, KNN, Nearest Centroid or Decision Tree estimators. Entry inputs use the approved raw allowlist. `src/evaluation.py` validates positional folds, clones the entire pipeline for each fold and reports positive-class metrics, score availability, warnings, timings and pooled confusions. `src/model_reporting.py` and the notebook export only aggregate fold and model evidence. The class 1 F1 objective and train-fitted preparation follow ADR-003 and ADR-005. A single validation split would require fewer fits and give less stable comparisons for a 9.12% positive class. The [academic mapping](docs/ACADEMIC_REQUIREMENTS.md) records the guidance from the statement, lectures and teaching notebooks.

On the frozen five folds, the dummy reached 90.88% accuracy and zero positive recall and F1. Mean positive F1 was 0.0231 for Logistic Regression, 0.1384 for KNN, 0.2718 for Nearest Centroid and 0.2242 for Decision Tree. Logistic Regression's strongest mean ranking scores, AP 0.2346 and ROC-AUC 0.7478, accompany low default recall of 0.0120. Nearest Centroid found 1,231 positives and generated 5,999 false positives. Fold variation is descriptive. All cutoffs and eligibility decisions used outer training, which also supplies the inner validation rows.

### Validation and audit

- **154 Pytest cases passed in 7.85 s**, including 28 new synthetic cases for model construction and scaling, cloning, input allowlists, deterministic folds, validation isolation, score orientation and availability, known metrics and complete OOF coverage. Ruff lint and format checks passed for all 23 paths. `pip check` found no broken requirements.
- A fresh repository-root kernel executed all 14 code cells in 46.49 s. Twenty-five full pipeline fits and predictions covered all 20,016 training rows once per model. The notebook verifies the input SHA-256, both outer partition fingerprints, the training cutoffs and label fingerprint. All 20 previously generated artifacts matched their recorded SHA-256 values, including the complete fold fingerprint table. The notebook retains empty outputs.
- No model-fit or prediction warnings were recorded. Jupyter reported the previously observed Windows selector fallback and local TCP notice. An independent implementation review checked the predictor boundary, clone scope, metric conventions and held-out isolation. The recorded baseline run generated no held-out labels, predictions or metrics.
- The staged audit verifies the originals, the identical runtime CSV, the existing local backup and the privacy boundary around generated results.

**LEVEL 006 validation verdict — PASS.** The next approved comparison evaluates the fixed hyperparameter grids and scientific hypotheses on the same development folds.

## LEVEL 007 — Hyperparameter Optimization & Scientific Comparisons

- Date: 2026-12-04 (Lisbon)
- Branch: `feature/level-006-007-modeling`
- Baseline commit: `339b16622f0646ca95385b32d73987fe12c3378e`
- Status: Implemented and validated
- Related decisions: [ADR-003](docs/adr/003-comparative-validation.md) and [ADR-007](docs/adr/007-controlled-model-selection.md)
- Experiments: [EXP-006 through EXP-015](docs/EXPERIMENTS.md#hyperparameter-selection)

### Protocol and implementation

`src/experiments.py` registers the approved compact grids, ranks the family winners and runs controlled scaling, weighting, feature and cutoff comparisons. Each candidate uses a fresh full pipeline in the applicable fold. Repeated configurations reuse the result for an identical set of inputs, labels, folds and parameters. The 45 grid points and the eligible initial tree give 46 configurations and 230 candidate-fold records. Rather than expand model, threshold and feature selections simultaneously, the registered search fixes FS-002 and the standard classifier rules. The two explanation fits use inner fold 1. `src/experiment_reporting.py` and the notebook export only aggregate metrics, parameters and figures. The source mapping identifies assignment requirements and additional study choices. [Academic references](docs/ACADEMIC_REQUIREMENTS.md#classifier-and-evaluation-implementation)

### Results and limitations

The selected tree with depth 8, minimum leaf 5 and balanced class weights ranked first in mean F1 (0.288714), followed by Logistic Regression (0.287984), Nearest Centroid (0.272295) and KNN (0.173565). The tree led Logistic Regression on three of five folds, with a mean margin of 0.000730. All four improved on the majority dummy. The experiment index preserves the full frozen settings and discusses the mixed scaling evidence, recall–precision trade-offs and improvement for FS-002 over FS-001 with the fixed tree. FS-003 with exploratory price scored 0.285382 in that comparison.

Cutoff sensitivity kept Q3 at 4.91 in all folds and raised review Q2 from 25 to 26 in fold 5. This changed 20 training and seven validation labels there and reduced the tree's mean F1 to 0.287425. The dummy remained at F1 zero. The primary definition and frozen choices follow the fixed outer-training thresholds. The variable label definition, reuse of fixed-label stratification and tuning on these same folds limit these development comparisons. Fold standard deviations describe split variation. The models estimate the observed review-based outcome on this Lisbon snapshot.

### Validation and audit

- **158 Pytest cases passed in 12.15 s** with a fresh writable Pytest directory and cache provider disabled. The four added tests cover exact grid sizes, deterministic tie-breaking, fold-local thresholds and complete study orchestration. Ruff lint and format checks passed for all 26 paths with cache disabled. `pip check` found no broken requirements in the existing Python 3.12.10 environment.
- Fresh kernels executed all 15 code cells in the repository root (512.07 s), the isolated academic submission root (517.21 s) and the `notebooks/` working directory in a separate submission copy (483.94 s). The copies contained the same notebook, source, requirements and assigned CSV without Git metadata or academic originals. All three runs reproduced the 20 previous output hashes and 26 new artifacts. The five figures and frozen settings matched by SHA-256. CSV metrics matched with absolute and relative tolerances of `1e-10`, excluding measured timings. The notebook retains empty outputs.
- The root run recorded 434.79 s of principal search wall time and 210 new candidate-fold fits. All three layouts reported zero fit and prediction warnings across the principal fold records and controlled comparisons. Windows Jupyter reported the previously observed transport and selector notices.
- Independently recomputed the 230 positive F1 scores, the 46 pooled confusion matrices, the four selected configurations by declared rank and the five fold-local cutoff pairs. All four taught classifiers have results. The only candidate without suitable ranking scores is Manhattan Nearest Centroid. The dummy has constant scores.
- Verified the 15 original reference hashes, runtime CSV, both outer partition fingerprints, 20,016 training and 5,004 held-out rows, training Q3/Q2 4.91/25, class counts 18,190/1,826, training label hash and complete five-fold fingerprints. The audited notebook releases the held-out frame before target construction, exploration and modeling. The verified local backup retains its original hash and 22 readable entries.
- Independent technical and scientific reviews found no unresolved critical or major findings. The staged audit covers the exact changed files, links and sensitive content. All project sources and experiment documentation are text. Raw data, academic originals, backups, generated files, environment and credential paths are ignored.

**LEVEL 007 validation verdict — PASS.** Freeze the four principal FS-002 configurations and retain their standard decision rules for LEVEL 008. [Frozen choices and evaluation evidence](docs/EXPERIMENTS.md#hyperparameter-selection)

## LEVEL 008 — Final Held-out Evaluation

- Date: 2026-12-05 (Lisbon)
- Status: Implemented and validated
- Branch: `feature/level-008-009-final-release`
- Base: PR #4 merge `429132b1c2bad91767a2270191ef771819c89547`, preserving LEVEL 006 and LEVEL 007 commits
- Related decision: [ADR-008](docs/adr/008-frozen-held-out-evaluation.md)
- Experiments: [EXP-016 through EXP-020](docs/EXPERIMENTS.md#frozen-held-out-evaluation)

### Freeze, tests and execution

Froze [the versioned manifest](configs/final_evaluation.json) before generating any test outcomes. SHA-256 `dba1d07ed45a9c2faf18791612b5c254878d1e7a458d8aecde4f80780542c3be` anchors the reviewed source, full classifier parameters, approved data, labels and fold identities. The development replay must match the manifest before opening a fresh final session. The final evaluator recovers the exact original outer partition, derives train-only cutoffs 4.91 and 25, fits five fresh FS-002 pipelines on outer training and interprets two of those fits. It assigns held-out labels once using the same cutoffs. The standard prediction rules, parameters, feature eligibility and development selection remain frozen.

- **171 Pytest cases passed in 10.10 s**, with no warnings in the final preflight. Synthetic checks cover manifest drift, instrumented fit scope, score orientation and availability, known confusion metrics, and keeping the preselection fixed under a different observed ranking. Ruff lint and format passed on 32 paths and `pip check` found no broken requirements.
- The autonomous academic layout executed **36 code cells** in a fresh kernel with training-only mode active in 464.27 s. It reproduced the frozen selections, the 20 earlier fingerprints and 26 development artifacts at the established numerical tolerance of `1e-10`, excluding timings. The audited and regenerated standalone notebook matched byte for byte.
- All 15 academic originals, the exact runtime CSV and the 22-entry local backup retain their recorded fingerprints. Verified outer partition sizes and disjointness, both partition fingerprints, 18,190/1,826 training class counts, ordered label digest, and all ten inner fold fingerprints before opening test outcomes.
- The official notebook ran **36 code cells in 440.53 s** in a new kernel on the same standalone layout. One final evaluation call produced all five results and a completed execution receipt. The evaluator took 14.200 s. The fitted pipelines and listing-level predictions and scores were not written to disk. The source notebook retains empty outputs and the private copy retains the official aggregate outputs.

### Results and limitations

The 5,004 test rows contain 4,553 negatives and 451 positives (9.0128%). All five confusion matrices independently reconcile with these denominators. F1 was 0.000000 for the dummy, 0.286871 for the preselected tree, 0.270035 for Logistic Regression, 0.246141 for Nearest Centroid and 0.191063 for KNN. The observed highest test F1 was 0.286871 for Decision Tree. The experiment log gives absolute development-to-test differences, precision, recall and confusion counts. No test results were used to optimize any decision.

The positive F1 and precision indicate limited performance on a review-derived label. The cross-sectional extract, shared hosts and the reuse of validation folds for tuning qualify the interpretation. The staged audit verifies the published code, aggregate evidence in text documentation and the exclusion of raw data, private artifacts and credentials.

**LEVEL 008 validation verdict — PASS.** The preserved official evidence is the source for the private article and academic package.

## LEVEL 009 — Scientific Report & Academic Release

- Date: 2026-12-05 (Lisbon)
- Status: Implemented and validated in the documented environment
- Branch: `feature/level-008-009-final-release`
- Evaluation commit: `b767af489137093b7c23f0203d4b0f351f4ae099`
- Related decision: [ADR-009](docs/adr/009-standalone-academic-release.md)
- Evidence: [EXP-001 through EXP-020](docs/EXPERIMENTS.md)

### Academic deliverables

Rechecked all ten pages of the original statement. Pages 1–3 specify the data and evaluation design, four- to six-page article and executable notebook packaged for Moodle by 5 December 2026 at 23:59 Lisbon time. Page 4 permits AI assistance with student responsibility and advises against sharing work.

The private Portuguese article uses six pages and the six mandatory sections. It includes the owner-supplied author details, assignment and course references, and a disclosure of AI assistance. The final metrics, confusion evidence and figures use the preserved official aggregate files. The standalone notebook includes 19 embedded files, relative data paths and the 36 executed code cells with verified results. This structure provides the required modules within the two-file academic package.

The local archive `results/level-009/airbnb_success_submission.zip` contains exactly `airbnb_success.ipynb` and `airbnb_success.pdf`. Its SHA-256 is `e01347be285bf8964034d8234a388e902ce15c30b14a733e65751b748789f566`. The separate local `defense_guide.md` provides 15 questions and answers and four exercises using synthetic inputs. The professor-assigned CSV is placed separately at `data/raw/lisbon.csv` because permission to include it in the archive and the grading-machine details remain unverified.

### Validation and publication scope

- Opened every final PDF page as a rendered image and checked captions, figures, tables and references for readability and clipping. Verified six A4 pages and extracted selectable Portuguese text, including all six required sections. Checked the test figures and tables against the frozen evaluation outputs.
- Validated notebook structure and source equivalence to the preflight layout. All 36 code cells have official execution counts and no errors. The test evidence was preserved byte for byte and packaging did not invoke the evaluator. Verified relative paths and 19 embedded files.
- Inspected both ZIP entries and verified their bytes against the local originals. The archive passed CRC verification. The existing controls exclude the article, executed notebook, ZIP, author details, defense guide, raw data, references and backup from Git.
- Final validation passed **171 Pytest cases in 8.36 s**, Ruff lint and formatting for 32 paths and `pip check`. The audit checked the exact publication scope and found no unresolved critical or major findings.

**LEVEL 009 validation verdict — PASS in the documented environment.** The Moodle upload remains a student action. The assignment's sharing guidance poses an academic-integrity risk for the public repository. Private visibility is recommended before the submission period ends. The owner's visibility decision remains in place.
