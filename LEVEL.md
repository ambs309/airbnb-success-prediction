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
