# Airbnb Listing Success Prediction

**A Comparative Machine Learning Study**

This applied machine learning study will compare supervised classifiers on Lisbon Airbnb listings. It asks how much recommendation information can be recovered from listing characteristics when the review values that define the label are withheld from the predictors. The project is part of the 2026/2027 coursework at Universidade Lusófona, supervised by Bruno Saraiva. The submission deadline is 5 December 2026 at 23:59 Lisbon time.

## Research question

To what extent can Airbnb listing characteristics predict listing success in Lisbon, and how do supervised classifiers compare under a reproducible evaluation that controls data leakage?

The study will compare at least three eligible classification algorithms, assess performance against an experimental baseline if approved, and document how data preparation and model choices affect the comparison. The recommendation rule requires both a rating at or above the 75th percentile and a review count at or above the median. Both cutoffs come from training data and are applied unchanged to the held-out test data. A listing with a missing rating receives label `0`. The evaluation uses a single held-out test phase after selection. See [the research plan](docs/RESEARCH.md) and [the academic requirements](docs/ACADEMIC_REQUIREMENTS.md).

## Project status

LEVEL 001 establishes the local repository, reference inventory and engineering standards. The split design, cross-validation label protocol and primary metric are pending review. Model comparisons and results are pending.

## Local setup

Use Python 3.12. The dependency pins were resolved for CPython 3.12.10 on Windows x64. If this checkout already has its `.venv`, use that interpreter. For a fresh checkout, create an environment once with `py -3.12 -m venv .venv`. From the repository root in PowerShell, run the following.

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The eight direct dependencies support the notebook, data processing, plotting, classification and development checks. `requirements.txt` lists these separately from the 103 transitive pins needed for the Windows x64 environment. The installed environment and a Jupyter kernel smoke test were validated. See [the audit record](LEVEL.md#pre-commit-audit) for the scope of the checks. The study notebook will use this environment as its kernel when it is implemented.

Authorized collaborators can obtain the assigned Lisbon CSV from the professor and the course materials via the authorized course channels. Restore the original filenames directly under `references/` using [the inventory](docs/ACADEMIC_REQUIREMENTS.md#reviewed-source-inventory). Lisbon data and Titanic teaching data serve different purposes. For later implementation, `data/raw/lisbon.csv` is the proposed local runtime path. When it is needed, place a byte-for-byte copy of the assigned CSV there. Git excludes both directories. Keep the work private and obtain appropriate authorization before distributing data, teaching material or coursework.

## Repository guide

| Path | Purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Permanent development and review contract |
| [`LEVEL.md`](LEVEL.md) | Chronological record of engineering and research changes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Current layout, proposed data flow and component boundaries |
| [`docs/ACADEMIC_REQUIREMENTS.md`](docs/ACADEMIC_REQUIREMENTS.md) | Assignment requirements and reference traceability |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Research hypotheses, design questions and limitations |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Experiment index and evidence requirements |
| [`docs/adr/`](docs/adr/) | Architecture and methodology decision records |
| [`requirements.txt`](requirements.txt) | Python dependency configuration |
| `references/` | Private local originals |

The recommendation label describes outcomes in the supplied dataset. Claims about future performance, causality or generalization to other cities would require additional evidence. The reproducibility goal is an executable notebook with recorded seeds, data provenance and an auditable validation protocol. The final academic package pairs that notebook with a four- to six-page PDF report in a ZIP submitted through the course Moodle.

After initialization, changes go through short-lived branches and reviewed pull requests. The [development contract](AGENTS.md#git-and-privacy) defines the approval and merge rules.
