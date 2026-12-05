# ADR-009 — Package a standalone notebook and private scientific article

- Date: 2026-12-05
- Status: Implemented and validated
- Related level: [LEVEL 009](../../LEVEL.md#level-009--scientific-report--academic-release)
- Related decision: [ADR-008](008-frozen-held-out-evaluation.md)

## Context and decision

The original statement specifies a reproducible notebook and four- to six-page article PDF in a ZIP. The professor supplies the assigned CSV. Build a local standalone notebook with readable cells that reconstruct the exact study modules, pinned requirements and frozen manifest using relative paths. Reuse the repository notebook's analysis cells. Export the executed copy from the one official session and use its preserved aggregate evidence for the article.

The local ZIP contains two files, the standalone executed notebook and the six-page article. Place the assigned CSV separately at `data/raw/lisbon.csv` in the extracted folder. The notebook verifies its checksum. Keep the report, executed notebook, student details, archive, defense guide and aggregate output files local. The grading environment and permission to include the assigned CSV remain unverified.

## Alternatives and consequences

Shipping loose source modules would preserve the familiar project layout. The professor's statement lists the notebook and PDF and leaves auxiliary files unspecified. Embedded source avoids that packaging dependency and makes the exact code visible in the notebook. The trade-off is a longer notebook and the need for a writable extraction folder. The bootstrap checks any existing generated files for exact agreement before continuing.

Use the [builder](../../scripts/build_academic_notebook.py) to regenerate the unexecuted notebook deterministically. Validate the generated layout with training-only mode and compare the preserved evidence. Verify the article's six pages, selectable text and numerical agreement and verify that the archive contains exactly the two reviewed files. This packaging validation uses the recorded outputs from the official held-out evaluation.

## Academic basis

Statement p. 3 defines the submission formats and deadline. P. 4 permits AI assistance with full student responsibility and advises against sharing code or reports. The private article discloses the assistance. The earlier visibility decision keeps the repository public. Private visibility is recommended before the submission period ends to reduce the academic-integrity risk. [Academic mapping](../ACADEMIC_REQUIREMENTS.md)
