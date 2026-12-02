# ADR-001 — Preserve the local academic inputs in place

- Date: 2026-12-02
- Status: Accepted for LEVEL 001
- Related history: [LEVEL 001](../../LEVEL.md#level-001--project-initialization--engineering-standards)

## Context

The workspace already contains the complete 15-file academic bundle under `references/` and an existing virtual environment. The project requires private handling and preservation of original inputs. The raw Lisbon file is approximately 70 MB.

## Decision

Retain the flat original reference layout and filenames. Exclude `references/`, `.venv/` and `data/` from tracking. Describe the approved sources and placement in the README. Reserve `data/raw/lisbon.csv` for a local working copy when dataset loading is implemented. Introduce project-owned modules and directories when their use is approved and concrete.

## Alternatives considered

Grouping the bundle into lecture, notebook and dataset subdirectories would make file types visible in the tree. It would also require local relocations and could disrupt the sibling path used by the Titanic teaching notebook. Copying the Lisbon file immediately would establish the proposed runtime path ahead of loading and use additional local storage. Keeping the originals in place preserves paths and gives LEVEL 001 a single source for the raw file.

## Justification and consequences

Original names and locations support faithful reference citations and byte-for-byte verification. Fresh checkouts require authorized materials to recreate the analysis inputs locally. The planned runtime path separates study code from teaching files. Confirm the final grading environment's input-location conventions before packaging.
