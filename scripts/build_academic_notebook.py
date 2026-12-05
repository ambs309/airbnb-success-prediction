"""Embed the study source and frozen manifest in the academic notebook."""

import argparse
from pathlib import Path

import nbformat

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = '''from pathlib import Path


def write_study_file(filename, content):
    """Materialize one embedded project file beside this notebook."""
    path = Path(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Embedded files must use relative paths.")
    payload = (content.rstrip("\\n") + "\\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Existing file differs from the embedded source: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


get_ipython().register_magic_function(write_study_file, "cell", "study_file")
'''

SETUP = """## Run the standalone notebook

Extract the submission into a writable folder and use that folder as the kernel's working
directory. Provide the professor-assigned Lisbon CSV at `data/raw/lisbon.csv`. The
study verifies the original checksum before loading. Run the study in Python 3.12.10
with the dependencies pinned in the embedded `requirements.txt` cell. To prepare
a new environment, obtain the pinned packages for your platform and install them
from that requirements file before running the complete analysis. No external
services are used during the analysis.

The source cells below generate the project's modules and frozen manifest locally.
Read them to inspect the implementation. The rest of the notebook reads the
assigned CSV and writes aggregate evidence under `results/`. A fresh extraction
provides a clean folder for a reproducibility run with the frozen choices.
"""


def build_notebook(root: Path, output: Path) -> None:
    notebook = nbformat.read(root / "notebooks" / "airbnb_success.ipynb", as_version=4)
    embedded_paths = (
        Path("requirements.txt"),
        Path("configs/final_evaluation.json"),
        *(path.relative_to(root) for path in sorted((root / "src").glob("*.py"))),
    )
    cells = [
        nbformat.v4.new_markdown_cell(SETUP, id="academic-setup"),
        nbformat.v4.new_code_cell(BOOTSTRAP, id="embedded-file-writer"),
    ]
    for path in embedded_paths:
        source = (root / path).read_text(encoding="utf-8")
        cells.append(
            nbformat.v4.new_code_cell(
                f"%%study_file {path.as_posix()}\n{source}",
                id=f"embedded-{path.parent.name or 'root'}-{path.stem.replace('_', '-')}",
            )
        )
    notebook.cells[1:2] = cells
    nbformat.validate(notebook)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as destination:
        nbformat.write(notebook, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Local output .ipynb path")
    args = parser.parse_args()
    build_notebook(PROJECT_ROOT, args.output)
