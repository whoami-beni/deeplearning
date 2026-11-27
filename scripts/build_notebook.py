"""A százalékjeles cellahatárokkal jelölt oktatási forrás átalakítása Jupyter-notebookká."""
import ast
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = (root / "04_training_and_evaluation.py").read_text(encoding="utf-8")
parts = re.split(r"(?m)^# %%([^\n]*)\n", source)
cells = []
for i in range(1, len(parts), 2):
    markdown = "[markdown]" in parts[i]
    body = parts[i + 1].strip("\n") + "\n"
    if markdown:
        body = "\n".join(line[2:] if line.startswith("# ") else
                         line[1:] if line.startswith("#") else line
                         for line in body.splitlines()) + "\n"
    else:
        ast.parse(body)
    cell = {"cell_type": "markdown" if markdown else "code", "metadata": {},
            "source": body.splitlines(keepends=True)}
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)
notebook = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "GTX 1050 - TensorFlow 2.10 GPU",
                   "language": "python", "name": "deeplearning-gtx1050"},
    "language_info": {"name": "python", "version": "3.9.5"}},
    "nbformat": 4, "nbformat_minor": 4}
path = root / "04_training_and_evaluation.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Created {path.name}: {len(cells)} cells; all code cells parse.")
