"""Notebookcellák végrehajtása a kiválasztott Python-környezetben, táblázatok és PNG-ábrák rögzítésével.

Külön Jupyter-kiszolgáló nem szükséges; a helyi GPU-környezet Pythonja használható."""
import base64
import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib.pyplot as plt
import IPython.display

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "04_training_and_evaluation.ipynb"
if not path.is_absolute():
    path = root / path
notebook = json.loads(path.read_text(encoding="utf-8"))
namespace = {"__name__": "__main__"}
outputs = []
console = sys.stdout
buffer = io.StringIO()


class Tee:
    def write(self, value):
        buffer.write(value)
        console.write(value)
        console.flush()
        return len(value)

    def flush(self):
        console.flush()

    def close(self):
        # A naplózás a Python-folyamat végéig hivatkozhat erre az adatfolyamra.
        self.flush()


def flush_stream():
    text = buffer.getvalue()
    if text:
        outputs.append({"output_type": "stream", "name": "stdout", "text": text})
    buffer.seek(0)
    buffer.truncate(0)


def display(*objects, **kwargs):
    flush_stream()
    for obj in objects:
        data = {"text/plain": repr(obj)}
        if hasattr(obj, "_repr_html_"):
            html = obj._repr_html_()
            if html:
                data["text/html"] = html
        outputs.append({"output_type": "display_data", "data": data, "metadata": {}})


def show(*args, **kwargs):
    flush_stream()
    for number in plt.get_fignums():
        figure = plt.figure(number)
        png = io.BytesIO()
        figure.savefig(png, format="png", bbox_inches="tight", dpi=110)
        outputs.append({"output_type": "display_data", "metadata": {}, "data": {
            "image/png": base64.b64encode(png.getvalue()).decode("ascii"),
            "text/plain": f"Figure {number}"}})
    plt.close("all")


IPython.display.display = display
plt.show = show
count = 0
for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    count += 1
    print(f"Executing cell {index + 1}/{len(notebook['cells'])}", flush=True)
    outputs = []
    try:
        with contextlib.redirect_stdout(Tee()), contextlib.redirect_stderr(Tee()):
            exec(compile("".join(cell["source"]), f"notebook_cell_{index+1}", "exec"), namespace)
        flush_stream()
    except Exception as error:
        flush_stream()
        outputs.append({"output_type": "error", "ename": type(error).__name__,
                        "evalue": str(error), "traceback": traceback.format_exc().splitlines()})
        cell.update(execution_count=count, outputs=outputs)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        raise
    cell.update(execution_count=count, outputs=outputs)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("All notebook code cells executed; tables and figures saved.")
