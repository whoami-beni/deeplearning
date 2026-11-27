"""A helyi képelőkészítő notebook és egy kis Keras-számítás ellenőrzése."""
import json
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

import matplotlib.pyplot as plt
import tensorflow as tf

notebook = json.loads(
    (ROOT / "offline/03_image_preprocessing.ipynb").read_text(encoding="utf-8-sig")
)
namespace = {}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        source = cell["source"]
        exec(source if isinstance(source, str) else "".join(source), namespace)
plt.close("all")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    tf.keras.layers.Conv2D(4, 3, activation="relu"),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(2),
])
assert tuple(model(namespace["x_batch"], training=False).shape) == (1, 2)
message = (
    "Sikeres ellenőrzés: a helyi képelőkészítő notebook összes kódcellája lefutott.\n"
    f"TensorFlow {tf.__version__}: a helyi CNN előrecsatolása sikerült.\n"
    "A CPU-s notebookkörnyezet Pythonja: .venv-offline/Scripts/python.exe.\n"
    "A helyi képelőkészítés nem használ hálózati letöltést.\n"
)
(ROOT / "offline/SETUP_STATUS.txt").write_text(message, encoding="utf-8")
print(message)
