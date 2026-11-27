# %% [markdown]
# # 4. Rendezett tanítás és kiértékelés
# Az első három notebookból összeállított, önállóan futtatható munkamenet.
# A magyar magyarázatok a kód működését és a kísérletek célját írják le. A programazonosítók és a mentett eredmények az eredeti alakjukban szerepelnek.
# **Kernel:** GTX 1050 - TensorFlow 2.10 GPU (`.venv-gpu`). A cellák sorrendben egymás eredményeire épülnek.
# Nincs csomagtelepítés vagy internetes letöltés. A tanítás csak a 9. részben indul.
# A régi 19,25%-os mAP kiindulási eredmény; az új megoldás javulását mérjük, nem feltételezzük.
#
# ## 1. Környezet és GPU
# A memóriakezelést minden GPU-művelet előtt állítjuk be. Újraindítás után ez az első kódcellánk.
# %%
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import sys
import json
import hashlib
import time
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("Select the .venv-gpu kernel and restart the notebook.")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        print("GPU already initialized. Restart the kernel if memory settings must change.")
print("Python:", sys.executable)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.experimental.get_device_details(gpus[0]).get("device_name"))

# %% [markdown]
# ## 2. Egy helyen módosítható beállítások
# A 64×64-es felbontást és a 32-es batch-et megtartjuk. A `regularized` modell a saját kis CNN
# batch normalizálással és He-kezdősúlyokkal. A `baseline` változat az előző architektúra.
# A batch normalizálás nem jelenti azt, hogy biztosan nincs túlilleszkedés.
# Legfeljebb 30 kör fut, de 8 javulás nélküli kör után leállunk. Nincs előtanított súly.
# Ugyanazt a kész futást újrafuttatáskor visszatöltjük; új tanításhoz `RUN_FRESH = True` kell.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

ROOT = Path.cwd().resolve()
while not (ROOT / "reid_utils.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
assert (ROOT / "reid_utils.py").exists(), "Open the project folder first."
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from reid_utils import (
    resize_with_padding, cached_images, make_dataset, average_precision,
    RetrievalEvaluator, extract_features, make_model, retrieval_callback,
)

CONFIG = {
    "seed": 42, "image_size": [64, 64], "batch_size": 32,
    "max_epochs": 30, "learning_rate": 0.001,
    "early_stopping_patience": 8, "lr_patience": 3,
    "variant": "regularized", "pipeline_version": 1,
}
RUN_FRESH = False
DATA_DIR = ROOT / "data/urban-elements-re-id-challenge-2026/Urban2026"
SPLIT_DIR = ROOT / "outputs/milestone1"
CACHE_DIR = ROOT / "outputs/image_cache"
keras.utils.set_random_seed(CONFIG["seed"])
plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})
display(pd.Series(CONFIG, name="setting").to_frame())

# %% [markdown]
# ## 3. Adatok és ellenőrzések
# Az 1. notebook rögzített felosztását használjuk: itt nem osztjuk újra az adatokat.
# A teszt CSV-t csak az átfedés ellenőrzésére olvassuk; a tesztképeket nem használjuk hangoláshoz.
# A kategória és a fizikai objektum azonosítója külön fogalom. A többféle kategóriájú azonosítókat
# jelezzük, de nem írjuk át az eredeti címkéket.
# %%
splits = {name: pd.read_csv(SPLIT_DIR / f"{name}.csv", dtype=str)
          for name in ("train", "validation", "test")}
for name, table in splits.items():
    assert not table.empty
    assert table.imageName.is_unique
    assert not table[["object_id", "cameraID", "image_path", "category"]].isna().any().any()
    assert table["split"].eq(name).all()
    missing = [p for p in table.image_path if not (DATA_DIR / p).is_file()]
    assert not missing, (name, missing[:3])
for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
    assert set(splits[a].object_id).isdisjoint(splits[b].object_id)
train = splits["train"].reset_index(drop=True).copy()
validation = splits["validation"].reset_index(drop=True).copy()
id_to_label = {object_id: label for label, object_id in enumerate(sorted(train.object_id.unique()))}
train["label"] = train.object_id.map(id_to_label).astype("int32")
split_summary = pd.DataFrame([
    {"split": name, "images": len(table), "identities": table.object_id.nunique()}
    for name, table in splits.items()
]).set_index("split")
display(split_summary)
print("Mixed-category training identities:", train.groupby("object_id").category.nunique().gt(1).sum())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
split_summary["images"].plot.bar(ax=axes[0], color=["steelblue", "orange", "gray"])
axes[0].set(title="Fixed data splits", ylabel="Images")
pd.crosstab(train.category, train.cameraID).plot.bar(stacked=True, ax=axes[1])
axes[1].set(title="Training categories and cameras", ylabel="Images", xlabel="Category")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Ugyanaz a képelőkészítés, egyszeri gyorsítótárral
# A 2–3. notebook PIL-es átméretezését változatlanul megtartjuk, így nem keverjük össze a
# gyorsítást egy új képfeldolgozási módszer hatásával. Csak egyszer nyitjuk meg és méretezzük
# át a JPG-ket. A cache `uint8` típusú, így negyedannyi helyet igényel, mint a `float32`.
# A 0–1 skálázás majd csomagonként történik. A cache az eredeti képek módosulásakor újraépül.
# %%
train_images, train_cache = cached_images(train, DATA_DIR, CACHE_DIR, tuple(CONFIG["image_size"]))
val_images, val_cache = cached_images(validation, DATA_DIR, CACHE_DIR, tuple(CONFIG["image_size"]))
cache_summary = pd.DataFrame([{"split": "train", **train_cache},
                              {"split": "validation", **val_cache}])
display(cache_summary[["split", "cache_reused", "seconds", "RAM_MB"]])

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
with Image.open(DATA_DIR / train.iloc[0].image_path) as source:
    axes[0].imshow(source.convert("RGB"))
axes[0].set_title("Original image")
axes[1].imshow(train_images[0])
axes[1].set_title("64 x 64 with padding")
axes[2].hist(train_images[0].astype("float32").ravel() / 255., bins=30, color="steelblue")
axes[2].set(title="Scaled pixel values", xlabel="Value", ylabel="Count")
for ax in axes[:2]:
    ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Gyors adatbetöltés
# A korábbi Python-ciklus minden epochban újra megnyitotta a JPG-ket. Most `tf.data` adja
# a már előkészített képeket, előkészítve a következő csomagot (`prefetch`).
# A tanítást keverjük, a validáció sorrendje rögzített. A kis utolsó batch sem marad ki.
# Nem használunk mixed precisiont: ezen a régi GPU-n először float32-ben mérünk.
# %%
train_ds = make_dataset(train_images, CONFIG["batch_size"], train.label,
                        training=True, seed=CONFIG["seed"])
val_ds = make_dataset(val_images, CONFIG["batch_size"])
batch_images, batch_labels = next(iter(train_ds))
print("Images:", batch_images.shape, batch_images.dtype)
print("Labels:", batch_labels.shape)
print("Training batches:", int(tf.data.experimental.cardinality(train_ds)))
assert tuple(batch_images.shape[1:]) == (64, 64, 3)
assert 0 <= float(tf.reduce_min(batch_images)) <= float(tf.reduce_max(batch_images)) <= 1
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(batch_images[i].numpy())
    ax.set_title(f"Training label: {int(batch_labels[i])}")
    ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Ellenőrzött kiértékelési szabály
# Minden validációs kép keresőkép; a galériából kizárjuk az azonos kamerás képeket.
# A helyes találat azonos objektumazonosítójú, más kamerás kép. Amelyik keresőképnek nincs
# ilyen párja, kimarad, és külön megszámoljuk. Nem szűrünk a helyes kategória alapján.
# A képleírásokat egységhosszra normalizáljuk, majd koszinuszhasonlósággal rangsoroljuk.
# Ez a helyi, teljes galériás mAP; nem a Kaggle hivatalos pontszáma.
# %%
assert np.isclose(average_precision([True, False, True]), (1 + 2/3) / 2)
toy_table = pd.DataFrame({"imageName": ["a", "b", "c", "d"],
                          "object_id": ["A", "A", "B", "C"],
                          "cameraID": ["1", "2", "2", "1"]})
toy_metrics, _ = RetrievalEvaluator(toy_table).evaluate(
    np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype="float32"))
assert toy_metrics["mAP"] == 1.0 and toy_metrics["skipped_queries"] == 2
evaluator = RetrievalEvaluator(validation)
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(["Evaluated", "No cross-camera positive"],
       [len(evaluator.eligible), len(validation) - len(evaluator.eligible)],
       color=["steelblue", "gray"])
ax.set(title="Validation query coverage", ylabel="Queries")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Korábbi eredmény és az új kísérlet azonosítása
# A korábbi mérést fájlból olvassuk, nem kézzel beírt százalékokból. Új futás külön mappába
# kerül. A beállítások, split-ek és a képcache azonosítói együtt határozzák meg a futást.
# A teszteredményeket nem olvassuk be. Az eredeti modell és CSV-k megmaradnak.
# %%
old_path = ROOT / "outputs/milestone2/validation_metrics.csv"
old_metrics = pd.read_csv(old_path).iloc[0].to_dict() if old_path.exists() else None
if old_metrics is not None:
    display(pd.DataFrame([{k: old_metrics[k] for k in ("rank1", "rank5", "mAP")}],
                         index=["Historical baseline"]))
manifest_hashes = {name: hashlib.sha256((SPLIT_DIR / f"{name}.csv").read_bytes()).hexdigest()
                   for name in ("train", "validation", "test")}
run_config = {**CONFIG, "tensorflow": tf.__version__, "split_hashes": manifest_hashes,
              "cache_files": [train_cache["cache_file"], val_cache["cache_file"]]}
run_key = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()[:12]
suffix = datetime.now().strftime("_%Y%m%d_%H%M%S_%f") if RUN_FRESH else ""
RUN_DIR = ROOT / "outputs/milestone2_improved" / f"{CONFIG['variant']}_{run_key}{suffix}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
(RUN_DIR / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
pd.DataFrame(list(id_to_label.items()), columns=["object_id", "label"]).to_csv(
    RUN_DIR / "label_mapping.csv", index=False)
print("Run folder:", RUN_DIR)

# %% [markdown]
# ## 8. Háló és tanítás előtti viszonyítás
# A gyakorlati CNN felépítése megmarad: három konvolúció, két pooling, 128 elemű embedding.
# A `regularized` változat sorrendje Conv → BatchNorm → ReLU; dropout csak tanításkor aktív.
# Az osztályozó kimenet 760 tanítóazonosító között dönt. Új objektumokra a köztes embeddinget
# használjuk. Tanítás előtt is mérünk: a véletlen súlyú CNN is adhat nem nulla találati arányt.
# %%
keras.backend.clear_session()
model = make_model(len(id_to_label), CONFIG["variant"], CONFIG["seed"])
model.compile(optimizer=keras.optimizers.Adam(CONFIG["learning_rate"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
untrained_features = extract_features(extractor, val_ds)
untrained_metrics, _ = evaluator.evaluate(untrained_features)
(RUN_DIR / "untrained_metrics.json").write_text(json.dumps(untrained_metrics, indent=2), encoding="utf-8")
display(pd.Series(untrained_metrics, name="untrained").to_frame())
fig, ax = plt.subplots(figsize=(8, 3))
parameter_layers = [(layer.name, layer.count_params()) for layer in model.layers if layer.count_params()]
ax.barh([p[0] for p in parameter_layers], [p[1] for p in parameter_layers], color="steelblue")
ax.set(title="Parameters per layer", xlabel="Parameters")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Tanítás, valódi validáció, legjobb checkpoint
# A callback minden epoch után embeddinget számít és validációs mAP-t mér, súlyfrissítés nélkül.
# Ez előbb fut, mint az azt figyelő checkpoint, early stopping és tanulásiráta-csökkentés.
# Nem adunk ide hibás `validation_data` címkéket: a validáció objektumai nem a 760 osztály közül valók.
# A tanítási loss és a validációs mAP eltérő mennyiségek. A nagyobb mAP a jobb.
# A kész futás visszatöltése megakadályozza a véletlen újratanítást. Megszakított futásnál a már
# mentett legjobb checkpoint használható; ez a cella nem ígér teljes optimizer/RNG folytatást.
# %%
checkpoint = RUN_DIR / "best_model.h5"
if checkpoint.exists() and not RUN_FRESH:
    model = keras.models.load_model(checkpoint)
    history_table = pd.read_csv(RUN_DIR / "history.csv")
    print("Loaded the saved best model; training was not repeated.")
else:
    callbacks = [
        retrieval_callback(val_ds, evaluator, RUN_DIR),
        keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_map", mode="max",
                                        save_best_only=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_map", mode="max", factor=0.5,
                                         patience=CONFIG["lr_patience"], min_lr=1e-5,
                                         min_delta=0.0, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_map", mode="max", min_delta=0.0,
                                      patience=CONFIG["early_stopping_patience"], verbose=1),
        keras.callbacks.TerminateOnNaN(),
    ]
    history = model.fit(train_ds, epochs=CONFIG["max_epochs"], callbacks=callbacks, verbose=2)
    model.save(RUN_DIR / "last_model.h5")
    model = keras.models.load_model(checkpoint)
    history_table = pd.read_csv(RUN_DIR / "history.csv")
best_epoch = int(history_table.loc[history_table.val_map.idxmax(), "epoch"])
print("Best epoch by validation mAP:", best_epoch)
display(history_table.tail())

# %% [markdown]
# ## 10. Tanulási görbék
# Külön nézzük a tanítási hibát/pontosságot és a validációs keresési eredményeket.
# Javuló tanítási pontosság mellett romló validációs mAP figyelmeztető jel.
# A háromkörös történeti futás és az új hosszabb futás nem kontrollált összehasonlítás:
# egyszerre eltér a körszám és az architektúra. Ezt az eredmény értelmezésénél feltüntetjük.
# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
panels = [("loss", "Training loss", False), ("accuracy", "Training accuracy (%)", True),
          ("val_map", "Validation mAP (%)", True), ("val_rank1", "Validation Rank-1 (%)", True)]
for ax, (column, title, percentage) in zip(axes.flat, panels):
    ax.plot(history_table.epoch, history_table[column] * (100 if percentage else 1), marker=".")
    ax.axvline(best_epoch, color="gray", linestyle="--", label="Best validation checkpoint")
    ax.set(title=title, xlabel="Epoch")
    ax.grid(alpha=0.25)
axes[1, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(RUN_DIR / "learning_curves.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. A legjobb modell kiértékelése és összehasonlítása
# A checkpointot újratöltöttük. A validációs mutató modellválasztásra használt érték,
# ezért nem tekintjük érintetlen teszteredménynek. A teszthalmazhoz még nem nyúlunk.
# A névazonos pontszámoknál képfájlnév alapján döntünk, azonosan a régi notebookkal.
# %%
extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
started = time.perf_counter()
validation_features = extract_features(extractor, val_ds)
metrics, per_query = evaluator.evaluate(validation_features)
metrics["inference_and_retrieval_seconds"] = time.perf_counter() - started
np.save(RUN_DIR / "validation_features.npy", validation_features)
validation.to_csv(RUN_DIR / "validation_manifest.csv", index=False)
per_query.to_csv(RUN_DIR / "validation_per_query.csv", index=False)
(RUN_DIR / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
display(pd.Series(metrics, name="best_model").to_frame())
comparisons = {"Untrained new CNN": untrained_metrics}
if old_metrics is not None:
    comparisons["Historical CNN (3 epochs)"] = old_metrics
comparisons[f"New CNN (best epoch {best_epoch})"] = metrics
comparison = pd.DataFrame(comparisons).T[["rank1", "rank5", "mAP"]].astype(float)
comparison.to_csv(RUN_DIR / "comparison.csv")
ax = (comparison * 100).plot.bar(figsize=(10, 4), rot=12)
ax.set(title="Same local retrieval protocol", ylabel="Score (%)")
ax.grid(axis="y", alpha=0.25)
fig = ax.figure
fig.tight_layout()
fig.savefig(RUN_DIR / "comparison.png", dpi=160, bbox_inches="tight")
plt.show()
if old_metrics is not None:
    print(f"mAP change vs historical baseline: {(metrics['mAP']-old_metrics['mAP'])*100:+.2f} percentage points")

# %% [markdown]
# ## 12. Kategóriák és lefedettség
# Az összesített eredményt a gyakori kategóriák jobban befolyásolhatják. Kategóriánként is mérünk,
# feltüntetve a keresések számát. A kategória a keresőkép eredeti CSV-címkéje; néhány azonosító
# vegyes címkéjű. Ezért a kategóriás nézet diagnosztika, nem új igazságcímke.
# %%
category_metrics = per_query.groupby("category").agg(
    queries=("imageName", "size"), rank1=("rank1", "mean"),
    rank5=("rank5", "mean"), mAP=("average_precision", "mean"))
category_metrics.to_csv(RUN_DIR / "category_metrics.csv")
identity_macro_map = per_query.groupby("object_id").average_precision.mean().mean()
display(category_metrics)
print(f"Identity-macro mAP (additional diagnostic): {identity_macro_map:.2%}")
ax = (category_metrics[["rank1", "rank5", "mAP"]] * 100).plot.bar(figsize=(10, 4), rot=15)
ax.set(title="Retrieval by query category", ylabel="Score (%)")
ax.grid(axis="y", alpha=0.25)
fig = ax.figure
fig.tight_layout()
fig.savefig(RUN_DIR / "category_metrics.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 13. Helyes és hibás találatok képen
# Megmutatunk egy helyes és egy hibás első találatú keresést, ha mindkettő létezik.
# Ezek tudatosan választott példák, nem a teljes modell teljesítményének bizonyítékai.
# Zöld cím: azonos objektum; piros cím: másik objektum. A hasonlóság nem valószínűség.
# %%
normalized_features, _ = evaluator.normalize(validation_features)
examples = []
for wanted in (True, False):
    subset = per_query[per_query.rank1 == wanted]
    if len(subset):
        examples.append(("Correct first match" if wanted else "Incorrect first match",
                         int(subset.iloc[0].query_index)))
fig, axes = plt.subplots(len(examples), 6, figsize=(15, 3.3 * len(examples)), squeeze=False)
for row_index, (description, query_index) in enumerate(examples):
    ranked, scores = evaluator.rank(normalized_features, query_index)
    for column_index, image_index in enumerate([query_index] + ranked[:5].tolist()):
        ax = axes[row_index, column_index]
        ax.imshow(val_images[image_index])
        row = validation.iloc[image_index]
        if column_index == 0:
            title, color = f"Query | ID {row.object_id}\n{description}", "black"
        else:
            correct = row.object_id == validation.iloc[query_index].object_id
            title = f"#{column_index} | ID {row.object_id}\ncos={scores[column_index-1]:.3f}"
            color = "green" if correct else "red"
        ax.set_title(title, color=color, fontsize=9)
        ax.axis("off")
fig.tight_layout()
fig.savefig(RUN_DIR / "retrieval_examples.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 14. Mit tanult az első konvolúció?
# A gyakorlati MNIST-CNN aktivációs ábrájához hasonlóan az első réteg néhány jellemzőtérképét
# mutatjuk. A világos részek nagyobb aktivációt jelentenek; nem egy-egy objektum biztos felismerését.
# %%
first_conv = next(layer for layer in model.layers if isinstance(layer, layers.Conv2D))
activation_model = keras.Model(model.inputs, first_conv.output)
activations = activation_model(val_images[:1].astype("float32") / 255., training=False).numpy()[0]
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for index, ax in enumerate(axes.flat):
    ax.imshow(activations[:, :, index], cmap="viridis")
    ax.set_title(f"Filter {index}")
    ax.axis("off")
fig.tight_layout()
fig.savefig(RUN_DIR / "first_layer_features.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 15. Mentés és következő mérföldkő
# A notebook önállóan fut a rögzített split-CSV-kből; a segédfüggvények a `reid_utils.py` fájlban vannak.
# A tesztképeket nem használtuk a modellválasztáshoz. A végső tesztet a beállítások lezárása után végezzük.
# A hosszabb tanítás és BatchNorm együttes hatásáról beszélhetünk; külön hatásukhoz kontrollált
# `baseline` futás szükséges ugyanekkora epoch-kerettel. Előtanítás, triplet loss és nagyobb képméret
# későbbi kísérlet; nem állítjuk, hogy most a lehető legjobb modellt készítettük el.
# Források: a három korábbi notebook; `gyakpeldak/Copy of Keras-MNIST-CNN-feladat.ipynb`;
# `gyakpeldak/Copy of DLlab-03-XOR-Keras-callbacks.ipynb`; az elméleti megfeleltetés a
# `THEORY_AND_PROJECT_PLAN.md` fájlban. A kód a régi példák elveit TensorFlow 2.10-hez igazítja.
# %%
runtime = {"python": sys.version, "tensorflow": tf.__version__,
           "numpy": np.__version__, "pandas": pd.__version__,
           "gpu": tf.config.experimental.get_device_details(gpus[0]).get("device_name"),
           "best_epoch": best_epoch, "epochs_completed": len(history_table),
           "test_used_for_selection": False,
           "helper_sha256": hashlib.sha256((ROOT / "reid_utils.py").read_bytes()).hexdigest()}
(RUN_DIR / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
print("Saved model, configuration, history, validation results and figures to:")
print(RUN_DIR)
print("Save the notebook with Ctrl+S. The local test set remains untouched.")

# %% [markdown]
# ## 16. Külön sebességmérés: csak az adat-előkészítés
# A mellékelt ellenőrző script 512 képen, három ismétlés mediánjával méri a régi JPG-betöltést
# és a cache-ből skálázást. Előtte ellenőrzi a pixelértékek pontos egyezését is.
# Ez nem a teljes tanítás gyorsulása: a cache első elkészítése és a GPU számítása nincs benne.
# A mérési fájlt a `.venv-gpu/Scripts/python.exe scripts/check_and_benchmark.py` parancs állítja elő.
# %%
benchmark_path = RUN_DIR / "verification_and_benchmark.json"
if benchmark_path.exists():
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    timings = pd.DataFrame(benchmark["input_only_benchmark"])
    display(timings)
    ax = timings.plot.bar(x="method", y="median_seconds", legend=False, rot=10,
                          figsize=(7, 3), color=["gray", "steelblue"])
    ax.set(title="Input preparation only: 512 images", ylabel="Median seconds")
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(RUN_DIR / "input_benchmark.png", dpi=160, bbox_inches="tight")
    plt.show()
else:
    print("Optional input benchmark has not been run for this experiment.")
