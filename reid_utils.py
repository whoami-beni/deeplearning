"""Újrafelhasználható adatkezelési és visszakeresési segédfüggvények.

A kiértékelés a 03_image_preprocessing.ipynb protokollját követi: minden
érvényes lekérdezés, más kamerájú galéria, teljes galériás AP és fájlnév szerinti holtversenyfeloldás."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def resize_with_padding(image, size=(64, 64)):
    """Az eredeti alapmodell PIL-alapú képelőkészítésének pontos megőrzése."""
    resized = ImageOps.contain(image.convert("RGB"), size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", size, (0, 0, 0))
    canvas.paste(resized, ((size[0] - resized.width) // 2,
                           (size[1] - resized.height) // 2))
    return canvas


def cached_images(table, data_dir, cache_dir, size=(64, 64)):
    """uint8 képek gyorsítótárazása; a képlista, forrásfájl vagy képméret változása újraépítést igényel."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in table.itertuples(index=False):
        path = Path(data_dir) / row.image_path
        stat = path.stat()  # A hiányzó kép hibát okoz, így nem maradhat ki észrevétlenül.
        records.append((row.image_path, stat.st_size, stat.st_mtime_ns))
    fingerprint = hashlib.sha256(json.dumps({
        "root": str(Path(data_dir).resolve()), "records": records,
        "size": size, "preprocessing": "PIL-RGB-contain-bilinear-black-v1",
    }, sort_keys=True).encode()).hexdigest()
    target = cache_dir / f"images_{fingerprint[:20]}.npy"
    started = time.perf_counter()
    reused = target.exists()
    if reused:
        images = np.load(target, allow_pickle=False)
    else:
        images = np.empty((len(table), size[1], size[0], 3), dtype=np.uint8)
        for i, row in enumerate(table.itertuples(index=False)):
            with Image.open(Path(data_dir) / row.image_path) as image:
                images[i] = np.asarray(resize_with_padding(image, size))
        # A teljes gyorsítótár egyetlen lépésben válik elérhetővé; a félbeszakadt mentés nem használható fel.
        temporary = target.with_suffix(".partial.npy")
        np.save(temporary, images)
        temporary.replace(target)
    assert images.shape == (len(table), size[1], size[0], 3)
    assert images.dtype == np.uint8
    return images, {"cache_reused": reused, "seconds": time.perf_counter() - started,
                    "RAM_MB": images.nbytes / 1024**2, "cache_file": target.name}


def make_dataset(images, batch_size=32, labels=None, training=False, seed=42):
    """Tömör uint8 képek keverése, kötegenkénti skálázás és egy köteg előzetes betöltése."""
    import tensorflow as tf
    with tf.device("/CPU:0"):
        elements = images if labels is None else (images, np.asarray(labels, dtype=np.int32))
        dataset = tf.data.Dataset.from_tensor_slices(elements)
        if training:
            dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.batch(batch_size, drop_remainder=False)
        if labels is None:
            dataset = dataset.map(lambda x: tf.cast(x, tf.float32) / 255., num_parallel_calls=2)
        else:
            dataset = dataset.map(lambda x, y: (tf.cast(x, tf.float32) / 255., y),
                                  num_parallel_calls=2)
        options = tf.data.Options()
        options.experimental_deterministic = True
        options.threading.private_threadpool_size = 2
        return dataset.with_options(options).prefetch(1)


def average_precision(correct):
    correct = np.asarray(correct, dtype=bool)
    count = correct.sum()
    if not count:
        return 0.0
    precision = np.cumsum(correct) / np.arange(1, len(correct) + 1)
    return float(precision[correct].sum() / count)


class RetrievalEvaluator:
    """Kameramaszkok és fájlnévsorrend újrafelhasználása, egyszeri vektorszorzás."""
    def __init__(self, table):
        self.table = table.reset_index(drop=True).copy()
        self.ids = self.table.object_id.to_numpy()
        self.cameras = self.table.cameraID.to_numpy()
        self.names = self.table.imageName.to_numpy()
        name_order = np.argsort(self.names, kind="stable")
        self.candidates = {camera: name_order[self.cameras[name_order] != camera]
                           for camera in np.unique(self.cameras)}
        self.eligible = np.array([
            i for i in range(len(table))
            if np.any(self.ids[self.candidates[self.cameras[i]]] == self.ids[i])
        ], dtype=int)
        if not len(self.eligible):
            raise ValueError("No query has a positive match from another camera.")

    def normalize(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or len(features) != len(self.table):
            raise ValueError("Feature rows must match the evaluation manifest.")
        if not np.isfinite(features).all():
            raise ValueError("Features contain non-finite values.")
        lengths = np.linalg.norm(features, axis=1, keepdims=True)
        return features / np.maximum(lengths, 1e-8), int((lengths < 1e-8).sum())

    def rank(self, normalized, query_index, similarity=None):
        candidates = self.candidates[self.cameras[query_index]]
        scores = (normalized[candidates] @ normalized[query_index] if similarity is None
                  else similarity[query_index, candidates])
        # A jelöltek fájlnévsorrendjét a stabil rendezés azonos pontszámnál is megtartja.
        order = np.argsort(-scores, kind="stable")
        return candidates[order], scores[order]

    def evaluate(self, features):
        normalized, zero_count = self.normalize(features)
        similarity = normalized @ normalized.T  # 1637 kép esetén a memóriaigény körülbelül 10 MB.
        rows = []
        for i in self.eligible:
            ranked, _ = self.rank(normalized, i, similarity)
            correct = self.ids[ranked] == self.ids[i]
            rows.append({"query_index": int(i), "imageName": self.names[i],
                         "object_id": self.ids[i],
                         "category": self.table.iloc[i].get("category", "unknown"),
                         "cameraID": self.cameras[i], "rank1": bool(correct[0]),
                         "rank5": bool(correct[:5].any()),
                         "average_precision": average_precision(correct)})
        per_query = pd.DataFrame(rows)
        metrics = {"rank1": float(per_query.rank1.mean()),
                   "rank5": float(per_query.rank5.mean()),
                   "mAP": float(per_query.average_precision.mean()),
                   "evaluated_queries": len(per_query),
                   "evaluated_identities": int(per_query.object_id.nunique()),
                   "skipped_queries": len(self.table) - len(per_query),
                   "zero_vectors": zero_count}
        return metrics, per_query


def extract_features(embedding_model, dataset):
    """Fordított előrejelzési ciklus váltja fel a kötegenkénti Python-modellhívásokat."""
    return embedding_model.predict(dataset, verbose=0)


def make_model(num_classes, variant="baseline", seed=42):
    """A baseline változat az eredeti modell; a regularized külön regularizációs kísérlet."""
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(seed)
    inputs = keras.Input((64, 64, 3), name="rgb_image")
    x = inputs
    for index, filters in enumerate((32, 64, 128)):
        if variant == "regularized":
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                              kernel_initializer="he_normal")(x)
            # A mozgó statisztikák gyorsabban alkalmazkodnak a rövid kezdeti tanításhoz.
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.Activation("relu")(x)
        elif variant == "baseline":
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        else:
            raise ValueError(f"Unknown model variant: {variant}")
        if index < 2:
            x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="training_identity")(x)
    return keras.Model(inputs, outputs, name=f"cnn_{variant}")


def retrieval_callback(validation_dataset, evaluator, run_dir):
    """A visszakeresési mutatók a modellmentő és korai leállító callbackek előtt kerülnek a naplóba."""
    from tensorflow import keras

    class ValidationRetrieval(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.extractor = keras.Model(self.model.inputs,
                                         self.model.get_layer("embedding").output)
            self.rows = []
            self.started = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            if logs is None:
                logs = {}
            started = time.perf_counter()
            metrics, _ = evaluator.evaluate(extract_features(self.extractor, validation_dataset))
            logs.update(val_map=metrics["mAP"], val_rank1=metrics["rank1"],
                        val_rank5=metrics["rank5"],
                        retrieval_seconds=time.perf_counter() - started)
            self.rows.append({"epoch": epoch + 1, **{k: float(v) for k, v in logs.items()},
                              "elapsed_seconds": time.perf_counter() - self.started})
            pd.DataFrame(self.rows).to_csv(Path(run_dir) / "history.csv", index=False)
            print(f" - val_mAP: {metrics['mAP']:.4f} - val_rank1: {metrics['rank1']:.4f}")

    return ValidationRetrieval()
