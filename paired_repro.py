"""Páros RGB/augmentációs továbbtanítási kísérletek; importáláskor nem indul tanítás."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from reid_utils import extract_features


def epoch_order(count, seed, epoch):
    """A TensorFlow véletlenállapotától és a kísérletek végrehajtási sorrendjétől független keverés."""
    return np.random.default_rng([seed, epoch]).permutation(count).astype("int32")


def augment_image(image, seed, epoch, image_index):
    """Képenként és epochonként elkülönített, reprodukálható véletlenforrás."""
    # A TF 2.10 AdjustContrastv2 műveletének nincs determinisztikus GPU-megvalósítása.
    # A képelőkészítés CPU-n fut, a CNN tanítása továbbra is GPU-n történik.
    with tf.device("/CPU:0"):
        key = tf.random.experimental.stateless_fold_in(
            tf.constant([seed, epoch], dtype=tf.int32), tf.cast(image_index, tf.int32))
        keys = tf.random.experimental.stateless_split(key, 2)
        image = tf.image.stateless_random_brightness(image, 0.05, seed=keys[0])
        image = tf.image.stateless_random_contrast(image, 0.9, 1.1, seed=keys[1])
        return tf.clip_by_value(image, 0., 1.)


def epoch_dataset(images, labels, seed, epoch, augment, batch_size=32, num_classes=None):
    """Mindkét változat azonos indexsorrendet, címkéket és köteghatárokat használ."""
    order = epoch_order(int(images.shape[0]), seed, epoch)
    with tf.device("/CPU:0"):
        dataset = tf.data.Dataset.from_tensor_slices(order)

        def prepare(index):
            image = tf.cast(tf.gather(images, index), tf.float32) / 255.
            if augment:
                image = augment_image(image, seed, epoch, index)
            label = tf.gather(labels, index)
            if num_classes is not None:
                label = tf.one_hot(label, num_classes)
            return image, label

        dataset = dataset.map(prepare, num_parallel_calls=2)
        options = tf.data.Options()
        options.experimental_deterministic = True
        options.threading.private_threadpool_size = 2
        dataset = dataset.batch(batch_size, drop_remainder=False)
        return dataset.with_options(options).prefetch(1)


def run_member(checkpoint, images, labels, val_ds, evaluator, run_root,
               seed, augment, protocol):
    """Rögzített keretű továbbtanítás vagy befejezett futás újrafelhasználása.

Romló eredmények esetén a kezdőmodell marad meg. Félbeszakadt futás
optimalizáló- és véletlenállapota nem áll vissza; az újrakezdés külön futásmappát igényel."""
    checkpoint, run_root = Path(checkpoint), Path(run_root)
    variant = "augmentation" if augment else "control"
    directory = run_root / f"seed_{seed}" / variant
    directory.mkdir(parents=True, exist_ok=True)
    settings = {**protocol, "seed": int(seed), "augment": bool(augment)}
    result_path = directory / "result.json"
    if result_path.exists():
        recorded = json.loads((directory / "config.json").read_text())
        if recorded != settings:
            raise ValueError("Saved run uses a different protocol. Use a new run root.")
        print(f"Reusing completed {variant}, seed {seed}; no training.")
        return json.loads(result_path.read_text())
    if (directory / "history.csv").exists():
        raise ValueError("Incomplete run found. Use a new RUN_TAG to restart cleanly.")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != protocol["baseline_sha256"]:
        raise ValueError("The initial model file changed.")
    (directory / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(checkpoint, compile=False)
    model.compile(optimizer=keras.optimizers.Adam(protocol["learning_rate"]),
                  loss="categorical_crossentropy",
                  metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
    initial, _ = evaluator.evaluate(extract_features(extractor, val_ds))
    best_map, best_epoch = initial["mAP"], 0
    best_path = directory / "best_model.h5"
    model.save(best_path, include_optimizer=False)
    # A tanítás véletlenállapota a modell inicializálása és a diagnosztika után áll vissza.
    keras.utils.set_random_seed(seed)
    history = []
    started = time.perf_counter()
    for epoch in range(protocol["extra_epochs"]):
        dataset = epoch_dataset(images, labels, seed, epoch, augment,
                                protocol["batch_size"], int(model.output_shape[-1]))
        values = model.fit(dataset, epochs=1, verbose=0).history
        measurements, _ = evaluator.evaluate(extract_features(extractor, val_ds))
        order = epoch_order(int(images.shape[0]), seed, epoch)
        row = {"epoch": epoch + 1, "loss": float(values["loss"][0]),
               "accuracy": float(values["accuracy"][0]),
               "val_map": measurements["mAP"], "val_rank1": measurements["rank1"],
               "val_rank5": measurements["rank5"],
               "order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
               "elapsed_seconds": time.perf_counter() - started}
        if not np.isfinite([row["loss"], row["accuracy"], row["val_map"]]).all():
            raise ValueError("Non-finite training/evaluation result.")
        if measurements["mAP"] > best_map:
            best_map, best_epoch = measurements["mAP"], epoch + 1
            model.save(best_path, include_optimizer=False)
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{variant} | seed {seed} | epoch {epoch+1}/{protocol['extra_epochs']}"
              f" | loss {row['loss']:.4f} | val mAP {row['val_map']:.4%}", flush=True)

    best = keras.models.load_model(best_path, compile=False)
    best_extractor = keras.Model(best.inputs, best.get_layer("embedding").output)
    metrics, per_query = evaluator.evaluate(extract_features(best_extractor, val_ds))
    assert metrics["mAP"] >= initial["mAP"] - 1e-6
    assert abs(metrics["mAP"] - best_map) < 1e-5
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == protocol["baseline_sha256"]
    per_query.to_csv(directory / "validation_per_query.csv", index=False)
    result = {"seed": int(seed), "variant": variant, "best_epoch": best_epoch,
              "initial_mAP": initial["mAP"], **metrics,
              "training_seconds": time.perf_counter() - started,
              "epochs_completed": len(history),
              "optimizer_steps": int(model.optimizer.iterations.numpy())}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
