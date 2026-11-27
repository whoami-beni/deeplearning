"""Tanítóazonosítók szerinti mintavétel és korlátozott keresztentrópiás/triplet továbbtanítás."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from paired_repro import augment_image, epoch_order
from reid_utils import extract_features

VARIANTS = {"shuffle_ce": {"sampling": "shuffle", "triplet_weight": 0.},
            "pk_ce": {"sampling": "pk", "triplet_weight": 0.},
            "pk_triplet_01": {"sampling": "pk", "triplet_weight": .1},
            "pk_triplet_03": {"sampling": "pk", "triplet_weight": .3}}


def pk_order(labels, seed, epoch, steps, p=8, k=4):
    """P objektumazonosítóhoz K kép tartozik; ugyanazon fájl ismétlése nem érvényes pozitív pár."""
    labels = np.asarray(labels)
    identities = np.unique(labels)
    assert len(identities) >= p
    groups = {identity: np.flatnonzero(labels == identity) for identity in identities}
    rng = np.random.default_rng([seed, epoch])
    pool, batches = [], []
    for _ in range(steps):
        if len(pool) < p:
            pool = rng.permutation(identities).tolist()
        selected, pool = pool[:p], pool[p:]
        batch = []
        for identity in selected:
            members = rng.permutation(groups[identity])
            chosen = members[:k] if len(members) >= k else np.concatenate(
                [members, rng.choice(members, k - len(members), replace=True)])
            batch.extend(chosen.tolist())
        batches.append(batch)
    return np.asarray(batches, dtype="int32").reshape(-1)


def batch_hard_triplet(targets, features, margin=.2):
    """Négyzetes euklideszi távolság normalizált jellemzővektorokon, az ismételt fájlok kizárásával."""
    labels, indices = tf.cast(targets[:, 0], tf.int32), tf.cast(targets[:, 1], tf.int32)
    z = tf.math.l2_normalize(features, axis=1)
    norm = tf.reduce_sum(tf.square(z), axis=1, keepdims=True)
    distances = tf.maximum(norm + tf.transpose(norm) - 2 * tf.matmul(z, z, transpose_b=True), 0.)
    same = labels[:, None] == labels[None, :]
    positive = same & (indices[:, None] != indices[None, :])
    negative = ~same
    valid = tf.reduce_any(positive, axis=1) & tf.reduce_any(negative, axis=1)
    hardest_positive = tf.reduce_max(tf.where(positive, distances, -tf.ones_like(distances)), axis=1)
    hardest_negative = tf.reduce_min(tf.where(negative, distances, tf.ones_like(distances) * 10.), axis=1)
    losses = tf.nn.relu(hardest_positive - hardest_negative + margin)
    return tf.math.divide_no_nan(tf.reduce_sum(tf.where(valid, losses, 0.)),
                                 tf.reduce_sum(tf.cast(valid, tf.float32)))


def make_joint(base, weight):
    """Egyetlen előrecsatolás; következtetéshez a szokásos alapmodell mentése."""
    joint = keras.Model(base.inputs, {"training_identity": base.output,
                                      "embedding": base.get_layer("embedding").output})
    joint.compile(optimizer=keras.optimizers.Adam(.0001),
                  loss={"training_identity": keras.losses.CategoricalCrossentropy(),
                        "embedding": batch_hard_triplet},
                  loss_weights={"training_identity": 1., "embedding": weight},
                  metrics={"training_identity": [keras.metrics.CategoricalAccuracy(name="accuracy")]})
    return joint


def make_epoch(images, label_tensor, labels, seed, epoch, sampling, classes):
    steps = math.ceil(len(labels) / 32)
    order = (epoch_order(len(labels), seed, epoch) if sampling == "shuffle"
             else pk_order(labels, seed, epoch, steps))
    with tf.device("/CPU:0"):
        dataset = tf.data.Dataset.from_tensor_slices(order)
        def prepare(index):
            image = tf.cast(tf.gather(images, index), tf.float32) / 255.
            image = augment_image(image, seed, epoch, index)
            label = tf.gather(label_tensor, index)
            return image, {"training_identity": tf.one_hot(label, classes),
                           "embedding": tf.stack([label, index])}
        options = tf.data.Options()
        options.experimental_deterministic = True
        options.threading.private_threadpool_size = 2
        dataset = dataset.map(prepare, num_parallel_calls=2).batch(32).with_options(options).prefetch(1)
    return dataset, order


def run_trial(checkpoint, images, label_tensor, labels, val_ds, evaluator, root,
              seed, name, epochs, protocol):
    directory = Path(root) / f"seed_{seed}" / name
    directory.mkdir(parents=True, exist_ok=True)
    settings = {**protocol, "seed": seed, "variant": name, "epochs": epochs, "spec": VARIANTS[name]}
    result_path = directory / "result.json"
    if result_path.exists():
        assert json.loads((directory / "config.json").read_text()) == settings
        print(f"Reuse {name}, seed {seed}")
        return json.loads(result_path.read_text())
    if (directory / "history.csv").exists():
        raise ValueError("Partial trial found. Choose a new RUN_TAG to restart cleanly.")
    source = protocol["sources"][str(seed)]
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == source["sha256"]
    (directory / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    base = keras.models.load_model(checkpoint, compile=False)
    joint = make_joint(base, VARIANTS[name]["triplet_weight"])
    extractor = keras.Model(base.inputs, base.get_layer("embedding").output)
    initial, _ = evaluator.evaluate(extract_features(extractor, val_ds))
    assert abs(initial["mAP"] - source["mAP"]) < 1e-5
    best_map, best_epoch = initial["mAP"], 0
    best_path = directory / "best_model.h5"
    base.save(best_path, include_optimizer=False)
    keras.utils.set_random_seed(seed)
    started, history = time.perf_counter(), []
    for epoch in range(epochs):
        epoch_key = source["epoch_offset"] + epoch
        ds, order = make_epoch(images, label_tensor, labels, seed, epoch_key,
                               VARIANTS[name]["sampling"], int(base.output_shape[-1]))
        values = joint.fit(ds, epochs=1, verbose=0).history
        metrics, _ = evaluator.evaluate(extract_features(extractor, val_ds))
        row = {"epoch": epoch + 1, "loss": float(values["loss"][0]),
               "ce_loss": float(values["training_identity_loss"][0]),
               "triplet_loss": float(values["embedding_loss"][0]),
               "val_map": metrics["mAP"], "val_rank1": metrics["rank1"],
               "sample_count": len(order), "unique_images": len(np.unique(order)),
               "order_sha256": hashlib.sha256(order.tobytes()).hexdigest()}
        assert np.isfinite([row["loss"], row["ce_loss"], row["triplet_loss"], row["val_map"]]).all()
        if metrics["mAP"] > best_map:
            best_map, best_epoch = metrics["mAP"], epoch + 1
            base.save(best_path, include_optimizer=False)
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{name} | seed {seed} | {epoch+1}/{epochs} | mAP {metrics['mAP']:.3%}", flush=True)
    best = keras.models.load_model(best_path, compile=False)
    best_extractor = keras.Model(best.inputs, best.get_layer("embedding").output)
    metrics, per_query = evaluator.evaluate(extract_features(best_extractor, val_ds))
    assert abs(metrics["mAP"] - best_map) < 1e-5
    assert metrics["mAP"] >= initial["mAP"] - 1e-6
    assert int(joint.optimizer.iterations.numpy()) == epochs * math.ceil(len(labels) / 32)
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == source["sha256"]
    per_query.to_csv(directory / "validation_per_query.csv", index=False)
    result = {"seed": seed, "name": name, "initial_mAP": initial["mAP"], **metrics,
              "best_epoch": best_epoch, "epochs": epochs,
              "optimizer_steps": int(joint.optimizer.iterations.numpy()),
              "seconds": time.perf_counter() - started}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_queue(source_root, images, label_tensor, labels, val_ds, evaluator, root, protocol):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    def member(phase, seed, name, epochs):
        return run_trial(Path(source_root) / f"seed_{seed}/best_model.h5", images, label_tensor,
                         labels, val_ds, evaluator, root / phase, seed, name, epochs, protocol)
    rows = []
    for name in VARIANTS:
        rows.append(member("screen", 42, name, 5))
        pd.DataFrame(rows).to_csv(root / "screen.csv", index=False)
    screen = pd.DataFrame(rows)
    baseline = float(screen.loc[screen.name == "shuffle_ce", "mAP"].iloc[0])
    names = screen[(screen.name != "shuffle_ce") & (screen.mAP >= baseline + .0005)].sort_values(
        ["mAP", "name"], ascending=[False, True]).name.head(2).tolist()
    (root / "selection.json").write_text(json.dumps({"candidates": names}, indent=2))
    rows = []
    print("Selected for 3-seed confirmation:", names, flush=True)
    if names:
        # A PK+CE kontroll különíti el a triplet-veszteség hatását a mintavétel változásától.
        confirmation_names = ["shuffle_ce", "pk_ce"] + [name for name in names if name != "pk_ce"]
        for seed in (42, 43, 44):
            for name in confirmation_names:
                rows.append(member("confirm", seed, name, 10))
                pd.DataFrame(rows).to_csv(root / "confirm.csv", index=False)
    return screen, pd.DataFrame(rows)
