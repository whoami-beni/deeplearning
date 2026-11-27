"""A páros továbbtanítási kísérlet ellenőrzése tanítás nélkül.

A modellmentési és újrafelhasználási próbák alatt a Model.fit hívás le van tiltva."""
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from paired_repro import epoch_order, augment_image, epoch_dataset, run_member
from reid_utils import RetrievalEvaluator, average_precision, make_dataset


def run_checks():
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # A futó notebook már beállíthatta az eszközt.
    checks = {}
    order = epoch_order(67, 42, 0)
    np.testing.assert_array_equal(order, epoch_order(67, 42, 0))
    assert not np.array_equal(order, epoch_order(67, 42, 1))
    np.testing.assert_array_equal(np.sort(order), np.arange(67))
    checks["repeatable_complete_epoch_order"] = "passed"

    # A sorazonosító minden pixelbe bekerül, a páros segédfüggvénytől függetlenül.
    toy_images = np.stack([np.full((64, 64, 3), i, dtype="uint8") for i in range(67)])
    with tf.device("/CPU:0"):
        image_tensor = tf.constant(toy_images)
        label_tensor = tf.range(67, dtype=tf.int32)
    labels_seen = []
    batch_sizes = []
    for image, label in epoch_dataset(image_tensor, label_tensor, 42, 0, False):
        np.testing.assert_allclose(image.numpy()[:, 0, 0, 0] * 255, label.numpy(), atol=1e-5)
        labels_seen.extend(label.numpy().tolist())
        batch_sizes.append(len(label))
    np.testing.assert_array_equal(labels_seen, order)
    assert batch_sizes == [32, 32, 3]
    checks["image_label_alignment_and_last_batch"] = "passed"
    augmented_labels = np.concatenate([y.numpy() for _, y in
        epoch_dataset(image_tensor, label_tensor, 42, 0, True)])
    np.testing.assert_array_equal(augmented_labels, labels_seen)
    checks["paired_order_and_labels"] = "passed"
    onehot = np.concatenate([y.numpy() for _, y in
        epoch_dataset(image_tensor, label_tensor, 42, 0, False, num_classes=67)])
    np.testing.assert_array_equal(onehot.argmax(axis=1), order)
    np.testing.assert_array_equal(onehot.sum(axis=1), np.ones(67))
    checks["one_hot_targets_preserve_class_identity"] = "passed"

    ramp = tf.reshape(tf.linspace(0.1, 0.9, 64*64*3), (64, 64, 3))
    a = augment_image(ramp, 42, 0, 7).numpy()
    tf.random.uniform((100,))  # Az állapottartó véletlenhúzások nem módosíthatják az állapotfüggetlen augmentációt.
    b = augment_image(ramp, 42, 0, 7).numpy()
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, augment_image(ramp, 42, 1, 7).numpy())
    assert np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1
    checks["stateless_augmentation_independent_of_other_random_draws"] = "passed"

    assert np.isclose(average_precision([True, False, True]), 5/6)
    toy = pd.DataFrame({"imageName": ["a", "b", "c", "d"],
                        "object_id": ["A", "A", "B", "C"],
                        "cameraID": ["1", "2", "2", "1"]})
    toy_metrics, _ = RetrievalEvaluator(toy).evaluate(np.array([[1, 0], [1, 0], [0, 1], [-1, 0]]))
    assert toy_metrics["mAP"] == 1 and toy_metrics["skipped_queries"] == 2
    checks["known_AP_and_cross_camera_protocol"] = "passed"

    base = ROOT / "outputs/milestone2_improved/regularized_5001d945cf8a"
    config = json.loads((base / "config.json").read_text())
    train = pd.read_csv(ROOT / "outputs/milestone1/train.csv", dtype=str)
    label_map = pd.read_csv(base / "label_mapping.csv", dtype={"object_id": str})
    labels = train.object_id.map(dict(zip(label_map.object_id, label_map.label))).to_numpy("int32")
    validation = pd.read_csv(ROOT / "outputs/milestone1/validation.csv", dtype=str)
    assert set(train.object_id).isdisjoint(set(validation.object_id))
    for name, expected in config["split_hashes"].items():
        assert hashlib.sha256((ROOT / "outputs/milestone1" / f"{name}.csv").read_bytes()).hexdigest() == expected
    checks["saved_splits_and_identity_separation"] = "passed"
    train_x = np.load(ROOT / "outputs/image_cache" / config["cache_files"][0], mmap_mode="r")
    val_x = np.load(ROOT / "outputs/image_cache" / config["cache_files"][1], mmap_mode="r")
    val_ds = make_dataset(val_x[:8], 32)
    np.testing.assert_array_equal(next(iter(val_ds)).numpy(), val_x[:8].astype("float32") / 255.)
    checks["validation_unchanged"] = "passed"

    checkpoint = ROOT / "outputs/milestone5/my_first_finetuning/best_model.h5"
    before_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = keras.models.load_model(checkpoint, compile=False)
    inputs = train_x[:4].astype("float32") / 255.
    before_weights = [w.numpy().copy() for w in model.weights]
    prediction = model(inputs, training=False).numpy()
    np.testing.assert_array_equal(prediction, model(inputs, training=False).numpy())
    for old, new in zip(before_weights, model.weights):
        np.testing.assert_array_equal(old, new.numpy())
    checks["repeatable_inference_without_weight_updates"] = "passed"
    # A két célfüggvényt azonos logitokon hasonlítjuk össze; a valószínűségek levágása
    # nagyon kis értékeknél kissé eltérhet a régi Keras-verzióban.
    with tf.device("/CPU:0"):
        logits = tf.constant([[0.2, 1., -2.], [2., -1., 0.5]], dtype=tf.float64)
        targets = tf.constant([1, 2])
        sparse_loss = keras.losses.sparse_categorical_crossentropy(
            targets, logits, from_logits=True).numpy()
        dense_loss = keras.losses.categorical_crossentropy(
            tf.one_hot(targets, 3, dtype=tf.float64), logits, from_logits=True).numpy()
    np.testing.assert_allclose(sparse_loss, dense_loss, rtol=1e-10, atol=1e-10)
    checks["one_hot_cross_entropy_matches_original_objective"] = "passed"
    # A tényleges dropout/BN tanítási útvonal ellenőrzése külön modellmásolaton,
    # gradiensek alkalmazása és a forrásmodell súlyainak vagy statisztikáinak módosítása nélkül.
    clone = keras.models.clone_model(model)
    clone.set_weights(before_weights)
    keras.utils.set_random_seed(42)
    with tf.GradientTape() as tape:
        training_output = clone(inputs, training=True)
        training_loss = tf.reduce_mean(keras.losses.categorical_crossentropy(
            tf.one_hot(labels[:4], prediction.shape[-1]), training_output))
    training_gradients = tape.gradient(training_loss, clone.trainable_variables)
    assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in training_gradients)
    assert any(bool(tf.reduce_any(g != 0)) for g in training_gradients)
    clone.set_weights(before_weights)
    keras.utils.set_random_seed(42)
    repeated_training_output = clone(inputs, training=True)
    np.testing.assert_allclose(training_output.numpy(), repeated_training_output.numpy(), atol=1e-6, rtol=1e-5)
    checks["training_path_gradients_and_seeded_dropout_without_optimizer_updates"] = "passed"

    # Nulla epochos próba ellenőrzi a kezdőmodell megőrzését, a mentést és az újrafelhasználást.
    fixture_evaluator = RetrievalEvaluator(validation)
    full_val_ds = make_dataset(val_x, 32)
    protocol = {"baseline_sha256": before_hash, "learning_rate": 0.0001,
                "extra_epochs": 0, "batch_size": 32, "fixture": True}
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    fixture_dir = ROOT / "outputs/reproducibility_checks" / tag
    with patch.object(keras.Model, "fit", side_effect=AssertionError("Training is forbidden in checks")):
        result = run_member(checkpoint, image_tensor, label_tensor, full_val_ds,
                            fixture_evaluator, fixture_dir, 42, False, protocol)
        repeated = run_member(checkpoint, image_tensor, label_tensor, full_val_ds,
                              fixture_evaluator, fixture_dir, 42, False, protocol)
    assert result == repeated and result["optimizer_steps"] == 0
    restored = keras.models.load_model(fixture_dir / "seed_42/control/best_model.h5", compile=False)
    np.testing.assert_allclose(prediction, restored(inputs, training=False).numpy(), atol=1e-6, rtol=1e-5)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before_hash
    checks["checkpoint_fallback_save_reload_safe_reuse_and_source_preservation"] = "passed"
    checks["training_performed"] = False
    destination = ROOT / "outputs/reproducibility_checks/checks.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return checks


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2))
