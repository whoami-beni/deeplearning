"""A PK-mintavétel, triplet-veszteség és mentés ellenőrzése optimalizálólépés nélkül."""
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from metric_repair import pk_order, batch_hard_triplet, make_joint, make_epoch, run_trial, run_queue
from paired_repro import augment_image
from reid_utils import make_dataset, RetrievalEvaluator


def run_checks():
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    checks = {}
    toy_labels = np.repeat(np.arange(8), np.arange(1, 9)).astype("int32")
    order = pk_order(toy_labels, 42, 30, 3)
    np.testing.assert_array_equal(order, pk_order(toy_labels, 42, 30, 3))
    assert not np.array_equal(order, pk_order(toy_labels, 42, 31, 3))
    for batch in order.reshape(-1, 32):
        ids, counts = np.unique(toy_labels[batch], return_counts=True)
        assert len(ids) == 8 and np.all(counts == 4)
        for identity in ids:
            assert len(np.unique(batch[toy_labels[batch] == identity])) == min(4, sum(toy_labels == identity))
    features = tf.constant([[1., 0.], [0., 1.], [1., 0.], [0., -1.]])
    targets = tf.constant([[0, 0], [0, 1], [1, 2], [1, 3]])
    np.testing.assert_allclose(batch_hard_triplet(targets, features).numpy(), 1.2, atol=1e-6)
    duplicates = tf.constant([[0, 7], [0, 7], [1, 8], [1, 8]])
    assert float(batch_hard_triplet(duplicates, features)) == 0.
    for labels in ([0, 0, 0, 0], [0, 1, 2, 3]):
        t = tf.stack([labels, [0, 1, 2, 3]], axis=1)
        assert float(batch_hard_triplet(t, features)) == 0.
    with tf.GradientTape() as tape:
        tape.watch(features)
        value = batch_hard_triplet(targets, features)
    assert bool(tf.reduce_all(tf.math.is_finite(tape.gradient(value, features))))
    checks["pk_counts_unique_images_repeatability"] = "passed"
    checks["hand_calculated_triplets_duplicate_mask_and_invalid_anchors"] = "passed"

    checkpoint = ROOT / "outputs/combined_training/e4ea97debb89_first_longer_linear_study/seed_42/best_model.h5"
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    base_dir = ROOT / "outputs/milestone2_improved/regularized_5001d945cf8a"
    cfg = json.loads((base_dir / "config.json").read_text())
    images = np.load(ROOT / "outputs/image_cache" / cfg["cache_files"][0], mmap_mode="r")[:32]
    # A mesterséges címkék a maszkokat és az illeszkedést ellenőrzik, nem a modell teljesítményét.
    labels = np.repeat(np.arange(8), 4).astype("int32")
    with tf.device("/CPU:0"):
        image_tensor, label_tensor = tf.constant(images), tf.constant(labels)
    for sampling in ("shuffle", "pk"):
        ds, indices = make_epoch(image_tensor, label_tensor, labels, 42, 30, sampling, 760)
        x, y = next(iter(ds))
        np.testing.assert_array_equal(y["embedding"].numpy()[:, 1], indices[:32])
        np.testing.assert_array_equal(y["embedding"].numpy()[:, 0], labels[indices[:32]])
        np.testing.assert_array_equal(y["training_identity"].numpy().argmax(axis=1), labels[indices[:32]])
        index = int(indices[0])
        expected = augment_image(tf.constant(images[index].astype("float32") / 255.), 42, 30, index)
        np.testing.assert_array_equal(x[0].numpy(), expected.numpy())
    checks["dataset_original_indices_labels_and_augmentation_alignment"] = "passed"
    destination = ROOT / "outputs/reproducibility_checks/metric_repair"
    destination.mkdir(parents=True, exist_ok=True)
    base = keras.models.load_model(checkpoint, compile=False)
    saved_weights = base.get_weights()
    expected_predictions = base(x, training=False).numpy()
    for weight in (0., .1, .3):
        joint = make_joint(base, weight)
        outputs = joint(x, training=False)
        ce = keras.losses.CategoricalCrossentropy()(y["training_identity"], outputs["training_identity"])
        manual = ce + weight * batch_hard_triplet(y["embedding"], outputs["embedding"])
        actual = joint.compiled_loss(y, outputs)
        np.testing.assert_allclose(actual.numpy(), manual.numpy(), atol=1e-6, rtol=1e-5)
        @tf.function
        def graph_gradients():
            with tf.GradientTape() as tape:
                result = joint(x, training=True)
                loss = joint.compiled_loss(y, result)
            return tape.gradient(loss, joint.trainable_variables)
        gradients = graph_gradients()
        assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients)
        assert any(bool(tf.reduce_any(g != 0)) for g in gradients)
        assert int(joint.optimizer.iterations.numpy()) == 0
        base.set_weights(saved_weights)
    base.save(destination / "serialization_fixture.h5", include_optimizer=False)
    restored = keras.models.load_model(destination / "serialization_fixture.h5", compile=False)
    np.testing.assert_allclose(expected_predictions, restored(x, training=False).numpy(), atol=1e-6, rtol=1e-5)
    checks["compiled_joint_loss_gpu_graph_gradients_no_optimizer_updates"] = "passed"
    checks["base_model_serialization"] = "passed"

    toy_table = pd.DataFrame({"imageName": ["a", "b", "c", "d"], "object_id": ["A", "A", "B", "B"],
                              "cameraID": ["1", "2", "1", "2"]})
    val_ds, evaluator = make_dataset(images[:4]), RetrievalEvaluator(toy_table)
    feature_model = keras.Model(base.inputs, base.get_layer("embedding").output)
    initial, _ = evaluator.evaluate(feature_model.predict(val_ds, verbose=0))
    protocol = {"fixture": True, "sources": {"42": {"sha256": checkpoint_hash,
                "mAP": initial["mAP"], "epoch_offset": 30}}}
    tag = hashlib.sha256((ROOT / "metric_repair.py").read_bytes()).hexdigest()[:12]
    with patch.object(keras.Model, "fit", side_effect=AssertionError("Training forbidden")), redirect_stdout(StringIO()):
        args = (checkpoint, image_tensor, label_tensor, labels, val_ds, evaluator,
                destination / tag, 42, "shuffle_ce", 0, protocol)
        first, second = run_trial(*args), run_trial(*args)
    assert first == second and first["optimizer_steps"] == 0
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == checkpoint_hash
    checks["fallback_reload_safe_reuse_source_preservation"] = "passed"

    calls = []
    def fixture_trial(checkpoint, images, label_tensor, labels, ds, evaluator, root, seed, name, epochs, protocol):
        calls.append((seed, name, epochs))
        return {"seed": seed, "name": name, "mAP": {"shuffle_ce": .4, "pk_ce": .401,
                "pk_triplet_01": .41, "pk_triplet_03": .42}[name], "fixture": True}
    with patch("metric_repair.run_trial", side_effect=fixture_trial), redirect_stdout(StringIO()):
        screen, confirm = run_queue(ROOT, None, None, None, None, None,
                                    destination / "queue_fixture", {"fixture": True})
    assert len(calls) == 16 and len(screen) == 4 and len(confirm) == 12
    assert set(confirm.name) == {"shuffle_ce", "pk_ce", "pk_triplet_01", "pk_triplet_03"}
    assert set(confirm.seed) == {42, 43, 44}
    checks["bounded_selection_with_sampler_only_control"] = "passed (synthetic fixture)"
    checks["training_performed"] = False
    (destination / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return checks


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2))
