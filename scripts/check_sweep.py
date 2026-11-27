"""A kísérletváltozatok és modellmentések újrafelhasználásának ellenőrzése súlyfrissítés nélkül."""
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from experiment_sweep import VARIANTS, make_candidate, load_model, run_trial
from experiment_sweep import run_queue
from reid_utils import make_dataset, RetrievalEvaluator


def run_checks():
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    checkpoint = ROOT / "outputs/milestone5/my_first_finetuning/best_model.h5"
    original_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    base = ROOT / "outputs/milestone2_improved/regularized_5001d945cf8a"
    config = json.loads((base / "config.json").read_text())
    images = np.load(ROOT / "outputs/image_cache" / config["cache_files"][0], mmap_mode="r")[:4]
    x = images.astype("float32") / 255.
    source = load_model(checkpoint)
    reference = source(x, training=False).numpy()
    classes = int(source.output_shape[-1])
    y = tf.one_hot([0, 1, 2, 3], classes)
    destination = ROOT / "outputs/reproducibility_checks/sweep"
    destination.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name, spec in VARIANTS.items():
        keras.backend.clear_session()
        model = make_candidate(checkpoint, name, 42)
        initial_weights = model.get_weights()
        assert all(layer.trainable for layer in model.layers
                   if isinstance(layer, keras.layers.BatchNormalization))
        assert model.input_shape == source.input_shape and model.output_shape == source.output_shape
        if not ("conv_activation" in spec or "embedding_activation" in spec):
            np.testing.assert_allclose(reference, model(x, training=False).numpy(), atol=1e-6, rtol=1e-5)
        for old, new in zip(source.layers, model.layers):
            a, b = old.get_config(), new.get_config()
            if isinstance(old, keras.layers.Dropout) and "dropout" in spec:
                a["rate"] = spec["dropout"]
            if isinstance(old, keras.layers.Activation) and "conv_activation" in spec:
                # Az egyedi leaky függvény regisztrált mentési azonosítóval rendelkezik.
                if spec["conv_activation"] == "leaky_relu_01":
                    np.testing.assert_allclose(new(tf.constant([-2., 0., 2.])).numpy(), [-.2, 0., 2.])
                    a["activation"] = b["activation"]
                else:
                    a["activation"] = spec["conv_activation"]
            if old.name == "embedding" and "embedding_activation" in spec:
                a["activation"] = spec["embedding_activation"]
            assert a == b, (name, old.name)
        assert np.isclose(float(model.optimizer.learning_rate.numpy()), .0001)
        assert int(model.optimizer.iterations.numpy()) == 0
        keras.utils.set_random_seed(42)
        with tf.GradientTape() as tape:
            predictions = model(x, training=True)
            loss = model.loss(y, predictions)
        gradients = tape.gradient(loss, model.trainable_variables)
        assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients)
        assert any(bool(tf.reduce_any(g != 0)) for g in gradients)
        # A külön modellmásolat BN-frissítései a mentési teszt előtt visszaállnak.
        model.set_weights(initial_weights)
        expected = model(x, training=False).numpy()
        path = destination / f"{name}_fixture.h5"
        model.save(path, include_optimizer=False)
        restored = load_model(path)
        np.testing.assert_allclose(expected, restored(x, training=False).numpy(), atol=1e-6, rtol=1e-5)
        checks[name] = "config, weights, finite gradients and save/reload passed"

    probabilities = tf.constant([[.1, .2, .7]], dtype=tf.float64)
    targets = tf.constant([[0., 0., 1.]], dtype=tf.float64)
    expected = -np.sum(((1 - .05) * targets.numpy() + .05 / 3) * np.log(probabilities.numpy()))
    actual = keras.losses.CategoricalCrossentropy(label_smoothing=.05)(targets, probabilities).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-7)
    checks["label_smoothing_formula"] = "passed"
    # Mesterséges kamera- és objektumadatok modellmentési teszthez; a pontszám nem valódi mérés.
    table = pd.DataFrame({"imageName": ["a", "b", "c", "d"],
                          "object_id": ["A", "A", "B", "B"],
                          "cameraID": ["1", "2", "1", "2"]})
    protocol = {"baseline_sha256": original_hash, "fixture": True}
    tag = hashlib.sha256((ROOT / "experiment_sweep.py").read_bytes()).hexdigest()[:10]
    with tf.device("/CPU:0"):
        image_tensor, labels = tf.constant(images), tf.constant([0, 0, 1, 1])
    with patch.object(keras.Model, "fit", side_effect=AssertionError("Training is forbidden in checks")), redirect_stdout(StringIO()):
        args = (checkpoint, image_tensor, labels, make_dataset(images), RetrievalEvaluator(table),
                destination / tag, "control", 42, 0, protocol)
        first, second = run_trial(*args), run_trial(*args)
    assert first == second and first["optimizer_steps"] == 0
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == original_hash
    checks["zero_epoch_fallback_reuse_and_original_preservation"] = "passed"
    # A mesterséges pontszámok kizárólag az ütemezést tesztelik, elkülönített tesztsorokban.
    calls = []
    def fixture_trial(checkpoint, images, labels, ds, evaluator, root,
                      name, seed, epochs, protocol):
        calls.append((name, seed, epochs))
        scores = {"control": .35, "dropout_01": .351, "dropout_05": .352,
                  "smooth_005": .353}
        return {"name": name, "seed": seed, "mAP": scores.get(name, .34), "fixture": True}
    plan = {"screen_epochs": 5, "confirm_epochs": 10, "confirm_seeds": [42, 43, 44],
            "max_candidates": 2, "min_gain_pp": .05}
    with patch("experiment_sweep.run_trial", side_effect=fixture_trial), redirect_stdout(StringIO()):
        screen, confirm = run_queue(checkpoint, None, None, None, None,
                                    destination / "queue_fixture", {"fixture": True}, plan)
    assert len(screen) == 8 and len(confirm) == 9 and len(calls) == 17
    assert set(confirm.name) == {"control", "smooth_005", "dropout_05"}
    assert all(seed == 42 and epochs == 5 for _, seed, epochs in calls[:8])
    assert all(epochs == 10 for _, _, epochs in calls[8:])
    assert set(confirm.seed) == {42, 43, 44}
    calls.clear()
    with patch("experiment_sweep.run_trial", side_effect=fixture_trial), redirect_stdout(StringIO()):
        _, empty = run_queue(checkpoint, None, None, None, None,
                             destination / "empty_queue_fixture", {"fixture": True},
                             {**plan, "min_gain_pp": 100.})
    assert empty.empty and len(calls) == 8
    checks["bounded_queue_selection_and_confirmation_seeds"] = "passed (synthetic fixture only)"
    checks["training_performed"] = False
    (destination / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return checks


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2))
