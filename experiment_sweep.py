"""Korlátozott keretű, páros továbbtanítási szűrés; az importálás nem indít tanítást."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from paired_repro import epoch_dataset, epoch_order
from reid_utils import extract_features


@keras.utils.register_keras_serializable(package="urban_reid")
def leaky_relu_01(x):
    return tf.nn.leaky_relu(x, alpha=0.1)


VARIANTS = {
    "control": {},
    "dropout_01": {"dropout": 0.1},
    "dropout_05": {"dropout": 0.5},
    "smooth_005": {"label_smoothing": 0.05},
    "conv_leaky": {"conv_activation": "leaky_relu_01"},
    "conv_swish": {"conv_activation": "swish"},
    "embedding_linear": {"embedding_activation": "linear"},
    "embedding_tanh": {"embedding_activation": "tanh"},
}


def load_model(path):
    return keras.models.load_model(path, compile=False,
                                   custom_objects={"leaky_relu_01": leaky_relu_01})


def make_candidate(checkpoint, name, seed):
    """Egyetlen beállítás módosítása az összes tanult súly és BN-állapot megőrzésével."""
    spec = VARIANTS[name]
    keras.utils.set_random_seed(seed)
    source = load_model(checkpoint)

    def clone(layer):
        config = layer.get_config()
        if isinstance(layer, keras.layers.Activation) and "conv_activation" in spec:
            activation = spec["conv_activation"]
            return keras.layers.Activation(
                leaky_relu_01 if activation == "leaky_relu_01" else activation,
                name=layer.name)
        if layer.name == "embedding" and "embedding_activation" in spec:
            config["activation"] = spec["embedding_activation"]
        if isinstance(layer, keras.layers.Dropout) and "dropout" in spec:
            config["rate"] = spec["dropout"]
        return layer.__class__.from_config(config)

    model = keras.models.clone_model(source, clone_function=clone)
    model.set_weights(source.get_weights())
    assert model.count_params() == source.count_params()
    assert len(model.weights) == len(source.weights)
    for original, copied in zip(source.weights, model.weights):
        np.testing.assert_array_equal(original.numpy(), copied.numpy())
    model.compile(optimizer=keras.optimizers.Adam(0.0001),
                  loss=keras.losses.CategoricalCrossentropy(
                      label_smoothing=spec.get("label_smoothing", 0.)),
                  metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    return model


def run_trial(checkpoint, images, labels, val_ds, evaluator, root,
              name, seed, epochs, protocol):
    """Rögzített tanítási keret, megtartott kezdőmodell és kizárólag teljes futások újrafelhasználása."""
    directory = Path(root) / f"seed_{seed}" / name
    directory.mkdir(parents=True, exist_ok=True)
    settings = {**protocol, "name": name, "spec": VARIANTS[name],
                "seed": seed, "epochs": epochs}
    result_path = directory / "result.json"
    if result_path.exists():
        assert json.loads((directory / "config.json").read_text()) == settings
        print(f"Reuse: {name}, seed {seed}", flush=True)
        return json.loads(result_path.read_text())
    if (directory / "history.csv").exists():
        raise ValueError("Partial trial found. Use a new RUN_TAG; partial resume is unsupported.")
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == protocol["baseline_sha256"]
    (directory / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    keras.backend.clear_session()
    model = make_candidate(checkpoint, name, seed)
    extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
    initial, _ = evaluator.evaluate(extract_features(extractor, val_ds))
    best_map, best_epoch = initial["mAP"], 0
    best_path = directory / "best_model.h5"
    model.save(best_path, include_optimizer=False)
    keras.utils.set_random_seed(seed)
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        dataset = epoch_dataset(images, labels, seed, epoch, True, 32,
                                int(model.output_shape[-1]))
        values = model.fit(dataset, epochs=1, verbose=0).history
        metrics, _ = evaluator.evaluate(extract_features(extractor, val_ds))
        row = {"epoch": epoch + 1, "loss": float(values["loss"][0]),
               "accuracy": float(values["accuracy"][0]),
               "val_map": metrics["mAP"], "val_rank1": metrics["rank1"],
               "val_rank5": metrics["rank5"],
               "order_sha256": hashlib.sha256(epoch_order(len(labels), seed, epoch).tobytes()).hexdigest()}
        assert np.isfinite([row["loss"], row["accuracy"], row["val_map"]]).all()
        if metrics["mAP"] > best_map:
            best_map, best_epoch = metrics["mAP"], epoch + 1
            model.save(best_path, include_optimizer=False)
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{name} | seed {seed} | {epoch+1}/{epochs} | mAP {metrics['mAP']:.3%}", flush=True)
    steps = int(model.optimizer.iterations.numpy())
    best = load_model(best_path)
    best_extractor = keras.Model(best.inputs, best.get_layer("embedding").output)
    metrics, per_query = evaluator.evaluate(extract_features(best_extractor, val_ds))
    assert abs(metrics["mAP"] - best_map) < 1e-5
    assert metrics["mAP"] >= initial["mAP"] - 1e-6
    assert steps == epochs * ((len(labels) + 31) // 32)
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == protocol["baseline_sha256"]
    per_query.to_csv(directory / "validation_per_query.csv", index=False)
    result = {"name": name, "seed": seed, "epochs": epochs,
              "initial_mAP": initial["mAP"], **metrics, "best_epoch": best_epoch,
              "optimizer_steps": steps, "seconds": time.perf_counter() - started}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_queue(checkpoint, images, labels, val_ds, evaluator, root, protocol, plan):
    """Egyszeri szűrés, majd az előre rögzített szabály szerint kiválasztott jelöltek összevetése friss kontrollal."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    screened = []
    for name in VARIANTS:
        screened.append(run_trial(checkpoint, images, labels, val_ds, evaluator,
                                   root / "screen", name, 42, plan["screen_epochs"], protocol))
        pd.DataFrame(screened).to_csv(root / "screen_results.csv", index=False)
    screen = pd.DataFrame(screened)
    control_map = float(screen.loc[screen.name == "control", "mAP"].iloc[0])
    selected = screen[(screen.name != "control") &
                      (screen.mAP >= control_map + plan["min_gain_pp"] / 100)]
    selected = selected.sort_values(["mAP", "name"], ascending=[False, True])
    names = selected.name.head(plan["max_candidates"]).tolist()
    (root / "selection.json").write_text(json.dumps({"candidates": names, "plan": plan}, indent=2))
    print("Candidates for confirmation:", names, flush=True)
    confirmed = []
    if names:
        for seed in plan["confirm_seeds"]:
            for name in ["control"] + names:
                confirmed.append(run_trial(checkpoint, images, labels, val_ds, evaluator,
                                           root / "confirm", name, seed,
                                           plan["confirm_epochs"], protocol))
                pd.DataFrame(confirmed).to_csv(root / "confirm_results.csv", index=False)
    return screen, pd.DataFrame(confirmed)
