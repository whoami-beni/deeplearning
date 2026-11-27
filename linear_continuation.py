"""Mentett, lineáris jellemzővektorú modell továbbtanítása a kezdőmodell megőrzésével."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from paired_repro import epoch_dataset, epoch_order
from reid_utils import extract_features


def continue_seed(checkpoint, images, labels, val_ds, evaluator, root, seed, protocol):
    directory = Path(root) / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    settings = {**protocol, "seed": seed}
    result_path = directory / "result.json"
    if result_path.exists():
        assert json.loads((directory / "config.json").read_text()) == settings
        print(f"Reuse completed continuation, seed {seed}")
        return json.loads(result_path.read_text())
    if (directory / "history.csv").exists():
        raise ValueError("Partial continuation found. Use a new RUN_TAG to restart.")
    source = protocol["sources"][str(seed)]
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == source["sha256"]
    (directory / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(checkpoint, compile=False)
    assert model.get_layer("embedding").get_config()["activation"] == "linear"
    model.compile(optimizer=keras.optimizers.Adam(protocol["learning_rate"]),
                  loss="categorical_crossentropy",
                  metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
    initial, _ = evaluator.evaluate(extract_features(extractor, val_ds))
    assert abs(initial["mAP"] - source["mAP"]) < 1e-5
    best_map, best_epoch, wait = initial["mAP"], 0, 0
    best_path = directory / "best_model.h5"
    model.save(best_path, include_optimizer=False)
    keras.utils.set_random_seed(seed)
    history = []
    started = time.perf_counter()
    for epoch in range(protocol["max_extra_epochs"]):
        # A képsorrend és az augmentáció epoch-kulcsai a korábbi 0–9 tartomány után folytatódnak.
        epoch_key = source["best_epoch"] + epoch
        dataset = epoch_dataset(images, labels, seed, epoch_key, True,
                                protocol["batch_size"], int(model.output_shape[-1]))
        values = model.fit(dataset, epochs=1, verbose=0).history
        metrics, _ = evaluator.evaluate(extract_features(extractor, val_ds))
        row = {"extra_epoch": epoch + 1, "epoch_key": epoch_key,
               "loss": float(values["loss"][0]), "accuracy": float(values["accuracy"][0]),
               "val_map": metrics["mAP"], "val_rank1": metrics["rank1"],
               "val_rank5": metrics["rank5"],
               "order_sha256": hashlib.sha256(epoch_order(len(labels), seed, epoch_key).tobytes()).hexdigest()}
        assert np.isfinite([row["loss"], row["accuracy"], row["val_map"]]).all()
        if metrics["mAP"] > best_map:
            best_map, best_epoch, wait = metrics["mAP"], epoch + 1, 0
            model.save(best_path, include_optimizer=False)
        else:
            wait += 1
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"Linear + augmentation | seed {seed} | extra {epoch+1}/{protocol['max_extra_epochs']}"
              f" | mAP {metrics['mAP']:.3%} | best {best_map:.3%}", flush=True)
        if wait >= protocol["patience"]:
            print(f"Early stopping: {wait} epochs without a new best.", flush=True)
            break
    best = keras.models.load_model(best_path, compile=False)
    best_extractor = keras.Model(best.inputs, best.get_layer("embedding").output)
    metrics, per_query = evaluator.evaluate(extract_features(best_extractor, val_ds))
    assert abs(metrics["mAP"] - best_map) < 1e-5
    assert metrics["mAP"] >= initial["mAP"] - 1e-6
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == source["sha256"]
    per_query.to_csv(directory / "validation_per_query.csv", index=False)
    result = {"seed": seed, "initial_mAP": initial["mAP"], **metrics,
              "best_extra_epoch": best_epoch, "epochs_completed": len(history),
              "optimizer_steps": int(model.optimizer.iterations.numpy()),
              "seconds": time.perf_counter() - started}
    assert result["optimizer_steps"] == len(history) * ((len(labels) + protocol["batch_size"] - 1) // protocol["batch_size"])
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
