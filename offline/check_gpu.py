"""Tényleges CUDA-végrehajtás és egy CNN-tanítási lépés ellenőrzése az eszközfelismerés mellett."""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("No GPU detected. Select .venv-gpu and restart the kernel.")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# A kért GPU-műveletek észrevétlen CPU-s végrehajtásának kizárása.
tf.config.set_soft_device_placement(False)
with tf.device("/GPU:0"):
    a = tf.random.normal((256, 256))
    result = tf.matmul(a, a)
    value = float(tf.reduce_sum(result).numpy())
assert "GPU:0" in result.device, result.device
# A Keras adatbetöltése használhat kizárólag CPU-n futó műveleteket; ezek mellett
# a háló tényleges számításának GPU-s elhelyezése külön ellenőrzött.
tf.config.set_soft_device_placement(True)

with tf.device("/GPU:0"):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64, 64, 3)),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu", name="embedding"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(760, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

inputs = tf.random.uniform((32, 64, 64, 3))
predictions = model(inputs, training=False)
assert "GPU:0" in predictions.device, predictions.device
assert "GPU:0" in model.trainable_variables[0].device
loss = float(model.train_on_batch(inputs, tf.range(32)))

# A TF 2.10 hagyományos mentéséhez a HDF5-fájl visszatölthetőségét külön ellenőrizzük.
root = Path(__file__).resolve().parents[1]
out = root / "outputs/gpu_setup"
out.mkdir(parents=True, exist_ok=True)
checkpoint = out / "gpu_smoke_model.h5"
model.save(checkpoint)
restored = tf.keras.models.load_model(checkpoint)
assert restored.output_shape == (None, 760)
report = {
    "tensorflow": tf.__version__,
    "gpu": tf.config.experimental.get_device_details(gpus[0]).get("device_name"),
    "matrix_device": result.device,
    "matrix_sum": value,
    "cnn_training_batch_size": 32,
    "cnn_output_device": predictions.device,
    "cnn_training_loss": loss,
    "hdf5_reload": "passed",
}
(out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
