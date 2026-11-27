"""A visszakeresési szabályok ellenőrzése és az ismételt képelőkészítés külön sebességmérése."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from PIL import Image
from reid_utils import RetrievalEvaluator, average_precision, resize_with_padding

assert np.isclose(average_precision([True, False, True]), 5 / 6)
toy = pd.DataFrame({"imageName": ["a", "b", "c", "d"],
                    "object_id": ["A", "A", "B", "C"],
                    "cameraID": ["1", "2", "2", "1"]})
evaluator = RetrievalEvaluator(toy)
metrics, _ = evaluator.evaluate(np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype="float32"))
assert metrics["rank1"] == 1 and metrics["mAP"] == 1 and metrics["skipped_queries"] == 2
normalized, _ = evaluator.normalize(np.ones((4, 2), dtype="float32"))
ranked, _ = evaluator.rank(normalized, 1)
assert toy.iloc[ranked].imageName.tolist() == ["a", "d"]

original = ROOT / "outputs/milestone2"
manifest = pd.read_csv(original / "validation_feature_manifest.csv", dtype=str)
features = np.load(original / "validation_features.npy")
metrics, _ = RetrievalEvaluator(manifest).evaluate(features)
old = pd.read_csv(original / "validation_metrics.csv").iloc[0]
for key in ("rank1", "rank5", "mAP"):
    assert abs(metrics[key] - old[key]) < 0.002
assert metrics["evaluated_queries"] == 1613 and metrics["skipped_queries"] == 24

runs = list((ROOT / "outputs/milestone2_improved").glob("*/config.json"))
run_dir = max(runs, key=lambda p: p.stat().st_mtime).parent
config = json.loads((run_dir / "config.json").read_text())
cached = np.load(ROOT / "outputs/image_cache" / config["cache_files"][0], mmap_mode="r")
table = pd.read_csv(ROOT / "outputs/milestone1/train.csv", dtype=str).iloc[:512]
data_dir = ROOT / "data/urban-elements-re-id-challenge-2026/Urban2026"


def legacy():
    batches = []
    for start in range(0, len(table), 32):
        images = []
        for row in table.iloc[start:start + 32].itertuples(index=False):
            with Image.open(data_dir / row.image_path) as image:
                images.append(np.asarray(resize_with_padding(image)).astype("float32") / 255.)
        batches.append(np.stack(images))
    return batches


def cache_path():
    return [cached[start:start + 32].astype("float32") / 255.
            for start in range(0, len(table), 32)]


expected = legacy()
actual = cache_path()
assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
measurements = []
for name, operation in (("JPG decode + resize", legacy), ("Cached uint8 + scale", cache_path)):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        operation()
        times.append(time.perf_counter() - start)
    measurements.append({"method": name, "images": len(table),
                         "median_seconds": float(np.median(times))})
result = {"checks": "passed", "historical_metrics_recomputed": metrics,
          "input_only_benchmark": measurements,
          "scope": "512 images, 3 warm-cache repeats; excludes first cache construction and GPU training"}
(run_dir / "verification_and_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
