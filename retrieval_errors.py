"""Elkülönített adatok visszakeresési diagnosztikája, tanítás és automatikus címkemódosítás nélkül."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras

from reid_utils import extract_features


def image_metadata(table, data_dir):
    rows = []
    for row in table.itertuples(index=False):
        with Image.open(Path(data_dir) / row.image_path) as image:
            width, height = image.size
        rows.append({"width": width, "height": height,
                     "min_side": min(width, height),
                     "aspect_occupancy": min(width, height) / max(width, height)})
    return pd.DataFrame(rows)


def analyze(checkpoint, table, images, val_ds, evaluator, metadata, directory, input_key):
    """Minden érvényes lekérdezés és hibás első találat exportálása stabil rangsorral."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    assert len(table) == len(images) == len(metadata)
    signature = {"model_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                 "manifest_sha256": hashlib.sha256(table.to_csv(index=False).encode()).hexdigest(),
                 "input_key": input_key,
                 "retrieval_sha256": hashlib.sha256(Path(__file__).with_name("reid_utils.py").read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    cache = directory / f"features_{key}.npy"
    if cache.exists():
        features = np.load(cache, allow_pickle=False)
    else:
        model = keras.models.load_model(checkpoint, compile=False)
        extractor = keras.Model(model.inputs, model.get_layer("embedding").output)
        features = extract_features(extractor, val_ds)
        temporary = cache.with_suffix(".partial.npy")
        np.save(temporary, features)
        temporary.replace(cache)
    metrics, per_query = evaluator.evaluate(features)
    normalized, _ = evaluator.normalize(features)
    similarities = normalized @ normalized.T
    details = []
    for query in evaluator.eligible:
        ranked, scores = evaluator.rank(normalized, int(query), similarities)
        correct = evaluator.ids[ranked] == evaluator.ids[query]
        positive_position = int(np.flatnonzero(correct)[0])
        top, positive = int(ranked[0]), int(ranked[positive_position])
        assert evaluator.cameras[top] != evaluator.cameras[query]
        assert evaluator.cameras[positive] != evaluator.cameras[query]
        assert evaluator.ids[positive] == evaluator.ids[query]
        details.append({"query_index": int(query), "top1_index": top,
                        "positive_index": positive, "first_positive_rank": positive_position + 1,
                        "top1_image": evaluator.names[top], "top1_object_id": evaluator.ids[top],
                        "top1_category": table.iloc[top].category,
                        "top1_similarity": float(scores[0]),
                        "first_positive_similarity": float(scores[positive_position]),
                        "different_category": table.iloc[top].category != table.iloc[query].category,
                        **metadata.iloc[query].to_dict()})
    queries = per_query.merge(pd.DataFrame(details), on="query_index", validate="one_to_one")
    queries["size_group"] = pd.cut(queries.min_side, [0, 24, 48, np.inf],
                                    right=False, labels=["under 24px", "24-47px", "48px or more"])
    errors = queries[~queries.rank1].copy()
    assert (errors.first_positive_rank > 1).all()
    assert (queries.loc[queries.rank1, "first_positive_rank"] == 1).all()
    queries.to_csv(directory / "all_queries.csv", index=False)
    errors.to_csv(directory / "wrong_top1.csv", index=False)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (directory / "provenance.json").write_text(json.dumps(signature, indent=2), encoding="utf-8")
    for name in ["category", "cameraID", "size_group"]:
        summary = queries.groupby(name, observed=True).agg(
            queries=("rank1", "size"), rank1=("rank1", "mean"),
            mAP=("average_precision", "mean"),
            mean_first_positive_rank=("first_positive_rank", "mean"))
        summary.to_csv(directory / f"by_{name}.csv")
    queries.groupby("object_id").agg(queries=("rank1", "size"),
                                      rank1=("rank1", "mean"),
                                      mAP=("average_precision", "mean")).sort_values("mAP").to_csv(
                                          directory / "by_identity.csv")
    category = queries.groupby("category").agg(rank1=("rank1", "mean"), mAP=("average_precision", "mean"))
    ax = (category * 100).plot.bar(figsize=(8, 4), rot=15)
    ax.set(title="Validation retrieval by category", ylabel="Score (%)")
    ax.figure.tight_layout()
    ax.figure.savefig(directory / "category_scores.png", dpi=150)
    plt.close(ax.figure)
    error_examples(errors, table, images, directory / "wrong_examples.png")
    return metrics, queries, errors


def error_examples(errors, table, images, path):
    if errors.empty:
        return
    # Kategóriánként egy hibás találat szemléltetése; ez önmagában nem bizonyít címkézési hibát.
    examples = errors.sort_values(["first_positive_rank", "imageName"], ascending=[False, True])
    examples = examples.groupby("category", sort=True).head(1)
    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.1 * len(examples)), squeeze=False)
    for row_axes, row in zip(axes, examples.itertuples(index=False)):
        items = [(int(row.query_index), "Query"), (int(row.top1_index), "Wrong top-1"),
                 (int(row.positive_index), f"First correct: rank {row.first_positive_rank}")]
        for ax, (index, label) in zip(row_axes, items):
            item = table.iloc[index]
            ax.imshow(images[index])
            ax.set_title(f"{label}\n{item.category} | ID {item.object_id} | {item.cameraID}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
