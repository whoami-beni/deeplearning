"""Validation-only visual CNN demonstration; no training or test-set access."""
import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from reid_utils import RetrievalEvaluator, cached_images, extract_features, make_dataset

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'outputs/combined_training/e4ea97debb89_first_longer_linear_study/seed_42/best_model.h5'


def build_demo():
    from tensorflow import keras
    table = pd.read_csv(ROOT / 'outputs/milestone1/validation.csv', dtype=str)
    data = ROOT / 'data/urban-elements-re-id-challenge-2026/Urban2026'
    model = keras.models.load_model(MODEL, compile=False)
    extractor = keras.Model(model.inputs, model.get_layer('embedding').output)
    images, _ = cached_images(table, data, ROOT / 'outputs/image_cache')
    evaluator = RetrievalEvaluator(table)
    features = extract_features(extractor, make_dataset(images))
    normalized, zeros = evaluator.normalize(features)
    if zeros:
        raise ValueError('Zero embedding found; inspect the model before presenting.')
    metrics, per_query = evaluator.evaluate(features)
    similarity = normalized @ normalized.T
    rows = []
    for i, row in table.iterrows():
        ranked, scores = evaluator.rank(normalized, i, similarity)
        correct = table.iloc[ranked].object_id.to_numpy() == row.object_id
        positives = np.flatnonzero(correct)
        with Image.open(data / row.image_path) as original:
            thumb = ImageOps.contain(original.convert('RGB'), (240, 180))
            buffer = io.BytesIO()
            thumb.save(buffer, format='JPEG', quality=80)
        rows.append(dict(name=row.imageName, identity=row.object_id, camera=row.cameraID,
                         category=row.get('category', ''), image=base64.b64encode(buffer.getvalue()).decode(),
                         top=ranked[:5].tolist(), scores=scores[:5].tolist(),
                         positive=int(ranked[positives[0]]) if len(positives) else None,
                         position=int(positives[0]+1) if len(positives) else None))
    payload = json.dumps(dict(rows=rows, features=normalized.tolist(), metrics=metrics), ensure_ascii=True).replace('</', '<\\/')
    template = Path(__file__).with_name('cnn_demo_template.html').read_text(encoding='utf-8')
    html = template.replace('__DATA__', payload)
    destination = ROOT / 'outputs/cnn_demo/index.html'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding='utf-8')
    print(f'Bemutató elkészült: {destination}\nmAP: {metrics["mAP"]:.3%}, Rank-1: {metrics["rank1"]:.3%}')
    return destination, metrics


if __name__ == '__main__':
    build_demo()
