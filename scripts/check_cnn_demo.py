"""Check the exported demo against the saved model's validation measurement."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cnn_demo import MODEL

html = (ROOT / 'outputs/cnn_demo/index.html').read_text(encoding='utf-8')
data = json.loads(html.split('const D=', 1)[1].split(', R=D.rows', 1)[0])
reference = json.loads(MODEL.with_name('result.json').read_text())
for metric in ('mAP', 'rank1', 'rank5'):
    assert abs(data['metrics'][metric] - reference[metric]) < 1e-6, metric
rows = data['rows']
features = np.asarray(data['features'], dtype=np.float32)
similarities = features @ features.T
assert len(rows) == 1637
assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
for i, row in enumerate(rows):
    expected = sorted((j for j, other in enumerate(rows) if other['camera'] != row['camera']),
                      key=lambda j: rows[j]['name'])
    scores = similarities[i, expected]
    order = np.argsort(-scores, kind='stable')
    ranked = np.asarray(expected)[order]
    assert row['top'] == ranked[:5].tolist()
    assert np.allclose(row['scores'], scores[order[:5]], atol=1e-6)
    positives = [k for k, j in enumerate(ranked) if rows[j]['identity'] == row['identity']]
    assert row['position'] == (positives[0]+1 if positives else None)
    assert row['positive'] == (int(ranked[positives[0]]) if positives else None)
assert any(row['position'] == 1 for row in rows)
assert any(row['position'] is not None and row['position'] > 1 for row in rows)
assert any(row['position'] is None for row in rows)
print('PASS: saved metrics, all rankings, pair similarities, positive matches and unpaired queries.')
