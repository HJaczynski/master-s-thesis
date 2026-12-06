"""Shared, independently testable metrics for the paper-inspired experiments."""
import json
import math
from pathlib import Path

from run_baselines import digest, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_fixture(inputs, images, count):
    manifest = read(inputs / 'development-1000.json')
    calibration = read(inputs / 'calibration-500.json')
    report = read(inputs / 'image-report.json')
    annotations = read(inputs / 'instances_development.json')
    if manifest['source'] != 'train2017' or manifest['split'] != 'development':
        raise ValueError('Only frozen train2017 development data is allowed')
    ids = [x['id'] for x in manifest['images']]
    if len(ids) != 1000 or len(set(ids)) != 1000 or not 1 <= count <= 1000:
        raise ValueError('Invalid development manifest/count')
    if set(ids) & {x['id'] for x in calibration['images']}:
        raise ValueError('Calibration/development overlap')
    if set(ids) != {x['id'] for x in annotations['images']}:
        raise ValueError('Annotation membership differs')
    if not report.get('complete') or report.get('failures'):
        raise ValueError('Image preparation did not pass')
    if digest(inputs / 'instances_development.json') != report['subsets']['development']['sha256']:
        raise ValueError('Annotations changed')
    preflight = read(inputs / 'preflight.json')
    if preflight['status'] != 'passed' or digest(inputs / 'image-report.json') != preflight['image_report_sha256']:
        raise ValueError('Preflight/report mismatch')
    for label, size in [('development', 1000), ('calibration', 500)]:
        if digest(inputs / f'{label}-{size}.json') != preflight['frozen_manifests'][label]['sha256']:
            raise ValueError('Frozen manifest changed')
    hashes = {x['id']: x['sha256'] for x in report['images']}
    selected = manifest['images'][:count]
    for item in selected:
        if item['file_name'] != f"{item['id']:012d}.jpg" or digest(images / item['file_name']) != hashes[item['id']]:
            raise ValueError(f"Image changed: {item['id']}")
    return selected, annotations


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0., min(ax + aw, bx + bw) - max(ax, bx)) * max(0., min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.


def match_detections(reference, candidate, threshold=.5):
    """Deterministic class-aware greedy highest-IoU matching, not COCO AP."""
    pairs = []
    for i, a in enumerate(reference):
        for j, b in enumerate(candidate):
            if a['category_id'] == b['category_id']:
                overlap = iou_xywh(a['bbox'], b['bbox'])
                if overlap >= threshold:
                    pairs.append((-overlap, i, j))
    used_a, used_b, matches = set(), set(), []
    for negative_iou, i, j in sorted(pairs):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append({'reference': i, 'candidate': j, 'iou': -negative_iou,
                            'score_delta': candidate[j].get('score', 0.) - reference[i].get('score', 0.)})
    return {'matches': matches, 'unmatched_reference': sorted(set(range(len(reference))) - used_a),
            'unmatched_candidate': sorted(set(range(len(candidate))) - used_b)}


def object_recall(annotations, predictions, score_threshold=.25):
    """Fixed-threshold diagnostic recall; crowd GT excluded, not COCO AR."""
    gt = [x for x in annotations if not x.get('iscrowd') and not x.get('ignore')]
    pred = [x for x in predictions if x['score'] >= score_threshold]
    matched = {x['reference'] for x in match_detections(gt, pred)['matches']}
    sizes = {'all': [], 'small': [], 'medium': [], 'large': []}
    for i, item in enumerate(gt):
        area = item.get('area', item['bbox'][2] * item['bbox'][3])
        size = 'small' if area < 32 ** 2 else 'medium' if area < 96 ** 2 else 'large'
        sizes['all'].append(i)
        sizes[size].append(i)
    return {size: {'objects': len(indices), 'matched': sum(i in matched for i in indices),
                   'recall': sum(i in matched for i in indices) / len(indices) if indices else None}
            for size, indices in sizes.items()}


def letterbox_geometry(width, height):
    gain = min(640 / width, 640 / height)
    new_w, new_h = round(width * gain), round(height * gain)
    return gain, round((640 - new_w) / 2 - .1), round((640 - new_h) / 2 - .1), new_w, new_h


def spatial_maps(features, width, height, boxes):
    import numpy as np
    if features.ndim != 4 or features.shape[0] != 1 or not np.isfinite(features).all():
        raise ValueError('Expected finite batch-one spatial features')
    signal = np.abs(features[0].astype(np.float64)).sum(axis=0)
    h, w = signal.shape
    gain, left, top, new_w, new_h = letterbox_geometry(width, height)
    xs = (np.arange(w) + .5) * 640 / w
    ys = (np.arange(h) + .5) * 640 / h
    valid = (ys[:, None] >= top) & (ys[:, None] < top + new_h) & (xs[None, :] >= left) & (xs[None, :] < left + new_w)
    object_mask = np.zeros((h, w), dtype=bool)
    for x, y, bw, bh in boxes:
        object_mask |= ((xs[None, :] >= left + x * gain) & (xs[None, :] < left + (x + bw) * gain)
                        & (ys[:, None] >= top + y * gain) & (ys[:, None] < top + (y + bh) * gain))
    signal *= valid
    mass = float(signal.sum())
    norm = signal / mass if mass else np.zeros_like(signal)
    return norm, {'total_abs_activation': mass, 'empty': mass == 0,
                  'object_mass': float(norm[object_mask & valid].sum()) if mass else None,
                  'object_cell_fraction': float((object_mask & valid).sum() / max(1, valid.sum()))}


def map_difference(a, b):
    import numpy as np
    if a.shape != b.shape:
        raise ValueError('Spatial shapes differ')
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {'cosine': float(np.sum(a * b) / denom) if denom else None,
            'normalized_l1': float(np.abs(a - b).sum()) if denom else None}


def coco_accuracy(annotations, predictions, ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    coco = COCO()
    coco.dataset = dict(annotations, info=annotations.get('info', {}))
    coco.createIndex()
    if predictions:
        result = coco.loadRes(predictions)
    else:
        result = COCO()
        result.dataset = {'images': annotations['images'], 'categories': annotations['categories'], 'annotations': []}
        result.createIndex()
    evaluator = COCOeval(coco, result, 'bbox')
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return dict(zip(('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge', 'AR1', 'AR10', 'AR100', 'ARsmall', 'ARmedium', 'ARlarge'), map(float, evaluator.stats)))


def finite_prediction_rows(rows, allowed_ids, categories):
    for row in rows:
        if row['image_id'] not in allowed_ids or row['category_id'] not in categories:
            raise ValueError('Unexpected prediction image or category')
        if len(row['bbox']) != 4 or not all(math.isfinite(v) for v in [*row['bbox'], row['score']]):
            raise ValueError('Nonfinite/malformed prediction')
        if min(row['bbox'][2:]) < 0 or not 0 <= row['score'] <= 1:
            raise ValueError('Invalid box/score')


def write_summary(path, value):
    """Atomic progress update with strict JSON (no NaN/Infinity)."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
