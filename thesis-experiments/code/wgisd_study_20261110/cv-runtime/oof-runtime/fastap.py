"""Fast COCO-style box AP (area 'all', maxDets 100, IoU 0.50:0.05:0.95, 101 recall points) for paired image bootstrap.
Per-image matching follows pycocotools COCOeval.evaluateImg (score-sorted detections, greedy best-IoU unmatched ground truth,
IoU >= threshold); accumulation follows COCOeval.accumulate. Exactness is checked against pycocotools on the full set by the caller."""
import numpy as np

THR = np.linspace(.5, .95, 10); REC = np.linspace(0, 1, 101)


def iou_matrix(d, g):
    d = np.asarray(d, float).reshape(-1, 4); g = np.asarray(g, float).reshape(-1, 4)
    if not len(d) or not len(g): return np.zeros((len(d), len(g)))
    x1 = np.maximum(d[:, None, 0], g[None, :, 0]); y1 = np.maximum(d[:, None, 1], g[None, :, 1])
    x2 = np.minimum(d[:, None, 0] + d[:, None, 2], g[None, :, 0] + g[None, :, 2]); y2 = np.minimum(d[:, None, 1] + d[:, None, 3], g[None, :, 1] + g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = (d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0)


def image_tables(gt, predictions, max_det=100):
    """{image_id: (scores[n], tp[n, 10] bool, n_gt)} in the image order of gt['images']."""
    by_img_g = {}; by_img_d = {}
    for a in gt['annotations']: by_img_g.setdefault(a['image_id'], []).append(a['bbox'])
    for p in predictions: by_img_d.setdefault(p['image_id'], []).append((p['score'], p['bbox']))
    out = {}
    for im in gt['images']:
        i = im['id']; g = by_img_g.get(i, []); d = by_img_d.get(i, [])
        scores = np.array([s for s, _ in d], float); order = np.argsort(-scores, kind='mergesort')[:max_det]
        scores = scores[order]; boxes = [d[k][1] for k in order]
        ious = iou_matrix(boxes, g); tp = np.zeros((len(boxes), len(THR)), bool)
        for t, thr in enumerate(THR):
            taken = np.zeros(len(g), bool)
            for k in range(len(boxes)):
                best, m = min(thr, 1 - 1e-10), -1
                for j in range(len(g)):
                    if taken[j] or ious[k, j] < best: continue
                    best, m = ious[k, j], j
                if m >= 0: taken[m] = True; tp[k, t] = True
        out[i] = (scores, tp, len(g))
    return out


def ap_from(tables, image_ids):
    """COCO AP over the multiset image_ids (repeats allowed: bootstrap)."""
    parts = [tables[i] for i in image_ids]
    n_gt = sum(p[2] for p in parts)
    if n_gt == 0: return float('nan')
    scores = np.concatenate([p[0] for p in parts]); tp = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, len(THR)), bool)
    if not len(scores): return 0.0
    order = np.argsort(-scores, kind='mergesort'); tp = tp[order]
    tps = np.cumsum(tp, 0).astype(float); fps = np.cumsum(~tp, 0).astype(float)
    rc = tps / n_gt; pr = tps / np.maximum(tps + fps, np.spacing(1))
    q = np.zeros((len(THR), len(REC)))
    for t in range(len(THR)):
        p = np.maximum.accumulate(pr[::-1, t])[::-1]
        idx = np.searchsorted(rc[:, t], REC, side='left'); ok = idx < len(p)
        q[t, ok] = p[idx[ok]]
    return float(q.mean())
