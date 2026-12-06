"""Deployment adapter with a per-family dispatch on the model name.

YOLO arms: adapter_yolo.py, a byte-identical copy of cv/f0/deploy-runtime/adapter.py (letterbox, embedded NMS), so the reference
graphs are pre- and post-processed exactly as in the YOLO26 CV study.

D-FINE arms (model name starts with 'dfine'): direct OpenCV bilinear resize to (h, w) without letterbox, RGB, scaled to [0, 1],
no mean/std (the stock D-FINE validation transform is Resize + scale). The exported graph returns [1, 300, 6] rows of
x1, y1, x2, y2 in input pixels, score, label; boxes are scaled back per axis. Score floor 0.001, at most 300 rows, as for YOLO.
"""
import adapter_yolo


def _hw(size):
    return (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))


def is_dfine(model):
    return str(model).startswith('dfine')


def preprocess(image, model, size):
    if not is_dfine(model): return adapter_yolo.preprocess(image, model, size)
    import cv2
    import numpy as np
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8: raise ValueError('Expected an RGB uint8 image')
    H, W = _hw(size)
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def prediction_rows(outputs, model, size, image, image_id, categories):
    if not is_dfine(model): return adapter_yolo.prediction_rows(outputs, model, size, image, image_id, categories)
    import numpy as np
    width, height = image.size
    value = np.asarray(outputs[0])
    if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != 6:
        raise ValueError(f'Expected [1,N,6] output, got {value.shape}')
    boxes, scores, labels = value[0, :, :4].astype(np.float32, copy=True), value[0, :, 4], value[0, :, 5]
    H, W = _hw(size)
    boxes[:, [0, 2]] *= width / W
    boxes[:, [1, 3]] *= height / H
    if not all(np.isfinite(v).all() for v in (boxes, scores, labels)):
        raise ValueError('Nonfinite detections')
    if np.any(scores < 0) or np.any(scores > 1) or np.any(labels != labels.astype(int)):
        raise ValueError('Invalid scores/classes')
    rows = []
    for i in np.argsort(-scores, kind='stable'):
        if scores[i] < .001:
            continue
        label = int(labels[i])
        if not label == 0:
            raise ValueError('Invalid class label')
        category = categories[label]
        x1, y1, x2, y2 = boxes[i]
        x1, x2 = max(0., min(width, float(x1))), max(0., min(width, float(x2)))
        y1, y2 = max(0., min(height, float(y1))), max(0., min(height, float(y2)))
        if x2 > x1 and y2 > y1:
            rows.append(dict(image_id=image_id, category_id=category,
                             bbox=[x1, y1, x2-x1, y2-y1], score=float(scores[i])))
        if len(rows) == 300:
            break
    return rows
