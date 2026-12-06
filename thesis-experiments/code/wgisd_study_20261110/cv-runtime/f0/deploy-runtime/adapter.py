"""Single-class grape NMS adapter; letterbox to a square size or an (h, w) shape, max_det 300.

CV variant of deploy-runtime/adapter.py: identical arithmetic for an integer size; for (h, w) the ratio and padding are
computed per axis exactly as Ultralytics LetterBox((h, w), auto=False) does (checked pixel-exactly at export)."""


def _hw(size):
    return (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))

def preprocess(image, model, size):
    import cv2
    import numpy as np
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    H, W = _hw(size)
    h, w = bgr.shape[:2]
    ratio = min(H / h, W / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    dw, dh = (W - new_w) / 2, (H - new_h) / 2
    if (w, h) != (new_w, new_h):
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(bgr, round(dh - .1), round(dh + .1),
                               round(dw - .1), round(dw + .1),
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def prediction_rows(outputs, model, size, image, image_id, categories):
    import numpy as np
    width, height = image.size
    value = np.asarray(outputs[0])
    if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != 6:
        raise ValueError(f'Expected embedded-NMS [1,N,6] output, got {value.shape}')
    boxes, scores, labels = value[0, :, :4].astype(np.float32, copy=True), value[0, :, 4], value[0, :, 5]
    H, W = _hw(size)
    gain = min(H / height, W / width)
    px = round((W - round(width * gain)) / 2 - .1)
    py = round((H - round(height * gain)) / 2 - .1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / gain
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
            raise ValueError('Invalid contiguous YOLO label')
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
