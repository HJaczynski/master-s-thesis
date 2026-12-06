"""Export and accuracy for trained students, reusing the frozen small_detectors_20261018 code unchanged.

export:   small_detectors_20261018.models.export_model (opset 18, nms=True, end2end=False, conf .001, iou .7,
          max_det 100, one OnnxSlim pass, [1,3,S,S] input contract).
accuracy: development images through small_detectors_20261018.run.images (sha-verified loader), predictions
          through models.Predictor ('native' = Ultralytics o2m + NMS, 'onnx' = ORT FP32 CPU), scored by
          paper_diagnostics.coco_accuracy. The NMS-free o2o route (decision Q5, YOLO26 only) uses the same loader,
          row conversion and scorer with predict(nms=False), i.e. AutoBackend(end2end=True): accuracy only.
"""
from __future__ import annotations
from pathlib import Path

from p2_common import read, write, sha


def model_case(cfg, protocol, student):
    return {'id': student, 'model': student, 'target': 'cpu' if str(cfg['device']) == 'cpu' else 'gpu',
            'size': protocol['evaluation']['size']}


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def export(cfg, protocol, student, checkpoint, work):
    from models import export_model
    value = export_model(model_case(cfg, protocol, student), Path(checkpoint), Path(work))
    value.update(graph_sha256=sha(value['graph']), checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                 contract={k: protocol['evaluation'][k] for k in ('opset', 'conf', 'iou', 'max_det')} | {'nms': True, 'end2end': False})
    return value


class O2OPredictor:
    """NMS-free one-to-one head (YOLO26): same geometry and row rules as models.Predictor's native branch."""

    def __init__(self, case, path, categories):
        import torch
        from ultralytics import YOLO
        self.case, self.categories = case, categories
        self.device = 'cuda:0' if case['target'] == 'gpu' else 'cpu'
        self.model = YOLO(str(path))
        if getattr(self.model.model.model[-1], 'one2one_cv2', None) is None:
            raise ValueError('Checkpoint has no one-to-one head')
        self.torch = torch
        self.checked = False

    def __call__(self, image, image_id):
        import numpy as np
        with self.torch.inference_mode():
            result = self.model.predict(image, imgsz=self.case['size'], batch=1, rect=False, device=self.device,
                                        conf=.001, iou=.7, max_det=100, nms=False, verbose=False, save=False,
                                        quantize=32)[0]
        if not self.checked:
            backend = self.model.predictor.model
            if getattr(backend, 'end2end', None) is not True:
                raise ValueError('Predictor did not select the end2end (one-to-one) head')
            self.checked = True
        rows = []
        for x1, y1, x2, y2, score, label in result.boxes.data.cpu().tolist():
            if not np.isfinite([x1, y1, x2, y2, score, label]).all() or label != int(label) or not 0 <= label < 80 or not 0 <= score <= 1:
                raise ValueError('Invalid o2o output')
            if x2 > x1 and y2 > y1:
                rows.append(dict(image_id=image_id, category_id=self.categories[int(label)], bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
        return rows[:100]


def accuracy(cfg, protocol, student, path, route, work):
    """route: native | onnx | o2o-native. Returns receipt fields."""
    import run as base_run
    from models import Predictor
    from paper_diagnostics import coco_accuracy
    ev = protocol['evaluation']
    case = model_case(cfg, protocol, student)
    cats = categories(cfg)
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    if route == 'o2o-native':
        predictor = O2OPredictor(case, path, cats)
    else:
        predictor = Predictor(case, path, 'native' if route == 'native' else 'onnx', ev['threads'], cats)
    rows, loaded = base_run.images(cfg, 'development', ev['images'])
    predictions = []
    for i, (row, image) in enumerate(zip(rows, loaded), 1):
        predictions.extend(predictor(image, row['id']))
        if i % 200 == 0:
            print(f'Accuracy {route} {i}/{len(rows)}', flush=True)
    if not predictions:
        raise ValueError('No detections')
    write(Path(work) / 'predictions.json', predictions)
    metrics = coco_accuracy(annotations, predictions, [r['id'] for r in rows])
    return {'accuracy': metrics, 'route': route, 'backend': 'onnx' if route == 'onnx' else 'native',
            'image_ids': [r['id'] for r in rows], 'artifact': str(path), 'artifact_sha256': sha(path),
            'bytes': Path(path).stat().st_size}
