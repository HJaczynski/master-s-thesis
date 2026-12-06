"""Accuracy and export for grape students, in the style of the frozen small_detectors_20261018 / p2_eval code.

accuracy: stored frozen images (sha256-checked) -> Ultralytics native predict, square letterbox (rect=False) at
          imgsz S, o2m branch + NMS (nms=True, end2end=False, as the COCO 'native' route and the exported graph),
          conf 0.001, IoU 0.7, max_det 300 (frames carry up to ~48 bunches), FP32 -> COCO rows in stored-image pixels
          -> paper_diagnostics.coco_accuracy (pycocotools, unchanged; COCOeval keeps maxDets 1/10/100 so AP uses the
          top-100 detections per image). AP-small = COCO area < 32^2 in stored-image (1280 long side) pixels, i.e. the
          same object set at every evaluation size. Per-video AP: the same predictions restricted to one video's ids.
export:   models.export_model contract (opset 18, nms=True, end2end=False, conf .001, iou .7, one OnnxSlim pass via
          test_trt_simplified.simplify, static [1,3,S,S]) except max_det 300.
onnx check: ORT FP32 CPU on the exported graph (Ultralytics LetterBox, auto=False) vs native AP on one split.
"""
from __future__ import annotations
import gzip
from pathlib import Path

from grape_common import read, write, sha, data_dir

YOLO_DIR = None


def split_images(cfg, split):
    """[(image_id, path, sha256, video)] in COCO-id order, sha-checked against the study label index."""
    gt = read(data_dir(cfg) / f'gt-{split}.json')
    index = read(data_dir(cfg) / f'labels-index-{split}.json')['splits'][split]
    root = Path(cfg['grape_data']) / 'yolo' / 'images' / split
    return gt, [(im['id'], root / im['file_name'], index[im['file_name']]['sha256'], im['video']) for im in gt['images']]


def load_bgr(path, expected_sha):
    import cv2
    import numpy as np
    data = Path(path).read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f'Image changed: {path}')
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable image {path}')
    return image


def rows_from_xyxy(data, image_id, max_det):
    import numpy as np
    rows = []
    for x1, y1, x2, y2, score, label in data:
        if not np.isfinite([x1, y1, x2, y2, score, label]).all() or label != 0 or not 0 <= score <= 1:
            raise ValueError('Invalid detector output')
        if x2 > x1 and y2 > y1:
            rows.append({'image_id': image_id, 'category_id': 1, 'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': score})
    if len(rows) > max_det:
        raise ValueError('More detections than max_det')
    return rows


class NativePredictor:
    def __init__(self, path, size, device, ev):
        from ultralytics import YOLO
        self.model, self.size, self.device, self.ev = YOLO(str(path)), int(size), device, ev
        if int(self.model.model.model[-1].nc) != 1:
            raise ValueError('Not a single-class model')

    def __call__(self, image, image_id):
        import torch
        ev = self.ev
        with torch.inference_mode():
            result = self.model.predict(image, imgsz=self.size, batch=1, rect=False, device=self.device,
                                        conf=ev['conf'], iou=ev['iou'], max_det=ev['max_det'], nms=True,
                                        end2end=False, verbose=False, save=False, quantize=32)[0]
        return rows_from_xyxy(result.boxes.data.cpu().tolist(), image_id, ev['max_det'])


class OnnxPredictor:
    def __init__(self, path, size, threads, ev):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        self.size, self.ev = int(size), ev

    def __call__(self, image, image_id):
        import numpy as np
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import ops
        s = self.size
        boxed = LetterBox((s, s), auto=False, stride=32)(image=image)
        tensor = np.ascontiguousarray(boxed[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input: tensor})[0][0]  # [max_det, 6] x1 y1 x2 y2 score class
        out = out[out[:, 4] >= self.ev['conf']]
        if len(out):
            boxes = ops.scale_boxes((s, s), torch.from_numpy(out[:, :4].copy()), image.shape[:2]).numpy()
            out = np.concatenate([boxes, out[:, 4:6]], 1)
        return rows_from_xyxy(out.tolist(), image_id, self.ev['max_det'])


def score(gt, predictions, ids):
    from paper_diagnostics import coco_accuracy
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return coco_accuracy(gt, predictions, ids)


def save_predictions(path, predictions):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        f.write('image_id\tx\ty\tw\th\tscore\n')
        for p in predictions:
            x, y, w, h = p['bbox']
            f.write(f"{p['image_id']}\t{x:.2f}\t{y:.2f}\t{w:.2f}\t{h:.2f}\t{p['score']:.5f}\n")


def evaluate(cfg, protocol, checkpoint, splits, sizes, work, device, predictor_factory=None, per_video=None):
    """AP table {split: {size: {metrics, per_video?}}} for one checkpoint; predictions saved as TSV.gz."""
    ev = protocol['evaluation']
    per_video = set(ev['per_video_splits'] if per_video is None else per_video)
    work = Path(work)
    result, files = {}, {}
    loaded = {split: split_images(cfg, split) for split in splits}
    for size in sizes:
        predictor = (predictor_factory or (lambda s: NativePredictor(checkpoint, s, device, ev)))(size)
        for split in splits:
            gt, items = loaded[split]
            predictions = []
            for image_id, path, digest, _ in items:
                predictions.extend(predictor(load_bgr(path, digest), image_id))
            ids = [i for i, *_ in items]
            entry = {'metrics': score(gt, predictions, ids), 'images': len(ids), 'detections': len(predictions)}
            if split in per_video:
                videos = {}
                for image_id, _, _, video in items:
                    videos.setdefault(video, []).append(image_id)
                keep = {v: set(i) for v, i in videos.items()}
                entry['per_video'] = {}
                for video, vid_ids in sorted(videos.items()):
                    sub = {**gt, 'images': [im for im in gt['images'] if im['id'] in keep[video]],
                           'annotations': [a for a in gt['annotations'] if a['image_id'] in keep[video]]}
                    m = score(sub, [p for p in predictions if p['image_id'] in keep[video]], vid_ids)
                    entry['per_video'][video] = {'AP': m['AP'], 'AP50': m['AP50'], 'APsmall': m['APsmall'],
                                                 'images': len(vid_ids), 'boxes': len(sub['annotations'])}
            name = work / f'pred-{split}-{size}.tsv.gz'
            save_predictions(name, predictions)
            files[f'{split}-{size}'] = str(name)
            result.setdefault(split, {})[str(size)] = entry
            print(f"eval {split}@{size}: AP {100 * entry['metrics']['AP']:.2f} AP50 {100 * entry['metrics']['AP50']:.2f}"
                  f" APs {100 * entry['metrics']['APsmall']:.2f}", flush=True)
    return {'results': result, 'prediction_files': files, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
            'contract': {k: ev[k] for k in ('conf', 'iou', 'max_det')} | {'letterbox': 'square, rect=False',
                                                                       'route': 'native o2m + NMS (nms=True, end2end=False)',
                                                                       'cocoeval_maxDets': [1, 10, 100]}}


def export(protocol, checkpoint, sizes, work):
    import shutil
    import onnx
    from ultralytics import YOLO
    from test_trt_simplified import simplify
    ex = protocol['export']
    work = Path(work)
    graphs = {}
    for size in sizes:
        sub = work / str(size)
        sub.mkdir(parents=True)
        local = sub / Path(checkpoint).name
        shutil.copy2(checkpoint, local)
        model = YOLO(str(local))
        original = Path(model.export(format='onnx', device='cpu', imgsz=int(size), batch=1, dynamic=False,
                                     simplify=False, opset=ex['opset'], nms=True, end2end=False, conf=ex['conf'],
                                     iou=ex['iou'], max_det=ex['max_det'], quantize=32))
        path = sub / 'model.onnx'
        simplify(original, path)
        graph = onnx.load(str(path))
        onnx.checker.check_model(graph)
        dims = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
        out_dims = [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
        if len(graph.graph.input) != 1 or dims != [1, 3, int(size), int(size)]:
            raise ValueError('Export input contract failed')
        if out_dims[:2] != [1, ex['max_det']] or out_dims[-1] != 6:
            raise ValueError(f'Export output contract failed: {out_dims}')
        graphs[str(size)] = {'graph': str(path), 'graph_sha256': sha(path), 'bytes': path.stat().st_size,
                             'unsimplified_sha256': sha(original), 'output_shape': out_dims,
                             'opset': graph.opset_import[0].version}
        original.unlink()
        local.unlink()
    return {'graphs': graphs, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
            'contract': {k: ex[k] for k in ('opset', 'conf', 'iou', 'max_det')} | {'nms': True, 'end2end': False,
                                                                                 'simplifier': 'OnnxSlim (one pass)'}}
