"""Exports, native reference accuracy and per-class scoring for cpu-deploy-v2-20261026.

Reuses frozen code by import (module-level imports are standard library only):
  * o2m+NMS graphs (YOLO11s at 640, resolution graphs): small_detectors_20261018.models.export_model, unchanged
    (opset 18, nms=True, end2end=False, conf .001, iou .7, max_det 100, one OnnxSlim pass, [1,3,S,S] contract);
  * YOLO26 one-to-one (NMS-free) graph: the same call with nms=False, end2end=True, and the same
    test_trt_simplified.simplify pass (its metadata check is told to expect nms=False for that one call);
  * native references: models.Predictor('native') (Ultralytics o2m + NMS) and p2_training_20261023.p2_eval.O2OPredictor
    (Ultralytics predict(nms=False) -> end2end one-to-one head);
  * scoring: paper_diagnostics.coco_accuracy (the frozen scorer). Per-class AP comes from a second COCOeval built
    exactly as coco_accuracy builds it; its 12 summary statistics must equal the frozen scorer's (checked).
"""
from __future__ import annotations
import contextlib
import io
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
P2A = RUNTIME / 'p2_training_20261023'
STAT_NAMES = ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge', 'AR1', 'AR10', 'AR100', 'ARsmall', 'ARmedium', 'ARlarge')


# ---------------------------------------------------------------- scoring
def coco_with_classes(annotations, predictions, ids):
    """(stats, per_class) with stats computed exactly as paper_diagnostics.coco_accuracy."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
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
    stats = dict(zip(STAT_NAMES, map(float, evaluator.stats)))
    precision = evaluator.eval['precision']  # [T, R, K, A, M]; area 'all' = 0, maxDets 100 = -1
    names = {c['id']: c.get('name') for c in annotations['categories']}
    keep = set(ids)
    counts = {}
    for a in annotations['annotations']:
        if a['image_id'] in keep and not a.get('iscrowd', 0):
            counts[a['category_id']] = counts.get(a['category_id'], 0) + 1
    per_class = {}
    for k, cat in enumerate(evaluator.params.catIds):
        p = precision[:, :, k, 0, -1]
        p50 = precision[0, :, k, 0, -1]
        valid, valid50 = p[p > -1], p50[p50 > -1]
        per_class[str(cat)] = {'name': names.get(cat), 'AP': float(valid.mean()) if valid.size else None,
                               'AP50': float(valid50.mean()) if valid50.size else None,
                               'gt_instances': int(counts.get(cat, 0))}
    return stats, per_class


def score(annotations, predictions, ids):
    """Frozen scorer + per-class table; raises if the two COCOeval runs disagree."""
    from paper_diagnostics import coco_accuracy
    with contextlib.redirect_stdout(io.StringIO()):
        frozen = coco_accuracy(annotations, predictions, ids)
    stats, per_class = coco_with_classes(annotations, predictions, ids)
    if stats != frozen:
        raise ValueError(f'Per-class COCOeval differs from the frozen scorer: {stats} != {frozen}')
    return frozen, per_class


# ---------------------------------------------------------------- exports
def export_o2m(case, checkpoint, work):
    """Frozen small_detectors export (embedded NMS) at case['size']."""
    from models import export_model
    from study_common import sha
    value = export_model(case, Path(checkpoint), Path(work))
    value.update(graph_sha256=sha(value['graph']), checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                 size=case['size'], contract={'opset': 18, 'nms': True, 'end2end': False, 'conf': .001, 'iou': .7,
                                              'max_det': 100, 'simplify': 'test_trt_simplified.simplify'})
    return value


def export_e2e(case, checkpoint, work):
    """YOLO26 one-to-one head export: export_model's call with nms=False, end2end=True; same OnnxSlim pass."""
    import onnx
    from onnx import numpy_helper
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from study_common import sha
    import run_tensorrt
    import test_trt_simplified
    work = Path(work)
    local = work / Path(checkpoint).name
    shutil.copy2(checkpoint, local)
    model = YOLO(str(local))
    head = model.model.model[-1]
    if getattr(head, 'one2one_cv2', None) is None:
        raise ValueError('Checkpoint has no one-to-one head; the end2end arm applies to YOLO26 only')
    precision = {'quantize': 32} if 'quantize' in DEFAULT_CFG_DICT else {'half': False}
    original = Path(model.export(format='onnx', device='cpu', imgsz=case['size'], batch=1, dynamic=False, simplify=False,
                                 opset=18, nms=False, end2end=True, conf=.001, iou=.7, max_det=100, **precision))
    path = work / 'model.onnx'
    saved = run_tensorrt.EXPORT_NMS
    run_tensorrt.EXPORT_NMS = False  # the frozen simplify() checks metadata args.nms against this module constant
    try:
        test_trt_simplified.simplify(original, path)
    finally:
        run_tensorrt.EXPORT_NMS = saved
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    metadata = run_tensorrt.decode_metadata({p.key: p.value for p in graph.metadata_props})
    if metadata.get('end2end') is not True or metadata['args'].get('nms') is not False:
        raise ValueError(f"Export is not the end2end/NMS-free graph: end2end={metadata.get('end2end')} nms={metadata['args'].get('nms')}")
    ops = {n.op_type for n in graph.graph.node}
    if 'NonMaxSuppression' in ops:
        raise ValueError('end2end graph still contains NonMaxSuppression')
    dims = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
    out = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in graph.graph.output]
    if len(graph.graph.input) != 1 or dims != [1, 3, case['size'], case['size']]:
        raise ValueError('Export input contract failed')
    if len(out) != 1 or len(out[0]) != 3 or out[0][0] != 1 or out[0][2] != 6 or out[0][1] > 100:
        raise ValueError(f'Expected one [1,N<=100,6] output, got {out}')
    return {'graph': str(path), 'graph_sha256': sha(path), 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
            'checkpoint_parameters': sum(p.numel() for p in model.model.parameters()),
            'onnx_initializer_elements': sum(numpy_helper.to_array(v).size for v in graph.graph.initializer),
            'bytes': path.stat().st_size, 'shape': dims, 'output_shape': out[0], 'size': case['size'],
            'has_topk': 'TopK' in ops, 'contract': {'opset': 18, 'nms': False, 'end2end': True, 'conf': .001,
                                                     'iou': .7, 'max_det': 100}}


# ---------------------------------------------------------------- native references
def native_accuracy(cfg, case, checkpoint, work, threads, images, route):
    """route 'native' = Ultralytics o2m + NMS (models.Predictor); 'o2o' = NMS-free one-to-one head (P2 O2OPredictor)."""
    import run as base_run
    from models import Predictor
    from study_common import read, write, sha
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    cats = sorted(r['id'] for r in annotations['categories'])
    if route == 'o2o':
        if str(P2A) not in sys.path:
            sys.path.insert(0, str(P2A))
        from p2_eval import O2OPredictor
        predictor = O2OPredictor(case, Path(checkpoint), cats)
    else:
        predictor = Predictor(case, Path(checkpoint), 'native', threads, cats)
    rows, loaded = base_run.images(cfg, 'development', images)
    predictions = []
    for i, (row, image) in enumerate(zip(rows, loaded), 1):
        predictions.extend(predictor(image, row['id']))
        if i % 200 == 0:
            print(f'Native {route} {i}/{len(rows)}', flush=True)
    if not predictions:
        raise ValueError('No detections')
    write(Path(work) / 'predictions.json', predictions)
    metrics, per_class = score(annotations, predictions, [r['id'] for r in rows])
    return {'accuracy': metrics, 'per_class': per_class, 'route': route, 'image_ids': [r['id'] for r in rows],
            'artifact': str(checkpoint), 'artifact_sha256': sha(checkpoint), 'size': case['size'],
            'bytes': Path(checkpoint).stat().st_size}
