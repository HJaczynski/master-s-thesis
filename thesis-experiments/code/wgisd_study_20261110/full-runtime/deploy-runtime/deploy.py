"""WGISD deployment (full-train secondary run; shape-aware CV variant): GPU export with parity gates, CPU calibration, NNCF quantisation and validation-only evaluation.

Adapted from grape_deploy_20261107 (cpu-recovery1b) deploy.py. Differences: four models and declared (tag, size) list,
one process per stage looping over all configurations, BF16 arm, calibration on all 193 training images kept node-local,
and no test access: the index holds only train and val rows. A configuration with a verified passed receipt is skipped on a rerun.
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
from common import ROOT, allocation, config, configs, index, read, sha, tmp_root, write, now


def HW(key):
    """CV variant: export sizes are shape keys (sq640, rect640, sq960, rect960) mapped to (h, w) in config."""
    return tuple(config()['shapes'][key])


def selected(tag):
    receipt = read(ROOT / 'training' / tag / 'receipt.json')
    r = receipt['selected']
    if receipt['status'] != 'passed' or receipt['epochs'] != config()['training_epochs'] or receipt['smoke'] or receipt['tag'] != tag or sha(r['checkpoint']) != r['checkpoint_sha256']:
        raise ValueError(f'Invalid selected checkpoint: {tag}')
    return r


def load_image(row):
    from PIL import Image
    if sha(row['path']) != row['image_sha256']: raise ValueError('Image changed')
    with Image.open(row['path']) as src: image = src.convert('RGB')
    if image.size != (row['width'], row['height']): raise ValueError('Image dimensions differ')
    return image


def save_predictions(path, predictions):
    with gzip.open(path, 'wt') as f: json.dump(predictions, f, allow_nan=False)


def passed(folder, check):
    """True if the folder holds a passed receipt that still verifies; an unfinished folder is an error."""
    folder = Path(folder)
    if not folder.exists(): return False
    receipt = folder / 'receipt.json'
    if not receipt.exists(): raise ValueError(f'Unfinished folder without receipt, inspect before recovery: {folder}')
    r = read(receipt)
    if r.get('status') != 'passed' or not check(r): raise ValueError(f'Receipt does not verify: {folder}')
    print(f'{now()} skip verified {folder}', flush=True)
    return True


def export_all():
    hardware = allocation(gpu=True)
    import cv2, numpy as np, torch, onnx, onnxslim
    import onnxruntime as ort
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    import adapter
    from metrics import report
    torch.set_num_threads(4); cv2.setNumThreads(1)
    limit = config()['parity_max_AP_points']
    val = index()['val']; gt = read(ROOT / 'data' / 'gt-val.json')
    for tag, model, size in configs():
        folder = ROOT / 'exports' / tag / str(size)
        if passed(folder, lambda r: sha(r['onnx']) == r['onnx_sha256']): continue
        print(f'{now()} export {tag} {size}', flush=True)
        record = selected(tag)
        folder.mkdir(parents=True, exist_ok=False)
        work = tmp_root() / f'export-{tag}-{size}'; work.mkdir(parents=True, exist_ok=False)
        checkpoint = work / 'selected.pt'; shutil.copyfile(record['checkpoint'], checkpoint)
        if sha(checkpoint) != record['checkpoint_sha256']: raise ValueError('Checkpoint copy differs')
        predictor = YOLO(str(checkpoint)); predictions = []; input_checks = decoder_checks = 0
        for row in val:
            image = load_image(row)
            try:
                bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
                boxed = LetterBox(HW(size), auto=False, stride=32)(image=bgr)
                reference = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
                if not np.array_equal(reference, adapter.preprocess(image, model, list(HW(size)))): raise ValueError('Input adapter parity failed')
                input_checks += 1
                with torch.inference_mode():
                    result = predictor.predict(bgr, imgsz=HW(size), batch=1, rect=False, device='0', conf=.001, iou=.7, max_det=300,
                                               nms=True, end2end=False, verbose=False, save=False, quantize=32)[0]
                for x1, y1, x2, y2, score, label in result.boxes.data.cpu().tolist():
                    if label != 0 or not np.isfinite([x1, y1, x2, y2, score]).all(): raise ValueError('Invalid native detection')
                    if x2 > x1 and y2 > y1: predictions.append(dict(image_id=row['id'], category_id=1, bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
                # Independent geometric contract including a synthetic edge box.
                H, W = HW(size); out = np.array([[[0., 0., W, H, .9, 0], [W / 4, H / 4, W / 2, H / 2, .5, 0]]], dtype=np.float32)
                boxes = ops.scale_boxes(HW(size), torch.from_numpy(out[0, :, :4].copy()), bgr.shape[:2]).numpy()
                decoded = adapter.prediction_rows([out], model, list(HW(size)), image, row['id'], [1])
                ref = []
                for box, score in zip(boxes, out[0, :, 4]):
                    x1, y1, x2, y2 = map(float, box)
                    if x2 > x1 and y2 > y1: ref.append(dict(image_id=row['id'], category_id=1, bbox=[x1, y1, x2 - x1, y2 - y1], score=float(score)))
                if decoded != ref: raise ValueError('Decoder geometry parity failed')
                decoder_checks += 1
            finally: image.close()
        save_predictions(folder / 'native-val.json.gz', predictions)
        native = report(gt, predictions, max(HW(size))); write(folder / 'native-val.json', native)
        del predictor
        original = Path(YOLO(str(checkpoint)).export(format='onnx', device='cpu', imgsz=list(HW(size)), batch=1, dynamic=False,
                        simplify=False, opset=18, nms=True, end2end=False, conf=.001, iou=.7, max_det=300, quantize=32))
        graph = onnx.load(str(original)); slim = onnxslim.slim(graph)
        for old, new in zip(graph.graph.input, slim.graph.input):
            if old.SerializeToString() != new.SerializeToString(): raise ValueError('Slim input changed')
        for old, new in zip(graph.graph.output, slim.graph.output):
            if old.SerializeToString() != new.SerializeToString(): raise ValueError('Slim output changed')
        onnx.checker.check_model(slim); target = folder / 'model.onnx'; onnx.save(slim, str(target))
        dims = lambda x: [d.dim_value for d in x.type.tensor_type.shape.dim]
        if len(slim.graph.input) != 1 or dims(slim.graph.input[0]) != [1, 3, *HW(size)] or dims(slim.graph.output[0]) != [1, 300, 6]:
            raise ValueError('ONNX shape contract failed')
        options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(target), options, providers=['CPUExecutionProvider']); ort_predictions = []
        for row in val:
            image = load_image(row)
            try:
                out = session.run(None, {session.get_inputs()[0].name: adapter.preprocess(image, model, list(HW(size)))})
                actual = adapter.prediction_rows(out, model, list(HW(size)), image, row['id'], [1])
                values = out[0][0]; values = values[values[:, 4] >= .001]
                boxes = ops.scale_boxes(HW(size), torch.from_numpy(values[:, :4].copy()), (row['height'], row['width'])).numpy()
                reference = []
                for box, v in zip(boxes, values):
                    x1, y1, x2, y2 = map(float, box)
                    if x2 > x1 and y2 > y1: reference.append(dict(image_id=row['id'], category_id=1, bbox=[x1, y1, x2 - x1, y2 - y1], score=float(v[4])))
                reference.sort(key=lambda x: -x['score'])
                if actual != reference: raise ValueError('Actual ONNX decoder parity failed')
                ort_predictions.extend(actual)
            finally: image.close()
        ort_report = report(gt, ort_predictions, max(HW(size))); delta = 100 * abs(ort_report['metrics']['AP'] - native['metrics']['AP'])
        save_predictions(folder / 'onnx-val.json.gz', ort_predictions); write(folder / 'onnx-val.json', ort_report)
        if delta > limit: raise ValueError(f'Native/ONNX AP difference {delta} exceeds {limit} point')
        del session; shutil.rmtree(work)
        write(folder / 'receipt.json', dict(status='passed', tag=tag, model=model, size=size, checkpoint=record, onnx=str(target), onnx_sha256=sha(target),
              input_parity_frames=input_checks, synthetic_decoder_parity_frames=decoder_checks, actual_decoder_parity_frames=len(val),
              native_val_AP=native['metrics']['AP'], onnx_val_AP=ort_report['metrics']['AP'], native_onnx_abs_AP_points=delta, hardware=hardware, finished_at=now()))


def calibration_path(size):
    return tmp_root() / 'calibration' / f'{size}.npy'


def calibrate_all():
    allocation()
    import cv2, numpy as np, adapter
    cv2.setNumThreads(1)
    rows = index()['train']
    for size in sorted({s for _, _, s in configs()}):
        target = calibration_path(size); target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists(): raise ValueError('Calibration file exists in this job directory')
        stored = np.lib.format.open_memmap(target, mode='w+', dtype=np.uint8, shape=(len(rows), 3, *HW(size)))
        for i, row in enumerate(rows):
            image = load_image(row)
            try:
                tensor = adapter.preprocess(image, 'yolo26n', list(HW(size)))
                encoded = np.rint(tensor * 255).astype(np.uint8)
                if not np.array_equal(encoded.astype(np.float32) / 255., tensor): raise ValueError('Calibration encoding parity failed')
                stored[i] = encoded[0]
            finally: image.close()
        stored.flush(); del stored
        digest = sha(target); receipt = ROOT / 'calibration' / f'{size}.json'
        if receipt.exists() and read(receipt)['sha256'] != digest: raise ValueError('Regenerated calibration buffer differs from the recorded one')
        write(receipt, dict(status='passed', size=size, sha256=digest, images=[r['stem'] for r in rows], split=f'full-train training images only ({len(rows)})',
                            encoding='uint8/255', exact_parity_frames=len(rows), storage='node-local, regenerated per job'))
        print(f'{now()} calibration {size} {digest[:12]}', flush=True)


def quantize_all():
    hardware = allocation()
    import numpy as np, openvino as ov, nncf
    from collections import Counter
    import ov_backend
    train = index()['train']; stems = [r['stem'] for r in train]
    for tag, model, size in configs():
        folder = ROOT / 'deployment' / tag / str(size)
        if passed(folder, lambda r: all(sha(folder / n) == v['sha256'] for n, v in r['files'].items())): continue
        print(f'{now()} quantize {tag} {size}', flush=True)
        source = ROOT / 'exports' / tag / str(size); receipt = read(source / 'receipt.json')
        if receipt['status'] != 'passed' or sha(receipt['onnx']) != receipt['onnx_sha256']: raise ValueError('Export identity differs')
        cal = read(ROOT / 'calibration' / f'{size}.json'); path = calibration_path(size)
        if cal['status'] != 'passed' or cal['images'] != stems or sha(path) != cal['sha256']: raise ValueError('Calibration identity differs')
        stored = np.load(path, mmap_mode='r')
        if stored.dtype != np.uint8 or stored.shape != (len(train), 3, *HW(size)): raise ValueError('Calibration shape/encoding differs')
        folder.mkdir(parents=True, exist_ok=False)
        converted = ov_backend.convert(receipt['onnx'], folder / 'fp32.xml')

        def transform(i):
            return np.ascontiguousarray(stored[i:i + 1]).astype(np.float32) / 255.
        ovmodel = ov.Core().read_model(str(folder / 'fp32.xml'))
        quantized = nncf.quantize(ovmodel, nncf.Dataset(list(range(len(train))), transform), preset=nncf.QuantizationPreset.MIXED,
                                  target_device=nncf.TargetDevice.CPU, subset_size=len(train), fast_bias_correction=True)
        ov.save_model(quantized, str(folder / 'int8.xml'), compress_to_fp16=False)
        operations = Counter(op.get_type_name() for op in ov.Core().read_model(str(folder / 'int8.xml')).get_ops())
        if not operations['FakeQuantize']: raise ValueError('No quantization nodes')
        evidence = {}
        for precision, xml, hint in (('fp32', 'fp32.xml', 'f32'), ('bf16', 'fp32.xml', 'bf16'), ('int8', 'int8.xml', 'f32')):
            runner = ov_backend.Runner(str(folder / xml), 4, hint); rt = runner.evidence['runtime']
            if precision == 'int8' and not rt['compute_int8_layers']: raise ValueError('No INT8 execution')
            if precision == 'bf16' and not rt['compute_bf16_layers']: raise ValueError('No BF16 execution')
            if precision == 'fp32' and (rt['compute_int8_layers'] or rt['compute_bf16_layers']): raise ValueError('FP32 fallback to lower precision')
            evidence[precision] = dict(compiled=runner.evidence); del runner
        del stored
        write(folder / 'receipt.json', dict(status='passed', tag=tag, model=model, size=size, hardware=hardware, conversion=converted,
              quantization=f'NNCF MIXED, CPU, {len(train)} full-train training images, fast bias correction, no ignored scope',
              versions=dict(openvino=ov.__version__, nncf=nncf.__version__), operations=dict(operations), execution=evidence,
              files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in folder.iterdir() if p.suffix in ('.xml', '.bin')}, finished_at=now()))


def evaluate_all():
    hardware = allocation()
    import cv2, ov_backend, adapter
    from metrics import report
    cv2.setNumThreads(1)
    limit = config()['parity_max_AP_points']
    val = index()['val']; gt = read(ROOT / 'data' / 'gt-val.json')
    for tag, model, size in configs():
        folder = ROOT / 'deployment' / tag / str(size); receipt = read(folder / 'receipt.json')
        if receipt['status'] != 'passed': raise ValueError('Quantization not passed')
        for precision in config()['precisions']:
            output = folder / precision
            if passed(output, lambda r: r['xml_sha256'] == receipt['files'][('int8' if precision == 'int8' else 'fp32') + '.xml']['sha256']): continue
            name = 'int8' if precision == 'int8' else 'fp32'
            for suffix in ('.xml', '.bin'):
                if sha(folder / (name + suffix)) != receipt['files'][name + suffix]['sha256']: raise ValueError('IR identity differs')
            runner = ov_backend.Runner(str(folder / f'{name}.xml'), 4, 'bf16' if precision == 'bf16' else 'f32'); rt = runner.evidence['runtime']
            if precision == 'int8' and not rt['compute_int8_layers']: raise ValueError('No INT8 execution')
            if precision == 'bf16' and not rt['compute_bf16_layers']: raise ValueError('No BF16 execution')
            if precision == 'fp32' and (rt['compute_int8_layers'] or rt['compute_bf16_layers']): raise ValueError('FP32 fallback to lower precision')
            output.mkdir(exist_ok=False); predictions = []
            for row in val:
                image = load_image(row)
                try: predictions.extend(adapter.prediction_rows(runner(adapter.preprocess(image, model, list(HW(size)))), model, list(HW(size)), image, row['id'], [1]))
                finally: image.close()
            rep = report(gt, predictions, max(HW(size)))
            save_predictions(output / 'val-predictions.json.gz', predictions); write(output / 'val.json', rep)
            native = read(ROOT / 'exports' / tag / str(size) / 'native-val.json')
            delta = 100 * (rep['metrics']['AP'] - native['metrics']['AP'])
            if precision == 'fp32' and abs(delta) > limit: raise ValueError(f'Native/OpenVINO AP difference exceeds {limit} point: {delta}')
            write(output / 'receipt.json', dict(status='passed', tag=tag, model=model, size=size, precision=precision, split='val', hardware=hardware,
                  report=rep, AP_points_vs_native=delta, execution=runner.evidence, xml_sha256=sha(folder / f'{name}.xml'), finished_at=now()))
            print(f'{now()} evaluate {tag} {size} {precision} AP {100 * rep["metrics"]["AP"]:.2f}', flush=True)
            del runner


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['export-all', 'calibrate-all', 'quantize-all', 'evaluate-all']); a = p.parse_args()
    {'export-all': export_all, 'calibrate-all': calibrate_all, 'quantize-all': quantize_all, 'evaluate-all': evaluate_all}[a.mode]()
