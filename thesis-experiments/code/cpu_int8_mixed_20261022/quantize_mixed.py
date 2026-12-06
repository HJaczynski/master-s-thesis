"""NNCF static INT8 variants for cpu-int8-mixed-20261022 (runs in the separate NNCF venv).

Modes
  all        NNCF MIXED preset, no ignored scope (same recipe as cpu-runtimes-20261021 ov-int8-all)
  headfloat  every operation under /model.<head>/ excluded (head stays floating; BF16 at runtime)
  aac        nncf.quantize_with_accuracy_control: max absolute AP drop 0.005 (0.5 AP points)
             measured with COCO AP on a 500-image adaptation12000 validation subset (never development1000)
Calibration and validation inputs are exact float32 tensors from small_detectors_20261018.models.preprocess,
stored as uint8 that reproduces them bit-exactly through x.astype(float32)/255.
Requires a Slurm allocation; never run on the Eden login node.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_tensors(np, path, encoding, expected_sha):
    if sha(path) != expected_sha:
        raise SystemExit(f'Tensor file changed: {path}')
    stored = np.load(path, mmap_mode='r')
    if encoding == 'uint8/255':
        if stored.dtype != np.uint8:
            raise SystemExit('Expected uint8 tensors')
        return [np.ascontiguousarray(stored[i:i + 1]).astype(np.float32) / 255. for i in range(stored.shape[0])]
    if stored.dtype != np.float32:
        raise SystemExit('Expected float32 tensors')
    return [np.array(stored[i:i + 1], dtype=np.float32) for i in range(stored.shape[0])]


class Size:
    def __init__(self, width, height):
        self.size = (width, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xml', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--calibration-encoding', choices=['float32', 'uint8/255'], required=True)
    parser.add_argument('--calibration-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=['all', 'headfloat', 'aac'], required=True)
    parser.add_argument('--head-index', type=int)
    parser.add_argument('--subset-size', type=int, required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--expected', required=True)
    parser.add_argument('--validation', help='JSON receipt of the validation stage (aac only)')
    parser.add_argument('--base', help='small_detectors_20261018 directory for prediction_rows (aac only)')
    parser.add_argument('--model', help='model name for prediction_rows (aac only)')
    parser.add_argument('--size', type=int, help='input size (aac only)')
    parser.add_argument('--max-drop', type=float, default=0.005)
    args = parser.parse_args()
    if not os.getenv('SLURM_JOB_ID'):
        raise SystemExit('Requires a Slurm allocation')
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in json.loads(args.expected).items():
        if versions.get(name) != expected:
            raise SystemExit(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    import numpy as np
    import openvino as ov
    import nncf
    model = ov.Core().read_model(args.xml)
    calibration = load_tensors(np, args.calibration, args.calibration_encoding, args.calibration_sha256)
    if len(calibration) != args.subset_size:
        raise SystemExit('Unexpected calibration count')
    names = [op.get_friendly_name() for op in model.get_ops()]
    common = dict(preset=nncf.QuantizationPreset.MIXED, target_device=nncf.TargetDevice.CPU,
                  subset_size=args.subset_size, fast_bias_correction=True)
    receipt = {'mode': args.mode, 'head_index': args.head_index, 'preset': 'MIXED', 'target_device': 'CPU',
               'subset_size': args.subset_size, 'fast_bias_correction': True}
    start = time.time()
    if args.mode == 'all':
        quantized = nncf.quantize(model, nncf.Dataset(calibration), **common)
    elif args.mode == 'headfloat':
        pattern = rf'.*/model\.{args.head_index}/.*'
        matched = sum(bool(re.fullmatch(pattern, n)) for n in names)
        if matched == 0:
            raise SystemExit('Head pattern matched no operations')
        receipt.update(ignored_pattern=pattern, ignored_matched_ops=matched)
        quantized = nncf.quantize(model, nncf.Dataset(calibration),
                                  ignored_scope=nncf.IgnoredScope(patterns=[pattern], validate=False), **common)
    else:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        sys.path.insert(0, args.base)
        from models import prediction_rows
        validation = json.loads(Path(args.validation).read_text(encoding='utf-8'))
        tensors = load_tensors(np, validation['tensors'], validation['encoding'], validation['tensors_sha256'])
        meta = validation['images']
        if len(meta) != len(tensors):
            raise SystemExit('Validation metadata and tensors differ')
        with contextlib.redirect_stdout(io.StringIO()):
            ground_truth = COCO(validation['annotations'])
        categories = sorted(c['id'] for c in ground_truth.loadCats(ground_truth.getCatIds()))
        evaluations = []

        def validate(compiled, indices):
            predictions, ids = [], []
            for i in indices:
                result = compiled(tensors[i])
                outputs = [result[o] for o in compiled.outputs]
                row = meta[i]
                ids.append(row['id'])
                predictions.extend(prediction_rows(outputs, args.model, args.size, Size(row['width'], row['height']),
                                                   row['id'], categories))
            if not predictions:
                return 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                detections = ground_truth.loadRes(predictions)
                evaluator = COCOeval(ground_truth, detections, 'bbox')
                evaluator.params.imgIds = ids
                evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
            evaluations.append({'images': len(ids), 'AP': float(evaluator.stats[0]), 'APsmall': float(evaluator.stats[3]),
                                'seconds_since_start': time.time() - start})
            print(f"validation AP={evaluator.stats[0]:.5f} APsmall={evaluator.stats[3]:.5f} n={len(ids)}", flush=True)
            return float(evaluator.stats[0])
        validation_dataset = nncf.Dataset(list(range(len(tensors))), lambda i: tensors[i])
        quantized = nncf.quantize_with_accuracy_control(
            model, nncf.Dataset(calibration), validation_dataset, validate,
            max_drop=args.max_drop, drop_type=nncf.DropType.ABSOLUTE, **common)
        receipt.update(max_drop_AP=args.max_drop, drop_type='ABSOLUTE', validation_split='adaptation12000 subset',
                       validation_images=len(tensors), validation_evaluations=evaluations,
                       note='NNCF compiles validation models with OpenVINO CPU defaults (BF16 inference precision on AMX hosts)')
    receipt['seconds'] = time.time() - start
    ov.save_model(quantized, args.output, compress_to_fp16=False)
    reloaded = ov.Core().read_model(args.output)
    receipt['fake_quantize_ops'] = sum(op.get_type_name() == 'FakeQuantize' for op in reloaded.get_ops())
    if receipt['fake_quantize_ops'] == 0:
        raise SystemExit('Quantised IR contains no FakeQuantize operations')
    receipt.update(status='passed', xml=args.output, xml_sha256=sha(args.output),
                   bin_sha256=sha(str(Path(args.output).with_suffix('.bin'))),
                   packages={k: versions.get(k) for k in ('nncf', 'openvino', 'numpy', 'scipy', 'scikit-learn', 'pycocotools')},
                   python=sys.version, executable=sys.executable)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ('mode', 'fake_quantize_ops', 'seconds')}))


if __name__ == '__main__':
    main()
