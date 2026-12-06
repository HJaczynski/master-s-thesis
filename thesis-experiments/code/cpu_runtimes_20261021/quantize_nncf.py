"""NNCF static INT8 quantisation of an OpenVINO FP32 IR from pre-computed calibration tensors.

Runs in the separate NNCF venv (NNCF 3.4.0 requires numpy<2.5; the locked runtime has 2.5.3).
Inputs are the exact float32 tensors produced by small_detectors_20261018.models.preprocess,
stored either as float32 or as uint8 that reproduces them bit-exactly through x.astype(float32)/255.
Requires a Slurm allocation; never run on the Eden login node.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xml', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--encoding', choices=['float32', 'uint8/255'], required=True)
    parser.add_argument('--calibration-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=['head', 'all'], required=True)
    parser.add_argument('--head-index', type=int)
    parser.add_argument('--subset-size', type=int, required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--expected', required=True, help='JSON dict of expected package versions')
    args = parser.parse_args()
    if not os.getenv('SLURM_JOB_ID'):
        raise SystemExit('Requires a Slurm allocation')
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in json.loads(args.expected).items():
        if versions.get(name) != expected:
            raise SystemExit(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    if sha(args.calibration) != args.calibration_sha256:
        raise SystemExit('Calibration tensor file changed')
    import numpy as np
    import openvino as ov
    import nncf
    model = ov.Core().read_model(args.xml)
    stored = np.load(args.calibration, mmap_mode='r')
    if stored.ndim != 4 or stored.shape[0] != args.subset_size:
        raise SystemExit(f'Unexpected calibration tensor shape {stored.shape}')
    if args.encoding == 'uint8/255':
        if stored.dtype != np.uint8:
            raise SystemExit('Expected uint8 calibration tensors')
        items = [np.ascontiguousarray(stored[i:i + 1]).astype(np.float32) / 255. for i in range(stored.shape[0])]
    else:
        if stored.dtype != np.float32:
            raise SystemExit('Expected float32 calibration tensors')
        items = [np.array(stored[i:i + 1], dtype=np.float32) for i in range(stored.shape[0])]
    names = [op.get_friendly_name() for op in model.get_ops()]
    kwargs, matched = {}, {}
    if args.mode == 'head':
        if args.head_index is None:
            raise SystemExit('Head mode requires --head-index')
        k = args.head_index
        patterns = [rf'.*/model\.{k}/.*Add.*', rf'.*/model\.{k}/.*Sub.*', rf'.*/model\.{k}/.*Mul.*',
                    rf'.*/model\.{k}/.*Div.*', rf'.*/model\.{k}/dfl/.*']
        matched = {p: sum(bool(re.fullmatch(p, n)) for n in names) for p in patterns}
        if not any(matched.values()):
            raise SystemExit(f'Head ignored-scope patterns matched no operations: {matched}')
        kwargs['ignored_scope'] = nncf.IgnoredScope(patterns=patterns, types=['Sigmoid'], validate=False)
    start = time.time()
    quantized = nncf.quantize(model, nncf.Dataset(items), preset=nncf.QuantizationPreset.MIXED,
                              target_device=nncf.TargetDevice.CPU, subset_size=args.subset_size,
                              fast_bias_correction=True, **kwargs)
    elapsed = time.time() - start
    ov.save_model(quantized, args.output, compress_to_fp16=False)
    reloaded = ov.Core().read_model(args.output)
    fake = sum(op.get_type_name() == 'FakeQuantize' for op in reloaded.get_ops())
    if fake == 0:
        raise SystemExit('Quantised IR contains no FakeQuantize operations')
    receipt = {'status': 'passed', 'mode': args.mode, 'head_index': args.head_index,
               'ignored_patterns_matched_ops': matched, 'ignored_types': ['Sigmoid'] if args.mode == 'head' else [],
               'preset': 'MIXED', 'target_device': 'CPU', 'subset_size': args.subset_size,
               'fast_bias_correction': True, 'calibration_encoding': args.encoding,
               'fake_quantize_ops': fake, 'seconds': elapsed,
               'xml': args.output, 'xml_sha256': sha(args.output),
               'bin_sha256': sha(str(Path(args.output).with_suffix('.bin'))),
               'packages': {k: versions.get(k) for k in ('nncf', 'openvino', 'numpy', 'scipy', 'scikit-learn')},
               'python': sys.version, 'executable': sys.executable}
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ('mode', 'fake_quantize_ops', 'seconds')}))


if __name__ == '__main__':
    main()
