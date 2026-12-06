"""NNCF static INT8 for cpu-deploy-v2-20261026 (runs in the separate NNCF venv, never on the login node).

Same call as cpu_runtimes_20261021/quantize_nncf.py --mode all (no ignored scope, target CPU, fast bias correction,
subset_size = number of calibration tensors), with two changes:
  * --preset MIXED | PERFORMANCE (PERFORMANCE = symmetric weights *and* activations);
  * the calibration tensors are read lazily from the uint8 memmap (index list --indices), so 2000 x 3 x 640 x 640
    inputs are never materialised as float32 at once. The tensors handed to NNCF are bit-identical to the eager
    `x.astype(float32) / 255` of P1a, in the same order.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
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
    parser.add_argument('--encoding', choices=['uint8/255'], required=True)
    parser.add_argument('--calibration-sha256', required=True)
    parser.add_argument('--indices', required=True, help='JSON file with the list of row indices to use, in order')
    parser.add_argument('--preset', choices=['MIXED', 'PERFORMANCE'], required=True)
    parser.add_argument('--output', required=True)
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
    indices = json.loads(Path(args.indices).read_text(encoding='utf-8'))
    import numpy as np
    import openvino as ov
    import nncf
    stored = np.load(args.calibration, mmap_mode='r')
    if stored.ndim != 4 or stored.dtype != np.uint8:
        raise SystemExit(f'Unexpected calibration tensors {stored.dtype} {stored.shape}')
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= stored.shape[0]:
        raise SystemExit('Invalid calibration index list')

    def transform(i):
        return np.ascontiguousarray(stored[i:i + 1]).astype(np.float32) / 255.

    model = ov.Core().read_model(args.xml)
    start = time.time()
    quantized = nncf.quantize(model, nncf.Dataset(list(indices), transform),
                              preset=getattr(nncf.QuantizationPreset, args.preset),
                              target_device=nncf.TargetDevice.CPU, subset_size=len(indices),
                              fast_bias_correction=True)
    elapsed = time.time() - start
    ov.save_model(quantized, args.output, compress_to_fp16=False)
    reloaded = ov.Core().read_model(args.output)
    fake = sum(op.get_type_name() == 'FakeQuantize' for op in reloaded.get_ops())
    if fake == 0:
        raise SystemExit('Quantised IR contains no FakeQuantize operations')
    receipt = {'status': 'passed', 'preset': args.preset, 'target_device': 'CPU', 'subset_size': len(indices),
               'fast_bias_correction': True, 'ignored_scope': None, 'calibration_encoding': args.encoding,
               'calibration_count': len(indices),
               'indices_sha256': hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
               'fake_quantize_ops': fake, 'seconds': elapsed, 'xml': args.output, 'xml_sha256': sha(args.output),
               'bin_sha256': sha(str(Path(args.output).with_suffix('.bin'))),
               'packages': {k: versions.get(k) for k in ('nncf', 'openvino', 'numpy', 'scipy', 'scikit-learn')},
               'python': sys.version, 'executable': sys.executable}
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ('preset', 'calibration_count', 'fake_quantize_ops', 'seconds')}))


if __name__ == '__main__':
    main()
