"""Small NVFP4 fake-quant/STE prerequisite against native TensorRT dynamic quantization.

The network is a two-operand MatMul primitive. This does not establish detector
QAT, an export path for trained detector weights, or an accuracy improvement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

from run_baselines import digest, write_json


FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fake_fp4_dequant(value, global_scale, axis=-1):
    """Approximate TensorRT block-16 FP4/FP8 dynamic quantization with STE."""
    import torch

    if not math.isfinite(global_scale) or global_scale <= 0:
        raise ValueError('Invalid global scale')
    axis %= value.ndim
    if value.shape[axis] % 16:
        raise ValueError('Reduction dimension must be divisible by 16')
    moved = value.movedim(axis, -1)
    blocks = moved.reshape(*moved.shape[:-1], moved.shape[-1] // 16, 16)
    amax = blocks.detach().abs().amax(dim=-1, keepdim=True)
    # TensorRT emits FP8 E4M3 block scales and dequantizes them with the
    # calibrated global scale. The native comparison below tests this model.
    fp8_scale = (amax / (6 * global_scale)).clamp(0, 448).to(torch.float8_e4m3fn).float()
    effective = (fp8_scale * global_scale).clamp_min(torch.finfo(torch.float32).tiny)
    normalized = (blocks.detach().abs() / effective).clamp(max=6)
    levels = torch.tensor(FP4_LEVELS, device=value.device, dtype=torch.float32)
    indices = torch.argmin((normalized.unsqueeze(-1) - levels).abs(), dim=-1)
    quantized = levels[indices] * blocks.detach().sign() * effective
    dequantized = quantized.reshape(moved.shape).movedim(-1, axis)
    return value + (dequantized - value).detach()


def native_dequant(a, b, global_scale):
    import numpy as np
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    scale = network.add_constant((), np.array(global_scale, dtype=np.float32)).get_output(0)
    outputs = []
    for name in ('a', 'b'):
        inp = network.add_input(name, trt.float32, tuple(a.shape))
        q = network.add_dynamic_quantize(inp, 1, 16, trt.fp4, trt.fp8)
        if q is None:
            raise RuntimeError('TensorRT rejected dynamic FP4 quantizer')
        q.set_input(1, scale)
        scale_dq = network.add_dequantize(q.get_output(1), scale, trt.float32)
        dq = network.add_dequantize(q.get_output(0), scale_dq.get_output(0), trt.float32)
        dq.axis = 1
        dq.get_output(0).name = name + '_dq'
        network.mark_output(dq.get_output(0))
        outputs.append(dq.get_output(0))
    mm = network.add_matrix_multiply(outputs[0], trt.MatrixOperation.NONE,
                                      outputs[1], trt.MatrixOperation.TRANSPOSE)
    mm.get_output(0).name = 'matmul'
    network.mark_output(mm.get_output(0))
    payload = builder.build_serialized_network(network, config)
    if payload is None:
        raise RuntimeError('TensorRT build failed')
    engine = trt.Runtime(logger).deserialize_cuda_engine(payload)
    context = engine.create_execution_context()
    tensors = {'a': a.contiguous(), 'b': b.contiguous(),
               'a_dq': torch.empty_like(a), 'b_dq': torch.empty_like(b),
               'matmul': torch.empty((a.shape[0], b.shape[0]), device='cuda')}
    for name, value in tensors.items():
        if tuple(engine.get_tensor_shape(name)) != tuple(value.shape):
            raise RuntimeError(f'Unexpected {name} shape')
        if not context.set_tensor_address(name, value.data_ptr()):
            raise RuntimeError(f'Failed to bind {name}')
    torch.cuda.synchronize()
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError('TensorRT execution failed')
    torch.cuda.synchronize()
    return tensors, bytes(payload)


def compare(a, b, scale):
    import torch

    native, payload = native_dequant(a, b, scale)
    fake_a = fake_fp4_dequant(a, scale, axis=1)
    fake_b = fake_fp4_dequant(b, scale, axis=1)
    rows = {}
    for name, fake in [('a', fake_a), ('b', fake_b)]:
        expected = native[name + '_dq']
        rows[name] = {
            'relative_l2': float(torch.linalg.vector_norm(fake - expected) /
                                 torch.linalg.vector_norm(expected).clamp_min(1e-12)),
            'max_abs': float((fake - expected).abs().max()),
            'finite': bool(torch.isfinite(fake).all() and torch.isfinite(expected).all()),
        }
    matrix = fake_a @ fake_b.T
    rows['matmul'] = {
        'relative_l2': float(torch.linalg.vector_norm(matrix - native['matmul']) /
                             torch.linalg.vector_norm(native['matmul']).clamp_min(1e-12)),
        'finite': bool(torch.isfinite(matrix).all() and torch.isfinite(native['matmul']).all()),
    }
    return rows, payload


def run(args):
    import torch

    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Run in a one-GPU Slurm allocation')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(args.calibration.read_text())
    if len(calibration['scales']) != 4 or len(calibration['image_ids']) != 500:
        raise ValueError('Expected frozen four-MatMul cal500 record')
    if digest(args.graph) != calibration['onnx_sha256']:
        raise ValueError('Calibrated source graph changed')
    scales = [x for pair in calibration['scales'].values() for x in pair]
    report = {'status': 'running', 'scope': __doc__, 'calibration_sha256': digest(args.calibration),
              'graph_sha256': digest(args.graph), 'script_sha256': digest(__file__),
              'device': torch.cuda.get_device_name(0), 'cases': []}
    write_json(args.output / 'summary.json', report)
    try:
        for index, scale in enumerate((1 / 448, min(scales), max(scales))):
            torch.manual_seed(20260923 + index)
            a = torch.randn(32, 64, device='cuda') * (scale * 100)
            b = torch.randn(32, 64, device='cuda') * (scale * 150)
            a[0, 0] = 0
            b[0, 0] = 0
            a[1, 1] = scale * 2000
            b[1, 1] = -scale * 2000
            rows, payload = compare(a, b, scale)
            for key in ('a', 'b', 'matmul'):
                if not rows[key]['finite']:
                    raise ValueError(f'Nonfinite {key} in case {index}')
            report['cases'].append({'scale': scale, 'values': rows,
                                    'engine_sha256': __import__('hashlib').sha256(payload).hexdigest()})
            write_json(args.output / 'summary.json', report)
            print(f'CASE {index}: {json.dumps(rows)}', flush=True)
        value = torch.randn(32, 64, device='cuda', requires_grad=True)
        target = torch.randn(32, 32, device='cuda')
        output = fake_fp4_dequant(value, scales[0]) @ fake_fp4_dequant(value, scales[1]).T
        ((output - target) ** 2).mean().backward()
        grad = value.grad
        report['gradient'] = {'finite': bool(torch.isfinite(grad).all()),
                              'nonzero': bool(torch.count_nonzero(grad) > 0),
                              'maximum': float(grad.abs().max())}
        if not report['gradient']['finite'] or not report['gradient']['nonzero']:
            raise RuntimeError('Fake quantization did not propagate finite nonzero gradients')
        maximum = max(case['values'][name]['relative_l2'] for case in report['cases']
                      for name in ('a', 'b', 'matmul'))
        report['maximum_relative_l2'] = maximum
        report['native_parity_gate'] = 'passed' if maximum <= 0.01 else 'failed'
        report['status'] = 'passed' if maximum <= 0.01 else 'failed'
        report['next_gate'] = ('Map the four ONNX MatMuls to detector attention modules and test '
                               'real-image raw-head/export parity before any QAT training.')
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(args.output / 'summary.json', report)
        print(json.dumps(report, indent=2), flush=True)
        print('RESULTS:', args.output, flush=True)
    if report['status'] != 'passed':
        raise SystemExit('Native FP4 dequantization parity exceeded 1% relative L2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('calibration', 'graph', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    run(parser.parse_args())
