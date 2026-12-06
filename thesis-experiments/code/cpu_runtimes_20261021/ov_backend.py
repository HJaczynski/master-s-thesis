"""OpenVINO helpers: conversion, CPU compilation with checked properties, runtime evidence.

Imports only the standard library at module level; OpenVINO is imported inside functions.
Never call these on the Eden login node.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path

COMPUTE_LAYERS = ('Convolution', 'GroupConvolution', 'Deconvolution', 'MatMul', 'FullyConnected')
HINT_NAMES = {'f32': ('f32', 'float32'), 'bf16': ('bf16', 'bfloat16')}


def ir_files(xml):
    xml = Path(xml)
    return [xml, xml.with_suffix('.bin')]


def ir_bytes(xml):
    return sum(p.stat().st_size for p in ir_files(xml))


def convert(onnx_path, xml_path):
    import openvino as ov
    model = ov.convert_model(str(onnx_path))
    ov.save_model(model, str(xml_path), compress_to_fp16=False)
    reloaded = ov.Core().read_model(str(xml_path))
    return {'xml': str(xml_path), 'bin': str(Path(xml_path).with_suffix('.bin')),
            'bytes': ir_bytes(xml_path), 'op_types': dict(Counter(op.get_type_name() for op in reloaded.get_ops())),
            'inputs': [str(p.get_partial_shape()) for p in reloaded.inputs],
            'outputs': [str(p.get_partial_shape()) for p in reloaded.outputs],
            'openvino': ov.__version__, 'compress_to_fp16': False}


def _text(value):
    try:
        return value.astype(str) if hasattr(value, 'astype') else str(value)
    except Exception:
        return str(value)


def device_info():
    import openvino as ov
    core = ov.Core()
    info = {'openvino': ov.__version__}
    for key in ('FULL_DEVICE_NAME', 'OPTIMIZATION_CAPABILITIES'):
        try:
            info[key] = _text(core.get_property('CPU', key))
        except Exception as error:
            info[key] = f'unavailable: {error}'
    return info


def compile_cpu(xml, threads, hint):
    """Compile for latency with an explicit precision hint; verify the compiled properties."""
    import openvino as ov
    if hint not in HINT_NAMES:
        raise ValueError(f'Unknown precision hint {hint}')
    core = ov.Core()
    config = {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1',
              'INFERENCE_NUM_THREADS': str(threads), 'INFERENCE_PRECISION_HINT': hint}
    compiled = core.compile_model(str(xml), 'CPU', config)
    actual = {}
    for key in ('PERFORMANCE_HINT', 'NUM_STREAMS', 'INFERENCE_NUM_THREADS', 'INFERENCE_PRECISION_HINT',
                'ENABLE_CPU_PINNING', 'EXECUTION_MODE_HINT', 'SCHEDULING_CORE_TYPE', 'ENABLE_HYPER_THREADING'):
        try:
            actual[key] = _text(compiled.get_property(key))
        except Exception as error:
            actual[key] = f'unavailable: {error}'
    precision = actual['INFERENCE_PRECISION_HINT'].lower()
    if not any(name in precision for name in HINT_NAMES[hint]):
        raise ValueError(f'Compiled inference precision {precision!r} differs from requested {hint}')
    try:
        if int(actual['INFERENCE_NUM_THREADS']) != threads:
            raise ValueError(f"Compiled thread count {actual['INFERENCE_NUM_THREADS']} differs from {threads}")
    except ValueError as error:
        if 'differs' in str(error):
            raise
        raise ValueError(f"Unreadable compiled thread count {actual['INFERENCE_NUM_THREADS']!r}") from error
    summary, layers = runtime_summary(compiled)
    return compiled, {'requested': config, 'compiled': actual, 'device': device_info(), 'runtime': summary}, layers


def runtime_summary(compiled):
    """Per-layer execution precision and kernel type from the compiled (runtime) graph."""
    layers = []
    for op in compiled.get_runtime_model().get_ordered_ops():
        rt = op.get_rt_info()
        row = {'name': op.get_friendly_name()}
        for key, label in (('layerType', 'layer'), ('runtimePrecision', 'precision'),
                           ('primitiveType', 'primitive'), ('outputPrecisions', 'output_precisions')):
            try:
                row[label] = _text(rt[key])
            except Exception:
                row[label] = None
        layers.append(row)
    compute = [r for r in layers if r['layer'] in COMPUTE_LAYERS]
    by_precision = Counter(f"{r['layer']}:{r['precision']}" for r in compute)
    primitives = Counter(str(r['primitive']) for r in compute)
    int8 = sum(str(r['precision']).lower() in ('i8', 'u8') for r in compute)
    bf16 = sum(str(r['precision']).lower() == 'bf16' for r in compute)
    amx = sum('amx' in str(r['primitive']).lower() for r in compute)
    return {'layers': len(layers), 'compute_layers': len(compute),
            'compute_int8_layers': int8, 'compute_bf16_layers': bf16, 'compute_amx_primitives': amx,
            'compute_by_precision': dict(sorted(by_precision.items())),
            'compute_primitives': dict(sorted(primitives.items()))}, layers


class Runner:
    """One OpenVINO infer request; returns outputs in ONNX output order as owned numpy arrays."""

    def __init__(self, xml, threads, hint):
        self.compiled, self.evidence, self.layers = compile_cpu(xml, threads, hint)
        self.request = self.compiled.create_infer_request()
        self.count = len(self.compiled.outputs)

    def __call__(self, tensor):
        self.request.infer({0: tensor})
        return [self.request.get_output_tensor(i).data.copy() for i in range(self.count)]
