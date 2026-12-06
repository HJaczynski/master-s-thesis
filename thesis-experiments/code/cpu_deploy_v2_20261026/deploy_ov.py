"""OpenVINO helpers for cpu-deploy-v2-20261026: ISA-cap gate, cap environment checks, FakeQuantize symmetry audit.

Standard library at module level; OpenVINO / numpy are imported inside functions (login-node safe to import).
The gate works on the per-layer rows produced by cpu_runtimes_20261021.ov_backend.runtime_summary
({'name', 'layer', 'precision', 'primitive', 'output_precisions'}), i.e. on the compiled (execution) graph.
"""
from __future__ import annotations
from collections import Counter
import os
import re
import subprocess
import sys

COMPUTE_LAYERS = ('Convolution', 'GroupConvolution', 'Deconvolution', 'MatMul', 'FullyConnected')


def _low(value):
    return str(value or '').lower()


# ---------------------------------------------------------------- ISA-cap environment
def cap_environment(protocol, mode=None):
    """The exact cap variables a stage must see: all absent (unrestricted) or exactly the mode's values."""
    wanted = {k: None for k in protocol['isa_cap_env_vars']}
    if mode is not None:
        wanted.update(protocol['edge_modes'][mode]['env'])
    return wanted


def check_cap_environment(protocol, mode=None, environ=None):
    environ = os.environ if environ is None else environ
    wanted = cap_environment(protocol, mode)
    actual = {k: environ.get(k) for k in wanted}
    if actual != wanted:
        raise ValueError(f'ISA-cap environment differs from the declared mode {mode!r}: {actual} != {wanted}')
    return actual


def stage_environment(protocol, base_env, mode=None):
    """Environment for a fresh stage process: cap variables removed, then the mode's values added."""
    env = {k: v for k, v in base_env.items() if k not in protocol['isa_cap_env_vars']}
    if mode is not None:
        env.update(protocol['edge_modes'][mode]['env'])
    return env


# ---------------------------------------------------------------- ISA-cap gate (pure)
def ref_compute_layers(layers):
    return sum(1 for r in layers if r.get('layer') in COMPUTE_LAYERS and _low(r.get('primitive')).startswith('ref'))


def forbidden_hits(layers, tokens):
    return [{'name': r.get('name'), 'layer': r.get('layer'), 'primitive': r.get('primitive')}
            for r in layers if any(t in _low(r.get('primitive')) for t in tokens)]


def isa_gate(layers, spec, forbidden_precisions, reference=None):
    """Return a verdict dict; 'passed' is False if any check fails (callers raise -> fail closed).

    Checks on the compiled graph of the capped process:
      1. no layer (compute or not) has a primitive type containing a forbidden token (e.g. 'amx', 'avx512');
      2. no layer runs or outputs in a forbidden precision (bf16 / f16);
      3. >= required_fraction of the compute layers name the expected ISA family (positive evidence that optimised
         kernels for the capped ISA, not reference code, were selected);
      4. if an unrestricted reference graph of the same IR is given: the number of reference ('ref*') compute
         kernels did not increase.
    """
    tokens = [t.lower() for t in spec['forbidden_primitive_tokens']]
    precisions = [p.lower() for p in forbidden_precisions]
    failures = []
    hits = forbidden_hits(layers, tokens)
    if hits:
        failures.append(f'{len(hits)} layers use forbidden kernels, e.g. {hits[:3]}')
    def words(value):
        return set(re.findall(r'[a-z0-9]+', _low(value)))
    bad_precision = [{'name': r.get('name'), 'layer': r.get('layer'), 'precision': r.get('precision'),
                      'output_precisions': r.get('output_precisions')} for r in layers
                     if words(r.get('precision')) & set(precisions) or words(r.get('output_precisions')) & set(precisions)]
    if bad_precision:
        failures.append(f'{len(bad_precision)} layers run in a forbidden precision, e.g. {bad_precision[:3]}')
    compute = [r for r in layers if r.get('layer') in COMPUTE_LAYERS]
    token = spec['required_compute_token'].lower()
    with_token = sum(token in _low(r.get('primitive')) for r in compute)
    fraction = with_token / len(compute) if compute else 0.0
    if fraction < spec['required_fraction']:
        failures.append(f'only {with_token}/{len(compute)} compute layers use {token!r} kernels '
                        f'(< {spec["required_fraction"]:.2f})')
    refs = ref_compute_layers(layers)
    ref_reference = ref_compute_layers(reference) if reference is not None else None
    if reference is not None and refs > ref_reference:
        failures.append(f'reference (ref*) compute kernels increased under the cap: {refs} > {ref_reference}')
    return {'passed': not failures, 'failures': failures, 'layers': len(layers), 'compute_layers': len(compute),
            'compute_with_required_token': with_token, 'required_fraction_observed': fraction,
            'forbidden_layers': len(hits), 'forbidden_precision_layers': len(bad_precision),
            'ref_compute_layers': refs, 'ref_compute_layers_unrestricted': ref_reference,
            'compute_primitives': dict(sorted(Counter(str(r.get('primitive')) for r in compute).items())),
            'all_primitives': dict(sorted(Counter(str(r.get('primitive')) for r in layers).items())),
            'runtime_precisions': dict(sorted(Counter(str(r.get('precision')) for r in layers).items()))}


def cap_effective(capped, unrestricted, tokens):
    """True if the unrestricted graph used forbidden kernels and the capped one does not (cap demonstrably active)."""
    tokens = [t.lower() for t in tokens]
    return bool(forbidden_hits(unrestricted, tokens)) and not forbidden_hits(capped, tokens)


def primitive_tokens_ok(compute_primitives, spec):
    """Gate on the compute-primitive counter that cpu_study.stage_timing returns for the model it actually timed."""
    tokens = [t.lower() for t in spec['forbidden_primitive_tokens']]
    bad = [p for p in compute_primitives if any(t in _low(p) for t in tokens)]
    if bad:
        raise ValueError(f'Timed model used forbidden kernels under the ISA cap: {bad}')
    return True


# ---------------------------------------------------------------- oneDNN verbose evidence (non-gating)
VERBOSE_SNIPPET = r'''
import sys, numpy as np, openvino as ov
core = ov.Core()
compiled = core.compile_model(sys.argv[1], 'CPU', {'INFERENCE_PRECISION_HINT': 'f32', 'INFERENCE_NUM_THREADS': '1',
                                                    'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1'})
shape = [d.get_length() for d in compiled.inputs[0].get_partial_shape()]
compiled.create_infer_request().infer({0: np.zeros(shape, dtype=np.float32)})
'''


def onednn_verbose(xml, environ, limit=40):
    """Run one inference with ONEDNN_VERBOSE=1 in a child process; keep the 'info' lines (ISA banner) if any."""
    env = dict(environ, ONEDNN_VERBOSE='1')
    try:
        result = subprocess.run([sys.executable, '-c', VERBOSE_SNIPPET, str(xml)], capture_output=True, text=True,
                                env=env, timeout=600)
    except Exception as error:  # evidence only
        return {'status': f'not run: {error}'}
    lines = [l for l in (result.stdout + result.stderr).splitlines() if 'onednn_verbose' in l or 'dnnl_verbose' in l]
    info = [l for l in lines if ',info,' in l][:limit]
    return {'returncode': result.returncode, 'verbose_lines': len(lines), 'info_lines': info,
            'isa_lines': [l for l in info if 'isa' in l.lower()],
            'note': 'evidence only: OpenVINO release builds may not print oneDNN verbose output'}


# ---------------------------------------------------------------- FakeQuantize symmetry audit
def classify_range(low, high, tolerance=1e-3):
    """'unsigned' (low == 0), 'symmetric' (low = -high or -high*128/127, NNCF signed int8) or 'asymmetric'."""
    if high <= 0:
        return 'asymmetric' if low != high else 'degenerate'
    if abs(low) <= 1e-12 * max(1.0, abs(high)):
        return 'unsigned'
    ratio = -low / high
    if abs(ratio - 1.0) <= tolerance or abs(ratio - 128.0 / 127.0) <= tolerance:
        return 'symmetric'
    return 'asymmetric'


def fq_audit(xml):
    """Classify every activation FakeQuantize (input not a constant) of an INT8 IR by its input range."""
    import numpy as np
    import openvino as ov

    def constant(node):
        while node.get_type_name() == 'Convert':
            node = node.input_value(0).get_node()
        return node.get_data() if node.get_type_name() == 'Constant' else None

    model = ov.Core().read_model(str(xml))
    activation, weight, levels, unknown = Counter(), 0, Counter(), 0
    examples = {}
    for op in model.get_ops():
        if op.get_type_name() != 'FakeQuantize':
            continue
        source = op.input_value(0).get_node()
        if constant(source) is not None:
            weight += 1
            continue
        low, high = constant(op.input_value(1).get_node()), constant(op.input_value(2).get_node())
        levels[int(op.get_attributes()['levels'])] += 1
        if low is None or high is None:
            unknown += 1
            continue
        low, high = np.broadcast_arrays(np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
        kinds = {classify_range(float(a), float(b)) for a, b in zip(low.ravel(), high.ravel())}
        kind = 'asymmetric' if 'asymmetric' in kinds else ('symmetric' if 'symmetric' in kinds else sorted(kinds)[0])
        activation[kind] += 1
        examples.setdefault(kind, {'op': op.get_friendly_name(), 'low': float(low.ravel()[0]),
                                   'high': float(high.ravel()[0])})
    return {'activation_fq': dict(activation), 'activation_fq_unreadable': unknown, 'weight_fq': weight,
            'levels': {str(k): v for k, v in levels.items()}, 'examples': examples,
            'rule': 'unsigned: low=0; symmetric: -low/high in {1, 128/127} (+-1e-3); otherwise asymmetric (zero point)'}
