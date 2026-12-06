"""NNCF 3.4.0 PyTorch QAT engine for p3-qat-kd-20261029 (worker processes only: torch + ultralytics + nncf).

Pipeline per network (protocol.json 'quantization' / 'export' / 'structure_gate'):
  start FP checkpoint (dense official or P2c KD-recovered pruned) -> fold BN, keep only the deployed o2m head
  -> nncf.quantize(MIXED, target CPU, calibration500 tensors of cpu-deploy-v2, decode subgraph ignored)  [qinit]
  -> audited P2a MatchedTrainer fine-tune on the pool, with or without KD-A                              [grid]
  -> Ultralytics ONNX export of the in-memory NNCF model (models.export_model arguments, embedded NMS, OnnxSlim)
  -> OpenVINO IR (ov_backend.convert) -> structure gate against the PTQ MIXED IR.

Reuse by import: p2_trainer (MatchedTrainer, run_training, state_hash, student_from_ema), p2_kd (KD-A), p2_train
(hyp_namespace / kd_config), p2b_yolo (pool_index), p2b_modules (pickled C2fV2 of pruned checkpoints), ov_backend
(convert / compile_cpu), test_trt_simplified.simplify. Inside a worker, four module attributes are rebound for the
duration of one QAT training run (the pattern P2b/P2c used for p2_trainer.MatchedTrainer): p2_trainer.MatchedTrainer,
p2_trainer.checkpoint_state_hash, p2_trainer.save_student_checkpoint, and NNCF's two quantized-function namespaces
(reference kernels). No file outside this package is modified.
"""
from __future__ import annotations
from collections import Counter
import contextlib
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import torch

import p3_common  # noqa: F401,E402  (sibling package paths)
from p2_common import read, write, sha  # noqa: E402

ANCHOR_SEEDS = re.compile(r'^/(new_full|arange|meshgrid)/\d+$')
EVAL_ONLY_PREFIX = 'dfl/'  # YOLO11 DFL (reg_max 16) runs only in the eval/export decode; OV PTQ quantizes it too


# ---------------------------------------------------------------- NNCF runtime configuration
def use_reference_kernels():
    """Bind NNCF's torch-native reference fake-quantisation functions for CPU and CUDA (no JIT extension build)."""
    import nncf.torch.quantization.quantize_functions as QF
    from nncf.torch.quantization.reference import ReferenceQuantizedFunctions as R

    class _Reference:
        kind = 'nncf.torch.quantization.reference.ReferenceQuantizedFunctions'

        def get(self, fn_name):
            return getattr(R, fn_name)

    QF.QuantizedFunctionsCPU = _Reference()
    QF.QuantizedFunctionsCUDA = _Reference()
    return {'quantized_functions': _Reference.kind, 'devices': ['cpu', 'cuda']}


def hook_storage(model):
    from nncf.torch.function_hook.wrapper import get_hook_storage
    return get_hook_storage(model)


def quantizer_summary(model):
    hs = hook_storage(model)
    rows = [(n, type(m).__name__) for n, m in hs.named_hooks()]
    return {'quantizers': len(rows), 'hook_keys': len(hs.pre_hooks) + len(hs.post_hooks), 'by_type': dict(Counter(t for _, t in rows)),
            'pre_hooks': sum(n.startswith('pre_hooks') for n, _ in rows),
            'post_hooks': sum(n.startswith('post_hooks') for n, _ in rows),
            'trainable_parameters': sum(p.numel() for p in hs.parameters() if p.requires_grad)}


@contextlib.contextmanager
def record_hook_keys():
    """Record every hook key that actually executes (pre/post hooks with a registered quantizer)."""
    import nncf.torch.function_hook.hook_storage as HS
    original = HS.HookStorage._execute_hooks.__func__
    keys = []

    def recording(cls, storage_dict, op_name, port_id, value):
        key = cls._generate_key(op_name, port_id)
        if key in storage_dict:
            keys.append(key)
        return original(cls, storage_dict, op_name, port_id, value)
    HS.HookStorage._execute_hooks = classmethod(recording)
    try:
        yield keys
    finally:
        HS.HookStorage._execute_hooks = classmethod(original)


@contextlib.contextmanager
def trace_safe_naming():
    """During torch.jit tracing only: shape arithmetic on 0-dim integer tensors (a plain Python int op in eager mode)
    is executed without NNCF op naming, so traced op names equal the eager names the quantizers are keyed by."""
    import nncf.torch.function_hook.hook_executor_mode as HM
    original = HM.FunctionHookMode.__torch_function__

    def safe(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if torch.jit.is_tracing():
            tensors = [a for a in list(args) + list(kwargs.values()) if isinstance(a, torch.Tensor)]
            if tensors and all((not t.is_floating_point()) and t.dim() == 0 for t in tensors):
                return func(*args, **kwargs)
        return original(self, func, types, args, kwargs)
    HM.FunctionHookMode.__torch_function__ = safe
    try:
        yield
    finally:
        HM.FunctionHookMode.__torch_function__ = original


# ---------------------------------------------------------------- FP start model
def load_fp(checkpoint):
    import p2b_modules  # noqa: F401  (pruned P2c checkpoints pickle p2b_modules.C2fV2)
    from ultralytics.nn.tasks import load_checkpoint
    model, ckpt = load_checkpoint(str(checkpoint))
    return model.float().eval(), ckpt


def prepare_student(checkpoint):
    """FP start model -> BN folded, deployed one-to-many head only (as the end2end=False export), eval mode."""
    from torch import nn
    model, _ = load_fp(checkpoint)
    head = model.model[-1]
    bn_before = sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    had_o2o = getattr(head, 'one2one_cv2', None) is not None
    if hasattr(head, '_end2end') or had_o2o:
        head._end2end = False
    model.fuse(verbose=False)
    bn_after = sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    if bn_after or getattr(head, 'cv2', None) is None or getattr(head, 'one2one_cv2', None) is not None or model.end2end:
        raise ValueError(f'Unexpected fused student: BN {bn_after}, o2m {getattr(head, "cv2", None) is not None}, '
                         f'o2o {getattr(head, "one2one_cv2", None) is not None}, end2end {model.end2end}')
    for p in model.parameters():
        p.requires_grad_(True)
    set_trace_mode(model)
    return model, {'bn_modules_before': bn_before, 'bn_modules_after': bn_after, 'had_one2one_head': had_o2o,
                   'head': 'one2many', 'parameters': sum(p.numel() for p in model.parameters())}


def set_trace_mode(model, export=False):
    head = model.model[-1]
    head.dynamic = True
    head.export = bool(export)
    head.format = 'onnx' if export else None
    return model


def decode_scope(graph):
    """Forward closure of the anchor-generation nodes = the decode subgraph (no quantizers, as in OV PTQ). The DFL conv
    of YOLO11 is not reachable from the anchors and stays quantized (OV PTQ quantizes it as well; checked locally)."""
    nodes = {n.node_name: n for n in graph.get_all_nodes()}
    stack = [n for name, n in nodes.items() if ANCHOR_SEEDS.match(name)]
    if not stack:
        raise ValueError('No anchor-generation nodes found in the traced graph')
    seen = set()
    while stack:
        n = stack.pop()
        if n.node_name in seen:
            continue
        seen.add(n.node_name)
        stack += graph.get_next_nodes(n)
    out = sorted(x for x in seen if not x.startswith('output'))
    weighted = [x for x in out if nodes[x].metatype.__name__.endswith(('Conv2dMetatype', 'LinearMetatype', 'MatMulMetatype'))]
    if weighted:
        raise ValueError(f'Decode scope unexpectedly contains weighted/compute ops: {weighted}')
    return out


# ---------------------------------------------------------------- calibration
class CalibrationTensors:
    """Rows of the cpu-deploy-v2 uint8/255 calibration memmap as float tensors (bit-identical to the PTQ inputs)."""

    def __init__(self, path, indices, device):
        import numpy as np
        self.array = np.load(str(path), mmap_mode='r')
        if self.array.ndim != 4 or self.array.dtype != np.uint8:
            raise ValueError(f'Unexpected calibration tensors {self.array.dtype} {self.array.shape}')
        self.indices, self.device = list(indices), device

    def __call__(self, i):
        import numpy as np
        x = np.ascontiguousarray(self.array[i:i + 1]).astype(np.float32) / 255.
        return torch.from_numpy(x).to(self.device)


def quantize_student(model, calib, qcfg, device):
    import nncf
    from nncf.torch.function_hook.nncf_graph.nncf_graph_builder import build_nncf_graph
    model = model.to(device).eval()
    graph = build_nncf_graph(model, calib(calib.indices[0]))
    ignored = decode_scope(graph)
    started = time.monotonic()
    quantized = nncf.quantize(model, nncf.Dataset(calib.indices, calib),
                              preset=getattr(nncf.QuantizationPreset, qcfg['preset']),
                              target_device=getattr(nncf.TargetDevice, qcfg['target_device']),
                              subset_size=len(calib.indices), fast_bias_correction=qcfg['fast_bias_correction'],
                              ignored_scope=nncf.IgnoredScope(names=ignored, validate=False))
    shared = share_branch_quantizers(quantized, graph)  # DEVIATION-20261102: match the OV PTQ quantizer placement
    info = {'seconds': time.monotonic() - started, 'ignored_scope': ignored, 'graph_nodes': len(list(graph.get_all_nodes())),
            'subset_size': len(calib.indices), 'shared_branch_quantizers': shared, **quantizer_summary(quantized)}
    return quantized, info


def _scale_shape(module):
    shape = getattr(module, 'scale_shape', None)
    return None if shape is None else [int(d) for d in shape]


def _is_activation_quantizer(module, per_channel):
    """Activation quantizers have scale shape [1] (per-tensor) or [1, C, 1, 1] (per-channel); weights have [C, 1, ...]."""
    shape = _scale_shape(module)
    if not shape or shape[0] != 1:
        return False
    return math.prod(shape) > 1 if per_channel else math.prod(shape) == 1


def _is_depthwise(node):
    attrs = getattr(node, 'layer_attributes', None)
    groups, cin = getattr(attrs, 'groups', None), getattr(attrs, 'in_channels', None)
    return (groups is not None and cin is not None and groups > 1 and groups == cin) or 'depthwise' in node.metatype.__name__.lower()


def _same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def share_branch_quantizers(model, graph):
    """DEVIATION-20261102. NNCF's OpenVINO backend (the PTQ MIXED reference) puts ONE FakeQuantize on an activation tensor,
    shared by all its consumers. NNCF's torch backend instead registers one input quantizer per consumer: per-tensor
    consumers get separate modules with identical calibrated values (OnnxSlim merges them at export, but QAT training
    would make them drift apart), and a depthwise consumer gets its own per-channel quantizer. In YOLO26n/YOLO11n/YOLO26s
    the P3 feature (model.16 output) feeds model.17, the box branch cv2.0 and the depthwise cv3.0.0.0; the per-channel FQ
    made oneDNN pick jit_avx512_I8 instead of brgconv_avx512_dw_I8 for that layer at 640 px (structure gate, Slurm 1935338).
    Here all activation-input quantizers of one tensor are replaced by one shared module (NNCF serialises a module under
    several hook names and restores it shared): the per-tensor quantizers must be identical; a per-channel quantizer is
    replaced only on a depthwise consumer. A tensor with a single quantized consumer is left unchanged."""
    from nncf.torch.function_hook.hook_storage import HookStorage
    hs = hook_storage(model)
    key = HookStorage._generate_key
    by_key = {}
    for n in graph.get_all_nodes():
        for e in graph.get_input_edges(n):
            by_key[key(n.node_name, e.input_port_id)] = (n, e)
    groups = {}
    for hook_key in hs.pre_hooks.keys():
        if hook_key not in by_key:
            raise ValueError(f'Pre-hook {hook_key} has no graph input edge')
        node, edge = by_key[hook_key]
        for hook_id, module in hs.pre_hooks[hook_key].items():
            if _scale_shape(module) is None or _scale_shape(module)[0] != 1:
                continue  # weight quantizer
            groups.setdefault((edge.from_node.node_name, edge.output_port_id), []).append((hook_key, hook_id, module, node))
    changes = []
    for (producer, out_port), hooks in sorted(groups.items()):
        post_key = key(producer, out_port)
        if post_key in hs.post_hooks and len(hs.post_hooks[post_key]):
            raise ValueError(f'Tensor {producer}:{out_port} has both a post-hook and consumer pre-hooks')
        distinct = {id(m): m for _, _, m, _ in hooks}
        if len(distinct) < 2:
            continue
        per_tensor = [m for m in distinct.values() if _is_activation_quantizer(m, per_channel=False)]
        per_channel = [(k, i, m, n) for k, i, m, n in hooks if _is_activation_quantizer(m, per_channel=True)]
        if not per_tensor:
            raise ValueError(f'Tensor {producer}:{out_port}: no per-tensor quantizer among {len(distinct)} consumers')
        canon = per_tensor[0]
        for m in per_tensor[1:]:
            if type(m) is not type(canon) or not _same_state(m, canon):
                raise ValueError(f'Tensor {producer}:{out_port}: per-tensor consumer quantizers differ')
        for k, i, m, n in per_channel:
            if not _is_depthwise(n):
                raise ValueError(f'Tensor {producer}:{out_port}: per-channel quantizer on non-depthwise {n.node_name}')
            if type(m) is not type(canon):
                raise ValueError(f'Tensor {producer}:{out_port}: quantizer type differs')
        replaced = []
        for k, i, m, n in hooks:
            if m is canon:
                continue
            name = f'pre_hooks.{k}.{i}'
            hs.delete_hook(name)
            hs.insert_hook_by_name(name, canon)
            replaced.append({'hook': name, 'node': n.node_name, 'scale_shape': _scale_shape(m)})
        changes.append({'producer': producer, 'output_port': out_port, 'consumers': len(hooks),
                        'per_channel_replaced': len(per_channel), 'replaced': replaced})
    return changes


# ---------------------------------------------------------------- checkpoints (state_dict + NNCF config)
def state_hash(model):
    from p2_trainer import state_hash as h
    return h(model)


def save_qat(model, start, work, meta, name='student'):
    """NNCF models cannot be pickled: write the NNCF config (JSON) and the full state_dict; the FP start checkpoint is
    referenced by path + sha. Reload must reproduce the state hash exactly."""
    import nncf
    model = deepcopy(model).float().cpu().eval()
    model.criterion = None
    work = Path(work)
    config = nncf.torch.get_config(model)
    cfg_path, state_path = work / f'{name}-nncf-config.json', work / f'{name}-state.pt'
    cfg_path.write_text(json.dumps(config) + '\n', encoding='utf-8')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, state_path)
    record = {'start': str(start), 'start_sha256': sha(start), 'config': str(cfg_path), 'state': str(state_path),
              'meta': meta}
    expected = state_hash(model)
    reloaded = load_qat(record, 'cpu')
    if state_hash(reloaded) != expected:
        raise ValueError('QAT checkpoint reload changed the state')
    record.update(state_sha256=expected, config_sha256=sha(cfg_path), state_file_sha256=sha(state_path),
                  bytes=cfg_path.stat().st_size + state_path.stat().st_size, **quantizer_summary(model))
    return record


def load_qat(record, device):
    import nncf
    if sha(record['start']) != record['start_sha256']:
        raise ValueError('QAT start checkpoint changed')
    model, _ = prepare_student(record['start'])
    model = nncf.torch.load_from_config(model, read(record['config']))
    state = torch.load(record['state'], map_location='cpu', weights_only=True)
    missing = model.load_state_dict(state, strict=True)
    if missing.missing_keys or missing.unexpected_keys:
        raise ValueError(f'QAT state mismatch: {missing}')
    return model.to(device).eval()


# ---------------------------------------------------------------- naming-consistency gates
def eager_keys(model, x):
    model.eval()
    with torch.no_grad(), record_hook_keys() as keys:
        model(x)
    return Counter(keys)


def train_eval_key_gate(model, x):
    """Every registered quantizer key runs in the eval forward; the train forward runs the same quantizers the same number
    of times, except the eval-only DFL decode quantizers (YOLO11; calibrated, frozen weights, never trained).
    Returns the train-mode Counter (the expected first-training-step executions)."""
    hs = hook_storage(model)
    registered = set(hs.pre_hooks.keys()) | set(hs.post_hooks.keys())  # keys; shared (unified-scale) quantizers appear once in named_hooks
    ev = eager_keys(model, x)
    model.train()
    with torch.no_grad(), record_hook_keys() as keys:
        model(x)
    model.eval()
    tr = Counter(keys)
    eval_only = {k: v for k, v in ev.items() if k not in tr}
    ok = (set(ev) == registered and all(k.startswith(EVAL_ONLY_PREFIX) for k in eval_only)
          and all(ev[k] == v for k, v in tr.items()))
    result = {'eval_executions': sum(ev.values()), 'train_executions': sum(tr.values()), 'registered_keys': len(registered),
              'eval_only_keys': sorted(eval_only), 'equal': ok}
    if not ok:
        raise ValueError(f'Quantizer execution differs between train and eval forwards: {result}')
    return result, tr


class DictBypass:
    """Control arm: Ultralytics calls model(batch_dict) -> loss -> self.forward(img). Under NNCF the outer call would
    open a second, nested hook mode. This forward handles dicts *outside* hook mode (exactly like ThesisKDModel.loss,
    which calls student(img) then student.loss(batch, preds)); tensors go through the NNCF ForwardWithHooks."""

    def __init__(self, model):
        self.model = model
        self.hooked = model.forward

    def __call__(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.model.loss(x, *args, **kwargs)
        return self.hooked(x, *args, **kwargs)


def install_dict_bypass(model):
    model.forward = DictBypass(model)
    return model


def remove_dict_bypass(model):
    if isinstance(model.forward, DictBypass):
        model.forward = model.forward.hooked
    return model


# ---------------------------------------------------------------- training
def qat_trainer_class(base, student, expected_keys):
    """MatchedTrainer subclass: in-memory NNCF student (preserve graph), state-dict checkpoints, quantizer ranges
    without weight decay, first-step quantizer-execution gate."""

    class QATMatchedTrainer(base):
        def __init__(self, **kwargs):
            kwargs['preserve_graph'] = True
            self.qat_audit = {}
            super().__init__(**kwargs)

        def get_model(self, cfg=None, weights=None, verbose=True):
            if student.model[-1].nc != self.data['nc']:
                raise ValueError('Checkpoint and dataset class counts differ')
            student.criterion = None
            return student

        def build_optimizer(self, *args, **kwargs):
            optimizer = super().build_optimizer(*args, **kwargs)
            qparams = {id(p) for p in hook_storage(student).parameters()}
            moved = []
            for group in optimizer.param_groups:
                keep = [p for p in group['params'] if id(p) not in qparams]
                moved += [p for p in group['params'] if id(p) in qparams]
                group['params'] = keep
            template = {k: v for k, v in optimizer.param_groups[0].items() if k != 'params'}
            optimizer.param_groups = [g for g in optimizer.param_groups if g['params']]
            optimizer.add_param_group(dict(template, params=moved, weight_decay=0.0))
            self.qat_audit['quantizer_param_group'] = {'tensors': len(moved), 'trainable': sum(p.requires_grad for p in moved),
                                                       'weight_decay': 0.0}
            return optimizer

        def _setup_train(self):
            super()._setup_train()
            # DistillationModel.__init__ copy_attr()s the student's public attributes onto the wrapper, which includes the
            # NNCF instance attribute `forward`: the wrapper would then call the student's forward/loss and skip KD.
            from ultralytics.utils.torch_utils import unwrap_model
            removed = []
            for holder in (unwrap_model(self.model), self.ema.ema):
                if hasattr(holder, 'student_model') and 'forward' in holder.__dict__:
                    del holder.__dict__['forward']
                    removed.append(type(holder).__name__)
            self.qat_audit['wrapper_forward_attribute_removed'] = removed

        def preprocess_batch(self, batch):
            if self.active_audit and self.audit['steps'] == 0 and '_recorder' not in self.__dict__:
                self._recorder = record_hook_keys()
                self._first_keys = self._recorder.__enter__()
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            if self.audit['steps'] == 0 and '_recorder' in self.__dict__:
                self._recorder.__exit__(None, None, None)
                got = Counter(self._first_keys)
                self.qat_audit['first_step_quantizer_executions'] = sum(got.values())
                if got != expected_keys:
                    raise ValueError('First training step did not execute every quantizer exactly once '
                                     f'({sum(got.values())} vs {sum(expected_keys.values())})')
            super().optimizer_step()

        def save_model(self):
            """NNCF models are not picklable: verify finiteness only; the final EMA student is saved by save_qat."""
            for model in (self.model, self.ema.ema):
                if not all(torch.isfinite(t).all() for t in model.state_dict().values() if t.is_floating_point()):
                    raise ValueError('Non-finite live or EMA checkpoint state')

    return QATMatchedTrainer


def run_qat_training(*, init_record, start, overrides, work, budget, label_index, kd_config, device, max_steps=None, meta=None):
    """One audited QAT run (P2a MatchedTrainer) from the qinit checkpoint. Returns (summary, trainer, batches)."""
    import p2_trainer
    student = load_qat(init_record, device)
    init_hash = state_hash(student)
    if init_hash != init_record['state_sha256']:
        raise ValueError('qinit state hash differs')
    size = int(overrides['imgsz'])
    probe = torch.zeros(1, 3, size, size, device=device)
    key_gate, expected = train_eval_key_gate(student, probe)
    install_dict_bypass(student)
    # Ultralytics needs a .pt path for args.model (yaml/setup); a hard link (same bytes, no extra space) keeps the student
    # path distinct from the teacher path, which is the same file in self-distillation (yolo26n -> yolo26n).
    alias = Path(work) / 'start-alias.pt'
    try:
        os.link(start, alias)
    except OSError:
        shutil.copy2(start, alias)
    if sha(alias) != sha(start):
        raise ValueError('Start alias differs from the start checkpoint')
    overrides = dict(overrides, model=str(alias))
    original = (p2_trainer.MatchedTrainer, p2_trainer.checkpoint_state_hash, p2_trainer.save_student_checkpoint)
    base_cls, base_hash = original[0], original[1]

    def checkpoint_hash(path):
        return init_hash if Path(path).resolve() == alias.resolve() else base_hash(path)

    def save_student(trainer, artifact, meta_):
        st = remove_dict_bypass(p2_trainer.student_from_ema(trainer))
        record = save_qat(st, start, Path(artifact).parent, meta_)
        shapes = {k: list(v.shape) for k, v in st.state_dict().items()}
        return dict(record, shapes_preserved=shapes == trainer.initial_shapes,
                    parameters=sum(p.numel() for p in st.parameters()))

    p2_trainer.MatchedTrainer = qat_trainer_class(base_cls, student, expected)
    p2_trainer.checkpoint_state_hash = checkpoint_hash
    p2_trainer.save_student_checkpoint = save_student
    try:
        summary, trainer, batches = p2_trainer.run_training(
            overrides=overrides, work=work, budget=budget, freeze_bn=False, label_index=label_index,
            kd_config=kd_config, max_steps=max_steps, meta=meta or {})
    finally:
        p2_trainer.MatchedTrainer, p2_trainer.checkpoint_state_hash, p2_trainer.save_student_checkpoint = original
        if alias.exists():
            alias.unlink()
    summary['qat_audit'] = dict(trainer.qat_audit, train_eval_key_gate=key_gate)
    return summary, trainer, batches


# ---------------------------------------------------------------- export (embedded NMS ONNX -> OpenVINO IR)
def export_qat(model, start, work, size, export_cfg):
    """models.export_model arguments on the in-memory NNCF model; trace-safe naming; executed-hook gate."""
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from test_trt_simplified import simplify
    import onnx
    work = Path(work)
    model = remove_dict_bypass(model).float().cpu().eval()
    set_trace_mode(model, export=False)
    probe = torch.zeros(1, 3, size, size)
    eager = eager_keys(model, probe)
    local = work / 'export-source' / Path(start).name
    local.parent.mkdir(parents=True)
    shutil.copy2(start, local)
    wrapper = YOLO(str(local))
    wrapper.model = model
    precision = {'quantize': 32} if 'quantize' in DEFAULT_CFG_DICT else {'half': False}
    with trace_safe_naming(), record_hook_keys() as traced:
        original = Path(wrapper.export(format='onnx', device='cpu', imgsz=size, batch=1, dynamic=export_cfg['dynamic'],
                                       simplify=False, opset=export_cfg['opset'], nms=export_cfg['nms'],
                                       end2end=export_cfg['end2end'], conf=export_cfg['conf'], iou=export_cfg['iou'],
                                       max_det=export_cfg['max_det'], **precision))
    traced = Counter(traced)
    runs = {k: traced[k] / v for k, v in eager.items()}
    if set(traced) != set(eager) or len(set(runs.values())) != 1 or not float(next(iter(runs.values()))).is_integer():
        raise ValueError('Executed quantizers during export differ from the eager forward (naming drift)')
    path = work / 'model.onnx'
    simplify(original, path)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if len(graph.graph.input) != 1 or [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim] != [1, 3, size, size]:
        raise ValueError('Export input contract failed')
    fq_nodes = sum(n.op_type == 'FakeQuantize' for n in graph.graph.node)
    if fq_nodes == 0:
        raise ValueError('Exported graph has no FakeQuantize nodes')
    shutil.rmtree(local.parent)
    for leftover in (original, original.with_suffix('.onnx.data')):
        if leftover.exists() and leftover.resolve() != path.resolve():
            leftover.unlink()
    return {'graph': str(path), 'graph_sha256': sha(path), 'bytes': path.stat().st_size, 'onnx_fake_quantize_nodes': fq_nodes,
            'eager_quantizer_executions': sum(eager.values()), 'export_model_runs': int(next(iter(runs.values()))),
            'shape': [1, 3, size, size], 'contract': {k: export_cfg[k] for k in ('opset', 'nms', 'end2end', 'conf', 'iou', 'max_det')}}


def compute_signature(layers):
    import ov_backend
    return [(r['layer'], str(r['precision'])) for r in layers if r['layer'] in ov_backend.COMPUTE_LAYERS]


def structure_gate(xml, reference_xml, threads, hint):
    import ov_backend
    import openvino as ov
    _, ev, layers = ov_backend.compile_cpu(xml, threads, hint)
    _, ref_ev, ref_layers = ov_backend.compile_cpu(reference_xml, threads, hint)
    core = ov.Core()
    fq = lambda p: sum(o.get_type_name() == 'FakeQuantize' for o in core.read_model(str(p)).get_ops())  # noqa: E731
    checks = {'compute_by_precision': ev['runtime']['compute_by_precision'] == ref_ev['runtime']['compute_by_precision'],
              'compute_primitives': ev['runtime']['compute_primitives'] == ref_ev['runtime']['compute_primitives'],
              'ordered_compute_precisions': compute_signature(layers) == compute_signature(ref_layers)}
    value = {'checks': checks, 'passed': all(checks.values()), 'runtime': ev['runtime'], 'reference_runtime': ref_ev['runtime'],
             'fake_quantize_ops': fq(xml), 'reference_fake_quantize_ops': fq(reference_xml),
             'runtime_layers': ev['runtime']['layers'], 'reference_runtime_layers': ref_ev['runtime']['layers'],
             'device': ev['device'], 'reference_xml': str(reference_xml), 'reference_xml_sha256': sha(reference_xml)}
    if ev['runtime']['compute_int8_layers'] == 0:
        raise ValueError('QAT IR has no INT8 compute layers')
    if not value['passed']:
        raise ValueError(f'QAT IR structure differs from the PTQ MIXED IR: {checks}')
    return value, layers


def nms_predictor(model, size):
    """Eager PyTorch fake-quant model + the Ultralytics export NMS module: [1,N,6] like the exported graph."""
    from types import SimpleNamespace
    from ultralytics.engine.exporter import NMSModel
    model = remove_dict_bypass(model).float().cpu().eval()
    set_trace_mode(model, export=True)
    head = model.model[-1]
    # DEVIATION-20261102: as Exporter does for nms=True (ultralytics exporter: m.xyxy = args.nms ...; m.shape = None), the
    # head must emit xyxy boxes into NMSModel; without it the eager reference ran NMS on xywh boxes (parity AP ~0).
    head.xyxy = True
    head.shape = None
    args = SimpleNamespace(conf=.001, iou=.7, max_det=100, agnostic_nms=False, format='onnx', batch=1, dynamic=False,
                           end2end=False, half=False, quantize=32, nms=True, imgsz=size)
    wrapper = NMSModel(model, args).eval()

    def run(tensor):
        with torch.no_grad():
            out = wrapper(torch.from_numpy(tensor))
        out = out[0] if isinstance(out, (tuple, list)) else out
        return [out.cpu().numpy()]
    return run
