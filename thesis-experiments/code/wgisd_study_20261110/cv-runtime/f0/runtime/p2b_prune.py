"""Structured channel pruning engine for P2b (Torch-Pruning 1.6.1 DepGraph), for YOLO26n/YOLO11n and SSDLite.

Design reference: docs/p2-distillation-pruning-design-2026-10-22.md section 4.2/4.3 and 7a.

Pipeline (each step is a function so the stage runner and the tests call exactly the same code):
  1. convert_c2f_to_v2(model)         C2f/C3k2 chunk(2) -> two 1x1 convs (p2b_modules.C2fV2); gate max|d| <= tol.
  2. build_graph(model, kind, size)   DepGraph traced in EVAL mode (YOLO26: the o2o branch is detached only in train
                                      mode, head.py:185, so eval tracing couples neck channels to both head copies).
  3. protection(model, kind)          modules whose OUTPUT channels must not change: stem conv, the final 1x1
                                      prediction convs (outputs 4*reg_max / nc / anchors*classes), YOLO DFL, all of
                                      C2PSA (runtime split((c, c)) + attention reshapes) and every Attention/PSABlock.
                                      A group is skipped if any of its out-channel members is protected; input-channel
                                      pruning of protected layers is allowed (keeps the head output contract intact).
  4. enumerate_groups(...)            one GroupSpec per prunable coupled channel set (root conv, width, stages).
  5. accumulate_taylor(...)           group first-order Taylor |w * dL/dw| (tp.importance.GroupTaylorImportance,
                                      mean reduction, mean normalizer) from the detection loss on fixed batches with
                                      BatchNorm statistics frozen; group L2 magnitude recorded as a diagnostic.
  6. allocate(...)                    GLOBAL ranking of normalised importances with a threshold, then per-group caps
                                      (min cap over the stages a group touches), round_to on the KEPT width (rounded
                                      up, so caps are never exceeded; at least round_to channels kept).
  7. plan_for_mac_target(...)         bisection on the global threshold so the MAC reduction of the converted dense
                                      graph (tp.utils.count_ops_and_params at the protocol size) reaches the target.
  8. apply_plan / masked_equivalence  physical removal; gate: a copy whose to-be-removed channels are zeroed (BN
                                      gamma=beta=0, conv weight/bias=0) gives the same final outputs as the pruned net.
  9. bn_recalibrate(...)              EagleEye-style: reset running stats, momentum=None (cumulative average), forward
                                      batches in BN-train mode without gradients, restore momentum.
Torch and Torch-Pruning are imported at module level: never import this file on the Eden login node.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
import math

import torch
from torch import nn
import torch_pruning as tp

import p2b_modules

BN = nn.modules.batchnorm._BatchNorm


# ---------------------------------------------------------------- model kinds and outputs
def model_kind(model):
    return 'ssd' if type(model).__name__ == 'SSD' else 'yolo'


class SSDCore(nn.Module):
    """Differentiable part of torchvision SSD: transform (normalise/resize) -> backbone -> head tensors."""

    def __init__(self, ssd):
        super().__init__()
        self.ssd = ssd

    def forward(self, x):
        images, _ = self.ssd.transform(list(x))
        feats = list(self.ssd.backbone(images.tensors).values())
        out = self.ssd.head(feats)
        return out['bbox_regression'], out['cls_logits']


def graph_module(model):
    return SSDCore(model) if model_kind(model) == 'ssd' else model


def _flatten(value, out):
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _flatten(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _flatten(v, out)
    return out


def final_outputs(model, x):
    """Width-invariant outputs used by all equivalence gates (head contract), in eval mode."""
    kind = model_kind(model)
    with torch.no_grad():
        if kind == 'ssd':
            return list(SSDCore(model)(x))
        y, preds = model(x)
        out = [y]
        branches = [preds['one2many'], preds['one2one']] if 'one2one' in preds else [preds]
        for p in branches:
            out += [p['boxes'], p['scores']]
        return out


def max_abs_diff(a, b):
    """Scale-aware max error: max over tensors of max|a-b| / max(1, max|a|) (decoded boxes are in pixels)."""
    if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b)):
        raise ValueError(f'Output contract changed: {[tuple(x.shape) for x in a]} vs {[tuple(y.shape) for y in b]}')
    return max(float((x - y).abs().max()) / max(1.0, float(x.abs().max())) for x, y in zip(a, b))


def example_input(kind, size, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((1, 3, size, size), generator=g).to(device)


# ---------------------------------------------------------------- 1. C2f/C3k2 conversion
def _split_conv(conv, lo, hi):
    """Ultralytics Conv (conv+bn+act) restricted to output channels [lo, hi)."""
    new = deepcopy(conv)
    c = new.conv
    keep = slice(lo, hi)
    c.weight = nn.Parameter(conv.conv.weight.detach()[keep].clone())
    if c.bias is not None:
        c.bias = nn.Parameter(conv.conv.bias.detach()[keep].clone())
    c.out_channels = hi - lo
    c.weight.requires_grad_(conv.conv.weight.requires_grad)
    bn = new.bn
    bn.weight = nn.Parameter(conv.bn.weight.detach()[keep].clone())
    bn.bias = nn.Parameter(conv.bn.bias.detach()[keep].clone())
    bn.running_mean = conv.bn.running_mean.detach()[keep].clone()
    bn.running_var = conv.bn.running_var.detach()[keep].clone()
    bn.num_features = hi - lo
    bn.weight.requires_grad_(conv.bn.weight.requires_grad)
    bn.bias.requires_grad_(conv.bn.bias.requires_grad)
    return new


def convert_c2f_to_v2(model):
    """Replace every C2f/C3k2 (not C2PSA, not C3k) by p2b_modules.C2fV2 in place. Returns the converted names."""
    from ultralytics.nn.modules.block import C2f
    converted = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, C2f):
                c = child.c
                if child.cv1.conv.out_channels != 2 * c or child.cv1.conv.groups != 1:
                    raise ValueError(f'Unexpected C2f layout in {parent_name}.{child_name}')
                new = p2b_modules.C2fV2(_split_conv(child.cv1, 0, c), _split_conv(child.cv1, c, 2 * c), child.cv2,
                                        child.m, type(child).__name__)
                for attr in ('i', 'f', 'type', 'np'):  # Ultralytics graph bookkeeping used by _predict_once
                    if hasattr(child, attr):
                        setattr(new, attr, getattr(child, attr))
                new.train(child.training)
                setattr(parent, child_name, new)
                converted.append(f'{parent_name}.{child_name}'.lstrip('.'))
    return converted


def conversion_gate(original, converted, size, device, tolerance, extra_inputs=()):
    original.eval()
    converted.eval()
    diffs = []
    for x in [example_input('yolo', size, device, s) for s in (0, 1)] + list(extra_inputs):
        diffs.append(max_abs_diff(final_outputs(original, x), final_outputs(converted, x)))
    worst = max(diffs)
    if worst > tolerance:
        raise ValueError(f'C2f->v2 conversion not equivalent: max |d| {worst} > {tolerance}')
    return {'max_abs_difference': worst, 'per_input': diffs, 'tolerance': tolerance}


# ---------------------------------------------------------------- 2-4. graph, protection, groups
def build_graph(model, size, device):
    model.eval()
    core = graph_module(model)
    x = example_input(model_kind(model), size, device)
    params = list(model.parameters())
    flags = [p.requires_grad for p in params]
    for p in params:  # DepGraph traces autograd; checkpoints load with requires_grad=False
        p.requires_grad_(True)
    try:
        return tp.DependencyGraph().build_dependency(core, example_inputs=x,
                                                     output_transform=lambda out: _flatten(out, []), verbose=False)
    finally:
        for p, f in zip(params, flags):
            p.requires_grad_(f)


def module_names(model):
    return {id(m): n for n, m in model.named_modules()}


def _subtree(module):
    return list(module.modules())


def protection(model):
    """(protected modules [whose out channels are fixed], reasons). Names are relative to `model`."""
    kind = model_kind(model)
    protected, reasons = [], {}

    def add(name, module, why):
        for m in _subtree(module):
            protected.append(m)
        reasons[name] = why
    if kind == 'yolo':
        layers = model.model
        add('model.0', layers[0], 'stem (design 4.2 ignored layer)')
        for name, m in model.named_modules():
            t = type(m).__name__
            if t == 'C2PSA':
                add(name, m, 'C2PSA: runtime split((c, c)) and attention reshapes (design 4.2 ignored layer)')
            elif t in ('PSABlock', 'Attention', 'AAttn', 'ABlock'):
                add(name, m, 'attention block: num_heads/key_dim reshapes')
        head = layers[-1]
        for attr in ('cv2', 'cv3', 'one2one_cv2', 'one2one_cv3'):
            seqs = getattr(head, attr, None)
            if seqs is None:
                continue
            for i, seq in enumerate(seqs):
                add(f'model.{len(layers) - 1}.{attr}.{i}.{len(seq) - 1}', seq[-1],
                    'final prediction conv (output = 4*reg_max or nc): head output contract')
        add(f'model.{len(layers) - 1}.dfl', head.dfl, 'DFL decoder (fixed weights)')
    else:
        first = next(m for m in model.backbone.modules() if isinstance(m, nn.Conv2d))
        stem_name = next(n for n, m in model.named_modules() if m is first)
        add(stem_name, first, 'stem conv')
        for hname in ('classification_head', 'regression_head'):
            for i, seq in enumerate(getattr(model.head, hname).module_list):
                add(f'head.{hname}.module_list.{i}.1', seq[1],
                    'final prediction conv (anchors x classes / anchors x 4): output contract')
    return protected, reasons


def stage_of(name, kind):
    parts = name.split('.')
    if kind == 'yolo':
        return '.'.join(parts[:2])
    if parts[:2] == ['backbone', 'features']:
        return '.'.join(parts[:4])
    if parts[:2] == ['backbone', 'extra']:
        return '.'.join(parts[:3])
    if parts[0] == 'head':
        return '.'.join(parts[:2])
    return parts[0]


@dataclass
class GroupSpec:
    root: str
    channels: int
    stages: list
    out_members: list = field(default_factory=list)
    in_members: list = field(default_factory=list)


def _name(names, module, kind):
    n = names.get(id(module))
    if n is None:
        return None
    return n[len('ssd.'):] if kind == 'ssd' and n.startswith('ssd.') else n


def enumerate_groups(model, graph):
    """Prunable groups (GroupSpec list, in DepGraph order) and the skipped groups with reasons."""
    kind = model_kind(model)
    names = module_names(SSDCore(model) if kind == 'ssd' else model)  # SSD names carry an 'ssd.' prefix, stripped
    protected, _ = protection(model)
    pids = {id(m) for m in protected}
    specs, skipped = [], []
    for group in graph.get_all_groups(ignored_layers=protected, root_module_types=[nn.Conv2d]):
        root_module = group[0].dep.target.module
        root = _name(names, root_module, kind)
        outs, ins, blocked = [], [], []
        for dep, _ in group:
            m = dep.target.module
            if not isinstance(m, nn.Module):
                continue
            n = _name(names, m, kind)
            if n is None:  # Torch-Pruning internal op nodes (concat/split/elementwise) are not model modules
                continue
            if graph.is_out_channel_pruning_fn(dep.handler):
                outs.append(n)
                if id(m) in pids:
                    blocked.append(n)
            elif graph.is_in_channel_pruning_fn(dep.handler):
                ins.append(n)
        channels = graph.get_out_channels(root_module)
        if blocked:
            skipped.append({'root': root, 'reason': 'protected output channels', 'members': sorted(set(blocked))})
            continue
        stages = sorted({stage_of(n, kind) for n in outs if n})
        specs.append(GroupSpec(root=root, channels=int(channels), stages=stages, out_members=sorted(set(outs)),
                               in_members=sorted(set(ins))))
    return specs, skipped


def _module(model, name):
    return model.get_submodule(name)


def get_group(model, graph, root, idxs):
    return graph.get_pruning_group(_module(model, root), tp.prune_conv_out_channels, list(idxs))


# ---------------------------------------------------------------- 5. importance
def accumulate_taylor(model, loss_fn, batches):
    """Sum dL/dw over `batches` with BN statistics frozen; returns the number of batches and the summed loss."""
    model.train()
    for m in model.modules():
        if isinstance(m, BN):
            m.eval()
    for p in model.parameters():
        p.grad = None
    total = 0.0
    for batch in batches:
        loss = loss_fn(model, batch)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss while accumulating Taylor importance')
        loss.backward()
        total += float(loss.detach())
    model.eval()
    return {'batches': len(batches), 'loss_sum': total}


def group_importance(model, graph, specs, method='taylor', fallbacks=None):
    """Per-channel normalised group importance for every spec (computed before any pruning).

    Raw group scores (mean reduction) are divided by their mean (TP's 'mean' normaliser). A Taylor vector that is
    all zero or non-finite (a branch that received no gradient on the importance batches) falls back to the
    normalised group L2 magnitude of the same group; such roots are appended to `fallbacks` and recorded."""
    taylor = tp.importance.GroupTaylorImportance(group_reduction='mean', normalizer=None)
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction='mean', normalizer=None)

    def normalised(fn, group, n):
        v = fn(group)
        if v is None or len(v) != n:
            return None
        v = v.detach().float().cpu()
        m = float(v.mean())
        return v / m if bool(torch.isfinite(v).all()) and m > 0 else None
    out = {}
    for s in specs:
        group = get_group(model, graph, s.root, range(s.channels))
        v = normalised(taylor if method == 'taylor' else magnitude, group, s.channels)
        if v is None and method == 'taylor':
            v = normalised(magnitude, group, s.channels)
            if fallbacks is not None:
                fallbacks.append(s.root)
        if v is None:
            raise ValueError(f'Invalid importance for {s.root}')
        out[s.root] = v
    return out


# ---------------------------------------------------------------- 6-7. allocation
def cap_for(spec, caps, default_cap):
    return min([caps.get(st, default_cap) for st in spec.stages] or [default_cap])


def kept_width(channels, n_prune, round_to):
    keep = channels - n_prune
    keep = int(math.ceil(keep / round_to) * round_to) if round_to > 1 else keep
    return min(channels, max(keep, min(round_to, channels)))


def allocate(specs, importance, threshold, caps, default_cap, round_to, only_stages=None, fixed_ratio=None):
    """{root: sorted removed channel indices}. Global mode: channels with importance <= threshold, capped.
    fixed_ratio (sensitivity mode): remove that fraction of each group's channels (lowest importance), capped."""
    plan = {}
    for s in specs:
        if only_stages is not None and not (set(s.stages) & set(only_stages)):
            continue
        v = importance[s.root]
        cap = cap_for(s, caps, default_cap) if fixed_ratio is None else 1.0
        raw = int(round(fixed_ratio * s.channels)) if fixed_ratio is not None else int((v <= threshold).sum())
        n = min(raw, int(math.floor(cap * s.channels)))
        keep = kept_width(s.channels, n, round_to)
        n = s.channels - keep
        if n > 0:
            plan[s.root] = sorted(torch.argsort(v, stable=True)[:n].tolist())
    return plan


def apply_plan(model, plan, size, device):
    """Physically prune `model` in place according to `plan` (root names refer to `model`)."""
    graph = build_graph(model, size, device)
    for root, idxs in plan.items():
        group = get_group(model, graph, root, idxs)
        if not graph.check_pruning_group(group):
            raise ValueError(f'Invalid pruning group for {root}')
        group.prune()
    model.eval()
    return model


def masked_copy(model, plan, size, device):
    """Copy whose to-be-removed channels output exactly zero (BN gamma=beta=0; conv/linear weight=bias=0)."""
    masked = deepcopy(model).eval()
    graph = build_graph(masked, size, device)
    with torch.no_grad():
        for root, idxs in plan.items():
            for dep, ix in get_group(masked, graph, root, idxs):
                if not graph.is_out_channel_pruning_fn(dep.handler):
                    continue
                m = dep.target.module
                ix = torch.as_tensor(list(ix), dtype=torch.long)
                if isinstance(m, (BN, nn.Conv2d, nn.Linear)):
                    m.weight[ix] = 0
                    if m.bias is not None:
                        m.bias[ix] = 0
    return masked


def masked_equivalence(model, plan, size, device, tolerance, inputs=None):
    masked = masked_copy(model, plan, size, device)
    pruned = apply_plan(deepcopy(model), plan, size, device)
    inputs = inputs or [example_input(model_kind(model), size, device, s) for s in (0, 1)]
    worst = max(max_abs_diff(final_outputs(masked, x), final_outputs(pruned, x)) for x in inputs)
    if worst > tolerance:
        raise ValueError(f'Masked-equivalence gate failed: max |d| {worst} > {tolerance}')
    return pruned, {'max_abs_difference': worst, 'tolerance': tolerance, 'inputs': len(inputs)}


def macs_params(model, size, device):
    model.eval()
    core = graph_module(model)
    macs, params = tp.utils.count_ops_and_params(core, example_input(model_kind(model), size, device))
    return int(macs), int(sum(p.numel() for p in model.parameters()))


def plan_for_mac_target(model, specs, importance, target_reduction, caps, default_cap, round_to, size, device,
                        iterations=18):
    """Smallest global threshold whose capped/rounded plan reaches `target_reduction` of the dense MACs."""
    dense_macs, dense_params = macs_params(model, size, device)
    values = torch.cat([importance[s.root] for s in specs]).sort().values

    def evaluate(q):
        k = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        threshold = float(values[k]) if q > 0 else -math.inf
        plan = allocate(specs, importance, threshold, caps, default_cap, round_to)
        trial = apply_plan(deepcopy(model), plan, size, device) if plan else model
        macs, params = macs_params(trial, size, device)
        return plan, threshold, 1 - macs / dense_macs, macs, params
    lo, hi = 0.0, 1.0
    best = evaluate(hi)
    trace = [{'q': hi, 'reduction': best[2]}]
    if best[2] < target_reduction:
        return best[0], {'reachable': False, 'threshold': best[1], 'achieved_reduction': best[2], 'macs': best[3],
                         'params': best[4], 'dense_macs': dense_macs, 'dense_params': dense_params, 'trace': trace}
    for _ in range(iterations):
        mid = (lo + hi) / 2
        cur = evaluate(mid)
        trace.append({'q': mid, 'reduction': cur[2]})
        if cur[2] >= target_reduction:
            hi, best = mid, cur
        else:
            lo = mid
    plan, threshold, reduction, macs, params = best
    return plan, {'reachable': True, 'threshold': threshold, 'quantile': hi, 'achieved_reduction': reduction,
                  'macs': macs, 'params': params, 'dense_macs': dense_macs, 'dense_params': dense_params,
                  'trace': trace}



def plan_for_mac_target_relaxed(model, specs, importance, target_reduction, caps, default_cap, round_to, size, device,
                                iterations=18, relax_step=0.05, relax_max=0.75):
    """plan_for_mac_target; if the target is unreachable, raise every non-sensitive cap (cap >= default_cap) in steps
    of relax_step up to relax_max (sensitive caps unchanged). Predeclared rule, recorded in the returned info; if the
    target stays unreachable the maximal plan at relax_max is returned with reachable=False."""
    tried = []
    cap = default_cap
    while True:
        current = {s: (c if c < default_cap else cap) for s, c in caps.items()}
        plan, info = plan_for_mac_target(model, specs, importance, target_reduction, current, cap, round_to, size, device,
                                         iterations)
        tried.append({'non_sensitive_cap': cap, 'reachable': info['reachable'], 'max_or_achieved': info['achieved_reduction']})
        if info['reachable'] or cap >= relax_max - 1e-9:
            info.update(non_sensitive_cap_used=cap, relaxed=cap > default_cap, relaxation_trace=tried, caps_used=current)
            return plan, info
        cap = round(min(relax_max, cap + relax_step), 4)


def plan_summary(specs, plan, caps, default_cap):
    rows = []
    for s in specs:
        n = len(plan.get(s.root, []))
        rows.append({'root': s.root, 'channels': s.channels, 'removed': n, 'kept': s.channels - n,
                     'removed_fraction': n / s.channels, 'cap': cap_for(s, caps, default_cap), 'stages': s.stages})
    by_stage = {}
    for r in rows:
        for st in r['stages']:
            d = by_stage.setdefault(st, {'channels': 0, 'removed': 0})
            d['channels'] += r['channels']
            d['removed'] += r['removed']
    return rows, by_stage


# ---------------------------------------------------------------- 9. BN recalibration
def bn_recalibrate(model, batches, forward):
    """Reset BN running statistics and re-estimate them as a cumulative average over `batches` (no gradients)."""
    saved = {}
    for name, m in model.named_modules():
        if isinstance(m, BN):
            saved[name] = m.momentum
            m.reset_running_stats()
            m.momentum = None
    model.train()
    count = 0
    with torch.no_grad():
        for batch in batches:
            forward(model, batch)
            count += 1
    for name, m in model.named_modules():
        if isinstance(m, BN):
            m.momentum = saved[name]
            if not (torch.isfinite(m.running_mean).all() and torch.isfinite(m.running_var).all()):
                raise ValueError(f'Non-finite recalibrated BN statistics in {name}')
    model.eval()
    return {'batches': count, 'bn_layers': len(saved)}


def bn_state(model):
    return {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in model.named_modules() if isinstance(m, BN)}
