"""Gradual (iterative) structured pruning on top of the P2b DepGraph engine (p2b_pruning_20261024/p2b_prune.py).

What is new relative to P2b (everything else is called from p2b_prune unchanged):
  * cumulative caps: a stage cap is a limit on the fraction of the DENSE-v2 width of a group that may be removed over
    the whole trajectory, not per step (cumulative_allocate);
  * MAC targets are cumulative fractions of the dense-v2 MACs, so step i of k reaches i/k of the level (plan_to_target);
  * widths are rounded to 32 (protocol pruning.plan_round_to) on every step;
  * importance (group Taylor, P2b definition) is re-estimated on the current, fine-tuned network before every step.
Torch and Torch-Pruning are imported at module level: never import this file on the Eden login node.
"""
from __future__ import annotations
from copy import deepcopy
import math

import torch

import p2b_prune as P


def dense_channels(model, size, device):
    """{group root: channels} of the dense-v2 graph (roots are module names; unchanged by in-place pruning)."""
    graph = P.build_graph(model, size, device)
    specs, _ = P.enumerate_groups(model, graph)
    return {s.root: s.channels for s in specs}


def check_roots(specs, dense):
    missing = sorted(s.root for s in specs if s.root not in dense)
    if missing:
        raise ValueError(f'Pruned graph has group roots that are not in the dense-v2 graph: {missing[:5]}')


def cumulative_allocate(specs, importance, threshold, dense, caps, default_cap, round_to):
    """{root: removed indices} for the CURRENT graph. Channels with normalised importance <= threshold are candidates;
    per group at most floor(cap * dense_width) channels may be removed over the trajectory (cap = min over the stages the
    group touches); kept width rounded UP to round_to (never exceeds the cap; at least min(round_to, width) kept)."""
    plan = {}
    for s in specs:
        width0 = dense[s.root]
        cap = P.cap_for(s, caps, default_cap)
        allowed = max(0, int(math.floor(cap * width0)) - (width0 - s.channels))
        v = importance[s.root]
        n = min(int((v <= threshold).sum()), allowed)
        keep = P.kept_width(s.channels, n, round_to)
        n = s.channels - keep
        if n > 0:
            plan[s.root] = sorted(torch.argsort(v, stable=True)[:n].tolist())
    return plan


def plan_to_target(model, specs, importance, dense, dense_macs, target, caps, default_cap, round_to, size, device,
                   iterations=18):
    """Smallest global threshold whose cumulative-capped, rounded plan reaches `target` reduction of the DENSE-v2 MACs."""
    values = torch.cat([importance[s.root] for s in specs]).sort().values
    current_macs, current_params = P.macs_params(model, size, device)

    def evaluate(q):
        k = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        threshold = float(values[k]) if q > 0 else -math.inf
        plan = cumulative_allocate(specs, importance, threshold, dense, caps, default_cap, round_to)
        if plan:
            trial = P.apply_plan(deepcopy(model), plan, size, device)
            macs, params = P.macs_params(trial, size, device)
        else:
            macs, params = current_macs, current_params
        return plan, threshold, 1 - macs / dense_macs, macs, params
    lo, hi = 0.0, 1.0
    best = evaluate(hi)
    trace = [{'q': hi, 'reduction': best[2]}]
    base = {'dense_macs': dense_macs, 'start_macs': current_macs, 'start_reduction': 1 - current_macs / dense_macs,
            'target_reduction': target}
    if best[2] < target:
        return best[0], dict(base, reachable=False, threshold=best[1], achieved_reduction=best[2], macs=best[3],
                             params=best[4], trace=trace)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        cur = evaluate(mid)
        trace.append({'q': mid, 'reduction': cur[2]})
        if cur[2] >= target:
            hi, best = mid, cur
        else:
            lo = mid
    plan, threshold, reduction, macs, params = best
    return plan, dict(base, reachable=True, threshold=threshold, quantile=hi, achieved_reduction=reduction, macs=macs,
                      params=params, trace=trace)


def plan_to_target_relaxed(model, specs, importance, dense, dense_macs, target, caps, default_cap, round_to, size, device,
                           iterations=18, relax_step=0.05, relax_max=0.75):
    """plan_to_target; if unreachable, every non-sensitive cap (== default_cap) is raised in relax_step steps up to
    relax_max (reduced caps unchanged) - the predeclared P2b rule, recorded in the returned info."""
    tried, cap = [], default_cap
    while True:
        current = {s: (c if c < default_cap else cap) for s, c in caps.items()}
        plan, info = plan_to_target(model, specs, importance, dense, dense_macs, target, current, cap, round_to, size,
                                    device, iterations)
        tried.append({'non_sensitive_cap': cap, 'reachable': info['reachable'], 'max_or_achieved': info['achieved_reduction']})
        if info['reachable'] or cap >= relax_max - 1e-9:
            info.update(non_sensitive_cap_used=cap, relaxed=cap > default_cap, relaxation_trace=tried, caps_used=current)
            return plan, info
        cap = round(min(relax_max, cap + relax_step), 4)


def width_summary(specs, plan, dense, round_to):
    """Per-group kept widths after `plan` with the dense width, the cumulative removed fraction and rounding checks."""
    rows = []
    for s in specs:
        kept = s.channels - len(plan.get(s.root, []))
        rows.append({'root': s.root, 'stages': s.stages, 'dense': dense[s.root], 'before': s.channels, 'kept': kept,
                     'removed_total_fraction': 1 - kept / dense[s.root]})
    pruned = [r for r in rows if r['kept'] < r['dense']]
    return rows, {'groups': len(rows), 'groups_pruned_total': len(pruned),
                  'pruned_groups_kept_multiple_of_round_to': sum(1 for r in pruned if r['kept'] % round_to == 0),
                  'max_removed_total_fraction': max([r['removed_total_fraction'] for r in rows] or [0.0])}


def spearman(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1]) if len(a) > 1 else 1.0
