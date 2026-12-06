"""P2c stage runner (p2c-pruning-small-20261026): GRADUAL structured pruning + recovery (fine-tune vs KD-A) of YOLO26s and
YOLO11s, compared with the dense YOLO26n / YOLO11n at matched OpenVINO BF16 CPU latency.

Reuse by import (nothing copied, nothing modified):
  p2b_pruning_20261024  p2b_run (stage_holdout/overlay/convert/importance/holdout-dense/sensitivity, holdout_ap,
                        recal_and_forward, save_net, export_net, stage_train, stage_accuracy, dispatch, configure_worker),
                        p2b_prune (DepGraph engine, C2fV2 conversion, protection, masked equivalence, BN recalibration),
                        p2b_yolo (data, loss, recovery via the P2a MatchedTrainer with preserve_graph=True, KD-A config)
  p2_training_20261023  p2_trainer/p2_kd (via p2b_yolo/p2b_run), p2_train.verify_images/compact_batches, p2_data
  prune_latency_probe_20261024  probe.export_raw (raw-head ONNX) and probe.time_variants (OV network-only timing)
Inside a worker process two p2b_run module attributes are rebound for recovery cases (the pattern P2b used for
p2_trainer.MatchedTrainer): p2b_run.start_checkpoint -> the final gradual-pruning checkpoint of this study, and
p2b_run.recipe -> this study's qualified recipe. The files themselves are untouched.

Cases (protocol.json; `--mode plan --verbose --jobs`):
  prep                 holdout (adaptation-holdout500 annotations), overlay (Torch-Pruning import)
  sens-<s>             convert (C2f->v2, dense-v2), importance, holdout-dense, stage.<s> x16 (25%, round 16), caps
                       (RELATIVE per-MAC rule, at most 25% of stages capped)
  rq-yolo26s-<grid>    recipe qualification arm: gradual trajectory to P30 with that LR/BN for the inter-step FT,
                       3 more epochs on the pool, holdout500 AP;  rqual-yolo26s: decide (P2a J05 rule)
  traj-<s>-pxx         integrity, step.1, ft.1, ..., step.k (k=4 prune steps, 1 FT epoch on the pool between steps,
                       Taylor importance re-estimated each step, widths rounded to 32), export [, ablation-r16]
  lat-<s>              export-raw (raw-head ONNX of dense, dense-v2, dense nano, every level), latency (OV BF16 network
                       only, 4 and 1 threads, stud-3), gate (level passes if 4-thread median < 1.0x dense-v2)
  dense-v2-<s>, dense-<nano>   export + development accuracies (controls)
  rec-/reckd-<s>-<lvl|best>-...  train (30/50 epochs, full adaptation12000, qualified recipe), export, accuracies,
                       holdout, collapse (AFTER recovery: > 10 AP points below dense-v2 on development1000 -> fail)
  select-<s>           best level (rule in protocol.selection), FT/KD batch-hash matching check
  compare-s42 / compare-final   accuracy-latency table vs the dense nano model at matched latency
Requires a Slurm allocation for every mode except plan/summarize. No downloads, no val2017.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import p2c_common as C  # noqa: E402  (sets sys.path for p2b, P2a, small_detectors, cpu_runtimes)
from p2c_common import read, write, sha, require, allocation_gate  # noqa: E402
import p2_data  # noqa: E402


# ---------------------------------------------------------------- shared helpers
def croot(cfg, case_id):
    return C.case_root(cfg, case_id)


def has(cfg, case_id, stage):
    return (croot(cfg, case_id) / 'completed' / f'{stage}.json').exists()


def maybe(cfg, case_id, stage):
    """Receipt if it exists AND verifies, else None (a failed gate leaves no receipt)."""
    if not has(cfg, case_id, stage):
        return None
    return require(croot(cfg, case_id), stage)


def dense_v2_path(cfg, net):
    return require(croot(cfg, C.sens_case(net)), 'convert')['checkpoint']


def grid_item(protocol, gid):
    return next(g for g in protocol['recovery']['qualification']['grid'] if g['id'] == gid)


def recipe_for(cfg, protocol, case):
    """LR/BN recipe used for the inter-step fine-tunes and the recovery runs (rq arms: their own grid item)."""
    if case['kind'] == 'rqual-arm':
        g = grid_item(protocol, case['grid'])
        return {'lr0': g['lr0'], 'freeze_bn': g['freeze_bn']}
    return require(croot(cfg, C.rqual_case(protocol, case['network'])), 'decide')['recipe']


def resolved(cfg, protocol, case):
    if case.get('level') == 'best':
        best = require(croot(cfg, C.select_case(case['network'])), 'select')['best_level']
        return dict(case, level=best, level_resolved_from=C.select_case(case['network']))
    return case


def start_checkpoint(cfg, protocol, case):
    """Replacement for p2b_run.start_checkpoint (rebound inside recovery workers only)."""
    if case['kind'] in ('recover', 'recover-kd'):
        net = case['network']
        gate = require(croot(cfg, C.lat_case(net)), 'gate')
        if case['level'] not in gate['levels_passing']:
            raise ValueError(f"{net} {case['level']} did not pass the latency gate (passing: {gate['levels_passing']})")
        return require(croot(cfg, C.traj_case(net, case['level'])), f'step.{C.steps(protocol)}')['checkpoint']
    return cfg['weights'][C.network(protocol, case)['weights']]


def p2a_effective(p2a, case):
    """P2a protocol view with the case's epoch count (30 by default; 50 for the -e50 cases)."""
    if case.get('epochs'):
        return dict(p2a, recipe=dict(p2a['recipe'], epochs=int(case['epochs'])))
    return p2a


def sensitivity_view(protocol):
    """Protocol view for the reused P2b sensitivity stage: measurement granularity round 16 (see protocol)."""
    pz = dict(protocol['pruning'], round_to=protocol['pruning']['sensitivity_round_to'])
    return dict(protocol, pruning=pz)


def points(a, b, key='AP'):
    return 100 * (a[key] - b[key])


# ---------------------------------------------------------------- sensitivity caps (relative rule)
def stage_caps(cfg, protocol, case):
    pz = protocol['pruning']
    root = croot(cfg, case['id'])
    table = []
    for s in C.network(protocol, case)['sensitivity_stages']:
        r = require(root, f'stage.{s}')
        table.append({'stage': s, 'drop_points': r['drop_points'], 'mac_reduction': r.get('mac_reduction'), 'noop': r['noop'],
                      'drop_small_points': r.get('drop_small_points'), 'channels_removed': r['channels_removed']})
    rule = pz['relative_rule']
    caps, details = C.relative_caps(table, rule, pz['default_cap'])
    old = [t['stage'] for t in table if t['drop_points'] > rule['p2b_absolute_points_for_reference']]
    return {'caps': caps, 'default_cap': pz['default_cap'], 'table': table, 'details': details,
            'capped': {s: c for s, c in caps.items() if c < pz['default_cap']},
            'p2b_absolute_rule_would_cap': old, 'rule': rule['text']}


# ---------------------------------------------------------------- gradual trajectory
def stage_integrity(cfg):
    from p2_train import verify_images
    index, _ = p2_data.load_index(cfg)
    return verify_images(cfg, index)


def stage_step(cfg, protocol, p2a, case, i, work, dev, round_to=None, role=None):
    """One gradual pruning step: Taylor importance on the current net -> cumulative-capped MAC-targeted plan (round 32)
    -> masked-equivalence gate -> physical prune -> BN recalibration -> holdout500 AP."""
    import p2b_prune as P
    import p2b_run as B
    import p2b_yolo as Y
    import p2c_gradual as G
    pz = protocol['pruning']
    rx = pz['cap_relaxation']
    net = case['network']
    size = C.network(protocol, case)['size']
    level = C.level_of(protocol, case)
    k = C.steps(protocol)
    target = C.step_targets(protocol, level)[i - 1]
    round_to = round_to or pz['plan_round_to']
    root = croot(cfg, case['id'])
    sens_root = croot(cfg, C.sens_case(net))
    base = dense_v2_path(cfg, net) if i == 1 else require(root, f'ft.{i - 1}')['checkpoint']
    dense_model, _ = Y.load_model(dense_v2_path(cfg, net))
    dense = G.dense_channels(dense_model.to(dev), size, dev)
    del dense_model
    dense_macs = require(sens_root, 'convert')['dense_v2_macs']
    caps = require(sens_root, 'caps')
    model, ckpt = Y.load_model(base)
    model = model.to(dev)
    model.args = Y.hyp(cfg, p2a)
    Y.trainable(model)
    index, _ = p2_data.load_index(cfg)
    seed = pz['importance_seed'] + i
    names = Y.sample_names(index, cfg, pz['importance_batches'] * pz['importance_batch'], seed)
    data = Y.batches(cfg, p2a, index, names, pz['importance_batch'], pz['importance_batches'], seed, True, dev)
    acc = P.accumulate_taylor(model, Y.loss_fn, data)
    del data
    graph = P.build_graph(model, size, dev)
    specs, skipped = P.enumerate_groups(model, graph)
    G.check_roots(specs, dense)
    fallbacks = []
    taylor = P.group_importance(model, graph, specs, 'taylor', fallbacks)
    magnitude = P.group_importance(model, graph, specs, 'magnitude')
    rho = {s.root: G.spearman(taylor[s.root], magnitude[s.root]) for s in specs}
    finite_rho = sorted(v for v in rho.values() if v == v)
    median_rho = finite_rho[len(finite_rho) // 2] if finite_rho else None
    for p in model.parameters():
        p.grad = None
    del graph
    plan, info = G.plan_to_target_relaxed(model, specs, taylor, dense, dense_macs, target, caps['caps'], caps['default_cap'],
                                          round_to, size, dev, pz['bisection_iterations'], rx['step'], rx['max'])
    rows, widths = G.width_summary(specs, plan, dense, round_to)
    write(work / 'plan.json', {'plan': plan, 'groups': rows})
    pruned, eq = P.masked_equivalence(model, plan, size, dev, pz['masked_equivalence_tolerance'])
    macs, params = P.macs_params(pruned, size, dev)
    for r in rows:
        if r['removed_total_fraction'] > P.cap_for(next(s for s in specs if s.root == r['root']), info['caps_used'],
                                                   info['non_sensitive_cap_used']) + 1e-9:
            raise ValueError(f"Cumulative cap exceeded for {r['root']}")
    meta = {'role': role or f'{net} {level} step {i}/{k}', 'target_mac_reduction': target, 'round_to': round_to}
    out = {'step': i, 'steps': k, 'level': level, 'target_mac_reduction': target, 'round_to': round_to, 'start': str(base),
           'start_sha256': sha(base), 'importance': {'accumulation': acc, 'seed': seed, 'batches': pz['importance_batches'],
                                                     'taylor_fallback_to_l2': fallbacks,
                                                     'median_taylor_vs_l2_spearman': median_rho},
           'search': info, 'reachable': info['reachable'], 'widths': widths, 'groups_in_plan': len(plan),
           'masked_equivalence': eq, 'macs': macs, 'params': params, 'mac_reduction': 1 - macs / dense_macs,
           'dense_v2_macs': dense_macs, 'skipped_groups': len(skipped)}
    if i == k:
        raw = work / 'pruned-raw.pt'
        B.save_net(protocol, case, pruned, raw, ckpt, dict(meta, bn='not recalibrated'))
        out['holdout_before_recal'] = B.holdout_ap(cfg, protocol, case, raw, work / 'raw', dev)
        raw.unlink()
    data, fwd = B.recal_and_forward(cfg, protocol, p2a, case, dev)
    out['recalibration'] = P.bn_recalibrate(pruned, data, fwd)
    path = work / 'pruned.pt'
    out['checkpoint_record'] = B.save_net(protocol, case, pruned, path, ckpt, dict(meta, bn='recalibrated'))
    out['checkpoint'] = str(path)
    out['holdout'] = B.holdout_ap(cfg, protocol, case, path, work / 'recal', dev)
    reference = require(sens_root, 'holdout-dense')['dense_v2']['accuracy']
    out['drop_points_vs_dense_v2'] = points(reference, out['holdout']['accuracy'])
    return out


def run_ft(cfg, protocol, p2a, case, start, seed, epochs, work, meta):
    import p2b_yolo as Y
    from p2_train import compact_batches
    r = recipe_for(cfg, protocol, case)
    index, _ = p2_data.load_index(cfg)
    pool = Y.pool_index(index, cfg)
    summary, trainer, batches = Y.run_recovery(cfg, p2a, checkpoint=start, seed=seed, lr0=r['lr0'], freeze_bn=r['freeze_bn'],
                                               epochs=epochs, work=work, index=pool, meta=meta)
    write(work / 'batches.json', compact_batches(batches))
    audit = trainer.audit
    return {'checkpoint': str(work / 'student.pt'), 'start': str(start), 'start_sha256': sha(start), 'lr0': r['lr0'],
            'freeze_bn': r['freeze_bn'], 'epochs': epochs, 'seed': seed, 'data': 'pool = adaptation12000 - holdout500',
            'train': summary, 'frozen_bn_verified': audit.get('frozen_bn_verified', False),
            'clipped_steps': sum(rw['student_grad_norm'] > 10.0 for rw in audit['gradient_checks']), 'epochs_log': audit['epochs']}


def stage_ft(cfg, protocol, p2a, case, i, work):
    g = protocol['pruning']['gradual']
    start = require(croot(cfg, case['id']), f'step.{i}')['checkpoint']
    return run_ft(cfg, protocol, p2a, case, start, g['ft_seed'] + i, g['ft_epochs'], work,
                  {'case': case['id'], 'role': f'inter-step fine-tune after step {i}'})


def stage_post(cfg, protocol, p2a, case, work):
    q = protocol['recovery']['qualification']
    start = require(croot(cfg, case['id']), f'step.{C.steps(protocol)}')['checkpoint']
    return run_ft(cfg, protocol, p2a, case, start, q['seed'], q['post_epochs'], work,
                  {'case': case['id'], 'role': 'qualification post-pruning fine-tune'})


def stage_rq_holdout(cfg, protocol, case, work, dev):
    import p2b_run as B
    path = require(croot(cfg, case['id']), 'post')['checkpoint']
    value = B.holdout_ap(cfg, protocol, case, path, work, dev)
    value['checkpoint'] = path
    value['pre_post_holdout'] = require(croot(cfg, case['id']), f'step.{C.steps(protocol)}')['holdout']['accuracy']
    return value


def stage_decide(cfg, protocol, case):
    q = protocol['recovery']['qualification']
    table = []
    for g in q['grid']:
        cid = C.rq_arm_case(case['network'], g['id'])
        acc = require(croot(cfg, cid), 'holdout')['accuracy']
        table.append({'id': g['id'], 'lr0': g['lr0'], 'freeze_bn': g['freeze_bn'], 'AP': acc['AP'], 'APsmall': acc['APsmall']})
    best = max(r['AP'] for r in table)
    near = [r for r in table if 100 * (best - r['AP']) <= q['tie_points']]
    chosen = sorted(near, key=lambda r: (not r['freeze_bn'], r['lr0']))[0]
    value = {'table': table, 'best_AP': best, 'tie_candidates': [r['id'] for r in near], 'chosen': chosen['id'],
             'recipe': {'lr0': chosen['lr0'], 'freeze_bn': chosen['freeze_bn']}, 'rule': q['rule'],
             'metric': 'holdout500 native AP (frozen scorer); development1000 not used',
             'applies_to': [n for n, v in protocol['networks'].items() if v.get('recipe_from') == case['network']]}
    p2a_decide = C.p2a_root(cfg, protocol['p2a']['recipe_case']) / 'completed' / f"{protocol['p2a']['recipe_stage']}.json"
    if p2a_decide.exists():
        dense = read(p2a_decide)['recipe']
        value.update(p2a_dense_recipe=dense, matches_p2a_dense_recipe=dense == value['recipe'], p2a_decide_sha256=sha(p2a_decide))
    return value


# ---------------------------------------------------------------- latency (stud-3) and gate
def _probe():
    if str(C.PROBE) not in sys.path:
        sys.path.insert(0, str(C.PROBE))
    import probe
    return probe


def stage_export_raw(cfg, protocol, case, work, dev):
    import p2b_prune as P
    import p2b_yolo as Y
    probe = _probe()
    net = C.network(protocol, case)
    size, k = net['size'], C.steps(protocol)
    nano = net['nano_reference']
    variants = {'dense': cfg['weights'][net['weights']], 'dense-v2': dense_v2_path(cfg, case['network']),
                nano: cfg['weights'][protocol['networks'][nano]['weights']]}
    for lv in net['levels']:
        variants[lv] = require(croot(cfg, C.traj_case(case['network'], lv)), f'step.{k}')['checkpoint']
    ab = C.ablation_for(protocol, case['network'], net['levels'])
    if ab:
        variants[f"{ab['level']}-r{ab['round_to']}"] = require(croot(cfg, C.traj_case(case['network'], ab['level'])),
                                                               'ablation-r16')['checkpoint']
    out = {}
    for name, ckpt in variants.items():
        value = probe.export_raw(ckpt, size, work / name, nms=False)
        model, _ = Y.load_model(ckpt)
        macs, params = P.macs_params(model.to(dev), size, dev)
        value.update(macs=macs, params=params, size=size, checkpoint=str(ckpt), checkpoint_sha256=sha(ckpt))
        out[name] = value
    return {'variants': out, 'nano_reference': nano, 'export': 'raw head (nms=False, end2end=False), opset 18, [1,3,S,S]'}


def stage_latency(cfg, protocol, case, work):
    import openvino
    import p2b_run as B
    import p2b_yolo as Y
    probe = _probe()
    lz = protocol['pruning']['latency']
    net = C.network(protocol, case)
    probe.PROTOCOL.update(threads=list(lz['threads']), hint=lz['hint'], warmup=lz['warmup'], rounds=lz['rounds'],
                          seed=lz['seed'])
    exported = require(croot(cfg, case['id']), 'export-raw')
    variants = {name: {'graph': v['graph'], 'size': v['size']} for name, v in exported['variants'].items()}
    rows, images = Y.holdout_images(cfg, B.holdout(cfg))
    images = images[:lz['images']]
    pinned = probe.pin(max(lz['threads']))
    timing, orders = probe.time_variants(variants, net['weights'], images, work)
    nano = exported['nano_reference']
    for name, t in timing.items():
        for th in lz['threads']:
            rec = t[f't{th}']
            rec['ratio_vs_dense_v2'] = rec['median_ms'] / timing['dense-v2'][f't{th}']['median_ms']
            rec['ratio_vs_nano'] = rec['median_ms'] / timing[nano][f't{th}']['median_ms']
    return {'timing': timing, 'round_orders': orders, 'pinned_cpus': pinned, 'host': platform.node(), 'hint': lz['hint'],
            'threads': lz['threads'], 'images': len(images), 'image_ids': [r['id'] for r in rows[:len(images)]],
            'openvino': openvino.__version__, 'ir_conversion': {n: v.get('ir_convert') for n, v in variants.items()},
            'scope': lz['scope']}


def stage_gate(cfg, protocol, case):
    lz = protocol['pruning']['latency']
    net_name = case['network']
    net = C.network(protocol, case)
    k = C.steps(protocol)
    root = croot(cfg, case['id'])
    timing = require(root, 'latency')['timing']
    gt = lz['gate_threads']
    nano = net['nano_reference']
    rows, passing = [], []
    for lv in net['levels']:
        troot = croot(cfg, C.traj_case(net_name, lv))
        final = require(troot, f'step.{k}')
        trajectory = [{'step': i, 'mac_reduction': require(troot, f'step.{i}')['mac_reduction'],
                       'holdout_AP_recal': require(troot, f'step.{i}')['holdout']['accuracy']['AP']} for i in range(1, k + 1)]
        ratio = timing[lv][f't{gt}']['ratio_vs_dense_v2']
        row = {'level': lv, 'target_mac_reduction': protocol['levels'][lv], 'achieved_mac_reduction': final['mac_reduction'],
               'reachable': final['reachable'], 'non_sensitive_cap_used': final['search']['non_sensitive_cap_used'],
               'macs': final['macs'], 'params': final['params'],
               'holdout_AP_before_recal': final['holdout_before_recal']['accuracy']['AP'],
               'holdout_AP_pre_recovery': final['holdout']['accuracy']['AP'],
               'holdout_drop_points_vs_dense_v2': final['drop_points_vs_dense_v2'], 'trajectory': trajectory,
               'latency_ms': {f't{th}': timing[lv][f't{th}']['median_ms'] for th in lz['threads']},
               'ratio_vs_dense_v2': {f't{th}': timing[lv][f't{th}']['ratio_vs_dense_v2'] for th in lz['threads']},
               'ratio_vs_nano': {f't{th}': timing[lv][f't{th}']['ratio_vs_nano'] for th in lz['threads']},
               'faster_than_dense_v2': ratio < lz['max_ratio_vs_dense_v2']}
        if row['faster_than_dense_v2'] and row['reachable']:
            passing.append(lv)
        rows.append(row)
    value = {'table': rows, 'levels_passing': passing, 'gate_threads': gt,
             'dense_v2_ms': {f't{th}': timing['dense-v2'][f't{th}']['median_ms'] for th in lz['threads']},
             'dense_ms': {f't{th}': timing['dense'][f't{th}']['median_ms'] for th in lz['threads']},
             'nano_reference': nano, 'nano_ms': {f't{th}': timing[nano][f't{th}']['median_ms'] for th in lz['threads']},
             'ablation': {n: {f't{th}': timing[n][f't{th}']['median_ms'] for th in lz['threads']}
                          for n in timing if n.endswith('-r16')},
             'rules': {'latency': f"recovery only for levels whose OV {lz['hint']} {gt}-thread network-only median is < "
                                  f"{lz['max_ratio_vs_dense_v2']}x dense-v2 (measured in the same process)",
                       'reachability': 'a level whose MAC target is unreachable even after the predeclared cap relaxation '
                                       'is a curve point only (no recovery)',
                       'collapse': 'NOT gated here: pre-recovery AP is recorded only; the collapse gate runs after recovery'}}
    if not passing:
        raise ValueError('Latency gate: no pruning level is faster than dense-v2')
    return value


# ---------------------------------------------------------------- recovery gates, selection, comparison
def stage_collapse(cfg, protocol, case):
    c = protocol['recovery']['collapse']
    rc = resolved(cfg, protocol, case)
    acc = require(croot(cfg, case['id']), 'accuracy-native-4')['accuracy']
    dense = require(croot(cfg, C.dense_v2_case(case['network'])), 'accuracy-native-4')['accuracy']
    nano = maybe(cfg, C.nano_case(protocol, case['network']), 'accuracy-native-4')
    loss = points(dense, acc)
    value = {'level': rc['level'], 'AP': acc['AP'], 'APsmall': acc['APsmall'], 'dense_v2_AP': dense['AP'],
             'loss_points_vs_dense_v2': loss, 'threshold_points': c['points'], 'collapsed': loss > c['points'],
             'rule': c['rule']}
    if nano:
        value['vs_dense_nano_points'] = points(acc, nano['accuracy'])
    if loss > c['points']:
        raise ValueError(f"Collapse gate: {case['id']} loses {loss:.2f} AP points vs dense-v2 after recovery")
    return value


def arm_rows(cfg, protocol, net, level, seed=42):
    out = {}
    for arm, cid in zip(('FT', 'KD-A'), C.pair_cases(protocol, net, level, seed)):
        acc = maybe(cfg, cid, 'accuracy-native-4')
        train = maybe(cfg, cid, 'train')
        out[arm] = {'case': cid, 'accuracy': acc['accuracy'] if acc else None, 'collapse_passed': has(cfg, cid, 'collapse'),
                    'batch_hash_list_sha256': train['train']['batch_hash_list_sha256'] if train else None}
    return out


def stage_select(cfg, protocol, case):
    net_name = case['network']
    net = C.network(protocol, case)
    gate = require(croot(cfg, C.lat_case(net_name)), 'gate')
    lat = {r['level']: r['latency_ms'][f"t{gate['gate_threads']}"] for r in gate['table']}
    nano = require(croot(cfg, C.nano_case(protocol, net_name)), 'accuracy-native-4')['accuracy']
    optional = set(net.get('optional_recovery_levels', []))
    table, eligible = [], []
    for lv in gate['levels_passing']:
        arms = arm_rows(cfg, protocol, net_name, lv)
        if lv not in optional and any(a['accuracy'] is None for a in arms.values()):
            raise ValueError(f'{net_name} {lv}: seed-42 FT/KD-A results incomplete')
        hashes = {a['batch_hash_list_sha256'] for a in arms.values() if a['batch_hash_list_sha256']}
        if len(hashes) > 1:
            raise ValueError(f'{net_name} {lv}: FT and KD-A runs did not see identical batches')
        ok = [a for a in arms.values() if a['accuracy'] is not None and a['collapse_passed']]
        best_ap = max((a['accuracy']['AP'] for a in ok), default=None)
        row = {'level': lv, 'latency_ms': lat[lv], 'arms': arms, 'best_arm_AP': best_ap,
               'beats_nano': best_ap is not None and best_ap >= nano['AP'], 'optional': lv in optional,
               'matched_batches': len(hashes) == 1}
        table.append(row)
        if best_ap is not None:
            eligible.append(row)
    if not eligible:
        raise ValueError(f'{net_name}: no level survived recovery (collapse gate) - nothing to select')
    beats = [r for r in eligible if r['beats_nano']]
    if beats:
        best = min(beats, key=lambda r: r['latency_ms'])
        why = 'lowest-latency level whose best seed-42 arm reaches the dense nano AP'
    else:
        best = max(eligible, key=lambda r: (r['best_arm_AP'], -r['latency_ms']))
        why = 'no level reaches the dense nano AP: highest best-arm AP'
    return {'best_level': best['level'], 'reason': why, 'table': table, 'nano_AP': nano['AP'],
            'rule': protocol['selection']['best_level']}


def _interp(points_sorted, x):
    for (x0, y0, n0), (x1, y1, n1) in zip(points_sorted, points_sorted[1:]):
        if x0 <= x <= x1 and x1 > x0:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0), (n0, n1)
    return None, None


def stage_table(cfg, protocol, case, work):
    lz = protocol['pruning']['latency']
    tol = lz['matched_latency_tolerance']
    gt = lz['gate_threads']
    rows, analysis = [], {}
    fmt = (lambda v, d=2: '' if v is None else f'{v:.{d}f}')
    for net_name in case['networks']:
        net = C.network(protocol, net_name)
        nano = net['nano_reference']
        lat = require(croot(cfg, C.lat_case(net_name)), 'latency')['timing']
        gate = require(croot(cfg, C.lat_case(net_name)), 'gate')
        ms = (lambda v, th: lat[v][f't{th}']['median_ms'])
        dv2 = require(croot(cfg, C.dense_v2_case(net_name)), 'accuracy-native-4')['accuracy']
        na = require(croot(cfg, C.nano_case(protocol, net_name)), 'accuracy-native-4')['accuracy']
        p2a_c = C.p2a_root(cfg, f'{nano}-c-s42') / 'completed' / 'accuracy-native-4.json'
        base = [{'network': net_name, 'variant': f'{nano} dense (untouched)', 'level': None, 'arm': '-', 'seed': None,
                 'epochs': None, 'AP': na['AP'], 'APsmall': na['APsmall'], 'latency_variant': nano},
                {'network': net_name, 'variant': f'{net_name} dense-v2', 'level': None, 'arm': '-', 'seed': None,
                 'epochs': None, 'AP': dv2['AP'], 'APsmall': dv2['APsmall'], 'latency_variant': 'dense-v2'}]
        if p2a_c.exists():
            pc = read(p2a_c)
            base.append({'network': net_name, 'variant': f'{nano} P2a control C s42 (30 ep, reference)', 'level': None,
                         'arm': 'C', 'seed': 42, 'epochs': 30, 'AP': pc['accuracy']['AP'], 'APsmall': pc['accuracy']['APsmall'],
                         'latency_variant': nano, 'source': str(p2a_c), 'source_sha256': sha(p2a_c)})
        select = maybe(cfg, C.select_case(net_name), 'select')
        recs = []
        for c in protocol['cases']:
            if c['kind'] not in ('recover', 'recover-kd') or c['network'] != net_name:
                continue
            level = c['level'] if c['level'] != 'best' else (select['best_level'] if select else None)
            if level is None:
                continue
            acc = maybe(cfg, c['id'], 'accuracy-native-4')
            if acc is None:
                continue
            onnx = maybe(cfg, c['id'], 'accuracy-onnx-4')
            recs.append({'network': net_name, 'variant': c['id'], 'level': level,
                         'arm': 'FT' if c['kind'] == 'recover' else f"KD-A({protocol['kd']['teachers'][c['teacher']]})",
                         'seed': c['seed'], 'epochs': c.get('epochs', 30), 'AP': acc['accuracy']['AP'],
                         'APsmall': acc['accuracy']['APsmall'], 'onnx_AP': onnx['accuracy']['AP'] if onnx else None,
                         'collapse_passed': has(cfg, c['id'], 'collapse'), 'latency_variant': level})
        g = {r['level']: r for r in gate['table']}
        for r in base + recs:
            v = r['latency_variant']
            r.update({f'ms_{th}t': ms(v, th) for th in lz['threads']})
            r.update({f'ratio_vs_nano_{th}t': ms(v, th) / ms(nano, th) for th in lz['threads']})
            r['delta_AP_vs_nano_points'] = 100 * (r['AP'] - na['AP'])
            if r['level']:
                r['mac_reduction'] = g[r['level']]['achieved_mac_reduction']
                r['holdout_AP_pre_recovery'] = g[r['level']]['holdout_AP_pre_recovery']
        best_by_level = {}
        for r in recs:
            if r['seed'] == 42 and r['epochs'] == 30 and r['collapse_passed']:
                best_by_level[r['level']] = max(best_by_level.get(r['level'], -1), r['AP'])
        nano_ms = ms(nano, gt)
        curve = sorted([(ms('dense-v2', gt), dv2['AP'], 'dense-v2')] + [(ms(lv, gt), ap, lv) for lv, ap in best_by_level.items()])
        matched = [n for x, y, n in curve if abs(x / nano_ms - 1) <= tol]
        y, between = _interp(curve, nano_ms)
        fastest = curve[0] if curve else None
        analysis[net_name] = {
            'nano_ms': nano_ms, 'nano_AP': na['AP'], 'threads': gt, 'curve': curve, 'matched_within_tolerance': matched,
            'interpolated_AP_at_nano_latency': y, 'interpolated_between': between,
            'nano_latency_reached': fastest is not None and fastest[0] <= nano_ms * (1 + tol),
            'fastest_point': fastest, 'fastest_ratio_vs_nano': fastest[0] / nano_ms if fastest else None,
            'dominates_nano': any(x <= nano_ms * (1 + tol) and ap > na['AP'] for x, ap, _ in curve),
            'note': 'AP = development1000 native PyTorch; latency = quick in-job OV BF16 network-only estimate (stud-3, '
                    'holdout images); reportable CPU numbers come from a p2_eval_cpu_20261024-style evaluation'}
        rows += base + recs
    keys = ['network', 'variant', 'level', 'arm', 'seed', 'epochs', 'AP', 'APsmall', 'onnx_AP', 'collapse_passed',
            'mac_reduction', 'holdout_AP_pre_recovery'] + [f'ms_{th}t' for th in lz['threads']] + \
           [f'ratio_vs_nano_{th}t' for th in lz['threads']] + ['delta_AP_vs_nano_points']
    with (work / 'compare.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    lines = [f"# {C.STUDY} - {case['id']}", '',
             'AP: development1000, native PyTorch, frozen scorer (x100). Latency: OV BF16 network-only quick estimate '
             '(stud-3, ms, median of round medians). Pre-recovery AP: holdout500.', '',
             '| Network | Variant | Level | Arm | Seed | Ep | AP | AP-small | dAP vs nano | ' +
             ' | '.join(f'{th}t ms | {th}t x nano' for th in lz['threads']) + ' | MAC red. | pre-rec. holdout AP | collapse ok |',
             '|---|---|---|---|---:|---:|---:|---:|---:|' + '---:|---:|' * len(lz['threads']) + '---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['network']} | {r['variant']} | {r.get('level') or ''} | {r['arm']} | {r.get('seed') or ''} | "
                     f"{r.get('epochs') or ''} | {fmt(100 * r['AP'])} | {fmt(100 * r['APsmall'])} | {fmt(r['delta_AP_vs_nano_points'])} | "
                     + ' | '.join(f"{fmt(r[f'ms_{th}t'])} | {fmt(r[f'ratio_vs_nano_{th}t'], 3)}" for th in lz['threads'])
                     + f" | {fmt(100 * r['mac_reduction'], 1) if r.get('mac_reduction') is not None else ''} | "
                       f"{fmt(100 * r['holdout_AP_pre_recovery']) if r.get('holdout_AP_pre_recovery') is not None else ''} | "
                       f"{'' if 'collapse_passed' not in r else ('yes' if r['collapse_passed'] else 'NO')} |")
    lines += ['', '## Matched-latency analysis', '']
    for n, a in analysis.items():
        reach = ('reached' if a['nano_latency_reached'] else
                 f"NOT reached (fastest point {a['fastest_point'][2]} at {a['fastest_ratio_vs_nano']:.3f}x nano)")
        interp = (f"interpolated AP at nano latency {100 * a['interpolated_AP_at_nano_latency']:.2f} "
                  f"(between {a['interpolated_between']})" if a['interpolated_AP_at_nano_latency'] is not None else 'no interpolation (not bracketed)')
        lines.append(f"- {n}: nano {a['nano_ms']:.2f} ms ({a['threads']}t), AP {100 * a['nano_AP']:.2f}; nano latency {reach}; "
                     f"matched (+/-{100 * tol:.0f}%): {a['matched_within_tolerance'] or 'none'}; {interp}; "
                     f"pruned s dominates nano: {a['dominates_nano']}")
    (work / 'compare.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write(work / 'compare.json', {'rows': rows, 'analysis': analysis})
    out = C.study_root(cfg) / 'results' / f"{case['id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'rows': len(rows), 'analysis': analysis, 'table_md': str(work / 'compare.md'), 'table_csv': str(work / 'compare.csv')}


# ---------------------------------------------------------------- worker
def dispatch(cfg, protocol, p2a, case, stage, work):
    import p2b_run as B
    kind = case['kind']
    name, _, arg = stage.partition('.')
    if kind == 'prep':
        return B.stage_holdout(cfg, protocol, work) if stage == 'holdout' else B.stage_overlay(cfg, protocol, work)
    if stage == 'caps':
        return stage_caps(cfg, protocol, case)
    if stage == 'decide':
        return stage_decide(cfg, protocol, case)
    if stage == 'gate':
        return stage_gate(cfg, protocol, case)
    if stage == 'select':
        return stage_select(cfg, protocol, case)
    if stage == 'table':
        return stage_table(cfg, protocol, case, work)
    if stage == 'collapse':
        return stage_collapse(cfg, protocol, case)
    if stage == 'latency':
        return stage_latency(cfg, protocol, case, work)
    if stage == 'integrity':
        return stage_integrity(cfg)
    dev = B.device(cfg)
    if kind == 'sensitivity':
        if stage == 'convert':
            return B.stage_convert(cfg, protocol, case, work, dev)
        if stage == 'importance':
            return B.stage_importance(cfg, protocol, p2a, case, work, dev)
        if stage == 'holdout-dense':
            return B.stage_holdout_dense(cfg, protocol, p2a, case, work, dev)
        if name == 'stage':
            value = B.stage_sensitivity(cfg, sensitivity_view(protocol), p2a, case, arg, work, dev)
            value['round_to'] = protocol['pruning']['sensitivity_round_to']
            return value
    if kind in ('trajectory', 'rqual-arm'):
        if name == 'step':
            return stage_step(cfg, protocol, p2a, case, int(arg), work, dev)
        if name == 'ft':
            return stage_ft(cfg, protocol, p2a, case, int(arg), work)
        if stage == 'post':
            return stage_post(cfg, protocol, p2a, case, work)
        if stage == 'holdout':
            return stage_rq_holdout(cfg, protocol, case, work, dev)
        if stage == 'export':
            path = require(croot(cfg, case['id']), f'step.{C.steps(protocol)}')['checkpoint']
            value = B.export_net(cfg, protocol, case, path, work, dev)
            value['variant'] = f"{case['level']} (pre-recovery graph)"
            return value
        if stage == 'ablation-r16':
            ab = protocol['pruning']['ablation']
            value = stage_step(cfg, protocol, p2a, case, C.steps(protocol), work, dev, round_to=ab['round_to'],
                               role=f"{case['network']} {case['level']} final step, round_to {ab['round_to']} (latency ablation)")
            value['scope'] = ab['scope']
            return value
    if stage == 'export-raw':
        return stage_export_raw(cfg, protocol, case, work, dev)
    if kind in ('recover', 'recover-kd', 'evaluate', 'resolution'):
        B.start_checkpoint = start_checkpoint  # rebinding inside this fresh worker process only
        B.recipe = recipe_for
        rc = resolved(cfg, protocol, case)
        value = B.dispatch(cfg, protocol, p2a_effective(p2a, rc), rc, stage, work)
        if rc.get('level_resolved_from'):
            value['level_resolved'] = {'level': rc['level'], 'from': rc['level_resolved_from']}
        return value
    raise ValueError(f'Unknown stage {stage} for {kind}')


def worker(cfg, case, root, stage):
    import p2b_run as B
    protocol = C.load_protocol(cfg)
    p2a = C.load_p2a_protocol(cfg)
    if stage not in C.stage_sequence(protocol, case):
        raise ValueError('Stage does not belong to the case')
    allocation_gate(protocol['slurm']['min_cpus'])
    if C.identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'case': case['id'], 'work': str(work)}
    write(work / 'status.json', report)
    started = time.monotonic()
    try:
        import p2b_modules  # noqa: F401  (pickled pruned YOLO checkpoints reference p2b_modules.C2fV2)
        report['hardware'] = B.configure_worker(cfg, protocol, C.stage_threads(protocol, stage))
        value = dispatch(cfg, protocol, p2a, case, stage, work)
        report.update(value, status='passed', seconds=time.monotonic() - started)
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(), seconds=time.monotonic() - started)
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
SUMMARY_KEYS = ('accuracy', 'recipe', 'chosen', 'capped', 'levels_passing', 'graph', 'checkpoint', 'macs', 'params',
                'mac_reduction', 'drop_points', 'drop_points_vs_dense_v2', 'target_mac_reduction', 'best_level',
                'loss_points_vs_dense_v2', 'conversion_parity_points', 'reachable')


def summarize(cfg, case, root):
    protocol = C.load_protocol(cfg)
    rows = []
    for stage in C.stage_sequence(protocol, case):
        row = {'stage': stage, 'status': 'incomplete'}
        try:
            value = require(root, stage)
            row['status'] = 'passed'
            for key in SUMMARY_KEYS:
                if key in value:
                    row[key] = value[key]
            if 'holdout' in value and isinstance(value['holdout'], dict) and 'accuracy' in value['holdout']:
                row['holdout'] = value['holdout']['accuracy']
            if stage == 'train' or stage.startswith(('ft.', 'post')):
                row['batch_hash_list_sha256'] = value['train']['batch_hash_list_sha256']
                row['wall_seconds'] = value['train']['wall_seconds']
        except Exception as error:
            row['reason'] = str(error)
            failed = sorted((root / 'attempts' / stage).glob('*/status.json')) if (root / 'attempts' / stage).exists() else []
            if failed:
                row['last_attempt_error'] = read(failed[-1]).get('error')
        rows.append(row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'partial', 'case': case,
               'stages': rows, 'AP_units': 'accuracy 0-1; deltas in AP points',
               'selection': 'development1000 only through the frozen scorer on final-epoch checkpoints; holdout500 for '
                            'sensitivity, pre-recovery screening and recipe qualification'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    protocol = C.load_protocol(cfg)
    fmt = (lambda v: '' if v is None else f'{100 * v:.2f}')
    lines = ['| Case | Stage | Status | AP | AP-small | Note |', '|---|---|---|---:|---:|---|']
    for case in protocol['cases']:
        path = croot(cfg, case['id']) / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | not run | | | |")
            continue
        for r in read(path)['stages']:
            a = r.get('accuracy') or r.get('holdout') or {}
            note = (r.get('last_attempt_error') or r.get('reason') or '')[:140] if r['status'] != 'passed' else ''
            if r['status'] == 'passed':
                if 'capped' in r:
                    note = f"capped: {r['capped']}"
                elif 'levels_passing' in r:
                    note = f"levels passing: {r['levels_passing']}"
                elif 'recipe' in r:
                    note = f"recipe {r['recipe']}"
                elif 'best_level' in r:
                    note = f"best level {r['best_level']}"
                elif 'mac_reduction' in r and r['stage'].startswith(('step.', 'ablation')):
                    note = f"MACs -{100 * r['mac_reduction']:.1f}% (holdout500)"
                elif 'loss_points_vs_dense_v2' in r:
                    note = f"-{r['loss_points_vs_dense_v2']:.2f} pts vs dense-v2"
            lines.append(f"| {case['id']} | {r['stage']} | {r['status']} | {fmt(a.get('AP'))} | {fmt(a.get('APsmall'))} | {note} |")
    text = (f'# {C.STUDY} results\n\nAP rows: development1000 (frozen scorer) for accuracy-* stages, adaptation-holdout500 '
            'for sensitivity/step/holdout stages. Latency: lat-<net>/completed/latency.json (OV BF16 network-only, stud-3).\n\n'
            + '\n'.join(lines) + '\n')
    out = C.study_root(cfg) / 'results' / 'study-summary.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def stage_env(cfg, protocol, stage):
    threads = str(C.stage_threads(protocol, stage))
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', PYTHONHASHSEED='0')
    site = str(Path(cfg['pruning_overlay']) / 'site')
    env['PYTHONPATH'] = site + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def suite(cfg, case, settings_path):
    protocol = C.load_protocol(cfg)
    allocation_gate(protocol['slurm']['min_cpus'])
    root = croot(cfg, case['id'])
    root.mkdir(parents=True, exist_ok=True)
    frozen = C.identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in C.stage_sequence(protocol, case):
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=stage_env(cfg, protocol, stage), stdout=output,
                                      stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
            if code != 0:
                break  # every later stage of a case depends on the earlier ones (fail closed)
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'suite', 'all', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--jobs', action='store_true', help='plan: also print the job list with dependencies')
    args = parser.parse_args()
    cfg = read(args.settings)
    protocol = C.load_protocol(cfg)
    if args.mode == 'plan':
        print(C.plan_text(protocol, args.verbose, args.jobs))
        return
    if args.mode == 'summarize':
        for cid in args.case or [c['id'] for c in protocol['cases']]:
            root = croot(cfg, cid)
            if root.exists():
                print(cid, summarize(cfg, C.case_by_id(protocol, cid), root)['status'])
        print(study_table(cfg))
        return
    if not args.case:
        parser.error('--case is required for suite/all/worker')
    if args.mode == 'worker':
        if len(args.case) != 1 or not args.stage:
            parser.error('worker needs exactly one --case and --stage')
        case = C.case_by_id(protocol, args.case[0])
        worker(cfg, case, croot(cfg, case['id']), args.stage)
        return
    statuses = {}
    for cid in args.case:
        case = C.case_by_id(protocol, cid)
        try:
            statuses[cid] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[cid] = f'error: {error}'
            traceback.print_exc()
        print('CASE', cid, statuses[cid], flush=True)
        if args.mode == 'suite' or (statuses[cid] != 'passed' and cfg.get('stop_after_failed_case', True)):
            break
    study_table(cfg)
    write(C.study_root(cfg) / 'results' / f"status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)
    if any(v != 'passed' for v in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
