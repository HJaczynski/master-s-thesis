"""Final accuracy-latency analysis: val2017 'final' AP (final-val-20261103) x final timing (final-timing-20261104).

Straight-line and dense-frontier tests use p3_lines.py (P3) unchanged: per (mode, threads, family, metric), the line
through dense nano and dense s of the candidate's own precision variant, and the upper Pareto envelope of all dense
nano/s points of that mode; margin 0.5 AP; gap range from the round-median latency range.
"""
from __future__ import annotations
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'p3_pipeline_cpu_20261029'))
import p3_lines as LN  # noqa: E402

MARGIN = 0.5
FAMILY = {'yolo26': {'nano': 'yolo26n', 'dense_s': 'yolo26s'}, 'yolo11': {'nano': 'yolo11n', 'dense_s': 'yolo11s'}}
BASE_NET = {'yolo26n-qat': 'yolo26n', 'yolo26n-qatkd': 'yolo26n', 'yolo11n-qat': 'yolo11n', 'yolo11n-qatkd': 'yolo11n',
            'yolo26s-p20-qat': 'yolo26s-p20-kd', 'yolo26s-p20-qatkd': 'yolo26s-p20-kd', 'yolo26s-p20-ptq': 'yolo26s-p20-kd'}


def parse(arm_id):
    kind, net, prec, mode = arm_id.split('/')
    variant = 'fp32' if prec == 'fp32' else 'bf16' if prec == 'bf16' else 'fp16' if prec == 'fp16' else 'int8'
    return kind, net, variant, ('gpu' if kind == 'gpu' else mode)


def build_table(summary_rows, arms, val):
    arm_info = {a['id']: a for a in arms}
    v = val.set_index('arm')
    rows = []
    for r in summary_rows:
        a = arm_info[r['arm']]
        kind, net, variant, mode = parse(r['arm'])
        rec = {'arm': r['arm'], 'group': a['group'], 'network': net, 'family': 'yolo26' if net.startswith('yolo26') else 'yolo11',
               'variant': variant, 'mode': mode, 'threads': r['threads'], 'rounds': r['rounds'],
               'val_AP': v.loc[r['arm'], 'val_AP'], 'val_AP50': v.loc[r['arm'], 'val_AP50'],
               'val_APsmall': v.loc[r['arm'], 'val_APsmall'], 'dev_AP': v.loc[r['arm'], 'dev_AP'],
               'dev_APsmall': v.loc[r['arm'], 'dev_APsmall']}
        for k in ('e2e_ms', 'e2e_spread', 'network_ms', 'network_spread', 'direct_ms', 'preprocess_ms', 'postprocess_ms',
                  'p95_ms', 'engine_ms', 'engine_spread', 'coco_rows_e2e_ms', 'other_user_processes', 'no_turbo'):
            rec[k] = r.get(k)
        rm = r.get('e2e_round_medians') or []
        rec['e2e_round_min'], rec['e2e_round_max'] = (min(rm), max(rm)) if rm else (None, None)
        rec['net_round_min'], rec['net_round_max'] = r.get('network_round_min'), r.get('network_round_max')
        rec['governor'] = ','.join(sorted(set((r.get('governor') or {}).values()))) if r.get('governor') else None
        rows.append(rec)
    df = pd.DataFrame(rows)
    # ratios vs FP32 / BF16 of the same (base) network, same threads, CPU arms; GPU vs CPU FP32 4t
    idx = {(x.network, x.variant, x.mode, x.threads): x for x in df.itertuples()}
    for col in ('ratio_e2e_vs_fp32', 'ratio_e2e_vs_bf16', 'ratio_net_vs_fp32', 'ratio_net_vs_bf16'):
        df[col] = None
    for i, x in df.iterrows():
        base = BASE_NET.get(x.network, x.network)
        for ref, tag in (('fp32', 'fp32'), ('bf16', 'bf16')):
            y = idx.get((base, ref, 'none', x.threads))
            if y is None:
                continue
            df.at[i, f'ratio_e2e_vs_{tag}'] = x.e2e_ms / y.e2e_ms
            if x.network_ms is not None and not pd.isna(x.network_ms):
                df.at[i, f'ratio_net_vs_{tag}'] = x.network_ms / y.network_ms
    return df


def tests(df, ap_col):
    out = []
    cpu = df[df['mode'] != 'gpu']
    for (mode, threads, family), g in cpu.groupby(['mode', 'threads', 'family']):
        fam = FAMILY[family]
        dense = g[g['network'].isin([fam['nano'], fam['dense_s']])]
        cands = g[g['group'].isin(['pruned-kd']) | g['network'].isin(['yolo26s-p20-qat', 'yolo26s-p20-qatkd'])]
        for metric, lat, lo, hi in (('e2e', 'e2e_ms', 'e2e_round_min', 'e2e_round_max'),
                                    ('network', 'network_ms', 'net_round_min', 'net_round_max')):
            pts = [(r[lat], r[ap_col], f"{r['network']}:{r['variant']}") for _, r in dense.iterrows()]
            frontier = LN.pareto(pts)
            for _, c in cands.iterrows():
                rec = {'mode': mode, 'threads': threads, 'family': family, 'metric': metric, 'candidate': c['network'],
                       'variant': c['variant'], 'AP_source': ap_col, 'AP': c[ap_col], 'latency_ms': c[lat]}
                rng = (c[lo], c[hi]) if c[lo] is not None and not pd.isna(c[lo]) else None
                nano = dense[(dense['network'] == fam['nano']) & (dense['variant'] == c['variant'])]
                ds = dense[(dense['network'] == fam['dense_s']) & (dense['variant'] == c['variant'])]
                if len(nano) == 1 and len(ds) == 1:
                    n0, s0 = nano.iloc[0], ds.iloc[0]
                    env, degenerate = LN.line_envelope((n0[lat], n0[ap_col]), (s0[lat], s0[ap_col]))
                    gr = LN.gap_record((c[lat], c[ap_col]), env, MARGIN, rng)
                    rec.update({f'line_{k}': v for k, v in gr.items()}, line_degenerate=degenerate)
                if frontier:
                    gr = LN.gap_record((c[lat], c[ap_col]), frontier, MARGIN, rng)
                    rec.update({f'frontier_{k}': v for k, v in gr.items()},
                               frontier_points=' '.join(p[2] for p in frontier))
                out.append(rec)
    return pd.DataFrame(out)
