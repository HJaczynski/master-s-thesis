"""final-boot-20261106 local analysis: per-arm / paired-difference / straight-line + frontier gap CIs from the Eden
bootstrap replicates (job 1938520). Usage: python analyze_boot.py <boot_out dir> <timing csv> <verdict csv> <val csv> <p3_lines dir> <out csv>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

boot, tim_csv, verd_csv, val_csv, p3dir, out_csv = sys.argv[1:7]
sys.path.insert(0, p3dir)
import p3_lines as LN

MET = ['AP', 'AP50', 'APsmall']; B = 1000; SEED = 20261106; MARGIN = 0.5
FAMILY = {'yolo26': {'nano': 'yolo26n', 'dense_s': 'yolo26s'}, 'yolo11': {'nano': 'yolo11n', 'dense_s': 'yolo11s'}}
gate = json.load(open(Path(boot) / 'gate.json'))
assert gate['passed'] and gate['env']['B'] == B and gate['env']['seed'] == SEED
pt = {x['arm']: np.array([x['numpy_identity'][k] for k in MET]) for x in gate['arms']}
reps = {a: np.load(Path(boot) / 'replicates' / (a.replace('/', '__') + '.npy')) for a in pt}
assert all(x.shape == (B, 3) for x in reps.values())
tim = pd.read_csv(tim_csv); v = pd.read_csv(verd_csv); val = pd.read_csv(val_csv)
assert set(val['arm']) == set(pt) == set(tim['arm'])


def ci(x):
    lo, hi = np.quantile(x, [0.025, 0.975]); return float(lo), float(hi)


def differences():
    D = []
    nets = ['yolo26n', 'yolo11n', 'yolo26s', 'yolo11s', 'yolo26s-p20-kd', 'yolo11s-p30-kd']
    pm = ['bf16/none', 'int8-mixed/none', 'int8-mixed/vnni', 'int8-mixed/avx2vnni', 'int8-mixed/avx2']
    for n in nets:
        for x in pm: D.append(('format_vs_fp32', f'cpu/{n}/{x}', f'cpu/{n}/fp32/none'))
    for n in ['yolo26n', 'yolo11n', 'yolo26s', 'yolo11s']: D.append(('format_vs_fp32', f'gpu/{n}/fp16/trt-b1', f'cpu/{n}/fp32/none'))
    for q in ['yolo26n-qat', 'yolo26n-qatkd', 'yolo11n-qat', 'yolo11n-qatkd']:
        D.append(('format_vs_fp32', f'cpu/{q}/int8/none', f'cpu/{q[:7]}/fp32/none'))
        D.append(('nano_qat_vs_ptq', f'cpu/{q}/int8/none', f'cpu/{q[:7]}/int8-mixed/none'))
    for q in ['yolo26s-p20-qat/int8/none', 'yolo26s-p20-qatkd/int8/none', 'yolo26s-p20-qatkd/int8/avx2vnni',
              'yolo26s-p20-ptq/int8/none', 'yolo26s-p20-ptq/int8/avx2vnni']:
        D.append(('format_vs_fp32', f'cpu/{q}', 'cpu/yolo26s-p20-kd/fp32/none'))
    D += [('p20_qat_vs_ptq', 'cpu/yolo26s-p20-qat/int8/none', 'cpu/yolo26s-p20-ptq/int8/none'),
          ('p20_qat_vs_ptq', 'cpu/yolo26s-p20-qatkd/int8/none', 'cpu/yolo26s-p20-ptq/int8/none'),
          ('p20_qat_vs_ptq', 'cpu/yolo26s-p20-qatkd/int8/avx2vnni', 'cpu/yolo26s-p20-ptq/int8/avx2vnni'),
          ('p20_qat_vs_ptq', 'cpu/yolo26s-p20-qatkd/int8/none', 'cpu/yolo26s-p20-qat/int8/none')]
    allpm = ['fp32/none'] + pm
    for fam, pr, nano, s in (('p20', 'yolo26s-p20-kd', 'yolo26n', 'yolo26s'), ('p30', 'yolo11s-p30-kd', 'yolo11n', 'yolo11s')):
        for x in allpm:
            D.append((f'{fam}_vs_dense', f'cpu/{pr}/{x}', f'cpu/{nano}/{x}')); D.append((f'{fam}_vs_dense', f'cpu/{pr}/{x}', f'cpu/{s}/{x}'))
    for q, x in (('yolo26s-p20-qat/int8/none', 'int8-mixed/none'), ('yolo26s-p20-qatkd/int8/none', 'int8-mixed/none'),
                 ('yolo26s-p20-qatkd/int8/avx2vnni', 'int8-mixed/avx2vnni')):
        D.append(('p20_vs_dense', f'cpu/{q}', f'cpu/yolo26n/{x}')); D.append(('p20_vs_dense', f'cpu/{q}', f'cpu/yolo26s/{x}'))
    for x in allpm: D.append(('yolo26s_vs_yolo11s', f'cpu/yolo26s/{x}', f'cpu/yolo11s/{x}'))
    D.append(('yolo26s_vs_yolo11s', 'gpu/yolo26s/fp16/trt-b1', 'gpu/yolo11s/fp16/trt-b1'))
    for x in allpm: D.append(('yolo26n_vs_yolo11n_extra', f'cpu/yolo26n/{x}', f'cpu/yolo11n/{x}'))
    D.append(('yolo26n_vs_yolo11n_extra', 'gpu/yolo26n/fp16/trt-b1', 'gpu/yolo11n/fp16/trt-b1'))
    for _, a, b in D: assert a in pt and b in pt, (a, b)
    return D


def structure():
    S = []
    cpu = tim[tim['mode'] != 'gpu']
    for (mode, threads, family), g in cpu.groupby(['mode', 'threads', 'family']):
        fam = FAMILY[family]; dense = g[g['network'].isin([fam['nano'], fam['dense_s']])]
        cands = g[g['group'].isin(['pruned-kd']) | g['network'].isin(['yolo26s-p20-qat', 'yolo26s-p20-qatkd'])]
        for metric, lat in (('e2e', 'e2e_ms'), ('network', 'network_ms')):
            dpts = [(float(x[lat]), x['arm'], f"{x['network']}:{x['variant']}") for _, x in dense.iterrows()]
            for _, c in cands.iterrows():
                nano = dense[(dense['network'] == fam['nano']) & (dense['variant'] == c['variant'])]
                ds = dense[(dense['network'] == fam['dense_s']) & (dense['variant'] == c['variant'])]
                assert len(nano) == 1 and len(ds) == 1
                nano, ds = nano.iloc[0], ds.iloc[0]
                S.append(dict(mode=mode, threads=int(threads), metric=metric, candidate=c['network'], variant=c['variant'],
                              arm=c['arm'], lat=float(c[lat]), nano=(float(nano[lat]), nano['arm']),
                              s=(float(ds[lat]), ds['arm']), dense=dpts))
    return S


def gaps(S, ap):
    out = []
    for t in S:
        env, _ = LN.line_envelope((t['nano'][0], ap[t['nano'][1]]), (t['s'][0], ap[t['s'][1]]))
        lref, lpos, _ = LN.reference_ap(env, t['lat'])
        front = LN.pareto([(l, ap[a], lab) for l, a, lab in t['dense']])
        fref, fpos, _ = LN.reference_ap(front, t['lat'])
        out.append((ap[t['arm']] - lref, ap[t['arm']] - fref, lpos, fpos, ' '.join(p[2] for p in front)))
    return out


def ci_verdict(lo, hi, m=MARGIN):
    return 'below' if hi < -m else 'above' if lo > m else 'on' if (lo > -m and hi < m) else 'undetermined'


rows = []
def rec(kind, cat, name, a, b, metric, point, samp, **kw):
    lo, hi = ci(samp)
    d = dict(kind=kind, category=cat, name=name, arm_a=a, arm_b=b, metric=metric, point=point, ci_low=lo, ci_high=hi,
             boot_se=float(np.std(samp, ddof=1)), B=B, seed=SEED, ci_level=0.95,
             ci_excludes_0=('' if kind == 'arm' else bool(lo > 0 or hi < 0)),
             boot_mean=float(np.mean(samp)), basic_low=2 * point - hi, basic_high=2 * point - lo,
             basic_excludes_0=('' if kind == 'arm' else bool(2 * point - hi > 0 or 2 * point - lo < 0)))
    d.update(kw); rows.append(d)

for a in val['arm']:
    for mi, m in enumerate(MET): rec('arm', 'arm', a, a, '', m, pt[a][mi], reps[a][:, mi])
for cat, a, b in differences():
    for mi, m in enumerate(MET): rec('difference', cat, f'{a} - {b}', a, b, m, pt[a][mi] - pt[b][mi], reps[a][:, mi] - reps[b][:, mi])
S = structure(); assert len(S) == 60
g_pt = gaps(S, {a: pt[a][0] for a in pt})
g_b = np.array([[(x[0], x[1]) for x in gaps(S, {a: reps[a][b, 0] for a in pt})] for b in range(B)])
vk = v.set_index(['mode', 'threads', 'metric', 'candidate', 'variant'])
for j, t in enumerate(S):
    fz = vk.loc[(t['mode'], t['threads'], t['metric'], t['candidate'], t['variant'])]
    name = f"{t['mode']}/{t['threads']}t/{t['metric']}/{t['candidate']}:{t['variant']}"
    for col, kind, lab in ((0, 'line_gap', 'val_line_verdict'), (1, 'frontier_gap', 'val_frontier_verdict')):
        samp = g_b[:, j, col]; lo, hi = ci(samp)
        rec(kind, kind, name, t['arm'], (f"{t['nano'][1]} | {t['s'][1]}" if col == 0 else g_pt[j][4]), 'AP', g_pt[j][col], samp,
            mode=t['mode'], threads=t['threads'], latency_metric=t['metric'], latency_ms=t['lat'], position=g_pt[j][2 + col],
            frozen_gap=float(fz['val_line_gap'] if col == 0 else fz['val_frontier_gap']), frozen_verdict=fz[lab],
            ci_verdict_margin05=ci_verdict(lo, hi), basic_verdict_margin05=ci_verdict(2 * g_pt[j][col] - hi, 2 * g_pt[j][col] - lo))
out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False, float_format='%.4f')
print(out_csv, out.shape, out.kind.value_counts().to_dict())
