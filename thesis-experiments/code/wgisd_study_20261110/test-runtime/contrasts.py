"""Offline step-6 contrasts from test-read/test-results.csv and bootstrap-AP.csv (paired image bootstrap, 3-seed means)."""
import numpy as np, pandas as pd
FAM = {'yolo26': 'p20', 'yolo11': 'p30'}
def groups(fam):
    lv = FAM[fam]; s = (42, 43, 44)
    return {'dense n': [f'{fam}n-i640-s{x}' for x in s], 'dense s': [f'{fam}s-i640-s{x}' for x in s],
            'dense-KD n': [f'{fam}n-p0-kd-i640-s{x}' for x in s], 'dense-KD s': [f'{fam}s-p0-kd-i640-s{x}' for x in s],
            'pruned+FT': [f'{fam}s-{lv}-ft-i640-s{x}' for x in s], 'pruned+KD': [f'{fam}s-{lv}-kd-i640-s{x}' for x in s],
            'unpruned control': [f'{fam}s-p0-ctl-i640-s{x}' for x in s]}
DIFFS = [('pruned+KD', 'dense s'), ('pruned+KD', 'dense-KD s'), ('dense-KD s', 'dense s'), ('pruned+FT', 'dense s'), ('dense-KD n', 'dense n'), ('pruned+KD', 'pruned+FT'), ('unpruned control', 'dense s')]
def weight(lat_c, lat_n, lat_s):
    if lat_s <= lat_n: raise ValueError('degenerate line')
    return min(1.0, max(0.0, (lat_c - lat_n) / (lat_s - lat_n)))   # outside the bracket the nearer endpoint is the reference (P3 rule)
def run(results_csv, boot_csv, latency_csv):
    res = pd.read_csv(results_csv).set_index('id'); boot = pd.read_csv(boot_csv).drop(columns='b'); lat = pd.read_csv(latency_csv)
    out = []
    for fam in FAM:
        G = groups(fam)
        for prec in ('fp32', 'bf16', 'int8'):
            ids = {g: [f'{t}-640-{prec}' for t in tags] for g, tags in G.items()}
            point = {g: res.loc[v, 'test_AP'].mean() for g, v in ids.items()}; samp = {g: boot[v].mean(axis=1).values for g, v in ids.items()}
            def add(kind, label, est, s, extra=None):
                lo, hi = np.percentile(s, [2.5, 97.5])
                out.append(dict(family=fam, precision=prec, kind=kind, contrast=label, estimate=est, ci_lo=lo, ci_hi=hi, p_le_0=float((s <= 0).mean()), **(extra or {})))
            for a, b in DIFFS: add('difference', f'{a} - {b}', point[a] - point[b], samp[a] - samp[b])
            modes = [('none', 'uncapped')] + ([('avx2vnni', 'AVX2-VNNI')] if prec != 'bf16' else [])
            for mode, mlab in modes:
                L = lat[(lat.isa_mode == mode) & (lat.precision == prec)].set_index('tag').decode_inclusive_median_ms
                w = weight(L[f'{fam}s-{FAM[fam]}-kd-i640-s42'], L[f'{fam}n-i640-s42'], L[f'{fam}s-i640-s42'])
                for ln, (n_, s_) in (('dense line', ('dense n', 'dense s')), ('KD-trained dense line', ('dense-KD n', 'dense-KD s'))):
                    ref_p = point[n_] + w * (point[s_] - point[n_]); ref_s = samp[n_] + w * (samp[s_] - samp[n_])
                    add('line gap', f'pruned+KD vs {ln} ({mlab})', point['pruned+KD'] - ref_p, samp['pruned+KD'] - ref_s, {'line_weight': w})
    return pd.DataFrame(out)
