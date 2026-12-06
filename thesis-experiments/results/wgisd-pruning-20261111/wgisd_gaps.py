"""WGISD pruned-arm gaps to the dense nano-s line and the dense frontier (COCO P3 rule, p3_lines.py unchanged, margin 0.5 AP points).
Input: resource-results-prune.csv (all 8 tags timed in one stud-1 job). Output: wgisd-pruning-gaps.csv."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_lines as LN
MARGIN = 0.5
FAM = {'yolo26': ('yolo26n-i640-s42', 'yolo26s-i640-s42'), 'yolo11': ('yolo11n-i640-s42', 'yolo11s-i640-s42')}
METRICS = {'e2e': ('decode_inclusive_median_ms', 'decode_inclusive_min_ms', 'decode_inclusive_max_ms'), 'network': ('decode_excluded_median_ms', None, None)}
def main(path, out, kd_accuracy=None):
    """kd_accuracy: optional CSV (tag, precision, val_AP) of the dense-KD models. When given, the dense reference points take the
    accuracy of the KD-trained dense seed-42 model of the same architecture and keep the measured dense latency (identical graph)."""
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try: r[k] = float(v)
            except (TypeError, ValueError): pass
    idx = {(r['tag'], r['precision'], r['isa_mode']): r for r in rows}
    if kd_accuracy:
        acc = {(r['tag'], r['precision']): float(r['val_AP']) for r in csv.DictReader(open(kd_accuracy))}
        for (tag, prec, mode), r in list(idx.items()):
            if tag in [x for pair in FAM.values() for x in pair]:
                kd_tag = tag.replace('-i640-s42', '-p0-kd-i640-s42')
                idx[(tag, prec, mode)] = dict(r, val_AP_uncapped=acc[(kd_tag, prec)], reference=kd_tag)
    res = []
    for fam, (nano, ds) in FAM.items():
        cands = sorted({r['tag'] for r in rows if r['tag'].startswith(fam + 's-p')})
        for mode in sorted({r['isa_mode'] for r in rows}):
            precs = sorted({r['precision'] for r in rows if r['isa_mode'] == mode})
            for metric, (lat, lo, hi) in METRICS.items():
                frontier = LN.pareto([(idx[(t, p, mode)][lat], idx[(t, p, mode)]['val_AP_uncapped'], f'{t}:{p}') for t in (nano, ds) for p in precs])
                for c in cands:
                    for p in precs:
                        r = idx[(c, p, mode)]; n = idx[(nano, p, mode)]; s = idx[(ds, p, mode)]
                        rng = (r[lo], r[hi]) if lo else None
                        env, deg = LN.line_envelope((n[lat], n['val_AP_uncapped']), (s[lat], s['val_AP_uncapped']))
                        g = LN.gap_record((r[lat], r['val_AP_uncapped']), env, MARGIN, rng); f = LN.gap_record((r[lat], r['val_AP_uncapped']), frontier, MARGIN, rng)
                        res.append(dict(family=fam, isa_mode=mode, metric=metric, candidate=c, precision=p, AP=r['val_AP_uncapped'], latency_ms=r[lat],
                                        nano_AP=n['val_AP_uncapped'], nano_ms=n[lat], dense_s_AP=s['val_AP_uncapped'], dense_s_ms=s[lat], line_degenerate=deg,
                                        **{f'line_{k}': v for k, v in g.items()}, **{f'frontier_{k}': v for k, v in f.items()}, frontier_points=' '.join(x[2] for x in frontier),
                                        ratio_vs_dense_s=r[lat] / s[lat], dAP_vs_dense_s=r['val_AP_uncapped'] - s['val_AP_uncapped']))
    keys = list(dict.fromkeys(k for r in res for k in r))
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(res)
    return res
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
