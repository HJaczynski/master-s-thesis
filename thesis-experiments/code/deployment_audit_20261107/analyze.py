"""Validate the saved read-only snapshot and produce reproducible audit tables.

Run from the repository root: python scripts/eden-experiments/deployment_audit_20261107/analyze.py
Only standard-library dependencies. Does not run inference or change frozen studies.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'artifacts/deployment-audit-20261107'


def csv_write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def main():
    snapshot = OUT / 'eden-snapshot.json'
    d = json.loads(snapshot.read_text())
    arms = d['arms']['arms']
    assert arms == d['timing_arms']['arms'], 'Accuracy/timing manifests differ'
    assert len(arms) == len({a['id'] for a in arms}) == 49
    files = d['model_files']
    assert all(f['exists'] and set(f['expected_sha256']) == {f['sha256']} for f in files.values())
    val = {v['id']: v for v in d['final_val_summary']}
    assert len(val) == 49 and all(v['status'] == 'passed' for v in val.values())
    inventory = []
    for a in arms:
        paths = [a['xml'], a['xml'][:-4] + '.bin'] if a['runtime'] == 'openvino' else [a['engine']]
        total = sum(files[p]['bytes'] for p in paths)
        v = val[a['id']]
        dev = d['dev_receipts'].get(a.get('dev_receipt'), {}).get('receipt', {})
        if 'bytes' in dev:
            assert dev['bytes'] == total, f"Size differs from receipt: {a['id']}"
        inventory.append({
            'arm': a['id'], 'network': a['network'], 'group': a['group'],
            'runtime': a['runtime'], 'precision': a['precision'], 'isa_mode': a.get('isa_mode') or 'none',
            'input_size': a['size'], 'deployed_bytes': total, 'deployed_MB': total / 1e6,
            'deployed_MiB': total / 2**20, 'graph_bytes': files[paths[0]]['bytes'],
            'weights_bin_bytes': files[paths[1]]['bytes'] if len(paths) == 2 else '',
            'val_AP': v['final_AP'], 'val_APsmall': v['final_APsmall'],
            'hashes_verified': True, 'graph_path': paths[0], 'graph_sha256': files[paths[0]]['sha256'],
            'weights_sha256': files[paths[1]]['sha256'] if len(paths) == 2 else '',
        })
    by_id = {r['arm']: r for r in inventory}
    timings, excluded = [], []
    for r in d['final_timing_summary']:
        recs = [z['receipt'] for z in d['timing_receipts']
                if z['receipt'].get('arm') == r['arm']
                and number(z['receipt'].get('threads')) == number(r['threads'])
                and number(z['receipt'].get('round')) in range(5)]
        # GPU receipts can omit threads: their fixed affinity/thread scope is in the summary.
        if r['arm'].startswith('gpu/') and not recs:
            recs = [z['receipt'] for z in d['timing_receipts']
                    if z['receipt'].get('arm') == r['arm'] and number(z['receipt'].get('round')) in range(5)]
        assert len(recs) == 5 and {number(z['round']) for z in recs} == set(range(5)), (r['arm'], r['threads'], len(recs))
        assert all(z['status'] == 'passed' for z in recs)
        assert abs(median(z['median_ms'] for z in recs) - r['e2e_ms']) < 1e-9
        peaks = [z['process_peak_rss_KiB'] / 1024 for z in recs if z.get('process_peak_rss_KiB') is not None]
        if r['arm'].startswith('cpu/'):
            assert len(peaks) == 5
            for z in recs:
                assert len(z['image_ids']) == 128 and z['samples'] == 384
                assert all(files[p]['sha256'] == h for p, h in z['file_sha256'].items())
        timings.append({
            'arm': r['arm'], 'threads': r['threads'], 'rounds': 5,
            'deployed_MB': by_id[r['arm']]['deployed_MB'], 'val_AP': by_id[r['arm']]['val_AP'],
            'e2e_ms': r['e2e_ms'], 'direct_ms': r.get('direct_ms', ''),
            'benchmark_process_peak_RSS_median_MiB': median(peaks) if peaks else '',
            'benchmark_process_peak_RSS_min_MiB': min(peaks) if peaks else '',
            'benchmark_process_peak_RSS_max_MiB': max(peaks) if peaks else '',
            'memory_scope': 'process lifetime including imports, compilation, 128 decoded images and 128 prepared tensors; NOT streaming inference RAM' if peaks else 'not recorded in these receipts',
            'hosts': '|'.join(r.get('hosts', [])), 'job_ids': '|'.join(r.get('job_ids', [])),
        })
    excluded = [z['receipt']['stage'] for z in d['timing_receipts'] if number(z['receipt'].get('round')) not in range(5)]
    comparisons = []

    def compare(label, ref, cand):
        a, b = by_id[ref], by_id[cand]
        comparisons.append({'comparison': label, 'reference': ref, 'candidate': cand,
                            'reference_MB': a['deployed_MB'], 'candidate_MB': b['deployed_MB'],
                            'size_reduction_percent': 100 * (1 - b['deployed_bytes'] / a['deployed_bytes']),
                            'reference_val_AP': a['val_AP'], 'candidate_val_AP': b['val_AP'],
                            'delta_val_AP_points': b['val_AP'] - a['val_AP']})

    for n in ['yolo26n', 'yolo11n', 'yolo26s', 'yolo11s', 'yolo26s-p20-kd', 'yolo11s-p30-kd']:
        compare('INT8 vs same network FP32', f'cpu/{n}/fp32/none', f'cpu/{n}/int8-mixed/none')
    for dense, pruned in [('yolo26s', 'yolo26s-p20-kd'), ('yolo11s', 'yolo11s-p30-kd')]:
        for prec in ['fp32', 'int8-mixed']:
            compare('pruned+KD vs dense s, matched precision', f'cpu/{dense}/{prec}/none', f'cpu/{pruned}/{prec}/none')
    compare('P20 QAT+KD vs dense s INT8', 'cpu/yolo26s/int8-mixed/none', 'cpu/yolo26s-p20-qatkd/int8/none')
    compare('P20 QAT+KD vs matched PTQ', 'cpu/yolo26s-p20-ptq/int8/none', 'cpu/yolo26s-p20-qatkd/int8/none')
    cpu = [r for r in inventory if r['runtime'] == 'openvino' and r['isa_mode'] == 'none' and r['precision'] != 'bf16']
    dominance = []
    for c in cpu:
        better = [r['arm'] for r in cpu if r['deployed_bytes'] <= c['deployed_bytes'] and r['val_AP'] >= c['val_AP']
                  and (r['deployed_bytes'] < c['deployed_bytes'] or r['val_AP'] > c['val_AP'])]
        dominance.append({'arm': c['arm'], 'deployed_MB': c['deployed_MB'], 'val_AP': c['val_AP'],
                          'dominated_by_point_estimate': '|'.join(better),
                          'scope': 'descriptive observed points only; no interpolated frontier, statistical claim, or model reselection'})
    sources = {}
    for p, s in d['sources'].items():
        rel = p.split('/runtime/', 1)[1]
        local = REPO / 'scripts/eden-experiments' / rel
        sources[rel] = {'remote_sha256': s['sha256'], 'local_text_matches': local.read_text() == s['text']}
    assert all(s['local_text_matches'] for s in sources.values())
    cpu_mem = [r['benchmark_process_peak_RSS_median_MiB'] for r in timings if r['arm'].startswith('cpu/')]
    validation = {
        'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'collected_at_utc': d['collected_at_utc'], 'manifest_arms': len(arms),
        'unique_model_files_verified': len(files), 'unique_cpu_IR_pairs': len({a['xml'] for a in arms if 'xml' in a}),
        'unique_gpu_engines': len({a['engine'] for a in arms if 'engine' in a}),
        'final_timing_groups': len(timings), 'production_receipts': 5 * len(timings),
        'excluded_pilot_stages': excluded, 'source_checks': sources,
        'cpu_benchmark_median_peak_RSS_range_MiB': [min(cpu_mem), max(cpu_mem)],
        'prepared_tensor_cache_bytes': 128 * 1 * 3 * 640 * 640 * 4,
        'prepared_tensor_cache_MiB': 128 * 1 * 3 * 640 * 640 * 4 / 2**20,
        'isolated_streaming_memory_available': False,
    }
    csv_write('model-inventory.csv', inventory)
    csv_write('timing-memory-audit.csv', timings)
    csv_write('size-comparisons.csv', comparisons)
    csv_write('storage-ap-observed-points.csv', dominance)
    (OUT / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2))
    print('\nSize comparisons:')
    for c in comparisons:
        print(f"{c['candidate']}: {c['candidate_MB']:.4f} MB; {c['size_reduction_percent']:.2f}% smaller; {c['delta_val_AP_points']:+.3f} AP vs {c['reference']}")


if __name__ == '__main__':
    main()
