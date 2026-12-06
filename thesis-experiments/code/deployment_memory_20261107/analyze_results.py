"""Validate production memory receipts against raw samples and the frozen audit."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
from memory_probe import repetition_gate, growth_problem

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / 'artifacts/deployment-memory-20261107'


def main():
    d = json.loads((OUT / 'results-snapshot.json').read_text())
    summary = d['files']['summary.json']['data']
    config = d['files']['runtime/config.json']['data']
    assert '1938987|COMPLETED|0:0|' in d['accounting']
    assert d['files']['run-status.json']['data']['status'] == summary['status'] == 'passed'
    assert summary['completed_workers'] == len(d['workers']) == 21
    for name in ('pilot-gate.json', 'remaining-gate.json'):
        assert d['files'][name]['data']['passed']
    parity = d['files']['parity.json']['data']
    assert len(parity['results']) == 7 and all(r['identical_inputs'] == r['identical_decoded_rows'] == 128 for r in parity['results'])
    assert {r['arm'] for r in parity['results']} == {a['id'] for a in config['arms']}
    by_arm = defaultdict(list)
    for w in d['workers']:
        r, samples = w['receipt'], w['samples']
        assert r['status'] == 'passed' and r['samples'] == 384 and not r['forbidden_imports']
        assert r['image_ids'] == parity['images']
        assert r['hardware']['job_id'] == '1938987' and len(r['hardware']['affinity']) == 4
        assert not r['growth_flag'] and not growth_problem(r['pass_end_rss_KiB'])
        stream = [s['rss_KiB'] for s in samples if s['phase'] == 'streaming']
        assert r['streaming_peak_rss_KiB'] == max(stream)
        assert r['streaming_median_rss_KiB'] == statistics.median(stream)
        assert r['streaming_min_rss_KiB'] == min(stream)
        # Linux's live VmRSS samples can exceed its high-water counters slightly.
        # Preserve both methods rather than asserting that their accounting agrees.
        counters = [r['lifetime_peak_rss_KiB'], r['sampler_peak_rss_KiB']]
        counters += [s['hwm_KiB'] for s in samples if s['hwm_KiB'] is not None]
        counters += [p['memory_KiB']['VmHWM'] for p in r['phases'] if p['memory_KiB']['VmHWM'] is not None]
        r['observed_peak_rss_KiB'] = max(counters)
        startup = [s['rss_KiB'] for s in samples if s['phase'] in
                   ('startup', 'before_imports', 'after_imports', 'after_compile', 'after_first_frame', 'after_warmup')]
        assert startup
        r['startup_sampled_peak_rss_KiB'] = max(startup)
        by_arm[r['arm']].append(r)
    assert repetition_gate([w['receipt'] for w in d['workers']])['passed']
    assert set(by_arm) == {a['id'] for a in config['arms']}
    audit = json.loads((REPO / 'artifacts/deployment-audit-20261107/eden-snapshot.json').read_text())
    val = {r['id']: r['final_AP'] for r in audit['final_val_summary']}
    rows = []
    for a in config['arms']:
        rs = by_arm[a['id']]
        assert len(rs) == 3 and {r['round'] for r in rs} == {0, 1, 2}
        for r in rs:
            for p, info in r['model_files'].items():
                assert audit['model_files'][p]['sha256'] == info['sha256']
                assert audit['model_files'][p]['bytes'] == info['bytes']
        row = {'arm': a['id'], 'deployed_MB': sum(x['bytes'] for x in rs[0]['model_files'].values()) / 1e6,
               'saved_val_AP': val[a['id']], 'threads': 4, 'rounds': 3}
        for key in ('observed_peak_rss_KiB', 'lifetime_peak_rss_KiB', 'startup_sampled_peak_rss_KiB', 'streaming_peak_rss_KiB', 'streaming_median_rss_KiB'):
            values = [r[key] / 1024 for r in rs]
            label = key.replace('_KiB', '_MiB')
            row[label] = statistics.median(values)
            row[label + '_min'] = min(values)
            row[label + '_max'] = max(values)
            assert (max(values) - min(values)) / statistics.median(values) <= .1
        for key in ('median_decode_inclusive_ms', 'median_decode_excluded_ms', 'compile_s', 'first_frame_ms'):
            row[key] = statistics.median(r[key] for r in rs)
        row['after_imports_rss_MiB'] = statistics.median(next(p['memory_KiB']['VmRSS'] for p in r['phases'] if p['phase'] == 'after_imports') / 1024 for r in rs)
        row['max_pass_end_growth_MiB'] = max((r['pass_end_rss_KiB'][-1] - r['pass_end_rss_KiB'][0]) / 1024 for r in rs)
        row['largest_sample_gap_s'] = max(r['sample_interval_max_s'] for r in rs)
        row['openvino'] = rs[0]['versions']['openvino']
        row['host'] = rs[0]['hardware']['host']
        row['job_id'] = '1938987'
        rows.append(row)
    with (OUT / 'memory-results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'memory-results.json').write_text(json.dumps(rows, indent=2) + '\n')
    validation = {
        'status': 'passed', 'job_id': '1938987', 'workers': 21,
        'parity_frame_model_pairs': 896, 'measured_frames_per_worker': 384,
        'snapshot_sha256': hashlib.sha256((OUT / 'results-snapshot.json').read_bytes()).hexdigest(),
        'peak_definition': 'largest recorded value of raw ru_maxrss, sampled VmRSS/VmHWM, and phase VmHWM; retain raw methods separately',
        'max_observed_peak_spread_percent': max((r['observed_peak_rss_MiB_max'] - r['observed_peak_rss_MiB_min']) / r['observed_peak_rss_MiB'] * 100 for r in rows),
        'max_pass_end_growth_MiB': max(r['max_pass_end_growth_MiB'] for r in rows),
        'max_sample_interval_s': max(r['largest_sample_gap_s'] for r in rows),
        'no_forbidden_imports': True, 'model_hashes_match_frozen_audit': True,
        'all_gates_passed': True, 'raw_samples_reproduced': True,
    }
    (OUT / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print('PASS: completed job, 21 workers, 896 parity comparisons, hashes, samples and repeatability verified.')
    for r in rows:
        print(f"{r['arm']}: {r['deployed_MB']:.3f} MB; observed peak {r['observed_peak_rss_MiB']:.1f} MiB; streaming median {r['streaming_median_rss_MiB']:.1f}, peak {r['streaming_peak_rss_MiB']:.1f} MiB; e2e {r['median_decode_inclusive_ms']:.2f} ms; import {r['after_imports_rss_MiB']:.1f} MiB; growth <= {r['max_pass_end_growth_MiB']:.2f} MiB")


if __name__ == '__main__':
    main()
