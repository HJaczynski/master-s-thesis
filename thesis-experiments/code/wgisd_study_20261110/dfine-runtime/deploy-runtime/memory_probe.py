"""Resource probe for the D-FINE sets: the validated streaming sampler (memory_common.py, unchanged) over the D-FINE graphs AND the
fold's YOLO26 reference graphs from the YOLO26 CV study, in one job, with uncapped and ISA-capped arms.

Adapted from cv/f0/deploy-runtime/memory_probe.py. Differences: the set is an argument (DFINE_SET for workers); D-FINE precisions
that were not built or not executed are skipped and listed; a memory-gate failure is recorded in the summary after the results
are written instead of discarding them; the pre-registered go/no-go facts are computed into the summary.
"""
import argparse
import csv
import os
import random
import statistics
from pathlib import Path
from common import HERE, config, configs, cv_fold, index, now, out_root, read, sha, the_set, verify_package, write
import memory_common as engine

engine.HERE = HERE
CAP_VARS = ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')
XML = {'fp32': 'fp32', 'bf16': 'fp32', 'int8': 'int8', 'int8t': 'int8t'}


def timing(name):
    t = the_set(name).get('timing')
    if not t: raise ValueError('Set declares no timing')
    engine.ROOT = out_root(name) / f"memory-{t['name']}"
    return t


def build_arms(name):
    cfg = config(); res = cfg['resource']; t = timing(name); fold = the_set(name)['fold']; edge = res['edge']['name']; out = []; skipped = []

    def arm(family, tag, model, shape, precision, mode, folder, files):
        if read(folder / precision / 'receipt.json')['status'] != 'passed': raise ValueError('Accuracy stage incomplete')
        xml = folder / (XML[precision] + '.xml')
        if sha(xml) != files[xml.name]['sha256'] or sha(xml.with_suffix('.bin')) != files[xml.with_suffix('.bin').name]['sha256']: raise ValueError(f'IR identity differs: {xml}')
        out.append(dict(id=f'{tag}-{shape}-{precision}-{mode}', family=family, tag=tag, model=model, size=list(cfg['shapes'][shape]), shape=shape, precision=precision, mode=mode,
                        hint='bf16' if precision == 'bf16' else 'f32', xml=str(xml), xml_sha256=sha(xml), bin_sha256=sha(xml.with_suffix('.bin')), folder=str(folder)))

    for e, shape in configs(name):
        folder = out_root(name) / 'deployment' / e['arm'] / shape; rec = read(folder / 'receipt.json')
        if rec['status'] != 'passed': raise ValueError('Quantization stage incomplete')
        for mode, precisions in (('none', ['fp32', 'bf16', 'int8', 'int8t']), (edge, ['fp32', 'int8', 'int8t'])):
            for precision in precisions:
                if rec['precisions'][precision]['ok']: arm('dfine', e['arm'], e['model'], shape, precision, mode, folder, rec['files'])
                else: skipped.append(dict(arm=f"{e['arm']}-{shape}-{precision}-{mode}", reason=rec['precisions'][precision]['reason']))
    for ref in t['references']:
        for shape in ref['shapes']:
            folder = cv_fold(fold) / 'deployment' / ref['tag'] / shape; rec = read(folder / 'receipt.json')
            if rec['status'] != 'passed': raise ValueError('Reference deployment not passed')
            for mode, precisions in (('none', res['precisions']), (edge, res['edge']['precisions'])):
                for precision in precisions: arm('yolo', ref['tag'], ref['model'], shape, precision, mode, folder, rec['files'])
    if len({a['id'] for a in out}) != len(out): raise ValueError('Duplicate arm id')
    return out, skipped


def prepare(name):
    verify_package(); cfg = config(); res = cfg['resource']; rows = index(the_set(name)['fold'])['val']
    arms, skipped = build_arms(name)
    data = engine.ROOT / 'data'; (data / 'development').mkdir(parents=True, exist_ok=False)
    for row in rows:
        if sha(row['path']) != row['image_sha256']: raise ValueError('Timing image changed')
        (data / 'development' / row['file_name']).symlink_to(row['path'])
    write(engine.ROOT / 'inputs.json', dict(rows=rows, categories=[1]))
    memcfg = dict(set=name, arms=arms, skipped=skipped, data=str(data), runtime=cfg['ov_runtime'], threads=res['threads'], frames=len(rows), warmup=res['warmup'],
                  passes=res['passes'], rounds=res['rounds'], seed=res['seed'], sample_interval_s=res['sample_interval_s'])
    write(engine.ROOT / 'config.json', memcfg)
    return memcfg


def set_mode(arm):
    for k in CAP_VARS: os.environ.pop(k, None)
    if arm['mode'] != 'none': os.environ.update(config()['resource']['edge']['env'])


def check_execution(arm, rec):
    rt = rec['openvino']['runtime']; edge = config()['resource']['edge']
    if arm['precision'] == 'bf16' and not rt['compute_bf16_layers']: raise ValueError(f'{arm["id"]}: no BF16 execution')
    if arm['precision'] in ('int8', 'int8t') and not rt['compute_int8_layers']: raise ValueError(f'{arm["id"]}: no INT8 execution')
    if arm['mode'] != 'none':
        bad = [p for p in rt['compute_primitives'] if any(t in p.lower() for t in edge['forbidden_primitive_tokens'])]
        if bad: raise ValueError(f'{arm["id"]}: ISA cap not effective, primitives {bad[:5]}')


def verdict(name, rows):
    """Facts for the pre-registered go/no-go rule (dfine-protocol.json); 'formal' only for the fold-0 model."""
    s = the_set(name); v = s['timing']['verdict']; limit = config()['parity_max_AP_points']
    exp = out_root(name) / 'exports' / v['arm'] / v['shape'] / 'receipt.json'; dep = out_root(name) / 'deployment' / v['arm'] / v['shape']
    export_ok = exp.exists() and read(exp)['status'] == 'passed' and (dep / 'receipt.json').exists()
    fp32 = read(dep / 'fp32' / 'receipt.json') if (dep / 'fp32' / 'receipt.json').exists() else None
    bf16 = bool(export_ok and read(dep / 'receipt.json')['precisions']['bf16']['ok'])
    pick = lambda tag: next((r for r in rows if r['tag'] == tag and r['shape'] == v['shape'] and r['precision'] == v['precision'] and r['isa_mode'] == 'none'), None)
    mine, ref = pick(v['arm']), pick(v['reference_tag'])
    facts = dict(export_ok=bool(export_ok), openvino_fp32_vs_native_AP_points=None if fp32 is None else fp32['AP_points_vs_native'],
                 parity_ok=None if fp32 is None else abs(fp32['AP_points_vs_native']) <= limit, bf16_executed=bf16,
                 dfine_ms=None if mine is None else mine['decode_inclusive_median_ms'], reference_ms=None if ref is None else ref['decode_inclusive_median_ms'])
    facts['latency_ok'] = None if mine is None or ref is None else facts['dfine_ms'] <= facts['reference_ms']
    facts['go'] = bool(facts['export_ok'] and facts['parity_ok'] and facts['bf16_executed'] and facts['latency_ok'])
    return dict(formal=bool(s['formal']), rule=v, facts=facts,
                note=None if s['formal'] else 'Preview with smoke weights: export, BF16 execution and latency are informative; the accuracy parity is not.')


def run(name):
    os.environ['DFINE_SET'] = name
    cfg = prepare(name); receipts = []
    try:
        for rep in range(cfg['rounds']):
            order = list(cfg['arms']); random.Random(cfg['seed'] + rep).shuffle(order)
            for arm in order:
                print(f'{now()} resource {arm["id"]} round {rep}', flush=True)
                set_mode(arm)
                receipt = engine.sampled_run(cfg, arm, rep); check_execution(arm, receipt); receipts.append(receipt)
    finally:
        for k in CAP_VARS: os.environ.pop(k, None)
    gate = engine.repetition_gate(receipts)
    rows = []
    for arm in cfg['arms']:
        recs = [r for r in receipts if r['arm'] == arm['id']]; peaks = []
        for r in recs:
            samples = read(engine.ROOT / 'workers' / arm['id'] / str(r['round']) / 'samples.json')
            values = [r['lifetime_peak_rss_KiB'], r['sampler_peak_rss_KiB']]
            values.extend(x['hwm_KiB'] for x in samples if x.get('hwm_KiB') is not None)
            values.extend(p['memory_KiB']['VmHWM'] for p in r['phases'] if p['memory_KiB'].get('VmHWM') is not None)
            peaks.append(max(values))
        rep = read(Path(arm['folder']) / arm['precision'] / 'receipt.json')['report']
        rt = recs[0]['openvino']['runtime']
        rows.append(dict(family=arm['family'], tag=arm['tag'], model=arm['model'], shape=arm['shape'], input_hw='x'.join(map(str, arm['size'])), precision=arm['precision'], isa_mode=arm['mode'],
            deployed_bytes=sum(Path(p).stat().st_size for p in (arm['xml'], arm['xml'][:-4] + '.bin')),
            observed_peak_RSS_MiB=statistics.median(peaks) / 1024, peak_RSS_spread_pct=100 * (max(peaks) - min(peaks)) / statistics.median(peaks),
            streaming_median_RSS_MiB=statistics.median(r['streaming_median_rss_KiB'] for r in recs) / 1024,
            decode_inclusive_median_ms=statistics.median(r['median_decode_inclusive_ms'] for r in recs),
            decode_inclusive_min_ms=min(r['median_decode_inclusive_ms'] for r in recs), decode_inclusive_max_ms=max(r['median_decode_inclusive_ms'] for r in recs),
            decode_excluded_median_ms=statistics.median(r['median_decode_excluded_ms'] for r in recs),
            compute_layers=rt['compute_layers'], int8_layers=rt['compute_int8_layers'], bf16_layers=rt['compute_bf16_layers'], amx_primitives=rt['compute_amx_primitives'],
            val_AP_uncapped=100 * rep['metrics']['AP'], val_AP50_uncapped=100 * rep['metrics']['AP50'], val_recall_conf025_uncapped=rep['operating_point']['recall']))
    t = the_set(name)['timing']
    with (out_root(name) / f"resource-results-{t['name']}.csv").open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(out_root(name) / f"resource-summary-{t['name']}.json", dict(status='passed' if gate['passed'] else 'memory-gate-flagged', set=name, rows=rows, memory_gate=gate, skipped=cfg['skipped'],
        go_no_go=verdict(name, rows), workers=len(receipts), finished_at=now(), limitations=[
        'Four-core Xeon measurements on a shared node; within-job ratios are the usable quantity, not absolute device performance.',
        'Accuracy columns come from the uncapped held-out evaluation; ISA-capped arms were timed, not re-evaluated.',
        'Peak RSS is the maximum observed across independent counters and sampled values; the sampler is not continuous.',
        'INT8 is audited mixed execution, not every operation integer.',
        'D-FINE preprocessing is a direct resize, YOLO preprocessing a letterbox; both are inside the decode-inclusive time.']))
    if not gate['passed']: raise ValueError(f'Memory gate flagged (results are written): {gate}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'worker']); p.add_argument('--set'); p.add_argument('--arm'); p.add_argument('--round', type=int); p.add_argument('--work'); a = p.parse_args()
    if a.mode == 'run': run(a.set)
    else:
        verify_package(); timing(os.environ['DFINE_SET']); cfg = read(engine.ROOT / 'config.json'); arm = next(x for x in cfg['arms'] if x['id'] == a.arm)
        for path, digest in [(arm['xml'], arm['xml_sha256']), (arm['xml'][:-4] + '.bin', arm['bin_sha256'])]:
            if sha(path) != digest: raise ValueError('Model hash differs')
        if arm['mode'] != 'none':
            edge = config()['resource']['edge']
            if any(os.environ.get(k) != v for k, v in edge['env'].items()): raise ValueError('Edge arm requires the declared ISA cap')
            engine.CAPS = ()  # the sampler's uncapped-only guard is replaced by the explicit check above for declared edge arms
        write(Path(a.work) / 'result.json', engine.worker(cfg, arm, a.round, Path(a.work)))
