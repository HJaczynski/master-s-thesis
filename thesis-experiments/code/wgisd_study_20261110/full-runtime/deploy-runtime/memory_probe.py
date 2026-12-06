"""WGISD resource probe: reuse the validated streaming sampler (memory_common.py, unchanged) for uncapped and ISA-capped arms.

CV variant: one arm per declared (tag, shape key) export; arm size is the (h, w) list passed to the adapter; outputs go to
memory-cv/, resource-results-cv.csv and resource-summary-cv.json in the fold-0 root."""
import argparse
import csv
import os
import random
import statistics
from pathlib import Path
from common import ROOT, HERE, config, configs, index, read, write, sha, verify_package, now
import memory_common as engine

engine.ROOT = ROOT / 'memory-full'
engine.HERE = HERE
CAP_VARS = ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')


def build_arms():
    cfg = config(); res = cfg['resource']; out = []
    for tag, model, size in configs():
        if tag not in cfg['timing_tags']: continue   # full-train: time only the declared seed-42 graphs
        folder = ROOT / 'deployment' / tag / str(size)
        for mode, precisions in (('none', res['precisions']), (res['edge']['name'], res['edge']['precisions'])):
            for precision in precisions:
                if read(folder / precision / 'receipt.json')['status'] != 'passed': raise ValueError('Accuracy stage incomplete')
                xml = folder / ('int8.xml' if precision == 'int8' else 'fp32.xml')
                out.append(dict(id=f'{tag}-{size}-{precision}-{mode}', tag=tag, model=model, size=list(cfg['shapes'][size]), shape=size, precision=precision, mode=mode,
                                hint='bf16' if precision == 'bf16' else 'f32', xml=str(xml), xml_sha256=sha(xml), bin_sha256=sha(xml.with_suffix('.bin'))))
    if len({a['id'] for a in out}) != len(out): raise ValueError('Duplicate arm id')
    return out


def prepare():
    verify_package(); cfg = config(); res = cfg['resource']; rows = index()['val']
    data = engine.ROOT / 'data'; (data / 'development').mkdir(parents=True, exist_ok=False)
    for row in rows:
        if sha(row['path']) != row['image_sha256']: raise ValueError('Timing image changed')
        (data / 'development' / row['file_name']).symlink_to(row['path'])
    write(engine.ROOT / 'inputs.json', dict(rows=rows, categories=[1]))
    memcfg = dict(arms=build_arms(), data=str(data), runtime=cfg['ov_runtime'], threads=res['threads'], frames=len(rows), warmup=res['warmup'],
                  passes=res['passes'], rounds=res['rounds'], seed=res['seed'], sample_interval_s=res['sample_interval_s'])
    write(engine.ROOT / 'config.json', memcfg)
    return memcfg


def set_mode(arm):
    for k in CAP_VARS: os.environ.pop(k, None)
    if arm['mode'] != 'none': os.environ.update(config()['resource']['edge']['env'])


def check_execution(arm, rec):
    rt = rec['openvino']['runtime']; edge = config()['resource']['edge']
    if arm['precision'] == 'bf16' and not rt['compute_bf16_layers']: raise ValueError(f'{arm["id"]}: no BF16 execution')
    if arm['mode'] != 'none':
        bad = [p for p in rt['compute_primitives'] if any(t in p.lower() for t in edge['forbidden_primitive_tokens'])]
        if bad: raise ValueError(f'{arm["id"]}: ISA cap not effective, primitives {bad[:5]}')


def run():
    cfg = prepare(); receipts = []
    try:
        for rep in range(cfg['rounds']):
            order = list(cfg['arms']); random.Random(cfg['seed'] + rep).shuffle(order)
            for arm in order:
                print(f'{now()} resource {arm["id"]} round {rep}', flush=True)
                set_mode(arm)
                receipt = engine.sampled_run(cfg, arm, rep); check_execution(arm, receipt); receipts.append(receipt)
                if receipt['growth_flag']: raise ValueError('Memory growth gate failed')
    finally:
        for k in CAP_VARS: os.environ.pop(k, None)
    gate = engine.repetition_gate(receipts)
    if not gate['passed']: raise ValueError(str(gate))
    rows = []
    for arm in cfg['arms']:
        recs = [r for r in receipts if r['arm'] == arm['id']]; peaks = []
        for r in recs:
            samples = read(engine.ROOT / 'workers' / arm['id'] / str(r['round']) / 'samples.json')
            values = [r['lifetime_peak_rss_KiB'], r['sampler_peak_rss_KiB']]
            values.extend(s['hwm_KiB'] for s in samples if s.get('hwm_KiB') is not None)
            values.extend(p['memory_KiB']['VmHWM'] for p in r['phases'] if p['memory_KiB'].get('VmHWM') is not None)
            peaks.append(max(values))
        rep = read(ROOT / 'deployment' / arm['tag'] / arm['shape'] / arm['precision'] / 'receipt.json')['report']
        rt = recs[0]['openvino']['runtime']
        rows.append(dict(tag=arm['tag'], model=arm['model'], shape=arm['shape'], input_hw='x'.join(map(str, arm['size'])), precision=arm['precision'], isa_mode=arm['mode'],
            deployed_bytes=sum(Path(p).stat().st_size for p in (arm['xml'], arm['xml'][:-4] + '.bin')),
            observed_peak_RSS_MiB=statistics.median(peaks) / 1024, peak_RSS_spread_pct=100 * (max(peaks) - min(peaks)) / statistics.median(peaks),
            streaming_median_RSS_MiB=statistics.median(r['streaming_median_rss_KiB'] for r in recs) / 1024,
            decode_inclusive_median_ms=statistics.median(r['median_decode_inclusive_ms'] for r in recs),
            decode_inclusive_min_ms=min(r['median_decode_inclusive_ms'] for r in recs), decode_inclusive_max_ms=max(r['median_decode_inclusive_ms'] for r in recs),
            decode_excluded_median_ms=statistics.median(r['median_decode_excluded_ms'] for r in recs),
            compute_layers=rt['compute_layers'], int8_layers=rt['compute_int8_layers'], bf16_layers=rt['compute_bf16_layers'], amx_primitives=rt['compute_amx_primitives'],
            val_AP_uncapped=100 * rep['metrics']['AP'], val_AP50_uncapped=100 * rep['metrics']['AP50'], val_recall_conf025_uncapped=rep['operating_point']['recall']))
    with (ROOT / 'resource-results-full.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(ROOT / 'resource-summary-full.json', dict(status='passed', rows=rows, memory_gate=gate, workers=len(receipts), finished_at=now(), limitations=[
        'Four-core Xeon measurements on a shared node; within-job ratios are the usable quantity, not absolute device performance.',
        'Accuracy columns come from the uncapped validation evaluation; ISA-capped arms were timed, not re-evaluated.',
        'Peak RSS is the maximum observed across independent counters and sampled values; the sampler is not continuous.',
        'INT8 is audited mixed execution, not every operation integer.']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'worker']); p.add_argument('--arm'); p.add_argument('--round', type=int); p.add_argument('--work'); a = p.parse_args()
    if a.mode == 'run': run()
    else:
        verify_package(); cfg = read(engine.ROOT / 'config.json'); arm = next(x for x in cfg['arms'] if x['id'] == a.arm)
        for path, digest in [(arm['xml'], arm['xml_sha256']), (arm['xml'][:-4] + '.bin', arm['bin_sha256'])]:
            if sha(path) != digest: raise ValueError('Model hash differs')
        if arm['mode'] != 'none':
            edge = config()['resource']['edge']
            if any(os.environ.get(k) != v for k, v in edge['env'].items()): raise ValueError('Edge arm requires the declared ISA cap')
            engine.CAPS = ()  # the sampler's uncapped-only guard is replaced by the explicit check above for declared edge arms
        write(Path(a.work) / 'result.json', engine.worker(cfg, arm, a.round, Path(a.work)))
