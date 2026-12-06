"""Reuse the validated streaming sampler, with grape-specific inputs and gates."""
import argparse
import csv
import random
import statistics
import sys
from pathlib import Path
from common import ROOT,HERE,config,read,write,sha,verify_package,now
import memory_common as engine

engine.ROOT=ROOT/'memory'
engine.HERE=HERE


def prepare():
    verify_package(); cfg=config(); index=read(ROOT/'data/index.json')
    arms=[]
    for model in ('yolo26n','yolo26s'):
        for size in (640,1280):
            for precision in ('fp32','int8'):
                folder=ROOT/'deployment'/model/str(size)
                receipt=read(folder/precision/'receipt.json')
                if receipt['status']!='passed': raise ValueError('Accuracy stage incomplete')
                xml=folder/f'{precision}.xml'
                arms.append(dict(id=f'{model}-{size}-{precision}',model=model,size=size,precision=precision,hint='f32',
                                 xml=str(xml),xml_sha256=sha(xml),bin_sha256=sha(xml.with_suffix('.bin'))))
    data=engine.ROOT/'data'; (data/'development').mkdir(parents=True,exist_ok=False)
    rows=index['timing']
    if len(rows)!=128: raise ValueError('Wrong memory frame count')
    for row in rows:
        if sha(row['path'])!=row['image_sha256']: raise ValueError('Memory image changed')
        (data/'development'/row['file_name']).symlink_to(row['path'])
    write(engine.ROOT/'inputs.json',dict(rows=rows,categories=[1]))
    memcfg=dict(arms=arms,data=str(data),runtime=cfg['ov_runtime'],threads=4,frames=128,warmup=20,passes=3,
                rounds=3,seed=42,sample_interval_s=.02)
    write(engine.ROOT/'config.json',memcfg)
    return memcfg


def run():
    cfg=prepare(); receipts=[]
    for rep in range(3):
        arms=list(cfg['arms']); random.Random(42+rep).shuffle(arms)
        for arm in arms:
            print(f'{now()} memory {arm["id"]} round {rep}',flush=True)
            receipt=engine.sampled_run(cfg,arm,rep); receipts.append(receipt)
            if receipt['growth_flag']: raise ValueError('Memory growth gate failed')
    gate=engine.repetition_gate(receipts)
    if not gate['passed']: raise ValueError(str(gate))
    before=read(ROOT/'data/frozen-caches-before.json')
    after={str(p):sha(p) for p in (Path(config()['grape_data'])/'yolo').rglob('*.cache')}
    if before!=after: raise ValueError('Frozen data caches changed')
    rows=[]
    for arm in cfg['arms']:
        recs=[r for r in receipts if r['arm']==arm['id']]
        peaks=[]
        for r in recs:
            samples=read(engine.ROOT/'workers'/arm['id']/str(r['round'])/'samples.json')
            values=[r['lifetime_peak_rss_KiB'],r['sampler_peak_rss_KiB']]
            values.extend(s['hwm_KiB'] for s in samples if s.get('hwm_KiB') is not None)
            values.extend(p['memory_KiB']['VmHWM'] for p in r['phases'] if p['memory_KiB'].get('VmHWM') is not None)
            peaks.append(max(values))
        folder=ROOT/'deployment'/arm['model']/str(arm['size'])
        report=read(folder/arm['precision']/'receipt.json')['reports']
        rows.append(dict(model=arm['model'],size=arm['size'],precision=arm['precision'],
            deployed_bytes=sum(Path(p).stat().st_size for p in (arm['xml'],arm['xml'][:-4]+'.bin')),
            observed_peak_RSS_MiB=statistics.median(peaks)/1024,
            streaming_median_RSS_MiB=statistics.median(r['streaming_median_rss_KiB'] for r in recs)/1024,
            decode_inclusive_median_ms=statistics.median(r['median_decode_inclusive_ms'] for r in recs),
            decode_excluded_median_ms=statistics.median(r['median_decode_excluded_ms'] for r in recs),
            val_AP=100*report['val']['metrics']['AP'],test_AP=100*report['test']['metrics']['AP'],
            test_AP50=100*report['test']['metrics']['AP50'],test_recall_conf025=report['test']['operating_point']['recall'],
            test_true_positives_conf025=report['test']['operating_point']['tp']))
    with (ROOT/'deployment-results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(ROOT/'summary.json',dict(status='passed',rows=rows,memory_gate=gate,workers=len(receipts),
        frozen_caches_unchanged=True,finished_at=now(),limitations=[
        'Four-core Xeon measurements do not establish Raspberry Pi feasibility.',
        'One seed and historically inspected test videos; application feasibility case, not untouched test.',
        'Peak RSS is maximum observed across independent counters and sampled values; sampler is not continuous.',
        'INT8 is audited mixed execution, not every operation integer.',
        'Size bins measure resized GT visibility, not drone distance.']))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['run','worker']); p.add_argument('--arm'); p.add_argument('--round',type=int); p.add_argument('--work'); a=p.parse_args()
    if a.mode=='run': run()
    else:
        verify_package(); cfg=read(engine.ROOT/'config.json'); arm=next(x for x in cfg['arms'] if x['id']==a.arm)
        for path,digest in [(arm['xml'],arm['xml_sha256']),(arm['xml'][:-4]+'.bin',arm['bin_sha256'])]:
            if sha(path)!=digest: raise ValueError('Model hash differs')
        write(Path(a.work)/'result.json',engine.worker(cfg,arm,a.round,Path(a.work)))
