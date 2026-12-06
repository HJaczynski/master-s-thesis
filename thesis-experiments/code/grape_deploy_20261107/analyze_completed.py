"""Validate collected receipts/raw memory samples and emit the final local table."""
import json,math,statistics
from pathlib import Path

REPO=Path(__file__).resolve().parents[3]
snapshot=json.loads((REPO/'artifacts/grape-complete-20261109.json').read_text(encoding='utf-8-sig'))
files=snapshot['files']; summary=files['summary.json']
assert summary['status']=='passed' and summary['workers']==24 and summary['memory_gate']['passed']
assert summary['frozen_caches_unchanged']
assert '1939503|COMPLETED|0:0|' in snapshot['accounting']
cfg=files['memory/config.json']; assert len(cfg['arms'])==8 and len(summary['rows'])==8
assert len({(r['model'],r['size'],r['precision']) for r in summary['rows']})==8
all_receipts=[v for k,v in files.items() if k.startswith('memory/workers/') and k.endswith('/receipt.json')]
assert len(all_receipts)==24
spread=[]; growth=[]; interval=[]; precision={}
for arm in cfg['arms']:
    rows=[r for r in all_receipts if r['arm']==arm['id']]
    assert len(rows)==3 and {r['round'] for r in rows}=={0,1,2}
    out=next(r for r in summary['rows'] if (r['model'],r['size'],r['precision'])==(arm['model'],arm['size'],arm['precision']))
    peaks=[]
    for r in rows:
        assert r['status']=='passed' and not r['growth_flag'] and not r['forbidden_imports'] and r['samples']==384
        assert r['image_ids']==[i['id'] for i in files['memory/inputs.json']['rows']]
        samples=files[f'memory/workers/{arm["id"]}/{r["round"]}/samples.json']
        stream=[s['rss_KiB'] for s in samples if s['phase']=='streaming']
        assert max(stream)==r['streaming_peak_rss_KiB'] and statistics.median(stream)==r['streaming_median_rss_KiB']
        peaks.append(max([r['lifetime_peak_rss_KiB'],r['sampler_peak_rss_KiB']]+[s['hwm_KiB'] for s in samples if s.get('hwm_KiB') is not None]+[p['memory_KiB']['VmHWM'] for p in r['phases'] if p['memory_KiB'].get('VmHWM') is not None]))
        growth.append((r['pass_end_rss_KiB'][-1]-r['pass_end_rss_KiB'][0])/1024)
        interval.append(r['sample_interval_max_s'])
        rt=r['openvino']['runtime']
        if arm['precision']=='int8': assert rt['compute_int8_layers']>0
        else: assert rt['compute_int8_layers']==rt['compute_bf16_layers']==0
        precision[arm['id']]={k:rt[k] for k in ('compute_layers','compute_int8_layers','compute_bf16_layers')}
    assert statistics.median(peaks)/1024==out['observed_peak_RSS_MiB']
    spread.append(100*(max(peaks)-min(peaks))/statistics.median(peaks))
    assert spread[-1]<=10
    for field,source in [('decode_inclusive_median_ms','median_decode_inclusive_ms'),('decode_excluded_median_ms','median_decode_excluded_ms')]:
        assert out[field]==statistics.median(r[source] for r in rows)
    folder=f'deployment/{arm["model"]}/{arm["size"]}'
    receipt=files[folder+'/receipt.json']; accuracy=files[folder+'/'+arm['precision']+'/receipt.json']
    assert receipt['status']==accuracy['status']=='passed'
    count=0
    for ext in ('.xml','.bin'):
        name=arm['precision']+ext; actual=snapshot['model_files'][folder+'/'+name]
        assert actual==receipt['files'][name]
        assert actual['sha256']==arm['xml_sha256' if ext=='.xml' else 'bin_sha256']
        count+=actual['bytes']
    assert count==out['deployed_bytes']
    for split,total in [('val',158),('test',262)]:
        report=accuracy['reports'][split]
        assert report['images']==total and math.isclose(100*report['metrics']['AP'],out[split+'_AP'])
validation=dict(status='passed',arms=8,workers=24,model_files=16,max_observed_peak_spread_percent=max(spread),
                max_pass_end_growth_MiB=max(growth),max_sampling_gap_ms=1000*max(interval),precision=precision)
(REPO/'artifacts/grape-completed-validation-20261109.json').write_text(json.dumps(validation,indent=2)+'\n')
(REPO/'artifacts/grape-deployment-results-20261109.csv').write_text(snapshot['csv'])
print(json.dumps(validation,indent=2))
for r in summary['rows']:
    print(f"| {r['model']} | {r['size']} | {r['precision'].upper()} | {r['deployed_bytes']/1e6:.2f} | {r['observed_peak_RSS_MiB']:.1f} | {r['decode_inclusive_median_ms']:.1f} | {r['val_AP']:.2f} | {r['test_AP']:.2f} | {r['test_AP50']:.2f} |")
