"""Condense final-timing stage receipts into one JSON (stdlib; login node)."""
import glob, json, sys
root = sys.argv[1]
out = []
for f in sorted(glob.glob(root + '/results/completed/*.json')):
    d = json.load(open(f))
    st = d['stage']; kind = st.split('|')[0]
    rec = {'stage': st, 'kind': kind, 'status': d['status'], 'job_id': d.get('job_id'), 'wall_s': d.get('wall_s')}
    hb, ha = d.get('host_before') or {}, d.get('host_after') or {}
    rec.update(others_before=len(hb.get('other_user_processes_ge_1pct') or []), others_after=len(ha.get('other_user_processes_ge_1pct') or []),
               others=(hb.get('other_user_processes_ge_1pct') or []) + (ha.get('other_user_processes_ge_1pct') or []),
               loadavg_before=hb.get('loadavg'), governor=sorted(set((hb.get('governor') or {}).values())), no_turbo=hb.get('no_turbo'),
               freq_before=hb.get('cur_freq_khz'), freq_after=ha.get('cur_freq_khz'))
    if kind == 'probe':
        rec.update(xml=d.get('xml'), compute_primitives=d['runtime']['compute_primitives'])
    elif kind == 'cpu':
        rt = d['openvino']['runtime']
        rec.update(arm=d['arm'], threads=d['threads'], round=d['round'], host=d['hardware']['host'], affinity=d['hardware']['affinity'],
                   model_name=d['hardware'].get('model name'), median_ms=d['median_ms'], p95_ms=d['p95_ms'], network_ms=d['median_network_ms'],
                   preprocess_ms=d['median_preprocess_ms'], postprocess_ms=d['median_postprocess_ms'], direct_ms=d['direct_median_ms'],
                   samples=d['samples'], isa_gate=(d.get('isa_gate') or {}).get('passed'), cap=d['isa_cap_environment'].get('OV_CPU_MAX_ISA'),
                   amx=rt['compute_amx_primitives'], int8_layers=rt['compute_int8_layers'], bf16_layers=rt['compute_bf16_layers'],
                   compute_primitives=rt['compute_primitives'], compiled_hint=d['openvino']['compiled'].get('INFERENCE_PRECISION_HINT'),
                   xml_sha256=[v for k, v in d['file_sha256'].items() if k.endswith('.xml')][0])
    elif kind == 'gpu':
        rec.update(arm=d['arm'], threads=4, round=d['round'], host=d['hardware']['host'], gpu=d.get('gpu'), affinity=d.get('affinity'),
                   median_ms=d['median_ms'], p95_ms=d['p95_ms'], coco_rows_ms=d['median_coco_rows_ms'], direct_ms=d['direct_median_ms'],
                   stage_medians_ms=d['stage_medians_ms'], engine_sha256=d['engine_sha256'], squeue=hb.get('squeue_node'))
    out.append(rec)
snaps = []
for f in glob.glob(root + '/results/exclusivity-*.json'):
    d = json.load(open(f)); snaps.append({'file': f.split('/')[-1], 'problems': d['problems'], 'cpu_count': d['cpu_count'],
         'affinity_len': len(d.get('affinity') or []), 'model_name': d.get('model_name'), 'topology': d['topology'],
         'governor': d['snapshot']['governor'], 'no_turbo': d['snapshot']['no_turbo'], 'boost': d['snapshot'].get('boost'),
         'others': d['snapshot']['other_user_processes_ge_1pct'], 'slurm': d.get('slurm'), 'lscpu': d.get('lscpu')})
json.dump({'stages': out, 'gates': snaps}, sys.stdout)
