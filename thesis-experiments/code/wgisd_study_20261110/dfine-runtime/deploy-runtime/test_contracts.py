"""Stdlib contract tests for the D-FINE deployment runtime (login node)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package(); cfg = common.config(); f0 = common.cv_fold(0) / 'deploy-runtime'
assert common.ROOT.name == 'dfine' and Path(cfg['root']).resolve() == common.ROOT.resolve()
for src, dst in (('adapter.py', 'adapter_yolo.py'), ('metrics.py', 'metrics.py'), ('memory_common.py', 'memory_common.py')):
    assert common.sha(f0 / src) == common.sha(common.HERE / dst), 'not byte-identical to the YOLO26 CV runtime: ' + dst
assert all(h % 32 == 0 and w % 32 == 0 for h, w in cfg['shapes'].values()) and cfg['precisions'] == ['fp32', 'bf16', 'int8', 'int8t']
assert common.read(cfg['root'] + '/dfine-protocol.json')['go_no_go']['stop_if'][1].endswith('more than 1.0 point') and cfg['parity_max_AP_points'] == 1.0
for name, s in cfg['sets'].items():
    idx = common.index(s['fold']); gt = common.gt_val(s['fold'])
    assert {i['id'] for i in gt['images']} == {r['id'] for r in idx['val']} and not {r['stem'] for r in idx['train']} & {r['stem'] for r in idx['val']}
    for split in ('train', 'val'):   # the D-FINE training files and the YOLO26 CV index must hold the same images
        d = common.read(common.RUNTIME / 'data' / f"f{s['fold']}-{split}.json")
        assert {im['file_name'] for im in d['images']} == {r['file_name'] for r in idx[split]}, f'{name}: {split} images differ'
        if split == 'val': assert len(d['annotations']) == len(gt['annotations']), f'{name}: held-out box count differs'
    for e in s['exports']:
        assert e['model'].startswith('dfine') and all(k in cfg['shapes'] for k in e['shapes']) and e['arm'] in common.read(common.RUNTIME / 'config.json')['arms']
    t = s['timing']; assert not (common.out_root(name) / f"memory-{t['name']}").exists(), 'resource output exists'
    for ref in t['references']:
        for shape in ref['shapes']:
            folder = common.cv_fold(s['fold']) / 'deployment' / ref['tag'] / shape; rec = common.read(folder / 'receipt.json'); assert rec['status'] == 'passed'
            for precision in cfg['resource']['precisions']: assert common.read(folder / precision / 'receipt.json')['status'] == 'passed'
            for n, v in rec['files'].items(): assert common.sha(folder / n) == v['sha256'], f'reference IR changed: {folder / n}'
    assert t['verdict']['reference_tag'] in {r['tag'] for r in t['references']} and t['verdict']['arm'] in {e['arm'] for e in s['exports']}
print('dfine deployment contracts passed')
