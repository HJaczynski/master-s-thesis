"""Stdlib contract tests for the D-FINE runtime (login node)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package(); cfg = common.config(); data = common.HERE / 'data'
assert common.ROOT.name == 'dfine' and Path(cfg['root']).resolve() == common.ROOT.resolve()
assert common.read(cfg['protocol']['file'])['status'] == 'pre-registered'
test = {r['stem'] for r in json.loads((common.ROOT.parent / 'data' / 'index-test.json').read_text())['test']}; assert len(test) == 58
folds = common.read(data / 'wgisd-cv-folds.json'); rows = {r['file_name']: r for r in folds['rows']}; assert len(rows) == 242
seen = {}
for name, meta in cfg['data'].items():
    assert common.sha(data / name) == meta['sha256'], name
    d = common.read(data / name); assert len(d['images']) == meta['images'] and len(d['annotations']) == meta['boxes'] and d['categories'] == [{'id': 0, 'name': 'grape'}]
    assert all(a['category_id'] == 0 for a in d['annotations']) and not test & {im['file_name'][:-4] for im in d['images']}, 'test image or wrong category in ' + name
    assert all(im['file_name'] in rows for im in d['images'])
    seen[name] = {im['id'] for im in d['images']}
for k in range(5):
    assert not seen[f'f{k}-train.json'] & seen[f'f{k}-val.json'] and len(seen[f'f{k}-train.json'] | seen[f'f{k}-val.json']) == 242
    assert {rows[im['file_name']]['fold'] for im in common.read(data / f'f{k}-val.json')['images']} == {k}
assert not seen['inner-train.json'] & (seen['inner-val.json'] | seen['f0-val.json']) and seen['inner-val.json'] == seen['f1-val.json'] and not seen['inner-val.json'] & seen['f0-val.json']
for r in folds['rows']:
    if common.sha(Path(cfg['images']) / r['file_name']) != r['image_sha256']: raise ValueError('Image differs: ' + r['file_name'])
assert (Path(cfg['repo']) / 'src' / 'solver' / 'det_engine.py').exists() and all((Path(cfg['repo']) / a['config']).exists() for a in cfg['arms'].values())
assert cfg['recipe'] == {'batch': 16, 'lr': 1e-4, 'backbone_lr': 5e-5, 'weight_decay': 1e-4, 'warmup_iterations': 60, 'amp': True, 'aug_stop_fraction': 0.9, 'workers': 4}
assert cfg['budget_candidates'] == [60, 120, 180] and cfg['seed'] == 42 and Path(cfg['python']).exists()
print('dfine runtime contracts passed (242 images hashed, 14 annotation files, no test image)')
