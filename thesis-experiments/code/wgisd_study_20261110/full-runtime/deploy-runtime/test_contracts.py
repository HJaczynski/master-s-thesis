"""Stdlib contract tests for the full-train deployment runtime."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package(); cfg = common.config(); idx = common.index()
assert str(common.ROOT).endswith('/full') and [len(idx[k]) for k in ('train', 'val')] == [242, 49]
assert {r['stem'] for r in idx['val']} <= {r['stem'] for r in idx['train']}   # logged-only images are inside the training set
test = {r['stem'] for r in json.loads((common.ROOT.parent / 'data' / 'index-test.json').read_text())['test']}
assert len(test) == 58 and not test & ({r['stem'] for r in idx['train']} | {r['stem'] for r in idx['val']}), 'test image in calibration/eval index'
gt = common.read(common.ROOT / 'data' / 'gt-val.json'); assert {i['id'] for i in gt['images']} == {r['id'] for r in idx['val']}
cfgs = common.configs(); assert len(cfgs) == 24 and len(set(cfgs)) == 24 and all(s in cfg['shapes'] for _, _, s in cfgs)
assert all(h % 32 == 0 and w % 32 == 0 for h, w in cfg['shapes'].values()) and cfg['shapes'] == {'sq640': [640, 640], 'rect960': [736, 960]}
assert set(cfg['timing_tags']) <= {t for t, _, _ in cfgs} and cfg['training_epochs'] == 300
assert not (common.ROOT / 'memory-full').exists(), 'resource output exists'
print('full-train deployment contracts passed')
