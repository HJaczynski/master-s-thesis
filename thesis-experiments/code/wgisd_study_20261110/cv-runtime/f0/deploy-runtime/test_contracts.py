"""Stdlib contract tests for the CV deployment runtime (fold-0 root)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package(); cfg = common.config(); idx = common.index()
assert str(common.ROOT).endswith('/cv/f0') and [len(idx[k]) for k in ('train', 'val')] == [cfg['index_counts']['train'], cfg['index_counts']['val']]
assert not {r['stem'] for r in idx['train']} & {r['stem'] for r in idx['val']}
gt = common.read(common.ROOT / 'data' / 'gt-val.json'); assert {i['id'] for i in gt['images']} == {r['id'] for r in idx['val']}
cfgs = common.configs(); assert len(cfgs) == 12 and len(set(cfgs)) == 12 and all(s in cfg['shapes'] for _, _, s in cfgs)
assert all(h % 32 == 0 and w % 32 == 0 for h, w in cfg['shapes'].values())
for tag, _, _ in cfgs: assert (common.ROOT / 'training' / tag).name == tag
assert not (common.ROOT / 'memory-cv').exists(), 'resource output exists'
print('cv deployment contracts passed')
