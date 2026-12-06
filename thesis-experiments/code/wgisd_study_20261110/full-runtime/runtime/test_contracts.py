"""Stdlib contract tests for the WGISD full-train root (login node)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, prune
common.verify_package(); cfg = common.config()
for name, digest in cfg['frozen_engine'].items():
    if name != 'source': assert common.sha(common.HERE / name) == digest, name
rows = common.read(common.HERE / 'fold-manifest.json')
train = [r for r in rows if r['split'] == 'train']; val = [r for r in rows if r['split'] == 'val']
assert len(train) == 242 and len(val) == 49 and len({r['stem'] for r in train}) == 242
assert {r['stem'] for r in val} <= {r['stem'] for r in train} and all(r.get('logged_only') for r in val)
assert not any(r.get('orig_split') == 'test' for r in rows)
test_stems = {r['stem'] for r in json.loads(Path(cfg['root'], '..', 'data', 'index-test.json').read_text())['test']}
assert len(test_stems) == 58 and not test_stems & {r['stem'] for r in rows}, 'test image in the training manifest'
assert cfg['selection'] == 'last' and cfg['train']['epochs'] == 300 and common.ROOT.name == 'full' and Path(cfg['smoke_root']).resolve() == common.ROOT.resolve()
assert common.sha(common.HERE.parent / 'freeze-secondary.json') == cfg['protocol']['sha256']
assert cfg['runs'] == [[m, 640, s] for m in ('yolo26s', 'yolo11n') for s in (42, 43, 44)]
assert cfg['networks']['yolo26s']['kd_teachers'] == {'kd': 'yolo26s-i640-s42'} and cfg['networks']['yolo26s']['dense_tag'] == 'yolo26s-i640-s42'
tags = [prune.densekd_tag(a, s) for a, s in cfg['dense_kd']['runs']] + [prune.recover_tag(n, a, s, cfg) for n, a, s in cfg['recover_runs']]
assert tags == ['yolo26s-kds-i640-s42', 'yolo26s-kds-i640-s43', 'yolo26s-kds-i640-s44', 'yolo26s-p20-kd-i640-s42', 'yolo26s-p20-kd-i640-s43', 'yolo26s-p20-kd-i640-s44'], tags
print(f'full-train contracts passed (train {len(train)}, logged-only {len(val)}, test stems disjoint)')
