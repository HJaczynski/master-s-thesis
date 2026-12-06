"""Stdlib contract tests for one fold root of the WGISD CV runtime (login node)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, prune
common.verify_package(); cfg = common.config(); k = cfg['fold']
for name, digest in cfg['frozen_engine'].items():
    if name != 'source': assert common.sha(common.HERE / name) == digest, name
rows = common.read(common.HERE / 'fold-manifest.json')
assert len(rows) == 242 and {r['split'] for r in rows} == {'train', 'val'} and all(r.get('cv_fold') is not None for r in rows)
val = [r for r in rows if r['split'] == 'val']; assert all(r['cv_fold'] == k for r in val) and all(r['cv_fold'] != k for r in rows if r['split'] == 'train')
assert 40 <= len(val) <= 60 and not any(r.get('orig_split') == 'test' for r in rows)
assert cfg['selection'] == 'last' and cfg['pruning']['caps_override'] and str(common.ROOT).endswith(f'/cv/f{k}')
assert [r[:2] for r in cfg['runs']] == [['yolo26n', 640], ['yolo26s', 640], ['yolo26n', 960], ['yolo26s', 960], ['yolo26m', 640]]
assert set(cfg['dense_kd']['students']) == {'yolo26n-kds', 'yolo26s-kds', 'yolo26n-kdm', 'yolo26s-kdm'}
assert cfg['networks']['yolo26s']['kd_teachers'] == {'kd': 'yolo26s-i640-s42', 'kdm': 'yolo26m-i640-s42'}
tags = [prune.densekd_tag(a, s) for a, s in cfg['dense_kd']['runs']] + [prune.recover_tag(n, a, s, cfg) for n, a, s in cfg['recover_runs']]
assert len(set(tags)) == 6 and 'yolo26s-p20-kdm-i640-s42' in tags and 'yolo26n-kdm-i640-s42' in tags
print(f'cv fold {k} contracts passed ({len(val)} held-out images)')
