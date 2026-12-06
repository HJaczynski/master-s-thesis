"""Stdlib contract tests for the pruning runtime (login node)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, prune
common.verify_package()
cfg = common.config()
for name, digest in cfg['frozen_engine'].items():
    if name != 'source': assert common.sha(common.HERE / name) == digest, name
assert {n: s['level'] for n, s in cfg['networks'].items()} == {'yolo26s': 'P20', 'yolo11s': 'P30'}
assert {n: s['fraction'] for n, s in cfg['networks'].items()} == {'yolo26s': 0.2, 'yolo11s': 0.3}
runs = [tuple(r) for r in cfg['recover_runs']]
assert len(runs) == 18 and len(set(runs)) == 18
for net in cfg['networks']:
    for seed in (42, 43, 44): assert {a for n, a, s in runs if n == net and s == seed} == {'ft', 'kd', 'ctl'}
tags = [prune.recover_tag(n, a, s, cfg) for n, a, s in runs]
assert len(set(tags)) == 18 and 'yolo26s-p20-kd-i640-s43' in tags and 'yolo11s-p30-ft-i640-s44' in tags and 'yolo11s-p0-ctl-i640-s42' in tags
assert not any((common.ROOT / 'training' / t).exists() for t in tags) or all((common.ROOT / 'training' / t / 'receipt.json').exists() for t in tags if (common.ROOT / 'training' / t).exists())
dense = common.read(common.ROOT / 'runtime' / 'config.json')['train']   # recovery recipe equals the dense recipe, key by key
assert all(dense[k] == v for k, v in cfg['train'].items()), [k for k, v in cfg['train'].items() if dense.get(k) != v]
assert [len(common.split_rows(s)) for s in ('train', 'val')] == [193, 49]
rule = cfg['pruning']['relative_rule']; cap = cfg['pruning']['default_cap']
row = lambda stage, drop, noop=False: {'stage': stage, 'drop_points': drop, 'mac_reduction': None if noop else 0.01, 'noop': noop}
table = [row(f'm{i}', 0.5) for i in range(6)] + [row('a', 5.0), row('b', 12.0)]
caps, d = prune.relative_caps(table, rule, cap)
assert d['budget'] == 2 and caps['a'] == 0.1 and caps['b'] == 0.1 and all(caps[f'm{i}'] == cap for i in range(6))
caps, d = prune.relative_caps(table + [row('c', 1.5), row('z', 0.0, True)], rule, cap)   # nine measured stages: budget stays 2, the weakest candidate is dropped
assert d['budget'] == 2 and d['candidates'] == 3 and caps['a'] == 0.1 and caps['b'] == 0.1 and caps['c'] == cap and caps['z'] == cap
caps, d = prune.relative_caps([row(f'm{i}', 0.9) for i in range(7)] + [row('a', 0.95)], rule, cap)   # drops under the one-point floor never cap
assert set(caps.values()) == {cap}
caps, d = prune.relative_caps([row(f'm{i}', 1.0 + i) for i in range(4)] + [row('a', 12.0)] + [row(f'n{i}', 2.0) for i in range(3)], rule, cap)
assert caps['a'] == 0.1 and d['median_sigma'] == 2.0   # ratio 6 -> strongest tier
dk = cfg['dense_kd']; dtags = [prune.densekd_tag(s, seed) for s, seed in dk['runs']]
assert len(dk['runs']) == 12 and len(set(dtags)) == 12 and not set(dtags) & set(tags)
for s, spec in dk['students'].items():
    assert spec['teacher_tag'] == f"{s[:6]}s-i640-s42" and spec['dense_tag'] == f"{s}-i640-s42" and any(k.endswith(f"/training/{spec['dense_tag']}/selected.pt") for k in cfg['identity'])
print('pruning + dense-KD contracts passed')
