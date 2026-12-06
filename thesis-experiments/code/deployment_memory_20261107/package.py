"""Build a small immutable staging archive from the audited frozen artifacts."""
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / 'artifacts/deployment-memory-20261107'
snapshot = json.loads((REPO / 'artifacts/deployment-audit-20261107/eden-snapshot.json').read_text())
proposal = json.loads((HERE.parent / 'deployment_audit_20261107/memory-probe-plan.json').read_text())
arms = {a['id']: a for a in snapshot['arms']['arms']}
config = {
    'study': 'deployment-memory-20261107', 'authorized': 'User requested execution on 2026-11-07',
    'arms': [arms[k] for k in proposal['arms']], 'pilot': proposal['smallest_pilot'],
    'threads': 4, 'rounds': 3, 'frames': 128, 'warmup': 20, 'passes': 3,
    'seed': 20261107, 'sample_interval_s': .02,
    'data': '/mnt/evafs/faculty/home/hjaczynski/coco-sustained-20261002',
    'runtime': '/home2/faculty/hjaczynski/p3-pipeline-cpu-20261029/runtime',
    'source_sha256': {k: v['sha256'] for k, v in snapshot['sources'].items()},
    'measurement_scope': 'Gross child RSS; startup includes compilation; streaming samples every nominal 20 ms; no caches of images/tensors/predictions; scalar timing lists retained.',
    'latency_scope': 'Decode-inclusive and decode-excluded path ends after prediction rows; final finite-output check and image close are outside timing but inside memory scope.',
    'latency_limit': 'Diagnostic shared-node latency only, not replacement for final exclusive-node timings.',
    'grapes': 'Planning only after submission; no grape job authorized by this package.'
}
(HERE / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
names = ['adapter.py', 'memory_probe.py', 'test_memory_probe.py', 'job.sh', 'config.json']
manifest = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}
(HERE / 'package-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
OUT.mkdir(parents=True, exist_ok=True)
dest = OUT / 'deployment-memory-20261107.tar.gz'
if dest.exists():
    raise SystemExit('Archive already exists; preserve it and use an explicit new package version')
with tarfile.open(dest, 'w:gz') as tar:
    for name in [*names, 'package-manifest.json']:
        tar.add(HERE / name, arcname='runtime/' + name)
print(json.dumps({'archive': str(dest), 'bytes': dest.stat().st_size,
                  'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(), 'arms': len(config['arms']), 'workers': 21}, indent=2))
