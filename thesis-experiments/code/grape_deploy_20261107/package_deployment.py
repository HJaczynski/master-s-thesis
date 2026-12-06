"""Package the separate deployment runtime without changing the training runtime."""
import ast
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'artifacts/grape-deployment-20261109.tar.gz'
names=['common.py','config.json','adapter.py','metrics.py','deploy.py','memory_probe.py','memory_common.py',
       'job-export.sh','job-cpu.sh','test_contracts.py','DEVIATION.md']
for name in names:
    if name.endswith('.py'): ast.parse((HERE/name).read_text())
manifest={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}
(HERE/'deployment-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if OUT.exists(): raise SystemExit('Archive exists: preserve it and use a new version')
with tarfile.open(OUT,'w:gz') as t:
    for name in names: t.add(HERE/name,arcname='deploy-runtime/'+name)
    t.add(HERE/'deployment-manifest.json',arcname='deploy-runtime/manifest.json')
print(json.dumps(dict(archive=str(OUT),bytes=OUT.stat().st_size,sha256=hashlib.sha256(OUT.read_bytes()).hexdigest()),indent=2))
