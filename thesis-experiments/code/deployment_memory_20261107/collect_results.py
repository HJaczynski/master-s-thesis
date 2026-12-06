"""Read-only stdlib results collector, run via SSH stdin after the study exits."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path('/home2/faculty/hjaczynski/deployment-memory-20261107')
result = {'collected_at': datetime.now(timezone.utc).isoformat(), 'root': str(root), 'files': {}, 'workers': []}
names = ['summary.json', 'run-status.json', 'parity.json', 'pilot-gate.json', 'remaining-gate.json',
         'submission.json', 'submission-recovery1.json', 'submission-recovery2.json', 'inputs.json',
         'runtime/config.json', 'runtime/package-manifest.json']
for name in names:
    p = root / name
    if p.exists():
        result['files'][name] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'data': json.loads(p.read_text())}
for p in sorted((root / 'workers').glob('*/*/receipt.json')):
    samples = p.with_name('samples.json')
    result['workers'].append({'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
        'receipt': json.loads(p.read_text()), 'samples_sha256': hashlib.sha256(samples.read_bytes()).hexdigest(),
        'samples': json.loads(samples.read_text())})
result['accounting'] = subprocess.check_output(['sacct', '-nP', '-j', '1938985,1938986,1938987',
    '--format=JobIDRaw,State,ExitCode,Elapsed,MaxRSS,NodeList'], text=True)
result['queue'] = subprocess.check_output(['squeue', '-h', '-u', 'hjaczynski', '-o', '%i|%T|%j|%R'], text=True)
for p in sorted(root.glob('193898*.*')):
    if p.suffix in ('.out', '.err'):
        result['files'][p.name] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'text': p.read_text(errors='replace')}
json.dump(result, sys.stdout, allow_nan=False)
