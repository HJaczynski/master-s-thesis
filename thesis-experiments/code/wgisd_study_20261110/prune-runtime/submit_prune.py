"""Login-node stdlib submission of the WGISD pruning chain; refuses a duplicate launch."""
import json
from pathlib import Path
import subprocess
import sys

root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110')
ledger = root / 'submission-prune-20261111.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
sys.path.insert(0, str(root / 'prune-runtime'))
import common
common.verify_package()
cfg = common.config()
for net, spec in cfg['networks'].items():
    r = common.read(root / 'training' / spec['dense_tag'] / 'receipt.json')
    if r['status'] != 'passed' or r['smoke']: raise SystemExit('Dense receipt missing or not passed: ' + spec['dense_tag'])
jobs = {}

def submit(name, dependency, args):
    command = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root / 'logs' / ('%j-' + name + '.log'))]
    if dependency: command.append('--dependency=afterok:' + ':'.join(dependency))
    command += [str(root / 'prune-runtime' / 'job-gpu.sh'), *args]
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = {'job': job, 'args': list(args)}; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True)
    return job

smoke = submit('wgisd-prune-smoke', [], ['smoke'])
for net in cfg['networks']:
    submit('wgisd-prune-' + net, [smoke], ['lane', net])
