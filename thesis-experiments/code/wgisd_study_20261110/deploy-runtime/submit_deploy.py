"""Login-node stdlib submission of the WGISD deployment chain; refuses a duplicate launch."""
import json
from pathlib import Path
import subprocess
import sys

root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110')
ledger = root / 'submission-deploy-20261110.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
sys.path.insert(0, str(root / 'deploy-runtime'))
import common
common.verify_package()
for tag, _, _ in common.configs():
    r = common.read(root / 'training' / tag / 'receipt.json')
    if r['status'] != 'passed' or r['smoke']: raise SystemExit('Training receipt missing or not passed: ' + tag)
jobs = {}

def submit(name, script, dependency):
    command = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root / 'logs' / ('%j-' + name + '.log'))]
    if dependency: command.append('--dependency=afterok:' + ':'.join(dependency))
    command.append(str(root / 'deploy-runtime' / script))
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = job; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True)
    return job

e = submit('wgisd-export', 'job-export.sh', [])
submit('wgisd-deploy-cpu', 'job-cpu.sh', [e])
