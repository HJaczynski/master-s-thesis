"""Login-node stdlib submission of the dense-baseline chain; refuses a duplicate launch."""
import json
from pathlib import Path
import subprocess
import sys

root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110')
ledger = root / 'submission-dense-20261109.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
sys.path.insert(0, str(root / 'runtime'))
import common
common.verify_package()
cfg = common.config()
if common.read(root / 'manifests' / 'data-receipt.json')['status'] != 'passed': raise SystemExit('Data receipt has not passed')
jobs = {}

def submit(name, dependency, args):
    command = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root / 'logs' / ('%j-' + name + '.log'))]
    if dependency: command.append('--dependency=afterok:' + ':'.join(dependency))
    command += [str(root / 'runtime' / 'job-gpu.sh'), *args]
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = {'job': job, 'args': list(args)}; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True)
    return job

spec = lambda r: f'{r[0]}:{r[1]}:{r[2]}'
lane_a = [spec(r) for r in cfg['runs'] if r[0].endswith('n')]
lane_b = [spec(r) for r in cfg['runs'] if r[0].endswith('s')]
if sorted(lane_a + lane_b) != sorted(spec(r) for r in cfg['runs']): raise SystemExit('Lane split does not cover the run list')
smoke = submit('wgisd-smoke', [], ['smoke'])
submit('wgisd-dense-n', [smoke], lane_a)
submit('wgisd-dense-s', [smoke], lane_b)
