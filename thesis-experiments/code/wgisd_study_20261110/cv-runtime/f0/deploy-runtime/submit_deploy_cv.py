"""Login-node submission of the CV deployment chain (GPU export -> stud-1 CPU calibration, INT8, evaluation, timing)."""
import json
from pathlib import Path
import subprocess
import sys
root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110/cv/f0'); ledger = root.parent / 'submission-cv-deploy-20261114.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
sys.path.insert(0, str(root / 'deploy-runtime')); import common; common.verify_package()
for tag, _, _ in common.configs():
    r = common.read(root / 'training' / tag / 'receipt.json')
    if r['status'] != 'passed' or r.get('smoke'): raise SystemExit('Training receipt missing or not passed: ' + tag)
jobs = {}
def submit(name, script, dep):
    cmd = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root.parent / 'logs' / ('%j-' + name + '.log'))]
    if dep: cmd.append('--dependency=afterok:' + dep)
    job = subprocess.check_output(cmd + [str(root / 'deploy-runtime' / script)], text=True).strip().split(';')[0]
    jobs[name] = job; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True); return job
e = submit('wgisd-cv-export', 'job-export.sh', None); submit('wgisd-cv-deploy', 'job-cpu.sh', e)
