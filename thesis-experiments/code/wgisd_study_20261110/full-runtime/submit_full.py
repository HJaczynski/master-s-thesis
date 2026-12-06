"""Login-node stdlib submission of the WGISD full-train chain: smoke -> teacher -> (laneA || laneB); refuses a duplicate launch."""
import json, subprocess, sys
from pathlib import Path
root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110/full'); ledger = root / 'submission-full-20261113.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
sys.path.insert(0, str(root / 'runtime')); import common; common.verify_package()
jobs = {}
def submit(name, mode, dep):
    cmd = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root / 'logs' / ('%j-' + name + '.log'))]
    if dep: cmd.append('--dependency=afterok:' + dep)
    job = subprocess.check_output(cmd + [str(root / 'runtime' / 'job-gpu.sh'), mode], text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = {'job': job, 'mode': mode, 'dependency': dep}; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True); return job
(root / 'logs').mkdir(exist_ok=True)
s = submit('wgisd-full-smoke', 'smoke', None)
t = submit('wgisd-full-teacher', 'teacher', s)
submit('wgisd-full-laneA', 'laneA', t); submit('wgisd-full-laneB', 'laneB', t)
