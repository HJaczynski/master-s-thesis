"""Login-node stdlib submission of the WGISD CV chain: smoke, then 5 fold jobs (at most 2 GPU jobs at a time); refuses a duplicate launch."""
import importlib.util
import json
from pathlib import Path
import subprocess

cvroot = Path('/home2/faculty/hjaczynski/wgisd-study-20261110/cv')
ledger = cvroot / 'submission-cv-20261113.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
for k in range(5):
    spec = importlib.util.spec_from_file_location(f'common_f{k}', cvroot / f'f{k}' / 'runtime' / 'common.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.verify_package()
jobs = {}

def submit(name, args, dependency):
    command = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(cvroot / 'logs' / ('%j-' + name + '.log'))]
    if dependency: command.append('--dependency=' + dependency)
    command += [str(cvroot / 'f0' / 'runtime' / 'job-gpu.sh'), *args]
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = {'job': job, 'args': list(args), 'dependency': dependency}; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True)
    return job

(cvroot / 'logs').mkdir(exist_ok=True)
smoke = submit('wgisd-cv-smoke', ['smoke'], None)
f = {}
f[0] = submit('wgisd-cv-f0', ['fold', '0'], 'afterok:' + smoke)
f[1] = submit('wgisd-cv-f1', ['fold', '1'], 'afterok:' + smoke)
f[2] = submit('wgisd-cv-f2', ['fold', '2'], 'afterany:' + f[0])
f[3] = submit('wgisd-cv-f3', ['fold', '3'], 'afterany:' + f[1])
f[4] = submit('wgisd-cv-f4', ['fold', '4'], 'afterany:' + f[2])
