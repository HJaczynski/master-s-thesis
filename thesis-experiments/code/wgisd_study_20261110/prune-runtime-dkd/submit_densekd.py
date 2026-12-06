"""Login-node stdlib submission of the WGISD dense-KD control (GPU smoke -> two GPU lanes -> GPU export -> CPU accuracy); refuses a duplicate launch."""
import importlib.util
import json
from pathlib import Path
import subprocess

root = Path('/home2/faculty/hjaczynski/wgisd-study-20261110')
ledger = root / 'submission-densekd-20261112.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
for pkg in ('prune-runtime-dkd', 'deploy-runtime-dkd'):
    spec = importlib.util.spec_from_file_location('common_' + pkg.replace('-', '_'), root / pkg / 'common.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module.verify_package()
jobs = {}

def submit(name, script, dependency, args=()):
    command = ['sbatch', '--parsable', '--job-name=' + name, '--kill-on-invalid-dep=yes', '--output=' + str(root / 'logs' / ('%j-' + name + '.log'))]
    if dependency: command.append('--dependency=afterok:' + ':'.join(dependency))
    command += [str(script), *args]
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name] = {'job': job, 'args': list(args)}; ledger.write_text(json.dumps(jobs, indent=2) + '\n'); print(name, job, flush=True)
    return job

gpu = root / 'prune-runtime-dkd' / 'job-gpu.sh'
smoke = submit('wgisd-dkd-smoke', gpu, [], ['dkdsmoke'])
lanes = [submit('wgisd-dkd-' + fam, gpu, [smoke], ['dkdlane', fam]) for fam in ('yolo26', 'yolo11')]
export = submit('wgisd-export-dkd', root / 'deploy-runtime-dkd' / 'job-export.sh', lanes)
submit('wgisd-deploy-dkd', root / 'deploy-runtime-dkd' / 'job-cpu.sh', [export])
