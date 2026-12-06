"""Login-node stdlib submission; refuses duplicate or failed-smoke launches."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('/home2/faculty/hjaczynski/grape-deploy-20261107')
ledger=root/'submission-20261109.json'
if ledger.exists(): raise SystemExit('Submission ledger exists; inspect it, never submit blindly')
smoke='1939497'
state=subprocess.check_output(['sacct','-j',smoke,'-n','-X','-o','State'],text=True).strip().split()[0]
if state not in ('RUNNING','PENDING','COMPLETED','COMPLETING'): raise SystemExit('Smoke failed: '+state)
sys.path.insert(0,str(root/'deploy-runtime'))
import common
common.verify_package()
jobs={'smoke':smoke}
ledger.write_text(json.dumps(jobs,indent=2)+'\n')

def submit(name,script,dependency,args=()):
    command=['sbatch','--parsable','--job-name='+name,'--dependency=afterok:'+':'.join(dependency),
             '--kill-on-invalid-dep=yes','--output='+str(root/'logs'/('%j-'+name+'.log')),str(script),*args]
    job=subprocess.check_output(command,text=True).strip().split(';')[0]
    if not job.isdigit(): raise ValueError(job)
    jobs[name]=job; ledger.write_text(json.dumps(jobs,indent=2)+'\n'); print(name,job,flush=True)
    return job

n=submit('grape-train-n',root/'runtime/job-gpu.sh',[smoke],['yolo26n'])
s=submit('grape-train-s',root/'runtime/job-gpu.sh',[smoke],['yolo26s'])
en=submit('grape-export-n',root/'deploy-runtime/job-export.sh',[n],['yolo26n'])
es=submit('grape-export-s',root/'deploy-runtime/job-export.sh',[s],['yolo26s'])
submit('grape-deploy-cpu',root/'deploy-runtime/job-cpu.sh',[en,es])
