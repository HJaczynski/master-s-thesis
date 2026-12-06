#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --exclude=stud-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --job-name=grape-train
#SBATCH --output=/home2/faculty/hjaczynski/grape-train-20261104/logs/job-%j.out

# grape-train-20261104: cases given as arguments run sequentially on one GPU (fail-closed per case; independent
# cases continue). Examples:
#   sbatch job.sh prep prep-train_all recipe-yolo26n dense-yolo26s-s42 ... kd-yolo11n-s42
# On the time limit (TERM 120 s early) the runner's process group is stopped and this job's running.lock files are
# removed, so a resubmission resumes at the first stage without a passed receipt (a killed stage restarts).
# GPU rule of this project: at most one of these jobs while the exclusive ftime job runs; never stud-3.
set -euo pipefail
root=/home2/faculty/hjaczynski/grape-train-20261104
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
runner="$root/runtime/grape_train_20261104/grape_train.py"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$root/.ultralytics"
export TMPDIR=${SLURM_TMPDIR:-/tmp}
cases=("$@")
[ ${#cases[@]} -gt 0 ] || { echo "no cases"; exit 2; }
args=(); for c in "${cases[@]}"; do args+=(--case "$c"); done
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK gpu=${CUDA_VISIBLE_DEVICES:-none} cases=${cases[*]} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv || true
df -h "$root" | tail -1; df -i "$root" | tail -1
cleanup_locks() { grep -l "^${SLURM_JOB_ID}:" "$root"/results/*/running.lock 2>/dev/null | xargs -r rm -f; }
trap 'echo "got TERM $(date -Is)"; kill -TERM -- -"$child" 2>/dev/null; wait "$child"; cleanup_locks; exit 143' TERM
set +e
setsid "$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}" &
child=$!
wait "$child"
code=$?
set -e
cleanup_locks
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize || true
df -h "$root" | tail -1; df -i "$root" | tail -1
echo "end=$(date -Is) exit=$code"
exit $code
