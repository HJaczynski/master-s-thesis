#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00

# p2b-pruning-20261024: run the given case(s) sequentially in one GPU allocation (fresh process per stage).
# No node is pinned (training/accuracy are node-independent). Cases whose stages time CPU latency (prune-<net>)
# use job_prune.sh instead, which pins stud-3. Examples (README "Order"):
#   sbatch job_gpu.sh prep sens-yolo26n
#   sbatch --time=06:00:00 job_gpu.sh rqual-yolo26n
#   sbatch job_gpu.sh rec-yolo26n-p40-s42          # one 30-epoch case per job -> two concurrent GPU jobs (Q2)
# Submitted by the parent agent only; never by this package.
set -euo pipefail

root=/home2/faculty/hjaczynski/p2b-pruning-20261024
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
overlay=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
runner="$root/runtime/p2b_pruning_20261024/p2b_run.py"
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then echo "usage: sbatch job_gpu.sh <case> [<case> ...]" >&2; exit 2; fi
args=()
for c in "${cases[@]}"; do args+=(--case "$c"); done
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK gpu=${CUDA_VISIBLE_DEVICES:-} cases=${cases[*]} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
grep -m1 "model name" /proc/cpuinfo || true
lfs quota -h -u "$USER" /mnt/evafs 2>/dev/null | tail -n 2 || true
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize "${args[@]}" || true
cp "$root/results/study-summary.md" "$root/results/p2b-curve.json" ./ 2>/dev/null || true
for c in "${cases[@]}"; do cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true; done
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md 2>/dev/null || true
exit $code
