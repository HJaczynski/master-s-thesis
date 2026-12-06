#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# p3-qat-kd-20261029: run the given case(s) sequentially in one GPU allocation (fresh process per stage).
# No node pinned (QAT training on the GPU; OpenVINO accuracy on the Xeon 6520P CPU of stud-2/stud-3, both AMX).
# ONE training case (g-...) per job; at most two GPU jobs of ours running at once. Examples (README "Job order"):
#   sbatch --time=01:00:00 job_gpu.sh env-check
#   sbatch --time=04:00:00 job_gpu.sh ref-yolo26n ref-yolo11n ref-yolo26s-p20 qinit-yolo26n qinit-yolo11n qinit-yolo26s-p20
#   sbatch --time=02:00:00 job_gpu.sh g-yolo26n-qat-lr1e-5-e3
# Submitted by the parent agent only; never by this package.
set -euo pipefail
root=/home2/faculty/hjaczynski/p3-qat-kd-20261029
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
overlay=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
runner="$root/runtime/p3_qat_kd_20261029/p3_run.py"
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then echo "usage: sbatch job_gpu.sh <case> [<case> ...]" >&2; exit 2; fi
args=()
for c in "${cases[@]}"; do args+=(--case "$c"); done
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK gpu=${CUDA_VISIBLE_DEVICES:-} cases=${cases[*]} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
grep -m1 "model name" /proc/cpuinfo || true
squeue -h -w "$(hostname -s)" -o '%i|%u|%C|%b|%j' || true
lfs quota -h -u "$USER" /mnt/evafs 2>/dev/null | tail -n 2 || true
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize "${args[@]}" || true
cp "$root/results/stage-table.md" ./ 2>/dev/null || true
for c in "${cases[@]}"; do cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true; done
echo "end=$(date -Is) exit=$code"
exit $code
