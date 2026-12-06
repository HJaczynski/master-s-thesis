#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=fval-gpu
# final-val-20261103 TensorRT FP16 arms (gpu-energy-20261026 engines, batch-1 optimised pipeline).
# Submit only after the QAT chain (p3-qat-kd-20261029) has finished (at most two GPU jobs of ours at once).
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv || true
set -uo pipefail
root=/home2/faculty/hjaczynski/final-val-20261103
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
runner="$root/runtime/final_val_20261103/final_val.py"
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA   # capped arms get their mode per worker process
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
arms="${1:?usage: sbatch <script> <arm1,arm2,...>}"
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
squeue -w "$(hostname -s)" -h -o "%i %u %C %b %M" 2>/dev/null || true
df -h /home2/faculty/hjaczynski | tail -1; df -i /home2/faculty/hjaczynski | tail -1
code=0
"$py" -u "$runner" --mode run --arms "$arms" || code=1
"$py" -u "$runner" --mode summarize || true
df -h /home2/faculty/hjaczynski | tail -1; df -i /home2/faculty/hjaczynski | tail -1
echo "end=$(date -Is) exit=$code"
exit $code
