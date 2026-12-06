#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=deploy-memory-r2
set -euo pipefail
root=/home2/faculty/hjaczynski/deployment-memory-20261107
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$root/config" MPLCONFIGDIR="$root/mplconfig"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
# Slurm CLI binaries are absent on compute nodes. Use the same direct Python
# launch as the existing final-timing job; setup pins four allowed physical cores.
set +e
"$py" -u "$root/runtime/memory_probe.py" run
code=$?
"$py" -u "$root/runtime/memory_probe.py" summarize > "$root/summary-stdout-$SLURM_JOB_ID.json"
set -e
echo "end=$(date -Is) exit=$code"
exit "$code"
