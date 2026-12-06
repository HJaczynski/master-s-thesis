#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=grape-dense
set -euo pipefail
root=/home2/faculty/hjaczynski/grape-deploy-20261107
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$root/config-$SLURM_JOB_ID" MPLCONFIGDIR="$root/mplconfig-$SLURM_JOB_ID"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
if [[ "$1" == smoke ]]; then
  "$py" -u "$root/runtime/train.py" --model yolo26n --smoke
  "$py" -u "$root/runtime/train.py" --model yolo26s --smoke
else
  "$py" -u "$root/runtime/train.py" --model "$1"
fi
echo "end=$(date -Is)"
