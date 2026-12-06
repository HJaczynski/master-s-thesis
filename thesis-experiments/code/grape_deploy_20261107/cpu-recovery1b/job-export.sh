#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --job-name=grape-export
set -euo pipefail
root=/home2/faculty/hjaczynski/grape-deploy-20261107
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$root/config-$SLURM_JOB_ID" MPLCONFIGDIR="$root/mplconfig-$SLURM_JOB_ID"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$py" -u "$root/deploy-runtime/deploy.py" export --model "$1"
echo "end=$(date -Is)"
