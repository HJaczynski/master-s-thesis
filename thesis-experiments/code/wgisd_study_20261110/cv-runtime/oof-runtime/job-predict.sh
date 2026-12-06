#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=wgisd-oof-predict
set -euo pipefail
cv=/home2/faculty/hjaczynski/wgisd-study-20261110/cv
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-oof-$SLURM_JOB_ID"; trap 'rm -rf "$WGISD_TMP"' EXIT; mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
export PYTHONPATH="/home2/faculty/hjaczynski/thesis-pruning-20261023/site:$cv/f0/runtime"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$py" -u "$cv/oof-runtime/oof.py" predict
echo "end=$(date -Is)"
