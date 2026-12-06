#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=wgisd-full-export
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110/full
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-study-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
export PYTHONPATH="/home2/faculty/hjaczynski/thesis-pruning-20261023/site:$root/runtime"   # pruned checkpoints pickle p2b_modules.C2fV2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$py" -u "$root/deploy-runtime/deploy.py" export-all
echo "end=$(date -Is)"
