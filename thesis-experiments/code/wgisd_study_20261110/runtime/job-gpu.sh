#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=wgisd-dense
# Usage: job-gpu.sh smoke | job-gpu.sh model:imgsz:seed [model:imgsz:seed ...]; runs sequentially and stops at the first failure.
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-study-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID args=$*"
if [[ "$1" == smoke ]]; then
  for m in yolo26n yolo26s yolo11n yolo11s; do
    "$py" -u "$root/runtime/train.py" --model "$m" --smoke
  done
else
  for spec in "$@"; do
    IFS=: read -r m i s <<< "$spec"
    echo "run=$spec at=$(date -Is)"
    "$py" -u "$root/runtime/train.py" --model "$m" --imgsz "$i" --seed "$s"
  done
fi
echo "end=$(date -Is)"
