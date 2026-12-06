#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=wgisd-prune
# Usage: job-gpu.sh smoke | job-gpu.sh lane <net>; a lane prunes one network and then runs its nine runs (ft, kd, ctl x 3 seeds); stops at the first failure.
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
  for net in yolo26s yolo11s; do
    "$py" -u "$root/prune-runtime/prune.py" smoke --net "$net"
  done
elif [[ "$1" == lane ]]; then
  net="$2"
  "$py" -u "$root/prune-runtime/prune.py" prune --net "$net"
  for seed in 42 43 44; do
    for arm in ft kd ctl; do
      echo "run=$net:$arm:$seed at=$(date -Is)"
      "$py" -u "$root/prune-runtime/prune.py" recover --net "$net" --arm "$arm" --seed "$seed"
    done
  done
else
  echo "unknown mode $1"; exit 2
fi
echo "end=$(date -Is)"
