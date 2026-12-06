#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=wgisd-densekd
# Usage: job-gpu.sh dkdsmoke | job-gpu.sh dkdlane <family>; a lane runs dense KD for the nano and s student of one family x 3 seeds; stops at the first failure.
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
if [[ "$1" == dkdsmoke ]]; then
  "$py" -u "$root/prune-runtime-dkd/prune.py" dkdsmoke
elif [[ "$1" == dkdlane ]]; then
  fam="$2"
  for student in "${fam}n" "${fam}s"; do
    for seed in 42 43 44; do
      echo "run=$student:densekd:$seed at=$(date -Is)"
      "$py" -u "$root/prune-runtime-dkd/prune.py" densekd --net "$student" --seed "$seed"
    done
  done
else
  echo "unknown mode $1"; exit 2
fi
echo "end=$(date -Is)"
