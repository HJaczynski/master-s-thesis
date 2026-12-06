#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --job-name=wgisd-cv
# Usage: job-gpu.sh smoke (fold-0 root: dense-trainer smoke for n, s, m) | job-gpu.sh fold <k> (all arms of one fold); stops at the first failure.
set -euo pipefail
study=/home2/faculty/hjaczynski/wgisd-study-20261110
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-cv-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID args=$*"
if [[ "$1" == smoke ]]; then
  rt="$study/cv/f0/runtime"
  for m in yolo26n yolo26s yolo26m; do "$py" -u "$rt/train.py" --model "$m" --smoke; done
elif [[ "$1" == fold ]]; then
  rt="$study/cv/f$2/runtime"
  for spec in yolo26n:640 yolo26s:640 yolo26n:960 yolo26s:960 yolo26m:640; do
    m="${spec%%:*}"; s="${spec##*:}"
    if [[ -f "$study/cv/f$2/training/$m-i$s-s42/receipt.json" ]]; then echo "skip $m-i$s"; continue; fi
    echo "run=dense:$m:$s at=$(date -Is)"; "$py" -u "$rt/train.py" --model "$m" --imgsz "$s" --seed 42
  done
  "$py" -u "$rt/prune.py" smoke --net yolo26s
  "$py" -u "$rt/prune.py" dkdsmoke
  for arm in yolo26n-kds yolo26s-kds yolo26n-kdm yolo26s-kdm; do
    echo "run=densekd:$arm at=$(date -Is)"; "$py" -u "$rt/prune.py" densekd --net "$arm" --seed 42
  done
  "$py" -u "$rt/prune.py" prune --net yolo26s
  for arm in kd kdm; do echo "run=recover:$arm at=$(date -Is)"; "$py" -u "$rt/prune.py" recover --net yolo26s --arm "$arm" --seed 42; done
else
  echo "unknown mode $1"; exit 2
fi
echo "end=$(date -Is)"
