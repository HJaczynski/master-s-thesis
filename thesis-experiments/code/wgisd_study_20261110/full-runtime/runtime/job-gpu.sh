#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=wgisd-full
# Secondary protocol-matched run (all 242 training images, 300 epochs, final-epoch EMA).
# Usage: job-gpu.sh smoke | teacher | laneA | laneB ; stops at the first failure; finished runs (passed receipts) are skipped.
#   smoke   dense-trainer smoke (yolo26s, yolo11n), pruning smoke (ft/kd/ctl), dense-KD smoke
#   teacher yolo26s-i640-s42 (KD teacher and pruning start)
#   laneA   yolo26s s43, s44; yolo11n s42-s44; dense-KD yolo26s-kds s42, s43
#   laneB   prune yolo26s (P20, MAC gate 19.9-21.9 %); recover kd s42-s44; dense-KD yolo26s-kds s44
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110/full
rt="$root/runtime"
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-full-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID args=$*"
dense() {  # model seed
  if [[ -f "$root/training/$1-i640-s$2/receipt.json" ]]; then echo "skip $1-i640-s$2"; return; fi
  echo "run=dense:$1:$2 at=$(date -Is)"; "$py" -u "$rt/train.py" --model "$1" --imgsz 640 --seed "$2"
}
dkd() { echo "run=densekd:yolo26s-kds:$1 at=$(date -Is)"; "$py" -u "$rt/prune.py" densekd --net yolo26s-kds --seed "$1"; }
case "$1" in
  smoke)
    for m in yolo26s yolo11n; do [[ -f "$root/training/smoke-$m/receipt.json" ]] || "$py" -u "$rt/train.py" --model "$m" --smoke; done ;;
  teacher)
    dense yolo26s 42
    "$py" -u "$rt/prune.py" smoke --net yolo26s
    "$py" -u "$rt/prune.py" dkdsmoke ;;
  laneA)
    dense yolo26s 43; dense yolo26s 44
    for s in 42 43 44; do dense yolo11n "$s"; done
    dkd 42; dkd 43 ;;
  laneB)
    echo "run=prune at=$(date -Is)"; "$py" -u "$rt/prune.py" prune --net yolo26s
    "$py" - "$root/pruning/yolo26s/receipt.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); m = r['mac_reduction']
if r['status'] != 'passed' or not 0.199 <= m <= 0.219: raise SystemExit(f'MAC-reduction gate failed: {m}')
print(f'mac_reduction gate passed: {m:.4f}')
EOF
    for s in 42 43 44; do echo "run=recover:kd:$s at=$(date -Is)"; "$py" -u "$rt/prune.py" recover --net yolo26s --arm kd --seed "$s"; done
    dkd 44 ;;
  *) echo "unknown mode $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
