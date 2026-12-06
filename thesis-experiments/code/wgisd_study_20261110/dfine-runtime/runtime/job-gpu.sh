#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=dfine
# Usage: job-gpu.sh gonogo        GPU smoke (3 arms), D-FINE-N budget runs on the inner split, budget choice, fold-0 D-FINE-N run
#        job-gpu.sh inner-s       D-FINE-S budget runs on the inner split and budget choice
#        job-gpu.sh fold <k>      the three arms on fold k at the chosen budgets (finished runs are skipped)
# Stops at the first failure.
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110/dfine
rt="$root/runtime"
py="$root/env/.venv/bin/python"
export WGISD_TMP="/tmp/wgisd-dfine-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/mplconfig" "$WGISD_TMP/torch"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$WGISD_TMP/mplconfig" TORCH_HOME="$WGISD_TMP/torch" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID args=$*"
"$py" - <<'EOF'
import torch, torchvision, faster_coco_eval, loguru, tensorboard, yaml, numpy
from torch.utils.tensorboard import SummaryWriter
print('env', torch.__version__, torchvision.__version__, 'numpy', numpy.__version__, 'faster_coco_eval', faster_coco_eval.__version__, 'cuda', torch.cuda.is_available(), 'numpy file', numpy.__file__)
EOF
run() {  # arm fold
  tag_dir=$(ls -d "$root/f$2/training/$1-e"*"-s42" 2>/dev/null | head -1 || true)
  if [[ -n "$tag_dir" && -f "$tag_dir/receipt.json" ]]; then echo "skip $1 fold $2"; return; fi
  echo "run=$1 fold=$2 at=$(date -Is)"; "$py" -u "$rt/dfine_run.py" train --arm "$1" --fold "$2"
}
inner() {  # arm
  for e in 60 120 180; do
    if [[ -f "$root/inner/training/inner-$1-e$e/receipt.json" ]]; then echo "skip inner $1 $e"; continue; fi
    echo "inner=$1 epochs=$e at=$(date -Is)"; "$py" -u "$rt/dfine_run.py" train --arm "$1" --inner --epochs "$e"
  done
  [[ -f "$root/budget/$(echo "$1" | cut -d- -f1,2).json" ]] || "$py" "$rt/dfine_run.py" budget --arm "$1"
}
case "$1" in
  gonogo)
    for arm in dfine-n-coco dfine-s-coco dfine-s-obj2coco; do
      if [[ ! -f "$root/smoke/training/smoke-$arm/receipt.json" ]]; then rm -rf "$root/smoke/training/smoke-$arm"; "$py" -u "$rt/dfine_run.py" train --arm "$arm" --smoke; fi
    done
    inner dfine-n-coco
    run dfine-n-coco 0 ;;
  inner-s) inner dfine-s-coco ;;
  fold) for arm in dfine-n-coco dfine-s-coco dfine-s-obj2coco; do run "$arm" "$2"; done ;;
  *) echo "unknown mode $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
