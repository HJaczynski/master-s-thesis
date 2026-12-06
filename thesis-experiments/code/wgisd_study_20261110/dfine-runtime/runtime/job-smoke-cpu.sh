#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=dfine-smoke-cpu
# CPU-only smoke of the D-FINE runtime (2 epochs, 10 images): environment import check and one tiny run per architecture. Not a timing job.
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
export CUDA_VISIBLE_DEVICES=''
for arm in "$@"; do
  rm -rf "$root/smoke/training/smoke-$arm"   # a smoke folder holds nothing but the previous smoke attempt
  "$py" -u "$rt/dfine_run.py" train --arm "$arm" --smoke
done
echo "end=$(date -Is)"
