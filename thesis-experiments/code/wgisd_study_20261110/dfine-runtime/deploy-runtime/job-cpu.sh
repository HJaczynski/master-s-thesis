#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --job-name=dfine-deploy
# Usage: job-cpu.sh <set>     set = smoke (pipeline and latency preview with smoke weights) | gonogo (fold-0 D-FINE-N)
# Export with native reference, calibration, NNCF quantisation, held-out evaluation, then timing with the YOLO26 reference graphs.
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110/dfine
dr="$root/deploy-runtime"
py="$root/env/.venv/bin/python"
ov=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
nncf=/home2/faculty/hjaczynski/thesis-nncf-20261021/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-dfine-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/mplconfig" "$WGISD_TMP/torch"
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$WGISD_TMP/mplconfig" TORCH_HOME="$WGISD_TMP/torch" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID set=$1"
"$py" -u "$dr/dfine_deploy.py" export --set "$1"
echo "export_done=$(date -Is)"
"$ov" -u "$dr/dfine_deploy.py" calibrate --set "$1"
"$nncf" -u "$dr/dfine_deploy.py" quantize --set "$1"
"$ov" -u "$dr/dfine_deploy.py" evaluate --set "$1"
echo "accuracy_done=$(date -Is)"
"$ov" -u "$dr/memory_probe.py" run --set "$1"
echo "end=$(date -Is)"
