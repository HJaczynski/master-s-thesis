#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=wgisd-deploy-prune
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110
ov=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
nncf=/home2/faculty/hjaczynski/thesis-nncf-20261021/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-study-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP/yolo-config" "$WGISD_TMP/mplconfig"
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export YOLO_CONFIG_DIR="$WGISD_TMP/yolo-config" MPLCONFIGDIR="$WGISD_TMP/mplconfig"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$ov" -u "$root/deploy-runtime-prune/deploy.py" calibrate-all
"$nncf" -u "$root/deploy-runtime-prune/deploy.py" quantize-all
"$ov" -u "$root/deploy-runtime-prune/deploy.py" evaluate-all
echo "accuracy_done=$(date -Is)"
"$ov" -u "$root/deploy-runtime-prune/memory_probe.py" run
echo "end=$(date -Is)"
