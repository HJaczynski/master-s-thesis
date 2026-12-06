#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=grape-deploy-cpu
set -euo pipefail
root=/home2/faculty/hjaczynski/grape-deploy-20261107
ov=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
nncf=/home2/faculty/hjaczynski/thesis-nncf-20261021/.venv/bin/python
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export YOLO_CONFIG_DIR="$root/config-$SLURM_JOB_ID" MPLCONFIGDIR="$root/mplconfig-$SLURM_JOB_ID"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
for size in 640 1280; do
  "$ov" -u "$root/deploy-runtime-recovery1b/deploy.py" calibrate --size "$size"
done
for model in yolo26n yolo26s; do
  for size in 640 1280; do
    "$nncf" -u "$root/deploy-runtime-recovery1b/deploy.py" quantize --model "$model" --size "$size"
    for precision in fp32 int8; do
      "$ov" -u "$root/deploy-runtime-recovery1b/deploy.py" evaluate --model "$model" --size "$size" --precision "$precision"
    done
  done
done
"$ov" -u "$root/deploy-runtime-recovery1b/memory_probe.py" run
echo "end=$(date -Is)"
