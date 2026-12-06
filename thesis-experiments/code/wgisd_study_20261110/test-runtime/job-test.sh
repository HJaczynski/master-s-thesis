#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=wgisd-test-read
# The single WGISD test read. Run only after `python3 test_read.py freeze` on the login node.
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110
ov=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
export WGISD_TMP="/tmp/wgisd-study-$SLURM_JOB_ID"
trap 'rm -rf "$WGISD_TMP"' EXIT
mkdir -p "$WGISD_TMP"
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$ov" -u "$root/test-runtime/test_read.py" read
echo "end=$(date -Is)"
