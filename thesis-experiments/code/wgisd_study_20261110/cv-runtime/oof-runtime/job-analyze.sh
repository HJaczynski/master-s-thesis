#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --job-name=wgisd-oof-analyze
set -euo pipefail
cv=/home2/faculty/hjaczynski/wgisd-study-20261110/cv
ov=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
"$ov" -u "$cv/oof-runtime/oof.py" analyze
echo "end=$(date -Is)"
