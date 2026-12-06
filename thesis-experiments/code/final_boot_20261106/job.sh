#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --job-name=final-boot
#SBATCH --output=/home2/faculty/hjaczynski/final-boot-20261106/logs/slurm-%j.out
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
ROOT=/home2/faculty/hjaczynski/final-boot-20261106
TMP=$(mktemp -d /tmp/hj-final-boot.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
cd "$ROOT"
echo "start $(date -Is) host $(hostname) tmp $TMP"
"$PY" code/boot_run.py --tmp "$TMP" --workers 14 "$@"
du -sh "$TMP" "$ROOT" || true
echo "end $(date -Is)"
