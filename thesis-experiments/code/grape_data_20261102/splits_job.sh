#!/bin/bash
# Steps 2-3: final per-video statistics (analyze.py) and frozen split manifests (make_splits.py).
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --exclude=stud-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --job-name=grape-splits
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/splits-%j.out
set -eu
G=/home2/faculty/hjaczynski/grape-data-20261102
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
cd "$G/runtime"
"$PY" analyze.py "$G/stats"
[ -e "$G/manifests" ] && { echo "manifests exist, refusing"; exit 3; }
"$PY" make_splits.py
