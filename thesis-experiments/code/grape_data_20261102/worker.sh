#!/bin/bash
# Generic worker: runs a Python script from runtime/ on stud-1 (same node as the
# holder, which keeps the zips in /tmp/hj-grape-20261102/zips). Usage:
#   sbatch [--cpus-per-task=N --time=..] runtime/worker.sh script.py args...
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=grape-work
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/work-%j.out
set -u
G=/home2/faculty/hjaczynski/grape-data-20261102
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
cd "$G/runtime"
echo "host=$(hostname) job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK} start=$(date -Is) args=$*"
"$PY" "$@"
rc=$?
echo "rc=$rc end=$(date -Is)"
exit $rc
