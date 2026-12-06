#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=deploy-memory-r1
set -euo pipefail
root=/home2/faculty/hjaczynski/deployment-memory-20261107
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
export PATH="/usr/local/slurm/current/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$root/config" MPLCONFIGDIR="$root/mplconfig"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
squeue -h -w stud-1 -o '%i|%u|%C|%j' > "$root/co-tenants-start-$SLURM_JOB_ID.txt" || true
set +e
/usr/local/slurm/current/bin/srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores "$py" -u "$root/runtime/memory_probe.py" run
code=$?
"$py" -u "$root/runtime/memory_probe.py" summarize > "$root/summary-stdout-$SLURM_JOB_ID.json"
set -e
squeue -h -w stud-1 -o '%i|%u|%C|%j' > "$root/co-tenants-end-$SLURM_JOB_ID.txt" || true
echo "end=$(date -Is) exit=$code"
exit "$code"
