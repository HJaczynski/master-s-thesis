#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

# p2c-pruning-small-20261026 J10/J11: dense-v2-<s> + dense-<nano> (development accuracy on the GPU) and lat-<s>
# (raw-head ONNX export, OpenVINO BF16 network-only timing at 4 and 1 threads on 4 pinned cores, latency gate).
# Pinned to stud-3 (Xeon 6520P, AMX-BF16; the fixed P2 CPU timing host, decision Q10). The gate compares variants
# timed in the same process (internally matched). Prefer a time when no other job of ours runs on stud-3.
#   sbatch job_stud3.sh dense-v2-yolo26s dense-yolo26n lat-yolo26s
# Submitted by the parent agent only; never by this package.
set -euo pipefail

root=/home2/faculty/hjaczynski/p2c-pruning-small-20261026
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
overlay=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
runner="$root/runtime/p2c_pruning_small_20261026/p2c_run.py"
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then echo "usage: sbatch job_stud3.sh <case> [<case> ...]" >&2; exit 2; fi
args=()
for c in "${cases[@]}"; do args+=(--case "$c"); done
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK gpu=${CUDA_VISIBLE_DEVICES:-} cases=${cases[*]} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
squeue -w stud-3 -h -o "%i %u %C %b" 2>/dev/null || true   # co-located jobs during timing (evidence only)
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize "${args[@]}" || true
cp "$root/results/study-summary.md" ./ 2>/dev/null || true
for c in "${cases[@]}"; do cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true; done
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md 2>/dev/null || true
exit $code
