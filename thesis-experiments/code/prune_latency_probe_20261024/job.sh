#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00

# prune-latency-probe-20261024: CPU-only latency ceiling of uniform channel pruning (OpenVINO BF16, stud-3).
# One fresh process per network, then the summary. Reads p2b-pruning-20261024 settings/prep receipt (read only).
set -euo pipefail
root=/home2/faculty/hjaczynski/prune-latency-probe-20261024
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
overlay=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
probe="$root/runtime/prune_latency_probe_20261024/probe.py"
settings=/home2/faculty/hjaczynski/p2b-pruning-20261024/settings.json
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_bf16" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
squeue -w stud-3 -h -o '%i %u %C %b %M' || true
code=0
for net in yolo26n yolo11n yolo26s; do
  "$py" -u "$probe" --settings "$settings" --root "$root" --net "$net" --mode net || code=1
done
"$py" -u "$probe" --settings "$settings" --root "$root" --mode summarize || code=1
cp "$root/results/probe-summary.md" "$root/results/probe-table.json" ./ 2>/dev/null || true
for net in yolo26n yolo11n yolo26s; do cp "$root/results/$net/result.json" "./$net-result.json" 2>/dev/null || true; done
squeue -w stud-3 -h -o '%i %u %C %b %M' || true
echo "end=$(date -Is) exit=$code"
exit $code
