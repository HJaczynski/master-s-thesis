#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --exclusive
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=ftime-cpu
# final-timing-20261104 CPU part: the whole stud-1 node (user-approved 2026-11-04 18:45, replaces the stud-3 plan).
# 16 probes, 3 pilot stages (fail-fast gate), 450 timing stages. Never run two timing jobs at once.
# Re-submitting skips stages with a passed receipt.
set -uo pipefail
root=/home2/faculty/hjaczynski/final-timing-20261104
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
runner="$root/runtime/final_timing_20261104/final_timing.py"
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus_on_node=${SLURM_CPUS_ON_NODE:-?} gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo; nproc; taskset -pc $$ || true
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null
lscpu | head -30
df -h /home2/faculty/hjaczynski | tail -1; df -i /home2/faculty/hjaczynski | tail -1
code=0
"$py" -u "$runner" --mode run --part cpu || code=$?
"$py" -u "$runner" --mode summarize || true
gzip -9 -q "$root"/logs/"$SLURM_JOB_ID"/*.log 2>/dev/null || true
df -h /home2/faculty/hjaczynski | tail -1; df -i /home2/faculty/hjaczynski | tail -1
echo "end=$(date -Is) exit=$code"
exit $code
