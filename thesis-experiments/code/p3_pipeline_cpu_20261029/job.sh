#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00

# p3-pipeline-cpu-20261029: pruning -> KD -> INT8 on the CPU, stud-3, CPU only (no GPU requested, CUDA hidden).
# Plan estimate ~10.7 h with all 10 models (~9.7 h when the optional yolo11s-p10-kd is absent); 16 h is a ceiling.
# Optional argument: the part to run (default all).
#   sbatch job.sh                                   # everything, one allocation (default)
#   sbatch --time=08:00:00 job.sh a                 # all accuracy / probes + the 4-thread timing (est. 4.4 h)
#   sbatch --time=09:00:00 --dependency=afterany:<id> job.sh b   # the 1-thread timing (est. 6.2 h)
# Never run two jobs of this study at the same time (running.lock refuses it; timing would interfere).
# Submitted by the parent only.
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA   # capped stages set these per stage process
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
set -euo pipefail
root=/home2/faculty/hjaczynski/p3-pipeline-cpu-20261029
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
runner="$root/runtime/p3_pipeline_cpu_20261029/p3_run.py"
part=${1:-all}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK part=$part start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16|avx_vnni" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
squeue -w "$(hostname -s)" -h -o "%i %u %C %b %M" 2>/dev/null || true   # co-tenants at start (evidence only)
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all --part "$part"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize || true
for f in study-summary.md accuracy-latency.csv accuracy-latency.json dense-line-gaps.csv summary.json models.json; do
  cp "$root/results/$f" ./ 2>/dev/null || true
done
squeue -w "$(hostname -s)" -h -o "%i %u %C %b %M" 2>/dev/null || true   # co-tenants at the end
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md ./*.csv 2>/dev/null || true
exit $code
