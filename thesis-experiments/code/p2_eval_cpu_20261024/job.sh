#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00

# p2-eval-cpu-20261024: CPU deployment evaluation of the cases in <study_root>/cases.json (no GPU requested,
# CUDA hidden). stud-3 = fixed P2 timing host (Xeon 6520P, AMX; decision Q10). Optional arguments restrict the run to
# the given case ids (e.g. a batch that fits the 24 h limit; ~25-35 min per case):
#   sbatch job.sh                              # every resolved case
#   sbatch --time=08:00:00 job.sh u-yolo26n yolo26n-c-s42 yolo26n-c-s43 yolo26n-kda-s42 yolo26n-kdb-s42
# resolve (login node, stdlib only) must have written cases.json first; see README. Submitted by the parent agent only.
export CUDA_VISIBLE_DEVICES=''
set -euo pipefail
root=/home2/faculty/hjaczynski/p2-eval-cpu-20261024
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
runner="$root/runtime/p2_eval_cpu_20261024/p2_eval_cpu.py"
args=()
for c in "$@"; do args+=(--case "$c"); done
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is) cases=${*:-all}"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
test -f "$root/cases.json"
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize || true
cp "$root/results/study-summary.md" "$root/results/accuracy-latency.csv" "$root/results/accuracy-latency.json" ./ 2>/dev/null || true
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md ./*.csv 2>/dev/null || true
exit $code
