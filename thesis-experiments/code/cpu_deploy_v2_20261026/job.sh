#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00

# cpu-deploy-v2-20261026: CPU only on stud-3 (no GPU requested, CUDA hidden). Estimated ~11.5 h for all four cases
# (plan mode prints the per-case estimate: 2.5 / 2.3 / 3.4 / 3.3 h); 16 h is a ceiling, not an estimate.
# Optional arguments restrict the run to the given case ids, in protocol order, e.g. for a two-job split:
#   sbatch --time=08:00:00 job.sh cpu-yolo26n-640 cpu-yolo11n-640      # est. 4.8 h
#   sbatch --time=10:00:00 --dependency=afterany:<jobid> job.sh cpu-yolo26s-640 cpu-yolo11s-640  # est. 6.7 h
# Never run two jobs of this study at the same time on stud-3 (timing would interfere). Submitted by the parent only.
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA   # capped stages set these per stage process
set -euo pipefail
root=/home2/faculty/hjaczynski/cpu-deploy-v2-20261026
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
runner="$root/runtime/cpu_deploy_v2_20261026/cpu_deploy.py"
args=()
for c in "$@"; do args+=(--case "$c"); done
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is) cases=${*:-all}"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16|avx_vnni" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize || true
cp "$root/results/study-summary.md" "$root/results/accuracy-latency.csv" "$root/results/accuracy-latency.json" \
   "$root/results/per-class-ap.csv" ./ 2>/dev/null || true
for c in cpu-yolo26n-640 cpu-yolo11n-640 cpu-yolo26s-640 cpu-yolo11s-640; do
  cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true
done
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md ./*.csv 2>/dev/null || true
exit $code
