#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# p3-qat-kd-20261029 timing (time-<net>): CPU only on stud-3 (CUDA hidden), cpu_study timing protocol of cpu-deploy-v2
# (5 seeded shuffled rounds x {1,4} threads, fresh pinned process per stage, 128 images x 3 passes after 20 warm-ups).
# Only for networks whose select-<net>/completed/gate.json lists a useful arm (the case fails closed in its first
# stage otherwise). stud-3 is shared: every timing receipt records `squeue -w` co-tenants before and after.
# Never run two of our timing jobs at once on stud-3. Submitted by the parent only.
export CUDA_VISIBLE_DEVICES=''
unset ONEDNN_MAX_CPU_ISA OV_CPU_MAX_ISA DNNL_MAX_CPU_ISA   # capped stages set these per stage process
set -euo pipefail
root=/home2/faculty/hjaczynski/p3-qat-kd-20261029
py=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
overlay=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
runner="$root/runtime/p3_qat_kd_20261029/p3_run.py"
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then echo "usage: sbatch job_stud3.sh time-<net>" >&2; exit 2; fi
args=()
for c in "${cases[@]}"; do args+=(--case "$c"); done
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK cases=${cases[*]} start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16|avx_vnni" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
squeue -h -w stud-3 -o '%i|%u|%C|%b|%j' || true
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize "${args[@]}" || true
for c in "${cases[@]}"; do cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true; done
echo "end=$(date -Is) exit=$code"
exit $code
