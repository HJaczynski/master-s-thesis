#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00

# cpu-runtimes-20261021: all four cases sequentially in one CPU allocation (no GPU requested).
# Submitted through the Claude Science ssh:eden target; the wrapper adds --job-name/--output.
export CUDA_VISIBLE_DEVICES=''
root=/home2/faculty/hjaczynski/cpu-runtimes-20261021
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
grep -o -w -E "amx_int8|amx_bf16|avx512_vnni|avx512_bf16" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
"$py" -u "$root/runtime/cpu_runtimes_20261021/cpu_study.py" --settings "$root/settings.json" --mode all
cp "$root/results/study-summary.md" "$root/results/study-status.json" ./ 2>/dev/null || true
for c in cpu-yolo26n-640 cpu-yolo11n-640 cpu-ssdlite320 cpu-yolo26s-640; do
  cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true
done
echo "end=$(date -Is)"
ls -lh ./*.json ./*.md 2>/dev/null || true
