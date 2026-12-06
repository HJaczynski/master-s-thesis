#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=14:00:00

# cpu-int8-mixed-20261022: YOLO26n then YOLO26s in one CPU allocation (no GPU requested).
export CUDA_VISIBLE_DEVICES=''
root=/home2/faculty/hjaczynski/cpu-int8-mixed-20261022
py=/home2/faculty/hjaczynski/thesis-openvino-20261021/.venv/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
grep -m1 "model name" /proc/cpuinfo
"$py" -u "$root/runtime/cpu_int8_mixed_20261022/cpu_mixed.py" --settings "$root/settings.json" --mode all
cp "$root/results/study-summary.md" "$root/results/study-status.json" ./ 2>/dev/null || true
for c in cpu-yolo26n-640 cpu-yolo26s-640; do
  cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true
done
echo "end=$(date -Is)"
ls -lh ./*.json ./*.md 2>/dev/null || true
