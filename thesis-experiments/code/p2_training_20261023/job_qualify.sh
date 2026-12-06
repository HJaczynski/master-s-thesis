#!/bin/bash
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=05:00:00

# p2-training-20261023 J05: control-recipe qualification (YOLO26n s42, 5 epochs x LR {1e-4,1e-5} x BN {frozen,update})
# and the decide stage that freezes LR/BN for every arm; plus untouched-student exports and accuracies (U arms).
# Override the node with `sbatch --nodelist=stud-3 ...`. Submitted by the parent agent only; never by this package.
set -euo pipefail

root=/home2/faculty/hjaczynski/p2-training-20261023
py=/home2/faculty/hjaczynski/thesis-int8.XvHDaz/.venv/bin/python
runner="$root/runtime/p2_training_20261023/p2_train.py"
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then cases=(qualify-yolo26n u-yolo26n u-yolo11n); fi
args=()
for c in "${cases[@]}"; do args+=(--case "$c"); done
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK gpu=$CUDA_VISIBLE_DEVICES cases=${cases[*]} start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
lfs quota -h -u "$USER" /mnt/evafs 2>/dev/null | tail -n 2 || true
set +e
"$py" -u "$runner" --settings "$root/settings.json" --mode all "${args[@]}"
code=$?
set -e
"$py" -u "$runner" --settings "$root/settings.json" --mode summarize "${args[@]}" || true
cp "$root/results/study-summary.md" "$root/results/p2a-comparison.json" ./ 2>/dev/null || true
for c in "${cases[@]}"; do cp "$root/results/$c/summary.json" "./$c-summary.json" 2>/dev/null || true; done
echo "end=$(date -Is) exit=$code"
ls -lh ./*.json ./*.md 2>/dev/null || true
exit $code
