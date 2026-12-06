#!/bin/bash
# Scans every zip the holder has verified (state/verified.tsv, status OK) with scan.py
# (CVAT MOTS zips) or scan_wgisd.py (Embrapa), polling until state/DOWNLOADS_DONE exists
# and every verified zip is scanned. Runs on stud-1 next to the holder.
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=grape-scan
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/scan-%j.out
set -u
G=/home2/faculty/hjaczynski/grape-data-20261102
Z=/tmp/hj-grape-20261102/zips
ST=$G/state
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
cd "$G/runtime"; touch "$ST/scanned.tsv"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"
while true; do
  pending=0
  while IFS=$'\t' read -r status sub name size md5 dt ts; do
    [ "$status" = OK ] || continue
    grep -q -P "^\S+\t$sub\t$name\t" "$ST/scanned.tsv" && continue
    pending=1; vid="${name%.zip}"
    if [ "$sub" = embrapa-wgisd ]; then
      [ -f scan_wgisd.py ] || continue
      "$PY" scan_wgisd.py --zip "$Z/$sub/$name" --out "$G/stats/$sub" > "$G/logs/scan-$sub-$vid.log" 2>&1; rc=$?
    else
      "$PY" scan.py --zip "$Z/$sub/$name" --video "$vid" --source "$sub" --out "$G/stats/$sub" --workers 16 > "$G/logs/scan-$sub-$vid.log" 2>&1; rc=$?
    fi
    printf '%s\t%s\t%s\t%s\n' "$rc" "$sub" "$name" "$(date -Is)" >> "$ST/scanned.tsv"
    echo "scanned $sub/$name rc=$rc $(date -Is)"
  done < "$ST/verified.tsv"
  if [ -f "$ST/DOWNLOADS_DONE" ] && [ $pending = 0 ]; then
    n_ok=$(grep -c '^OK' "$ST/verified.tsv"); n_sc=$(wc -l < "$ST/scanned.tsv")
    [ "$n_sc" -ge "$n_ok" ] && break
  fi
  sleep 60
done
echo "all scanned $(date -Is)"
