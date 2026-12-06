#!/bin/bash
# Holder job: downloads the source zips sequentially to node-local /tmp on stud-1,
# md5-verifies each against manifest order file, records results on the home
# (state/verified.tsv, a few KB), then keeps the zips available for worker jobs
# pinned to the same node until state/STOP appears or ~23 h elapse.
# All /tmp data is removed by the EXIT trap. Nothing large is written to the home.
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --nodelist=stud-1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=23:50:00
#SBATCH --job-name=grape-holder
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/holder-%j.out
set -u
G=/home2/faculty/hjaczynski/grape-data-20261102
T=/tmp/hj-grape-20261102
ST=$G/state
mkdir -p "$T/zips" "$ST"
cleanup() { rm -rf "$T"; echo "cleanup done $(date -Is)"; }
trap cleanup EXIT
trap 'echo "got TERM $(date -Is)"; exit 143' TERM INT
echo "host=$(hostname) start=$(date -Is) job=${SLURM_JOB_ID}"
echo "${SLURM_JOB_ID} $(hostname)" > "$ST/holder.jobid"
while IFS=$'\t' read -r sub name url size md5; do
  [ -z "$name" ] && continue
  d="$T/zips/$sub"; mkdir -p "$d"; f="$d/$name"; ok=0; m=none
  t0=$(date +%s)
  for attempt in 1 2 3 4 5 6; do
    curl -fsSL --retry 6 --retry-delay 60 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$url" &
    wait $!; rc=$?
    s=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$s" = "$size" ]; then
      m=$(md5sum "$f" | cut -d' ' -f1)
      if [ "$m" = "$md5" ]; then ok=1; break; fi
      echo "MD5MISMATCH $sub/$name got=$m want=$md5 attempt=$attempt"; rm -f "$f"
    else
      echo "INCOMPLETE $sub/$name rc=$rc size=$s want=$size attempt=$attempt"
      [ "$s" -gt "$size" ] && rm -f "$f"
    fi
    sleep $((60*attempt)) & wait $!
  done
  dt=$(( $(date +%s) - t0 ))
  if [ $ok = 1 ]; then
    printf 'OK\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$name" "$size" "$m" "$dt" "$(date -Is)" >> "$ST/verified.tsv"
  else
    printf 'FAILED\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$name" "$size" "$m" "$dt" "$(date -Is)" >> "$ST/verified.tsv"
  fi
  df -h /tmp | tail -1
  sleep 5 & wait $!
done < "$G/runtime/download-order.tsv"
echo "downloads finished $(date -Is)"; touch "$ST/DOWNLOADS_DONE"
while [ ! -f "$ST/STOP" ] && [ $SECONDS -lt 83000 ]; do sleep 60 & wait $!; done
echo "holder exiting $(date -Is) stopfile=$( [ -f "$ST/STOP" ] && echo yes || echo no )"
