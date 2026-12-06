#!/bin/bash
# Step 4 (streaming): for each source zip in runtime/download-order.tsv, download it to
# node-local /tmp, md5-verify against manifest.tsv, build that zip's manifest entries
# (build.py --only-zip), delete the zip. Then merge the per-zip indexes, write the YAMLs and
# data-receipt.json. Resumable: zips whose part index exists are skipped. A zip that fails
# md5 after 6 attempts stops the job (no silent reduction).
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --exclude=stud-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --job-name=grape-build
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/build-%j.out
set -u
G=/home2/faculty/hjaczynski/grape-data-20261102
T=/tmp/hj-grape-build-${SLURM_JOB_ID}
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
LONG=${LONG:-1280}; Q=${Q:-95}
mkdir -p "$T"; trap 'rm -rf "$T"; echo "tmp cleaned $(date -Is)"' EXIT
trap 'echo "got TERM $(date -Is)"; exit 143' TERM INT
cd "$G/runtime"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is) long_side=$LONG quality=$Q"
df -h "$G" | tail -1; df -i "$G" | tail -1
[ -e "$G/yolo/build-index.json" ] && { echo "build-index.json exists, refusing"; exit 3; }
touch "$G/state/verified-build.tsv"
while IFS=$'\t' read -r sub name url size md5; do
  [ -z "$name" ] && continue
  part="$G/yolo/.parts/${sub}__${name}.json"
  [ -f "$part" ] && { echo "skip $sub/$name (part exists)"; continue; }
  f="$T/$name"; ok=0; m=none; t0=$(date +%s)
  for attempt in 1 2 3 4 5 6; do
    curl -fsSL --retry 6 --retry-delay 60 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$url" & wait $!; rc=$?
    s=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$s" = "$size" ]; then
      m=$(md5sum "$f" | cut -d' ' -f1); [ "$m" = "$md5" ] && { ok=1; break; }
      echo "MD5MISMATCH $sub/$name got=$m attempt=$attempt"; rm -f "$f"
    else
      echo "INCOMPLETE $sub/$name rc=$rc size=$s want=$size attempt=$attempt"; [ "$s" -gt "$size" ] && rm -f "$f"
    fi
    sleep $((60*attempt)) & wait $!
  done
  dt=$(( $(date +%s) - t0 ))
  if [ $ok != 1 ]; then
    printf 'FAILED\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$name" "$size" "$m" "$dt" "$(date -Is)" >> "$G/state/verified-build.tsv"
    echo "STOP: $sub/$name not verified"; exit 4
  fi
  printf 'OK\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$name" "$size" "$m" "$dt" "$(date -Is)" >> "$G/state/verified-build.tsv"
  mkdir -p "$T/zips/$sub"; mv "$f" "$T/zips/$sub/$name"
  "$PY" build.py --manifest $G/manifests/manifest-*.json --out "$G/yolo" --zip-root "$T/zips" --only-zip "$sub/$name" \
     --long-side "$LONG" --quality "$Q" --workers 8 || { echo "STOP: build failed for $sub/$name"; exit 5; }
  rm -f "$T/zips/$sub/$name"
done < "$G/runtime/download-order.tsv"
"$PY" build.py --manifest $G/manifests/manifest-*.json --out "$G/yolo" --merge --long-side "$LONG" --quality "$Q" || exit 6
"$PY" receipt.py || exit 7
rm -rf "$G/yolo/.parts.done"; mv "$G/yolo/.parts" "$G/yolo/.parts.done"
du -sb "$G/yolo"; du -s --inodes "$G/yolo"; du -sb "$G"; du -s --inodes "$G"
df -h "$G" | tail -1; df -i "$G" | tail -1
echo "end $(date -Is)"
