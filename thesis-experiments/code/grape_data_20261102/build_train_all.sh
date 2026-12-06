#!/bin/bash
# Follow-up build of split 'train_all' (stride 1 over the 7 GrapeMOTS train videos).
# 1) manifest (make_train_all.py), 2) storage gate: stop if the build would leave < 10 GB or
# < 15,000 files free, 3) per zip: download to node-local /tmp, md5 check, build.py --only-zip
# (same settings: 1280 long side, JPEG q95 4:2:0), delete zip, 4) merge into
# build-index-train_all.json, 5) receipt_train_all.py. Frozen artefacts are not written.
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --exclude=stud-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --job-name=grape-trainall
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/trainall-%j.out
set -u
G=/home2/faculty/hjaczynski/grape-data-20261102
T=/tmp/hj-grape-trainall-${SLURM_JOB_ID}
export PYTHONPATH=/home2/faculty/hjaczynski/thesis-pruning-20261023/site
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home2/faculty/hjaczynski/thesis-qat-20261029/.venv/bin/python
MAN=$G/manifests/manifest-train_all.json
mkdir -p "$T/zips/grapemots"; trap 'rm -rf "$T"; echo "tmp cleaned $(date -Is)"' EXIT
trap 'echo "got TERM $(date -Is)"; exit 143' TERM INT
cd "$G/runtime"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"
[ -e "$G/yolo/build-index-train_all.json" ] && { echo "build-index-train_all.json exists, refusing"; exit 3; }
[ -f "$MAN" ] || "$PY" make_train_all.py || { echo "STOP: manifest step failed"; exit 8; }
NF=$("$PY" -c "import json;print(json.load(open('$MAN'))['n_frames'])")
# storage gate: mean JPEG size of the frozen train build x frames; 2 files per frame + 20
EST_B=$("$PY" -c "import json;d=json.load(open('$G/data-receipt.json'))['counts']['train'];print(int(d['jpeg_bytes']/d['images']*$NF*1.1))")
EST_F=$((2*NF + 20))
FREE_B=$(df -B1 --output=avail "$G" | tail -1 | tr -d ' '); FREE_F=$(df --output=iavail "$G" | tail -1 | tr -d ' ')
echo "frames=$NF est_bytes=$EST_B est_files=$EST_F free_bytes=$FREE_B free_files=$FREE_F"
if [ $((FREE_B - EST_B)) -lt 10000000000 ] || [ $((FREE_F - EST_F)) -lt 15000 ]; then echo "STOP: storage gate"; exit 9; fi
touch "$G/state/verified-train_all.tsv"
ZIPS=$("$PY" -c "import json;print(' '.join(sorted({e['zip'] for e in json.load(open('$MAN'))['frames']})))")
for name in $ZIPS; do
  part="$G/yolo/.parts-train_all/grapemots__${name}.json"
  [ -f "$part" ] && { echo "skip $name (part exists)"; continue; }
  IFS=$'\t' read -r sub nm url size md5 < <(awk -F'\t' -v n="$name" '$1=="grapemots" && $2==n' "$G/manifest.tsv")
  f="$T/$name"; ok=0; m=none; t0=$(date +%s)
  for attempt in 1 2 3 4 5 6; do
    curl -fsSL --retry 6 --retry-delay 60 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$url" & wait $!; rc=$?
    s=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$s" = "$size" ]; then
      m=$(md5sum "$f" | cut -d' ' -f1); [ "$m" = "$md5" ] && { ok=1; break; }
      echo "MD5MISMATCH $name got=$m attempt=$attempt"; rm -f "$f"
    else
      echo "INCOMPLETE $name rc=$rc size=$s want=$size attempt=$attempt"; [ "$s" -gt "$size" ] && rm -f "$f"
    fi
    sleep $((60*attempt)) & wait $!
  done
  dt=$(( $(date +%s) - t0 ))
  st=$([ $ok = 1 ] && echo OK || echo FAILED)
  printf '%s\tgrapemots\t%s\t%s\t%s\t%s\t%s\n' "$st" "$name" "$size" "$m" "$dt" "$(date -Is)" >> "$G/state/verified-train_all.tsv"
  [ $ok = 1 ] || { echo "STOP: $name not verified"; exit 4; }
  mv "$f" "$T/zips/grapemots/$name"
  "$PY" build.py --manifest "$MAN" --out "$G/yolo" --zip-root "$T/zips" --only-zip "grapemots/$name" --parts-name .parts-train_all \
     --long-side 1280 --quality 95 --workers 8 || { echo "STOP: build failed for $name"; exit 5; }
  rm -f "$T/zips/grapemots/$name"
done
"$PY" build.py --manifest "$MAN" --out "$G/yolo" --merge --parts-name .parts-train_all --index-name build-index-train_all.json \
   --long-side 1280 --quality 95 || exit 6
"$PY" receipt_train_all.py || exit 7
du -sb "$G/yolo/images/train_all" "$G/yolo/labels/train_all"; du -s --inodes "$G/yolo/images/train_all" "$G/yolo/labels/train_all"
df -h "$G" | tail -1; df -i "$G" | tail -1
echo "end $(date -Is)"
