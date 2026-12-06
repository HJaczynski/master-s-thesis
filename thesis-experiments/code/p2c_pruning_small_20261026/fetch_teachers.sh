#!/bin/bash
# p2c-pruning-small-20261026 F0 (OPTIONAL, login node, standard library only): download the larger KD teachers once.
# Reuses p2_training_20261023/fetch_weights.py unchanged (official ultralytics/assets release URL only; refuses to
# overwrite; writes settings['weight_receipts'][name] with url, final url, bytes, sha256 and UTC time). The receipts
# and files are hashed into the identity of every case that uses them, so the sha256 is frozen from the first run.
# Needed only by reckd-<s>-best-yolo26m/yolo11m-s42/s43. Run from the study root:
#   cd /home2/faculty/hjaczynski/p2c-pruning-small-20261026 && bash runtime/p2c_pruning_small_20261026/fetch_teachers.sh
# If a URL 404s, check the release tag on https://github.com/ultralytics/assets/releases and rerun with that tag
# (TAG=v8.x.y bash fetch_teachers.sh); nothing is written on failure.
set -euo pipefail
root=/home2/faculty/hjaczynski/p2c-pruning-small-20261026
tag=${TAG:-v8.4.0}
fetch="$root/runtime/p2_training_20261023/fetch_weights.py"
for name in yolo26m yolo11m; do
  if [ -e "$root/weights/$name.pt" ]; then echo "$name exists (frozen), skipping"; continue; fi
  python3 "$fetch" --settings "$root/settings.json" --name "$name" \
    --url "https://github.com/ultralytics/assets/releases/download/$tag/$name.pt"
done
sha256sum "$root/weights/"*.pt
