#!/bin/bash
# sha256 of every frozen grape artefact (manifests, splits.json, receipt, yaml, build-index,
# all images/labels of train/val/test/btg/wgisd). Usage: sbatch frozen_hash.sh <tag>
# Output: audit/frozen-sha256-<tag>.txt (sorted) and its own sha256 in the log.
#SBATCH --account=07-dyp-2526-l
#SBATCH --partition=student
#SBATCH --exclude=stud-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --job-name=grape-fhash
#SBATCH --output=/home2/faculty/hjaczynski/grape-data-20261102/logs/fhash-%j.out
set -eu
G=/home2/faculty/hjaczynski/grape-data-20261102
TAG=${1:?tag}
cd "$G"
{ ls manifests/manifest-train.json manifests/manifest-val.json manifests/manifest-test.json manifests/manifest-btg.json \
     manifests/manifest-wgisd.json manifests/splits.json data-receipt.json yolo/dataset.yaml yolo/dataset-btg.yaml \
     yolo/dataset-wgisd.yaml yolo/build-index.json
  for s in train val test btg wgisd; do find yolo/images/$s yolo/labels/$s -type f; done; } | sort | xargs sha256sum > "audit/frozen-sha256-$TAG.txt"
echo "files $(wc -l < audit/frozen-sha256-$TAG.txt)"; sha256sum "audit/frozen-sha256-$TAG.txt"
