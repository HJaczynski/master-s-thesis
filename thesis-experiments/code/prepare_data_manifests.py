"""Create deterministic, disjoint train2017 calibration/development manifests.

This is a login-node-safe standard-library script. It reads COCO JSON only; it
does not import NumPy, download images, or use validation images for selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {"images", "annotations", "categories"}
    if not required <= data.keys():
        raise ValueError(f"Not a COCO instances file: {path}")
    return data


def select(images, annotations, categories, calibration_size, development_size, seed):
    if calibration_size <= 0 or development_size <= 0:
        raise ValueError("Both split sizes must be positive")
    by_image = defaultdict(set)
    for ann in annotations:
        by_image[ann["image_id"]].add(ann["category_id"])
    # Deterministic category-aware order: first cover every category, then fill
    # from a seeded shuffle. This avoids a calibration set dominated by a few classes.
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    remaining = {image["id"]: image for image in shuffled}
    cat_ids = sorted(categories)
    calibration = []
    for category in cat_ids:
        candidates = [image for image in shuffled if image["id"] in remaining and category in by_image[image["id"]]]
        if candidates:
            image = candidates[0]
            calibration.append(image)
            remaining.pop(image["id"], None)
    calibration.extend(image for image in shuffled if image["id"] in remaining and len(calibration) < calibration_size)
    calibration = calibration[:calibration_size]
    used = {image["id"] for image in calibration}
    development = []
    for category in cat_ids:
        candidates = [image for image in shuffled
                      if image["id"] not in used and category in by_image[image["id"]]]
        if candidates:
            image = candidates[0]
            development.append(image)
            used.add(image["id"])
    development.extend(image for image in shuffled
                       if image["id"] not in used and len(development) < development_size)
    development = development[:development_size]
    if len(calibration) != calibration_size or len(development) != development_size:
        raise ValueError(f"Train annotation has only {len(images)} images")
    return calibration, development, by_image


def manifest(images, by_image, source, split, seed):
    return {
        "schema": "coco-manifest-v1", "split": split, "source": "train2017",
        "seed": seed, "source_annotations": str(source), "source_sha256": sha256(source),
        "count": len(images),
        "category_histogram": dict(sorted(Counter(c for image in images for c in by_image[image["id"]]).items())),
        "images": sorted(images, key=lambda image: image["id"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--calibration-size", type=int, default=500)
    p.add_argument("--development-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260916)
    args = p.parse_args()
    data = load(args.annotations)
    categories = {c["id"] for c in data["categories"]}
    calibration, development, by_image = select(data["images"], data["annotations"], categories,
                                                 args.calibration_size, args.development_size, args.seed)
    assert not ({x["id"] for x in calibration} & {x["id"] for x in development})
    args.output.mkdir(parents=True, exist_ok=True)
    for split, images in (("calibration", calibration), ("development", development)):
        destination = args.output / f"{split}-{len(images)}.json"
        destination.write_text(json.dumps(manifest(images, by_image, args.annotations, split, args.seed), indent=2), encoding="utf-8")
        print(f"Wrote {len(images)} {split} images: {destination}")
    report = {"annotations": str(args.annotations), "annotations_sha256": sha256(args.annotations),
              "calibration_ids": sorted(x["id"] for x in calibration),
              "development_ids": sorted(x["id"] for x in development),
              "disjoint": True, "validation_policy": "COCO val2017 is excluded by source split"}
    (args.output / "split-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Split report:", args.output / "split-report.json")


if __name__ == "__main__":
    main()
