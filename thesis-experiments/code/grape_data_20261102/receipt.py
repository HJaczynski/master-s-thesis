"""Write dataset YAMLs and the data receipt for the grape build (style of p2-data receipt).

Checks: files on disk == manifest entries per split; label lines per entry == n_bunches from
the scan; no video in two splits; no identical output image (sha256) or source frame CRC in two
splits; source zip md5 verified by the holder (state/verified.tsv) == manifest.tsv md5.
"""
import csv, glob, gzip, hashlib, itertools, json, os, sys

G = "/home2/faculty/hjaczynski/grape-data-20261102"
Y = os.path.join(G, "yolo"); M = os.path.join(G, "manifests"); R = os.path.join(G, "runtime")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
splits = json.load(open(os.path.join(M, "splits.json")))
idx = json.load(open(os.path.join(Y, "build-index.json")))
rec = {(r["split"], r["stem"]): r for r in idx["files"]}
problems = []
man = {}
for p in sorted(glob.glob(os.path.join(M, "manifest-*.json"))):
    d = json.load(open(p)); man[d["split"]] = d
    if sha(p) != splits["manifest_sha256"][os.path.basename(p)]:
        problems.append(f"manifest sha changed: {p}")
# WGISD source boxes with zero width/height (degenerate in the original annotation) are dropped
# by build.py (label policy); they are listed here and subtracted from the expected count.
degenerate = {}
wg = os.path.join(G, "stats", "embrapa-wgisd", "wgisd.instances.csv.gz")
if os.path.exists(wg):
    for row in csv.DictReader(gzip.open(wg, "rt")):
        x0, y0, x1, y1 = (min(max(float(row[k]), 0.0), 1e9) for k in ("x0", "y0", "x1", "y1"))
        if x1 <= x0 or y1 <= y0:
            k = "wgisd__" + row["frame_num"]
            degenerate[k] = degenerate.get(k, 0) + 1
counts, labels = {}, {}
for sp, d in man.items():
    imgs = sorted(glob.glob(os.path.join(Y, "images", sp, "*.jpg"))); labs = sorted(glob.glob(os.path.join(Y, "labels", sp, "*.txt")))
    if len(imgs) != d["n_frames"] or len(labs) != d["n_frames"]:
        problems.append(f"{sp}: {len(imgs)} images / {len(labs)} labels on disk vs {d['n_frames']} in manifest")
    nb = 0; empty = 0; byt = 0
    for e in d["frames"]:
        r = rec.get((sp, e["stem"]))
        if r is None:
            problems.append(f"missing build record {sp}/{e['stem']}"); continue
        if r["boxes"] != e["n_bunches"] - (degenerate.get(e["stem"], 0) if sp == "wgisd" else 0):
            problems.append(f"box count {sp}/{e['stem']}: label {r['boxes']} vs scan {e['n_bunches']}")
        nb += r["boxes"]; empty += r["boxes"] == 0; byt += r["image_bytes"]
    counts[sp] = dict(images=d["n_frames"], boxes=nb, empty_images=empty, videos=len(d["videos"]), jpeg_bytes=byt)
    labels[sp] = dict(videos=d["videos"])
sets = {sp: ({e["video"] for e in d["frames"]}, {rec[(sp, e["stem"])]["image_sha256"] for e in d["frames"] if (sp, e["stem"]) in rec},
             {e["image_crc"] for e in d["frames"]}) for sp, d in man.items()}
overlaps = {f"{a}&{b}": dict(videos=len(sets[a][0] & sets[b][0]), image_sha256=len(sets[a][1] & sets[b][1]), source_crc=len(sets[a][2] & sets[b][2]))
            for a, b in itertools.combinations(sorted(sets), 2)}
for k, v in overlaps.items():
    if any(v.values()):
        problems.append(f"overlap {k}: {v}")
# source zips
mt = {}
for ln in open(os.path.join(G, "manifest.tsv")):
    p = ln.rstrip("\n").split("\t")
    if len(p) >= 5:
        mt[(p[0], p[1])] = dict(url=p[2], size=int(p[3]), md5=p[4])
def read_ver(name):
    out = {}
    for ln in open(os.path.join(G, "state", name)):
        p = ln.rstrip("\n").split("\t")
        if len(p) >= 5:
            out[(p[1], p[2])] = dict(status=p[0], md5=p[4])
    return out
ver_scan = read_ver("verified-1936923.tsv")   # download used by the scan/statistics pass
ver = read_ver("verified-build.tsv")          # re-download used by this build
used = sorted({(e["source"], e["zip"]) for d in man.values() for e in d["frames"]})
src = {}
for k in used:
    v = ver.get(k, {}); m = mt[k]
    vs = ver_scan.get(k, {})
    ok = v.get("status") == "OK" and v.get("md5") == m["md5"] and vs.get("status") == "OK" and vs.get("md5") == m["md5"]
    if not ok:
        problems.append(f"zip md5 not verified: {k}")
    src[f"{k[0]}/{k[1]}"] = dict(md5=m["md5"], size=m["size"], url=m["url"], md5_verified_scan_and_build=ok)
not_used = sorted(f"{s}/{n}" for (s, n) in mt if (s, n) not in set(used))
# yamls
yml = {
    "dataset.yaml": f"# GrapeMOTS (CC BY 4.0) video-level split; see data-receipt.json\npath: {Y}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: grape\n",
    "dataset-btg.yaml": f"# Bodegas Terras Gauda 2021 (CC BY 4.0), cross-campaign test only\npath: {Y}\ntrain: images/train\nval: images/btg\ntest: images/btg\nnames:\n  0: grape\n",
    "dataset-wgisd.yaml": f"# Embrapa WGISD (CC BY-NC-SA 4.0), evaluation only, all 300 images\npath: {Y}\ntrain: images/train\nval: images/wgisd\ntest: images/wgisd\nnames:\n  0: grape\n",
}
for n, t in yml.items():
    open(os.path.join(Y, n), "w").write(t)
builders = {os.path.basename(p): sha(p) for p in sorted(glob.glob(os.path.join(R, "*.py")) + glob.glob(os.path.join(R, "*.sh")))}
receipt = dict(
    study="grape-data-20261102", builder=os.path.join(R, "build.py"), builder_sha256=builders.get("build.py"), scripts_sha256=builders,
    counts=counts, split_videos=labels,
    split_policy=splits["policy"], family_strides=splits["family_strides"], iou_max=splits["iou_max"],
    grapemots_assignment=splits["grapemots_assignment"], box_share=splits["box_share"], frame_share=splits["frame_share"],
    mode_constraint_satisfied=splits["mode_constraint_satisfied"],
    inputs=dict(manifests={k: dict(path=os.path.join(M, k), sha256=v) for k, v in splits["manifest_sha256"].items()},
                splits_json=dict(path=os.path.join(M, "splits.json"), sha256=sha(os.path.join(M, "splits.json"))),
                source_zips=src, source_zips_not_used=not_used),
    licences={"grapemots": "CC BY 4.0 (Zenodo 10625595)", "terras-gauda": "CC BY 4.0 (Zenodo 7330951)",
              "embrapa-wgisd": "CC BY-NC-SA 4.0 (Zenodo 3361736); evaluation only, non-commercial"},
    image_policy=dict(long_side=idx["long_side"], jpeg_quality=idx["quality"], subsampling=idx["subsampling"], resample=idx["resample"],
                      aspect="kept (no padding; letterbox at train/eval time)", sizes=sorted({tuple(r["size"]) and f"{r['size'][0]}x{r['size'][1]}" for r in idx["files"]})),
    label_policy=("single class 0 = grape bunch. GrapeMOTS/BTG: uint16 CVAT MOTS masks read from the zip, value = 1000*class + id; "
                  "class 1 ('Grape') kept, other classes (trunk=2, pole=3 in NoPathPlanning_2) dropped; one box per instance id, "
                  "xyxy = mask extent (x1/y1 exclusive), normalised to the source frame, 6 decimals; no size filter; empty label file "
                  "if no bunch. WGISD: the dataset's own normalised boxes, clipped to [0,1]; zero-area boxes dropped (1 box, listed in degenerate_source_boxes_dropped)."),
    outputs={**{n: sha(os.path.join(Y, n)) for n in yml}, "build-index.json": sha(os.path.join(Y, "build-index.json"))},
    degenerate_source_boxes_dropped=degenerate,
    overlaps=overlaps, problems=problems, status="passed" if not problems else "failed")
json.dump(receipt, open(os.path.join(G, "data-receipt.json"), "w"), indent=1)
print(json.dumps(dict(status=receipt["status"], counts=counts, problems=problems[:10], overlaps=overlaps), indent=1))
