"""Receipt for the follow-up 'train_all' split (stride 1 over the 7 GrapeMOTS train videos).

Checks: manifest sha256 == splits-train_all.json record; images/labels on disk == manifest entries;
label lines == scan bunch count per frame; source zips md5-verified at build (state/verified-train_all.tsv);
0 shared videos / source CRC / output image sha256 with val, test, btg, wgisd (frozen build-index.json);
reproducibility: the stride-7 'train' frames rebuilt here are byte-identical to the frozen train build.
Writes yolo/dataset-train_all.yaml, fills the image-sha256 overlap into splits-train_all.json, and
writes data-receipt-train_all.json. Frozen files are only read.
"""
import glob, hashlib, json, os

G = "/home2/faculty/hjaczynski/grape-data-20261102"
Y = os.path.join(G, "yolo"); M = os.path.join(G, "manifests"); R = os.path.join(G, "runtime")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
problems = []
spl_p = os.path.join(M, "splits-train_all.json"); man_p = os.path.join(M, "manifest-train_all.json")
spl = json.load(open(spl_p)); man = json.load(open(man_p))
if sha(man_p) != spl["manifest_sha256"]["manifest-train_all.json"]:
    problems.append("manifest-train_all.json sha256 differs from splits-train_all.json")
idx = json.load(open(os.path.join(Y, "build-index-train_all.json")))
rec = {r["stem"]: r for r in idx["files"] if r["split"] == "train_all"}
imgs = glob.glob(os.path.join(Y, "images", "train_all", "*.jpg")); labs = glob.glob(os.path.join(Y, "labels", "train_all", "*.txt"))
if not (len(imgs) == len(labs) == man["n_frames"] == len(rec)):
    problems.append(f"counts: {len(imgs)} images, {len(labs)} labels, {len(rec)} records, {man['n_frames']} manifest")
per_video = {}
for e in man["frames"]:
    r = rec.get(e["stem"])
    if r is None:
        problems.append(f"missing record {e['stem']}"); continue
    if r["boxes"] != e["n_bunches"]:
        problems.append(f"box count {e['stem']}: {r['boxes']} vs {e['n_bunches']}")
    pv = per_video.setdefault(e["video"], dict(frames=0, boxes=0, jpeg_bytes=0))
    pv["frames"] += 1; pv["boxes"] += r["boxes"]; pv["jpeg_bytes"] += r["image_bytes"]
for v, d in per_video.items():
    d["tracks"] = spl["per_video"][v]["tracks"]
frozen = json.load(open(os.path.join(Y, "build-index.json")))["files"]
mine_img = {r["image_sha256"] for r in rec.values()}
img_ov = {}
for sp in ("val", "test", "btg", "wgisd"):
    n = len(mine_img & {r["image_sha256"] for r in frozen if r["split"] == sp})
    img_ov[f"train_all&{sp}"] = n
    if n:
        problems.append(f"image sha256 overlap with {sp}: {n}")
    spl["overlaps"][f"train_all&{sp}"]["image_sha256"] = n
    if spl["overlaps"][f"train_all&{sp}"]["videos"] or spl["overlaps"][f"train_all&{sp}"]["source_crc"]:
        problems.append(f"video/CRC overlap with {sp}")
ftrain = {r["stem"]: r for r in frozen if r["split"] == "train"}
same = sum(1 for s_, r in ftrain.items() if s_ in rec and rec[s_]["image_sha256"] == r["image_sha256"] and rec[s_]["label_sha256"] == r["label_sha256"])
if same != len(ftrain):
    problems.append(f"reproducibility: {same}/{len(ftrain)} stride-7 train frames byte-identical")
mt = {}
for ln in open(os.path.join(G, "manifest.tsv")):
    p = ln.rstrip("\n").split("\t")
    if len(p) >= 5:
        mt[(p[0], p[1])] = dict(url=p[2], size=int(p[3]), md5=p[4])
ver = {}
for ln in open(os.path.join(G, "state", "verified-train_all.tsv")):
    p = ln.rstrip("\n").split("\t")
    if len(p) >= 5:
        ver[(p[1], p[2])] = dict(status=p[0], md5=p[4])
src = {}
for k in sorted({(e["source"], e["zip"]) for e in man["frames"]}):
    ok = ver.get(k, {}).get("status") == "OK" and ver[k]["md5"] == mt[k]["md5"]
    if not ok:
        problems.append(f"zip md5 not verified: {k}")
    src[f"{k[0]}/{k[1]}"] = dict(md5=mt[k]["md5"], size=mt[k]["size"], md5_verified_build=ok)
yml = os.path.join(Y, "dataset-train_all.yaml")
open(yml, "w").write(f"# GrapeMOTS train_all (stride 1 over the 7 train videos; CC BY 4.0); val/test as in dataset.yaml; see data-receipt-train_all.json\n"
                     f"path: {Y}\ntrain: images/train_all\nval: images/val\ntest: images/test\nnames:\n  0: grape\n")
spl["image_sha256_overlap_checked"] = True
with open(spl_p, "w") as fh:
    json.dump(spl, fh, indent=1)
builders = {os.path.basename(p): sha(p) for p in sorted(glob.glob(os.path.join(R, "*.py")) + glob.glob(os.path.join(R, "*.sh")))}
receipt = dict(
    study="grape-data-20261102", split="train_all", builder=os.path.join(R, "build.py"), builder_sha256=builders.get("build.py"),
    scripts_sha256=builders, rule=spl["rule"], approved=spl["approved"],
    counts=dict(images=len(rec), boxes=sum(r["boxes"] for r in rec.values()), empty_images=sum(r["boxes"] == 0 for r in rec.values()),
                videos=len(per_video), jpeg_bytes=sum(r["image_bytes"] for r in rec.values())),
    per_video=per_video,
    inputs=dict(manifest=dict(path=man_p, sha256=sha(man_p)), splits_train_all_json=dict(path=spl_p, sha256=sha(spl_p)),
                frozen_splits_json_sha256=spl["frozen_splits_json_sha256"], source_zips=src),
    image_policy=dict(long_side=idx["long_side"], jpeg_quality=idx["quality"], subsampling=idx["subsampling"], resample=idx["resample"],
                      sizes=sorted({f"{r['size'][0]}x{r['size'][1]}" for r in rec.values()})),
    label_policy="identical to data-receipt.json (class 1 instance ids -> one xyxy box each, normalised, 6 decimals; class 0 = grape)",
    outputs={"dataset-train_all.yaml": sha(yml), "build-index-train_all.json": sha(os.path.join(Y, "build-index-train_all.json"))},
    overlaps=dict(videos_crc=spl["overlaps"], image_sha256=img_ov),
    reproducibility=dict(stride7_train_frames=len(ftrain), byte_identical_image_and_label=same),
    problems=problems, status="passed" if not problems else "failed")
json.dump(receipt, open(os.path.join(G, "data-receipt-train_all.json"), "w"), indent=1)
print(json.dumps(dict(status=receipt["status"], counts=receipt["counts"], per_video=per_video, problems=problems[:10],
                      reproducibility=receipt["reproducibility"], image_overlap=img_ov), indent=1))
