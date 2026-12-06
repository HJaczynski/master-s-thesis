"""Follow-up (user-approved 2026-11-04, answer 'All train frames'): split 'train_all' =
every paired (image + mask) annotated frame of the 7 GrapeMOTS train videos, stride 1.

Reads the frozen manifests/splits.json (train-video assignment) and the scan outputs
stats/grapemots/<video>.frames.csv; writes manifests/manifest-train_all.json (same entry schema
as make_splits.py) and manifests/splits-train_all.json (rule, per-video frames/boxes/tracks,
sha256 of the manifest, overlap assertions vs val/test/btg/wgisd by video and source CRC).
Image-sha256 overlap is added by receipt_train_all.py after the build. Frozen files are only read.
Checks that every stride-7 train entry appears unchanged in train_all (superset, by design).
"""
import csv, hashlib, json, os, sys

G = "/home2/faculty/hjaczynski/grape-data-20261102"
M = os.path.join(G, "manifests")
OUT_MAN = os.path.join(M, "manifest-train_all.json"); OUT_SPL = os.path.join(M, "splits-train_all.json")
for p in (OUT_MAN, OUT_SPL):
    if os.path.exists(p):
        sys.exit(f"{p} exists, refusing")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
splits = json.load(open(os.path.join(M, "splits.json")))
videos = sorted(v for v, s in splits["grapemots_assignment"].items() if s == "train")
md5 = {}
for ln in open(os.path.join(G, "manifest.tsv")):
    p = ln.rstrip("\n").split("\t")
    if len(p) >= 5:
        md5[(p[0], p[1])] = p[4]
tracks = {r["video"]: int(float(r["tracks"])) for r in csv.DictReader(open(os.path.join(G, "stats", "analysis", "per_video.csv"))) if r["source"] == "grapemots"}
frames, per_video = [], {}
for v in videos:
    rows = list(csv.DictReader(open(os.path.join(G, "stats", "grapemots", f"{v}.frames.csv"))))
    E = []
    for f in rows:
        stem_img = os.path.splitext(os.path.basename(f["image_member"]))[0]
        E.append(dict(split="train_all", source="grapemots", video=v, zip=f"{v}.zip", zip_md5=md5[("grapemots", f"{v}.zip")],
                      image_member=f["image_member"], image_crc=f["image_crc"], W=int(f["W"]), H=int(f["H"]), rank=int(f["rank"]),
                      n_bunches=int(f["n_cls1"]), stem=f"{v}__{stem_img}", mask_member=f["mask_member"], mask_crc=f["mask_crc"]))
    per_video[v] = dict(frames=len(E), boxes=sum(e["n_bunches"] for e in E), tracks=tracks[v], empty_frames=sum(e["n_bunches"] == 0 for e in E))
    frames += E
frames.sort(key=lambda e: (e["video"], e["rank"]))
# superset check against the frozen stride-7 train manifest
tr = json.load(open(os.path.join(M, "manifest-train.json")))
by_stem = {e["stem"]: e for e in frames}
mismatch = [e["stem"] for e in tr["frames"] if by_stem.get(e["stem"]) != {**e, "split": "train_all"}]
assert not mismatch, f"{len(mismatch)} stride-7 entries differ: {mismatch[:3]}"
doc = dict(split="train_all", n_frames=len(frames), n_bunch_boxes=sum(e["n_bunches"] for e in frames), videos=videos, frames=frames)
with open(OUT_MAN, "w") as fh:
    json.dump(doc, fh, indent=0)
man_sha = sha(OUT_MAN)
# overlap assertions vs held-out splits (videos, source frame CRC)
ov = {}
for sp in ("val", "test", "btg", "wgisd"):
    d = json.load(open(os.path.join(M, f"manifest-{sp}.json")))
    ov[f"train_all&{sp}"] = dict(videos=len(set(videos) & {e["video"] for e in d["frames"]}),
                                 source_crc=len({e["image_crc"] for e in frames} & {e["image_crc"] for e in d["frames"]}),
                                 image_sha256="checked after build (receipt_train_all.py)")
assert all(x["videos"] == 0 and x["source_crc"] == 0 for x in ov.values()), ov
spl = dict(split="train_all", rule=("stride 1: every paired (image+mask) annotated frame of the 7 GrapeMOTS train videos of the "
                                    "frozen video split (splits.json); images without a mask excluded as in the frozen build"),
           approved="user ask_user answer 'All train frames' (2026-11-04)", videos=videos, per_video=per_video,
           counts=dict(frames=len(frames), boxes=doc["n_bunch_boxes"], videos=len(videos)),
           superset_of=dict(manifest="manifest-train.json", sha256=sha(os.path.join(M, "manifest-train.json")), frames=len(tr["frames"]),
                            note="all stride-7 train entries are contained unchanged (overlap with 'train' is by design)"),
           frozen_splits_json_sha256=sha(os.path.join(M, "splits.json")),
           manifest_sha256={"manifest-train_all.json": man_sha}, overlaps=ov)
with open(OUT_SPL, "w") as fh:
    json.dump(spl, fh, indent=1)
print(json.dumps(dict(counts=spl["counts"], per_video=per_video, sha=man_sha, overlaps=ov), indent=1))
