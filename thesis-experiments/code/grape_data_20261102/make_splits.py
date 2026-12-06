"""Fix splits and frame sampling (step 3) and freeze the manifests.

Stride rule (per source family): S = max over its videos of s_v, where s_v is the smallest lag
(in annotated-frame steps) at which the median IoU of the same bunch (same instance id) between
frames r and r+lag is below IOU_MAX, i.e. a typical bunch box has moved by about its own size.
Sampled frames: ranks 0, S, 2S, ... of the paired (image+mask) frames of each video.

GrapeMOTS video split: exhaustive search over all assignments of the videos to train/val/test
(3^n). Constraints: every split non-empty; if feasible val and test each contain at least one
PathPlanning and one NoPathPlanning video. Objective: squared deviation of each split's share
of sampled bunch boxes from the target (0.70/0.15/0.15); ties broken by the share of sampled
frames, then lexicographically. Bodegas Terras Gauda -> split 'btg' (cross-campaign test),
Embrapa WGISD -> split 'wgisd' (evaluation only, CC BY-NC-SA 4.0), all images.

Outputs (in --out): manifest-<split>.json per split, splits.json (assignment, policy, sha256 of
every manifest), and the stride table.
"""
import argparse, glob, hashlib, itertools, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="/home2/faculty/hjaczynski/grape-data-20261102/stats")
ap.add_argument("--manifest-tsv", default="/home2/faculty/hjaczynski/grape-data-20261102/manifest.tsv")
ap.add_argument("--out", default="/home2/faculty/hjaczynski/grape-data-20261102/manifests")
ap.add_argument("--iou-max", type=float, default=0.05)
ap.add_argument("--target", default="0.70,0.15,0.15")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TARGET = np.array([float(x) for x in a.target.split(",")]); SPL = ("train", "val", "test")
md5 = {}
for ln in open(a.manifest_tsv):
    p = ln.rstrip("\n").split("\t")
    if len(p) >= 5:
        md5[(p[0], p[1])] = p[4]
pv = pd.read_csv(os.path.join(a.stats, "analysis", "per_video.csv"))
lg = pd.read_csv(os.path.join(a.stats, "analysis", "lags.csv"))

stride_rows, strides = [], {}
for (src, v), g in lg.groupby(["source", "video"]):
    g = g.sort_values("lag"); ok = g[g.same_track_iou_median < a.iou_max]
    s_v = int(ok.lag.iloc[0]) if len(ok) else int(g.lag.max())
    row = g[g.lag == s_v].iloc[0]
    stride_rows.append(dict(source=src, video=v, s_v=s_v, overlap_median_at_s=row.overlap_median,
                            track_jaccard_median_at_s=row.track_jaccard_median, criterion_met=bool(len(ok))))
st = pd.DataFrame(stride_rows)
for src, g in st.groupby("source"):
    strides[src] = int(g.s_v.max())
st["family_stride"] = st.source.map(strides)


def frames_of(src, v):
    fr = pd.read_csv(os.path.join(a.stats, src, f"{v}.frames.csv"))
    return fr


entries = {}
for r in pv.itertuples():
    src, v = r.source, r.video
    fr = frames_of(src, v)
    if src == "embrapa-wgisd":
        sel = fr
    else:
        sel = fr[fr["rank"] % strides[src] == 0]
    zipname = f"{v}.zip" if src != "embrapa-wgisd" else json.load(open(os.path.join(a.stats, src, "wgisd.summary.json")))["zip"]
    E = []
    for f in sel.itertuples():
        stem_img = os.path.splitext(os.path.basename(f.image_member))[0]
        e = dict(source=src, video=v, zip=zipname, zip_md5=md5[(src, zipname)], image_member=f.image_member,
                 image_crc=f.image_crc, W=int(f.W), H=int(f.H), rank=int(f.rank), n_bunches=int(f.n_cls1),
                 stem=f"{v}__{stem_img}")
        if src == "embrapa-wgisd":
            e.update(label_member=f.label_member, label_crc=f.label_crc, orig_split=f.orig_split if isinstance(f.orig_split, str) else "")
        else:
            e.update(mask_member=f.mask_member, mask_crc=f.mask_crc)
        E.append(e)
    entries[(src, v)] = E

gm = sorted(v for s, v in entries if s == "grapemots")
boxes = np.array([sum(e["n_bunches"] for e in entries[("grapemots", v)]) for v in gm], float)
nfr = np.array([len(entries[("grapemots", v)]) for v in gm], float)
mode = ["NoPathPlanning" if v.startswith("NoPath") else "PathPlanning" for v in gm]


def search(require_modes):
    best = None
    for asg in itertools.product(range(3), repeat=len(gm)):
        asg = np.array(asg)
        if any((asg == k).sum() == 0 for k in range(3)):
            continue
        if require_modes and not all({mode[i] for i in np.where(asg == k)[0]} == {"PathPlanning", "NoPathPlanning"} for k in (1, 2)):
            continue
        bs = np.array([boxes[asg == k].sum() for k in range(3)]) / boxes.sum()
        fs = np.array([nfr[asg == k].sum() for k in range(3)]) / nfr.sum()
        key = (float(((bs - TARGET) ** 2).sum()), float(((fs - TARGET) ** 2).sum()), tuple(asg))
        if best is None or key < best[0]:
            best = (key, asg, bs, fs)
    return best


best = search(True); constrained = best is not None
if not constrained:
    best = search(False)
(_, asg, bs, fs) = best
assign = {v: SPL[k] for v, k in zip(gm, asg)}
out_frames = {s: [] for s in SPL + ("btg", "wgisd")}
for (src, v), E in entries.items():
    sp = assign[v] if src == "grapemots" else ("btg" if src == "terras-gauda" else "wgisd")
    for e in E:
        out_frames[sp].append(dict(split=sp, **e))
hashes, counts = {}, {}
for sp, E in out_frames.items():
    if not E:
        continue
    E.sort(key=lambda e: (e["video"], e["rank"]))
    doc = dict(split=sp, n_frames=len(E), n_bunch_boxes=sum(e["n_bunches"] for e in E),
               videos=sorted({e["video"] for e in E}), frames=E)
    p = os.path.join(a.out, f"manifest-{sp}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=0)
    hashes[f"manifest-{sp}.json"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    counts[sp] = dict(frames=len(E), boxes=doc["n_bunch_boxes"], videos=len(doc["videos"]))
# leakage checks
vid_sets = {sp: {e["video"] for e in E} for sp, E in out_frames.items()}
crc_sets = {sp: {e["image_crc"] for e in E} for sp, E in out_frames.items()}
pairs = [(x, y) for x, y in itertools.combinations(out_frames, 2) if out_frames[x] and out_frames[y]]
overl = {f"{x}&{y}": dict(videos=len(vid_sets[x] & vid_sets[y]), image_crcs=len(crc_sets[x] & crc_sets[y])) for x, y in pairs}
st.to_csv(os.path.join(a.out, "strides.csv"), index=False)
splits = dict(policy=__doc__.strip(), iou_max=a.iou_max, target=TARGET.tolist(), family_strides=strides,
              stride_table=stride_rows, grapemots_assignment=assign, mode_constraint_satisfied=constrained,
              box_share=dict(zip(SPL, bs.round(4).tolist())), frame_share=dict(zip(SPL, fs.round(4).tolist())),
              per_video_sampled=dict(zip(gm, [dict(frames=int(n), boxes=int(b), mode=m) for n, b, m in zip(nfr, boxes, mode)])),
              counts=counts, overlaps=overl, manifest_sha256=hashes)
with open(os.path.join(a.out, "splits.json"), "w") as fh:
    json.dump(splits, fh, indent=1)
print(json.dumps(dict(strides=strides, assignment=assign, counts=counts, box_share=splits["box_share"],
                      constrained=constrained, overlaps=overl, sha=hashes), indent=1))
