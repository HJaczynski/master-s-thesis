"""Aggregate scan outputs into per-video statistics (step 2 of the grape data track).

Inputs : stats/<source>/<video>.{frames.csv,instances.csv.gz,summary.json}
Outputs: stats/analysis/per_video.csv     one row per video (counts, box sizes, small shares)
         stats/analysis/lags.csv          near-duplicate measures by lag (annotated-frame steps)
         stats/analysis/mapping.csv       mask<->image motion-lag check per video
         stats/analysis/analysis.json     everything above + pooled numbers

Definitions
 - letterbox scale to input S: s = S / max(W, H) (Ultralytics long-side resize).
 - box size = sqrt(w*h) after scaling; "under t px" = size < t.
 - image overlap at lag k: (1-|sum dx|/W)(1-|sum dy|/H) with dx, dy the phase-correlation
   shifts between consecutive annotated frames (scan.py), summed over the k steps.
 - track Jaccard at lag k: |ids(r) & ids(r+k)| / |ids(r) | ids(r+k)| over class-1 instance ids.
 - same-track IoU at lag k: IoU of boxes with the same instance id in frames r and r+k.
 - motion-lag mapping check: per step, median displacement of the centres of same-id boxes
   (boxes touching the border excluded) vs the image phase-correlation dx; correlation and MAE
   for lags -3..3; the correct mask<->image pairing gives the best agreement at lag 0.
"""
import glob, json, os, sys
import numpy as np, pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home2/faculty/hjaczynski/grape-data-20261102/stats"
OUT = os.path.join(ROOT, "analysis"); os.makedirs(OUT, exist_ok=True)
SIZES = (640, 960, 1280); THR = (8, 16, 32); LAGS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64)


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def motion_lag(fr, ins, W, H):
    i = ins[(ins.cls == 1) & (ins.x0 > 0) & (ins.y0 > 0) & (ins.x1 < W) & (ins.y1 < H)].copy()
    i["cx"] = (i.x0 + i.x1) / 2
    a = i.set_index(["rank", "inst"])[["cx"]]
    p = a.copy(); p.index = pd.MultiIndex.from_arrays([p.index.get_level_values(0) + 1, p.index.get_level_values(1)])
    j = a.join(p, rsuffix="_p", how="inner"); j["d"] = j.cx - j.cx_p
    mm = j.groupby(level=0)["d"].median()
    im = fr.set_index("rank")["dx_src"].astype(float)
    out = {}
    for L in range(-3, 4):
        s = im.copy(); s.index = s.index - L
        k = pd.concat([mm, s], axis=1, join="inner").dropna()
        if len(k) > 5 and k.iloc[:, 1].std() > 0:
            out[L] = (len(k), float(np.corrcoef(k.iloc[:, 0], k.iloc[:, 1])[0, 1]), float((k.iloc[:, 0] - k.iloc[:, 1]).abs().mean()))
    return out


def iou(a, b):
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


rows, lagrows, maprows = [], [], []
for src in ("grapemots", "terras-gauda", "embrapa-wgisd"):
    for sp in sorted(glob.glob(os.path.join(ROOT, src, "*.summary.json"))):
        summ = json.load(open(sp)); v = summ["video"]
        fr = pd.read_csv(sp.replace(".summary.json", ".frames.csv"))
        ins = pd.read_csv(sp.replace(".summary.json", ".instances.csv.gz"))
        W = int(fr.W.iloc[0]); H = int(fr.H.iloc[0])
        b = ins[ins.cls == (0 if src == "embrapa-wgisd" else 1)].copy()
        b["w"] = b.x1 - b.x0; b["h"] = b.y1 - b.y0; b["sz"] = np.sqrt(b.w * b.h)
        per = fr.n_cls1.values
        r = dict(source=src, video=v, W=W, H=H, n_images=summ.get("n_images", summ.get("n_jpg")),
                 n_masks=summ.get("n_masks", ""), annotated_frames=len(fr),
                 unpaired_images=summ.get("n_unpaired_images", 0), unpaired_masks=summ.get("n_unpaired_masks", 0),
                 pairing=summ.get("pairing", "jpg+txt"), frame_num_step=str(summ.get("mask_num_steps", "")),
                 boxes=int(len(b)), other_class_instances=int(len(ins) - len(b)),
                 other_classes=json.dumps({k: c for k, c in summ.get("class_instance_counts", {}).items() if k != "1"}),
                 empty_frames=int((per == 0).sum()), bunches_per_frame_mean=float(per.mean()),
                 bunches_per_frame_median=float(np.median(per)), bunches_per_frame_min=int(per.min()), bunches_per_frame_max=int(per.max()),
                 tracks=int(b.inst.nunique()) if src != "embrapa-wgisd" else "",
                 w_med=q(b.w, 50), h_med=q(b.h, 50), w_p10=q(b.w, 10), w_p90=q(b.w, 90), h_p10=q(b.h, 10), h_p90=q(b.h, 90),
                 area_med=q(b.w * b.h, 50), sz_p10=q(b.sz, 10), sz_med=q(b.sz, 50), sz_p90=q(b.sz, 90),
                 tiny_boxes_le2px_src=int(((b.w <= 2) | (b.h <= 2)).sum()),
                 border_boxes=int(((b.x0 <= 0) | (b.y0 <= 0) | (b.x1 >= W) | (b.y1 >= H)).sum()))
        for S in SIZES:
            s = S / max(W, H); r[f"sz_med_at{S}"] = r["sz_med"] * s; r[f"w_med_at{S}"] = r["w_med"] * s; r[f"h_med_at{S}"] = r["h_med"] * s
            for t in THR:
                r[f"share_lt{t}_at{S}"] = float((b.sz * s < t).mean()) if len(b) else float("nan")
        if src != "embrapa-wgisd" and len(fr) > 1:
            dx = fr.dx_src.fillna(0).values.astype(float); dy = fr.dy_src.fillna(0).values.astype(float)
            r.update(step_absdx_mean=float(np.abs(dx[1:]).mean()), step_absdy_mean=float(np.abs(dy[1:]).mean()),
                     step_overlap_median=float(fr.overlap.median()), pc_peak_median=float(fr.pc_peak.median()),
                     mad_raw_median=float(fr.mad_raw.median()), mad_aligned_median=float(fr.mad_aligned.median()),
                     travel_x_total_px=float(np.abs(np.cumsum(dx)).max()), path_x_total_px=float(np.abs(dx).sum()))
            cdx, cdy = np.cumsum(dx), np.cumsum(dy)
            boxes = {rk: g.set_index("inst")[["x0", "y0", "x1", "y1"]] for rk, g in b.groupby("rank")}
            for L in LAGS:
                if L >= len(fr):
                    continue
                ov = (np.clip(1 - np.abs(cdx[L:] - cdx[:-L]) / W, 0, 1) * np.clip(1 - np.abs(cdy[L:] - cdy[:-L]) / H, 0, 1))
                jac, ious = [], []
                for rk in range(len(fr) - L):
                    A, B = boxes.get(rk), boxes.get(rk + L)
                    if A is None or B is None:
                        continue
                    sa, sb = set(A.index), set(B.index)
                    jac.append(len(sa & sb) / max(1, len(sa | sb)))
                    com = sorted(sa & sb)
                    if com:
                        ious.extend(iou(A.loc[com].values.astype(float), B.loc[com].values.astype(float)).tolist())
                lagrows.append(dict(source=src, video=v, lag=L, pairs=len(ov), overlap_median=float(np.median(ov)),
                                    overlap_p90=q(ov, 90), share_overlap_ge_0p9=float((ov >= 0.9).mean()),
                                    track_jaccard_median=q(jac, 50), same_track_iou_median=q(ious, 50),
                                    same_track_iou_mean=float(np.mean(ious)) if ious else float("nan")))
            ml = motion_lag(fr, ins, W, H)
            for L, (n, cc, mae) in ml.items():
                maprows.append(dict(source=src, video=v, lag=L, steps=n, corr=cc, mae_px=mae))
            if ml:
                best = max(ml, key=lambda k: ml[k][1]); r["mapping_best_lag"] = best
                r["mapping_corr_lag0"] = ml.get(0, (0, float("nan"), 0))[1]
                r["mapping_mae_lag0"] = ml.get(0, (0, 0, float("nan")))[2]
            mc = summ.get("mapping_check") or {}
            r["boundary_check_share_argmax0"] = mc.get("share_argmax_at_0", "")
        rows.append(r)

pv = pd.DataFrame(rows); lg = pd.DataFrame(lagrows); mp = pd.DataFrame(maprows)
pv.to_csv(os.path.join(OUT, "per_video.csv"), index=False); lg.to_csv(os.path.join(OUT, "lags.csv"), index=False)
mp.to_csv(os.path.join(OUT, "mapping.csv"), index=False)
pooled = {}
for src, g in pv.groupby("source"):
    pooled[src] = dict(videos=int(len(g)), annotated_frames=int(g.annotated_frames.sum()), boxes=int(g.boxes.sum()),
                       empty_frames=int(g.empty_frames.sum()))
json.dump(dict(per_video=rows, lags=lagrows, mapping=maprows, pooled=pooled), open(os.path.join(OUT, "analysis.json"), "w"), indent=1, default=float)
print(json.dumps(pooled))
print(pv[["video", "annotated_frames", "boxes", "empty_frames", "sz_med", "share_lt16_at640"]].to_string(index=False))
