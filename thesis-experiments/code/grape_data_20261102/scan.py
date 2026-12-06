"""Scan one CVAT MOTS-PNG zip (GrapeMOTS / Bodegas Terras Gauda) in place.

Reads frames and uint16 instance masks directly from the zip (no extraction) and writes
compact outputs:
  <out>/<video>.instances.csv.gz  one row per (frame, instance id): xyxy box from the mask
                                  extent (x1/y1 exclusive pixel edges), pixel count, class
  <out>/<video>.frames.csv        one row per annotated frame: members, CRCs, size, counts,
                                  phase-correlation shift / overlap / MAD to previous frame
  <out>/<video>.summary.json      mapping check, class inventory, counts

Instance value v: class = v // 1000, instance = v % 1000, 0 = background (CVAT MOTS PNG).
Image<->mask mapping: both lists sorted by the trailing frame number and paired by rank
(identical to same-name pairing when the stems match). The pairing is verified on a sample
of frames by an alignment score: mean gradient magnitude of the image on instance-boundary
pixels divided by its mean over the whole image, evaluated for the paired image and for
images at rank offsets -K..+K. The correct pairing should maximise the score at offset 0.
"""
import argparse, csv, gzip, io, json, os, re, sys, time, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
_ZF = {}


def zf_open(path):
    z = _ZF.get(path)
    if z is None:
        z = _ZF[path] = zipfile.ZipFile(path)
    return z


def frame_num(name):
    m = re.search(r"(\d+)\.\w+$", name)
    return int(m.group(1)) if m else -1


def read_mask(zpath, member):
    a = np.asarray(Image.open(io.BytesIO(zf_open(zpath).read(member))))
    if a.ndim == 3:
        raise ValueError(f"mask {member} has {a.shape} channels")
    return a.astype(np.int64)


def read_gray(zpath, member):
    im = Image.open(io.BytesIO(zf_open(zpath).read(member)))
    W, H = im.size
    g = np.asarray(im.convert("L"), dtype=np.float32)
    return g, W, H, im.mode


def boxes_from_mask(a):
    ys, xs = np.nonzero(a)
    if ys.size == 0:
        return []
    v = a[ys, xs]
    o = np.argsort(v, kind="stable")
    v, ys, xs = v[o], ys[o], xs[o]
    u, st, cnt = np.unique(v, return_index=True, return_counts=True)
    x0 = np.minimum.reduceat(xs, st); x1 = np.maximum.reduceat(xs, st) + 1
    y0 = np.minimum.reduceat(ys, st); y1 = np.maximum.reduceat(ys, st) + 1
    return [(int(val), int(a0), int(b0), int(a1), int(b1), int(n))
            for val, a0, b0, a1, b1, n in zip(u, x0, y0, x1, y1, cnt)]


def thumb(g, f):
    H, W = g.shape
    h, w = H // f, W // f
    return g[: h * f, : w * f].reshape(h, f, w, f).mean(axis=(1, 3))


def phase_shift(a, b):
    """Return (dx, dy, peak) with a[y, x] ~= b[y - dy, x - dx]."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    A = np.fft.rfft2((a - a.mean()) * win); B = np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B); R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w if ix > w // 2 else ix
    return int(dx), int(dy), float(r[iy, ix])


def aligned_mad(a, b, dx, dy):
    h, w = a.shape
    if abs(dx) >= w or abs(dy) >= h:
        return float("nan")
    ya, yb = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xa, xb = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    return float(np.abs(a[ya, xa] - b[yb, xb]).mean())


def grad_mag(g):
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, :-1] = np.abs(np.diff(g, axis=1)); gy[:-1, :] = np.abs(np.diff(g, axis=0))
    return gx + gy


def boundary(a):
    b = np.zeros(a.shape, bool)
    dxm = a[:, 1:] != a[:, :-1]; dym = a[1:, :] != a[:-1, :]
    b[:, :-1] |= dxm; b[:, 1:] |= dxm; b[:-1, :] |= dym; b[1:, :] |= dym
    return b  # every label change touches at least one instance pixel


def work_frame(args):
    zpath, rank, img_m, mask_m, f = args
    a = read_mask(zpath, mask_m)
    g, W, H, mode = read_gray(zpath, img_m)
    if a.shape != (H, W):
        raise ValueError(f"mask {mask_m} {a.shape} vs image {img_m} {(H, W)}")
    return rank, W, H, mode, boxes_from_mask(a), thumb(g, f)


def work_check(args):
    zpath, rank, mask_m, cand, K = args  # cand: list of (offset, image member)
    a = read_mask(zpath, mask_m)
    bd = boundary(a)
    if bd.sum() < 50:
        return rank, None
    out = {}
    for off, im in cand:
        g, _, _, _ = read_gray(zpath, im)
        gm = grad_mag(g)
        out[off] = float(gm[bd].mean() / (gm.mean() + 1e-9))
    return rank, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--video", required=True)
    ap.add_argument("--source", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--check-n", type=int, default=40)
    ap.add_argument("--check-k", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    z = zipfile.ZipFile(a.zip)
    infos = {i.filename: i for i in z.infolist()}
    imgs = sorted([n for n in infos if "/images/" in n and n.lower().endswith((".png", ".jpg", ".jpeg"))], key=lambda n: (frame_num(n), n))
    masks = sorted([n for n in infos if "/instances/" in n and n.lower().endswith(".png")], key=lambda n: (frame_num(n), n))
    labels = [z.read(n).decode(errors="replace").strip() for n in infos if n.endswith("labels.txt")]
    other = sorted(n for n in infos if n not in set(imgs) | set(masks) and not n.endswith("/"))
    stem = lambda n: os.path.splitext(os.path.basename(n))[0]
    same_names = sorted(map(stem, imgs)) == sorted(map(stem, masks))
    n_name_match = len(set(map(stem, imgs)) & set(map(stem, masks)))
    summ = dict(video=a.video, source=a.source, zip=os.path.basename(a.zip), n_members=len(infos),
                n_images=len(imgs), n_masks=len(masks), labels_txt=labels, other_members=other[:20],
                n_other_members=len(other), same_stems=same_names, n_stem_matches=n_name_match,
                image_nums=[frame_num(imgs[0]), frame_num(imgs[-1])] if imgs else None,
                mask_nums=[frame_num(masks[0]), frame_num(masks[-1])] if masks else None,
                image_num_steps=np.unique(np.diff([frame_num(n) for n in imgs]), return_counts=True)[0][:5].tolist() if len(imgs) > 1 else None,
                mask_num_steps=np.unique(np.diff([frame_num(n) for n in masks]), return_counts=True)[0][:5].tolist() if len(masks) > 1 else None)
    key = lambda n: stem(n).lower()
    img_idx = {key(n): j for j, n in enumerate(imgs)}
    common = [m for m in masks if key(m) in img_idx]
    if masks and len(common) >= 0.9 * len(masks):
        summ["pairing"] = "stem (case-insensitive)"
        pidx = [(img_idx[key(m)], m) for m in common]
    elif len(imgs) == len(masks) and imgs:
        summ["pairing"] = "rank (sorted frame number)"
        pidx = list(enumerate(masks))
    else:
        summ["error"] = "no stem pairing and image/mask counts differ"
        json.dump(summ, open(os.path.join(a.out, f"{a.video}.summary.json"), "w"), indent=1)
        print(json.dumps(summ)); sys.exit(2)
    paired_imgs = {j for j, _ in pidx}
    summ["unpaired_images"] = [imgs[j] for j in range(len(imgs)) if j not in paired_imgs][:50]
    summ["n_unpaired_images"] = len(imgs) - len(paired_imgs)
    summ["unpaired_masks"] = [m for m in masks if m not in {mm for _, mm in pidx}][:50]
    summ["n_unpaired_masks"] = len(masks) - len(pidx)
    summ["extension_case"] = sorted({os.path.splitext(n)[1] for n in imgs}) + sorted({os.path.splitext(n)[1] for n in masks})
    pairs = [(imgs[j], m) for j, m in pidx]
    summ["pair_examples"] = [[stem(i), stem(m)] for i, m in pairs[:3] + pairs[-2:]]
    # thumbnail factor: long side ~480-512
    probe = Image.open(io.BytesIO(z.read(imgs[0])))
    f = max(1, probe.size[0] // 480)
    jobs = [(a.zip, r, i, m, f) for r, (i, m) in enumerate(pairs)]
    res = [None] * len(pairs)
    class _Serial:
        def imap_unordered(self, fn, it, chunksize=1):
            return map(fn, it)
        def __enter__(self):
            return self
        def __exit__(self, *e):
            return False
    with (Pool(a.workers) if a.workers > 1 else _Serial()) as pool:
        for rank, W, H, mode, boxes, th in pool.imap_unordered(work_frame, jobs, chunksize=2):
            res[rank] = (W, H, mode, boxes, th)
        # mapping check on evenly spaced sample of ranks
        K = a.check_k
        sample = sorted(set(np.linspace(K, len(pairs) - 1 - K, min(a.check_n, max(1, len(pairs) - 2 * K))).astype(int).tolist())) if len(pairs) > 2 * K else []
        cj = [(a.zip, r, pairs[r][1], [(o, imgs[pidx[r][0] + o]) for o in range(-K, K + 1) if 0 <= pidx[r][0] + o < len(imgs)], K) for r in sample]
        checks = [c for c in pool.imap_unordered(work_check, cj) if c[1] is not None]
    # mapping-check summary
    if checks:
        offs = list(range(-a.check_k, a.check_k + 1))
        best = [max(d, key=d.get) for _, d in checks]
        summ["mapping_check"] = dict(n_frames=len(checks), offsets=offs,
                                     mean_score=[float(np.mean([d[o] for _, d in checks if o in d])) for o in offs],
                                     argmax_counts={str(o): best.count(o) for o in offs},
                                     share_argmax_at_0=best.count(0) / len(best))
    # write instances
    classes = {}
    with gzip.open(os.path.join(a.out, f"{a.video}.instances.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "rank", "frame_num", "cls", "inst", "x0", "y0", "x1", "y1", "npix"])
        for r, (W, H, mode, boxes, th) in enumerate(res):
            for v, x0, y0, x1, y1, n in boxes:
                classes[v // 1000] = classes.get(v // 1000, 0) + 1
                w.writerow([a.video, r, frame_num(pairs[r][1]), v // 1000, v % 1000, x0, y0, x1, y1, n])
    with open(os.path.join(a.out, f"{a.video}.frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "rank", "image_member", "image_crc", "image_bytes", "mask_member", "mask_crc",
                    "W", "H", "mode", "n_cls1", "n_other", "dx_src", "dy_src", "pc_peak", "overlap", "mad_raw", "mad_aligned"])
        for r, (W, H, mode, boxes, th) in enumerate(res):
            n1 = sum(1 for b in boxes if b[0] // 1000 == 1); no = len(boxes) - n1
            if r > 0:
                prev = res[r - 1][4]
                dx, dy, pk = phase_shift(th, prev)
                h, wd = th.shape
                ov = max(0.0, 1 - abs(dx) / wd) * max(0.0, 1 - abs(dy) / h)
                mr = float(np.abs(th - prev).mean()); ma = aligned_mad(th, prev, dx, dy)
                row = [dx * f, dy * f, round(pk, 4), round(ov, 4), round(mr, 3), round(ma, 3)]
            else:
                row = ["", "", "", "", "", ""]
            im, mm = pairs[r]
            w.writerow([a.video, r, im, f"{infos[im].CRC:08x}", infos[im].file_size, mm, f"{infos[mm].CRC:08x}", W, H, mode, n1, no] + row)
    summ["class_instance_counts"] = {str(k): v for k, v in sorted(classes.items())}
    summ["image_sizes"] = sorted({f"{r[0]}x{r[1]}" for r in res})
    summ["image_modes"] = sorted({r[2] for r in res})
    summ["thumb_factor"] = f
    summ["seconds"] = round(time.time() - t0, 1)
    json.dump(summ, open(os.path.join(a.out, f"{a.video}.summary.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
