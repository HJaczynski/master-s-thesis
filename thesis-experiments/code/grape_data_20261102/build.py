"""Build the Ultralytics grape dataset from the frozen split manifest (step 4).

Reads every manifest entry directly from its zip in /tmp (holder job on stud-1), checks the
member CRC against the manifest, resizes the frame (long side --long-side, aspect kept,
PIL LANCZOS), writes JPEG (--quality, 4:2:0 subsampling) to images/<split>/<stem>.jpg and the
YOLO label to labels/<split>/<stem>.txt (class 0 = grape; one box per class-1 instance id,
xyxy from the mask extent, normalised cx cy w h with 6 decimals; empty file if no bunch).
WGISD entries take their boxes from the dataset's own normalised txt (class 0).
Writes build-index.json (per output file: sha256, bytes, boxes) and returns counts.
"""
import argparse, hashlib, io, json, os, sys, time, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scan import boxes_from_mask  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
_ZF = {}
A = None


def zf(path):
    z = _ZF.get(path)
    if z is None:
        z = _ZF[path] = zipfile.ZipFile(path)
    return z


def sha(b):
    return hashlib.sha256(b).hexdigest()


def one(e):
    zp = os.path.join(A.zip_root, e["source"], e["zip"])
    z = zf(zp)
    ii = z.getinfo(e["image_member"])
    if f"{ii.CRC:08x}" != e["image_crc"]:
        raise ValueError(f"CRC mismatch {e['image_member']}")
    im = Image.open(io.BytesIO(z.read(ii))).convert("RGB")
    W, H = im.size
    if (W, H) != (e["W"], e["H"]):
        raise ValueError(f"size mismatch {e['image_member']} {(W, H)}")
    lines = []
    if e["source"] == "embrapa-wgisd":
        li = z.getinfo(e["label_member"])
        if f"{li.CRC:08x}" != e["label_crc"]:
            raise ValueError(f"CRC mismatch {e['label_member']}")
        for ln in z.read(li).decode().splitlines():
            p = ln.split()
            if len(p) == 5:
                cx, cy, w, h = map(float, p[1:])
                x0, x1 = max(0.0, cx - w / 2), min(1.0, cx + w / 2)
                y0, y1 = max(0.0, cy - h / 2), min(1.0, cy + h / 2)
                if x1 > x0 and y1 > y0:
                    lines.append(f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
    else:
        mi = z.getinfo(e["mask_member"])
        if f"{mi.CRC:08x}" != e["mask_crc"]:
            raise ValueError(f"CRC mismatch {e['mask_member']}")
        a = np.asarray(Image.open(io.BytesIO(z.read(mi)))).astype(np.int64)
        for v, x0, y0, x1, y1, n in boxes_from_mask(a):
            if v // 1000 != 1:
                continue
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    s = A.long_side / max(W, H)
    if s < 1:
        nw, nh = round(W * s), round(H * s)
        f = int(1 / s) // 2
        if f >= 2:
            im = im.reduce(f)
        im = im.resize((nw, nh), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=A.quality, subsampling=2)
    jb = buf.getvalue(); lb = ("\n".join(lines) + ("\n" if lines else "")).encode()
    ip = os.path.join(A.out, "images", e["split"], e["stem"] + ".jpg")
    lp = os.path.join(A.out, "labels", e["split"], e["stem"] + ".txt")
    with open(ip, "wb") as fh:
        fh.write(jb)
    with open(lp, "wb") as fh:
        fh.write(lb)
    return dict(split=e["split"], stem=e["stem"], image_sha256=sha(jb), image_bytes=len(jb), size=list(im.size),
                label_sha256=sha(lb), boxes=len(lines))


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--zip-root", default="/tmp/hj-grape-20261102/zips")
    ap.add_argument("--long-side", type=int, default=1280); ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only-zip", default=None, help="SOURCE/ZIPNAME: build only this zip's entries into .parts/")
    ap.add_argument("--merge", action="store_true", help="merge <parts-name>/*.json into <index-name>")
    ap.add_argument("--index-name", default="build-index.json"); ap.add_argument("--parts-name", default=".parts")
    A = ap.parse_args(); t0 = time.time()
    entries = []
    for m in A.manifest:
        entries += json.load(open(m))["frames"]
    stems = [(e["split"], e["stem"]) for e in entries]
    assert len(set(stems)) == len(stems), "duplicate output stems"
    parts = os.path.join(A.out, A.parts_name)
    if A.merge:
        recs = []
        for p in sorted(os.listdir(parts)):
            recs += json.load(open(os.path.join(parts, p)))["files"]
        got = {(r["split"], r["stem"]) for r in recs}
        missing = [s_ for s_ in stems if s_ not in got]
        assert not missing and len(recs) == len(stems), f"merge: {len(missing)} entries missing, {len(recs)} records"
        write_index(recs, t0)
        return
    if A.only_zip:
        src, zn = A.only_zip.split("/", 1)
        entries = [e for e in entries if e["source"] == src and e["zip"] == zn]
    for sp in sorted({e["split"] for e in entries}):
        os.makedirs(os.path.join(A.out, "images", sp), exist_ok=True); os.makedirs(os.path.join(A.out, "labels", sp), exist_ok=True)
    entries.sort(key=lambda e: (e["source"], e["zip"], e["image_member"]))
    if A.workers > 1:
        with Pool(A.workers) as pool:
            recs = list(pool.imap(one, entries, chunksize=4))
    else:
        recs = [one(e) for e in entries]
    if A.only_zip:
        os.makedirs(parts, exist_ok=True)
        tmp = os.path.join(parts, A.only_zip.replace("/", "__") + ".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(dict(zip=A.only_zip, files=recs, seconds=round(time.time() - t0, 1)), fh)
        os.replace(tmp, tmp[:-4])
        print(json.dumps(dict(zip=A.only_zip, n=len(recs), boxes=sum(r["boxes"] for r in recs), seconds=round(time.time() - t0, 1))))
        return
    write_index(recs, t0)


def write_index(recs, t0):
    recs.sort(key=lambda r: (r["split"], r["stem"]))
    idx = dict(long_side=A.long_side, quality=A.quality, subsampling="4:2:0", resample="PIL reduce + LANCZOS",
               files=recs, seconds=round(time.time() - t0, 1))
    with open(os.path.join(A.out, A.index_name), "w") as fh:
        json.dump(idx, fh, indent=0)
    cnt = {}
    for r in recs:
        c = cnt.setdefault(r["split"], dict(images=0, boxes=0, empty=0, bytes=0))
        c["images"] += 1; c["boxes"] += r["boxes"]; c["empty"] += r["boxes"] == 0; c["bytes"] += r["image_bytes"]
    print(json.dumps(dict(counts=cnt, seconds=idx["seconds"])))


if __name__ == "__main__":
    main()
