"""Scan the Embrapa WGISD zip in place (CC BY-NC-SA 4.0; evaluation-only in this thesis).

WGISD stores per-image YOLO-style boxes (<cls> <cx> <cy> <w> <h>, normalised) in a .txt
next to each .jpg, and its own train/test lists (train.txt, test.txt). Outputs, like scan.py:
  wgisd.instances.csv.gz, wgisd.frames.csv, wgisd.summary.json
Boxes are converted to source pixels: x0 = (cx - w/2) * W etc., clipped to the image.
"""
import argparse, csv, gzip, io, json, os, re, time, zipfile
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
z = zipfile.ZipFile(a.zip); infos = {i.filename: i for i in z.infolist()}
jpgs = sorted(n for n in infos if n.lower().endswith(".jpg") and "/data/" in n)
lists = {}
for n in infos:
    b = os.path.basename(n)
    if b in ("train.txt", "test.txt", "train_masked.txt", "test_masked.txt"):
        lists[b] = set(x.strip() for x in z.read(n).decode().split() if x.strip())
summ = dict(video="wgisd", source="embrapa-wgisd", zip=os.path.basename(a.zip), n_members=len(infos),
            n_jpg=len(jpgs), lists={k: len(v) for k, v in lists.items()},
            top_dirs=sorted({n.split("/")[0] for n in infos})[:5], licence="CC BY-NC-SA 4.0")
rows_i, rows_f, missing = [], [], []
for r, n in enumerate(jpgs):
    stem = os.path.splitext(os.path.basename(n))[0]
    txt = n[: -4] + ".txt"
    im = Image.open(io.BytesIO(z.read(n))); W, H = im.size
    split = "train" if stem in lists.get("train.txt", ()) else ("test" if stem in lists.get("test.txt", ()) else "")
    boxes = []
    if txt in infos:
        for line in z.read(txt).decode().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:])
            x0 = max(0.0, (cx - w / 2) * W); x1 = min(float(W), (cx + w / 2) * W)
            y0 = max(0.0, (cy - h / 2) * H); y1 = min(float(H), (cy + h / 2) * H)
            boxes.append((c, round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)))
    else:
        missing.append(n)
    for k, (c, x0, y0, x1, y1) in enumerate(boxes):
        rows_i.append(["wgisd", r, stem, c, k, x0, y0, x1, y1, ""])
    rows_f.append(["wgisd", r, n, f"{infos[n].CRC:08x}", infos[n].file_size, txt if txt in infos else "",
                   f"{infos[txt].CRC:08x}" if txt in infos else "", W, H, im.mode, len(boxes), 0, split,
                   int(stem in lists.get("train_masked.txt", ()) or stem in lists.get("test_masked.txt", ()))])
with gzip.open(os.path.join(a.out, "wgisd.instances.csv.gz"), "wt", newline="") as fh:
    w = csv.writer(fh); w.writerow(["video", "rank", "frame_num", "cls", "inst", "x0", "y0", "x1", "y1", "npix"]); w.writerows(rows_i)
with open(os.path.join(a.out, "wgisd.frames.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["video", "rank", "image_member", "image_crc", "image_bytes", "label_member", "label_crc", "W", "H", "mode", "n_cls1", "n_other", "orig_split", "masked"]); w.writerows(rows_f)
summ.update(n_boxes=len(rows_i), n_missing_txt=len(missing), missing_txt=missing[:10],
            classes=sorted({r[3] for r in rows_i}), sizes=sorted({f"{r[7]}x{r[8]}" for r in rows_f}),
            varieties=sorted({re.sub(r"[_\d].*$", "", os.path.basename(r[2])) for r in rows_f}),
            seconds=round(time.time() - t0, 1))
json.dump(summ, open(os.path.join(a.out, "wgisd.summary.json"), "w"), indent=1); print(json.dumps(summ))
