"""Paired image-level bootstrap of COCO bbox AP / AP50 / AP-small (final-boot-20261106).

extract(): from an evaluated pycocotools COCOeval (bbox, default params: 10 IoU thresholds .50:.05:.95, 101 recall
points, maxDets 100, area ranges all/small/medium/large) keep, per image and category, the detection scores and
the per-threshold TP / FP flags (pycocotools accumulate rule: tp = matched & ~ignored, fp = ~matched & ~ignored) for
area 'all' and 'small', plus the per-image non-ignored GT counts (npig) for both areas.

ap_metrics(): re-implements COCOeval.accumulate + summarize for a weighted multiset of images (weight = number of
times an image occurs in the resample). Detections of one category are ordered exactly as pycocotools does
(per image in imgIds order, within an image by descending score, then a stable mergesort on -score), and copies of
a resampled image are adjacent in that order. With integer weights the weighted cumulative sums give exactly the
PR curve endpoints of the expanded multiset; the omitted intermediate points inside a run of copies never change
the interpolated (right-max) precision at any recall threshold, so the result equals pycocotools on the expanded
image list (copies ordered next to each other).
"""
from __future__ import annotations

import numpy as np

T = 10
REC = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / .01)) + 1, endpoint=True)  # as pycocotools Params
EPS = np.spacing(1)
AREAS = (0, 1)  # index into params.areaRng: 0 = all, 1 = small


def extract(E):
    """Return a dict of flat numpy arrays (one row per kept detection) from an evaluated COCOeval."""
    p = E.params
    assert list(np.round(p.iouThrs, 2)) == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    assert p.maxDets[-1] == 100 and list(p.areaRngLbl[:2]) == ['all', 'small'] and p.useCats
    I, A, K = len(p.imgIds), len(p.areaRng), len(p.catIds)
    maxDet = p.maxDets[-1]
    npig = np.zeros((2, I, K), np.int32)
    img, cat, score = [], [], []
    tp = {a: [] for a in AREAS}
    fp = {a: [] for a in AREAS}
    for k in range(K):
        for i in range(I):
            es = [E.evalImgs[k * A * I + a * I + i] for a in AREAS]
            if es[0] is None:
                assert es[1] is None
                continue
            s0 = np.asarray(es[0]['dtScores'][0:maxDet], dtype=np.float64)
            s1 = np.asarray(es[1]['dtScores'][0:maxDet], dtype=np.float64)
            assert np.array_equal(s0, s1)
            for a, e in zip(AREAS, es):
                npig[a, i, k] = int(np.count_nonzero(np.asarray(e['gtIgnore']) == 0))
                dtm = np.asarray(e['dtMatches'])[:, 0:maxDet].reshape(T, -1)
                dtig = np.asarray(e['dtIgnore'])[:, 0:maxDet].reshape(T, -1)
                tp[a].append(np.logical_and(dtm, np.logical_not(dtig)))
                fp[a].append(np.logical_and(np.logical_not(dtm), np.logical_not(dtig)))
            n = len(s0)
            img.append(np.full(n, i, np.int32))
            cat.append(np.full(n, k, np.int16))
            score.append(s0)
    out = {'img': np.concatenate(img), 'cat': np.concatenate(cat), 'score': np.concatenate(score),
           'npig': npig, 'imgIds': np.asarray(p.imgIds, np.int64), 'catIds': np.asarray(p.catIds, np.int64)}
    for a in AREAS:
        out[f'tp{a}'] = np.packbits(np.concatenate(tp[a], axis=1), axis=0)  # (2, D) uint8, bit t = threshold t
        out[f'fp{a}'] = np.packbits(np.concatenate(fp[a], axis=1), axis=0)
    return out


def prepare(cache):
    """Per category: detection order (pycocotools), dense float flags (T, D) for both areas."""
    K = len(cache['catIds'])
    flags = {f: np.unpackbits(cache[f], axis=0)[:T].astype(np.float64) for f in ('tp0', 'fp0', 'tp1', 'fp1')}
    per_cat = []
    cat, score = cache['cat'], cache['score']
    for k in range(K):
        idx = np.flatnonzero(cat == k)  # already in (image order, within-image score order)
        order = idx[np.argsort(-score[idx], kind='mergesort')]
        per_cat.append({'img': cache['img'][order],
                        **{f: np.ascontiguousarray(flags[f][:, order]) for f in flags}})
    return {'per_cat': per_cat, 'npig': cache['npig'].astype(np.float64)}


def _cat_precision(tpf, fpf, w_det, npig):
    """Interpolated precision at the 101 recall points for T thresholds -> (T, 101)."""
    D = tpf.shape[1]
    q = np.zeros((T, len(REC)))
    if D == 0:
        return q
    tpc = np.cumsum(tpf * w_det, axis=1)
    fpc = np.cumsum(fpf * w_det, axis=1)
    rc = tpc / npig
    pr = tpc / (fpc + tpc + EPS)
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    for t in range(T):  # row-wise: an offset trick would round away last-ulp recall/recThrs differences
        inds = np.searchsorted(rc[t], REC, side='left')
        n = int(np.searchsorted(inds, D, side='left'))  # inds is non-decreasing; pycocotools stops at the first pi >= D
        q[t, :n] = pr[t, inds[:n]]
    return q


def ap_metrics(prep, w):
    """w: (I,) image weights. Returns AP, AP50, APsmall in points (x100) with COCO rules."""
    res = {}
    for a, names in ((0, ('AP', 'AP50')), (1, ('APsmall',))):
        npig_k = w @ prep['npig'][a]  # (K,)
        aps, ap50 = [], []
        for k, pc in enumerate(prep['per_cat']):
            if npig_k[k] == 0:
                continue  # category without GT in this area: excluded (-1 in pycocotools)
            q = _cat_precision(pc[f'tp{a}'], pc[f'fp{a}'], w[pc['img']], npig_k[k])
            aps.append(q.mean())
            ap50.append(q[0].mean())
        if a == 0:
            res['AP'], res['AP50'] = 100 * float(np.mean(aps)), 100 * float(np.mean(ap50))
        else:
            res['APsmall'] = 100 * float(np.mean(aps))
    return res


def resample_counts(seed, B, n):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    return idx, np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)
