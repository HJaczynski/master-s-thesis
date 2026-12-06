"""Dense-line / dense-frontier gaps for p3-pipeline-cpu-20261029 (standard library only, login-node safe).

A point is (latency_ms, AP_points). For one ISA mode, thread count and latency metric:
  * line(a, b): the straight line through the dense nano point a and the dense s point b of one family;
  * frontier(points): the upper Pareto envelope of every dense point (lower latency and higher AP is better),
    piecewise linear between adjacent Pareto points.
Inside the latency bracket the reference AP is interpolated linearly. Outside it, the nearer endpoint AP is used
(dominance reading: a candidate slower than the dense s must beat the dense s AP; a candidate faster than the nano
must beat the nano AP) and the position is flagged. The linear extrapolation of the two-point line is reported
separately and never used for the verdict.
"""
from __future__ import annotations


def pareto(points):
    """Upper Pareto envelope sorted by latency: keep a point only if no other point is at least as fast and more
    accurate (ties on latency keep the more accurate one)."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    out = []
    for lat, ap, *rest in pts:
        if out and ap <= out[-1][1]:
            continue  # slower (or equal) and not more accurate than an already kept point
        out.append((lat, ap, *rest))
    return out


def reference_ap(envelope, latency):
    """Reference AP of a (Pareto-sorted) envelope at `latency`. Returns (ap, position, extrapolated_ap)."""
    if not envelope:
        raise ValueError('Empty dense envelope')
    if len(envelope) == 1:
        lat, ap = envelope[0][:2]
        pos = 'at' if latency == lat else ('faster-than-all-dense' if latency < lat else 'slower-than-all-dense')
        return ap, pos, ap
    first, last = envelope[0], envelope[-1]
    if latency < first[0]:
        slope = (envelope[1][1] - first[1]) / (envelope[1][0] - first[0])
        return first[1], 'faster-than-all-dense', first[1] + slope * (latency - first[0])
    if latency > last[0]:
        slope = (last[1] - envelope[-2][1]) / (last[0] - envelope[-2][0])
        return last[1], 'slower-than-all-dense', last[1] + slope * (latency - last[0])
    for (l0, a0, *_), (l1, a1, *_) in zip(envelope, envelope[1:]):
        if l0 <= latency <= l1:
            value = a0 if l1 == l0 else a0 + (a1 - a0) * (latency - l0) / (l1 - l0)
            return value, 'bracketed', value
    raise AssertionError('unreachable')


def line_envelope(nano, dense_s):
    """Two-point line (nano, dense s). If the dense s is not slower than the nano the line degenerates to the
    Pareto envelope of the two points (flagged by the caller through `degenerate`)."""
    if dense_s[0] > nano[0]:
        return [nano, dense_s], False
    return pareto([nano, dense_s]), True


def verdict(gap, margin):
    if gap is None:
        return None
    return 'above' if gap > margin else ('below' if gap < -margin else 'on')


def gap_record(candidate, envelope, margin, lat_range=None):
    """candidate = (latency, AP). lat_range = (min, max) round-median latency of the candidate (optional)."""
    ref, pos, extra = reference_ap(envelope, candidate[0])
    gap = candidate[1] - ref
    out = {'reference_AP': ref, 'position': pos, 'gap_points': gap, 'verdict': verdict(gap, margin),
           'gap_vs_linear_extrapolation': candidate[1] - extra}
    if lat_range:
        gaps = [candidate[1] - reference_ap(envelope, x)[0] for x in lat_range]
        out.update(gap_lo=min(gaps), gap_hi=max(gaps))
    return out
