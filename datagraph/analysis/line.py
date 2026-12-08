"""Extraction of continuous line series from a colour mask."""
import math

import numpy as np


def _runs(idx):
    """Split sorted indices into runs of consecutive values -> list of (start, end)."""
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def trace_line(mask):
    """Follow a line in a bool mask column by column.

    For every column the run of mask pixels nearest to the previous position is
    taken (the largest run at the start). Returns pixel points [x, y] (centres).
    """
    cols = np.where(mask.any(axis=0))[0]
    pts = []
    prev = None
    for x in cols:
        runs = _runs(np.where(mask[:, x])[0])
        if prev is None:
            s, e = max(runs, key=lambda r: r[1] - r[0])
        else:
            s, e = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - prev))
        y = (s + e) / 2.0
        pts.append([x + 0.5, y + 0.5])
        prev = y
    return pts


def resample(points, calibration, mode, value):
    """Reduce/resample traced pixel points.

    mode: 'all' | 'every_n' | 'n_points' | 'dx' (fixed step in data x)
    """
    if not points:
        return []
    if mode == "all":
        return points
    if mode == "every_n":
        n = max(1, int(value))
        out = points[::n]
        if out[-1] is not points[-1]:
            out.append(points[-1])
        return out
    if mode == "n_points":
        n = max(2, int(value))
        if n >= len(points):
            return points
        idx = np.round(np.linspace(0, len(points) - 1, n)).astype(int)
        return [points[i] for i in idx]
    if mode == "dx":
        cal = calibration
        if not (cal.x.complete() and cal.y.complete()) or value <= 0:
            return points
        data = [cal.to_data(*p) for p in points]
        xs = np.array([cal.x.t(d[0]) if d[0] is not None else np.nan for d in data])
        ys = np.array([cal.y.t(d[1]) if d[1] is not None else np.nan for d in data])
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        if len(xs) < 2:
            return points
        xmin, xmax = cal.x.inv(xs[0]), cal.x.inv(xs[-1])
        start = math.ceil(xmin / value - 1e-9) * value
        targets = np.arange(start, xmax + value * 1e-9, value)
        out = []
        for xv in targets:
            tx = cal.x.t(xv)
            if not np.isfinite(tx):
                continue
            ty = np.interp(tx, xs, ys)
            p = cal.to_pixel(xv, cal.y.inv(ty))
            if p is not None:
                out.append([p[0], p[1]])
        return out
    return points
