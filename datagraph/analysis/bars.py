"""Detection of bars / categorical points and their error bars.

All work is done for vertical orientation; horizontal charts are transposed
first and the results transposed back.
"""
import cv2
import numpy as np


def coloured_mask(image_lab, region=None, min_chroma=15.0):
    """All clearly coloured (non white/gray/black) pixels."""
    L, a, b = image_lab[..., 0], image_lab[..., 1], image_lab[..., 2]
    m = (np.hypot(a, b) > min_chroma) & (L < 97)
    if region is not None:
        m &= region
    return m


def prepare_bar_mask(mask, fill_hatch=9):
    """Fill hatching and remove thin lines.

    Vertical closing bridges hatch gaps without merging neighbouring bars;
    filling the outer contours closes areas enclosed by a bar outline; the
    final opening removes thin structures such as error bars or text strokes.
    """
    m = mask.astype(np.uint8)
    if fill_hatch and fill_hatch > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((int(fill_hatch), 1), np.uint8))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, contours, -1, 1, thickness=cv2.FILLED)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def background_lab(image_lab):
    """Background colour estimated from the image border."""
    border = np.concatenate([image_lab[0], image_lab[-1], image_lab[:, 0], image_lab[:, -1]])
    return np.median(border, axis=0)


def _run_from(profile, start, step, max_gap):
    """Walk from `start` in direction `step` over True entries (bridging gaps up
    to max_gap, also before the first hit). Returns the farthest True index or None."""
    n = len(profile)
    i, found, miss = start, None, 0
    while 0 <= i < n:
        if profile[i]:
            found, miss = i, 0
        else:
            miss += 1
            if miss > max_gap:
                break
        i += step
    return found


def _extend(centre, idx, step, max_extra=3):
    """Extend a run end over directly adjacent centre hits (error bar caps)."""
    n = len(centre)
    k = 0
    while k < max_extra and 0 <= idx + step < n and centre[idx + step]:
        idx += step
        k += 1
    return idx


class _ErrorLine:
    """Vertical error line near column cx: locates the exact column and line width
    and provides a profile that ignores horizontal structures (grid lines, caps,
    hatching)."""

    def __init__(self, err_mask, cx, half_search, probe_rows, exclude=None):
        H, W = err_mask.shape
        em = err_mask if exclude is None else (err_mask & ~exclude)
        self.em = em
        c0, c1 = max(0, int(cx - half_search)), min(W, int(cx + half_search) + 1)
        rows = [r for r in probe_rows if 0 <= r < H]
        col = int(cx)
        if rows and c1 > c0:
            counts = em[rows, c0:c1].sum(axis=0)
            if counts.max() >= 2:
                best = np.where(counts == counts.max())[0]
                col = c0 + int(round(best.mean()))
        self.col = min(max(col, 0), W - 1)
        # line width from the probe rows
        widths = []
        for r in rows:
            if em[r, self.col]:
                a = b = self.col
                while a - 1 >= 0 and em[r, a - 1]:
                    a -= 1
                while b + 1 < W and em[r, b + 1]:
                    b += 1
                widths.append(b - a + 1)
        lw = int(np.median(widths)) if widths else 1
        hw = max(1, lw // 2)
        side = hw + 3
        x0, x1 = max(0, self.col - hw), min(W, self.col + hw + 1)
        self.centre = em[:, x0:x1].any(axis=1)
        left = em[:, self.col - side] if self.col - side >= 0 else np.zeros(H, bool)
        right = em[:, self.col + side] if self.col + side < W else np.zeros(H, bool)
        self.line = self.centre & ~(left | right)

    def walk(self, start, step, gap):
        end = _run_from(self.line, start, step, gap)
        if end is None:
            return None
        return _extend(self.centre, end, step)


def _outline_offset(image_lab, bg, x0, w, edge_row, step, skip_cols, max_t=4, max_skip=3, de=25.0):
    """Distance from edge_row to the centre of a non-background outline beyond it
    (a small background gap between fill and outline, e.g. with hatching, is allowed).
    Returns 0 if there is no outline."""
    H = image_lab.shape[0]
    offs = []
    for c in range(x0 + int(w * 0.2), x0 + max(int(w * 0.8), int(w * 0.2) + 1)):
        if c in skip_cols:
            continue
        r, skip = edge_row, 0
        while skip < max_skip and 0 <= r < H and np.linalg.norm(image_lab[r, c] - bg) <= de:
            r += step
            skip += 1
        t = 0
        while t < max_t and 0 <= r < H and np.linalg.norm(image_lab[r, c] - bg) > de:
            t += 1
            r += step
        offs.append(skip + t / 2.0 if t > 0 else 0.0)
    return float(np.median(offs)) if offs else 0.0


def detect_vertical(mask, err_mask=None, baseline=None, kind="bar", min_width=3, min_area=6,
                    fill_hatch=9, same_color_errors=False, image_lab=None):
    """Detect bars (kind='bar') or markers (kind='point') in a vertical chart.

    Returns list of dicts: center (category coordinate), mean, upper, lower
    (pixel points, upper/lower may be None) and 'assumed' (mirrored error end).
    baseline: pixel row of value 0 (to recognise negative bars) or None.
    image_lab: optional Lab image, used to include a dark bar outline in the bar end.
    """
    if kind == "bar":
        m = prepare_bar_mask(mask, fill_hatch)
    else:
        m = mask.astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    bg = background_lab(image_lab) if image_lab is not None else None
    out = []
    for i in range(1, n):
        x0, y0, w, h, area = stats[i]
        if area < min_area or w < min_width or h < 2:
            continue
        excl = (labels == i) if (same_color_errors or kind == "point") else None
        if kind == "bar":
            comp = labels[y0:y0 + h, x0:x0 + w] == i
            c0 = int(w * 0.25)
            c1 = max(int(w * 0.75), c0 + 1)
            cols = [c for c in range(c0, c1) if comp[:, c].any()]
            top = y0 + float(np.median([np.argmax(comp[:, c]) for c in cols]))
            bot = y0 + float(np.median([h - 1 - np.argmax(comp[::-1, c]) for c in cols])) + 1
            cx = x0 + w / 2.0
            negative = baseline is not None and (top + bot) / 2 > baseline
            edge = bot if negative else top
            out_step = 1 if negative else -1
            probe = range(int(edge) + 2, int(edge) + 14) if negative else range(int(edge) - 14, int(edge) - 2)
        else:
            cx, cy = float(cents[i][0]) + 0.5, float(cents[i][1]) + 0.5
            top, bot = float(y0), float(y0 + h)
            negative = False
            probe = list(range(int(top) - 12, int(top) - 1)) + list(range(int(bot) + 1, int(bot) + 12))
        el = None
        if err_mask is not None:
            el = _ErrorLine(err_mask, cx, max(2, w * 0.3), probe, excl)
        if kind == "bar":
            end = edge
            if bg is not None:
                skip = set(range(el.col - 3, el.col + 4)) if el is not None else set()
                off = _outline_offset(image_lab, bg, x0, w, int(edge) - 1 if not negative else int(edge),
                                      out_step, skip)
                end = edge + out_step * off
            mean = [cx, end]
        else:
            mean = [cx, cy]
        item = {"center": cx, "mean": mean, "upper": None, "lower": None, "assumed": False}
        if el is not None:
            ecx = el.col + 0.5
            gap = 2
            if kind == "point":
                up = el.walk(int(top) - 1, -1, gap)
                dn = el.walk(int(np.ceil(bot)), 1, gap)
                hi = float(up) if up is not None and top - up >= 2 else None
                lo = float(dn + 1) if dn is not None and dn + 1 - bot >= 2 else None
                if hi is not None and lo is None:
                    lo, item["assumed"] = 2 * mean[1] - hi, True
                elif lo is not None and hi is None:
                    hi, item["assumed"] = 2 * mean[1] - lo, True
                if hi is not None:
                    item["upper"], item["lower"] = [ecx, hi], [ecx, lo]
            else:
                e = int(round(end))
                if not negative:
                    outer = el.walk(e - 1, -1, gap)
                    inner = el.walk(e + 1, 1, gap)
                    o_pos = outer if outer is not None else None
                    i_pos = inner + 1 if inner is not None else None
                else:
                    outer = el.walk(e + 1, 1, gap)
                    inner = el.walk(e - 1, -1, gap)
                    o_pos = outer + 1 if outer is not None else None
                    i_pos = inner if inner is not None else None
                outer_len = abs(o_pos - end) if o_pos is not None else 0
                inner_len = abs(i_pos - end) if i_pos is not None else 0
                if outer_len >= 2:
                    if inner_len < 4:  # inner whisker hidden behind the bar -> mirror
                        i_pos = 2 * end - o_pos
                        item["assumed"] = True
                    item["upper"] = [ecx, float(min(o_pos, i_pos))]
                    item["lower"] = [ecx, float(max(o_pos, i_pos))]
        out.append(item)
    out.sort(key=lambda b: b["center"])
    return out


def detect(mask, err_mask=None, horizontal=False, baseline=None, image_lab=None, **kw):
    if not horizontal:
        return detect_vertical(mask, err_mask, baseline, image_lab=image_lab, **kw)
    # transpose so that bars growing to the right grow "up"
    W = mask.shape[1]
    bm = np.ascontiguousarray(mask.T[::-1, :])
    em = np.ascontiguousarray(err_mask.T[::-1, :]) if err_mask is not None else None
    il = np.ascontiguousarray(image_lab.transpose(1, 0, 2)[::-1, :]) if image_lab is not None else None
    bl = (W - baseline) if baseline is not None else None
    res = detect_vertical(bm, em, bl, image_lab=il, **kw)

    def back(p):
        return None if p is None else [W - p[1], p[0]]

    out = []
    for b in res:
        nb = {"center": b["center"], "assumed": b["assumed"],
              "mean": back(b["mean"]), "upper": back(b["upper"]), "lower": back(b["lower"])}
        if nb["upper"] is not None and nb["upper"][0] < nb["lower"][0]:
            nb["upper"], nb["lower"] = nb["lower"], nb["upper"]
        out.append(nb)
    out.sort(key=lambda b: b["center"])
    return out


def group_into_categories(centers, n_groups):
    """Split 1D centres into n_groups at the largest gaps. Returns group index per centre."""
    order = np.argsort(centers)
    c = np.asarray(centers, float)[order]
    groups = np.zeros(len(c), int)
    if n_groups > 1 and len(c) > 1:
        cut = set(np.argsort(-np.diff(c))[:n_groups - 1].tolist())
        g = 0
        for i in range(1, len(c)):
            if i - 1 in cut:
                g += 1
            groups[i] = g
    out = np.zeros(len(c), int)
    out[order] = groups
    return out.tolist()
