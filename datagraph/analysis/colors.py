"""Colour utilities: Lab conversion, colour masks and dominant colour search."""
import cv2
import numpy as np


def to_lab(rgb):
    """RGB uint8 array (..., 3) -> float32 CIE Lab (L 0..100, a/b approx -128..127)."""
    arr = np.asarray(rgb, np.uint8)
    shape = arr.shape
    lab = cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(shape).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def color_mask(image_lab, color_rgb, tolerance, region=None):
    """Bool mask of pixels within `tolerance` (Delta E) of the given colour."""
    ref = to_lab(np.array([[color_rgb]], np.uint8))[0, 0]
    d = np.sqrt(((image_lab - ref) ** 2).sum(axis=2))
    m = d <= tolerance
    if region is not None:
        m &= region
    return m


def remove_small(mask, min_area):
    if min_area <= 1:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def dominant_colors(image_rgb, image_lab, region, k=8, include_gray=False, merge_de=15.0,
                    min_fraction=0.01, max_samples=60000):
    """Find the dominant non-background colours inside `region`.

    Returns a list of (rgb tuple, pixel_count) sorted by count.
    """
    lab = image_lab[region]
    rgb = image_rgb[region]
    if lab.size == 0:
        return []
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    chroma = np.hypot(a, b)
    keep = L < 93  # drop white-ish background
    if not include_gray:
        keep &= chroma > 12
    lab, rgb = lab[keep], rgb[keep]
    if len(lab) < k:
        return []
    if len(lab) > max_samples:
        idx = np.random.default_rng(0).choice(len(lab), max_samples, replace=False)
        lab_s, rgb_s = lab[idx], rgb[idx]
    else:
        lab_s, rgb_s = lab, rgb
    n_result = k
    k = min(max(2 * k, 12), len(lab_s))  # cluster finely, merge/filter afterwards
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(lab_s.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    clusters = []
    for i in range(k):
        sel = labels == i
        if sel.sum() == 0:
            continue
        clusters.append([centers[i].copy(), int(sel.sum()), sel])
    # merge similar clusters
    clusters.sort(key=lambda c: -c[1])
    merged = []
    for c in clusters:
        for m in merged:
            if np.linalg.norm(m[0] - c[0]) < merge_de:
                m[2] |= c[2]
                m[1] += c[1]
                break
        else:
            merged.append(c)
    total = len(lab_s)
    # background: median of the image border
    bg = np.median(np.concatenate([image_lab[0], image_lab[-1], image_lab[:, 0], image_lab[:, -1]]), axis=0)
    out = []
    kept = []
    # strongest (most saturated) colours first, so blends are compared with their source
    for center, count, sel in sorted(merged, key=lambda m: -np.hypot(m[0][1], m[0][2])):
        if count / total < min_fraction:
            continue
        # anti-aliasing blend between a stronger colour and the background?
        blend = False
        for s in kept:
            for end in (bg, np.zeros(3)):  # blends with background or with black outlines
                d = s - end
                t = float(np.dot(center - end, d) / max(np.dot(d, d), 1e-9))
                if 0.1 < t < 0.95 and np.linalg.norm(end + t * d - center) < 12:
                    blend = True
        if blend:
            continue
        kept.append(center)
        # representative colour: the pixels closest to the cluster centre (avoids anti-alias blends)
        d = np.linalg.norm(lab_s[sel] - center, axis=1)
        core = rgb_s[sel][d <= np.percentile(d, 30)]
        col = tuple(int(v) for v in np.median(core, axis=0))
        out.append((col, int(count * len(lab) / total)))
    out.sort(key=lambda c: -c[1])
    return out[:n_result]
