"""Detection of scatter markers by colour blobs or by shape template."""
import cv2
import numpy as np


def detect_blobs(mask, min_area=4, max_area=100000, split_overlaps=True):
    """Centroids of connected components; large blobs are split into several points."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = [i + 1 for i, a in enumerate(areas) if min_area <= a <= max_area]
    if not valid:
        return []
    med = float(np.median([stats[i, cv2.CC_STAT_AREA] for i in valid]))
    pts = []
    for i in valid:
        area = stats[i, cv2.CC_STAT_AREA]
        k = int(round(area / med)) if med > 0 else 1
        if split_overlaps and k >= 2 and area > 1.6 * med:
            ys, xs = np.where(labels == i)
            data = np.column_stack([xs, ys]).astype(np.float32)
            k = min(k, len(data))
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
            _, _, centers = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            pts += [[float(c[0]) + 0.5, float(c[1]) + 0.5] for c in centers]
        else:
            pts.append([float(cents[i][0]) + 0.5, float(cents[i][1]) + 0.5])
    return pts


def match_template(image_rgb, rect, threshold=0.8, region=None):
    """Find all occurrences of the marker inside `rect` = [x, y, w, h]."""
    x, y, w, h = [int(round(v)) for v in rect]
    H, W = image_rgb.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, W - x), min(h, H - y)
    if w < 3 or h < 3:
        return []
    img = image_rgb.astype(np.float32)
    tpl = img[y:y + h, x:x + w].copy()
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0)
    # non-maximum suppression: keep local maxima within a marker-sized window
    kernel = np.ones((max(3, h // 2 * 2 + 1), max(3, w // 2 * 2 + 1)), np.uint8)
    local_max = cv2.dilate(res, kernel)
    peaks = np.where((res >= threshold) & (res >= local_max - 1e-6))
    pts = []
    taken = []
    order = np.argsort(-res[peaks])
    for i in order:
        py, px = peaks[0][i], peaks[1][i]
        cx, cy = px + w / 2.0, py + h / 2.0
        if any(abs(cx - tx) < w * 0.5 and abs(cy - ty) < h * 0.5 for tx, ty in taken):
            continue
        if region is not None:
            ix, iy = min(W - 1, int(cx)), min(H - 1, int(cy))
            if not region[iy, ix]:
                continue
        taken.append((cx, cy))
        pts.append([float(cx), float(cy)])
    return pts
