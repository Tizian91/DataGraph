"""Boolean combination of shapes into the analysis mask."""
import cv2
import numpy as np


def build_mask(height, width, ops):
    """Apply region operations in order.

    The start state is empty if the first enabled operation is "add",
    otherwise the whole image. Returns a bool array (h, w).
    """
    ops = [o for o in ops if o.enabled and len(o.points) >= 2]
    if not ops:
        return np.ones((height, width), bool)
    mask = np.zeros((height, width), bool) if ops[0].mode == "add" else np.ones((height, width), bool)
    for op in ops:
        shape = np.zeros((height, width), np.uint8)
        poly = np.round(np.array(op.polygon(), np.float64)).astype(np.int32)
        if len(poly) < 3:
            continue
        cv2.fillPoly(shape, [poly], 1)
        m = shape.astype(bool)
        if op.mode == "add":
            mask |= m
        elif op.mode == "subtract":
            mask &= ~m
        elif op.mode == "intersect":
            mask &= m
    return mask
