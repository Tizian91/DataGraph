"""Axis calibration: maps image pixel coordinates to data coordinates.

Each axis is defined by two reference pixels with known values. The mapping is
affine (in linear or log10 space), so slightly rotated or skewed images are
handled: x is constant along lines parallel to the y axis and vice versa.
"""
import math

import numpy as np


class AxisCal:
    def __init__(self):
        self.p1 = None  # (px, py) pixel position of first reference point
        self.p2 = None
        self.v1 = None  # data value at p1
        self.v2 = None
        self.log = False

    def complete(self):
        if None in (self.p1, self.p2, self.v1, self.v2):
            return False
        if np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]) < 1e-6:
            return False
        if self.v1 == self.v2:
            return False
        if self.log and (self.v1 <= 0 or self.v2 <= 0):
            return False
        return True

    def t(self, v):
        """Value -> transformed (linear) space."""
        if self.log:
            return math.log10(v) if v > 0 else float("nan")
        return v

    def inv(self, t):
        return 10 ** t if self.log else t

    def to_dict(self):
        return {"p1": self.p1, "p2": self.p2, "v1": self.v1, "v2": self.v2, "log": self.log}

    @classmethod
    def from_dict(cls, d):
        a = cls()
        a.p1 = tuple(d["p1"]) if d.get("p1") is not None else None
        a.p2 = tuple(d["p2"]) if d.get("p2") is not None else None
        a.v1, a.v2, a.log = d.get("v1"), d.get("v2"), bool(d.get("log", False))
        return a


class Calibration:
    def __init__(self):
        self.x = AxisCal()
        self.y = AxisCal()

    def axis(self, name):
        return self.x if name == "x" else self.y

    def _linear(self, a, other):
        """Return (n, k, P1, t1) so that t(p) = k * dot(n, p - P1) + t1."""
        p1, p2 = np.array(a.p1, float), np.array(a.p2, float)
        d = p2 - p1
        if other.complete():
            od = np.array(other.p2, float) - np.array(other.p1, float)
            n = np.array([-od[1], od[0]])  # perpendicular to the other axis
            if abs(np.dot(n, d)) < 1e-6 * np.linalg.norm(n) * np.linalg.norm(d):
                n = d
        else:
            n = d
        k = (a.t(a.v2) - a.t(a.v1)) / np.dot(n, d)
        return n, k, p1, a.t(a.v1)

    def to_data(self, px, py):
        """Pixel -> (x, y); a component is None if its axis is not calibrated."""
        p = np.array([px, py], float)
        out = []
        for a, o in ((self.x, self.y), (self.y, self.x)):
            if not a.complete():
                out.append(None)
                continue
            n, k, p1, t1 = self._linear(a, o)
            out.append(a.inv(k * np.dot(n, p - p1) + t1))
        return tuple(out)

    def value(self, axis_name, px, py):
        return self.to_data(px, py)[0 if axis_name == "x" else 1]

    def to_pixel(self, x, y):
        """(x, y) data -> pixel. Requires both axes calibrated."""
        if not (self.x.complete() and self.y.complete()):
            return None
        nx, kx, px1, tx1 = self._linear(self.x, self.y)
        ny, ky, py1, ty1 = self._linear(self.y, self.x)
        A = np.array([kx * nx, ky * ny])
        b = np.array([self.x.t(x) - tx1 + kx * np.dot(nx, px1),
                      self.y.t(y) - ty1 + ky * np.dot(ny, py1)])
        try:
            p = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None
        return float(p[0]), float(p[1])

    def move_to_value(self, axis_name, px, py, value):
        """Shift pixel (px, py) along the given axis direction so that its
        value on that axis equals `value`. Returns new pixel or None."""
        a = self.axis(axis_name)
        o = self.axis("y" if axis_name == "x" else "x")
        if not a.complete():
            return None
        tv = a.t(value)
        if math.isnan(tv):
            return None
        n, k, p1, t1 = self._linear(a, o)
        d = np.array(a.p2, float) - np.array(a.p1, float)
        d /= np.linalg.norm(d)
        cur = k * np.dot(n, np.array([px, py]) - p1) + t1
        s = (tv - cur) / (k * np.dot(n, d))
        return float(px + s * d[0]), float(py + s * d[1])

    def axis_direction(self, axis_name):
        a = self.axis(axis_name)
        if a.p1 is None or a.p2 is None:
            return None
        d = np.array(a.p2, float) - np.array(a.p1, float)
        nrm = np.linalg.norm(d)
        return d / nrm if nrm > 0 else None

    def to_dict(self):
        return {"x": self.x.to_dict(), "y": self.y.to_dict()}

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.x = AxisCal.from_dict(d.get("x", {}))
        c.y = AxisCal.from_dict(d.get("y", {}))
        return c
