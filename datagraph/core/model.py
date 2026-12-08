"""Project data model (everything except the image is JSON-serialisable)."""
import base64
import json

import cv2
import numpy as np

from .calibration import Calibration

CHART_TYPES = ["line", "scatter", "bar_v", "bar_h", "cat_points"]
CHART_LABELS = {
    "line": "XY line",
    "scatter": "XY scatter",
    "bar_v": "Bar chart (vertical)",
    "bar_h": "Bar chart (horizontal)",
    "cat_points": "Category points ± error",
}
BAR_ROLES = ["mean", "upper", "lower"]

DEFAULT_COLORS = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
]


def is_categorical(chart_type):
    """Charts with one value (+ error bar ends) per category instead of XY points."""
    return chart_type in ("bar_v", "bar_h", "cat_points")


class Series:
    def __init__(self, name, color=None):
        self.name = name
        self.color = tuple(color) if color is not None else None  # RGB used for detection
        self.points = []  # XY charts: list of [px, py]
        self.bars = {}  # bar charts: {category_index: {role: [px, py]}}
        self.template = None  # [x, y, w, h] marker template rectangle
        # XY charts: optional category of this curve (index into project.categories),
        # e.g. line style or panel; a curve is identified by (name, category)
        self.category = None
        # Fixed (frozen) data values that no longer follow the calibration:
        self.fixed_bars = {}  # {category_index: {role: value}}
        self.fixed_xy = None  # XY charts: list of [x, y] for the whole series, or None

    # --- fixing ----------------------------------------------------------
    def fix_bar(self, ci, calibration, axis):
        """Freeze the values of bar `ci`. Returns False if they cannot be computed."""
        roles = self.bars.get(ci)
        if not roles:
            return False
        vals = {r: calibration.value(axis, *p) for r, p in roles.items()}
        if any(v is None for v in vals.values()):
            return False
        self.fixed_bars[ci] = vals
        return True

    def fix_xy(self, calibration):
        if not self.points:
            return False
        vals = [list(calibration.to_data(*p)) for p in self.points]
        if any(v is None for xy in vals for v in xy):
            return False
        self.fixed_xy = vals
        return True

    def has_data(self):
        return bool(self.points or self.bars)

    def to_dict(self):
        return {
            "name": self.name,
            "color": list(self.color) if self.color else None,
            "points": [list(p) for p in self.points],
            "bars": {str(k): {r: list(p) for r, p in v.items()} for k, v in self.bars.items()},
            "template": self.template,
            "category": self.category,
            "fixed_bars": {str(k): dict(v) for k, v in self.fixed_bars.items()},
            "fixed_xy": [list(p) for p in self.fixed_xy] if self.fixed_xy is not None else None,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls(d["name"], d.get("color"))
        s.points = [list(p) for p in d.get("points", [])]
        s.bars = {int(k): {r: list(p) for r, p in v.items()} for k, v in d.get("bars", {}).items()}
        s.template = d.get("template")
        s.category = d.get("category")
        s.fixed_bars = {int(k): dict(v) for k, v in d.get("fixed_bars", {}).items()}
        fx = d.get("fixed_xy")
        s.fixed_xy = [list(p) for p in fx] if fx is not None else None
        return s


class RegionOp:
    """One step of the boolean region definition."""
    MODES = ["add", "subtract", "intersect"]

    def __init__(self, mode, shape, points, enabled=True):
        self.mode = mode  # add | subtract | intersect
        self.shape = shape  # rect | polygon
        self.points = [list(p) for p in points]  # rect: [[x0,y0],[x1,y1]]
        self.enabled = enabled

    def polygon(self):
        if self.shape == "rect":
            (x0, y0), (x1, y1) = self.points
            return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return self.points

    def to_dict(self):
        return {"mode": self.mode, "shape": self.shape, "points": self.points, "enabled": self.enabled}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mode"], d["shape"], d["points"], d.get("enabled", True))


class Project:
    def __init__(self):
        self.image = None  # RGB uint8 array (h, w, 3)
        self.image_name = ""
        self.chart_type = "line"
        self.calibration = Calibration()
        self.series = [Series("Series 1", None)]
        self.categories = []
        self.regions = []
        self.error_color = (0, 0, 0)

    # --- serialisation -------------------------------------------------
    def state_dict(self):
        """Everything except the image (used for undo snapshots)."""
        return {
            "image_name": self.image_name,
            "chart_type": self.chart_type,
            "calibration": self.calibration.to_dict(),
            "series": [s.to_dict() for s in self.series],
            "categories": list(self.categories),
            "regions": [r.to_dict() for r in self.regions],
            "error_color": list(self.error_color),
        }

    def load_state(self, d):
        self.image_name = d.get("image_name", "")
        self.chart_type = d.get("chart_type", "line")
        self.calibration = Calibration.from_dict(d.get("calibration", {}))
        self.series = [Series.from_dict(s) for s in d.get("series", [])]
        self.categories = list(d.get("categories", []))
        self.regions = [RegionOp.from_dict(r) for r in d.get("regions", [])]
        self.error_color = tuple(d.get("error_color", (0, 0, 0)))

    def save(self, path):
        d = self.state_dict()
        d["format"] = "datagraph-project"
        d["version"] = 1
        if self.image is not None:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
            d["image_png"] = base64.b64encode(buf.tobytes()).decode("ascii")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        p = cls()
        p.load_state(d)
        if d.get("image_png"):
            buf = np.frombuffer(base64.b64decode(d["image_png"]), np.uint8)
            p.image = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return p

    # --- helpers -----------------------------------------------------------
    def value_axis(self):
        return "x" if self.chart_type == "bar_h" else "y"

    def category_axis(self):
        return "y" if self.chart_type == "bar_h" else "x"

    def next_series_color(self):
        return DEFAULT_COLORS[len(self.series) % len(DEFAULT_COLORS)]


def load_image(path):
    """Load an image file (unicode-safe) as RGB uint8; alpha is composited on white."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return normalize_image(img, bgr=True)


def normalize_image(img, bgr=True):
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if bgr else img.copy()
