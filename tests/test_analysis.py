"""Accuracy tests on synthetic matplotlib charts with known values."""
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagraph.analysis import bars as bar_an
from datagraph.analysis import colors as col_an
from datagraph.analysis import line as line_an
from datagraph.analysis import markers as mark_an
from datagraph.core.calibration import Calibration
from datagraph.core.model import Project, RegionOp, Series, normalize_image
from datagraph.core.regions import build_mask
from datagraph.export import exporter

import cv2


def render(fig):
    """Render figure -> RGB image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    arr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    return normalize_image(arr, bgr=True)


def calib_from_axes(fig, ax, xs, ys, xlog=False, ylog=False):
    """Exact calibration from matplotlib transforms (image y axis points down)."""
    fig.canvas.draw()
    H = fig.canvas.get_width_height()[1]
    cal = Calibration()

    def px(x, y):
        d = ax.transData.transform((x, y))
        return float(d[0]), float(H - d[1])

    y0 = ax.get_ylim()[0]
    x0 = ax.get_xlim()[0]
    cal.x.p1, cal.x.p2, cal.x.v1, cal.x.v2, cal.x.log = px(xs[0], y0), px(xs[1], y0), xs[0], xs[1], xlog
    cal.y.p1, cal.y.p2, cal.y.v1, cal.y.v2, cal.y.log = px(x0, ys[0]), px(x0, ys[1]), ys[0], ys[1], ylog
    return cal


def test_calibration_roundtrip_rotated():
    cal = Calibration()
    # rotated axes by ~3 degrees
    a = np.deg2rad(3)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def P(u, v):
        p = R @ np.array([u, -v]) + np.array([100, 400])
        return float(p[0]), float(p[1])

    cal.x.p1, cal.x.p2, cal.x.v1, cal.x.v2 = P(0, 0), P(300, 0), 0.0, 30.0
    cal.y.p1, cal.y.p2, cal.y.v1, cal.y.v2 = P(0, 0), P(0, 200), 1.0, 1000.0
    cal.y.log = True
    # point at u=150 (x=15), v=100 (y=10^1.5)
    x, y = cal.to_data(*P(150, 100))
    assert abs(x - 15) < 1e-6 and abs(np.log10(y) - 1.5) < 1e-6
    p = cal.to_pixel(15, 10 ** 1.5)
    assert np.allclose(p, P(150, 100))
    q = cal.move_to_value("y", *P(150, 0), 10.0)
    assert abs(np.log10(cal.to_data(*q)[1]) - 1.0) < 1e-6


def test_region_mask_boolean():
    ops = [RegionOp("add", "rect", [[0, 0], [10, 10]]), RegionOp("subtract", "rect", [[5, 5], [10, 10]])]
    m = build_mask(20, 20, ops)
    assert m[2, 2] and not m[7, 7] and not m[15, 15]
    m2 = build_mask(20, 20, [RegionOp("subtract", "rect", [[0, 0], [5, 5]])])
    assert not m2[2, 2] and m2[15, 15]


def test_line_extraction_with_legend_excluded():
    x = np.linspace(0, 10, 200)
    y1 = 3 + np.sin(x)
    y2 = 6 + 0.3 * x
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y1, color="tab:blue", label="A", lw=1.5)
    ax.plot(x, y2, color="tab:red", label="B", lw=1.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    leg = ax.legend(loc="upper left")
    cal = calib_from_axes(fig, ax, (0, 10), (0, 12))
    fig.canvas.draw()
    H = fig.canvas.get_width_height()[1]
    bb = leg.get_window_extent()
    img = render(fig)
    lab = col_an.to_lab(img)
    region = build_mask(img.shape[0], img.shape[1],
                        [RegionOp("subtract", "rect", [[bb.x0 - 2, H - bb.y1 - 2], [bb.x1 + 2, H - bb.y0 + 2]])])
    cols = col_an.dominant_colors(img, lab, region, k=6)
    assert len(cols) >= 2
    for color, fn in (((31, 119, 180), lambda v: 3 + np.sin(v)), ((214, 39, 40), lambda v: 6 + 0.3 * v)):
        m = col_an.remove_small(col_an.color_mask(lab, color, 25, region), 8)
        pts = line_an.resample(line_an.trace_line(m), cal, "dx", 0.5)
        data = np.array([cal.to_data(*p) for p in pts])
        err = np.abs(data[:, 1] - fn(data[:, 0]))
        assert len(pts) >= 18
        assert np.median(err) < 0.05, np.median(err)
        assert data[:, 0].min() >= -0.01  # nothing from the legend


def test_scatter_blobs_and_template():
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(1, 9, 25), rng.uniform(1, 9, 25)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(xs, ys, color="tab:green", marker="s", s=40)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    cal = calib_from_axes(fig, ax, (0, 10), (0, 10))
    img = render(fig)
    lab = col_an.to_lab(img)
    m = col_an.color_mask(lab, (44, 160, 44), 25)
    pts = mark_an.detect_blobs(m, 6, 5000, True)
    data = np.array([cal.to_data(*p) for p in pts])
    # every true point has a detected point nearby
    d = [np.min(np.hypot(data[:, 0] - x, data[:, 1] - y)) for x, y in zip(xs, ys)]
    assert np.mean(np.array(d) < 0.08) > 0.85
    # template from the first isolated marker
    px = cal.to_pixel(xs[0], ys[0])
    tpts = mark_an.match_template(img, [px[0] - 5, px[1] - 5, 10, 10], 0.7)
    assert len(tpts) >= 15


def _bar_chart(horizontal=False, hatched=False, negative=False):
    means = np.array([[4.0, 7.5, 2.5], [5.5, 3.0, 6.0]])  # series x categories
    if negative:
        means[0, 1] = -2.0
    errs = np.array([[0.5, 0.8, 0.3], [0.6, 0.4, 0.7]])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    idx = np.arange(3)
    w = 0.38
    for si in range(2):
        kw = dict(color="tab:orange" if (si == 0 or hatched) else "tab:purple",
                  error_kw=dict(ecolor="black", capsize=3, lw=1.2))
        if hatched and si == 1:
            kw.update(color="white", edgecolor="tab:orange", hatch="///")
        if horizontal:
            ax.barh(idx + (si - 0.5) * w, means[si], w * 0.95, xerr=errs[si], **kw)
        else:
            ax.bar(idx + (si - 0.5) * w, means[si], w * 0.95, yerr=errs[si], **kw)
    if horizontal:
        ax.set_xlim(-3 if negative else 0, 9)
        cal = calib_from_axes(fig, ax, (0, 8), (0, 1))
    else:
        ax.set_ylim(-3 if negative else 0, 9)
        cal = calib_from_axes(fig, ax, (0, 1), (0, 8))
    return render(fig), cal, means, errs


@pytest.mark.parametrize("horizontal", [False, True])
def test_bars_by_colour(horizontal):
    img, cal, means, errs = _bar_chart(horizontal=horizontal, negative=not horizontal)
    lab = col_an.to_lab(img)
    vax = "x" if horizontal else "y"
    a = cal.axis(vax)
    p0 = cal.move_to_value(vax, a.p1[0], a.p1[1], 0.0)
    baseline = p0[0] if horizontal else p0[1]
    err = col_an.color_mask(lab, (0, 0, 0), 35)
    found = []
    for si, color in enumerate([(255, 127, 14), (148, 103, 189)]):
        m = col_an.color_mask(lab, color, 25)
        res = bar_an.detect(m, err, horizontal, baseline, kind="bar")
        assert len(res) == 3, len(res)
        for ci, b in enumerate(res):
            if horizontal:  # categories are listed top->bottom in image = reversed idx
                ci = 2 - ci
            mv = cal.value(vax, *b["mean"])
            assert abs(mv - means[si, ci]) < 0.06, (si, ci, mv)
            up, lo = cal.value(vax, *b["upper"]), cal.value(vax, *b["lower"])
            assert abs(max(up, lo) - (means[si, ci] + errs[si, ci])) < 0.08
            assert abs(min(up, lo) - (means[si, ci] - errs[si, ci])) < 0.08
            found.append(b)


def test_hatched_bars_by_order():
    img, cal, means, errs = _bar_chart(hatched=True)
    lab = col_an.to_lab(img)
    m = bar_an.coloured_mask(lab)
    err = col_an.color_mask(lab, (0, 0, 0), 35)
    res = bar_an.detect(m, err, False, None, kind="bar", fill_hatch=9)
    assert len(res) == 6, len(res)
    groups = bar_an.group_into_categories([b["center"] for b in res], 3)
    assert groups == [0, 0, 1, 1, 2, 2]
    for k, b in enumerate(res):
        si, ci = k % 2, k // 2
        assert abs(cal.value("y", *b["mean"]) - means[si, ci]) < 0.08


def test_category_points_with_errors():
    vals = np.array([2.0, 1.95, 1.93, 1.81])
    errs = np.array([0.03, 0.08, 0.1, 0.035])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.errorbar(np.arange(4), vals, yerr=errs, fmt="D", color="tab:blue", ecolor="gray", ms=9, mec="k")
    ax.set_ylim(1.6, 2.2)
    cal = calib_from_axes(fig, ax, (0, 1), (1.6, 2.2))
    img = render(fig)
    lab = col_an.to_lab(img)
    m = col_an.color_mask(lab, (31, 119, 180), 25)
    err = col_an.color_mask(lab, (128, 128, 128), 30)
    res = bar_an.detect(m, err, False, None, kind="point", min_area=10)
    assert len(res) == 4
    for b, v, e in zip(res, vals, errs):
        assert abs(cal.value("y", *b["mean"]) - v) < 0.006
        assert abs(cal.value("y", *b["upper"]) - (v + e)) < 0.008
        assert abs(cal.value("y", *b["lower"]) - (v - e)) < 0.008


def test_export_and_project_roundtrip(tmp_path):
    p = Project()
    p.image = np.full((50, 60, 3), 255, np.uint8)
    p.chart_type = "bar_v"
    p.calibration.y.p1, p.calibration.y.p2, p.calibration.y.v1, p.calibration.y.v2 = (5, 45), (5, 5), 0.0, 40.0
    p.series = [Series("Ctrl", (255, 0, 0))]
    p.series[0].bars = {0: {"mean": [10, 25], "upper": [10, 20], "lower": [10, 30]}}
    p.categories = ["N0"]
    header, rows = exporter.build_table(p)
    assert header == ["Series", "Quantity", "N0"]
    assert abs(rows[0][2] - 20) < 1e-9 and abs(rows[3][2] - 5) < 1e-9
    txt = exporter.to_text(header, rows, ";", ",")
    assert "20" in txt and "Error +" in txt
    f = tmp_path / "x.dgproj"
    p.save(str(f))
    q = Project.load(str(f))
    assert q.image.shape == (50, 60, 3) and q.series[0].bars[0]["mean"] == [10, 25]


def test_number_format():
    assert exporter.format_number(12.630417, ",", 2, "dec") == "12,63"
    assert exporter.format_number(-0.0001, ".", 2, "dec") == "0.00"
    assert exporter.format_number(0.0823519, ".", 3, "sig") == "0.0824"
    assert exporter.format_number(None, ",", 2, "dec") == ""


def test_long_layouts():
    p = Project()
    p.chart_type = "bar_v"
    p.calibration.y.p1, p.calibration.y.p2, p.calibration.y.v1, p.calibration.y.v2 = (5, 45), (5, 5), 0.0, 40.0
    a, b = Series("A"), Series("B")
    a.bars = {0: {"mean": [10, 25], "upper": [10, 20], "lower": [10, 30]}, 1: {"mean": [20, 35]}}
    b.bars = {1: {"mean": [30, 15]}}
    p.series, p.categories = [a, b], ["N0", "N20"]
    h, rows = exporter.build_table(p, "long")
    assert h[:3] == ["Category", "Series", "Mean"]
    assert [r[:2] for r in rows] == [["N0", "A"], ["N20", "A"], ["N20", "B"]]
    assert abs(rows[0][5] - 5) < 1e-9 and rows[1][3] is None
    h, rows = exporter.build_table(p, "tidy")
    assert h == ["Category", "Series", "Quantity", "Value"] and len(rows) == 5 + 1 + 1
    p.chart_type = "line"
    p.calibration.x.p1, p.calibration.x.p2, p.calibration.x.v1, p.calibration.x.v2 = (5, 45), (45, 45), 0.0, 40.0
    # continuous data, wide: one X column, one column per curve
    a.points = [[15, 25], [25, 15]]
    b.points = [[25, 35], [35, 35]]
    h, rows = exporter.build_table(p, "wide")
    assert h == ["X", "A", "B"]
    assert [[round(v, 6) if v is not None else None for v in r] for r in rows] ==         [[10, 20, None], [20, 30, 10], [30, None, 10]]
    assert exporter.to_text(h, rows, ";", ",", 2, "dec").splitlines()[1] == "10,00;20,00;"
    # hardly shared X values -> X/Y pairs per curve
    a.points = [[5 + k, 25] for k in range(10)]
    b.points = [[5.5 + k, 25] for k in range(10)]
    h, rows = exporter.build_table(p)
    assert h == ["X_A", "Y_A", "X_B", "Y_B"] and len(rows) == 10


def test_xy_curves_with_categories():
    p = Project()
    p.chart_type = "line"
    c = p.calibration
    c.x.p1, c.x.p2, c.x.v1, c.x.v2 = (0, 100), (100, 100), 0.0, 100.0
    c.y.p1, c.y.p2, c.y.v1, c.y.v2 = (0, 100), (0, 0), 0.0, 100.0
    p.categories = ["solid", "dashed"]
    a1, a2, b1 = Series("A"), Series("A"), Series("B")
    a1.category, a2.category = 0, 1
    a1.points, a2.points, b1.points = [[10, 90], [20, 80]], [[10, 70]], [[20, 50]]
    p.series = [b1, a2, a1]
    h, rows = exporter.build_table(p, "wide")
    assert h == ["X", "B", "A (dashed)", "A (solid)"]
    h, rows = exporter.build_table(p, "long")
    assert h == ["Category", "Series", "X", "Y"]
    # ordered by category, curves without category last
    assert [r[:2] for r in rows] == [["solid", "A"], ["solid", "A"], ["dashed", "A"], ["", "B"]]
    assert [round(v, 6) for v in rows[0][2:]] == [10, 10]
