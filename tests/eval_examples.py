"""Manual check of detection on the example images (prints values)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datagraph.analysis import bars as b, colors as c
from datagraph.core.calibration import Calibration
from datagraph.core.model import load_image

ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


def show(name, cal, ax, res):
    print(name)
    for r in res:
        f = lambda p: "  -  " if p is None else f"{cal.value(ax, *p):6.2f}"
        print("   mean", f(r["mean"]), " upper", f(r["upper"]), " lower", f(r["lower"]),
              "(mirrored)" if r["assumed"] else "")


img = load_image(os.path.join(ex, "Balkendiagramm.png"))
lab = c.to_lab(img)
cal = Calibration()
cal.y.p1, cal.y.p2, cal.y.v1, cal.y.v2 = (91, 323), (91, 16.5), 0, 70
err = c.color_mask(lab, (110, 110, 110), 35)
show("Vertical hatched bars", cal, "y",
     b.detect(b.coloured_mask(lab), err, False, None, image_lab=lab, kind="bar", min_area=15))

img = load_image(os.path.join(ex, "Balkendiagramm_horizontal.png"))
lab = c.to_lab(img)
cal = Calibration()
cal.x.p1, cal.x.p2, cal.x.v1, cal.x.v2 = (79, 527), (691.5, 527), 0, 14
err = c.color_mask(lab, (0, 0, 0), 35)
show("Horizontal bars", cal, "x",
     b.detect(b.coloured_mask(lab), err, True, 79, image_lab=lab, kind="bar", min_area=15))

img = load_image(os.path.join(ex, "Punktdiagramm.png"))
lab = c.to_lab(img)
print("Point chart size", img.shape)
