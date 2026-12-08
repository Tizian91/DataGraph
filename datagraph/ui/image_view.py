"""Zoomable image view, overlay painter and magnifier."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QWidget

from ..core.model import BAR_ROLES, is_categorical


def numpy_to_qimage(img):
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8)
    elif img.shape[2] == 4:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_RGBA8888)
    else:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_RGB888)
    return q.copy()


def qcolor(rgb, alpha=255):
    if rgb is None:
        return QColor(128, 128, 128, alpha)
    return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha)


class OverlayItem(QGraphicsItem):
    """Paints calibration markers, regions, points and bars in screen space so
    that markers keep a constant size regardless of zoom."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setZValue(10)

    def boundingRect(self):
        img = self.win.project.image
        if img is None:
            return QRectF()
        h, w = img.shape[:2]
        return QRectF(-w, -h, 3 * w, 3 * h)

    def paint(self, p, option, widget=None):
        win = self.win
        prj = win.project
        if prj.image is None:
            return
        t = p.worldTransform()
        p.resetTransform()
        p.setRenderHint(QPainter.Antialiasing, True)

        def m(pt):
            return t.map(QPointF(pt[0], pt[1]))

        # --- regions
        mode_col = {"add": QColor(0, 170, 0), "subtract": QColor(220, 0, 0), "intersect": QColor(0, 110, 230)}
        for i, op in enumerate(prj.regions):
            if not op.enabled or not win.show_regions:
                continue
            pen = QPen(mode_col.get(op.mode, Qt.black), 1.5, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            poly = QPolygonF([m(q) for q in op.polygon()])
            p.drawPolygon(poly)
            p.drawText(poly.boundingRect().topLeft() + QPointF(3, 13), f"{i + 1}:{op.mode}")

        # --- rubber band / polygon in progress
        if win.drag_rect is not None:
            a, b = win.drag_rect
            p.setPen(QPen(QColor(255, 140, 0), 1.5, Qt.DashLine))
            p.setBrush(QColor(255, 140, 0, 40))
            p.drawRect(QRectF(m(a), m(b)).normalized())
        if win.poly_points:
            p.setPen(QPen(QColor(255, 140, 0), 1.5))
            pts = [m(q) for q in win.poly_points]
            if win.cursor_pos is not None:
                pts.append(m(win.cursor_pos))
            p.drawPolyline(QPolygonF(pts))
            for q in pts[:-1]:
                p.drawEllipse(q, 3, 3)

        # --- marker templates
        for s in prj.series:
            if s.template and prj.chart_type == "scatter":
                x, y, w, h = s.template
                p.setPen(QPen(qcolor(s.color), 1, Qt.DotLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(m((x, y)), m((x + w, y + h))))

        # --- data points
        bar = is_categorical(prj.chart_type)
        for si, s in enumerate(prj.series):
            sel = si == win.cur_series
            col = qcolor(s.color) if s.color else QColor(255, 0, 255)
            r = 5 if sel else 3.5
            outline = QPen(Qt.white if sel else QColor(0, 0, 0, 160), 1.5 if sel else 1)
            # fixed values are drawn hollow (they keep their value when re-calibrating)
            fixed_pen = QPen(col, 2)
            if not bar:
                fixed = s.fixed_xy is not None
                p.setPen(fixed_pen if fixed else outline)
                p.setBrush(Qt.NoBrush if fixed else col)
                for q in s.points:
                    p.drawEllipse(m(q), r, r)
            else:
                for ci, roles in s.bars.items():
                    fixed = ci in s.fixed_bars
                    pts = {k: m(v) for k, v in roles.items()}
                    if "upper" in pts and "lower" in pts:
                        p.setPen(QPen(col, 2 if sel else 1, Qt.DashLine if fixed else Qt.SolidLine))
                        p.drawLine(pts["upper"], pts["lower"])
                    p.setPen(fixed_pen if fixed else outline)
                    p.setBrush(Qt.NoBrush if fixed else col)
                    if "mean" in pts:
                        p.drawRect(QRectF(pts["mean"].x() - r, pts["mean"].y() - r, 2 * r, 2 * r))
                        if sel or win.show_labels:
                            name = prj.categories[ci] if ci < len(prj.categories) else f"Cat {ci + 1}"
                            if fixed:
                                name += " 🔒"
                            p.setPen(QPen(Qt.black))
                            p.drawText(pts["mean"] + QPointF(r + 3, -r - 2), name)
                            p.setPen(fixed_pen if fixed else outline)
                    for role in ("upper", "lower"):
                        if role in pts:
                            q = pts[role]
                            if prj.chart_type == "bar_h":
                                p.drawRect(QRectF(q.x() - 1.5, q.y() - r - 1, 3, 2 * r + 2))
                            else:
                                p.drawRect(QRectF(q.x() - r - 1, q.y() - 1.5, 2 * r + 2, 3))

        # highlighted point from table selection
        if win.highlight is not None:
            p.setPen(QPen(QColor(255, 200, 0), 2.5))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(m(win.highlight), 9, 9)

        # --- calibration markers
        cal = prj.calibration
        for name, a, col in (("X", cal.x, QColor(220, 0, 0)), ("Y", cal.y, QColor(0, 90, 220))):
            for i, (pt, v) in enumerate(((a.p1, a.v1), (a.p2, a.v2))):
                if pt is None:
                    continue
                q = m(pt)
                p.setPen(QPen(col, 1.5))
                p.drawLine(q + QPointF(-10, 0), q + QPointF(-3, 0))
                p.drawLine(q + QPointF(3, 0), q + QPointF(10, 0))
                p.drawLine(q + QPointF(0, -10), q + QPointF(0, -3))
                p.drawLine(q + QPointF(0, 3), q + QPointF(0, 10))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(q, 3, 3)
                label = f"{name}{i + 1}" + (f" = {v:g}" if v is not None else "")
                rect = QRectF(q.x() + 8, q.y() + 6, 9 * len(label), 16)
                p.fillRect(rect, QColor(255, 255, 255, 200))
                p.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, label)
            if a.p1 is not None and a.p2 is not None:
                p.setPen(QPen(col, 1, Qt.DotLine))
                p.drawLine(m(a.p1), m(a.p2))


class ImageView(QGraphicsView):
    mouse_pressed = Signal(QPointF, object, object)  # scene pos, button, event
    mouse_moved = Signal(QPointF, object)
    mouse_released = Signal(QPointF, object)
    mouse_double = Signal(QPointF, object)

    def __init__(self, win):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor(90, 90, 90))
        self.setDragMode(QGraphicsView.NoDrag)
        self.pixmap_item = QGraphicsPixmapItem()
        self.pixmap_item.setTransformationMode(Qt.FastTransformation)
        self.scene().addItem(self.pixmap_item)
        self.mask_item = QGraphicsPixmapItem()
        self.mask_item.setZValue(5)
        self.scene().addItem(self.mask_item)
        self.overlay = OverlayItem(win)
        self.scene().addItem(self.overlay)
        self._pan = None
        self.space_down = False

    def set_image(self, qimg):
        self.pixmap_item.setPixmap(QPixmap.fromImage(qimg))
        # generous margin around the image so that zooming at the cursor can always
        # scroll the point under the cursor into place, even at the image border
        w, h = qimg.width(), qimg.height()
        self.scene().setSceneRect(QRectF(-2 * w, -2 * h, 5 * w, 5 * h))
        self.fit()

    def set_mask_overlay(self, qimg):
        if qimg is None:
            self.mask_item.setPixmap(QPixmap())
        else:
            self.mask_item.setPixmap(QPixmap.fromImage(qimg))

    def fit(self):
        r = self.pixmap_item.boundingRect()
        if r.width() > 0:
            self.fitInView(r, Qt.KeepAspectRatio)

    def zoom(self, factor, anchor=None):
        """Zoom by factor keeping the scene point under `anchor` (viewport
        position, default: viewport centre) fixed on screen."""
        s = self.transform().m11() * factor
        if not 0.05 < s < 60:
            return
        if anchor is None:
            anchor = QPointF(self.viewport().width() / 2, self.viewport().height() / 2)
        target = self.mapToScene(anchor.toPoint())
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.scale(factor, factor)
        moved = self.mapFromScene(target)
        self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() + moved.x() - anchor.x()))
        self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() + moved.y() - anchor.y()))

    def wheelEvent(self, e):
        dy = e.angleDelta().y()
        if dy == 0:
            return
        # 120 units = one mouse wheel notch -> factor 1.2; smooth for touchpads
        self.zoom(1.2 ** (dy / 120.0), e.position())

    def mousePressEvent(self, e):
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self.space_down):
            self._pan = e.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        self.mouse_pressed.emit(self.mapToScene(e.position().toPoint()), e.button(), e)

    def mouseMoveEvent(self, e):
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - d.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - d.y()))
            return
        self.mouse_moved.emit(self.mapToScene(e.position().toPoint()), e)

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        self.mouse_released.emit(self.mapToScene(e.position().toPoint()), e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.mouse_double.emit(self.mapToScene(e.position().toPoint()), e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.space_down = True
            self.setCursor(Qt.OpenHandCursor)
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.space_down = False
            self.unsetCursor()
            return
        super().keyReleaseEvent(e)

    def view_distance(self, a, b):
        pa = self.mapFromScene(QPointF(*a))
        pb = self.mapFromScene(QPointF(*b))
        return float(np.hypot(pa.x() - pb.x(), pa.y() - pb.y()))


class Magnifier(QWidget):
    """Shows an enlarged view of the image around the cursor with a crosshair."""

    def __init__(self, size=170, zoom=7):
        super().__init__()
        self.setFixedSize(size, size)
        self.zoom = zoom
        self.qimg = None
        self.pos = None

    def set_image(self, qimg):
        self.qimg = qimg
        self.update()

    def set_pos(self, pos):
        self.pos = pos
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(60, 60, 60))
        if self.qimg is None or self.pos is None:
            p.setPen(Qt.white)
            p.drawText(self.rect(), Qt.AlignCenter, "Magnifier")
            return
        half = self.width() / (2 * self.zoom)
        src = QRectF(self.pos.x() - half, self.pos.y() - half, 2 * half, 2 * half)
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(QRectF(self.rect()), self.qimg, src)
        c = self.width() / 2
        p.setPen(QPen(QColor(255, 0, 0, 200), 1))
        p.drawLine(QPointF(c, 0), QPointF(c, c - 4))
        p.drawLine(QPointF(c, c + 4), QPointF(c, self.height()))
        p.drawLine(QPointF(0, c), QPointF(c - 4, c))
        p.drawLine(QPointF(c + 4, c), QPointF(self.width(), c))
        p.setPen(QPen(Qt.black))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
