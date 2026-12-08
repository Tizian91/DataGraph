"""Main application window."""
import os

import numpy as np
from PySide6.QtCore import QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QSpinBox, QSplitter, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QVBoxLayout, QWidget, QScrollArea,
)

from ..analysis import bars as bar_an
from ..analysis import colors as col_an
from ..analysis import line as line_an
from ..analysis import markers as mark_an
from ..core.model import (BAR_ROLES, CHART_LABELS, CHART_TYPES, Project, RegionOp, Series, is_categorical,
                          load_image, normalize_image)
from ..core.regions import build_mask
from ..core.undo import UndoStack
from ..export import exporter
from .image_view import ImageView, Magnifier, numpy_to_qimage, qcolor

APP_NAME = "DataGraph"

HINTS = {
    "select": "Select/Move: drag points or calibration markers. Right-click deletes a point. "
              "Mouse wheel zooms, middle mouse (or Space + drag) pans.",
    "add_point": "Add points: left-click adds a point to the selected series, right-click deletes the nearest point.",
    "calib": "Click the reference position on the axis (use the magnifier for precision).",
    "pick_color": "Pipette: click on the line/marker/bar colour (e.g. in the legend).",
    "region_rect": "Drag a rectangle on the image.",
    "region_poly": "Click polygon corners; double-click or right-click to close the polygon.",
    "template_rect": "Drag a tight rectangle around one marker (e.g. in the legend) to use it as shape template.",
    "bar_click": "Guided bar input: click the requested position. Press S to skip, Esc to stop.",
}


def parse_float(text):
    text = text.strip().replace(",", ".")
    if not text:
        return None
    return float(text)


def swatch_icon(rgb):
    pm = QPixmap(14, 14)
    pm.fill(qcolor(rgb) if rgb is not None else QColor(0, 0, 0, 0))
    return QIcon(pm)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.undo = UndoStack()
        self.settings = QSettings("DataGraph", "DataGraph")  # user options, kept between sessions
        self.project_path = None
        self.img_lab = None
        self.qimg = None
        self.cur_series = 0
        self.tool = "select"
        self.calib_target = None
        self._cal_edit = None  # calibration field currently being typed in (one undo step)
        self.pick_target = "series"
        self.drag_rect = None
        self.poly_points = []
        self.cursor_pos = None
        self.highlight = None
        self.show_regions = True
        self.show_labels = True
        self.dragging = None
        self.drag_state = None
        self.drag_moved = False
        self.table_map = []
        self.bar_cat = 0
        self.bar_series = 0
        self.bar_role = 0
        self.bar_complete = False
        self._updating = False

        self.setWindowTitle(APP_NAME)
        self.resize(1450, 900)
        self.view = ImageView(self)
        self.view.mouse_pressed.connect(self.on_press)
        self.view.mouse_moved.connect(self.on_move)
        self.view.mouse_released.connect(self.on_release)
        self.view.mouse_double.connect(self.on_double)

        self._build_toolbar()
        side = self._build_side()
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 450])
        self.setCentralWidget(split)
        self.status_pos = QLabel("")
        self.statusBar().addPermanentWidget(self.status_pos)
        self._shortcuts()
        self.set_tool("select")
        self.refresh_all()

    # ------------------------------------------------------------------ UI
    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        def act(text, slot, key=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            if tip:
                a.setToolTip(tip)
            tb.addAction(a)
            return a

        act("Open image", self.open_image, "Ctrl+O", "Open PNG/JPG/BMP image (Ctrl+O)")
        act("Paste image", self.paste_image, "Ctrl+V", "Paste image from clipboard (Ctrl+V)")
        tb.addSeparator()
        act("Open project", self.open_project, "Ctrl+Shift+O")
        act("Save project", self.save_project, "Ctrl+S")
        tb.addSeparator()
        act("Undo", self.do_undo, "Ctrl+Z")
        act("Redo", self.do_redo, "Ctrl+Y")
        tb.addSeparator()
        act("Zoom fit", self.view.fit, "Ctrl+0")
        act("Zoom +", lambda: self.view.zoom(1.25), "Ctrl++")
        act("Zoom -", lambda: self.view.zoom(0.8), "Ctrl+-")
        tb.addSeparator()
        tb.addWidget(QLabel(" Chart type: "))
        self.cb_type = QComboBox()
        for t in CHART_TYPES:
            self.cb_type.addItem(CHART_LABELS[t], t)
        self.cb_type.currentIndexChanged.connect(self.on_chart_type)
        tb.addWidget(self.cb_type)
        tb.addSeparator()
        act("Export CSV", lambda: self.export_file("csv"), None, "Export data as CSV")
        act("Export TXT", lambda: self.export_file("txt"), None, "Export data as tab separated text")
        act("Copy data", self.copy_clipboard, "Ctrl+Shift+C", "Copy data table to clipboard (tab separated)")

    def _shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.cancel_tool)
        QShortcut(QKeySequence(Qt.Key_S), self, self.bar_skip)
        QShortcut(QKeySequence(Qt.Key_Delete), self, self.delete_highlight)

    def _build_side(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        self.magnifier = Magnifier()
        top.addWidget(self.magnifier)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("QLabel{background:#fff8d0;border:1px solid #d8c060;padding:4px;}")
        self.hint.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        top.addWidget(self.hint, 1)
        lay.addLayout(top)

        vs = QSplitter(Qt.Vertical)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._scroll(self._tab_axes()), "1 Axes")
        self.tabs.addTab(self._scroll(self._tab_region()), "2 Region")
        self.tabs.addTab(self._scroll(self._tab_series()), "3 Series")
        self.tabs.addTab(self._scroll(self._tab_extract()), "4 Extract")
        self.tabs.addTab(self._scroll(self._tab_options()), "5 Options")
        vs.addWidget(self.tabs)

        tw = QWidget()
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.cb_table = QComboBox()
        self.cb_table.addItems(["Selected series (editable)", "All data (export preview)"])
        self.cb_table.currentIndexChanged.connect(self.refresh_table)
        row.addWidget(QLabel("Table:"))
        row.addWidget(self.cb_table, 1)
        self.lbl_layout_preview = QLabel("Layout:")
        row.addWidget(self.lbl_layout_preview)
        self.cb_layout_preview = self._layout_combo()
        row.addWidget(self.cb_layout_preview, 1)
        tl.addLayout(row)
        self.table = QTableWidget()
        self.table.itemChanged.connect(self.on_table_edit)
        self.table.itemSelectionChanged.connect(self.on_table_select)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        tl.addWidget(self.table)
        vs.addWidget(tw)
        vs.setSizes([520, 300])
        lay.addWidget(vs, 1)
        return w

    def _fix_buttons(self):
        row = QHBoxLayout()
        b = QPushButton("🔒 Fix all current values")
        b.setToolTip("Freeze all values that are entered so far. They keep their value when the axes are "
                     "re-calibrated (e.g. for an inset graph with its own axis).")
        b.clicked.connect(lambda: self.fix_all(True))
        row.addWidget(b)
        b = QPushButton("Release all")
        b.setToolTip("Release all fixed values; they are calculated with the current calibration again.")
        b.clicked.connect(lambda: self.fix_all(False))
        row.addWidget(b)
        return row

    def _scroll(self, widget):
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(widget)
        return sa

    def _tab_axes(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.axes_info = QLabel()
        self.axes_info.setWordWrap(True)
        lay.addWidget(self.axes_info)
        self.cal_widgets = {}
        for ax in ("x", "y"):
            g = QGroupBox(f"{ax.upper()} axis")
            gl = QGridLayout(g)
            for i in (1, 2):
                b = QPushButton(f"Set {ax.upper()}{i}")
                b.clicked.connect(lambda _=False, a=ax, k=i: self.start_calib(a, k))
                e = QLineEdit()
                e.setPlaceholderText("value")
                # values are applied while typing; Enter / leaving the field ends the edit
                e.textEdited.connect(lambda text, a=ax, k=i: self.on_cal_value(a, k))
                e.editingFinished.connect(self.end_cal_edit)
                lbl = QLabel("–")
                lbl.setStyleSheet("color:#666")
                gl.addWidget(b, i - 1, 0)
                gl.addWidget(e, i - 1, 1)
                gl.addWidget(lbl, i - 1, 2)
                self.cal_widgets[(ax, i)] = (b, e, lbl)
            cb = QCheckBox("Logarithmic")
            cb.toggled.connect(lambda v, a=ax: self.on_cal_log(a, v))
            gl.addWidget(cb, 2, 0, 1, 3)
            self.cal_widgets[(ax, "log")] = cb
            lay.addWidget(g)
        self.cal_status = QLabel()
        self.cal_status.setWordWrap(True)
        lay.addWidget(self.cal_status)
        b = QPushButton("Clear calibration")
        b.clicked.connect(self.clear_calibration)
        lay.addWidget(b)
        lay.addStretch()
        return w

    def _tab_region(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel("Area used by the <b>automatic</b> extraction. Operations are applied top to bottom. "
                      "Start state: empty if the first operation is <i>Add</i>, otherwise the whole image.<br>"
                      "Typical: <i>Add</i> the plot area, then <i>Subtract</i> the legend.")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QHBoxLayout()
        row.addWidget(QLabel("Operation:"))
        self.cb_region_mode = QComboBox()
        self.cb_region_mode.addItem("Add  (∪)", "add")
        self.cb_region_mode.addItem("Subtract  (−)", "subtract")
        self.cb_region_mode.addItem("Intersect  (∩)", "intersect")
        self.cb_region_mode.setCurrentIndex(1)
        row.addWidget(self.cb_region_mode, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        b = QPushButton("Draw rectangle")
        b.clicked.connect(lambda: self.set_tool("region_rect"))
        row.addWidget(b)
        b = QPushButton("Draw polygon")
        b.clicked.connect(lambda: self.set_tool("region_poly"))
        row.addWidget(b)
        lay.addLayout(row)
        self.region_list = QListWidget()
        self.region_list.itemChanged.connect(self.on_region_toggle)
        lay.addWidget(self.region_list)
        row = QHBoxLayout()
        for text, slot in (("Up", lambda: self.move_region(-1)), ("Down", lambda: self.move_region(1)),
                           ("Toggle mode", self.toggle_region_mode), ("Delete", self.delete_region),
                           ("Clear", self.clear_regions)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.cb_show_mask = QCheckBox("Dim excluded area")
        self.cb_show_mask.setChecked(True)
        self.cb_show_mask.toggled.connect(self.update_mask_overlay)
        lay.addWidget(self.cb_show_mask)
        self.cb_show_regions = QCheckBox("Show region outlines")
        self.cb_show_regions.setChecked(True)
        self.cb_show_regions.toggled.connect(self.on_show_regions)
        lay.addWidget(self.cb_show_regions)
        lay.addStretch()
        return w

    def _tab_series(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel("Data series (double-click to rename, e.g. with the names from the legend). "
                      "The colour is used by the automatic extraction.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.series_list = QListWidget()
        self.series_list.currentRowChanged.connect(self.on_series_select)
        self.series_list.itemChanged.connect(self.on_series_rename)
        lay.addWidget(self.series_list)
        row = QHBoxLayout()
        for text, slot in (("Add", self.add_series), ("Remove", self.remove_series),
                           ("Up", lambda: self.move_series(-1)), ("Down", lambda: self.move_series(1))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        b = QPushButton("Pick colour (pipette)")
        b.clicked.connect(lambda: self.start_pick("series"))
        row.addWidget(b)
        lay.addLayout(row)
        # XY charts: a curve = series + optional category (e.g. line style or panel)
        self.curve_cat_row = QWidget()
        cr = QHBoxLayout(self.curve_cat_row)
        cr.setContentsMargins(0, 0, 0, 0)
        cr.addWidget(QLabel("Category of selected curve:"))
        self.cb_curve_cat = QComboBox()
        self.cb_curve_cat.setToolTip("Optional: assign the curve to a category, e.g. its line style or the "
                                     "panel it belongs to (seaborn: hue = series, style = category)")
        self.cb_curve_cat.currentIndexChanged.connect(self.on_curve_cat)
        cr.addWidget(self.cb_curve_cat, 1)
        b = QPushButton("Copy to all categories")
        b.setToolTip("Create this curve (same name and colour) for every category that does not have it yet "
                     "– e.g. the same series in several panels")
        b.clicked.connect(self.copy_curve_to_categories)
        cr.addWidget(b)
        lay.addWidget(self.curve_cat_row)
        row = QHBoxLayout()
        b = QPushButton("Clear points of selected series")
        b.clicked.connect(self.clear_series_points)
        row.addWidget(b)
        b = QPushButton("Clear all points")
        b.setToolTip("Delete the data points of all series. Calibration, series, categories "
                     "and regions are kept. Undo with Ctrl+Z.")
        b.clicked.connect(self.clear_all_points)
        row.addWidget(b)
        lay.addLayout(row)
        lay.addLayout(self._fix_buttons())

        g = QGroupBox("Suggest series from colours")
        gl = QHBoxLayout(g)
        gl.addWidget(QLabel("max:"))
        self.sp_k = QSpinBox()
        self.sp_k.setRange(1, 15)
        self.sp_k.setValue(6)
        gl.addWidget(self.sp_k)
        self.cb_gray = QCheckBox("incl. black/gray")
        gl.addWidget(self.cb_gray)
        b = QPushButton("Suggest")
        b.clicked.connect(self.suggest_colors)
        gl.addWidget(b)
        lay.addWidget(g)

        self.cat_group = QGroupBox("Categories (one column per tick)")
        cl = QVBoxLayout(self.cat_group)
        self.cat_list = QListWidget()
        self.cat_list.itemChanged.connect(self.on_cat_rename)
        self.cat_list.currentRowChanged.connect(self.on_cat_select)
        cl.addWidget(self.cat_list)
        row = QHBoxLayout()
        for text, slot in (("Add", self.add_category), ("Remove", self.remove_category),
                           ("Up", lambda: self.move_category(-1)), ("Down", lambda: self.move_category(1))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        cl.addLayout(row)
        self.err_row = QWidget()
        row = QHBoxLayout(self.err_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Error bar colour:"))
        self.err_swatch = QLabel()
        self.err_swatch.setFixedSize(20, 20)
        row.addWidget(self.err_swatch)
        b = QPushButton("Pick")
        b.clicked.connect(lambda: self.start_pick("error"))
        row.addWidget(b)
        row.addStretch()
        cl.addWidget(self.err_row)
        lay.addWidget(self.cat_group)
        lay.addStretch()
        return w

    def _tab_extract(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Manual")
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons = {}
        for name, text in (("select", "Select / Move"), ("add_point", "Add points"), ("bar_click", "Click bars")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, n=name: self.set_tool(n))
            self.tool_group.addButton(b)
            self.tool_buttons[name] = b
            row.addWidget(b)
        gl.addLayout(row)
        self.bar_manual = QWidget()
        bl = QFormLayout(self.bar_manual)
        bl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.cb_bar_cat = QComboBox()
        self.cb_bar_cat.currentIndexChanged.connect(self.on_bar_cat_combo)
        row.addWidget(self.cb_bar_cat, 1)
        b = QPushButton("+")
        b.setFixedWidth(28)
        b.setToolTip("Add a new category and select it")
        b.clicked.connect(self.bar_add_category)
        row.addWidget(b)
        bl.addRow("Category:", row)
        self.cb_bar_series = QComboBox()
        self.cb_bar_series.currentIndexChanged.connect(self.on_bar_series_combo)
        bl.addRow("Series:", self.cb_bar_series)
        row = QHBoxLayout()
        self.role_group = QButtonGroup(self)
        self.role_group.setExclusive(True)
        self.role_buttons = []
        for i, text in enumerate(("Mean", "Upper error", "Lower error")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=i: self.on_role_button(k))
            self.role_group.addButton(b)
            self.role_buttons.append(b)
            row.addWidget(b)
        bl.addRow("Set:", row)
        self.cb_expect_err = QCheckBox("Bars have error bars (ask for upper and lower end)")
        self.cb_expect_err.setChecked(True)
        self.cb_expect_err.toggled.connect(lambda _: self.bar_select())
        bl.addRow(self.cb_expect_err)
        self.lbl_bar_values = QLabel()
        self.lbl_bar_values.setStyleSheet("color:#444")
        bl.addRow(self.lbl_bar_values)
        self.lbl_bar_next = QLabel()
        self.lbl_bar_next.setWordWrap(True)
        self.lbl_bar_next.setStyleSheet("font-weight:bold;color:#a05000")
        bl.addRow(self.lbl_bar_next)
        row = QHBoxLayout()
        b = QPushButton("Skip (S)")
        b.setToolTip("Skip the requested point (e.g. no lower error end visible)")
        b.clicked.connect(self.bar_skip)
        row.addWidget(b)
        b = QPushButton("Delete this bar")
        b.setToolTip("Delete mean and error ends of the selected category/series")
        b.clicked.connect(self.bar_delete)
        row.addWidget(b)
        bl.addRow(row)
        self.cb_bar_fix = QCheckBox("Fix values of this bar (keep them when re-calibrating)")
        self.cb_bar_fix.clicked.connect(self.on_bar_fix)
        bl.addRow(self.cb_bar_fix)
        self.cb_auto_next = QCheckBox("Jump to the next bar automatically when a bar is complete")
        self.cb_auto_next.setChecked(False)
        bl.addRow(self.cb_auto_next)
        self.cb_bar_order = QComboBox()
        self.cb_bar_order.addItem("Left to right (all series of a category, then next category)", "cat")
        self.cb_bar_order.addItem("Series by series (all categories of a series, then next series)", "series")
        self.cb_bar_order.setEnabled(False)
        self.cb_auto_next.toggled.connect(self.cb_bar_order.setEnabled)
        bl.addRow("Order:", self.cb_bar_order)
        gl.addWidget(self.bar_manual)
        b = QPushButton("Clear all points (keep calibration)")
        b.setToolTip("Delete the data points of all series (fixed values are kept). Calibration, series, "
                     "categories and regions are kept. Undo with Ctrl+Z.")
        b.clicked.connect(self.clear_all_points)
        gl.addWidget(b)
        gl.addLayout(self._fix_buttons())
        lay.addWidget(g)

        g = QGroupBox("Automatic")
        gl = QVBoxLayout(g)
        form = QFormLayout()
        self.sp_tol = QDoubleSpinBox()
        self.sp_tol.setRange(1, 100)
        self.sp_tol.setValue(25)
        self.sp_tol.setToolTip("Colour distance (Delta E). Larger = more tolerant (anti-aliasing).")
        self.sp_tol.valueChanged.connect(self.update_mask_overlay)
        form.addRow("Colour tolerance:", self.sp_tol)
        self.cb_preview = QCheckBox("Preview colour match of selected series (magenta)")
        self.cb_preview.toggled.connect(self.update_mask_overlay)
        form.addRow(self.cb_preview)
        gl.addLayout(form)

        self.auto_stack = QStackedWidget()
        # line page
        p = QWidget()
        f = QFormLayout(p)
        f.setContentsMargins(0, 0, 0, 0)
        self.cb_sampling = QComboBox()
        self.cb_sampling.addItem("Every N pixel columns", "every_n")
        self.cb_sampling.addItem("N points in total", "n_points")
        self.cb_sampling.addItem("Fixed X step (data units)", "dx")
        self.cb_sampling.addItem("All pixel columns", "all")
        f.addRow("Sampling:", self.cb_sampling)
        self.ed_sampling = QLineEdit("5")
        f.addRow("N / step:", self.ed_sampling)
        self.sp_min_comp = QSpinBox()
        self.sp_min_comp.setRange(1, 1000)
        self.sp_min_comp.setValue(8)
        self.sp_min_comp.setToolTip("Ignore matching specks smaller than this (pixels)")
        f.addRow("Min. fragment size:", self.sp_min_comp)
        self.auto_stack.addWidget(p)
        # scatter page
        p = QWidget()
        f = QFormLayout(p)
        f.setContentsMargins(0, 0, 0, 0)
        self.cb_scatter_method = QComboBox()
        self.cb_scatter_method.addItem("Colour blobs", "blob")
        self.cb_scatter_method.addItem("Shape template (marker)", "template")
        f.addRow("Method:", self.cb_scatter_method)
        self.sp_min_area = QSpinBox()
        self.sp_min_area.setRange(1, 100000)
        self.sp_min_area.setValue(6)
        f.addRow("Min. blob area:", self.sp_min_area)
        self.sp_max_area = QSpinBox()
        self.sp_max_area.setRange(1, 10000000)
        self.sp_max_area.setValue(5000)
        f.addRow("Max. blob area:", self.sp_max_area)
        self.cb_split = QCheckBox("Split overlapping markers")
        self.cb_split.setChecked(True)
        f.addRow(self.cb_split)
        b = QPushButton("Draw template around a marker")
        b.clicked.connect(lambda: self.set_tool("template_rect"))
        f.addRow(b)
        self.sp_thr = QDoubleSpinBox()
        self.sp_thr.setRange(0.3, 0.99)
        self.sp_thr.setSingleStep(0.02)
        self.sp_thr.setValue(0.75)
        f.addRow("Template match threshold:", self.sp_thr)
        self.auto_stack.addWidget(p)
        # bar / category point page
        p = QWidget()
        f = QFormLayout(p)
        f.setContentsMargins(0, 0, 0, 0)
        self.cb_bar_source = QComboBox()
        self.cb_bar_source.addItem("Series colour", "color")
        self.cb_bar_source.addItem("All coloured objects – series by order in category", "order")
        self.cb_bar_source.setToolTip(
            "'Series colour': every series has its own colour.\n"
            "'All coloured objects': all coloured bars/markers are detected and assigned to the series\n"
            "by their position inside each category group (1st -> series 1, ...). Use this when\n"
            "the series differ by hatching instead of colour.")
        f.addRow("Detect by:", self.cb_bar_source)
        self.sp_hatch = QSpinBox()
        self.sp_hatch.setRange(0, 50)
        self.sp_hatch.setValue(9)
        self.sp_hatch.setToolTip("Closes gaps of hatched bars up to this size (pixels). 0 = off.")
        f.addRow("Fill hatching (px):", self.sp_hatch)
        self.cb_detect_err = QCheckBox("Detect error bars (pick their colour in tab 3)")
        self.cb_detect_err.setChecked(True)
        f.addRow(self.cb_detect_err)
        self.sp_err_tol = QDoubleSpinBox()
        self.sp_err_tol.setRange(1, 100)
        self.sp_err_tol.setValue(35)
        f.addRow("Error colour tolerance:", self.sp_err_tol)
        self.sp_min_bar = QSpinBox()
        self.sp_min_bar.setRange(1, 500)
        self.sp_min_bar.setValue(4)
        f.addRow("Min. width (px):", self.sp_min_bar)
        self.sp_min_obj = QSpinBox()
        self.sp_min_obj.setRange(1, 100000)
        self.sp_min_obj.setValue(15)
        f.addRow("Min. area (px²):", self.sp_min_obj)
        self.auto_stack.addWidget(p)
        gl.addWidget(self.auto_stack)

        row = QHBoxLayout()
        b = QPushButton("Extract selected series")
        b.clicked.connect(lambda: self.auto_extract(False))
        row.addWidget(b)
        b = QPushButton("Extract all series")
        b.clicked.connect(lambda: self.auto_extract(True))
        row.addWidget(b)
        gl.addLayout(row)
        note = QLabel("Results replace the points of the series and can then be corrected manually.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#666")
        gl.addWidget(note)
        lay.addWidget(g)
        lay.addStretch()
        return w

    def _tab_options(self):
        """Number format and export options (remembered between sessions)."""
        st = self.settings
        w = QWidget()
        lay = QVBoxLayout(w)

        g = QGroupBox("Number format (table, export and clipboard)")
        f = QFormLayout(g)
        self.cb_num_mode = QComboBox()
        self.cb_num_mode.addItem("Decimal places (digits after the decimal separator)", "dec")
        self.cb_num_mode.addItem("Significant digits", "sig")
        self.cb_num_mode.setCurrentIndex(max(0, self.cb_num_mode.findData(st.value("num_mode", "dec"))))
        f.addRow("Round to:", self.cb_num_mode)
        self.sp_digits = QSpinBox()
        self.sp_digits.setRange(0, 15)
        self.sp_digits.setValue(int(st.value("num_digits", 3)))
        f.addRow("Number of digits:", self.sp_digits)
        self.lbl_num_example = QLabel()
        self.lbl_num_example.setStyleSheet("color:#444")
        f.addRow("Example:", self.lbl_num_example)
        note = QLabel("Tip: the reading accuracy is limited by the image resolution (about one pixel). "
                      "Choose the digits so that the last digit is still meaningful.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#666")
        f.addRow(note)
        lay.addWidget(g)

        g = QGroupBox("Export")
        f = QFormLayout(g)
        self.cb_delim = QComboBox()
        self.cb_delim.addItem("Semicolon ( ; )", ";")
        self.cb_delim.addItem("Comma ( , )", ",")
        self.cb_delim.addItem("Tab", "\t")
        self.cb_delim.setCurrentIndex(max(0, self.cb_delim.findData(st.value("delimiter", ";"))))
        f.addRow("CSV delimiter:", self.cb_delim)
        self.cb_decimal = QComboBox()
        self.cb_decimal.addItem("Comma ( 1,5 )", ",")
        self.cb_decimal.addItem("Point ( 1.5 )", ".")
        self.cb_decimal.setCurrentIndex(max(0, self.cb_decimal.findData(st.value("decimal", ","))))
        f.addRow("Decimal separator:", self.cb_decimal)
        self.cb_layout = self._layout_combo()
        f.addRow("Table layout:", self.cb_layout)
        self.lbl_layout_info = QLabel()
        self.lbl_layout_info.setWordWrap(True)
        self.lbl_layout_info.setStyleSheet("color:#444")
        f.addRow(self.lbl_layout_info)
        info = QLabel("TXT export and clipboard always use Tab as delimiter.<br>"
                      "XY charts: columns X_name / Y_name per series.<br>"
                      "Bar charts: one column per category; rows Mean, error ends and ± errors per series.")
        info.setWordWrap(True)
        f.addRow(info)
        row = QHBoxLayout()
        for text, slot in (("Export CSV", lambda: self.export_file("csv")),
                           ("Export TXT", lambda: self.export_file("txt")),
                           ("Copy to clipboard", self.copy_clipboard)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        f.addRow(row)
        lay.addWidget(g)
        lay.addStretch()

        for wdg in (self.cb_num_mode, self.cb_delim, self.cb_decimal):
            wdg.currentIndexChanged.connect(self.on_options_changed)
        self.sp_digits.valueChanged.connect(self.on_options_changed)
        self.update_num_example()
        self.update_layout_info()
        return w

    def _layout_combo(self):
        """Table layout selector; the copies in the options tab and above the
        preview table are kept in sync."""
        cb = QComboBox()
        for key, text in exporter.LAYOUTS.items():
            cb.addItem(text, key)
        cb.setCurrentIndex(max(0, cb.findData(self.settings.value("layout", "wide"))))
        cb.setToolTip("Layout of the exported table and of the export preview")
        cb.currentIndexChanged.connect(lambda _, c=cb: self.set_layout(c.currentData()))
        return cb

    def layout(self):
        return self.cb_layout.currentData()

    def set_layout(self, key):
        self.settings.setValue("layout", key)
        for cb in (self.cb_layout, getattr(self, "cb_layout_preview", None)):
            if cb is not None and cb.currentData() != key:
                cb.blockSignals(True)
                cb.setCurrentIndex(cb.findData(key))
                cb.blockSignals(False)
        self.update_layout_info()
        if hasattr(self, "table"):
            self.refresh_table()

    def update_layout_info(self):
        cat = is_categorical(self.project.chart_type)
        if not cat:
            if self.layout() == "wide":
                self.lbl_layout_info.setText(
                    "Continuous data: <b>X | curve 1 | curve 2 | …</b> – one column per curve, named "
                    "'Series (Category)' (empty where a curve has no value at that X). For a common X column "
                    "use the sampling <i>Fixed X step</i>. If the curves share hardly any X values, "
                    "X/Y column pairs are used.")
            else:
                self.lbl_layout_info.setText(
                    "Continuous data: <b>Category | Series | X | Y</b> – one row per point.<br>seaborn: "
                    "<code>sns.lineplot(data=df, x='X', y='Y', hue='Series', style='Category')</code>")
            return
        info = {
            "wide": "Series | Quantity | N0 | N20 | …",
            "long": "Category | Series | Mean | Upper | Lower | Error_plus | Error_minus",
            "tidy": "Category | Series | Quantity | Value",
        }[self.layout()]
        tip = ""
        if self.layout() != "wide":
            tip = ("<br>pandas: <code>pd.read_csv(file, sep=';', decimal=',')</code> "
                   "(adjust to the delimiter/decimal chosen above)")
        self.lbl_layout_info.setText(f"Columns: <b>{info}</b>{tip}")

    def fmt(self, v):
        """Format a number with the chosen number format (for display)."""
        return exporter.format_number(v, self.cb_decimal.currentData(), self.sp_digits.value(),
                                      self.cb_num_mode.currentData())

    def update_num_example(self):
        self.lbl_num_example.setText(f"12.630417 → {self.fmt(12.630417)},   0.0823519 → {self.fmt(0.0823519)}")

    def on_options_changed(self, *_):
        st = self.settings
        st.setValue("num_mode", self.cb_num_mode.currentData())
        st.setValue("num_digits", self.sp_digits.value())
        st.setValue("delimiter", self.cb_delim.currentData())
        st.setValue("decimal", self.cb_decimal.currentData())
        self.update_num_example()
        self.refresh_table()
        if is_categorical(self.project.chart_type):
            self.update_bar_label()

    # ------------------------------------------------------------ helpers
    def push_undo(self):
        self.undo.push(self.project.state_dict())

    def series(self):
        if not self.project.series:
            return None
        self.cur_series = max(0, min(self.cur_series, len(self.project.series) - 1))
        return self.project.series[self.cur_series]

    def region_mask(self):
        h, w = self.project.image.shape[:2]
        return build_mask(h, w, self.project.regions)

    def need_image(self):
        if self.project.image is None:
            QMessageBox.information(self, APP_NAME, "Please open an image first.")
            return False
        return True

    def set_hint(self, text):
        self.hint.setText(text)

    def set_tool(self, name):
        if name == "bar_click" and not is_categorical(self.project.chart_type):
            name = "select"
        if name == "add_point" and is_categorical(self.project.chart_type):
            name = "bar_click"
        self.tool = name
        self.drag_rect = None
        self.poly_points = []
        for n, b in self.tool_buttons.items():
            b.setChecked(n == name)
        if name in ("select", "add_point"):
            self.view.setCursor(Qt.ArrowCursor)
        else:
            self.view.setCursor(Qt.CrossCursor)
        hint = HINTS.get(name, "")
        if name == "calib" and self.calib_target:
            ax, i = self.calib_target
            hint = f"Click the position of {ax.upper()}{i} on the {ax.upper()} axis " \
                   f"(a tick with a known value). Then type its value."
        if name == "bar_click":
            self.sync_bar_series()
            self.update_bar_label()
            hint += "<br><b>" + self.lbl_bar_next.text() + "</b>"
        self.set_hint(hint)
        self.refresh_overlay()

    def cancel_tool(self):
        self.set_tool("select")

    def refresh_overlay(self):
        self.view.overlay.update()
        self.view.viewport().update()

    def refresh_all(self):
        self._updating = True
        prj = self.project
        self.cb_type.setCurrentIndex(CHART_TYPES.index(prj.chart_type))
        bar = is_categorical(prj.chart_type)
        self.auto_stack.setCurrentIndex({"line": 0, "scatter": 1}.get(prj.chart_type, 2))
        self.cat_group.setTitle("Categories (one column per tick)" if bar else
                                "Categories (optional – e.g. line style or panel of the curves)")
        self.err_row.setVisible(bar)
        self.curve_cat_row.setVisible(not bar)
        self.bar_manual.setVisible(bar)
        self.tool_buttons["add_point"].setVisible(not bar)
        self.tool_buttons["bar_click"].setVisible(bar)
        # calibration
        for ax in ("x", "y"):
            a = prj.calibration.axis(ax)
            for i in (1, 2):
                b, e, lbl = self.cal_widgets[(ax, i)]
                v = a.v1 if i == 1 else a.v2
                p = a.p1 if i == 1 else a.p2
                e.setText("" if v is None else f"{v:g}")
                lbl.setText("–" if p is None else f"({p[0]:.1f}, {p[1]:.1f})")
            self.cal_widgets[(ax, "log")].setChecked(a.log)
        self.update_cal_status()
        if bar:
            va = prj.value_axis().upper()
            self.axes_info.setText(f"Categorical chart: only the value axis (<b>{va}</b>) has to be calibrated. "
                                   "Click two ticks with known values and type the values.")
        else:
            self.axes_info.setText("Click two known ticks per axis (as far apart as possible) "
                                   "and type their values. Slight rotation of the image is compensated.")
        # series
        self.series_list.clear()
        for s in prj.series:
            it = QListWidgetItem(swatch_icon(s.color), self.series_text(s))
            it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if self.series_fixed_state(s) else Qt.Unchecked)
            it.setToolTip("Checkbox = fix all values of this series (they no longer follow re-calibration)")
            self.series_list.addItem(it)
        if prj.series:
            self.series_list.setCurrentRow(max(0, min(self.cur_series, len(prj.series) - 1)))
        self.fill_cat_list()
        self.refresh_curve_cat()
        self.refresh_bar_combo()
        self.err_swatch.setStyleSheet("background:rgb(%d,%d,%d);border:1px solid #444" % tuple(prj.error_color))
        # regions
        self.region_list.clear()
        for i, op in enumerate(prj.regions):
            it = QListWidgetItem(f"{i + 1}. {op.mode} {op.shape}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if op.enabled else Qt.Unchecked)
            self.region_list.addItem(it)
        self._updating = False
        self.update_mask_overlay()
        self.refresh_table()
        self.refresh_overlay()
        self.update_bar_label()
        self.update_layout_info()
        title = APP_NAME
        if prj.image_name:
            title += f" – {prj.image_name}"
        self.setWindowTitle(title)

    def refresh_bar_combo(self):
        """Fill the category / series combos of the guided bar input."""
        prj = self.project
        n_cat = len(prj.categories)
        # without predefined categories new ones are created while clicking
        n_items = n_cat if n_cat else self.bar_cat + 1
        self.cb_bar_cat.blockSignals(True)
        self.cb_bar_cat.clear()
        for i in range(max(n_items, 1)):
            self.cb_bar_cat.addItem(self.cat_name(i))
        self.cb_bar_cat.setCurrentIndex(min(self.bar_cat, self.cb_bar_cat.count() - 1))
        self.cb_bar_cat.blockSignals(False)
        self.bar_series = min(self.bar_series, max(len(prj.series) - 1, 0))
        self.cb_bar_series.blockSignals(True)
        self.cb_bar_series.clear()
        for s in prj.series:
            self.cb_bar_series.addItem(swatch_icon(s.color), s.name)
        self.cb_bar_series.setCurrentIndex(self.bar_series)
        self.cb_bar_series.blockSignals(False)

    def cat_name(self, i):
        c = self.project.categories
        return c[i] if i < len(c) else f"Cat {i + 1} (new)"

    # ------------------------------------------------------------- image
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)")
        if not path:
            return
        try:
            img = load_image(path)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.new_project_with_image(img, os.path.basename(path))

    def paste_image(self):
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            QMessageBox.information(self, APP_NAME, "The clipboard does not contain an image.")
            return
        qimg = qimg.convertToFormat(qimg.Format.Format_RGBA8888)
        ptr = qimg.constBits()
        arr = np.array(ptr, dtype=np.uint8).reshape(qimg.height(), qimg.bytesPerLine())
        arr = arr[:, :qimg.width() * 4].reshape(qimg.height(), qimg.width(), 4)
        img = normalize_image(arr, bgr=False)
        self.new_project_with_image(img, "clipboard image")

    def new_project_with_image(self, img, name):
        keep = self.project.image is not None and QMessageBox.question(
            self, APP_NAME, "Keep the current calibration, series and regions for the new image?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes
        if keep:
            self.push_undo()
            prj = self.project
            for s in prj.series:
                s.points, s.bars = [], {}
        else:
            prj = Project()
            self.undo.clear()
            self.cur_series = 0
        prj.image = img
        prj.image_name = name
        self.project = prj
        self.project_path = None
        self.set_image()
        self.refresh_all()
        self.set_hint("Image loaded. Step 1: calibrate the axes (tab <b>1 Axes</b>). "
                      "Choose the chart type in the toolbar.")
        self.tabs.setCurrentIndex(0)

    def set_image(self):
        img = np.ascontiguousarray(self.project.image)
        self.qimg = numpy_to_qimage(img)
        self.img_lab = col_an.to_lab(img)
        self.view.set_image(self.qimg)
        self.magnifier.set_image(self.qimg)

    def update_mask_overlay(self, *_):
        prj = self.project
        if prj.image is None or self._updating:
            return
        h, w = prj.image.shape[:2]
        ov = np.zeros((h, w, 4), np.uint8)
        any_ = False
        if self.cb_show_mask.isChecked() and prj.regions:
            m = self.region_mask()
            ov[~m] = (40, 40, 60, 120)
            any_ = True
        s = self.series()
        if self.cb_preview.isChecked() and s is not None and s.color is not None:
            cm = col_an.color_mask(self.img_lab, s.color, self.sp_tol.value(), self.region_mask())
            ov[cm] = (255, 0, 255, 200)
            any_ = True
        self.view.set_mask_overlay(numpy_to_qimage(np.ascontiguousarray(ov)) if any_ else None)

    # ----------------------------------------------------------- project
    def save_project(self):
        if not self.need_image():
            return
        path = self.project_path
        if not path:
            base = os.path.splitext(self.project.image_name)[0] or "project"
            path, _ = QFileDialog.getSaveFileName(self, "Save project", base + ".dgproj",
                                                  "DataGraph project (*.dgproj)")
            if not path:
                return
        try:
            self.project.save(path)
            self.project_path = path
            self.statusBar().showMessage(f"Saved {path}", 4000)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, f"Saving failed:\n{ex}")

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "DataGraph project (*.dgproj)")
        if not path:
            return
        try:
            prj = Project.load(path)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, f"Opening failed:\n{ex}")
            return
        self.project = prj
        self.project_path = path
        self.undo.clear()
        self.cur_series = 0
        if prj.image is not None:
            self.set_image()
        self.refresh_all()

    def do_undo(self):
        st = self.undo.pop_undo(self.project.state_dict())
        if st is not None:
            self.project.load_state(st)
            self.refresh_all()

    def do_redo(self):
        st = self.undo.pop_redo(self.project.state_dict())
        if st is not None:
            self.project.load_state(st)
            self.refresh_all()

    def on_chart_type(self, idx):
        if self._updating:
            return
        t = self.cb_type.itemData(idx)
        if t == self.project.chart_type:
            return
        self.push_undo()
        self.project.chart_type = t
        if self.tool in ("add_point", "bar_click"):
            self.tool = "select"
        self.refresh_all()
        self.set_tool(self.tool)

    # ------------------------------------------------------- calibration
    def start_calib(self, ax, i):
        if not self.need_image():
            return
        self.calib_target = (ax, i)
        self.set_tool("calib")

    def on_cal_value(self, ax, i):
        """Apply a calibration value while it is typed (no Enter needed)."""
        if self._updating:
            return
        e = self.cal_widgets[(ax, i)][1]
        try:
            v = parse_float(e.text())
        except ValueError:
            e.setStyleSheet("background:#ffd6d6")
            self.set_hint(f"'{e.text()}' is not a number yet.")
            return
        e.setStyleSheet("")
        a = self.project.calibration.axis(ax)
        old = a.v1 if i == 1 else a.v2
        if v == old:
            return
        if self._cal_edit != (ax, i):  # one undo step per edited field, not per keystroke
            self.push_undo()
            self._cal_edit = (ax, i)
        if i == 1:
            a.v1 = v
        else:
            a.v2 = v
        self.after_calibration_change()
        self.calib_guide()

    def end_cal_edit(self):
        self._cal_edit = None

    def calib_steps(self):
        if is_categorical(self.project.chart_type):
            va = self.project.value_axis()
            return [(va, 1), (va, 2)]
        return [("x", 1), ("x", 2), ("y", 1), ("y", 2)]

    def calib_guide(self, prefix=""):
        """Show the next calibration step, or a confirmation when done."""
        cal = self.project.calibration
        for ax, i in self.calib_steps():
            a = cal.axis(ax)
            p, v = (a.p1, a.v1) if i == 1 else (a.p2, a.v2)
            name = f"{ax.upper()}{i}"
            if p is None:
                self.start_calib(ax, i)
                done = [f"{x.upper()}{k}" for x, k in self.calib_steps()
                        if (cal.axis(x).v1 if k == 1 else cal.axis(x).v2) is not None
                        and (cal.axis(x).p1 if k == 1 else cal.axis(x).p2) is not None]
                if done or prefix:
                    self.set_hint(prefix + (f"✓ {', '.join(done)} set.<br>" if done and not prefix else "") +
                                  f"Next: click the position of <b>{name}</b> on the {ax.upper()} axis.")
                return
            if v is None:
                self.set_hint(prefix + f"Type the value of <b>{name}</b> in tab 1 Axes.")
                return
        # all points and values present
        if self.tool == "calib":
            self.set_tool("select")
        problems = [ax.upper() for ax in {x for x, _ in self.calib_steps()} if not cal.axis(ax).complete()]
        if problems:
            self.set_hint(prefix + "⚠ Calibration of " + " and ".join(sorted(problems)) + " is invalid "
                          "(identical points/values, or log scale with values ≤ 0).")
        else:
            self.set_hint(prefix + "✓ <b>Calibration complete.</b> " + self.calib_summary() +
                          "<br>Next: tab <b>2 Region</b> (optional, e.g. exclude the legend) "
                          "or tab <b>3 Series</b>. To re-calibrate press <i>Set …</i> again.")

    def calib_summary(self):
        cal = self.project.calibration
        parts = []
        for ax in ("x", "y"):
            a = cal.axis(ax)
            if a.complete():
                parts.append(f"{ax.upper()}: {a.v1:g} → {a.v2:g}" + (" (log)" if a.log else ""))
        return ", ".join(parts)

    def update_cal_status(self):
        cal = self.project.calibration
        need = sorted({ax for ax, _ in self.calib_steps()})
        ok = [ax for ax in need if cal.axis(ax).complete()]
        if len(ok) == len(need):
            self.cal_status.setText("<span style='color:#1a7f1a'><b>✓ Calibrated</b></span> – " + self.calib_summary())
        else:
            missing = ", ".join(ax.upper() for ax in need if ax not in ok)
            self.cal_status.setText(f"<span style='color:#a05000'>Not complete: {missing} axis</span>")

    def on_cal_log(self, ax, val):
        if self._updating:
            return
        a = self.project.calibration.axis(ax)
        if a.log == val:
            return
        self.push_undo()
        a.log = val
        self.after_calibration_change()

    def after_calibration_change(self):
        self.refresh_table()
        self.refresh_overlay()
        self.update_cal_status()
        if self.tool == "bar_click":
            self.update_bar_label()
        cal = self.project.calibration
        for ax in ("x", "y"):
            a = cal.axis(ax)
            if a.log and a.v1 is not None and a.v2 is not None and (a.v1 <= 0 or a.v2 <= 0):
                self.statusBar().showMessage(f"{ax.upper()} axis: log scale needs positive values", 5000)

    def clear_calibration(self):
        self.push_undo()
        from ..core.calibration import Calibration
        self.project.calibration = Calibration()
        self.refresh_all()

    # ------------------------------------------------------------ regions
    def on_show_regions(self, v):
        self.show_regions = v
        self.refresh_overlay()

    def add_region(self, shape, points):
        self.push_undo()
        self.project.regions.append(RegionOp(self.cb_region_mode.currentData(), shape, points))
        self.refresh_all()

    def on_region_toggle(self, item):
        if self._updating:
            return
        i = self.region_list.row(item)
        en = item.checkState() == Qt.Checked
        if self.project.regions[i].enabled != en:
            self.push_undo()
            self.project.regions[i].enabled = en
            self.update_mask_overlay()
            self.refresh_overlay()

    def move_region(self, d):
        i = self.region_list.currentRow()
        r = self.project.regions
        if 0 <= i < len(r) and 0 <= i + d < len(r):
            self.push_undo()
            r[i], r[i + d] = r[i + d], r[i]
            self.refresh_all()
            self.region_list.setCurrentRow(i + d)

    def toggle_region_mode(self):
        i = self.region_list.currentRow()
        if 0 <= i < len(self.project.regions):
            self.push_undo()
            op = self.project.regions[i]
            modes = RegionOp.MODES
            op.mode = modes[(modes.index(op.mode) + 1) % len(modes)]
            self.refresh_all()
            self.region_list.setCurrentRow(i)

    def delete_region(self):
        i = self.region_list.currentRow()
        if 0 <= i < len(self.project.regions):
            self.push_undo()
            del self.project.regions[i]
            self.refresh_all()

    def clear_regions(self):
        if self.project.regions:
            self.push_undo()
            self.project.regions.clear()
            self.refresh_all()

    # ------------------------------------------------------------- series
    def on_series_select(self, row):
        if self._updating or row < 0:
            return
        self.cur_series = row
        self.highlight = None
        if row != self.bar_series:
            self.bar_series = row
            self.cb_bar_series.blockSignals(True)
            self.cb_bar_series.setCurrentIndex(row)
            self.cb_bar_series.blockSignals(False)
            self.bar_complete = False
        self.refresh_curve_cat()
        self.update_mask_overlay()
        self.refresh_table()
        self.refresh_overlay()
        self.update_bar_label()

    def on_series_rename(self, item):
        """Name edited or fix checkbox toggled in the series list."""
        if self._updating:
            return
        i = self.series_list.row(item)
        s = self.project.series[i]
        checked = item.checkState() == Qt.Checked
        if checked != self.series_fixed_state(s):
            self.set_fixed(self.series_items(s), checked)
            return
        name = item.text().split(self.CAT_SEP)[0].strip()  # without the shown category
        if name and name != s.name:
            self.push_undo()
            s.name = name
            self.refresh_all()

    # ------------------------------------------------------------- fixing
    def series_items(self, s):
        """Fixable units of a series: (series, category) per bar, (series, None) for XY."""
        if is_categorical(self.project.chart_type):
            return [(s, ci) for ci in sorted(s.bars)]
        return [(s, None)] if s.points else []

    def series_fixed_state(self, s):
        if is_categorical(self.project.chart_type):
            return bool(s.bars) and all(ci in s.fixed_bars for ci in s.bars)
        return s.fixed_xy is not None

    def category_items(self, ci):
        if is_categorical(self.project.chart_type):
            return [(s, ci) for s in self.project.series if ci in s.bars]
        return [(s, None) for s in self.project.series if s.category == ci and s.points]

    def category_fixed_state(self, ci):
        items = self.category_items(ci)
        return bool(items) and all(self.is_fixed(s, c) for s, c in items)

    def is_fixed(self, s, ci=None):
        """True if the bar `ci` (or, for XY charts, the series) is fixed."""
        if is_categorical(self.project.chart_type):
            return ci in s.fixed_bars
        return s.fixed_xy is not None

    def all_items(self):
        return [it for s in self.project.series for it in self.series_items(s)]

    def set_fixed(self, items, fixed):
        """Fix (freeze values with the current calibration) or release items."""
        prj = self.project
        cal = prj.calibration
        ax = prj.value_axis()
        if not items:
            self.refresh_all()
            QMessageBox.information(self, APP_NAME, "There are no data points to fix yet.")
            return
        self.push_undo()
        failed, changed = [], []

        def label(s, ci):
            return s.name if ci is None else f"{self.cat_name(ci).replace(' (new)', '')} / {s.name}"

        def differs(a, b):
            return a is None or b is None or abs(a - b) > 1e-9 * max(1.0, abs(a))

        for s, ci in items:
            if fixed:
                if self.is_fixed(s, ci):
                    continue
                ok = s.fix_xy(cal) if ci is None else s.fix_bar(ci, cal, ax)
                if not ok:
                    failed.append(label(s, ci))
            else:
                if ci is None:
                    old, s.fixed_xy = s.fixed_xy, None
                    if old is not None:
                        new = [cal.to_data(*p) for p in s.points]
                        if any(differs(a, b) for o, n in zip(old, new) for a, b in zip(o, n)):
                            changed.append(label(s, ci))
                else:
                    old = s.fixed_bars.pop(ci, None)
                    if old is not None:
                        roles = s.bars.get(ci, {})
                        if any(differs(v, cal.value(ax, *roles[r]) if r in roles else None)
                               for r, v in old.items()):
                            changed.append(label(s, ci))
        self.refresh_all()
        if fixed:
            n = len(items) - len(failed)
            self.statusBar().showMessage(f"{n} item(s) fixed – their values no longer change when the axes "
                                         "are re-calibrated.", 6000)
        if failed:
            QMessageBox.information(self, APP_NAME, "These items could not be fixed because the "
                                    "calibration is incomplete:\n" + "\n".join(failed))
        if changed:
            QMessageBox.information(self, APP_NAME, "Released. The values are now calculated with the current "
                                    "calibration and have changed for:\n" + "\n".join(changed) +
                                    "\n\nUndo with Ctrl+Z to keep the fixed values.")

    def fix_all(self, fixed=True):
        self.set_fixed(self.all_items(), fixed)

    def fixed_warning(self):
        self.statusBar().showMessage("This value is fixed. Uncheck 'Fix' to change it.", 5000)

    def add_series(self):
        self.push_undo()
        prj = self.project
        prj.series.append(Series(f"Series {len(prj.series) + 1}", None))
        self.cur_series = len(prj.series) - 1
        self.refresh_all()

    def remove_series(self):
        prj = self.project
        if len(prj.series) <= 1:
            QMessageBox.information(self, APP_NAME, "At least one series is required.")
            return
        self.push_undo()
        del prj.series[self.cur_series]
        self.cur_series = max(0, self.cur_series - 1)
        self.refresh_all()

    def move_series(self, d):
        i, s = self.cur_series, self.project.series
        if 0 <= i + d < len(s):
            self.push_undo()
            s[i], s[i + d] = s[i + d], s[i]
            self.cur_series = i + d
            self.refresh_all()

    def clear_series_points(self):
        s = self.series()
        if s is None:
            return
        self.push_undo()
        kept = self.clear_unfixed(s)
        self.refresh_all()
        if kept:
            self.statusBar().showMessage("Points deleted; fixed values were kept.", 6000)

    def clear_unfixed(self, s):
        """Delete all non-fixed data of a series. Returns True if fixed data was kept."""
        if is_categorical(self.project.chart_type):
            s.bars = {ci: v for ci, v in s.bars.items() if ci in s.fixed_bars}
            return bool(s.bars)
        if s.fixed_xy is not None:
            return True
        s.points = []
        return False

    def clear_all_points(self):
        """Delete all data points except fixed ones; calibration, series, categories and regions stay."""
        prj = self.project
        if not any(s.points or s.bars for s in prj.series):
            return
        self.push_undo()
        kept = False
        for s in prj.series:
            kept |= self.clear_unfixed(s)
        self.highlight = None
        self.bar_cat = self.bar_series = self.bar_role = 0
        self.bar_complete = False
        self.refresh_all()
        self.bar_select()
        msg = "All data points deleted (calibration kept)"
        if kept:
            msg += " – fixed values were kept"
        self.statusBar().showMessage(msg + ". Undo with Ctrl+Z.", 6000)

    def start_pick(self, target):
        if not self.need_image():
            return
        self.pick_target = target
        self.set_tool("pick_color")

    def sample_color(self, pos):
        """Pick the most 'ink-like' pixel near pos (avoids anti-aliased edges)."""
        img = self.project.image
        h, w = img.shape[:2]
        x, y = int(pos.x()), int(pos.y())
        x0, x1, y0, y1 = max(0, x - 2), min(w, x + 3), max(0, y - 2), min(h, y + 3)
        if x0 >= x1 or y0 >= y1:
            return None
        lab = self.img_lab[y0:y1, x0:x1].reshape(-1, 3)
        rgb = img[y0:y1, x0:x1].reshape(-1, 3)
        score = np.sqrt((100 - lab[:, 0]) ** 2 + lab[:, 1] ** 2 + lab[:, 2] ** 2)
        return tuple(int(v) for v in rgb[int(np.argmax(score))])

    def suggest_colors(self):
        if not self.need_image():
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            cols = col_an.dominant_colors(self.project.image, self.img_lab, self.region_mask(),
                                          k=self.sp_k.value(), include_gray=self.cb_gray.isChecked())
        finally:
            QApplication.restoreOverrideCursor()
        if not cols:
            QMessageBox.information(self, APP_NAME, "No distinct colours found in the region.")
            return
        self.push_undo()
        prj = self.project
        existing = [col_an.to_lab(np.array([[s.color]], np.uint8))[0, 0] for s in prj.series if s.color]
        added = 0
        for rgb, _ in cols:
            lab = col_an.to_lab(np.array([[rgb]], np.uint8))[0, 0]
            if any(np.linalg.norm(lab - e) < 15 for e in existing):
                continue
            empty = [s for s in prj.series if s.color is None and not s.points and not s.bars]
            if empty:
                empty[0].color = rgb
            else:
                prj.series.append(Series(f"Series {len(prj.series) + 1}", rgb))
            existing.append(lab)
            added += 1
        self.refresh_all()
        self.statusBar().showMessage(f"{added} colour(s) added as series. Rename them using the legend; "
                                     "remove unwanted ones.", 8000)

    # --------------------------------------------------------- categories
    def fill_cat_list(self):
        self.cat_list.clear()
        for i, c in enumerate(self.project.categories):
            it = QListWidgetItem(c)
            it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if self.category_fixed_state(i) else Qt.Unchecked)
            it.setToolTip("Checkbox = fix the values of all series in this category "
                          "(they no longer follow re-calibration)")
            self.cat_list.addItem(it)

    def on_cat_rename(self, item):
        """Name edited or fix checkbox toggled in the category list."""
        if self._updating:
            return
        i = self.cat_list.row(item)
        checked = item.checkState() == Qt.Checked
        if checked != self.category_fixed_state(i):
            self.set_fixed(self.category_items(i), checked)
            return
        name = item.text().strip()
        if name and name != self.project.categories[i]:
            self.push_undo()
            self.project.categories[i] = name
            self.refresh_bar_combo()
            self.refresh_table()
            self.refresh_overlay()

    def on_cat_select(self, row):
        if self._updating or row < 0:
            return
        s = self.series()
        if s and row in s.bars and "mean" in s.bars[row]:
            self.highlight = s.bars[row]["mean"]
            self.refresh_overlay()

    def add_category(self):
        self.push_undo()
        c = self.project.categories
        c.append(f"Cat {len(c) + 1}")
        self.refresh_all()

    def remove_category(self):
        i = self.cat_list.currentRow()
        c = self.project.categories
        if not (0 <= i < len(c)):
            return
        self.push_undo()
        del c[i]

        def shift(d):
            return {(k if k < i else k - 1): v for k, v in d.items() if k != i}

        for s in self.project.series:
            s.bars = shift(s.bars)
            s.fixed_bars = shift(s.fixed_bars)
            if s.category is not None:  # curves of XY charts
                s.category = None if s.category == i else (s.category if s.category < i else s.category - 1)
        self.refresh_all()

    def move_category(self, d):
        i = self.cat_list.currentRow()
        c = self.project.categories
        j = i + d
        if not (0 <= i < len(c) and 0 <= j < len(c)):
            return
        self.push_undo()
        c[i], c[j] = c[j], c[i]
        for s in self.project.series:
            for d in (s.bars, s.fixed_bars):
                a, b = d.pop(i, None), d.pop(j, None)
                if a is not None:
                    d[j] = a
                if b is not None:
                    d[i] = b
            if s.category in (i, j):  # curves of XY charts
                s.category = j if s.category == i else i
        self.refresh_all()
        self.cat_list.setCurrentRow(j)

    # ------------------------------------------------- curves (XY + category)
    CAT_SEP = "   ["

    def series_text(self, s):
        """List text of a series; XY curves show their category."""
        if not is_categorical(self.project.chart_type) and s.category is not None:
            return f"{s.name}{self.CAT_SEP}{exporter.category_name(self.project, s.category)}]"
        return s.name

    def refresh_curve_cat(self):
        prj = self.project
        s = self.series()
        self.cb_curve_cat.blockSignals(True)
        self.cb_curve_cat.clear()
        self.cb_curve_cat.addItem("— none —")
        for c in prj.categories:
            self.cb_curve_cat.addItem(c)
        cat = s.category if s is not None and s.category is not None and s.category < len(prj.categories) else None
        self.cb_curve_cat.setCurrentIndex(0 if cat is None else cat + 1)
        self.cb_curve_cat.blockSignals(False)

    def on_curve_cat(self, idx):
        s = self.series()
        if s is None or idx < 0:
            return
        new = None if idx == 0 else idx - 1
        if new == s.category:
            return
        if any(o is not s and o.name == s.name and o.category == new for o in self.project.series):
            QMessageBox.information(self, APP_NAME, f"There is already a curve '{s.name}' in this category. "
                                    "Rename one of them first.")
            self.refresh_curve_cat()
            return
        self.push_undo()
        s.category = new
        self.refresh_all()

    def copy_curve_to_categories(self):
        prj = self.project
        s = self.series()
        if s is None:
            return
        if not prj.categories:
            QMessageBox.information(self, APP_NAME, "Add the categories first (list below, e.g. 'solid', "
                                    "'dashed' or 'Panel A', 'Panel B').")
            return
        self.push_undo()
        if s.category is None:
            s.category = 0
        have = {(o.name, o.category) for o in prj.series}
        pos = self.cur_series + 1
        added = 0
        for ci in range(len(prj.categories)):
            if (s.name, ci) in have:
                continue
            c = Series(s.name, s.color)
            c.category, c.template = ci, s.template
            prj.series.insert(pos, c)
            pos += 1
            added += 1
        self.refresh_all()
        self.statusBar().showMessage(f"{added} curve(s) '{s.name}' added – one per category.", 6000)

    def ensure_categories(self, n):
        c = self.project.categories
        while len(c) < n:
            c.append(f"Cat {len(c) + 1}")

    # ---------------------------------------------------------- bar click
    def bar_roles(self):
        return BAR_ROLES if self.cb_expect_err.isChecked() else ["mean"]

    def bar_entry(self):
        prj = self.project
        if self.bar_series >= len(prj.series):
            return None, {}
        s = prj.series[self.bar_series]
        return s, s.bars.get(self.bar_cat, {})

    def on_bar_cat_combo(self, idx):
        if idx >= 0:
            self.bar_cat = idx
            self.bar_select()

    def on_bar_series_combo(self, idx):
        if idx >= 0:
            self.bar_series = idx
            self.bar_select()

    def bar_add_category(self):
        self.push_undo()
        c = self.project.categories
        c.append(f"Cat {len(c) + 1}")
        self.bar_cat = len(c) - 1
        self.refresh_all()
        self.bar_select()

    def bar_select(self):
        """A bar (category + series) was chosen: request its first missing point."""
        roles = self.bar_roles()
        _, entry = self.bar_entry()
        missing = [i for i, r in enumerate(roles) if r not in entry]
        self.bar_role = missing[0] if missing else 0
        self.bar_complete = False
        self.sync_bar_series()
        self.update_bar_label()

    def on_role_button(self, k):
        self.bar_role = min(k, len(self.bar_roles()) - 1)
        self.bar_complete = False
        if self.tool != "bar_click":
            self.set_tool("bar_click")
        self.update_bar_label()

    def sync_bar_series(self):
        """Select the series of the manual input in the series list (for drawing and table)."""
        if self.cur_series != self.bar_series and self.bar_series < len(self.project.series):
            self.cur_series = self.bar_series
            self._updating = True
            self.series_list.setCurrentRow(self.bar_series)
            self._updating = False
            self.refresh_table()

    def update_bar_hint(self):
        if self.tool == "bar_click":
            self.set_hint(HINTS["bar_click"] + "<br><b>" + self.lbl_bar_next.text() + "</b>")

    def update_bar_label(self):
        prj = self.project
        roles = self.bar_roles()
        self.bar_role = min(self.bar_role, len(roles) - 1)
        for i, b in enumerate(self.role_buttons):
            b.setEnabled(i < len(roles))
            b.setChecked(i == self.bar_role and not self.bar_complete)
        s, entry = self.bar_entry()
        # current values of the selected bar (fixed values if the bar is fixed)
        fixed = s is not None and self.bar_cat in s.fixed_bars
        bv = exporter.bar_values(prj, s).get(self.bar_cat, {}) if s is not None else {}
        vals = []
        for r in ("mean", "upper", "lower"):
            v = bv.get(r)
            vals.append(f"{r} = " + ("–" if r not in entry else ("set" if v is None else self.fmt(v))))
        self.lbl_bar_values.setText(("🔒 Fixed bar: " if fixed else "Selected bar: ") + ",  ".join(vals))
        self.cb_bar_fix.blockSignals(True)
        self.cb_bar_fix.setChecked(fixed)
        self.cb_bar_fix.setEnabled(bool(entry))
        self.cb_bar_fix.blockSignals(False)
        if is_categorical(prj.chart_type):
            self.highlight = entry.get("mean")
        cname = self.cat_name(self.bar_cat)
        sname = s.name if s else "?"
        if self.bar_complete:
            self.lbl_bar_next.setText(f"Bar '{cname}' / '{sname}' complete ✓<br>Choose the next category/series "
                                      "(or Mean / Upper / Lower to place a point again).")
        else:
            horiz = prj.chart_type == "bar_h"
            names = {"mean": "MEAN (marker centre)" if prj.chart_type == "cat_points" else "MEAN (bar end)",
                     "upper": "RIGHT end of error bar" if horiz else "UPPER end of error bar",
                     "lower": "LEFT end of error bar" if horiz else "LOWER end of error bar"}
            self.lbl_bar_next.setText(f"Click: {names[roles[self.bar_role]]}<br>"
                                      f"Category '{cname}' – Series '{sname}'")
        self.update_bar_hint()
        self.refresh_overlay()

    def bar_next_role(self):
        """Advance to the next missing point of the bar; afterwards the bar is
        complete (and optionally the next bar is selected)."""
        roles = self.bar_roles()
        _, entry = self.bar_entry()
        nxt = [i for i in range(self.bar_role + 1, len(roles)) if roles[i] not in entry]
        if nxt:
            self.bar_role = nxt[0]
            self.update_bar_label()
            return
        self.bar_complete = True
        if self.cb_auto_next.isChecked():
            self.bar_goto_next()
        self.update_bar_label()

    def bar_goto_next(self):
        prj = self.project
        n_s, n_c = len(prj.series), max(len(prj.categories), 1)
        cat, ser = self.bar_cat, self.bar_series
        if self.cb_bar_order.currentData() == "series":
            cat += 1
            if cat >= n_c:
                cat, ser = 0, ser + 1
        else:
            ser += 1
            if ser >= n_s:
                ser, cat = 0, cat + 1
        if cat >= n_c or ser >= n_s:
            return  # last bar: stay, it is complete
        self.bar_cat, self.bar_series = cat, ser
        self.refresh_bar_combo()
        self.bar_select()

    def bar_skip(self):
        if self.tool == "bar_click" and not self.bar_complete:
            self.bar_next_role()

    def on_bar_fix(self, checked):
        s, entry = self.bar_entry()
        if s is None or not entry:
            return
        self.set_fixed([(s, self.bar_cat)], checked)
        self.update_bar_label()

    def bar_delete(self):
        s, entry = self.bar_entry()
        if s is None or self.bar_cat not in s.bars:
            return
        if self.bar_cat in s.fixed_bars:
            self.fixed_warning()
            return
        self.push_undo()
        del s.bars[self.bar_cat]
        self.refresh_table()
        self.bar_select()

    def bar_click(self, pos):
        prj = self.project
        if self.bar_complete:
            self.statusBar().showMessage("This bar is complete. Choose the next category/series, or Mean / "
                                         "Upper / Lower to place a point again.", 6000)
            return
        s, entry = self.bar_entry()
        if s is None:
            return
        if self.bar_cat in s.fixed_bars:
            self.fixed_warning()
            return
        role = self.bar_roles()[self.bar_role]
        pt = [pos.x(), pos.y()]
        mean = entry.get("mean")
        if role != "mean" and mean is not None:
            if prj.chart_type == "bar_h":
                pt[1] = mean[1]
            else:
                pt[0] = mean[0]
        self.push_undo()
        n_before = len(prj.categories)
        self.ensure_categories(self.bar_cat + 1)
        s.bars.setdefault(self.bar_cat, {})[role] = pt
        if len(prj.categories) != n_before:
            self._updating = True
            self.fill_cat_list()
            self._updating = False
            self.refresh_bar_combo()
        self.refresh_table()
        self.bar_next_role()

    # ------------------------------------------------------- mouse events
    def hit_test(self, pos, tol=9):
        prj = self.project
        cand = []
        for ax in ("x", "y"):
            a = prj.calibration.axis(ax)
            for i, p in ((1, a.p1), (2, a.p2)):
                if p is not None:
                    cand.append((("cal", ax, i), p, 0))
        bar = is_categorical(prj.chart_type)
        for si, s in enumerate(prj.series):
            pen = 0 if si == self.cur_series else 3
            # fixed values cannot be moved or deleted
            if bar:
                for ci, roles in s.bars.items():
                    if ci in s.fixed_bars:
                        continue
                    for r, p in roles.items():
                        cand.append((("bar", si, ci, r), p, pen))
            elif s.fixed_xy is None:
                for pi, p in enumerate(s.points):
                    cand.append((("pt", si, pi), p, pen))
        best, bd = None, tol
        q = (pos.x(), pos.y())
        for key, p, pen in cand:
            d = self.view.view_distance(q, p) + pen
            if d < bd:
                best, bd = key, d
        return best

    def set_target_pos(self, key, pt):
        prj = self.project
        if key[0] == "cal":
            a = prj.calibration.axis(key[1])
            if key[2] == 1:
                a.p1 = tuple(pt)
            else:
                a.p2 = tuple(pt)
        elif key[0] == "pt":
            prj.series[key[1]].points[key[2]] = list(pt)
        elif key[0] == "bar":
            prj.series[key[1]].bars[key[2]][key[3]] = list(pt)

    def delete_target(self, key):
        prj = self.project
        if key[0] == "pt":
            self.push_undo()
            del prj.series[key[1]].points[key[2]]
        elif key[0] == "bar":
            self.push_undo()
            roles = prj.series[key[1]].bars[key[2]]
            roles.pop(key[3], None)
            if not roles:
                del prj.series[key[1]].bars[key[2]]
        else:
            return
        self.highlight = None
        self.refresh_table()
        self.refresh_overlay()

    def delete_highlight(self):
        if self.highlight is None:
            return
        pos = QPointF(*self.highlight)
        key = self.hit_test(pos, tol=2)
        if key:
            self.delete_target(key)

    def on_press(self, pos, button, event):
        if self.project.image is None:
            return
        t = self.tool
        if button == Qt.RightButton:
            if t == "region_poly":
                self.finish_polygon()
                return
            if t in ("select", "add_point", "bar_click"):
                key = self.hit_test(pos)
                if key:
                    self.delete_target(key)
            return
        if button != Qt.LeftButton:
            return
        pt = (pos.x(), pos.y())
        if t == "select":
            key = self.hit_test(pos)
            if key:
                if key[0] in ("pt", "bar") and key[1] != self.cur_series:
                    self.cur_series = key[1]
                    self.series_list.setCurrentRow(key[1])
                self.dragging = key
                self.drag_state = self.project.state_dict()
                self.drag_moved = False
        elif t == "add_point":
            s = self.series()
            if s.fixed_xy is not None:
                self.fixed_warning()
                return
            self.push_undo()
            s.points.append([pt[0], pt[1]])
            self.refresh_table()
            self.refresh_overlay()
        elif t == "calib":
            ax, i = self.calib_target
            self.push_undo()
            a = self.project.calibration.axis(ax)
            if i == 1:
                a.p1 = pt
            else:
                a.p2 = pt
            self._cal_edit = None
            self.set_tool("select")
            self.refresh_all()
            self.tabs.setCurrentIndex(0)
            v = a.v1 if i == 1 else a.v2
            e = self.cal_widgets[(ax, i)][1]
            e.setFocus()
            e.selectAll()
            if v is None:
                self.set_hint(f"Now type the value of <b>{ax.upper()}{i}</b> "
                              "(it is applied while you type, no Enter needed).")
            else:
                # point re-placed: the value can be kept or overwritten
                self.calib_guide(f"✓ {ax.upper()}{i} placed – value <b>{v:g}</b> "
                                 f"(type a new value if it changed).<br>")
        elif t == "pick_color":
            col = self.sample_color(pos)
            if col is None:
                return
            self.push_undo()
            if self.pick_target == "error":
                self.project.error_color = col
            else:
                self.series().color = col
            self.set_tool("select")
            self.refresh_all()
            self.statusBar().showMessage(f"Picked colour RGB{col}", 4000)
        elif t in ("region_rect", "template_rect"):
            self.drag_rect = [pt, pt]
        elif t == "region_poly":
            self.poly_points.append(pt)
            self.refresh_overlay()
        elif t == "bar_click":
            self.bar_click(pos)

    def on_move(self, pos, event):
        self.cursor_pos = (pos.x(), pos.y())
        self.magnifier.set_pos(pos)
        if self.project.image is not None:
            x, y = self.project.calibration.to_data(pos.x(), pos.y())
            txt = f"px ({pos.x():.1f}, {pos.y():.1f})"
            if x is not None:
                txt += f"   X = {x:.6g}"
            if y is not None:
                txt += f"   Y = {y:.6g}"
            self.status_pos.setText(txt)
        if self.dragging is not None:
            self.set_target_pos(self.dragging, (pos.x(), pos.y()))
            self.drag_moved = True
            self.refresh_overlay()
        elif self.drag_rect is not None:
            self.drag_rect[1] = (pos.x(), pos.y())
            self.refresh_overlay()
        elif self.poly_points:
            self.refresh_overlay()

    def on_release(self, pos, event):
        if self.dragging is not None:
            if self.drag_moved:
                self.undo.push(self.drag_state)
                if self.dragging[0] == "cal":
                    self.refresh_all()
                else:
                    self.refresh_table()
            self.dragging = None
            self.drag_state = None
            return
        if self.drag_rect is not None:
            (x0, y0), (x1, y1) = self.drag_rect
            self.drag_rect = None
            if abs(x1 - x0) < 2 or abs(y1 - y0) < 2:
                self.refresh_overlay()
                return
            rect = [[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]]
            if self.tool == "region_rect":
                self.add_region("rect", rect)
            else:
                self.push_undo()
                self.series().template = [rect[0][0], rect[0][1], rect[1][0] - rect[0][0], rect[1][1] - rect[0][1]]
                idx = self.cb_scatter_method.findData("template")
                self.cb_scatter_method.setCurrentIndex(idx)
                self.statusBar().showMessage("Template stored for the selected series.", 4000)
            self.set_tool("select")

    def on_double(self, pos, event):
        if self.tool == "region_poly":
            self.finish_polygon()

    def finish_polygon(self):
        pts = self.poly_points
        # a double-click adds the last corner twice
        if len(pts) >= 2 and np.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]) < 1:
            pts = pts[:-1]
        self.poly_points = []
        if len(pts) >= 3:
            self.add_region("polygon", [list(p) for p in pts])
        self.set_tool("select")

    # ----------------------------------------------------------- automatic
    def auto_extract(self, all_series):
        if not self.need_image():
            return
        prj = self.project
        targets = list(range(len(prj.series))) if all_series else [self.cur_series]
        missing = [prj.series[i].name for i in targets if prj.series[i].color is None
                   and not (prj.chart_type == "scatter" and self.cb_scatter_method.currentData() == "template")
                   and not (is_categorical(prj.chart_type) and self.cb_bar_source.currentData() == "order")]
        if missing:
            QMessageBox.information(self, APP_NAME, "No colour defined for: " + ", ".join(missing) +
                                    "\nUse 'Pick colour' or 'Suggest' in tab 3 Series.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            region = self.region_mask()
            self.push_undo()
            if is_categorical(prj.chart_type):
                msg = self._extract_bars(targets, region)
            else:
                msg = self._extract_xy(targets, region)
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, APP_NAME, f"Extraction failed:\n{ex}")
            return
        QApplication.restoreOverrideCursor()
        self.refresh_all()
        self.statusBar().showMessage(msg, 8000)

    def _extract_xy(self, targets, region):
        prj = self.project
        tol = self.sp_tol.value()
        counts = []
        for i in targets:
            s = prj.series[i]
            if s.fixed_xy is not None:
                counts.append(f"{s.name}: fixed, not changed")
                continue
            if prj.chart_type == "line":
                m = col_an.color_mask(self.img_lab, s.color, tol, region)
                m = col_an.remove_small(m, self.sp_min_comp.value())
                pts = line_an.trace_line(m)
                try:
                    val = parse_float(self.ed_sampling.text()) or 1
                except ValueError:
                    val = 1
                mode = self.cb_sampling.currentData()
                if mode == "dx" and not (prj.calibration.x.complete() and prj.calibration.y.complete()):
                    raise ValueError("Fixed X step requires calibrated X and Y axes.")
                pts = line_an.resample(pts, prj.calibration, mode, val)
            else:
                if self.cb_scatter_method.currentData() == "template":
                    if not s.template:
                        raise ValueError(f"Series '{s.name}' has no template. Draw one around a marker first.")
                    pts = mark_an.match_template(prj.image, s.template, self.sp_thr.value(), region)
                else:
                    m = col_an.color_mask(self.img_lab, s.color, tol, region)
                    pts = mark_an.detect_blobs(m, self.sp_min_area.value(), self.sp_max_area.value(),
                                               self.cb_split.isChecked())
            s.points = pts
            counts.append(f"{s.name}: {len(pts)}")
        return "Extracted points – " + ", ".join(counts)

    def _extract_bars(self, targets, region):
        prj = self.project
        cal = prj.calibration
        horiz = prj.chart_type == "bar_h"
        vax = prj.value_axis()
        a = cal.axis(vax)
        baseline = None
        if a.complete() and not a.log:
            p0 = cal.move_to_value(vax, a.p1[0], a.p1[1], 0.0)
            if p0 is not None:
                baseline = p0[0] if horiz else p0[1]
        err_mask = None
        if self.cb_detect_err.isChecked():
            err_mask = col_an.color_mask(self.img_lab, prj.error_color, self.sp_err_tol.value(), region)
        err_lab = col_an.to_lab(np.array([[prj.error_color]], np.uint8))[0, 0]
        kw = dict(kind="point" if prj.chart_type == "cat_points" else "bar",
                  min_width=self.sp_min_bar.value(), min_area=self.sp_min_obj.value(),
                  fill_hatch=self.sp_hatch.value())
        assumed = 0

        def to_entry(b):
            nonlocal assumed
            d = {"mean": b["mean"]}
            if b["upper"] is not None:
                d["upper"], d["lower"] = b["upper"], b["lower"]
                assumed += b["assumed"]
            return d

        if self.cb_bar_source.currentData() == "order":
            # all coloured objects, series = position inside the category group
            m = bar_an.coloured_mask(self.img_lab, region)
            found = bar_an.detect(m, err_mask, horiz, baseline, image_lab=self.img_lab, **kw)
            n_series = len(prj.series)
            n_groups = -(-len(found) // n_series) if found else 0
            groups = bar_an.group_into_categories([b["center"] for b in found], n_groups)
            for s in prj.series:
                s.bars = {ci: v for ci, v in s.bars.items() if ci in s.fixed_bars}
            pos_in_group = {}
            for b, g in sorted(zip(found, groups), key=lambda t: t[0]["center"]):
                k = pos_in_group.get(g, 0)
                pos_in_group[g] = k + 1
                if k < n_series and g not in prj.series[k].fixed_bars:
                    prj.series[k].bars[g] = to_entry(b)
            counts = ", ".join(f"{s.name}: {len(s.bars)}" for s in prj.series)
        else:
            results = []
            for i in targets:
                s = prj.series[i]
                m = col_an.color_mask(self.img_lab, s.color, self.sp_tol.value(), region)
                same = np.linalg.norm(col_an.to_lab(np.array([[s.color]], np.uint8))[0, 0] - err_lab) < 20
                res = bar_an.detect(m, err_mask, horiz, baseline, image_lab=self.img_lab,
                                    same_color_errors=bool(same), **kw)
                results.append((s, res))
            n_groups = max((len(r) for _, r in results), default=0)
            centers = [b["center"] for _, r in results for b in r]
            groups = bar_an.group_into_categories(centers, n_groups)
            k = 0
            for s, res in results:
                s.bars = {ci: v for ci, v in s.bars.items() if ci in s.fixed_bars}
                for b in res:
                    if groups[k] not in s.fixed_bars:  # fixed bars are not overwritten
                        s.bars[groups[k]] = to_entry(b)
                    k += 1
            counts = ", ".join(f"{s.name}: {len(r)}" for s, r in results)
        self.ensure_categories(n_groups)
        msg = f"Detected {n_groups} categories – {counts}"
        if assumed:
            msg += f"  ({assumed} hidden error end(s) were mirrored)"
        if baseline is None and kw["kind"] == "bar":
            msg += "  (calibrate the value axis to recognise negative bars)"
        return msg

    # --------------------------------------------------------------- table
    def refresh_table(self):
        prj = self.project
        t = self.table
        preview = self.cb_table.currentIndex() == 1
        self.lbl_layout_preview.setVisible(preview)
        self.cb_layout_preview.setVisible(preview)
        t.blockSignals(True)
        t.clear()
        self.table_map = []
        if self.cb_table.currentIndex() == 1:
            header, rows = exporter.build_table(prj, self.layout())
            t.setColumnCount(len(header))
            t.setRowCount(len(rows))
            t.setHorizontalHeaderLabels(header)
            for r, row in enumerate(rows):
                for c, v in enumerate(row):
                    it = QTableWidgetItem(self.fmt(v))
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    t.setItem(r, c, it)
            t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        else:
            s = self.series()
            t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
            if s is None:
                t.blockSignals(False)
                return
            if is_categorical(prj.chart_type):
                vals = exporter.bar_values(prj, s)
                n = max([len(prj.categories)] + [k + 1 for k in s.bars])
                cols = ["Fix", "Mean", "Upper", "Lower", "Error +", "Error -"]
                keys = ["mean", "upper", "lower", "err_plus", "err_minus"]
                t.setColumnCount(len(cols))
                t.setRowCount(n)
                t.setHorizontalHeaderLabels(cols)
                t.setVerticalHeaderLabels([prj.categories[i] if i < len(prj.categories) else f"Cat {i + 1}"
                                           for i in range(n)])
                grey = QColor(110, 110, 110)
                for r in range(n):
                    self.table_map.append(r)
                    fixed = r in s.fixed_bars
                    fx = QTableWidgetItem("🔒" if fixed else "")
                    fx.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    fx.setCheckState(Qt.Checked if fixed else Qt.Unchecked)
                    fx.setToolTip("Fix the values of this bar (keep them when re-calibrating)")
                    t.setItem(r, 0, fx)
                    for c, key in enumerate(keys, start=1):
                        it = QTableWidgetItem(self.fmt(vals.get(r, {}).get(key)))
                        if c >= 4 or fixed:
                            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                            it.setForeground(grey)
                        t.setItem(r, c, it)
            else:
                rows = [(x, y, pi) for pi, (x, y) in enumerate(
                    s.fixed_xy if s.fixed_xy is not None else
                    [prj.calibration.to_data(*p) for p in s.points])]
                rows.sort(key=lambda v: (v[0] is None, v[0] if v[0] is not None else 0))
                fixed = s.fixed_xy is not None
                t.setColumnCount(2)
                t.setRowCount(len(rows))
                lock = " 🔒 fixed" if fixed else ""
                label = exporter.curve_label(prj, s)
                t.setHorizontalHeaderLabels([f"X ({label}){lock}", f"Y ({label}){lock}"])
                for r, (x, y, pi) in enumerate(rows):
                    self.table_map.append(pi)
                    for c, v in enumerate((x, y)):
                        it = QTableWidgetItem(self.fmt(v))
                        if fixed:
                            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                            it.setForeground(QColor(110, 110, 110))
                        t.setItem(r, c, it)
                t.setVerticalHeaderLabels([str(i + 1) for i in range(len(rows))])
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch if t.columnCount() <= 6
                                                  else QHeaderView.ResizeToContents)
        t.blockSignals(False)

    def on_table_select(self):
        if self.cb_table.currentIndex() == 1:
            return
        rows = self.table.selectionModel().selectedRows()
        s = self.series()
        if not rows or s is None:
            return
        r = rows[0].row()
        if r >= len(self.table_map):
            return
        if is_categorical(self.project.chart_type):
            self.highlight = s.bars.get(self.table_map[r], {}).get("mean")
        else:
            self.highlight = s.points[self.table_map[r]]
        self.refresh_overlay()

    def on_table_edit(self, item):
        prj = self.project
        s = self.series()
        if s is None or self.cb_table.currentIndex() == 1:
            return
        r, c = item.row(), item.column()
        cal = prj.calibration
        if is_categorical(prj.chart_type) and c == 0:  # fix checkbox
            ci = self.table_map[r]
            checked = item.checkState() == Qt.Checked
            if ci not in s.bars:
                QTimer.singleShot(0, self.refresh_table)
                return
            if checked != (ci in s.fixed_bars):
                QTimer.singleShot(0, lambda: (self.set_fixed([(s, ci)], checked), self.update_bar_label()))
            return
        if is_categorical(prj.chart_type):
            c -= 1  # columns after the fix column: mean, upper, lower
        try:
            v = parse_float(item.text())
        except ValueError:
            v = None
        if v is None:
            QTimer.singleShot(0, self.refresh_table)
            return
        if is_categorical(prj.chart_type):
            ci = self.table_map[r]
            role = ["mean", "upper", "lower"][c]
            ax = prj.value_axis()
            if not cal.axis(ax).complete():
                QMessageBox.information(self, APP_NAME, "Calibrate the value axis first.")
                QTimer.singleShot(0, self.refresh_table)
                return
            roles = s.bars.get(ci, {})
            base = roles.get(role) or roles.get("mean")
            if base is None:
                QMessageBox.information(self, APP_NAME, "Place the mean of this bar first (Click bars).")
                QTimer.singleShot(0, self.refresh_table)
                return
            np_ = cal.move_to_value(ax, base[0], base[1], v)
            if np_ is None:
                QTimer.singleShot(0, self.refresh_table)
                return
            self.push_undo()
            s.bars.setdefault(ci, {})[role] = list(np_)
        else:
            pi = self.table_map[r]
            x, y = cal.to_data(*s.points[pi])
            if c == 0:
                x = v
            else:
                y = v
            p = cal.to_pixel(x, y) if x is not None and y is not None else None
            if p is None:
                QMessageBox.information(self, APP_NAME, "Both axes must be calibrated to edit values.")
                QTimer.singleShot(0, self.refresh_table)
                return
            self.push_undo()
            s.points[pi] = list(p)
        QTimer.singleShot(0, self.refresh_table)
        self.refresh_overlay()

    # -------------------------------------------------------------- export
    def check_calibration(self):
        prj = self.project
        cal = prj.calibration
        if is_categorical(prj.chart_type):
            ok = cal.axis(prj.value_axis()).complete()
        else:
            ok = cal.x.complete() and cal.y.complete()
        if not ok:
            r = QMessageBox.question(self, APP_NAME, "The calibration is incomplete; some values will be empty. "
                                     "Continue anyway?", QMessageBox.Yes | QMessageBox.No)
            return r == QMessageBox.Yes
        return True

    def export_file(self, kind):
        if not self.need_image() or not self.check_calibration():
            return
        base = os.path.splitext(self.project.image_name)[0] or "data"
        if kind == "csv":
            path, _ = QFileDialog.getSaveFileName(self, "Export CSV", base + ".csv", "CSV (*.csv)")
            delim = self.cb_delim.currentData()
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export text", base + ".txt", "Text (*.txt)")
            delim = "\t"
        if not path:
            return
        header, rows = exporter.build_table(self.project, self.layout())
        text = exporter.to_text(header, rows, delim, self.cb_decimal.currentData(), self.sp_digits.value(),
                                   self.cb_num_mode.currentData())
        if kind == "csv" and delim == self.cb_decimal.currentData():
            QMessageBox.warning(self, APP_NAME, "Delimiter and decimal separator are identical – "
                                                "values are quoted, but consider changing one of them.")
        try:
            exporter.write_file(path, text)
            self.statusBar().showMessage(f"Exported {path}", 5000)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, f"Export failed:\n{ex}")

    def copy_clipboard(self):
        if not self.need_image() or not self.check_calibration():
            return
        header, rows = exporter.build_table(self.project, self.layout())
        text = exporter.to_text(header, rows, "\t", self.cb_decimal.currentData(), self.sp_digits.value(),
                                   self.cb_num_mode.currentData())
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage("Data copied to clipboard.", 4000)
