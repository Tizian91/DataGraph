"""Build result tables and write them as CSV / TXT."""
from ..core.model import BAR_ROLES, is_categorical


def xy_values(project, series):
    """Data values of an XY series (fixed values if the series is fixed)."""
    if series.fixed_xy is not None:
        vals = [tuple(p) for p in series.fixed_xy]
    else:
        cal = project.calibration
        vals = [cal.to_data(*p) for p in series.points]
    vals.sort(key=lambda v: (v[0] is None, v[0] if v[0] is not None else 0))
    return vals


def bar_values(project, series):
    """{category_index: {'mean','upper','lower','err_plus','err_minus'}}
    Fixed bars use their frozen values instead of the current calibration."""
    cal = project.calibration
    ax = project.value_axis()
    out = {}
    for ci, roles in series.bars.items():
        d = {}
        fixed = series.fixed_bars.get(ci)
        for r in BAR_ROLES:
            if fixed is not None:
                if r in fixed:
                    d[r] = fixed[r]
            elif r in roles:
                d[r] = cal.value(ax, *roles[r])
        if d.get("mean") is not None:
            if d.get("upper") is not None:
                d["err_plus"] = d["upper"] - d["mean"]
            if d.get("lower") is not None:
                d["err_minus"] = d["mean"] - d["lower"]
        out[ci] = d
    return out


BAR_QUANTITIES = [("mean", "Mean"), ("upper", "Upper error end"), ("lower", "Lower error end"),
                  ("err_plus", "Error +"), ("err_minus", "Error -")]


LAYOUTS = {
    "wide": "Wide – one column per category / curve",
    "long": "Long – one row per bar / point",
    "tidy": "Long, fully melted – one row per value",
}

# column names of the long formats (no spaces, easy to use with pandas)
LONG_QUANTITIES = [("mean", "Mean"), ("upper", "Upper"), ("lower", "Lower"),
                   ("err_plus", "Error_plus"), ("err_minus", "Error_minus")]


def build_table(project, layout="wide"):
    """Return (header, rows) with numbers as floats/None and labels as str.

    layout (categorical charts only): 'wide' (one column per category),
            'long' (one row per bar), 'tidy' (one row per single value).
    Continuous (XY) charts: wide = one X column and one column per curve,
    long/tidy = Category | Series | X | Y (one row per point).
    """
    if is_categorical(project.chart_type):
        n = len(project.categories)
        for s in project.series:
            if s.bars:
                n = max(n, max(s.bars) + 1)
        cats = [project.categories[i] if i < len(project.categories) else f"Cat {i + 1}" for i in range(n)]
        if layout == "long":
            header = ["Category", "Series"] + [label for _, label in LONG_QUANTITIES]
            rows = []
            for i in range(n):  # category order, then series order
                for s in project.series:
                    d = bar_values(project, s).get(i)
                    if d and any(d.get(k) is not None for k, _ in LONG_QUANTITIES):
                        rows.append([cats[i], s.name] + [d.get(k) for k, _ in LONG_QUANTITIES])
            return header, rows
        if layout == "tidy":
            header = ["Category", "Series", "Quantity", "Value"]
            rows = []
            for i in range(n):
                for s in project.series:
                    d = bar_values(project, s).get(i) or {}
                    rows += [[cats[i], s.name, label, d[k]] for k, label in LONG_QUANTITIES
                             if d.get(k) is not None]
            return header, rows
        header = ["Series", "Quantity"] + cats
        rows = []
        for s in project.series:
            vals = bar_values(project, s)
            for key, label in BAR_QUANTITIES:
                row = [s.name, label] + [vals.get(i, {}).get(key) for i in range(n)]
                if key == "mean" or any(v is not None for v in row[2:]):
                    rows.append(row)
        return header, rows
    if layout in ("long", "tidy"):
        return xy_long_table(project)
    return xy_table(project)


def category_name(project, ci):
    if ci is None:
        return ""
    return project.categories[ci] if 0 <= ci < len(project.categories) else f"Cat {ci + 1}"


def curve_label(project, s):
    """Column name of a curve: 'Series' or 'Series (Category)'."""
    cat = category_name(project, s.category)
    return f"{s.name} ({cat})" if cat else s.name


def xy_long_table(project):
    """Continuous data in long format: Category | Series | X | Y (one row per point),
    e.g. for seaborn: hue="Series", style="Category"."""
    order = sorted(range(len(project.series)),
                   key=lambda i: (project.series[i].category is None,
                                  project.series[i].category or 0, i))
    rows = []
    for i in order:
        s = project.series[i]
        cat = category_name(project, s.category)
        rows += [[cat, s.name, x, y] for x, y in xy_values(project, s)]
    return ["Category", "Series", "X", "Y"], rows


def xy_table(project):
    """Continuous data: one X column and one column per curve.

    The X values of all curves are merged (curves without a value at an X stay
    empty). If the curves hardly share X values (e.g. scatter data), the table
    falls back to X/Y column pairs per curve.
    """
    series = [s for s in project.series if s.points or s.fixed_xy]
    data = [(s, [v for v in xy_values(project, s) if v[0] is not None]) for s in series]
    if not data:
        return ["X"] + [curve_label(project, s) for s in project.series], []
    key = lambda x: float(f"{x:.10g}")  # tolerate floating point noise
    grid = sorted({key(x) for _, vals in data for x, _ in vals})
    longest = max(len(vals) for _, vals in data)
    if len(grid) <= 1.5 * longest:
        header = ["X"] + [curve_label(project, s) for s, _ in data]
        cols = [{key(x): y for x, y in vals} for _, vals in data]
        rows = [[x] + [c.get(x) for c in cols] for x in grid]
        return header, rows
    header, cols = [], []
    for s, vals in data:
        header += [f"X_{curve_label(project, s)}", f"Y_{curve_label(project, s)}"]
        cols.append([v[0] for v in vals])
        cols.append([v[1] for v in vals])
    nrows = max(len(c) for c in cols)
    rows = [[c[i] if i < len(c) else None for c in cols] for i in range(nrows)]
    return header, rows


def format_number(v, decimal=".", digits=6, mode="sig"):
    """mode 'dec': fixed number of decimal places, 'sig': significant digits."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)  # counters such as the point number
    if mode == "dec":
        s = f"{v:.{digits}f}"
        if float(s) == 0:
            s = s.lstrip("-")  # no "-0.00"
    else:
        s = f"{v:.{max(digits, 1)}g}"
    return s.replace(".", decimal) if decimal != "." else s


def to_text(header, rows, delimiter=";", decimal=",", digits=6, mode="sig"):
    def esc(s):
        s = str(s)
        if delimiter in s or '"' in s or "\n" in s:
            s = '"' + s.replace('"', '""') + '"'
        return s

    lines = [delimiter.join(esc(h) for h in header)]
    for r in rows:
        lines.append(delimiter.join(esc(format_number(v, decimal, digits, mode)) for v in r))
    return "\n".join(lines) + "\n"


def write_file(path, text):
    # utf-8 with BOM so that Excel recognises the encoding
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write(text)
