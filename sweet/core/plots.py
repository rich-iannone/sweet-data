"""Plots: a histogram, a scatter plot, or a line chart of a sheet's columns, the same in
text, in SVG, and as a PNG.

A `Plot` says what's plotted: its kind, its columns, and (for a histogram) how many bins.
A sheet has one, or none: `P` in the viewer gives it one (as does `Workspace.set_plot`), and
its pipeline keeps it, as a mapping (a file with a plot is version 4)::

    plot:
      kind: scatter
      x: Temp
      y: Ozone

- **histogram**: the values of `x`, counted in bins of the same width: `bins` of them, or
  by default as Sturges' rule has it (and a whole number of whole numbers to a bin, for a
  column of whole numbers or dates).
- **scatter**: a point for each row, at its `x` and its `y`.
- **line**: `y` over `x`, in the order of `x`, or over the rows in order, without one.
  Where rows share an `x`, the line goes through the mean of their `y`.

The columns are numbers, dates, or datetimes, and a row missing a value is left out.

`figure` works out what's drawn of the data: the bars, the points, or the line, the axes
and their ticks, the title, and notes (of rows left out, say). Each form is drawn from the
one figure, so a plot looks the same wherever it's shown: `braille` in text, `svg`, and a
PNG or PDF (the SVG drawn in a browser, in `sweet.core.renderers`)::

    fig = figure(Plot("histogram", "hours"), df)
    braille(fig, width=72, height=20)  # The plot panel, and `sweet run`
    svg(fig)                           # The HTML view, and a saved .svg
    render(fig, "png")                 # The plot panel, as an image (see `renderers`)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from typing import Any

import polars as pl

from .steps import StepError

#: The kinds of plot, and what each is called
KINDS = {"histogram": "histogram", "scatter": "scatter plot", "line": "line chart"}
#: The most points a scatter plot or a line chart draws: of more, it draws one in so many
MAX_POINTS = 5000
#: The most bins a histogram has
MAX_BINS = 100


@dataclass(frozen=True)
class Plot:
    """What's plotted.

    Attributes:
        kind: "histogram", "scatter", or "line".
        x: The column across: a histogram's values, or (for a line chart, if any) what the
            line is over.
        y: The column up (for a scatter plot or a line chart).
        bins: How many bins a histogram has (None: as many as Sturges' rule says).

    Raises:
        StepError: If the kind isn't one, or it hasn't the columns it needs.
    """

    kind: str
    x: str | None = None
    y: str | None = None
    bins: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise StepError(f"A plot is a histogram, a scatter, or a line, not {self.kind!r}")
        if self.kind == "histogram" and (self.x is None or self.y is not None):
            raise StepError("A histogram is of one column, x")
        if self.kind == "scatter" and (self.x is None or self.y is None):
            raise StepError("A scatter plot is of two columns, x and y")
        if self.kind == "line" and self.y is None:
            raise StepError("A line chart is of a column, y (over x, or over the rows)")
        if self.bins is not None:
            if self.kind != "histogram":
                raise StepError(f"Only a histogram has bins, not a {KINDS[self.kind]}")
            if isinstance(self.bins, bool) or not isinstance(self.bins, int):
                raise StepError(f"A histogram's bins are a whole number, not {self.bins!r}")
            if not 1 <= self.bins <= MAX_BINS:
                raise StepError(f"A histogram has from 1 to {MAX_BINS} bins, not {self.bins}")

    @property
    def columns(self) -> list[str]:
        """The columns it's of."""
        return [c for c in (self.x, self.y) if c is not None]

    def describe(self) -> str:
        """What it is, as "a histogram of hours" or "a scatter plot of Ozone against Temp"."""
        if self.kind == "histogram":
            bins = f" in {self.bins} bins" if self.bins else ""
            return f"a histogram of {self.x}{bins}"
        if self.kind == "scatter":
            return f"a scatter plot of {self.y} against {self.x}"
        return f"a line chart of {self.y} over {self.x or 'the rows'}"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        for key in ("x", "y", "bins"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Plot:
        if not isinstance(d, Mapping):
            raise StepError("A plot is a mapping: its kind, and its columns (x and y)")
        extra = [str(k) for k in d if k not in ("kind", "x", "y", "bins")]
        if extra:
            raise StepError(f"A plot has a kind, x, y, and bins, not {', '.join(extra)}")
        if "kind" not in d:
            raise StepError("A plot says its kind: histogram, scatter, or line")
        names = {k: d.get(k) for k in ("x", "y")}
        for key, name in names.items():
            if name is not None and not isinstance(name, str):
                raise StepError(f"A plot's {key} is a column's name, not {name!r}")
        return cls(str(d["kind"]), names["x"], names["y"], d.get("bins"))


# -----------------------------------------------------------------------------
# The columns
# -----------------------------------------------------------------------------


def _scale(name: str, dtype: pl.DataType) -> str:
    """How a column is plotted: as a "number", a "date", or a "datetime"."""
    if dtype.is_numeric():
        return "number"
    if dtype == pl.Date:
        return "date"
    if isinstance(dtype, pl.Datetime):
        return "datetime"
    if dtype == pl.String:
        what = "text"
    elif dtype == pl.Boolean:
        what = "true or false"
    elif isinstance(dtype, (pl.Categorical, pl.Enum)):
        what = "categories"
    elif isinstance(dtype, pl.Duration):
        what = "durations"
    elif dtype == pl.Time:
        what = "times of day"
    else:
        what = f"of type {dtype}"
    raise StepError(f"A plot is of numbers or dates, and {name} is {what}")


def check_plot(plot: Plot, schema: Mapping[str, pl.DataType]) -> dict[str, str]:
    """{column: how it's plotted} for each of the plot's columns.

    Raises:
        StepError: If a column isn't there, or isn't of numbers or dates.
    """
    scales = {}
    for name in plot.columns:
        if name not in schema:
            raise StepError(f"There's no column {name} to plot")
        scales[name] = _scale(name, schema[name])
    return scales


def plottable(schema: Mapping[str, pl.DataType]) -> dict[str, str]:
    """{column: how it's plotted} for each column a plot can be of."""
    found = {}
    for name, dtype in schema.items():
        try:
            found[name] = _scale(name, dtype)
        except StepError:
            pass
    return found


def _numbers(name: str, scale: str) -> pl.Expr:
    """A column as floats: a date as days since 1970, a datetime as microseconds since then
    (by its clock, in its time zone)."""
    column = pl.col(name)
    if scale == "date":
        return column.cast(pl.Int32).cast(pl.Float64)
    if scale == "datetime":
        return column.dt.replace_time_zone(None).dt.epoch("us").cast(pl.Float64)
    return column.cast(pl.Float64)


# -----------------------------------------------------------------------------
# The figure
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Axis:
    """An axis: its label, the values from one end to the other (`lo` to `hi`), and its
    ticks (value, label)."""

    label: str
    lo: float
    hi: float
    ticks: tuple[tuple[float, str], ...]

    def at(self, value: float) -> float:
        """Where `value` is along the axis, from 0 (at `lo`) to 1 (at `hi`)."""
        return (value - self.lo) / (self.hi - self.lo)


@dataclass(frozen=True)
class Figure:
    """What's drawn of a plot: its title, its axes, and its bars (left, right, rows), its
    points, or its line (the points, in order), and notes under it."""

    plot: Plot
    title: str
    x: Axis
    y: Axis
    bars: tuple[tuple[float, float, int], ...] = ()
    points: tuple[tuple[float, float], ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def line(self) -> bool:
        """Whether the points are joined, as a line."""
        return self.plot.kind == "line"


def figure(plot: Plot, frame: pl.DataFrame | pl.LazyFrame) -> Figure:
    """What's drawn of `plot`, of the data in `frame`.

    Raises:
        StepError: If a column isn't there, or isn't of numbers or dates, or there's nothing
            to plot (no row has the values).
    """
    lazy = frame.lazy()
    schema = lazy.collect_schema()
    scales = check_plot(plot, schema)
    picked = {"x": plot.x, "y": plot.y}
    exprs = [_numbers(name, scales[name]).alias(key) for key, name in picked.items() if name]
    values = lazy.select(exprs).collect()
    if plot.kind == "line" and plot.x is None:
        values = values.with_row_index("x", offset=1).with_columns(pl.col("x").cast(pl.Float64))
    total = values.height
    kept = values.filter(pl.all_horizontal(pl.all().is_finite()))
    if kept.height == 0 and total == 0:
        raise StepError("There's nothing to plot: the sheet has no rows")
    if kept.height == 0:
        names = " and ".join(plot.columns)
        raise StepError(f"There's nothing to plot: no row has a value of {names}")
    notes = []
    if kept.height < total:
        out = total - kept.height
        notes.append(f"{out:,} row{'s' * (out != 1)} missing a value {_are(out)} left out")
    if plot.kind == "histogram":
        whole = scales[plot.x] == "date" or schema[plot.x].is_integer()
        return _histogram(plot, kept["x"], scales[plot.x], whole, notes)
    x_scale = scales.get(plot.x, "number") if plot.x else "number"
    return _points(plot, kept, x_scale, scales[plot.y], notes)


def _are(n: int) -> str:
    return "is" if n == 1 else "are"


def _histogram(plot: Plot, xs: pl.Series, scale: str, whole: bool, notes: list[str]) -> Figure:
    lo, hi = float(xs.min()), float(xs.max())
    n = xs.len()
    if plot.bins is None and whole:
        # A whole number of whole numbers to a bin, each in the middle of one
        width = float(max(1, math.ceil((hi - lo + 1) / _sturges(n))))
        start, bins = lo - 0.5, math.ceil((hi - lo + 1) / width)
    else:
        bins = plot.bins or _sturges(n)
        if hi == lo:
            lo, hi = lo - 0.5, hi + 0.5
        start, width = lo, (hi - lo) / bins
    edges = [start + i * width for i in range(bins + 1)]
    index = ((xs - start) / width).floor().clip(0, bins - 1).cast(pl.Int64)
    counts = dict(index.value_counts().iter_rows())
    bars = tuple((edges[i], edges[i + 1], int(counts.get(i, 0))) for i in range(bins))
    peak = max(count for _, _, count in bars)
    x = Axis(plot.x, edges[0], edges[-1], _ticks(edges[0], edges[-1], scale, 6))
    y = Axis("rows", 0.0, peak * 1.05 or 1.0, _number_ticks(0.0, peak * 1.05 or 1.0, 5, True))
    return Figure(plot, f"Histogram of {plot.x}", x, y, bars=bars, notes=tuple(notes))


def _sturges(n: int) -> int:
    """How many bins Sturges' rule gives `n` values."""
    return min(MAX_BINS, math.ceil(math.log2(max(n, 1))) + 1)


def _points(plot: Plot, kept: pl.DataFrame, x_scale: str, y_scale: str, notes: list[str]) -> Figure:
    title = f"Scatter plot of {plot.y} against {plot.x}"
    y_label = plot.y
    if plot.kind == "line":
        mean = kept.group_by("x").agg(pl.col("y").mean()).sort("x")
        if mean.height < kept.height:
            y_label = f"mean {plot.y}"
        title = f"Line chart of {y_label} over {plot.x or 'the rows'}"
        kept = mean
    x_lo, x_hi = _widen(float(kept["x"].min()), float(kept["x"].max()), x_scale)
    y_lo, y_hi = _widen(float(kept["y"].min()), float(kept["y"].max()), y_scale)
    if plot.kind == "scatter":
        x_lo, x_hi = _pad(x_lo, x_hi)
    y_lo, y_hi = _pad(y_lo, y_hi)
    n = kept.height
    if n > MAX_POINTS:
        every = math.ceil(n / MAX_POINTS)
        last = kept.tail(1)
        kept = kept.gather_every(every)
        if plot.kind == "line" and (n - 1) % every:
            kept = pl.concat([kept, last])  # (A line goes all the way)
        notes.append(f"{kept.height:,} of the {n:,} points are drawn (one in {every})")
    x = Axis(plot.x or "row", x_lo, x_hi, _ticks(x_lo, x_hi, x_scale, 6, whole=plot.x is None))
    y = Axis(y_label, y_lo, y_hi, _ticks(y_lo, y_hi, y_scale, 5))
    points = tuple(zip(kept["x"].to_list(), kept["y"].to_list(), strict=True))
    return Figure(plot, title, x, y, points=points, notes=tuple(notes))


#: A unit of time, in the units its scale counts in (days for a date, microseconds else)
_ONE = {"number": 1.0, "date": 1.0, "datetime": 3_600_000_000.0}


def _widen(lo: float, hi: float, scale: str) -> tuple[float, float]:
    """An axis from `lo` to `hi`, or around one value (an hour, a day, or so)."""
    if hi > lo:
        return lo, hi
    half = _ONE[scale] if scale != "number" else max(abs(lo) * 0.05, 0.5)
    return lo - half, hi + half


def _pad(lo: float, hi: float) -> tuple[float, float]:
    """An axis a little wider than its values, so none is on its edge."""
    room = (hi - lo) * 0.05
    return lo - room, hi + room


# -----------------------------------------------------------------------------
# Ticks
# -----------------------------------------------------------------------------


def _ticks(
    lo: float, hi: float, scale: str, count: int, whole: bool = False
) -> tuple[tuple[float, str], ...]:
    if scale == "number":
        return _number_ticks(lo, hi, count, whole)
    return _time_ticks(lo, hi, scale, count)


def _number_ticks(
    lo: float, hi: float, count: int, whole: bool = False
) -> tuple[tuple[float, str], ...]:
    """About `count` ticks from `lo` to `hi`, a round number apart: 1, 2, or 5 times a power
    of ten (and a whole number, with `whole`)."""
    step = _nearest(
        (hi - lo) / max(count, 1), [m * 10.0**p for p in range(-12, 16) for m in (1, 2, 5)]
    )
    if whole:
        step = max(step, 1.0)
    first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    big = max(abs(lo), abs(hi))
    unit, suffix = next(
        ((u, s) for u, s in ((1e12, "T"), (1e9, "B"), (1e6, "M")) if big >= u), (1.0, "")
    )
    places = _places(step / unit)
    ticks = []
    for k in range(first, last + 1):
        value = k * step
        shown = 0.0 if abs(value) < step * 1e-9 else value / unit
        text = f"{shown:,.{places}f}" if abs(shown) >= 10_000 else f"{shown:.{places}f}"
        ticks.append((value, text + suffix))
    return tuple(ticks)


def _nearest(raw: float, steps: list[float]) -> float:
    """The step nearest `raw`, by their ratio."""
    return min(steps, key=lambda step: abs(math.log(step / raw))) if raw > 0 else steps[0]


def _places(step: float) -> int:
    """The decimal places a number `step` apart from the next needs."""
    for places in range(12):
        if abs(round(step, places) - step) <= step * 1e-6:
            return places
    return 12


_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
#: The steps between time ticks: (unit, how many), shortest first
_TIME_STEPS = [
    *(("second", n) for n in (1, 2, 5, 10, 15, 30)),
    *(("minute", n) for n in (1, 2, 5, 10, 15, 30)),
    *(("hour", n) for n in (1, 2, 3, 6, 12)),
    ("day", 1), ("day", 2), ("day", 7), ("day", 14),
    *(("month", n) for n in (1, 2, 3, 6)),
    *(("year", m * 10**p) for p in range(4) for m in (1, 2, 5)),
]  # fmt: skip
_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "month": 2_629_746,
            "year": 31_556_952}  # fmt: skip
_EPOCH = datetime(1970, 1, 1)
_MONDAY = datetime(1970, 1, 5)


def _time_ticks(lo: float, hi: float, scale: str, count: int) -> tuple[tuple[float, str], ...]:
    """About `count` ticks from `lo` to `hi` (days, for a date, or microseconds), a round
    time apart: so many seconds, minutes, hours, days, weeks, months, or years."""
    per_second = 1 / 86400 if scale == "date" else 1e6
    span = (hi - lo) / per_second
    steps = [s for s in _TIME_STEPS if scale == "datetime" or _SECONDS[s[0]] >= 86400]
    seconds = _nearest(span / max(count, 1), [_SECONDS[unit] * n for unit, n in steps])
    unit, n = next(s for s in steps if _SECONDS[s[0]] * s[1] == seconds)
    one = timedelta(days=1) if scale == "date" else timedelta(microseconds=1)
    ticks, before = [], None
    for t in _times(_EPOCH + lo * one, _EPOCH + hi * one, unit, n):
        ticks.append(((t - _EPOCH) / one, _time_label(t, unit, before)))
        before = t
    return tuple(ticks)


def _times(start: datetime, end: datetime, unit: str, n: int) -> list[datetime]:
    """The times from `start` to `end` that are a round `n` units apart."""
    times = []
    if unit == "year":
        year = start.year if start == datetime(start.year, 1, 1) else start.year + 1
        year += -year % n
        while year <= end.year and year <= 9999:
            times.append(datetime(year, 1, 1))
            year += n
        return times
    if unit == "month":
        at = datetime(start.year, start.month, 1)
        if at < start:
            at = _months_on(at, 1)
        while (at.month - 1) % n:
            at = _months_on(at, 1)
        while at <= end:
            times.append(at)
            at = _months_on(at, n)
        return times
    step = timedelta(seconds=_SECONDS[unit] * n)
    # (A week, or two, from a Monday: 5 January 1970 was one)
    since = _MONDAY if unit == "day" and n in (7, 14) else _EPOCH
    at = since + math.ceil((start - since) / step) * step
    while at <= end:
        times.append(at)
        at += step
    return times


def _months_on(t: datetime, months: int) -> datetime:
    index = t.year * 12 + t.month - 1 + months
    return datetime(index // 12, index % 12 + 1, 1)


def _time_label(t: datetime, unit: str, before: datetime | None) -> str:
    """A time tick's label, with its year (or day) where it's the first or a new one."""
    new_year = before is None or before.year != t.year
    if unit == "year":
        return str(t.year)
    if unit == "month":
        return f"{_MONTHS[t.month - 1]} {t.year}" if new_year else _MONTHS[t.month - 1]
    day = f"{_MONTHS[t.month - 1]} {t.day}"
    if unit == "day":
        return f"{day}, {t.year}" if new_year else day
    clock = t.strftime("%H:%M:%S" if unit == "second" else "%H:%M")
    new_day = before is None or before.date() != t.date()
    return f"{day} {clock}" if new_day else clock


# -----------------------------------------------------------------------------
# In text, in braille
# -----------------------------------------------------------------------------

#: The braille dot at each (row, column) of a cell's four rows and two columns
_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


class _Canvas:
    """Cells of braille, `columns` × `rows`, each two dots wide and four tall."""

    def __init__(self, columns: int, rows: int) -> None:
        self.columns, self.rows = columns, rows
        self.cells = [[0] * columns for _ in range(rows)]

    def dot(self, x: int, y: int) -> None:
        if 0 <= x < self.columns * 2 and 0 <= y < self.rows * 4:
            self.cells[y // 4][x // 2] |= _DOTS[y % 4][x % 2]

    def line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """The dots from one to the other (Bresenham's)."""
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x1 > x0 else -1), (1 if y1 > y0 else -1)
        error = dx + dy
        while True:
            self.dot(x0, y0)
            if x0 == x1 and y0 == y1:
                return
            twice = 2 * error
            if twice >= dy:
                error, x0 = error + dy, x0 + sx
            if twice <= dx:
                error, y0 = error + dx, y0 + sy

    def text(self, row: int) -> str:
        return "".join(chr(0x2800 + c) if c else " " for c in self.cells[row])


def braille(fig: Figure, width: int = 72, height: int = 20) -> str:
    """The figure in text, `width` columns wide and about `height` lines tall: its bars,
    points, or line in braille (each character two dots wide and four tall), on axes drawn
    with box drawing, with the ticks' labels, the title, and the notes."""
    gutter = max((len(label) for _, label in fig.y.ticks), default=1)
    columns = max(width - gutter - 2, 8)
    rows = max(height - 5 - len(fig.notes), 3)
    canvas = _Canvas(columns, rows)
    across, up = columns * 2, rows * 4

    def px(value: float) -> int:
        return round(min(max(fig.x.at(value), 0.0), 1.0) * (across - 1))

    def py(value: float) -> int:
        return round((1 - min(max(fig.y.at(value), 0.0), 1.0)) * (up - 1))

    for left, right, count in fig.bars:
        if not count:
            continue
        start, end = round(fig.x.at(left) * across), round(fig.x.at(right) * across)
        end = max(end - (end - start >= 3), start + 1)  # (A gap between bars, where there's room)
        for x in range(start, end):
            for y in range(min(py(count), up - 1), up):
                canvas.dot(x, y)
    dots = [(px(x), py(y)) for x, y in fig.points]
    for (x0, y0), (x1, y1) in zip(dots, dots[1:]) if fig.line else ():
        canvas.line(x0, y0, x1, y1)
    for x, y in dots if not fig.line or len(dots) == 1 else ():
        canvas.dot(x, y)

    # (Every tick's label, or every second's, ..., so there's a line between each two)
    marks = [(py(value) // 4, label) for value, label in fig.y.ticks]
    every = next((k for k in range(1, len(marks) + 1) if _apart(marks[::k])), len(marks) or 1)
    labels = dict(marks[::every])
    lines = [_cut(fig.title, width), _cut(fig.y.label, width)]
    for row in range(rows):
        label = labels.get(row)
        axis = "┤" if label is not None else "│"
        lines.append(f"{label or '':>{gutter}} {axis}{canvas.text(row)}".rstrip())
    left = gutter + 2  # (Where the plot starts)
    ticks = _spaced([(left + px(value) // 2, label) for value, label in fig.x.ticks], width)
    axis = ["─"] * columns
    for at, _, _ in ticks:
        axis[at - left] = "┬"
    lines.append(" " * (gutter + 1) + "└" + "".join(axis))
    under = [" "] * width
    for _, label, start in ticks:
        start = round(start)
        under[start : start + len(label)] = label
    lines.append("".join(under).rstrip())
    label = _cut(fig.x.label, columns)
    lines.append((" " * (left + (columns - len(label)) // 2) + label).rstrip())
    lines += [_cut(note, width) for note in fig.notes]
    return "\n".join(lines)


def _apart(marks: list[tuple[int, str]]) -> bool:
    return all(abs(a[0] - b[0]) >= 2 for a, b in zip(marks, marks[1:]))


def _cut(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 1, 0)] + "…"


def _spaced(
    ticks: list[tuple[Any, str]], width: float, char: float = 1, gap: float = 2
) -> list[tuple[Any, str, float]]:
    """Every tick (at, label), or every second (or third, ...), so their labels don't touch,
    with where each label starts: centered on its tick, but within `width` (labels are `char`
    wide a character, and `gap` apart at least)."""
    for every in range(1, len(ticks) + 1):
        kept, end = [], -gap
        for at, label in ticks[::every]:
            size = len(label) * char
            start = min(max(at - size // 2 if char == 1 else at - size / 2, 0), width - size)
            if start < end + gap:
                break
            kept.append((at, label, start))
            end = start + size
        else:
            return kept
    return []


# -----------------------------------------------------------------------------
# In SVG
# -----------------------------------------------------------------------------

#: The SVG's size, in CSS pixels
SVG_WIDTH, SVG_HEIGHT = 640, 400
#: Its font: one that's on most systems, and much the same where it's another
FONT = 'Helvetica, Arial, "Liberation Sans", sans-serif'
#: Its colors: the text, the ticks' labels and the notes, the grid, the axes, and the marks
INK, MUTED, GRID, AXIS, MARK = "#1f2328", "#57606a", "#e6e9ed", "#8c959f", "#4c78a8"
#: The width of a character of the ticks' labels, about, in CSS pixels
_CHAR = 6.4


def _frame(fig: Figure) -> tuple[int, int, int, int]:
    """Where the figure's plot is in its SVG, between its axes: their left, top, right, and
    bottom, in CSS pixels (the title, the ticks' labels, and the notes are outside it)."""
    gutter = max((len(label) for _, label in fig.y.ticks), default=1) * _CHAR
    return round(34 + gutter), 48, SVG_WIDTH - 24, SVG_HEIGHT - 50 - 15 * len(fig.notes)


def svg(fig: Figure) -> str:
    """The figure as SVG, 640 × 400 CSS pixels, on white (as it's published)."""
    width, height = SVG_WIDTH, SVG_HEIGHT
    x0, y0, x1, y1 = _frame(fig)

    def X(value: float) -> float:
        return x0 + fig.x.at(value) * (x1 - x0)

    def Y(value: float) -> float:
        return y1 - fig.y.at(value) * (y1 - y0)

    title = escape(fig.title)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family=\'{FONT}\' role="img" '
        f'aria-label="{title}">',
        f"<title>{title}</title>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{x0}" y="28" font-size="15" font-weight="bold" fill="{INK}">'
        f"{escape(_cut(fig.title, 80))}</text>",
    ]
    # The grid, then the marks over it, then the axes, their ticks, and their labels
    for value, _ in fig.y.ticks:
        out.append(_line(x0, Y(value), x1, Y(value), GRID))
    if not fig.bars:
        for value, _ in fig.x.ticks:
            out.append(_line(X(value), y0, X(value), y1, GRID))
    for left, right, count in fig.bars:
        if count:
            x, w = X(left), X(right) - X(left)
            if w > 3:
                x, w = x + 0.5, w - 1  # (A gap between bars)
            out.append(f'<rect x="{_n(x)}" y="{_n(Y(count))}" width="{_n(w)}" '
                       f'height="{_n(y1 - Y(count))}" fill="{MARK}"/>')  # fmt: skip
    if fig.line and len(fig.points) > 1:
        path = " ".join(f"{_n(X(x))},{_n(Y(y))}" for x, y in fig.points)
        out.append(f'<polyline points="{path}" fill="none" stroke="{MARK}" stroke-width="2" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')  # fmt: skip
    else:
        r = 2.5 if len(fig.points) <= 1000 else 1.5
        for x, y in fig.points:
            out.append(f'<circle cx="{_n(X(x))}" cy="{_n(Y(y))}" r="{r}" fill="{MARK}" '
                       'fill-opacity="0.65"/>')  # fmt: skip
    out.append(_line(x0, y1, x1, y1, AXIS))
    out.append(_line(x0, y0, x0, y1, AXIS))
    for x, label, start in _spaced([(X(v), label) for v, label in fig.x.ticks], width, _CHAR, 8):
        out.append(_line(x, y1, x, y1 + 4, AXIS))
        out.append(_text(start + len(label) * _CHAR / 2, y1 + 17, label, 11, MUTED, "middle"))
    for value, label in fig.y.ticks:
        out.append(_line(x0 - 4, Y(value), x0, Y(value), AXIS))
        out.append(_text(x0 - 7, Y(value) + 4, label, 11, MUTED, "end"))
    out.append(_text((x0 + x1) / 2, y1 + 38, fig.x.label, 12, INK, "middle"))
    middle = (y0 + y1) / 2
    out.append(f'<text transform="translate(16 {_n(middle)}) rotate(-90)" font-size="12" '
               f'fill="{INK}" text-anchor="middle">{escape(fig.y.label)}</text>')  # fmt: skip
    for i, note in enumerate(fig.notes):
        out.append(_text(x0, height - 12 - 15 * (len(fig.notes) - 1 - i), note, 11, MUTED))
    out.append("</svg>")
    return "\n".join(out)


def _n(value: float) -> str:
    """A coordinate, to two places (and no more than it needs)."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _line(x0: float, y0: float, x1: float, y1: float, color: str) -> str:
    return (f'<line x1="{_n(x0)}" y1="{_n(y0)}" x2="{_n(x1)}" y2="{_n(y1)}" '
            f'stroke="{color}" stroke-width="1"/>')  # fmt: skip


def _text(x: float, y: float, text: str, size: int, color: str, anchor: str = "start") -> str:
    align = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return (f'<text x="{_n(x)}" y="{_n(y)}" font-size="{size}" fill="{color}"{align}>'
            f"{escape(text)}</text>")  # fmt: skip


def page(fig: Figure) -> str:
    """The figure's SVG in a page of its own (to save as .html, or draw in a browser)."""
    return (
        '<!doctype html>\n<html><head><meta charset="utf-8">'
        f"<title>{escape(fig.title)}</title></head>\n"
        f'<body style="margin:0;background:#ffffff">\n{svg(fig)}\n</body></html>\n'
    )


#: Each form a figure's drawn in here, by its renderer's name (`renderers` adds the PNG
#: and the PDF, drawn in a browser)
DRAWN: dict[str, Callable[..., str]] = {"text": braille, "svg": svg, "html": page}
