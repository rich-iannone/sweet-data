"""DataView: a virtualized grid over a `TableView`.

Only the visible rows are rendered, and rows are fetched in chunks on demand
(in worker threads for lazy data), so the size of the data doesn't matter.
The header shows each column's name, type, null share, and a sparkline of
its distribution.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import polars as pl
from rich.segment import Segment
from rich.style import Style
from textual.binding import Binding
from textual.events import Click, Resize
from textual.geometry import Size
from textual.message import Message
from textual.reactive import reactive
from textual.scroll_view import ScrollView
from textual.strip import Strip

from ...core.diff import STATUS, changed_column, old_column
from ...core.find import matches_in
from ...core.stats import column_kind
from ...core.view import ROW_ID, TableView

HEADER_LINES = 4
MIN_WIDTH = 4
MAX_WIDTH = 32
SEPARATOR = " │ "

_SHORT_TYPES = {
    "Int8": "i8", "Int16": "i16", "Int32": "i32", "Int64": "i64", "Int128": "i128",
    "UInt8": "u8", "UInt16": "u16", "UInt32": "u32", "UInt64": "u64", "UInt128": "u128",
    "Float32": "f32", "Float64": "f64", "String": "str", "Boolean": "bool",
    "Date": "date", "Time": "time", "Categorical": "cat", "Null": "null",
}  # fmt: skip


def short_type(dtype: pl.DataType) -> str:
    """Compact dtype label, e.g. Int64 -> i64, Datetime(us) -> datetime."""
    name = dtype.base_type().__name__ if hasattr(dtype, "base_type") else str(dtype)
    return _SHORT_TYPES.get(name, name.lower())


def share(fraction: float) -> str:
    """A fraction as a whole percentage, which reads 0% or 100% only if it is."""
    percent = round(fraction * 100)
    if 0 < fraction < 1:
        percent = min(max(percent, 1), 99)
    return f"{percent}%"


def format_value(value: Any) -> str:
    """Render a cell value as display text."""
    if value is None:
        return "∅"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "∞" if value > 0 else "-∞"
        return format(value, ".10g")
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, str):
        return value.replace("\r\n", "↵").replace("\n", "↵").replace("\t", "→")
    return str(value)


def float_decimals(values: list[Any], cap: int = 6) -> int | None:
    """Decimal places that line up a float column's values on the point (1 to `cap`).

    None when fixed places would hide values (very large or very small numbers),
    which then keep `format_value`'s shortest form.
    """
    decimals = None
    for value in values:
        if not isinstance(value, float) or not math.isfinite(value):
            continue
        size = abs(value)
        if size >= 1e15 or 0 < size < 10**-cap:
            return None
        text = f"{value:.{cap}f}".rstrip("0")
        decimals = max(decimals or 1, len(text) - text.index(".") - 1)
    return decimals


def format_cell(value: Any, decimals: int | None = None) -> str:
    """A cell's display text: floats get `decimals` places (if given) so a column aligns."""
    if decimals is not None and isinstance(value, float) and math.isfinite(value):
        return f"{value:.{decimals}f}"
    return format_value(value)


def _fit(text: str, width: int, right: bool) -> str:
    if len(text) > width:
        return text[: max(width - 1, 0)] + "…"
    return text.rjust(width) if right else text.ljust(width)


def _fit_cut(text: str, width: int, right: bool, cut: tuple[int, int] = (0, 0)) -> str:
    """`_fit` for a column the grid's edges cut by `cut` (left, right) cells: the text
    is fitted to the part on screen, so a value that doesn't fit shows "…" there."""
    cut_left, cut_right = cut
    shown = width - cut_left - cut_right
    if shown <= 0 or not (cut_left or cut_right):
        return _fit(text, width, right)
    if len(text) > shown and cut_left and not cut_right:
        fitted = "…" + text[len(text) - shown + 1 :]
    else:
        fitted = _fit(text, shown, right)
    return " " * cut_left + fitted + " " * cut_right


class DataView(ScrollView, can_focus=True):
    """A keyboard- and mouse-driven virtual grid."""

    COMPONENT_CLASSES = {
        "dataview--header",
        "dataview--header-current",
        "dataview--type",
        "dataview--spark",
        "dataview--rule",
        "dataview--gutter",
        "dataview--cursor",
        "dataview--cursor-row",
        "dataview--null",
        "dataview--pending",
        "dataview--removed",
        "dataview--added",
        "dataview--changed",
        "dataview--header-added",
        "dataview--header-removed",
        "dataview--selection",
        "dataview--match",
        "dataview--badge",
    }

    DEFAULT_CSS = """
    DataView {
        background: $surface;
        scrollbar-size: 1 1;
    }
    DataView > .dataview--header { text-style: bold; color: $text; }
    DataView > .dataview--header-current { text-style: bold reverse; color: $accent; }
    DataView > .dataview--type { color: $text-muted; }
    DataView > .dataview--spark { color: $accent; }
    DataView > .dataview--rule { color: $panel-lighten-2; }
    DataView > .dataview--gutter { color: $text-muted; }
    DataView > .dataview--cursor { background: $accent; color: $text; text-style: bold; }
    DataView > .dataview--cursor-row { background: $boost; }
    DataView > .dataview--null { color: $text-disabled; }
    DataView > .dataview--pending { color: $text-disabled; }
    DataView > .dataview--removed { color: $error; text-style: strike; }
    DataView > .dataview--added { color: $success; }
    DataView > .dataview--changed { background: $warning 35%; color: $text; text-style: bold; }
    DataView > .dataview--header-added { color: $success; text-style: bold underline; }
    DataView > .dataview--header-removed { color: $error; text-style: bold strike; }
    DataView > .dataview--selection { background: $accent 30%; }
    DataView > .dataview--match { background: $primary 60%; color: $text; }
    DataView > .dataview--badge { color: $warning; text-style: bold; }
    """

    BINDINGS = [
        Binding("up,k", "cursor(-1, 0)", "Up", show=False),
        Binding("down,j", "cursor(1, 0)", "Down", show=False),
        Binding("left,h", "cursor(0, -1)", "Left", show=False),
        Binding("right,l", "cursor(0, 1)", "Right", show=False),
        Binding("pageup", "page(-1)", "Page up", show=False),
        Binding("pagedown", "page(1)", "Page down", show=False),
        Binding("home", "first_column", "First column", show=False),
        Binding("end", "last_column", "Last column", show=False),
        Binding("ctrl+home,g", "top", "Top", show=False),
        Binding("ctrl+end,G", "bottom", "Bottom", show=False),
        Binding("shift+up", "extend(-1, 0)", "Select up", show=False),
        Binding("shift+down", "extend(1, 0)", "Select down", show=False),
        Binding("shift+left", "extend(0, -1)", "Select left", show=False),
        Binding("shift+right", "extend(0, 1)", "Select right", show=False),
    ]

    cursor_row: reactive[int] = reactive(0, always_update=True, repaint=False)
    cursor_column: reactive[int] = reactive(0, always_update=True, repaint=False)

    class CursorMoved(Message):
        """The cursor moved to (`row`, `column`) of the view."""

        def __init__(self, data_view: DataView, row: int, column: int) -> None:
            super().__init__()
            self.data_view = data_view
            self.row = row
            self.column = column

    class RowsLoaded(Message):
        """Rows arrived from a background fetch (anything showing them may update)."""

    class CellActivated(Message):
        """A cell was activated (double-clicked)."""

        def __init__(self, data_view: DataView, row: int, column: int) -> None:
            super().__init__()
            self.data_view = data_view
            self.row = row
            self.column = column

    class HeaderActivated(Message):
        """A column header was activated (double-clicked)."""

        def __init__(self, data_view: DataView, column: str) -> None:
            super().__init__()
            self.data_view = data_view
            self.column = column

    #: Highlight colors agents may use, mapped to backgrounds
    HIGHLIGHT_COLORS = {
        "yellow": "#5c5000",
        "red": "#5c1a1a",
        "green": "#1a4d1a",
        "blue": "#1a2f5c",
        "magenta": "#4d1a4d",
        "cyan": "#0f4a4a",
    }

    def __init__(self, view: TableView | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Callables supplied by the app: highlights for (row id, column), and a
        # badge for a column header (e.g. "🔒" for columns masked from agents)
        self.highlight_lookup: Any = None
        self.column_badge: Any = None
        self.anchor: tuple[int, int] | None = None  # Selection anchor (row, column)
        self.view: TableView | None = None
        self._columns: list[str] = []
        self._dtypes: list[pl.DataType] = []
        self._widths: list[int] = []
        self._decimals: list[int | None] = []  # Decimal places of float columns
        self._offsets: list[int] = []  # Start x of each column within the columns area
        self._pending: set[tuple[int, int]] = set()  # (version, chunk) being fetched
        self._rows_hint = 0  # Rows known to exist (before the full count is known)
        self._widths_version = -1
        # A search's matches: {column: match_expr}, and the matches found per chunk
        self._find: dict[str, pl.Expr] | None = None
        self._found: dict[tuple[int, int], dict[str, set[int]]] = {}
        if view is not None:
            self.set_view(view)

    # -- public API ----------------------------------------------------------------

    def set_view(self, view: TableView) -> None:
        """Show `view`, resetting the cursor, selection, and scroll position."""
        self.view = view
        self._rows_hint = 0
        self.cursor_row = 0
        self.cursor_column = 0
        self.anchor = None
        self.scroll_to(0, 0, animate=False)
        self.reload()

    def reload(self) -> None:
        """Re-read the view's schema and size (call after the data or sort changes)."""
        if self.view is None:
            return
        schema = self.view.schema
        self._columns = [c for c in schema.names() if not c.startswith("__sweet_")]
        self._dtypes = [schema[c] for c in self._columns]
        self._pending.clear()
        if not self.view.is_lazy:
            self.view.row_count()
        # Rows may already be cached (e.g. when switching back to a sheet)
        sample = self.view.cached_chunk(0)
        self._compute_widths(sample=sample)
        self._widths_version = self.view.version if sample is not None else -1
        self._update_virtual_size()
        self.cursor_row = min(self.cursor_row, max(self.total_rows - 1, 0))
        self.cursor_column = min(self.cursor_column, max(len(self._columns) - 1, 0))
        self.refresh()

    def set_find(self, exprs: dict[str, pl.Expr] | None) -> None:
        """Mark the cells a search matches (`exprs` maps columns to `match_expr`s), or
        none."""
        self._find = exprs or None
        self._found = {}
        self.refresh()

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def total_rows(self) -> int:
        """Rows in the view (a lower bound until the count is known)."""
        if self.view is None:
            return 0
        known = self.view.known_row_count
        return known if known is not None else self._rows_hint

    @property
    def current_column(self) -> str | None:
        return self._columns[self.cursor_column] if self._columns else None

    def current_row(self) -> dict[str, Any] | None:
        """The row under the cursor (from cache), including `ROW_ID`."""
        return self._row(self.cursor_row)

    def current_value(self) -> Any:
        row = self.current_row()
        column = self.current_column
        return None if row is None or column is None else row.get(column)

    def move_cursor(
        self, row: int | None = None, column: int | str | None = None, *, extend: bool = False
    ) -> None:
        """Move the cursor (column by index or name) and scroll it into view.

        With `extend`, grow the selection from its anchor instead of clearing it.
        """
        if extend and self.anchor is None:
            self.anchor = (self.cursor_row, self.cursor_column)
        elif not extend:
            self.anchor = None
        if isinstance(column, str):
            column = self._columns.index(column)
        if row is not None:
            limit = self.total_rows - 1 if self.total_rows else 0
            self.cursor_row = max(0, min(row, limit))
        if column is not None:
            self.cursor_column = max(0, min(column, len(self._columns) - 1))
        self._scroll_cursor_into_view()
        self.refresh()
        self.post_message(self.CursorMoved(self, self.cursor_row, self.cursor_column))

    @property
    def selection(self) -> tuple[int, int, int, int]:
        """(first row, last row, first column, last column), inclusive; the cursor if no range."""
        if self.anchor is None:
            return (self.cursor_row, self.cursor_row, self.cursor_column, self.cursor_column)
        r0, c0 = self.anchor
        return (
            min(r0, self.cursor_row),
            max(r0, self.cursor_row),
            min(c0, self.cursor_column),
            max(c0, self.cursor_column),
        )

    def _selected(self, row: int, column: int) -> bool:
        if self.anchor is None:
            return False
        r0, r1, c0, c1 = self.selection
        return r0 <= row <= r1 and c0 <= column <= c1

    def visible_window(self) -> list[dict[str, Any]]:
        """The rows currently on screen (from cache), for agents' screen view."""
        if self.view is None:
            return []
        first = int(self.scroll_y)
        count = max(self._viewport.height - HEADER_LINES, 0)
        rows = []
        for index in range(first, min(first + count, self.total_rows)):
            row = self.view.row(index)
            if row is not None:
                rows.append(
                    {k: v for k, v in row.items() if not k.startswith("__sweet_") or k == ROW_ID}
                )
        return rows

    def state(self) -> dict[str, Any]:
        """A structured description of what's on screen (for agents and tests)."""
        first = int(self.scroll_y)
        visible = max(self._viewport.height - HEADER_LINES, 0)
        return {
            "columns": self.columns,
            "total_rows": self.total_rows,
            "row_count_known": self.view is not None and self.view.known_row_count is not None,
            "cursor": {"row": self.cursor_row, "column": self.current_column},
            "visible_rows": [first, min(first + visible, self.total_rows)],
            "sort": [
                {"column": c, "descending": d} for c, d in (self.view.sort if self.view else [])
            ],
        }

    # -- geometry ----------------------------------------------------------------

    @property
    def _viewport(self) -> Size:
        """The size of the area cells show in (`size` includes the scrollbars)."""
        return self.scrollable_content_region.size

    @property
    def gutter_width(self) -> int:
        return len(f"{max(self.total_rows, 1):,}") + 2

    def _compute_widths(self, sample: pl.DataFrame | None) -> None:
        widths, decimals = [], []
        for name, dtype in zip(self._columns, self._dtypes):
            width = max(len(name) + 2, len(short_type(dtype)) + 9, MIN_WIDTH)
            places = None
            if sample is not None and name in sample.columns and sample.height:
                values = sample[name].head(200).to_list()
                places = float_decimals(values) if dtype.is_float() else None
                width = max(width, max(len(format_cell(v, places)) for v in values))
            widths.append(min(width, MAX_WIDTH))
            decimals.append(places)
        self._widths = widths
        self._decimals = decimals
        offsets, x = [], 0
        for w in widths:
            offsets.append(x)
            x += w + len(SEPARATOR)
        self._offsets = offsets

    def _update_virtual_size(self) -> None:
        columns_width = (self._offsets[-1] + self._widths[-1]) if self._widths else 0
        self.virtual_size = Size(
            self.gutter_width + columns_width + 1, HEADER_LINES + max(self.total_rows, 1)
        )

    def _scroll_cursor_into_view(self) -> None:
        body = max(self._viewport.height - HEADER_LINES, 1)
        y = self.scroll_y
        if self.cursor_row < y:
            y = self.cursor_row
        elif self.cursor_row >= y + body:
            y = self.cursor_row - body + 1
        x = self.scroll_x
        if self._widths:
            area = max(self._viewport.width - self.gutter_width, 1)
            column = self.cursor_column
            left = self._offsets[column]
            right = left + self._widths[column]
            if right - left > area:
                # Wider than the grid: show the end the values are aligned to
                numeric = column_kind(self._dtypes[column]) == "numeric"
                x = right - area if numeric else left
            elif left < x:
                x = left
            elif right > x + area:
                # Scroll by whole columns, so the leftmost one isn't cut
                x = next(o for o in self._offsets[: column + 1] if o >= right - area)
        self.scroll_to(x, y, animate=False)

    # -- data access --------------------------------------------------------------

    def _row(self, index: int) -> dict[str, Any] | None:
        if self.view is None or index < 0:
            return None
        row = self.view.row(index)
        if row is not None:
            return row
        chunk = index // self.view.chunk_size
        if not self.view.is_lazy:
            try:
                self.view.load_chunk(chunk)
            except Exception:
                return None
            self._after_chunk(chunk, self.view.version, refresh=False)
            return self.view.row(index)
        key = (self.view.version, chunk)
        if key not in self._pending:
            self._pending.add(key)
            self.run_worker(
                lambda: self._fetch_chunk(*key), thread=True, group="chunks", exit_on_error=False
            )
        return None

    def _prefetch(self) -> None:
        """Once the rows on screen are loaded, start loading those a page above and two
        below (lazy views), so paging and scrolling seldom wait for them."""
        view = self.view
        if view is None or not view.is_lazy or not self.total_rows:
            return
        page = max(self._viewport.height - HEADER_LINES, 1)
        top = int(self.scroll_y)
        bottom = min(top + page, self.total_rows) - 1
        if view.row(top) is None or view.row(bottom) is None:
            return  # (They'd slow those down; `_after_chunk` comes back here)
        known = view.known_row_count
        for index in (top - page, top + 3 * page - 1):
            if known is None or index < known:
                self._row(index)

    def _fetch_chunk(self, version: int, chunk: int) -> None:
        view = self.view
        if view is None or view.version != version:
            return
        try:
            view.load_chunk(chunk)
        except Exception as e:  # Reading data can fail (bad values, network)
            self.app.call_from_thread(self._fetch_failed, chunk, version, e)
        else:
            self.app.call_from_thread(self._after_chunk, chunk, version)

    def _fetch_failed(self, chunk: int, version: int, error: Exception) -> None:
        self._pending.discard((version, chunk))
        if self.view is not None and self.view.version == version:
            message = str(error).splitlines()[0][:200]
            self.notify(f"Couldn't read rows: {message}", severity="error", timeout=10)

    def _after_chunk(self, chunk: int, version: int, refresh: bool = True) -> None:
        self._pending.discard((version, chunk))
        view = self.view
        if view is None or view.version != version:
            return
        loaded = view.cached_chunk(chunk)
        if loaded is not None:
            end = chunk * view.chunk_size + loaded.height
            if loaded.height == view.chunk_size:
                end += 1  # There may be more
            if end > self._rows_hint:
                self._rows_hint = end
        if self._widths_version != version and chunk == 0 and loaded is not None:
            self._widths_version = version
            self._compute_widths(loaded)
        self._update_virtual_size()
        if refresh:
            self.refresh()
            self.post_message(self.RowsLoaded())
            self._prefetch()

    def _matches(self, index: int) -> set[str]:
        """The columns a search matches in row `index` (from cached rows)."""
        view = self.view
        if self._find is None or view is None:
            return set()
        chunk = index // view.chunk_size
        key = (view.version, chunk)
        found = self._found.get(key)
        if found is None:
            rows = view.cached_chunk(chunk)
            if rows is None:
                return set()
            exprs = {c: e for c, e in self._find.items() if c in rows.columns}
            try:
                found = matches_in(rows, exprs)
            except Exception:  # A search made for other data (it changes as you type)
                found = {}
            if len(self._found) >= 64:
                self._found.clear()
            self._found[key] = found
        offset = index % view.chunk_size
        return {c for c, hits in found.items() if offset in hits}

    # -- rendering ----------------------------------------------------------------

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        if self.view is None or not self._columns:
            return Strip.blank(width, self.rich_style)
        gutter = self.gutter_width
        area = max(self._viewport.width - gutter, 0)
        x0 = int(self.scroll_x)

        if y < HEADER_LINES:
            gutter_strip = Strip(
                [Segment(" " * gutter, self.get_component_rich_style("dataview--gutter"))]
            )
            body = self._render_header(y, x0, area)
        else:
            index = int(self.scroll_y) + y - HEADER_LINES
            if index >= self.total_rows and self.view.known_row_count is not None:
                return Strip.blank(width, self.rich_style)
            gutter_text = f"{index + 1:,}".rjust(gutter - 1) + " "
            gutter_strip = Strip(
                [Segment(gutter_text, self.get_component_rich_style("dataview--gutter"))]
            )
            body = self._render_row(index, x0, area)
        return Strip.join([gutter_strip, body]).crop_extend(0, width, self.rich_style)

    def _visible_columns(self, x0: int, area: int) -> list[int]:
        return [
            i
            for i, (start, w) in enumerate(zip(self._offsets, self._widths))
            if start + w + len(SEPARATOR) > x0 and start < x0 + area
        ]

    def _cut(self, column: int, x0: int, area: int) -> tuple[int, int]:
        """How many cells of a column are off screen to the left and to the right."""
        start, width = self._offsets[column], self._widths[column]
        return max(x0 - start, 0), max(start + width - (x0 + area), 0)

    def _assemble(
        self,
        cells: list[tuple[int, list[Segment]]],
        x0: int,
        area: int,
        separator: str = SEPARATOR,
        end: str | None = None,
    ) -> Strip:
        """A line of cells, each followed by the separator (or by `end`, the last column)."""
        if not cells:
            return Strip.blank(area, self.rich_style)
        rule = self.get_component_rich_style("dataview--rule")
        last = len(self._columns) - 1
        segments: list[Segment] = []
        for i, cell in cells:
            segments.extend(cell)
            segments.append(Segment(end if end is not None and i == last else separator, rule))
        start = self._offsets[cells[0][0]]
        return Strip(segments).crop(x0 - start, x0 - start + area)

    def _render_header(self, line: int, x0: int, area: int) -> Strip:
        view = self.view
        sort_rank = {c: (n + 1, d) for n, (c, d) in enumerate(view.sort)}
        cells = []
        for i in self._visible_columns(x0, area):
            name, dtype, width = self._columns[i], self._dtypes[i], self._widths[i]
            if line == 0:
                marker = ""
                if name in sort_rank:
                    rank, desc = sort_rank[name]
                    marker = ("▼" if desc else "▲") + (str(rank) if len(sort_rank) > 1 else "")
                cut = self._cut(i, x0, area)
                if any(cut):
                    text = _fit_cut(f"{name} {marker}".rstrip(), width, False, cut)
                else:
                    text = _fit(name, width - len(marker), False) + marker
                style = self.get_component_rich_style(
                    "dataview--header-current" if i == self.cursor_column else "dataview--header"
                )
                diff = view.diff if view.diff_rows else None
                if diff is not None and i != self.cursor_column:
                    if name in diff.added_columns:
                        style = self.get_component_rich_style("dataview--header-added")
                    elif name in diff.removed_columns:
                        style = self.get_component_rich_style("dataview--header-removed")
            elif line == 1:
                stats = view.cached_stats(name)
                label = short_type(dtype)
                badge = self.column_badge(name) if self.column_badge else ""
                if badge:
                    label = f"{badge} {label}"
                if stats is not None and stats.null_count:
                    label += f" · {share(stats.null_fraction)} ∅"
                text = _fit_cut(label, width, False, self._cut(i, x0, area))
                style = self.get_component_rich_style("dataview--type")
            elif line == 2:
                stats = view.cached_stats(name)
                spark = stats.sparkline(min(width, 12)) if stats is not None else "…"
                text = _fit(spark, width, False)
                style = self.get_component_rich_style("dataview--spark")
            else:
                text = "─" * width
                style = self.get_component_rich_style("dataview--rule")
            cells.append((i, [Segment(text, style)]))
        if line == 3:  # (The rule meets the last column's line, and stops)
            return self._assemble(cells, x0, area, "─┼─", end="─┤ ")
        return self._assemble(cells, x0, area)

    def _render_row(self, index: int, x0: int, area: int) -> Strip:
        row = self._row(index)
        base = self.rich_style
        is_cursor_row = index == self.cursor_row
        matched = self._matches(index) if row is not None else set()
        row_style = (
            base + self.get_component_rich_style("dataview--cursor-row") if is_cursor_row else base
        )
        cells = []
        for i in self._visible_columns(x0, area):
            name, width = self._columns[i], self._widths[i]
            if row is None:
                text, style = (
                    _fit("·", width, False),
                    self.get_component_rich_style("dataview--pending"),
                )
            else:
                value = row.get(name)
                right = column_kind(self._dtypes[i]) == "numeric"
                # A column cut by the edge shows "…" rather than a wrong-looking number
                text = _fit_cut(
                    format_cell(value, self._decimals[i]), width, right, self._cut(i, x0, area)
                )
                style = (
                    self.get_component_rich_style("dataview--null") if value is None else Style()
                )
                status = row.get(STATUS)
                if status == "-" or (status is not None and name in self._removed_columns()):
                    style = self.get_component_rich_style("dataview--removed")
                elif status == "+" or (status is not None and name in self._added_columns()):
                    style = style + self.get_component_rich_style("dataview--added")
                elif status == "~" and row.get(changed_column(name)):
                    style = self.get_component_rich_style("dataview--changed")
            if row is not None and self.highlight_lookup is not None:
                color = self.highlight_lookup(row, name)
                if color:
                    style = style + Style(bgcolor=self.HIGHLIGHT_COLORS.get(color, color))
            if name in matched:
                style = style + self.get_component_rich_style("dataview--match")
            if self._selected(index, i):
                style = style + self.get_component_rich_style("dataview--selection")
            style = row_style + style
            if is_cursor_row and i == self.cursor_column and self.has_focus:
                style = style + self.get_component_rich_style("dataview--cursor")
            elif is_cursor_row and i == self.cursor_column:
                style = style + Style(reverse=True)
            cells.append((i, [Segment(text, style)]))
        return self._assemble(cells, x0, area)

    def _added_columns(self) -> list[str]:
        return self.view.diff.added_columns if self.view and self.view.diff_rows else []

    def _removed_columns(self) -> list[str]:
        return self.view.diff.removed_columns if self.view and self.view.diff_rows else []

    def cell_change(self) -> tuple[str, Any] | None:
        """For a diff preview: ("changed", old value), ("removed", None), or ("added", None)."""
        row = self.current_row()
        column = self.current_column
        if row is None or column is None or STATUS not in row:
            return None
        status = row[STATUS]
        if status == "-":
            return ("removed", None)
        if status == "+":
            return ("added", None)
        if status == "~" and row.get(changed_column(column)):
            return ("changed", row.get(old_column(column)))
        return None

    # -- events & actions ------------------------------------------------------------

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self._prefetch()

    def on_resize(self, event: Resize) -> None:
        self._update_virtual_size()
        # A side panel opening (or a smaller window) can leave the cursor off screen
        self._scroll_cursor_into_view()

    def on_focus(self) -> None:
        self.refresh()

    def on_blur(self) -> None:
        self.refresh()

    def _cell_at(self, x: int, y: int) -> tuple[int | None, int | None]:
        column = None
        if x >= self.gutter_width:
            cx = int(self.scroll_x) + x - self.gutter_width
            for i, (start, w) in enumerate(zip(self._offsets, self._widths)):
                if start <= cx < start + w + len(SEPARATOR):
                    column = i
                    break
        row = int(self.scroll_y) + y - HEADER_LINES if y >= HEADER_LINES else None
        return row, column

    def on_click(self, event: Click) -> None:
        row, column = self._cell_at(event.x, event.y)
        if row is not None and row >= self.total_rows:
            return
        self.move_cursor(row=row, column=column)
        if event.chain == 2 and column is not None:
            if row is not None:
                self.post_message(self.CellActivated(self, row, column))
            else:
                self.post_message(self.HeaderActivated(self, self._columns[column]))

    def action_cursor(self, rows: int, columns: int) -> None:
        self.move_cursor(row=self.cursor_row + rows, column=self.cursor_column + columns)

    def action_extend(self, rows: int, columns: int) -> None:
        self.move_cursor(
            row=self.cursor_row + rows, column=self.cursor_column + columns, extend=True
        )

    def action_page(self, direction: int) -> None:
        page = max(self._viewport.height - HEADER_LINES - 1, 1)
        self.move_cursor(row=self.cursor_row + direction * page)

    def action_first_column(self) -> None:
        self.move_cursor(column=0)

    def action_last_column(self) -> None:
        self.move_cursor(column=len(self._columns) - 1)

    def action_top(self) -> None:
        self.move_cursor(row=0)

    def count_rows(self) -> None:
        """Count the view's rows now, rather than in the background (lazy views)."""
        if self.view is not None and self.view.known_row_count is None:
            self.view.row_count()
            self._update_virtual_size()

    def action_bottom(self) -> None:
        self.count_rows()  # Bottom needs the true size
        self.move_cursor(row=self.total_rows - 1)


__all__ = [
    "DataView",
    "HEADER_LINES",
    "ROW_ID",
    "float_decimals",
    "format_cell",
    "format_value",
    "short_type",
]
