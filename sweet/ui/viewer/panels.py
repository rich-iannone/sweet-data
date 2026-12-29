"""Viewer panels: the column inspector, the dataset overview, the table, the plot, a menu of
keys, a column to pick, prompts, and confirmations."""

from __future__ import annotations

import math
import os
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from ...core.stats import ColumnStats
from .commands import Command
from .data_view import format_value
from .steps_panel import KeyHints

BAR_WIDTH = 18
#: Seconds a menu of keys (`T`'s, say) waits before listing them, so that a key pressed
#: sooner goes on without the list showing: `SWEET_KEY_HINTS` (0 lists them at once, and
#: "off" never does; ? in the menu lists them then)
HINTS_ENV = "SWEET_KEY_HINTS"
HINTS_DELAY = 0.3


def hints_delay() -> float | None:
    """Seconds a menu of keys waits before listing them (see `HINTS_ENV`); None: it never
    does."""
    text = os.environ.get(HINTS_ENV, "").strip().lower()
    if text in ("off", "never", "no", "false"):
        return None
    try:
        seconds = float(text)
    except ValueError:
        return HINTS_DELAY
    return max(0.0, seconds) if math.isfinite(seconds) else HINTS_DELAY


def _num(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return format(value, ".6g")
    if isinstance(value, int):
        return f"{value:,}"
    return format_value(value)


def _distinct(stats: ColumnStats) -> str:
    """The distinct values, with a `~` if they're an estimate."""
    if stats.n_unique is None:
        return "–"
    return f"{'' if stats.distinct_exact else '~'}{stats.n_unique:,}"


def _bar(count: int, peak: int, width: int = BAR_WIDTH) -> str:
    if peak <= 0 or count <= 0:
        return ""
    full = count / peak * width
    whole = int(full)
    partial = " ▏▎▍▌▋▊▉"[int((full - whole) * 8)]
    return ("█" * whole + (partial if partial != " " else "")) or "▏"


class Inspector(VerticalScroll):
    """Statistics for one column. Selecting a top value requests a filter."""

    #: Preferred and smallest widths beside the grid (the app sizes the panel)
    WIDTH = 46
    MIN_WIDTH = 32

    DEFAULT_CSS = """
    Inspector {
        width: 46;
        dock: right;
        border-left: tall $panel-lighten-1;
        padding: 0 1;
        background: $panel;
    }
    Inspector.hidden { display: none; }
    Inspector.-drawer { border-left: none; }
    Inspector Static, Inspector Label, Inspector OptionList {
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    Inspector #inspector-title { text-style: bold; color: $accent; margin-bottom: 1; }
    Inspector .section { text-style: bold; margin-top: 1; }
    Inspector OptionList { height: auto; max-height: 14; border: none; padding: 0; }
    """

    class FilterRequested(Message):
        """The user picked a value to filter on."""

        def __init__(self, column: str, value: Any) -> None:
            super().__init__()
            self.column = column
            self.value = value

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._column: str | None = None
        self._values: list[Any] = []
        self._shown: tuple[str | None, ColumnStats | None, str] | None = None
        self._room = 0  # Content width the last `show` laid out for

    def compose(self) -> ComposeResult:
        yield Static("", id="inspector-title")
        yield Static("", id="inspector-summary")
        yield Static("", id="inspector-histogram")
        yield Label("Top values (⏎ to filter)", classes="section", id="inspector-top-label")
        yield OptionList(id="inspector-top")

    def on_resize(self) -> None:
        # Bars are sized to the panel's width
        if self._shown is not None and self.scrollable_content_region.width != self._room:
            self.show(*self._shown)

    def show(self, column: str | None, stats: ColumnStats | None, dtype: str = "") -> None:
        self._shown = (column, stats, dtype)
        self._column = column
        self._room = self.scrollable_content_region.width
        room = self._room or self.WIDTH - 3
        title = self.query_one("#inspector-title", Static)
        summary = self.query_one("#inspector-summary", Static)
        histogram = self.query_one("#inspector-histogram", Static)
        top_label = self.query_one("#inspector-top-label", Label)
        options = self.query_one("#inspector-top", OptionList)
        options.clear_options()
        self._values = []
        title.update(f"{column}  [dim]{dtype}[/dim]" if column else "")
        if stats is None:
            summary.update("[dim]Computing statistics…[/dim]" if column else "")
            histogram.update("")
            top_label.display = False
            options.display = False
            return

        rows = [
            ("Rows", _num(stats.count)),
            ("Nulls", f"{_num(stats.null_count)} ({stats.null_fraction:.1%})"),
            ("Distinct", _distinct(stats)),
        ]
        if stats.min is not None:
            rows += [("Min", _num(stats.min)), ("Max", _num(stats.max))]
        if stats.mean is not None:
            rows += [("Mean", _num(stats.mean)), ("Std dev", _num(stats.std))]
        for key, label in (("q25", "25%"), ("q50", "Median"), ("q75", "75%")):
            if key in stats.quantiles:
                rows.append((label, _num(stats.quantiles[key])))
        summary.update("\n".join(f"[dim]{k:<9}[/dim] {v}" for k, v in rows))

        if stats.histogram:
            peak = max(stats.histogram)
            edges = stats.bin_edges or []
            # Edge label, bar, and count share the panel's width
            bar = max(4, min(BAR_WIDTH, room - 12 - len(f"{peak:,}")))
            lines = ["[b]Distribution[/b]"]
            for i, count in enumerate(stats.histogram):
                low = _num(edges[i]) if i < len(edges) else ""
                lines.append(
                    f"[dim]{low:>10}[/dim] [$accent]{_bar(count, peak, bar)}[/] {count:,}"
                )
            histogram.update("\n".join(lines))
        else:
            histogram.update("")

        top = stats.top_values or []
        top_label.display = options.display = bool(top)
        if top:
            peak = max(c for _, c in top)
            # Options have a cell of padding on each side
            bar = max(3, min(12, room - 21 - len(f"{peak:,}")))
            for value, count in top:
                self._values.append(value)
                label = Text.assemble(
                    (f"{format_value(value)[:16]:<16} ", "bold" if value is not None else "dim"),
                    (f"{_bar(count, peak, bar):<{bar}}", "cyan"),
                    f" {count:,}",
                )
                options.add_option(Option(label))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if self._column is not None and event.option_index < len(self._values):
            self.post_message(self.FilterRequested(self._column, self._values[event.option_index]))


class OverviewScreen(ModalScreen[str | None]):
    """Every column at a glance; ⏎ jumps to the column."""

    BINDINGS = [Binding("escape,o,q", "dismiss(None)", "Close")]

    DEFAULT_CSS = """
    OverviewScreen { align: center middle; }
    OverviewScreen > Vertical {
        width: 90%; height: 85%;
        border: thick $accent; background: $surface; padding: 0 1;
    }
    OverviewScreen #overview-title { text-style: bold; color: $accent; padding: 0 0 1 0; }
    OverviewScreen DataTable { height: 1fr; }
    """

    def __init__(
        self, title: str, columns: list[str], dtypes: list[str], stats: dict[str, ColumnStats]
    ):
        super().__init__()
        self._title = title
        self._columns = columns
        self._dtypes = dtypes
        self._stats = stats

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._title, id="overview-title")
            yield DataTable(cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns(
            "#", "Column", "Type", "Nulls", "Distinct", "Min", "Max", "Mean", "Distribution"
        )
        for i, (name, dtype) in enumerate(zip(self._columns, self._dtypes)):
            st = self._stats.get(name)
            if st is None:
                table.add_row(str(i + 1), name, dtype, "…", "…", "", "", "", "", key=name)
                continue
            table.add_row(
                str(i + 1),
                Text(name, style="bold"),
                dtype,
                f"{st.null_fraction:.1%}",
                _distinct(st),
                _num(st.min)[:19],
                _num(st.max)[:19],
                _num(st.mean)[:12] if st.mean is not None else "",
                Text(st.sparkline(16), style="cyan"),
                key=name,
            )
        table.focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.dismiss(event.row_key.value)


class TablePanel(VerticalScroll):
    """The sheet's table beside the grid: as its table steps make it, as of one of them, or
    with a table step proposed. The app builds the table (`show`), and the panel draws it:
    in text, whole (scrolling sideways, if it's wider than the panel), or, in a terminal
    that shows images, as a PNG of it to fit its width, as it's published
    (`sweet.ui.viewer.images`).
    """

    #: Smallest width beside the grid, and the most it takes: a narrower table takes its
    #: own width (`WIDTH`, which the app sizes the panel by)
    MIN_WIDTH = 36
    MAX_WIDTH = 100
    #: Columns the border, the padding, and a scrollbar take
    CHROME = 5

    DEFAULT_CSS = """
    TablePanel {
        width: 48;
        border-left: tall $panel-lighten-1;
        padding: 0 1;
        background: $panel;
        overflow-x: auto;
    }
    TablePanel.hidden { display: none; }
    TablePanel.-drawer { dock: right; border-left: none; }
    TablePanel #table-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    TablePanel #table-note { color: $text-muted; margin-bottom: 1; }
    TablePanel #table-text { width: auto; text-wrap: nowrap; }
    TablePanel #table-text.-error { width: 1fr; color: $error; text-wrap: wrap; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.WIDTH = 48  # (The table's width, once there's one)
        self._table: Any = None
        self._png: bytes | None = None  # The table as a PNG, when it's shown as one
        self._room = 0  # Content width the table was last drawn at

    def compose(self) -> ComposeResult:
        yield Static("Table", id="table-title", markup=False)
        yield KeyHints([], id="table-note")
        yield Static("", id="table-text")

    @property
    def shows_image(self) -> bool:
        """Whether the table's shown as a PNG (else it's in text)."""
        return self._png is not None

    def show(
        self,
        title: str,
        hints: list[str],
        table: Any = None,
        error: str = "",
        png: bytes | None = None,
    ) -> None:
        """Show `title` and `hints` over `table` (a GT table; as `png`, its PNG, if given),
        or else over `error`."""
        from ...core.renderers import png_size, table_text
        from .images import fit

        self._table, self._png = table, png if table is not None else None
        self.query_one("#table-title", Static).update(title)
        self.query_one("#table-note", KeyHints).set_hints(hints)
        text = self.query_one("#table-text", Static)
        text.set_class(table is None, "-error")
        if table is None:
            self._show_image(0)
            text.update(Text(error))
            return
        if self._png is not None:
            natural = fit(*png_size(self._png), self.MAX_WIDTH - self.CHROME)[0]
        else:
            natural = max(cell_len(line) for line in table_text(table).splitlines())
        self.WIDTH = min(max(natural + self.CHROME, self.MIN_WIDTH), self.MAX_WIDTH)
        self._draw()

    def _draw(self) -> None:
        from ...core.renderers import table_text

        self._room = self.scrollable_content_region.width
        width = self._room or self.WIDTH - self.CHROME
        if self._png is not None:
            self._show_image(width)
            return
        self._show_image(0)
        # (Whole: squeezed to fit, a text column's values are cut short, and look alike)
        text = table_text(self._table, color=True)
        self.query_one("#table-text", Static).update(Text.from_ansi(text))

    def _show_image(self, room: int) -> None:
        """Show the PNG, to fit in `room` columns, in place of the text (0: the text)."""
        from .images import show_png

        self.query_one("#table-text", Static).display = not room
        show_png(self, self._png, room, "table-image")

    def on_resize(self) -> None:
        if self._table is not None and self.scrollable_content_region.width != self._room:
            self._draw()


class PlotPanel(VerticalScroll):
    """The sheet's plot beside the grid: a histogram, a scatter plot, or a line chart of its
    columns (`sweet.core.plots`). The app works out the figure (`show`), and the panel draws
    it to fit: in braille, or, in a terminal that shows images, as a PNG of it (its SVG, drawn
    in a browser), as it's saved."""

    #: Preferred and smallest widths beside the grid (the app sizes the panel)
    WIDTH = 64
    MIN_WIDTH = 36
    #: Columns the border, the padding, and a scrollbar take
    CHROME = 5

    DEFAULT_CSS = """
    PlotPanel {
        width: 64;
        border-left: tall $panel-lighten-1;
        padding: 0 1;
        background: $panel;
    }
    PlotPanel.hidden { display: none; }
    PlotPanel.-drawer { dock: right; border-left: none; }
    PlotPanel #plot-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    PlotPanel #plot-note { color: $text-muted; margin-bottom: 1; }
    PlotPanel #plot-text { width: auto; text-wrap: nowrap; }
    PlotPanel #plot-text.-error { width: 1fr; color: $error; text-wrap: wrap; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.figure: Any = None  # The figure shown (a `plots.Figure`), if there's one
        self._png: bytes | None = None  # It as a PNG, when it's shown as one
        self._room = (0, 0)  # Content width and height it was last drawn at

    def compose(self) -> ComposeResult:
        yield Static("Plot", id="plot-title", markup=False)
        yield KeyHints([], id="plot-note")
        yield Static("", id="plot-text")

    @property
    def shows_image(self) -> bool:
        """Whether the plot's shown as a PNG (else it's in braille)."""
        return self._png is not None

    def show(
        self,
        title: str,
        hints: list[str],
        fig: Any = None,
        error: str = "",
        png: bytes | None = None,
    ) -> None:
        """Show `title` and `hints` over `fig` (as `png`, its PNG, if given), or else over
        `error` (nothing, with none)."""
        self.figure, self._png = fig, png if fig is not None else None
        self.query_one("#plot-title", Static).update(title)
        self.query_one("#plot-note", KeyHints).set_hints(hints)
        text = self.query_one("#plot-text", Static)
        text.set_class(fig is None, "-error")
        if fig is None:
            self._show_image(0)
            text.update(Text(error))
            return
        self._draw()

    def _draw(self) -> None:
        from ...core.plots import braille

        region = self.scrollable_content_region
        self._room = (region.width, region.height)
        width = region.width or self.WIDTH - self.CHROME
        if self._png is not None:
            self._show_image(width)
            return
        self._show_image(0)
        # (About a third as tall as it's wide, which is about as tall as wide on screen, but
        # no taller than the panel, less its title and hints)
        height = max(10, min(round(width * 0.32), (region.height or 24) - 4))
        drawn = Text(braille(self.figure, width, height))
        drawn.stylize("bold", 0, len(self.figure.title))
        drawn.highlight_regex("[⠁-⣿]+", self.app.current_theme.accent or "cyan")
        self.query_one("#plot-text", Static).update(drawn)

    def _show_image(self, room: int) -> None:
        """Show the PNG, to fit in `room` columns, in place of the text (0: the text)."""
        from .images import show_png

        self.query_one("#plot-text", Static).display = not room
        show_png(self, self._png, room, "plot-image")

    def on_resize(self) -> None:
        region = self.scrollable_content_region
        if self.figure is not None and (region.width, region.height) != self._room:
            self._draw()


class PluginPanel(VerticalScroll):
    """A panel a plugin adds (`sweet.core.panels`), beside the grid: what it says, and its
    image under that, in a terminal that shows images. The app draws it, away from the
    screen, and shows it (`show`)."""

    #: Preferred and smallest widths beside the grid (the app sizes the panel)
    WIDTH = 64
    MIN_WIDTH = 36
    #: Columns the border, the padding, and a scrollbar take
    CHROME = 5

    DEFAULT_CSS = """
    PluginPanel {
        width: 64;
        border-left: tall $panel-lighten-1;
        padding: 0 1;
        background: $panel;
        scrollbar-gutter: stable;  /* (So an image fits beside a scrollbar that shows later) */
    }
    PluginPanel.hidden { display: none; }
    PluginPanel.-drawer { dock: right; border-left: none; }
    PluginPanel #panel-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    PluginPanel #panel-note { color: $text-muted; margin-bottom: 1; }
    PluginPanel #panel-text { width: 1fr; }
    PluginPanel #panel-text.-error { color: $error; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._png: bytes | None = None  # Its image as a PNG, when it's shown as one
        self._room = 0  # Content width it was last drawn at

    def compose(self) -> ComposeResult:
        yield Static("Panel", id="panel-title", markup=False)
        yield KeyHints([], id="panel-note")
        yield Static("", id="panel-text")

    @property
    def shows_image(self) -> bool:
        return self._png is not None

    def show(
        self, title: str, hints: list[str], text: str, error: str = "", png: bytes | None = None
    ) -> None:
        """Show `title` and `hints` over `text` (which may have ANSI colors) and `png`, or
        over `error`."""
        self.query_one("#panel-title", Static).update(title)
        self.query_one("#panel-note", KeyHints).set_hints(hints)
        shown = self.query_one("#panel-text", Static)
        shown.set_class(bool(error), "-error")
        shown.update(Text(error) if error else Text.from_ansi(text))
        shown.display = bool(error or text)
        self._png = None if error else png
        self._draw()

    def _draw(self) -> None:
        from .images import show_png

        self._room = self.scrollable_content_region.width or self.WIDTH - self.CHROME
        show_png(self, self._png, self._room, "panel-image")

    def on_resize(self) -> None:
        if self._png is not None and self.scrollable_content_region.width != self._room:
            self._draw()


class ColumnPicker(ModalScreen[str | None]):
    """A column to pick, from a list over the bottom of the screen (what a plot is against,
    say): ⏎ picks the one highlighted, and Esc closes it. A choice's value may be "" (the
    rows, say), so None is no choice."""

    BINDINGS = [Binding("escape", "dismiss(None)", "Close")]

    DEFAULT_CSS = """
    ColumnPicker { align: center bottom; background: $background 0%; }
    ColumnPicker > Vertical {
        width: 100%; height: auto; padding: 0 1;
        background: $panel; border-top: tall $accent;
    }
    ColumnPicker #picker-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    ColumnPicker OptionList {
        height: auto; max-height: 12; border: none; padding: 0; background: $panel;
    }
    """

    def __init__(self, title: str, choices: list[tuple[str, str, str]]) -> None:
        """`choices` are (value, name, what it is): a column's name, say, and its type."""
        super().__init__()
        self._title = title
        self._choices = choices

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._title, id="picker-title", markup=False)
            yield OptionList(
                *(Option(Text.assemble((name, "bold"), "  ", (what, "dim")))
                  for _, name, what in self._choices),
                id="picker-choices",
            )  # fmt: skip

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self._choices[event.option_index][0])


class KeyMenu(ModalScreen[str | None]):
    """The keys that can follow a key (`T`, say), and what each does, over the bottom of
    the screen. Pressing one dismisses the menu with it; any other key (Esc) closes it.

    The title shows at once, and the keys after `hints_delay()` (with `wait`; else at once),
    so that a key pressed in time goes on without them flashing by. Keys too many for the
    screen scroll (with the arrows).
    """

    DEFAULT_CSS = """
    KeyMenu { align: center bottom; background: $background 0%; }
    KeyMenu > Vertical {
        width: 100%; height: auto; padding: 0 1;
        background: $panel; border-top: tall $accent;
    }
    KeyMenu #menu-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    KeyMenu #menu-scroll { height: auto; max-height: 75vh; scrollbar-size-vertical: 1; }
    KeyMenu #menu-scroll.hidden { display: none; }
    KeyMenu #menu-keys { text-wrap: nowrap; }
    """

    #: Keys that scroll a list too long for the screen (rather than close it)
    SCROLL_KEYS = {
        "up": "scroll_up", "down": "scroll_down", "pageup": "scroll_page_up",
        "pagedown": "scroll_page_down", "home": "scroll_home", "end": "scroll_end",
    }  # fmt: skip

    def __init__(self, title: str, keys: list[tuple[str, str]], *, wait: bool = True) -> None:
        super().__init__()
        self._title = title
        self._keys = keys
        self._delay = hints_delay() if wait else 0.0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._heading(self._delay == 0), id="menu-title", markup=False)
            with VerticalScroll(id="menu-scroll", can_focus=False) as scroll:
                scroll.set_class(self._delay != 0, "hidden")
                yield Static("", id="menu-keys")

    def on_mount(self) -> None:
        if self._delay:
            self.set_timer(self._delay, self.show_keys)

    @property
    def listed(self) -> bool:
        """Whether the keys show (not yet, before the delay)."""
        return not self.query_one("#menu-scroll").has_class("hidden")

    def show_keys(self) -> None:
        """List the keys (at once, as ? does)."""
        if self.is_attached and not self.listed:
            self.query_one("#menu-scroll").remove_class("hidden")
            self.query_one("#menu-title", Static).update(self._heading(True))

    def _heading(self, listed: bool) -> str:
        if listed or self._delay is not None:
            return self._title
        return f"{self._title}  ·  ? lists the keys"  # (With SWEET_KEY_HINTS=off)

    def _entries(self) -> list[tuple[str, str, str]]:
        """The keys as they show: (key, what it does, its style)."""
        return [*((key, what, "") for key, what in self._keys), ("Esc", "close", "")]

    def on_resize(self) -> None:
        # In columns, down then across, as many as fit
        entries = self._entries()
        cell = max(cell_len(f"{key}  {what}") for key, what, _ in entries) + 3
        across = max(1, (self.size.width - 2) // cell)
        down = -(-len(entries) // across)
        lines = []
        for row in range(down):
            line = Text()
            for key, what, style in entries[row::down]:
                entry = Text.assemble((key, "bold"), f"  {what}", style=style)
                entry.pad_right(cell - entry.cell_len)
                line.append_text(entry)
            line.rstrip()  # (So that a line fits beside the scroll bar, when there is one)
            lines.append(line)
        self.query_one("#menu-keys", Static).update(Text("\n").join(lines))

    def on_key(self, event: Key) -> None:
        event.stop()
        event.prevent_default()  # (The keys are the menu's, not the app's)
        scroll = self.query_one("#menu-scroll", VerticalScroll)
        if event.key in self.SCROLL_KEYS and self.listed and scroll.max_scroll_y:
            getattr(scroll, self.SCROLL_KEYS[event.key])(animate=False)
            return
        chosen = self._chosen(event.key)
        if chosen is None and event.key == "question_mark" and not self.listed:
            self.show_keys()
            return
        self.dismiss(chosen)

    def _chosen(self, key: str) -> str | None:
        """What pressing `key` dismisses the menu with (None: it closes it)."""
        return key if any(key == listed for listed, _ in self._keys) else None


class KeysMenu(KeyMenu):
    """Every key (?): each command's that runs here, as (the command, its key as shown,
    whether it's dim, needing control another viewer has), and what it does. Pressing
    one dismisses the list with the command's id."""

    def __init__(self, title: str, commands: list[tuple[Command, str, bool]]) -> None:
        super().__init__(title, [], wait=False)
        self._commands = commands

    def _entries(self) -> list[tuple[str, str, str]]:
        shown = [(key, c.title, "dim" if dim else "") for c, key, dim in self._commands]
        return [*shown, ("Esc", "close", "")]

    def _chosen(self, key: str) -> str | None:
        return next((c.id for c, _, _ in self._commands if key in (c.key or "").split(",")), None)


class PromptScreen(ModalScreen[str | None]):
    """A one-line text prompt. ⏎ submits, Esc cancels."""

    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    DEFAULT_CSS = """
    PromptScreen { align: center middle; }
    PromptScreen > Vertical {
        width: 70; max-width: 100%; height: auto;
        border: thick $accent; background: $surface; padding: 1 2;
    }
    PromptScreen Label { width: 100%; margin-bottom: 1; }
    """

    def __init__(self, prompt: str, value: str = "", placeholder: str = "") -> None:
        super().__init__()
        self._prompt = prompt
        self._value = value
        self._placeholder = placeholder

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._prompt)
            yield Input(value=self._value, placeholder=self._placeholder)

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)


class ConfirmScreen(ModalScreen[bool]):
    """A yes/no question. ⏎ (or y) confirms; Esc (or n) cancels."""

    BINDINGS = [
        Binding("escape,n", "dismiss(False)", "Cancel"),
        Binding("y", "dismiss(True)", "Confirm"),
    ]

    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; }
    ConfirmScreen > Vertical {
        width: 64; max-width: 100%; height: auto;
        border: thick $accent; background: $surface; padding: 1 2;
    }
    ConfirmScreen #confirm-message { width: 100%; }
    ConfirmScreen #confirm-buttons { height: auto; margin-top: 1; align-horizontal: right; }
    ConfirmScreen Button { margin-left: 2; min-width: 10; }
    ConfirmScreen #confirm-no { background: $panel-lighten-1; }
    """

    def __init__(self, message: str, confirm: str = "OK") -> None:
        super().__init__()
        self._message = message
        self._confirm = confirm

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._message, id="confirm-message")
            with Horizontal(id="confirm-buttons"):
                yield Button("Cancel", id="confirm-no", compact=True)
                confirm = f"{self._confirm} (⏎)"
                yield Button(confirm, variant="primary", id="confirm-yes", compact=True)

    def on_mount(self) -> None:
        self.query_one("#confirm-yes", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "confirm-yes")


class QuitScreen(ConfirmScreen):
    """Asks before quitting with changes that aren't saved. q (again) quits too."""

    BINDINGS = [Binding("q", "dismiss(True)", "Quit")]

    def __init__(self, message: str) -> None:
        super().__init__(message, "Quit")
