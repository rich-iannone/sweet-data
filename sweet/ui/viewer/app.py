"""ViewerApp: the Sweet data viewer.

Opens files, globs, directories, remote URLs, or stdin as sheets of a
`Workspace` and shows them in a virtualized `DataView`. Every change is a
journaled step; sorting is a view (it becomes a step when data is saved).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import COLOR_SYSTEMS, Console
from textual import events, work
from textual._context import active_app
from textual.worker import active_worker
from textual.actions import parse as parse_action
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal
from textual.content import Content
from textual.events import Resize
from textual.notifications import Notification
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Input, Static, Tab, Tabs

from ...core.clipboard import (
    PastedTable,
    clean_number,
    column_names,
    parse_table,
    read_clipboard,
    table_frame,
    to_html_table,
    to_tsv,
    write_clipboard,
)
from ...core import lesson as lessons
from ...core import plugins as installed_plugins
from ...core.bundle import BUNDLE_EXTENSION, is_bundle
from ...core.create import is_inline
from ...core.databases import SERVERS, database_format, is_database_source, redact
from ...core.diff import STATUS, TableDiff, is_internal
from ...core.display import is_null_text, typed_text
from ...core.find import count_matches, match_expr, next_match
from ...core.io import write_file
from ...core.panels import PANELS, Panel, PanelData, PanelView
from ...core.panels import draw as draw_panel
from ...core.panels import image_uri as panel_image_uri
from ...core.pipeline import PIPELINE_SUFFIX, Pipeline
from ...core.plots import MAX_BINS, Plot, check_plot, plottable
from ...core.queries import describe as describe_query
from ...core.queries import is_query, loads_itself
from ...core.steps import (
    STEP_TYPES,
    Step,
    StepError,
    dtype_name,
    frame_schema,
    q,
    typed_value,
    value_filter_step,
)
from ...core.renderers import renderer_for, save_table
from ...core.rules import RuleChange
from ...core.table_steps import TableStep, any_step, is_table_path, table_warning
from ...core.view import ROW_ID, TableView
from ...core.workspace import Workspace, op_label
from ...core.policy import EVERY_AGENT, Policy, author_label
from ...core.session import Conflict, Selection, Session, SessionError, Unconfirmed
from ...core.sources import ColumnsDiffer, open_sources
from ...core.stream import LIVE_SEQ, is_stream_target
from ...session.server import SessionServer
from ..html import HtmlView
from ..html import open_browser as browse
from .command_line import CommandLine
from .commands import COMMANDS, COMMANDS_BY_ID, SweetCommands, bindings
from .data_view import DataView, format_value, short_type
from .find import FindBar
from .footer import Footer
from .forms import CastForm, DedupeForm, FillForm, PivotForm, suggest_cast, suggest_type
from .markup import escape
from .panels import (
    ColumnPicker,
    ConfirmScreen,
    Inspector,
    KeyMenu,
    KeysMenu,
    OverviewScreen,
    PlotPanel,
    PluginPanel,
    PromptScreen,
    QuitScreen,
    TablePanel,
)
from .paste import (
    PLACES,
    PREVIEW_COLUMNS,
    PREVIEW_ROWS,
    PasteScreen,
    cell_columns,
    default_place,
    place_notes,
    row_columns,
    table_size,
)
from .rules_panel import (
    COLORS,
    RulesPanel,
    change_text,
    rules_summary,
    rules_text,
    rules_title,
    summary_markup,
)
from .sql_editor import SqlEditor, sheets_listed
from .steps_panel import ComposerScreen, StepsPanel

#: The actions of registry commands (without arguments)
_COMMAND_ACTIONS = frozenset(c.action.split("(")[0] for c in COMMANDS)

#: Commands any viewer of a session runs (see `Session.attach`): ones that look around,
#: in its own views and panels. The rest need control.
VIEWING = frozenset(
    {"find.open", "view.sort_ascending", "view.sort_descending", "view.clear_sort",
     "view.goto_row", "edit.copy", "panel.inspector", "panel.overview", "panel.steps",
     "panel.table", "table.image", "table.column", "panel.rules", "rules.image", "panel.plot",
     "plot.image", "plot.menu", "panel.plugin", "sheet.next", "sheet.previous", "view.back",
     "preview.next_change", "live.freeze", "view.html", "agent.stop", "control.ask",
     "help.keys", "app.quit"}
)  # fmt: skip
#: The (action, arguments) of the commands that need control
_CONTROLLED = frozenset(
    parse_action(c.action)[1:] for c in COMMANDS if c.id not in VIEWING
)


@dataclass
class _Lesson:
    """A lesson being played (see `sweet.core.lesson`): its steps, the sheet they play on,
    and each one applied so far, with its diff."""

    name: str
    sheet: str
    steps: list[Step]
    where: str  # Where its data comes from
    shown: list[tuple[Step, TableDiff]] = field(default_factory=list)
    error: str = ""  # Why the next step fails, once it has


class ViewerApp(App):
    """Open anything; look, understand, and reshape it."""

    TITLE = "sweet"
    COMMANDS = App.COMMANDS | {SweetCommands}
    BINDINGS = bindings()

    CSS = """
    Screen { layout: vertical; }
    #topbar { height: 1; background: $panel; color: $text; padding: 0 1; }
    #topbar .muted { color: $text-muted; }
    #topbar, #status, #agent-strip, #caption { text-wrap: nowrap; text-overflow: ellipsis; }
    Tabs { height: 2; }
    Tabs.hidden { display: none; }
    #caption { height: auto; max-height: 2; background: $boost; padding: 0 1; }
    #caption.hidden { display: none; }
    #main { height: 1fr; layers: default drawer; }
    #main > .-drawer { layer: drawer; }
    #grid { width: 1fr; height: 1fr; }
    #status { height: 1; background: $panel; color: $text-muted; padding: 0 1; }
    #empty {
        width: 1fr; height: 1fr; content-align: center middle; text-align: center;
        color: $text-muted;
    }
    #agent-strip { height: 1; background: $primary-darken-2; color: $text; padding: 0 1; }
    #agent-strip.hidden { display: none; }
    /* An unticked box is empty (Textual's has a dark X, which looks ticked) */
    Checkbox > .toggle--button { color: $panel; }
    Checkbox.-on > .toggle--button { color: $text-success; }
    """

    #: Below 100 columns, the screen has the class "-narrow" (else "-wide"): the find bar
    #: puts its options on a line of their own
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (100, "-wide")]

    #: Columns the grid keeps beside side panels. With less room, a panel opens as a
    #: drawer over the grid instead (one at a time).
    GRID_MIN_WIDTH = 40

    #: Commands only the person may run (agents get an error). The clipboard is theirs (and
    #: the browser), and SQL in a database would read around the columns masked from agents.
    HUMAN_ONLY = frozenset(
        {"preview.accept", "preview.reject", "agent.mode", "agent.stop", "policy.mask_column",
         "policy.mask_pii", "demo.resume", "app.quit", "file.open", "file.database",
         "file.query", "file.save", "edit.copy", "edit.paste", "table.column", "view.html",
         "file.rules", "plot.menu", "panel.plugin", "help.keys"}
    )  # fmt: skip
    #: Commands that change data (agents need 'auto' mode)
    DATA_COMMANDS = frozenset(
        {"edit.cell", "edit.clear", "edit.paste", "filter.equal", "filter.exclude",
         "column.drop", "history.undo", "history.redo", "step.new", "row.insert_below",
         "row.insert_above", "row.delete", "row.dedupe", "column.add", "column.rename",
         "column.cast", "column.fill", "column.move_left", "column.move_right",
         "column.move_first", "column.move_last", "sheet.new", "sheet.count", "sheet.pivot",
         "sheet.sql", "step.line", "plot.histogram", "plot.bins", "plot.scatter", "plot.line",
         "plot.remove"}
    )  # fmt: skip
    #: Rows a key deletes, sets, clears, copies, or pastes at most (more is a job for a
    #: step, or for saving the data)
    MAX_ROWS = 10_000
    #: Seconds a guest's client has to say it opened its HTML view (an older one doesn't)
    OPEN_WAIT = 5.0
    #: Actions of commands that work before any data is open (the rest are hidden)
    NO_DATA_ACTIONS = frozenset(
        {"open_file", "open_database", "new_sheet", "quit", "agent_mode", "stop_agents",
         "resume_agent", "paste", "keys"}
    )  # fmt: skip
    #: A new sheet's size: columns column_1, column_2, ... (text until a value is typed),
    #: and the rows to type into, made for a sheet that starts with none
    NEW_SHEET = (5, 10)
    #: Read and write the system clipboard (pbcopy and pbpaste, say) as well as the
    #: terminal's. Tests and demo recordings turn it off.
    system_clipboard = True

    def __init__(
        self,
        targets: list[str] | None = None,
        *,
        stdin_data: bytes | None = None,
        lazy: bool | None = None,
        session: str | None = None,
        mask_pii: bool = False,
        policy: Policy | None = None,
        follow: bool = False,
        stdin_fd: int | None = None,
        new_sheet: tuple[str, pl.DataFrame | None] | None = None,
        lesson: tuple[Pipeline, str | None, str | None] | None = None,
        images: str | None = None,
        rules: str | None = None,
        union_by_name: bool = False,
        host: ViewerApp | None = None,
        seat: str | None = None,
        colors: str | None = None,
    ) -> None:
        super().__init__()
        # A guest viewer (`sweet attach`, see `run_guest`): it shares `host`'s workspace and
        # session, with views, a cursor and panels of its own, for the person known as `seat`
        # (the host's seat is None), drawing in their terminal's `colors` ("truecolor",
        # "256" or "standard")
        self.host = host
        self.seat = seat
        if colors in COLOR_SYSTEMS:  # (Textual draws in its console's, as its own terminal's)
            self.console._color_system = COLOR_SYSTEMS[colors]
        self.guests: dict[str, ViewerApp] = {}  # The host's guests, by seat
        self._hosted = False  # (It's had guests)
        # A guest's connection to its client, what the client said of itself, and an event
        # set once it's left (see `run_guest`)
        self.guest_streams: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None
        self.guest_info: dict[str, Any] = {}
        self._left = asyncio.Event()
        self._unsubscribe: Callable[[], None] | None = None
        self.targets = list(targets or [])
        # Read a glob's (or a folder's) files by their columns' names (`--union-by-name`)
        self.union_by_name = union_by_name
        # How the terminal shows images ("sixel", "tgp", or "halfcell", as
        # `images.probe` found before the viewer started), or None: the table is in text
        self.images = images
        # A sheet to make on starting (`sweet new`): its name, and its data (None: the
        # columns of an empty one)
        self.new_sheet = new_sheet
        # A lesson to play on starting (`sweet demo`): its pipeline, its file, and the
        # data to play it on instead of its source
        self.lesson = lesson
        # A rules file to check each sheet opened on starting against (`sweet FILE --rules`)
        self.rules_file = rules
        self.stdin_data = stdin_data
        # Live data: open targets as streams (`follow`), reading piped stdin from `stdin_fd`
        self.follow = follow
        self.stdin_fd = stdin_fd
        self._following: dict[str, bool] = {}  # sheet -> cursor sticks to the newest row
        self._frozen: dict[str, int] = {}  # sheet -> rows ingested when frozen
        self._flash: dict[int, float] = {}  # row sequence number -> flash expiry (alerts)
        self._live_ticks = 0
        self._live_seen: dict[str, Any] = {}  # Live sheet -> the version its view shows
        self._live_stale: set[str] = set()  # Live sheets with new rows since their stats
        self.lazy = lazy
        # The live session agents attach to (`session` is its name; "" picks one;
        # None means no socket server, e.g. in tests, and for guests)
        self.session_name = session if host is None else None
        if host is not None:
            self.workspace, self.session = host.workspace, host.session
            self.system_clipboard = False  # (The host's isn't the guest's)
        else:
            self.workspace = Workspace()
            if policy is None:
                policy = read_policy()
            if mask_pii:
                policy.mask_pii = True
            name = session or "sweet"
            self.session = Session(self.workspace, policy=policy, ui=self, name=name)
        # The session's other viewers, and those asking for control, as last heard, and
        # whether this one had control (to say what changed: see `_viewers_changed`)
        self._seen_viewers = list(self.session.viewers)
        self._seen_requests = list(self.session.requests)
        self._had_control = self.session.in_control(seat)
        self.server: SessionServer | None = None
        self.html_view: HtmlView | None = None  # (Started by B)
        self._opening: asyncio.Future[bool] | None = None  # (A guest's, till its client says)
        self.views: dict[str, TableView] = {}
        self.sheet: str | None = None
        self._tab_sheets: dict[str, str] = {}  # tab id -> sheet name
        # A pending change shown as a diff preview: (kind, payload, title), where
        # kind is "add" (a Step), "replace" ((step id, Step)), or "proposal" (id); or
        # "shown" (a Step), a step already applied, shown as its diff in a demonstration;
        # or "table" (id), a table step proposed, shown as the table in the table panel
        self._pending: tuple[str, Any, str] | None = None
        # The table step the table panel shows the table as of (None: all of them), and a
        # count of the tables built (to drop one built for what's no longer shown)
        self._table_at: str | None = None
        self._table_generation = 0
        # The table panel shows the table as an image (where the terminal shows them) but
        # for `T i`, or a problem making one (there's no Chrome, say), which `T i` tries again
        self._table_as_image = True
        self._image_problem: str | None = None
        # The plot panel shows the plot as an image (where the terminal shows them) but for
        # `P i`, a count of the plots drawn (to drop one drawn for what's no longer shown),
        # what the last was drawn of (to draw it again only once that changes), and it in
        # braille, as the screen's state gives it
        self._plot_as_image = True
        self._plot_generation = 0
        self._plot_basis: tuple[Any, ...] | None = None
        self._plot_text = ""
        # The plugin panel: which panel a plugin adds it shows (by name), what it was last
        # drawn of (to draw it again only once that changes), whether it's being drawn (and
        # is to be again, once it is), and what it says and shows (its image as a data: URI,
        # for the HTML view), as the screen's state gives it
        self._panel: str | None = None
        self._panel_basis: tuple[Any, ...] | None = None
        self._panel_busy = False
        self._panel_again = False
        self._panel_text = ""
        self._panel_failed = False
        self._panel_image: str | None = None
        # What the change previewed (the person's own) does to the sheet's rules (a
        # proposal's says itself), a count of the checks made of them for the rules panel
        # (to drop one made for what's no longer shown), and whether it shows their report
        # as an image (where the terminal shows them)
        self._guard: list[RuleChange] = []
        self._rules_generation = 0
        self._rules_as_image = True
        self._lesson: _Lesson | None = None  # The lesson being played (`play_lesson`)
        self._preview_sort: list[tuple[str, bool]] = []  # The view's sort before a preview
        # Each agent's toast about its proposals waiting: author -> (message, notification)
        self._proposal_toasts: dict[str, tuple[str, Notification]] = {}
        # Each alert rule's toast: (sheet, rule) -> (its alerts, their rows, notification)
        self._alert_toasts: dict[tuple[str, str], tuple[int, int, Notification]] = {}
        self._opened: list[Widget] = []  # The side panels, in the order they were opened
        # Moving columns with < and >: (the move step's id, the column order before it)
        self._move_run: tuple[str, list[str]] | None = None
        # The find bar's search: the columns it searches (None for all), where the
        # cursor was when it opened, a count of searches (to drop stale results), and the
        # last result: the match the cursor went to and how many there are
        self._find_scope: list[str] | None = None
        self._find_origin = (0, 0)
        self._find_generation = 0
        self._find_at: tuple[int, int] | None = None
        self._find_total: int | None = None
        # Each sheet's steps (see `_saved_as`) when it opened or was last saved, as data or
        # as a pipeline that replays it; None for pasted data that's never been saved
        self._saved: dict[str, tuple[str, ...] | None] = host._saved if host else {}
        self._quit_confirm: QuitScreen | None = None  # Asking to quit without saving

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        """Textual's palette commands, but for two Sweet has its own of: Quit (`q`, which
        asks about unsaved steps first), and Keys (the palette gives each command's key)."""
        for command in super().get_system_commands(screen):
            if command.title not in ("Quit", "Keys"):
                yield command

    # -- layout -------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static("sweet", id="topbar")
        yield Tabs(id="sheets", classes="hidden")
        yield Static("", id="caption", classes="hidden")
        with Horizontal(id="main"):
            yield StepsPanel(id="steps", classes="hidden")
            yield DataView(id="grid")
            yield Static(
                "Open a file with [b]Ctrl+O[/b], or run [b]sweet <path>[/b]\n"
                "[b]Ctrl+N[/b] starts an empty sheet to type into\n"
                "[dim]Ctrl+P › Open database… connects to Postgres or MySQL[/dim]",
                id="empty",
            )
            yield TablePanel(id="table", classes="hidden")
            yield PlotPanel(id="plot", classes="hidden")
            yield PluginPanel(id="plugin", classes="hidden")
            yield RulesPanel(id="rules", classes="hidden")
            yield Inspector(id="inspector", classes="hidden")
        yield FindBar(id="find", classes="hidden")
        yield CommandLine(id="line", classes="hidden")
        yield Static("", id="agent-strip", classes="hidden")
        yield Static("", id="status")
        yield Footer()

    @property
    def grid(self) -> DataView:
        return self.query_one("#grid", DataView)

    @property
    def inspector(self) -> Inspector:
        return self.query_one("#inspector", Inspector)

    @property
    def steps_panel(self) -> StepsPanel:
        return self.query_one("#steps", StepsPanel)

    @property
    def table_panel(self) -> TablePanel:
        return self.query_one("#table", TablePanel)

    @property
    def plot_panel(self) -> PlotPanel:
        return self.query_one("#plot", PlotPanel)

    @property
    def plugin_panel(self) -> PluginPanel:
        return self.query_one("#plugin", PluginPanel)

    @property
    def rules_panel(self) -> RulesPanel:
        return self.query_one("#rules", RulesPanel)

    @property
    def find_bar(self) -> FindBar:
        return self.query_one("#find", FindBar)

    @property
    def command_line(self) -> CommandLine:
        return self.query_one("#line", CommandLine)

    @property
    def view(self) -> TableView | None:
        return self.views.get(self.sheet) if self.sheet else None

    async def on_mount(self) -> None:
        self.grid.highlight_lookup = self._highlight_for
        self.grid.column_badge = self._column_badge
        self._unsubscribe = self.session.subscribe(self._on_session_event)
        if self.host is not None:  # (A guest starts where the host's sheets are)
            self._sync_sheets()
            current = self.workspace.current_sheet_name
            if current in self.views:
                self.show_sheet(current)
        self._say_failed_plugins()
        for target in self.targets:
            self.open_target(target, follow=self.follow)
        if len(self.targets) > 1 and self.views:
            self.show_sheet(next(iter(self.views)))  # (The first named, as a database's)
        if self.rules_file is not None:
            self._start_rules(self.rules_file)
        if self.new_sheet is not None:
            self._start_sheet(*self.new_sheet)
        if self.lesson is not None:
            pipeline, path, data = self.lesson
            error = self.play_lesson(pipeline, path=path, input=data)
            if error:
                self.notify(escape(error), severity="error", timeout=10)
        self._update_empty_state()
        self.grid.focus()
        self.set_interval(0.5, self._live_tick)
        if self.session_name is not None:
            stem = (
                Path(self.targets[0]).stem
                if self.targets and self.targets[0] != "-"
                else self.new_sheet[0]
                if self.new_sheet
                else lessons.title(self.lesson[0], self.lesson[1])
                if self.lesson
                else "sweet"
            )
            self.server = SessionServer(
                self.session, name=self.session_name or stem, title=" ".join(self.targets)
            )
            try:
                await self.server.start()
            except OSError as e:
                self.server = None
                self.notify(f"Agents can't attach (session socket failed: {e})", severity="warning")
        self._update_agent_strip()

    async def on_unmount(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
        if self.html_view is not None:
            await self.html_view.stop()
        if self.server is not None:
            await self.server.stop()

    # -- guests: other viewers of the session -------------------------------------------

    async def run_guest(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        seat: str,
        info: dict[str, Any],
    ) -> None:
        """Run a viewer for the person at `seat` (see `Session.attach`) over their connection
        to the session's socket, until they leave (see `guest.SocketDriver`). `info` is what
        their client said of itself: its "width" and "height", "colors", "images", whether
        it's a browser ("web"), and its "term_program"."""
        from .guest import SocketDriver

        if self.workspace.seat is None:  # (Each viewer has its own current sheet from now)
            self.workspace.seat = _seat
        images = info.get("images") if info.get("images") in ("sixel", "tgp", "halfcell") else None
        guest = ViewerApp(host=self, seat=seat, images=images, colors=info.get("colors"))
        guest.guest_streams = (reader, writer)
        guest.guest_info = dict(info)
        guest.driver_class = SocketDriver
        self.guests[seat] = guest
        self._hosted = True
        size = (max(int(info.get("width") or 80), 1), max(int(info.get("height") or 24), 1))
        try:
            await guest.run_async(size=size)
        finally:
            self.guests.pop(seat, None)
            guest._left.set()

    async def _on_exit_app(self) -> None:
        """Quitting the host closes its guests' viewers first, saying why."""
        guests = list(self.guests.values())
        for guest in guests:
            guest._say({"type": "goodbye", "text": "The host ended the session."})
            guest.exit()
        if guests:
            waits = asyncio.gather(*(guest._left.wait() for guest in guests))
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(waits, 3)
        await super()._on_exit_app()

    async def run_async(self, **kwargs: Any) -> Any:
        streams = sys.stdout, sys.stderr
        try:
            return await super().run_async(**kwargs)
        finally:
            if self._hosted:  # (Guests redirect them too, and may not have unwound in order)
                sys.stdout, sys.stderr = streams

    def _say(self, data: dict[str, Any]) -> None:
        """Send a guest's client metadata (see `guest`)."""
        from .guest import meta

        if self.guest_streams is not None and not self.guest_streams[1].is_closing():
            self.guest_streams[1].write(meta(data))

    def _print_error_renderables(self) -> None:
        """A guest's errors are for the person at it, not the host's terminal."""
        if self.host is None:
            super()._print_error_renderables()
            return
        for renderable in self._exit_renderables[:1]:
            out = io.StringIO()
            console = Console(
                file=out,
                force_terminal=True,
                color_system=self.console.color_system,
                width=self.size.width,
            )
            console.print(renderable)
            self._say({"type": "error", "text": out.getvalue()})
        self._exit_renderables.clear()

    def _sync_sheets(self) -> None:
        """Add a tab for each sheet another viewer (or an agent) opened or made."""
        for name in self.workspace.sheet_names:
            if name not in self.views:
                self._add_sheet_view(name, show=self.view is None)

    def _update_empty_state(self) -> None:
        has_data = bool(self.views)
        self.grid.display = has_data
        self.query_one("#empty").display = not has_data
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide (and disable) commands that need data until a sheet is open, and ^ but with
        others viewing; dim those that need control while another viewer has it."""
        if action == "control":
            return bool(self.session.viewers)
        if self.view is None and action in _COMMAND_ACTIONS:
            return action in self.NO_DATA_ACTIONS
        if (action, tuple(parameters)) in _CONTROLLED and not self._in_control():
            return None
        return True

    async def run_action(
        self,
        action: str | Any,
        default_namespace: Any = None,
        namespaces: Any = None,
    ) -> bool:
        """Run `action`, unless it's a command that needs control and another viewer has it
        (which says so)."""
        if isinstance(action, str) and default_namespace in (None, self):
            target, name, parameters = parse_action(action)
            if target in ("", "app") and (name, parameters) in _CONTROLLED:
                if not self._require_control():
                    return True
        return await super().run_action(action, default_namespace, namespaces)

    def action_keys(self) -> None:
        """List the keys (?): each command's that runs here, and what it does (dim, if it
        needs control another viewer has). Pressing one runs it, as the key does; T, P, and
        I then list the keys after them."""
        listed = []
        for command in COMMANDS:
            if not command.key or command.id == "help.keys" or command.key == "escape":
                continue  # (Esc closes the list)
            allowed = self.check_action(*parse_action(command.action)[1:])
            if allowed is False:
                continue
            first = command.key.split(",")[0]
            key = command.key_display or self.get_key_display(Binding(first, command.action))
            if first.startswith("ctrl+"):
                key = f"Ctrl+{first.removeprefix('ctrl+').upper()}"  # (Not ^G, which is ^ G)
            listed.append((command, key, allowed is None))
        listed.sort(key=lambda entry: _key_order(entry[1]))

        def done(command_id: str | None) -> None:
            if command_id is not None:
                self.call_later(self.run_action, COMMANDS_BY_ID[command_id].action)

        title = "Keys: press one to do it (Ctrl+P has every command)"
        self.push_screen(KeysMenu(title, listed), done)

    def _in_control(self) -> bool:
        """Whether this viewer has control (see `Session.attach`): always, but while
        another viewer of the session has it."""
        return self.session.in_control(self.seat)

    def _require_control(self) -> bool:
        """True if this viewer has control; otherwise say who does."""
        if self._in_control():
            return True
        holder = self.session.holder or "Another viewer"
        how = "^ takes it back" if self.host is None else "^ asks for it"
        self.notify(f"{escape(holder)} has control · {how}", severity="warning")
        return False

    def action_control(self) -> None:
        """^: ask for control (the host's viewer takes it back at once), or, with control,
        hand it to the first viewer asking for it."""
        session = self.session
        if not session.viewers:
            return
        if not self._in_control():
            if session.ask_control(self.seat) == "taken":
                self.notify("You have control")
            else:
                holder = escape(session.holder or "")
                self.notify(f"Asked {holder} for control: ^ there hands it over")
            return
        if session.requests:
            session.give_control(session.requests[0])
            return
        everyone = [*([] if session.unattended else [session.host_name]), *session.viewers]
        others = [n for n in everyone if n != self._seat_name]
        self.notify(
            f"You have control; {escape(', '.join(others))} can ask for it with ^", timeout=5
        )

    @property
    def _seat_name(self) -> str:
        """The name this viewer's person is known by."""
        return self.seat or self.session.host_name

    # -- side panels ----------------------------------------------------------------

    def on_resize(self, event: Resize) -> None:
        self._layout_panels(event.size.width)

    def _layout_panels(self, width: int | None = None) -> None:
        """Size the open side panels for a window `width` columns wide.

        Beside the grid, panels share what's left after `GRID_MIN_WIDTH` columns, each
        between its smallest and preferred width. If they don't all fit, the ones opened
        first close until they do; if one alone doesn't, it covers the grid as a drawer.
        """
        width = width or self.size.width
        panels = [p for p in self._side_panels() if not p.has_class("hidden")]
        room = width - self.GRID_MIN_WIDTH
        opened = {panel: n for n, panel in enumerate(self._opened)}
        while len(panels) > 1 and room < sum(p.MIN_WIDTH for p in panels):
            first = min(panels, key=lambda p: opened.get(p, -1))
            self._close_panel(first)
            panels.remove(first)
        # Each panel gets its smallest width, then shares what's spare up to its preferred
        spare = room - sum(p.MIN_WIDTH for p in panels)
        for i, panel in enumerate(panels):
            drawer = spare < 0  # (Only ever with one panel open)
            panel.set_class(drawer, "-drawer")
            if drawer:
                panel.styles.width = width
                continue
            extra = min(panel.WIDTH - panel.MIN_WIDTH, spare // (len(panels) - i))
            spare -= extra
            panel.styles.width = panel.MIN_WIDTH + extra

    def _side_panels(self) -> tuple[Widget, ...]:
        return (
            self.steps_panel, self.table_panel, self.plot_panel, self.plugin_panel,
            self.rules_panel, self.inspector,
        )  # fmt: skip

    def _toggle_panel(self, panel: Widget) -> bool:
        """Open or close a side panel; True if it's now open."""
        opening = panel.has_class("hidden")
        if opening:
            panel.remove_class("hidden")
            self._opened = [p for p in self._opened if p is not panel] + [panel]
        else:
            self._close_panel(panel)
        self._layout_panels()
        return opening

    def _close_panel(self, panel: Widget) -> None:
        panel.add_class("hidden")
        if self.focused is not None and panel in self.focused.ancestors_with_self:
            self.grid.focus()
        if panel is self.table_panel:
            self._table_at = None  # (It opens again on the table with every table step)
            if self._pending is not None and self._pending[0] == "table":
                self._end_preview()  # (The proposal waits on, in the steps panel)

    def _close_drawer(self) -> bool:
        """Close a side panel that covers the grid; True if there was one."""
        for panel in self._side_panels():
            if panel.has_class("-drawer") and not panel.has_class("hidden"):
                self._close_panel(panel)
                return True
        return False

    # -- sheets -------------------------------------------------------------------

    def open_target(
        self,
        target: str,
        follow: bool = False,
        table: str | None = None,
        *,
        name: str | None = None,
        union_by_name: bool | None = None,
        ask: bool = True,
    ) -> bool:
        """Open `target` as a new sheet (named `name`, or for the target) and show it.
        Returns False on failure.

        With `follow` (or a ws:// URL), the sheet is live and keeps updating. A database
        opens a sheet for each table and view (or just `table`), showing the first. A glob's
        or a folder's files are read by their columns' names with `union_by_name` (by
        default, as the viewer was started); whose columns differ without it, it asks to
        (or, without `ask`, raises `ColumnsDiffer`: for an agent's call).
        """
        if union_by_name is None:
            union_by_name = self.union_by_name
        if follow or is_stream_target(target):
            try:
                name = self.session.start_stream(
                    target, name=name, stdin=self.stdin_fd if target == "-" else None
                )
            except Exception as e:
                self.notify(f"Couldn't follow {target}: {e}", severity="error", timeout=8)
                return False
            self._following[name] = True
            self._add_sheet_view(name)
            return True
        stdin = io.BytesIO(self.stdin_data) if target == "-" and self.stdin_data else None
        skipped: dict[str, str] = {}
        try:
            names = self.workspace.read_sheets(
                target,
                name=name,
                lazy=self.lazy,
                stdin=stdin,
                table=table,
                on_skip=lambda t, e: skipped.update({t: str(e)}),
                union_by_name=union_by_name,
            )
        except ColumnsDiffer as e:
            if not ask:
                raise
            self._offer_union(target, e)
            return False
        except Exception as e:
            self.notify(
                f"Couldn't open {escape(redact(target))}: {escape(redact(str(e)))}",
                severity="error",
                timeout=8,
            )
            return False
        if table is None and is_bundle(target):
            self._show_bundle(target, names)
            return True
        self._show_opened(names, skipped)
        return True

    def _offer_union(self, target: str, error: ColumnsDiffer) -> None:
        """Ask to open a glob's or a folder's files whose columns differ by the columns'
        names (as `--union-by-name` does)."""

        def opened(ok: bool | None) -> None:
            if ok:
                self.open_target(target, union_by_name=True)

        self.push_screen(
            ConfirmScreen(
                f"{escape(error.why)}.\n\nOpen the files as one table anyway, matching their "
                "columns by name? A column is null in the rows of a file without it. "
                "([b]--union-by-name[/b] opens them so.)",
                "Open",
            ),
            opened,
        )

    def _show_bundle(self, target: str, names: list[str]) -> None:
        """Add views of a bundle's sheets, showing the one it was saved on."""
        current = self.workspace.current_sheet_name
        for name in names:
            self._add_sheet_view(name, show=name == current)
        steps = sum(len(self.workspace.steps(name)) for name in names)
        kept = _listed([_plural(len(names), "sheet"), *([_plural(steps, "step")] * bool(steps))])
        self.notify(f"Opened {kept} from {escape(Path(target).name)}", timeout=6)

    def _show_opened(self, names: list[str], skipped: dict[str, str]) -> None:
        """Add views of just-opened sheets, showing the first (and say what a database
        opened, and which of its tables it `skipped`)."""
        for name in names:
            self._add_sheet_view(name, show=name == names[0])
        source = self.workspace._sources.get(names[0], {})
        if is_database_source(source):
            where = Path(source["path"]).name if "path" in source else source["uri"]
            tables = {"trialforge": "datasets", "excel": "worksheets"}.get(source["format"], "tables")
            opened = f"{len(names)} {tables}" if len(names) > 1 else f"[b]{escape(names[0])}[/b]"
            self.notify(
                f"Opened {opened} from {escape(where)}"
                " · [b]Ctrl+P[/b] › Query database… runs SQL there",
                timeout=6,
            )
        for name, error in skipped.items():
            self.notify(f"Skipped table {name}: {error}", severity="warning", timeout=8)

    def action_open_database(self) -> None:
        self.push_screen(
            PromptScreen(
                "Open a database: a postgres:// or mysql:// connection string, or a DuckDB "
                "or SQLite file\n[dim]Each of its tables and views opens as a sheet[/dim]",
                placeholder="postgres://user:password@host:5432/analytics",
            ),
            self._open_database,
        )

    def _open_database(self, target: str | None) -> None:
        target = (target or "").strip()
        if not target:
            return
        kind = database_format(target)
        if kind is None:
            self.notify(
                f"{escape(redact(target))} isn't a database: give a postgres:// or mysql:// "
                "connection string, or a .duckdb, .sqlite, or .db file",
                severity="warning",
                timeout=8,
            )
        elif kind in SERVERS or "://" in target:
            # (Off the UI thread: a server can be slow, and a dataset's download)
            self.notify(f"Connecting to {escape(redact(target))}…", timeout=10)
            self._connect(target)
        else:
            self.open_target(target)

    @work(thread=True, group="connect", exit_on_error=False)
    def _connect(self, target: str) -> None:
        """Open a database server's tables (off the UI thread: a server can be slow)."""
        skipped: dict[str, str] = {}
        try:
            opened = open_sources(
                target, lazy=self.lazy, on_skip=lambda t, e: skipped.update({t: str(e)})
            )
        except Exception as e:
            message = f"Couldn't connect to {escape(redact(target))}: {escape(redact(str(e)))}"
            self.call_from_thread(self.notify, message, severity="error", timeout=10)
            return
        self.call_from_thread(self._connected, opened, skipped)

    def _connected(self, opened: list[Any], skipped: dict[str, str]) -> None:
        self.clear_notifications()  # (The "Connecting…" one)
        self._show_opened(self.workspace.add_sheets(opened), skipped)

    def _add_sheet_view(self, name: str, *, show: bool = True) -> None:
        self.views[name] = TableView(self.workspace, name)
        self._saved.setdefault(name, self._saved_as(name))
        tabs = self.query_one("#sheets", Tabs)
        tab_id = f"sheet-{len(self.views)}"
        self._tab_sheets[tab_id] = name
        label = Content(name)  # (As it's named, not as markup)
        if self.workspace.is_view(name):
            label = Content.assemble(name, (" (view)", "dim"))
        tabs.add_tab(Tab(label, id=tab_id))
        tabs.set_class(len(self.views) < 2, "hidden")
        if show:
            self.show_sheet(name)
        self._update_empty_state()

    def show_sheet(self, name: str) -> None:
        """Show sheet `name` and select its tab."""
        self._activate_sheet(name)
        # (In the same paint as the sheet, or the old tab shows over it; a just-added tab
        # isn't mounted yet, so it's selected after the next refresh)
        tab_id = next((t for t, n in self._tab_sheets.items() if n == name), None)
        if tab_id is not None and self.query(f"#sheets #{tab_id}"):
            self._sync_tab(name)
        else:
            self.call_after_refresh(self._sync_tab, name)

    def _activate_sheet(self, name: str) -> None:
        if name != self.sheet:
            self._close_find()
            self._close_line()
            if self._pending is not None and self._pending[0] in ("shown", "table"):
                self._end_preview()  # (Each is only a way of looking at its sheet)
            self._table_at = None
        self.sheet = name
        self.workspace._workbook.set_current_sheet(name)
        self.grid.set_view(self.views[name])
        self._data_changed(reset_cursor=False)
        lesson = self._lesson if self._lesson_here() else None
        if lesson is not None and lesson.shown and self._pending is None:
            step, diff = lesson.shown[-1]  # (Back to the lesson where it was)
            self._start_preview(("shown", step, step.label), diff)

    def _sync_tab(self, name: str) -> None:
        tabs = self.query_one("#sheets", Tabs)
        tab_id = next((t for t, n in self._tab_sheets.items() if n == name), None)
        if tab_id is not None and tabs.active != tab_id:
            tabs.active = tab_id

    def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        # Programmatic tab changes post events that can arrive late; only act on
        # the tab that is still active.
        if not self.is_running or event.tab is None or event.tab.id != event.tabs.active:
            return
        name = self._tab_sheets.get(event.tab.id)
        if name in self.views and name != self.sheet:
            self._activate_sheet(name)
            self.grid.focus()

    def action_sheet(self, delta: int) -> None:
        names = list(self.views)
        if len(names) > 1 and self.sheet in names:
            self.show_sheet(names[(names.index(self.sheet) + delta) % len(names)])

    # -- refresh after changes ----------------------------------------------------------

    def _data_changed(self, *, reset_cursor: bool = False) -> None:
        """Re-read the view after a data change and refresh counts and stats."""
        view = self.view
        if view is None:
            return
        self.grid.reload()
        if reset_cursor:
            self.grid.move_cursor(row=0)
        self._update_topbar()
        self._update_status()
        self._update_steps_panel()
        self._count_rows(view)
        self._compute_stats(view)
        if not self.find_bar.has_class("hidden"):
            self._find()  # The matches (and their count) may have changed

    @work(thread=True, exclusive=True, group="count", exit_on_error=False)
    def _count_rows(self, view: TableView) -> None:
        view.row_count()
        self.call_from_thread(self._after_background, view)

    @work(thread=True, exclusive=True, group="stats", exit_on_error=False)
    def _compute_stats(self, view: TableView, *, fresh: bool = False) -> None:
        view.stats(fresh=fresh)
        self.call_from_thread(self._after_background, view)

    def _after_background(self, view: TableView) -> None:
        if view is not self.view:
            return
        self.grid._update_virtual_size()
        self.grid.refresh()
        self._update_topbar()
        self._update_status()
        self._update_inspector()

    def _update_topbar(self) -> None:
        self._update_caption()
        view = self.view
        if view is None:
            return
        where = _source_where(self.workspace._sources.get(view.sheet, {}), view.sheet)
        if self.workspace.is_view(view.sheet):
            where = f"a view in {where}"
        source = self.workspace.derived_from(view.sheet)
        if source is not None:  # (A frequency or pivot sheet)
            where = f"from {source} · f or ! filters {source}"
        rows = view.known_row_count
        shape = _plural(rows, "row") if rows is not None else "counting… rows"
        mode = "lazy" if view.is_lazy else "in memory"
        steps = len(self.workspace._workbook.sheets[view.sheet].transform_steps)
        step_text = f" · {steps} step{'s' if steps != 1 else ''}" if steps else ""
        table_steps = len(self.workspace._workbook.sheets[view.sheet].table_steps)
        step_text += f" · {_plural(table_steps, 'table step')}" if table_steps else ""
        topbar = self.query_one("#topbar", Static)
        # (The keys come first, so a narrow window cuts the description, not them)
        lesson = self._lesson if self._lesson_here() else None
        if lesson is not None:
            done, total = len(lesson.shown), len(lesson.steps)
            keys = "[b]space[/b] next · [b]⌫[/b] back · [b]Esc[/b] leave"
            if done == total:
                keys = "[b]space[/b] finish · [b]⌫[/b] back"
            summary = view.diff.summary() if view.diff is not None else shape
            topbar.update(
                f"[b reverse] LESSON {done}/{total} [/] {keys}   "
                f"[b]{escape(lesson.name)}[/b]  {summary}"
            )
            return
        if self._pending is not None and self._pending[0] == "shown" and view.diff is not None:
            stepping = self.session.demo is not None and self.session.demo["mode"] == "step"
            keys = ("[b]space[/b] next · " if stepping else "") + "[b]Esc[/b] live data"
            topbar.update(
                f"[b reverse] APPLIED [/] {keys}   "
                f"[b]{escape(self._pending[2])}[/b]  {view.diff.summary()}"
            )
            return
        tabled = self._pending is not None and self._pending[0] == "table"
        if self._pending is not None and (view.diff is not None or tabled):
            keys = "[b]a[/b] accept · [b]r[/b] reject"
            if self._pending[0] in ("proposal", "table") and self.session.demo is not None:
                keys = "[b]space[/b] or [b]a[/b] accept · [b]r[/b] reject"
            what = "a table step: the table panel shows it" if tabled else view.diff.summary()
            # (What it does to the rules comes after the keys: they decide on it)
            rules = summary_markup(self._preview_guard())
            keys += f"  {rules}" if rules else ""
            topbar.update(
                f"[b reverse] PREVIEW [/] {keys}   [b]{escape(self._pending[2])}[/b]  {what}"
            )
            return
        if view.at_step is not None:
            total = len(self.workspace.steps(view.sheet))
            topbar.update(
                f"[b reverse] AS OF STEP {view.at_step}/{total} [/] [b]Esc[/b] back to live data"
                f"   [b]{view.sheet}[/b]  {shape} · read-only"
            )
            return
        table = self.workspace.live_table(view.sheet)
        if table is not None:
            if view.sheet in self._frozen:
                behind = _plural(table.total - self._frozen[view.sheet], "new row")
                live = f"[b reverse] FROZEN [/] {behind} · [b]space[/b] to catch up"
            else:
                state = "[b $success]● LIVE[/]" if table.running else "[b]■ ENDED[/]"
                live = f"{state} {table.rate:,.0f} rows/s"
            error = f"  [b $error]{table.error}[/]" if table.error else ""
            topbar.update(
                f"{live}  [b]{view.sheet}[/b]  {shape} × {_plural(len(self.grid.columns), 'col')}"
                f"  [dim]{table.total:,} ingested{step_text}   {escape(where)}[/dim]{error}"
            )
            return
        topbar.update(
            f"[b]{view.sheet}[/b]  {shape} × {_plural(len(self.grid.columns), 'col')}"
            f"  [dim]{mode}{step_text}   {escape(where)}[/dim]"
        )

    def _caption(self) -> tuple[str, str, str, str] | None:
        """The caption over the grid, as (counter, label, what it does, note): in a lesson,
        for a step shown in a demonstration, and for a proposal previewed in one (or with a
        note). None when there's none."""
        view = self.view
        if view is None:
            return None
        lesson = self._lesson if self._lesson_here() else None
        if lesson is not None:
            done, total = len(lesson.shown), len(lesson.steps)
            if lesson.error:
                step = lesson.steps[done]
                return f"{done + 1}/{total}", step.label, f"fails here: {lesson.error}", step.note
            if not lesson.shown:
                counted = f"{total} step{'s' * (total != 1)} on {lesson.where}"
                return f"0/{total}", lesson.name, f"{counted} · space shows the first", ""
            step, diff = lesson.shown[-1]
            return f"{done}/{total}", step.label, lessons.effect(step, diff), step.note
        pending = self._pending
        if pending is None or (view.diff is None and pending[0] != "table"):
            return None
        if pending[0] == "shown":
            step = pending[1]
        elif pending[0] in ("proposal", "table"):
            proposal = next((p for p in self.workspace.proposals if p.id == pending[1]), None)
            step = proposal.step if proposal is not None else None
            if step is None or (self.session.demo is None and not step.note):
                return None
        else:
            return None
        if isinstance(step, TableStep):
            return "", step.label, "changes the table, not the data", step.note
        return "", step.label, lessons.effect(step, view.diff), step.note

    def _update_caption(self) -> None:
        bar = self.query_one("#caption", Static)
        caption = self._caption()
        bar.set_class(caption is None, "hidden")
        if caption is None:
            return
        counter, label, does, note = caption
        line = f"[b]{escape(counter)}[/b]  " if counter else ""
        line += f"[b]{escape(label)}[/b]: {escape(does)}"
        bar.update(line + (f"\n[i]{escape(note)}[/i]" if note else ""))

    def _update_status(self) -> None:
        grid = self.grid
        column = grid.current_column
        if self.view is None or column is None:
            self.query_one("#status", Static).update("")
            return
        row = grid.current_row()
        value = "…" if row is None else format_value(row.get(column))
        if len(value) > 80:
            value = value[:79] + "…"
        dtype = short_type(self.view.schema[column])
        change = grid.cell_change()
        note = ""
        if change is not None:
            kind, old = change
            note = {
                "changed": f"   [b $warning]was[/] {format_value(old)}",
                "removed": "   [b $error]row removed[/]",
                "added": "   [b $success]row added[/]",
            }[kind]
        highlight = self._highlight_note()
        if highlight:
            note += f"   [b $accent]{highlight}[/]"
        self.query_one("#status", Static).update(
            f"row {grid.cursor_row + 1:,} · [b]{column}[/b] [dim]{dtype}[/dim] = {value}{note}"
            "   [dim]Ctrl+P: commands[/dim]"
        )

    def _update_inspector(self) -> None:
        inspector = self.inspector
        if inspector.has_class("hidden") or self.view is None:
            return
        column = self.grid.current_column
        stats = self.view.cached_stats(column) if column else None
        dtype = str(self.view.schema[column]) if column else ""
        inspector.show(column, stats, dtype)

    def on_data_view_cursor_moved(self, event: DataView.CursorMoved) -> None:
        view = self.view
        if view is not None and view.sheet in self._following:
            # Following stops when you move away from the newest row, and resumes at it
            self._following[view.sheet] = self.grid.cursor_row >= self.grid.total_rows - 1
        if self._find_total and (event.row, event.column) != self._find_at:
            self.find_bar.show_count(_plural(self._find_total, "match", "matches"))
        self._update_status()
        self._update_inspector()
        self._update_plugin_panel()
        self._share_selection()

    def on_data_view_rows_loaded(self, event: DataView.RowsLoaded) -> None:
        self._update_status()

    def on_data_view_cell_activated(self, event: DataView.CellActivated) -> None:
        self.action_edit_cell()

    # -- applying changes -------------------------------------------------------------

    def _require_live(self, *, viewing: bool = False) -> bool:
        """True if the live data is shown, and this viewer has control (unless it's only
        `viewing` the data); otherwise explain how to get back to it."""
        view = self.view
        if view is None:
            return False
        if not viewing and not self._require_control():
            return False
        if self._lesson_here():
            self.notify("This sheet is playing a lesson: Esc leaves it first", severity="warning")
            return False
        if self._pending is not None and self._pending[0] == "shown":
            self.notify("This shows a step's changes: Esc goes back to the live data first")
            return False
        if self._pending is not None:
            self.notify("Accept (a) or reject (r) the preview first", severity="warning")
            return False
        if view.at_step is not None:
            self.notify("You're viewing an earlier step; press Esc to return", severity="warning")
            return False
        return True

    def apply_step(self, step: Step) -> bool:
        """Apply a step to the current sheet. Returns False (and notifies) on failure."""
        if not self._require_live():
            return False
        try:
            self.workspace.apply_step(step)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return False
        self.view.invalidate()
        self._data_changed()
        return True

    def run_command(self, command_id: str) -> None:
        """Run a registered command by id (see `commands.COMMANDS`), in the viewer in
        control (an agent's command is for what the person in control sees)."""
        viewer = self._controlling()
        viewer.call_later(viewer.run_action, COMMANDS_BY_ID[command_id].action)

    def _controlling(self) -> ViewerApp:
        """The viewer in control: this one, or one of its guests."""
        guest = self.guests.get(self.session.controller or "")
        return guest if guest is not None and guest.is_running else self

    def goto_column(self, column: str) -> None:
        if column in self.grid.columns:
            self.grid.move_cursor(column=column)
            self.grid.focus()

    def goto(
        self,
        sheet: str,
        *,
        row: int | None = None,
        column: str | None = None,
        extend: bool = False,
        anchor: tuple[int, str] | None = None,
    ) -> dict[str, Any] | None:
        """Show `sheet`, and move the cursor to `row` (a position in the view) and `column`
        (where they're given), selecting from where it was with `extend`, or from `anchor`
        (a row and a column): the HTML view's clicks and drags (see `Session.goto`). Returns
        the selection then, as the HTML view is shown it (see `page_selection`)."""
        with self._context():
            if sheet not in self.views:
                return None
            if sheet != self.sheet:
                self.show_sheet(sheet)
            grid = self.grid
            if column is not None and column not in grid.columns:
                column = None
            if anchor is not None and anchor[1] in grid.columns:
                grid.move_cursor(row=anchor[0], column=anchor[1])
                extend = True
            if row is not None or column is not None:
                grid.move_cursor(row=row, column=column, extend=extend)
            return self.page_selection()

    # -- changes from the HTML view ----------------------------------------------------

    #: Why the HTML view can't change the data, for what the viewer shows instead of it
    #: (its `_mode`)
    PAGE_NOT_LIVE = {
        "lesson": "The viewer is playing a lesson on this sheet: Esc there leaves it first",
        "applied": "The viewer shows a step's changes: Esc there goes back to the live data",
        "preview": "The viewer is previewing a change: accept (a) or reject (r) it there first",
        "history": "The viewer shows an earlier step: Esc there goes back to the live data",
    }

    def page_change(self, sheet: str, proposal: str | None = None) -> str:
        """Why the HTML view can't change `sheet` now ("" if it can). A change there is this
        viewer's, as if it were made here: so this viewer needs control, the sheet in view
        with its live data (or `proposal` previewed, to decide on it), and no dialog open
        (a question it's asking, or the table designer)."""
        if not self._in_control():
            holder = self.session.holder or "Another viewer"
            how = "takes it back" if self.host is None else "asks for it"
            return f"{holder} has control: ^ in the viewer {how}"
        if self.view is None or sheet != self.sheet:
            return "The viewer shows another sheet now"
        if len(self.screen_stack) > 1:
            return "The viewer has a dialog open: finish it there first"
        pending = self._pending
        if pending is not None and pending[0] in ("proposal", "table") and pending[1] == proposal:
            return ""
        return self.PAGE_NOT_LIVE.get(self._mode(), "")

    def _page_ready(self, sheet: str, proposal: str | None = None) -> None:
        why = self.page_change(sheet, proposal)
        if why:
            raise Conflict(why)

    def page_edit(self, sheet: str, row_id: int, column: str, text: str) -> str:
        """Set a cell from the HTML view, as Enter in the grid does: the one in row `row_id`
        (its place in the data) and `column` of `sheet`, to `text` read as the column's type
        (blank, or ∅, is null). A value in an empty text column sets its type. Returns what
        to say of it ("" for nothing); raises `Conflict` if it can't go ahead now, and
        `SessionError` if the value doesn't fit the column."""
        with self._context():
            self._page_ready(sheet)
            if column not in self.grid.columns:
                raise SessionError(f"Unknown column '{column}'")
            return self._page_set([row_id], [column], text)

    def _page_set(self, rows: list[int], columns: list[str], text: str) -> str:
        """Set the cells of `rows` (their places in the data) in `columns` to `text`, from
        the HTML view: read as each column's type, and blank (or ∅) is null. The first
        value in an empty text column sets its type. Returns what to say of it."""
        schema = self.view.schema
        dtypes = [schema[c] for c in columns]
        value = None if is_null_text(text) else text

        def edit(types: list[pl.DataType]) -> Step:
            if len(rows) == 1 and len(columns) == 1:
                cell = typed_value(value, types[0]) if value is not None else None
                return self._cell_step(rows[0], columns[0], cell, types[0])
            params = {"columns": columns, "rows": rows, "value": value}
            return Step("edit_cells", {**params, "dtypes": [str(t) for t in types]})

        if value is not None and len(columns) == 1:
            column, dtype = columns[0], dtypes[0]
            try:
                typed_value(value, dtype)
            except StepError as e:
                raise SessionError(f"{e}: C in the viewer changes {column}'s type") from e
            new = _type_for(value)
            if dtype == pl.String and new != "String" and self._all_null(column):
                # The first value in an empty text column (a new one, say) sets its type
                self._page_apply(Step("cast", {"columns": {column: new}}), edit([getattr(pl, new)]))
                return f"{column} is now {new}"
        try:
            step = edit(dtypes)
        except StepError as e:
            raise SessionError(str(e)) from e
        self._page_apply(step)
        if len(rows) * len(columns) == 1:
            return ""
        return f"{'Set' if value is not None else 'Cleared'} {_cells(len(rows), len(columns))}"

    def page_selection(self) -> dict[str, Any] | None:
        """The selection (or the cursor's cell), as the HTML view is shown it: its rows
        (positions in the view, from the first to the one after the last), its columns, and
        the view's sort (which rows they are). The page sends it back with a change to the
        cells, which are changed only if it's still the selection. (None with no sheet.)"""
        view, grid = self.view, self.grid
        if view is None or not grid.columns:
            return None
        r0, r1, c0, c1 = grid.selection
        sort = [{"column": c, "descending": d} for c, d in view.sort]
        return {"rows": [r0, r1 + 1], "columns": grid.columns[c0 : c1 + 1], "sort": sort}

    def _page_same(self, selection: Any) -> None:
        if selection != self.page_selection():
            raise Conflict("The selection has changed since the page showed it: try again")

    def _page_selected(self, selection: Any) -> tuple[list[int], list[str]]:
        """The rows (their places in the data) and the columns selected, if they're the
        `selection` the page was shown (else `Conflict`; `SessionError` for more than
        `MAX_ROWS` rows)."""
        self._page_same(selection)
        grid = self.grid
        r0, r1, c0, c1 = grid.selection
        count = min(r1 + 1, grid.total_rows) - r0
        if count <= 0:
            raise Conflict("There are no rows there now: try again")
        if count > self.MAX_ROWS:
            raise SessionError(
                f"That's {count:,} rows; to change more than {self.MAX_ROWS:,}, use a step "
                "(the line above, or n in the viewer)"
            )
        rows = [int(r) for r in self.view.fetch(r0, count)[ROW_ID].to_list()]
        return rows, grid.columns[c0 : c1 + 1]

    def page_cells(self, sheet: str, selection: Any, text: str) -> str:
        """Set the selected cells from the HTML view, as Enter in the grid does: if they're
        the `selection` the page was shown (see `page_selection`), to `text`, read as each
        column's type (blank, or ∅, is null). Returns what to say of it; raises `Conflict`
        if it can't go ahead now, and `SessionError` if the value doesn't fit."""
        with self._context():
            self._page_ready(sheet)
            rows, columns = self._page_selected(selection)
            return self._page_set(rows, columns, text)

    def page_copy(self, sheet: str, selection: Any) -> dict[str, Any]:
        """Copy the selected cells from the HTML view, as y does, if they're the `selection`
        the page was shown of `sheet` (else `Conflict`): their `text` (tab-separated, or one
        cell's value), an `html` table of them (for more than one cell: spreadsheets paste
        it as cells), and what's `said` of it. It changes nothing, so it doesn't need
        control; `SessionError` for more than `MAX_ROWS` rows."""
        with self._context():
            if self.view is None or sheet != self.sheet:
                raise Conflict("The viewer shows another sheet now")
            self._page_same(selection)
            rows = self._copied_cells("w in the viewer")
            if not rows:
                raise Conflict("There are no rows there now: try again")
            said = self._copied_said(rows)
            if len(rows) == 1 and len(rows[0]) == 1:
                return {"text": rows[0][0], "said": said}
            return {"text": to_tsv(rows), "html": to_html_table(rows), "said": said}

    #: Characters of a pasted cell the HTML view's paste dialog is sent, at most
    PAGE_PREVIEW_TEXT = 100

    def page_paste(
        self,
        sheet: str,
        selection: Any,
        text: str,
        *,
        place: str | None = None,
        header: bool | None = None,
    ) -> dict[str, Any]:
        """Paste `text` from the HTML view, as pasting into the grid does, if the cells
        selected are the `selection` the page was shown: a value sets them (as `page_cells`
        does), and a table (rows and columns, from a spreadsheet or a web page) goes where
        `place` says, as the viewer's paste dialog puts it: into the cells from the first of
        them ("cells"), after the last row ("rows"), or as a new sheet ("sheet"), its first
        row taken as names with `header` (by default, if it looks like names). A line with
        commas is a value ("Smith, Ana"), not a row.

        Returns what's `said` of it (and, for a new sheet, its name, `made`), or, for a
        table without a `place`, what the page's dialog `ask`s with (see `_page_ask`)."""
        with self._context():
            self._page_ready(sheet)
            table = parse_table(text)
            if table is not None and table.separator == "," and table.num_rows == 1:
                table = None
            if table is None:
                value = text.strip("\r\n")
                if not value.strip():
                    raise SessionError("There's nothing to paste")
                rows, columns = self._page_selected(selection)
                return {"said": self._page_set(rows, columns, value) or f"Pasted into {columns[0]}"}
            self._page_same(selection)
            if place is None:
                return {"ask": self._page_ask(table)}
            if place not in PLACES:
                raise SessionError(f"place must be one of {', '.join(PLACES)}")
            header = table.has_headers if header is None else header
            grid = self.grid
            r0, _, c0, _ = grid.selection
            described = place_notes(table, header, grid.columns, (r0, c0), max_rows=self.MAX_ROWS)
            why, problem = described[place]
            if problem:
                raise SessionError(f"Not {PLACES[place].lower()}: {why}")
            if place == "sheet":
                name, said = self._paste_sheet(table, header)
                return {"said": said, "made": name}
            try:
                self._paste_table(table, place, header)
            except (StepError, ValueError) as e:
                raise SessionError(str(e)) from e
            body = table.body(header)
            if place == "rows":
                return {"said": f"Pasted {_plural(len(body), 'row')} at the end"}
            return {"said": f"Pasted {_cells(len(body), table.num_cols)}"}

    def _page_ask(self, table: PastedTable) -> dict[str, Any]:
        """What the HTML view's paste dialog shows of `table`, as the viewer's does: where
        it's `from`, whether its first row may be names (`names`), and if it looks like they
        are (`header`), whether it has more columns than are shown (`wide`), and the table
        both ways (`choices`, without names and with them): each with its `size`, its
        `names`, its first `rows` (and how many `more`), what each of its `places` says (or
        why it can't take it: a `problem`), and the place to pick (`default`)."""
        grid, cut = self.grid, self.PAGE_PREVIEW_TEXT
        r0, _, c0, _ = grid.selection
        choices = []
        for header in (False, True):
            body = table.body(header)
            described = place_notes(table, header, grid.columns, (r0, c0), max_rows=self.MAX_ROWS)
            default = default_place(table, header, grid.columns)
            if described[default][1]:
                default = next(p for p, (_, problem) in described.items() if not problem)
            names = column_names(table.rows[0], table.num_cols) if header else None
            choices.append(
                {
                    "size": table_size(len(body), table.num_cols),
                    "names": [n[:cut] for n in names[:PREVIEW_COLUMNS]] if names else None,
                    "rows": [[c[:cut] for c in r[:PREVIEW_COLUMNS]] for r in body[:PREVIEW_ROWS]],
                    "more": max(len(body) - PREVIEW_ROWS, 0),
                    "places": [
                        {"place": p, "title": PLACES[p], "note": note, "problem": problem}
                        for p, (note, problem) in described.items()
                    ],
                    "default": default,
                }
            )
        return {
            "from": "a web page" if table.web_style else "the clipboard",
            "names": table.num_rows > 1,
            "header": table.has_headers,
            "wide": table.num_cols > PREVIEW_COLUMNS,
            "choices": choices,
        }

    def page_undo(self, sheet: str, *, redo: bool = False) -> str:
        """Undo the last change to `sheet` from the HTML view (or, with `redo`, redo the
        last one undone), as u (U) does. Returns what to say of it; raises `Conflict` if it
        can't go ahead now, and `SessionError` if there's nothing to undo (redo)."""
        with self._context():
            self._page_ready(sheet)
            ws = self.workspace
            op = ws.undoable(sheet, redo=redo)
            try:
                ws.redo(sheet) if redo else ws.undo(sheet)
            except ValueError as e:
                raise SessionError(str(e)) from e
            self._undone()
            return f"{'Redid' if redo else 'Undid'}: {op_label(op)}"

    @staticmethod
    def _cell_step(row_id: int, column: str, value: Any, dtype: pl.DataType) -> Step:
        params = {"row": row_id, "column": column, "value": value, "dtype": str(dtype)}
        return Step("edit_cell", params)

    def _page_apply(self, *steps: Step) -> None:
        """Apply steps from the HTML view to the sheet in view: all of them, or none if one
        fails (which raises `SessionError`, saying why)."""
        ws, sheet, done = self.workspace, self.view.sheet, 0
        try:
            for step in steps:
                ws.apply_step(step)
                done += 1
        except (StepError, ValueError) as e:
            for _ in range(done):
                ws.undo(sheet)  # (Don't leave a column's type changed for nothing)
            raise SessionError(str(e)) from e
        finally:
            if done:
                self.view.invalidate()
                self._data_changed()

    def page_line(self, sheet: str, text: str) -> str:
        """Run a line of steps from the HTML view, as the command line (:) does: all of its
        steps, or none if one fails (raising `SessionError`), or go to its row. Returns what
        to say of it."""
        text = text.strip()
        with self._context():
            if re.fullmatch(r"-?\d[\d,_]*", text) and self.view is not None:
                if sheet == self.sheet:
                    self.goto_row(text)
                return ""
            self._page_ready(sheet)
            ws = self.workspace
            step = self._sheet_step(text)
            if step is not None:  # (A model's results, say: a sheet of their own)
                try:
                    made = ws.derive_sheet(step, sheet_name=sheet)
                except (StepError, ValueError) as e:
                    raise SessionError(str(e)) from e
                self._show_derived(made)
                return f"Made the sheet {made} of {step.label}"
            before, steps = len(ws.table_steps(sheet)), len(ws.steps(sheet))
            try:
                ws.do(text)
            except (StepError, ValueError) as e:
                raise SessionError(str(e)) from e
            self.view.invalidate()
            self._data_changed()
            if len(ws.table_steps(sheet)) > before:
                self._open_table_panel()  # (Table steps change the table, not the data in view)
            added = len(ws.steps(sheet)) - steps + len(ws.table_steps(sheet)) - before
            return f"Added {_plural(added, 'step')}" if added > 0 else ""

    def page_decide(
        self, sheet: str, proposal_id: str, accept: bool, *, confirmed: bool = False
    ) -> str:
        """Accept or reject a proposal from the HTML view, as a and r do: `proposal_id`, one
        waiting on `sheet` (previewed in the viewer, or not). Accepting one that breaks
        error rules raises `Unconfirmed`, asking, unless it's `confirmed`. Returns what to
        say of it."""
        with self._context():
            self._page_ready(sheet, proposal_id)
            ws = self.workspace
            proposal = next((p for p in ws.pending(sheet) if p.id == proposal_id), None)
            if proposal is None:
                raise Conflict("That proposal isn't waiting any more")
            label = f"{proposal.step.label} ({proposal.author})"
            breaks = [c for c in proposal.guard or [] if c.blocks]
            if accept and breaks and not confirmed:
                lines = "\n".join(f"  {c.text()}" for c in breaks)
                raise Unconfirmed(
                    f"{label} breaks rules the data is checked against:\n\n{lines}"
                    "\n\nAccept it anyway?"
                )
            pending = self._pending
            try:
                if pending is not None and pending[1] == proposal_id:  # (It's previewed)
                    if accept:
                        ws.accept(proposal_id)
                    else:
                        ws.reject(proposal_id)
                    self._end_preview()
                    self._preview_next()
                else:
                    self._settle(proposal, accept)
            except (StepError, ValueError) as e:
                raise SessionError(str(e)) from e
            return f"{'Accepted' if accept else 'Rejected'} {label}"

    # -- the HTML view ----------------------------------------------------------------

    def open_browser(self, url: str) -> bool:
        """Open `url` in the person's browser, if there's one here (not over SSH, say).
        (Tests and the demo recorder put something else here.)"""
        return browse(url)

    async def action_html_view(self) -> None:
        """Open the HTML view: the sheet in a browser, following the viewer (B). A guest's
        is its own, following it, and its client opens it (`sweet attach`'s, or `sweet
        web`'s browser) if it's on this machine. Else, say where it is, to forward its port."""
        guest = self.host is not None
        if self.html_view is None:
            try:  # (A guest's on a port of its own: the host's may be SWEET_HTML_PORT)
                viewer = self if guest else None
                view = HtmlView(self.session, port=0 if guest else None, viewer=viewer)
                await view.start()
            except (OSError, ValueError) as e:  # (The port's taken, or SWEET_HTML_PORT is bad)
                self.notify(f"The HTML view can't start: {e}", severity="error", timeout=10)
                return
            self.html_view = view
        view = self.html_view
        if guest:
            opened = await self._guest_open(view.url)
        else:
            opened = await asyncio.to_thread(self.open_browser, view.launcher())
        if opened:
            self.notify(
                "Opened the HTML view in the browser: it follows the viewer, and what's done "
                "there (a click, a cell edited, a step) is done here",
                timeout=6,
            )
            return
        port = view.port
        self.notify(
            f"The HTML view is at {escape(view.url)}\n"
            f"Over SSH, forward its port to open it there: ssh -L {port}:127.0.0.1:{port} HOST, "
            f"or rex forward open {escape(view.url)}",
            title="HTML view",
            timeout=30,
        )

    async def _guest_open(self, url: str) -> bool:
        """Ask a guest's client to open `url` (its HTML view's, on this machine), and whether
        it did: not if it's on another (or a browser on a network), nor if it doesn't say in
        `OPEN_WAIT` seconds (an older Sweet's)."""
        self._opening = asyncio.get_running_loop().create_future()
        self._say({"type": "open_url", "url": url, "new_tab": True, "local": True})
        try:
            return await asyncio.wait_for(self._opening, self.OPEN_WAIT)
        except asyncio.TimeoutError:
            return False
        finally:
            self._opening = None

    def guest_opened(self, ok: bool) -> None:
        """A guest's client opened its HTML view (`ok`), or couldn't (see `guest`)."""
        if self._opening is not None and not self._opening.done():
            self._opening.set_result(ok)

    def action_goto_row(self) -> None:
        view = self.view
        if view is None:
            return
        known = view.known_row_count
        rows = f"1 to {known:,}" if known is not None else "from 1"
        self.push_screen(
            PromptScreen(f"Go to row ({rows}; -1 is the last)", placeholder="A row number"),
            self.goto_row,
        )

    def goto_row(self, text: str | None) -> None:
        """Move the cursor to row `text` (counting from 1, or back from the end if it's
        negative), or as near it as there's a row."""
        text = (text or "").strip()
        if not text or self.view is None:
            return
        try:
            number = int(text.replace(",", "").replace("_", ""))
        except ValueError:
            self.notify(f"{escape(text)} isn't a row number", severity="warning")
            return
        grid = self.grid
        if number < 0 or number > grid.total_rows:
            grid.count_rows()  # (A lazy view's count may not be known yet)
        total = grid.total_rows
        row = number - 1 if number >= 0 else total + number
        if not 0 <= row < total:
            self.notify(
                f"There's no row {number:,} (the sheet has {_plural(total, 'row')})",
                severity="warning",
            )
        grid.move_cursor(row=min(max(row, 0), max(total - 1, 0)))
        grid.focus()

    # -- actions ------------------------------------------------------------------

    def action_sort(self, descending: bool) -> None:
        column = self.grid.current_column
        if column is None or not self._require_live(viewing=True):
            return
        self.view.toggle_sort(column, descending)
        self.grid.reload()
        self.grid.move_cursor(row=0)

    def action_clear_sort(self) -> None:
        if self.view is not None and self.view.sort:
            self.view.set_sort([])
            self.grid.reload()
            self._update_status()  # (The rows may be cached from before the sort: no load)

    def action_filter_value(self, exclude: bool) -> None:
        column = self.grid.current_column
        row = self.grid.current_row()
        if self.view is None or column is None or row is None:
            return
        if self.workspace.derived_from(self.view.sheet) is not None:
            self._drill_down(exclude)  # (A frequency or pivot sheet filters its sheet)
            return
        self._filter_on(column, row.get(column), exclude=exclude)

    def _filter_on(self, column: str, value: Any, *, exclude: bool = False) -> None:
        try:
            step = value_filter_step(column, value, self.view.schema[column], exclude=exclude)
        except StepError as e:
            self.notify(str(e), severity="warning")
            return
        if self.apply_step(step):
            self.grid.move_cursor(row=0)
            self.notify(f"[b]{escape(self.view.sheet)}[/b]: {escape(step.label)} · u undoes it")

    def on_inspector_filter_requested(self, event: Inspector.FilterRequested) -> None:
        self._filter_on(event.column, event.value)

    # -- frequency and pivot sheets ----------------------------------------------------

    def action_count_values(self) -> None:
        """A frequency sheet: the values of the column (or of the selected columns, each
        combination), and how many rows have each."""
        view = self.view
        if view is None or self.grid.current_column is None or not self._require_live():
            return
        columns = self._selected_columns()
        named = "_".join(columns) if len(columns) <= 2 else "values"
        made = self._derive(Step("count", {"columns": columns}), f"{view.sheet}_{named}_count")
        if made is not None:
            counted = columns[0] if len(columns) == 1 else f"{len(columns)} columns"
            self.notify(
                f"[b]{escape(made)}[/b]: the values of {escape(counted)}, counted · f or ! "
                f"on a row filters {escape(view.sheet)} by it",
                timeout=8,
            )

    def action_pivot(self) -> None:
        """The pivot builder, which makes a pivot sheet."""
        view = self.view
        column = self.grid.current_column
        if view is None or column is None or not self._require_live():
            return
        rows = [c for c in self._selected_columns() if c != column]
        source = view.sheet

        def make(step: Step) -> str | None:
            # (Made here, so a pivot that fails says why in the form)
            return self.workspace.derive_sheet(
                step, sheet_name=source, name=f"{source}_{step.params['on']}_pivot"
            )

        def done(result: tuple[Step, str] | None) -> None:
            if result is None:
                return
            self._show_derived(result[1])
            self.notify(
                f"[b]{escape(result[1])}[/b]: {escape(result[0].label)} · f or ! on a cell "
                f"filters {escape(source)} by its row (and column)",
                timeout=8,
            )

        columns = list(self.grid.columns)
        self.push_screen(PivotForm(source, columns, make, on=column, rows=rows), done)

    def _derive(self, step: Step, name: str) -> str | None:
        """Make a sheet of what `step` makes of this one (see `Workspace.derive_sheet`) and
        show it; its name, or None if the step fails (saying why)."""
        try:
            made = self.workspace.derive_sheet(step, sheet_name=self.view.sheet, name=name)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return None
        self._show_derived(made)
        return made

    # -- the SQL editor -----------------------------------------------------------------

    def action_sql_editor(self) -> None:
        """The SQL editor: a DuckDB query over the open sheets, which runs as a step of this
        sheet if it reads only this one, and makes a new sheet otherwise."""
        view = self.view
        if view is None or not self._require_live():
            return
        sheet = view.sheet
        sheets = self.workspace._workbook.sheets
        tables = {
            name: [c for c in frame_schema(sheets[name].frame).names() if not is_internal(c)]
            for name in self.workspace.sheet_names
            if sheets[name].frame is not None
        }

        def describe(sql: str) -> str:
            read = self.workspace.sheets_read(sql)
            if read == [sheet]:
                return f"Reads {sheet}: runs as a sql step of {sheet}"
            what = f"Reads {sheets_listed(read)}" if read else "Reads no sheet"
            return f"{what}: makes a new sheet"

        def run(sql: str) -> str:
            # (Run here, so a query that fails says why in the editor)
            self.workspace.query(sql)
            made = self.workspace.current_sheet_name
            return made if made != sheet else ""

        def done(made: str | None) -> None:
            if made is None:
                return
            if made:
                self._show_derived(made)
                read = self.workspace.pipeline(made).source or {}
                self.notify(
                    f"[b]{escape(made)}[/b]: the rows of the query, as a new sheet · "
                    f"{escape(describe_query(read))}",
                    timeout=8,
                )
                return
            self.view.invalidate()
            self._data_changed()
            self.notify(f"[b]{escape(sheet)}[/b]: the query, as a sql step · u undoes it")

        self.push_screen(SqlEditor(sheet, tables, describe, run), done)

    def _show_derived(self, name: str) -> None:
        self._saved[name] = ()  # (Its steps are saved nowhere yet)
        self._add_sheet_view(name)
        self.grid.focus()

    def _drill_down(self, exclude: bool) -> None:
        """f (or !) on a frequency or pivot sheet: filter the sheet it came from to the rows
        behind the row under the cursor, or the selected rows (or to all the others)."""
        if not self._require_live():
            return
        sheet = self.view.sheet
        source = self.workspace.derived_from(sheet)
        target = self.views.get(source)
        if target is None:
            return
        if target.at_step is not None:
            self.notify(f"{source} shows an earlier step: Esc there goes back to its live data")
            return
        grid = self.grid
        r0, r1, _, _ = grid.selection
        count = min(r1 + 1, grid.total_rows) - r0
        if count > self.MAX_ROWS:
            self.notify(
                f"That's {count:,} rows; filter {source} by at most {self.MAX_ROWS:,} at once",
                severity="warning",
            )
            return
        rows = self.view.fetch(r0, count).to_dicts()
        try:
            step = self.workspace.drill_down(
                sheet, rows, column=grid.current_column, exclude=exclude
            )
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        target.invalidate()
        self.show_sheet(source)
        self.grid.move_cursor(row=0)
        self.notify(f"[b]{escape(source)}[/b]: {escape(step.label)} · u undoes it")

    # -- editing cells, rows, and columns ----------------------------------------------

    def _selected_columns(self) -> list[str]:
        """The selected columns (the cursor's column if nothing is selected)."""
        _, _, c0, c1 = self.grid.selection
        return self.grid.columns[c0 : c1 + 1]

    def _view_row(self, row_id: int) -> int:
        """Where the row at position `row_id` of the data is in the (maybe sorted) view."""
        view = self.view
        if not view.sort:
            return row_id
        found = (
            view.frame()
            .with_row_index("__sweet_pos")
            .filter(pl.col(ROW_ID) == row_id)
            .select("__sweet_pos")
            .collect()
        )
        return int(found.item()) if found.height else row_id

    def action_edit_cell(self) -> None:
        grid = self.grid
        column = grid.current_column
        row = grid.current_row()
        if column is None or row is None or not self._require_live():
            return
        r0, r1, c0, c1 = grid.selection
        if (r0, c0) != (r1, c1):
            rows = min(r1 + 1, grid.total_rows) - r0
            if rows > self.MAX_ROWS:
                self._selected_rows("change")  # Says why not
                return
            size = f"{_plural(rows, 'row')} × {_plural(c1 - c0 + 1, 'column')}"
            prompt = f"Set {rows * (c1 - c0 + 1):,} cells ({size}) · blank for null"
            self.push_screen(PromptScreen(prompt), self._set_cells)
            return
        current = row.get(column)
        shown = "" if current is None else str(current)
        self.push_screen(
            PromptScreen(f"Edit [b]{column}[/b] (row {grid.cursor_row + 1:,}) · blank for null", shown),
            self._set_cells,
        )

    def _set_cells(self, text: str | None) -> None:
        """Set the selected cells (or the cell under the cursor) to `text`, read as each
        column's type; blank is null (in a text column too, and so is ∅, as a null is
        shown). A value that doesn't fit one column offers to change the column's type."""
        if text is None or not self._require_live():
            return
        rows = self._selected_rows("change")
        columns = self._selected_columns()
        if not rows or not columns:
            return
        dtypes = [self.view.schema[c] for c in columns]
        value = None if is_null_text(text) else text
        one = len(rows) == 1 and len(columns) == 1

        def edit(types: list[pl.DataType]) -> bool:
            if one:
                cell = value
                if cell is not None:
                    blank = not cell.strip() and types[0] != pl.String
                    cell = None if blank else typed_value(cell, types[0])
                return self._edit_cell(rows[0], columns[0], cell, types[0])
            params = {"columns": columns, "rows": rows, "value": value}
            return self.apply_step(
                Step("edit_cells", {**params, "dtypes": [str(t) for t in types]})
            )

        if value is not None and len(columns) == 1 and (value.strip() or dtypes[0] == pl.String):
            column, dtype = columns[0], dtypes[0]
            try:
                typed_value(value, dtype)
            except StepError:
                self._edit_with_new_type(column, value, dtype, lambda new: edit([new]))
                return
            if dtype == pl.String and _type_for(value) != "String" and self._all_null(column):
                # The first value in an empty text column (a new one, say) sets its type
                self._edit_with_new_type(column, value, dtype, lambda new: edit([new]), ask=False)
                return
        edit(dtypes)

    def _edit_cell(self, row_id: int, column: str, value: Any, dtype: pl.DataType) -> bool:
        return self.apply_step(self._cell_step(row_id, column, value, dtype))

    def _edit_with_new_type(
        self,
        column: str,
        text: str,
        dtype: pl.DataType,
        edit: Callable[[pl.DataType], bool],
        *,
        ask: bool = True,
    ) -> None:
        """Change `column` to a type `text` fits (asking first, with `ask`), then make the
        edit (`edit(new type)`, which says if it worked)."""
        new = _type_for(text)

        def convert(ok: bool | None) -> None:
            if not ok or not self.apply_step(Step("cast", {"columns": {column: new}})):
                return
            if not edit(getattr(pl, new)):
                self._history("undo")  # Don't leave the type changed for nothing
            elif not ask:
                self.notify(f"{column} is now {new}")

        if not ask:
            convert(True)
            return
        self.push_screen(
            ConfirmScreen(
                f"[b]{escape(text)}[/b] isn't a valid {dtype_name(dtype)}, the type of "
                f"[b]{escape(column)}[/b]. Change {escape(column)} to {new}?",
                "Change type",
            ),
            convert,
        )

    def _selected_rows(self, verb: str) -> list[int] | None:
        """Where the selected rows (or the cursor's) are in the data, in the view's order;
        None if there are more than `MAX_ROWS` (saying so, for what `verb` would do)."""
        grid = self.grid
        r0, r1, _, _ = grid.selection
        count = min(r1 + 1, grid.total_rows) - r0
        if count <= 0:
            return None
        if count > self.MAX_ROWS:
            instead = "filter them out (! or n)" if verb == "delete" else "use a step (n)"
            self.notify(
                f"That's {count:,} rows; to {verb} more than {self.MAX_ROWS:,}, {instead}",
                severity="warning",
                timeout=8,
            )
            return None
        return [int(r) for r in self.view.fetch(r0, count)[ROW_ID].to_list()]

    def action_clear_cells(self) -> None:
        """Set the selected cells (or the cell under the cursor) to null."""
        if not self._require_live():
            return
        rows = self._selected_rows("clear")
        columns = self._selected_columns()
        if not rows or not columns:
            return
        schema = self.view.schema
        if len(rows) == 1 and len(columns) == 1:
            self._edit_cell(rows[0], columns[0], None, schema[columns[0]])
            return
        dtypes = [str(schema[c]) for c in columns]
        params = {"columns": columns, "rows": rows, "value": None, "dtypes": dtypes}
        self.apply_step(Step("edit_cells", params))

    def _copied_cells(self, save: str = "w") -> list[list[str]]:
        """The selected cells (or the cell under the cursor) as y copies them: each row's
        values as text (none if there are no rows there).

        Raises:
            SessionError: For more than `MAX_ROWS` rows (saying to save the data, `save`).
        """
        grid, view = self.grid, self.view
        if view is None or grid.current_column is None:
            return []
        r0, r1, c0, c1 = grid.selection
        count = min(r1 + 1, grid.total_rows) - r0
        if count <= 0:
            return []
        if count > self.MAX_ROWS:
            raise SessionError(
                f"That's {count:,} rows; to copy more than {self.MAX_ROWS:,}, save the data "
                f"({save})"
            )
        rows = view.fetch(r0, count).select(grid.columns[c0 : c1 + 1]).rows()
        return [[typed_text(v) for v in row] for row in rows]

    @staticmethod
    def _copied_said(rows: list[list[str]]) -> str:
        cells = "1 cell" if len(rows) * len(rows[0]) == 1 else _cells(len(rows), len(rows[0]))
        return f"Copied {cells}"

    def action_copy_cells(self) -> None:
        """Copy the selected cells (or the cell under the cursor) as tab-separated text,
        which spreadsheets paste as cells."""
        try:
            rows = self._copied_cells()
        except SessionError as e:
            self.notify(str(e), severity="warning", timeout=8)
            return
        if not rows:
            return
        text = rows[0][0] if len(rows) == 1 and len(rows[0]) == 1 else to_tsv(rows)
        self.copy_to_clipboard(text)
        if self.system_clipboard:
            write_clipboard(text)
        self.notify(self._copied_said(rows))

    def action_paste(self) -> None:
        """Paste the clipboard (the system's, or else what Sweet copied last)."""
        text = read_clipboard() if self.system_clipboard else None
        if text is None:
            text = self.clipboard
        if not text:
            self.notify("The clipboard is empty", severity="warning")
            return
        self.paste(text)

    def on_paste(self, event: events.Paste) -> None:
        """Text pasted into the terminal (Cmd+V, say) goes into the grid."""
        if self.screen.is_modal or (self.focused is not None and self.focused is not self.grid):
            return
        event.stop()
        self.paste(event.text)

    def paste(self, text: str) -> None:
        """Paste `text`: a value sets the selected cells; a table (from a spreadsheet or
        a web page) asks where it goes."""
        if not self._require_control():
            return
        table = parse_table(text)
        view = self.view
        if table is None:
            value = text.strip("\r\n")
            if not value.strip():
                return
            if view is None:
                self.notify("Paste a table (rows and columns) to open it as a sheet")
            else:
                self._set_cells(value)
            return
        why_not = ""
        if view is None:
            why_not = "no sheet is open"
        elif self._pending is not None:
            why_not = "not into a preview"
        elif view.at_step is not None:
            why_not = "not into an earlier step"
        r0, _, c0, _ = self.grid.selection
        self.push_screen(
            PasteScreen(
                table,
                lambda place, header: self._paste_table(table, place, header),
                columns=None if why_not else self.grid.columns,
                start=(r0, c0),
                max_rows=self.MAX_ROWS,
                why_not=why_not,
            )
        )

    def _paste_table(self, table: PastedTable, place: str, header: bool) -> None:
        """Paste `table` into the cells at the cursor, as new rows, or as a new sheet.

        Raises:
            StepError: If it doesn't fit (the paste dialog shows why).
        """
        body = table.body(header)
        if place == "sheet":
            self._paste_sheet(table, header)
            return
        grid, view = self.grid, self.view
        schema = view.schema
        r0, _, c0, _ = grid.selection
        if place == "cells":
            columns = cell_columns(table, grid.columns, c0)
            picks = list(enumerate(columns))
            found = view.fetch(r0, len(body))[ROW_ID].to_list()
            rows = [int(r) for r in found] + [None] * (len(body) - len(found))
            about = f"Paste {_cells(len(body), len(columns))} at row {r0 + 1:,}"
        else:
            picks = list(row_columns(table, header, grid.columns).items())
            columns = [c for _, c in picks]
            rows = [None] * len(body)
            about = f"Paste {_plural(len(body), 'row')} at the end"
        values = [[_pasted_value(row[j], schema[c]) for j, c in picks] for row in body]
        params = {"columns": columns, "rows": rows, "values": values}
        step = Step(
            "edit_cells",
            {**params, "dtypes": [str(schema[c]) for c in columns]},
            description=about,
        )
        before = view.row_count() if place == "rows" else 0
        self.workspace.apply_step(step)  # (Raises, for the dialog to show)
        view.invalidate()
        self._data_changed()
        # Select what was pasted
        if place == "cells":
            first, last = (r0, c0), (r0 + len(body) - 1, c0 + len(columns) - 1)
        else:
            places = [grid.columns.index(c) for c in columns]
            first, last = (before, min(places)), (before + len(body) - 1, max(places))
        if view.sort:
            grid.move_cursor(row=first[0], column=first[1])
            return
        grid.count_rows()
        grid.move_cursor(row=last[0], column=last[1])
        grid.move_cursor(row=first[0], column=first[1], extend=True)

    def _paste_sheet(self, table: PastedTable, header: bool) -> tuple[str, str]:
        """Paste `table` as a new sheet (its first row as names, with `header`), and show
        it. Returns its name, and what's said of it."""
        name = self.workspace.make_sheet(table_frame(table, header), "pasted")
        self._saved[name] = None  # (It's only on the clipboard)
        self._add_sheet_view(name)
        said = f"Pasted {_cells(len(table.body(header)), table.num_cols)} as the sheet {name}"
        self.notify(said)
        return name, said

    # -- find and replace ----------------------------------------------------------

    def action_find(self, replace: bool = False) -> None:
        """Open the find bar (in the replacement, with `replace`). It searches the
        selected columns, or every column."""
        grid = self.grid
        if self.view is None:
            return
        self._close_line()
        bar = self.find_bar
        if bar.has_class("hidden"):
            _, _, c0, c1 = grid.selection
            self._find_scope = grid.columns[c0 : c1 + 1] if grid.anchor is not None else None
            self._find_origin = (grid.cursor_row, grid.cursor_column)
        scope = self._find_scope
        bar.open("every column" if scope is None else _listed(scope), replace=replace)
        self._find()

    def _find_columns(self) -> list[str]:
        columns = self.grid.columns
        if self._find_scope is None:
            return columns
        return [c for c in self._find_scope if c in columns]

    def _find_exprs(self) -> dict[str, pl.Expr]:
        """The find bar's search, as a `match_expr` per column it can match in.

        Raises:
            StepError: If the search is an invalid regular expression.
        """
        bar, schema = self.find_bar, self.view.schema
        if not bar.query:
            return {}
        exprs = {}
        for column in self._find_columns():
            expr = match_expr(
                column, schema[column], bar.query, match=bar.match, ignore_case=bar.ignore_case
            )
            if expr is not None:
                exprs[column] = expr
        return exprs

    def _find(self, jump: str | None = None) -> None:
        """Search (again, after the search or the data changed), marking the matches and
        counting them. With `jump`, go to a match: the "first" from where the cursor was
        when the bar opened, or the "next" or "previous" one from the cursor."""
        self._find_generation += 1
        self._find_total = None
        bar, grid, view = self.find_bar, self.grid, self.view
        if view is None:
            return
        try:
            exprs = self._find_exprs()
        except StepError as e:
            grid.set_find(None)
            bar.show_count("")
            bar.show_note(str(e))
            return
        bar.show_note()
        grid.set_find(exprs)
        if not bar.query:
            bar.show_count("")
        elif not exprs:
            bar.show_count("no matches", none=True)
        else:
            bar.show_count("…")
            at = self._find_origin if jump == "first" else (grid.cursor_row, grid.cursor_column)
            self._search(view, exprs, grid.columns, at, jump, self._find_generation)

    @work(thread=True, exclusive=True, group="find", exit_on_error=False)
    def _search(
        self,
        view: TableView,
        exprs: dict[str, pl.Expr],
        columns: list[str],
        at: tuple[int, int],
        jump: str | None,
        generation: int,
    ) -> None:
        try:
            frame = view.frame()
            target = None
            if jump is not None:
                backwards, inclusive = jump == "previous", jump == "first"
                target = next_match(
                    frame, exprs, columns, at, backwards=backwards, inclusive=inclusive
                )
                if target is not None:
                    view.row_count()  # The cursor goes no further than rows known to exist
            total, which = count_matches(frame, exprs, columns, at=target or at)
        except Exception as e:  # Reading data can fail (bad values, network)
            message = str(e).strip().splitlines()[0][:200]
            self.call_from_thread(self._found, view, generation, None, None, message)
            return
        self.call_from_thread(self._found, view, generation, target, total, which)

    def _found(
        self,
        view: TableView,
        generation: int,
        target: tuple[int, int] | None,
        total: int | None,
        which: int | str | None,
    ) -> None:
        if generation != self._find_generation or view is not self.view:
            return  # A search since, or another sheet
        bar, grid = self.find_bar, self.grid
        if total is None:
            bar.show_count("")
            bar.show_note(f"Couldn't search: {which}")
            return
        if target is not None:
            grid._update_virtual_size()
            grid.move_cursor(row=target[0], column=target[1])
        self._find_at = target or (grid.cursor_row, grid.cursor_column)
        self._find_total = total
        if not total:
            bar.show_count("no matches", none=True)
        elif which is not None:
            bar.show_count(f"{which:,} of {total:,}")
        else:
            bar.show_count(_plural(total, "match", "matches"))

    def on_find_bar_changed(self, event: FindBar.Changed) -> None:
        self._find("first")

    def on_find_bar_next(self, event: FindBar.Next) -> None:
        self._find("previous" if event.backwards else "next")

    def on_find_bar_closed(self, event: FindBar.Closed) -> None:
        self._close_find()

    def on_find_bar_replace(self, event: FindBar.Replace) -> None:
        """Preview replacing every match: in text columns (whole cells: in columns that
        can hold the value)."""
        bar, view = self.find_bar, self.view
        if view is None or not self._require_live():
            return
        query, match = bar.query, bar.match
        if not query:
            bar.show_note("Type the text to find")
            return
        schema = view.schema
        columns = self._find_columns()
        if match == "cell":
            fits = [match_expr(c, schema[c], query, match="cell") is not None for c in columns]
            targets = [c for c, fit in zip(columns, fits) if fit]
        else:
            targets = [c for c in columns if schema[c] == pl.String]
        if not targets:
            if match == "cell":
                bar.show_note(f"No column searched can hold {query!r}")
            else:
                bar.show_note("Text is replaced in text columns, and none is searched")
            return
        params: dict[str, Any] = {
            "columns": targets,
            "find": query,
            "replace": event.replacement,
            "match": match,
            "ignore_case": bar.ignore_case,
        }
        if match == "cell":
            params["dtypes"] = {c: str(schema[c]) for c in targets}
        step = Step("replace", params)
        try:
            step.validate()
            diff = self.workspace.preview_step(step, sheet_name=view.sheet)
        except (StepError, ValueError) as e:
            bar.show_note(str(e).strip().splitlines()[0])
            return
        left_out = [c for c in columns if c not in targets]
        self._close_find()
        self._start_preview(("add", step, step.label), diff)
        if left_out and self._find_scope is not None:
            why = (
                f"{query!r} isn't a value they can hold" if match == "cell" else "they aren't text"
            )
            self.notify(f"Left out {_listed(left_out)}: {why}")

    def _close_find(self) -> None:
        bar = self.find_bar
        if bar.has_class("hidden"):
            return
        bar.add_class("hidden")
        self._find_generation += 1
        self._find_total = None
        self.grid.set_find(None)
        self.grid.focus()

    # -- the command line ----------------------------------------------------------

    def action_command_line(self) -> None:
        """Open the command line (`:`), to write steps as lines."""
        if self.view is None:
            return
        self._close_find()
        self.command_line.open(self.grid.columns)

    def on_command_line_submitted(self, event: CommandLine.Submitted) -> None:
        """Run the line's steps (all of them, or none if one fails), or go to its row."""
        text = event.text.strip()
        bar = self.command_line
        if re.fullmatch(r"-?\d[\d,_]*", text):
            bar.done(text)
            self.goto_row(text)
            return
        if not self._require_live():
            return
        step = self._sheet_step(text)
        if step is not None:  # (A model's results, say: a sheet of their own)
            try:
                made = self.workspace.derive_sheet(step, sheet_name=self.view.sheet)
            except (StepError, ValueError) as e:
                bar.show_error(str(e))
                return
            bar.done(text)
            self._show_derived(made)
            self.notify(f"Made the sheet [b]{escape(made)}[/b] of {escape(step.label)}")
            return
        before = len(self.workspace.table_steps(self.view.sheet))
        try:
            self.workspace.do(text)
        except (StepError, ValueError) as e:
            bar.show_error(str(e))
            return
        bar.done(text)
        self.grid.focus()
        self.view.invalidate()
        self._data_changed()
        if len(self.workspace.table_steps(self.view.sheet)) > before:
            self._open_table_panel()  # (Table steps change the table, not the data in view)

    def _sheet_step(self, text: str) -> Step | None:
        """The step a line of one step is, if its result is a table of its own (a plugin's
        step's `makes_sheet`), so it makes a new sheet; else None."""
        from ...core.text_form import parse_step, split_steps

        lines = split_steps(text)
        sheet = self.workspace._sheet(self.view.sheet)
        if len(lines) != 1 or not sheet.has_data():
            return None
        try:
            step = parse_step(lines[0], frame_schema(sheet.frame))
        except ValueError:
            return None  # (Said as the line's run)
        made = isinstance(step, Step) and step.kind in STEP_TYPES and step.type.makes_sheet
        return step if made else None

    def on_command_line_closed(self, event: CommandLine.Closed) -> None:
        self._close_line()

    def _close_line(self) -> None:
        bar = self.command_line
        if not bar.has_class("hidden"):
            bar.close()
            self.grid.focus()

    def _all_null(self, column: str) -> bool:
        stats = self.view.cached_stats(column)
        if stats is not None:
            return stats.null_count == stats.count
        frame = self.workspace._sheet(self.view.sheet).frame.lazy()
        return not frame.select(pl.col(column).is_not_null().any()).collect().item()

    def action_insert_row(self, below: bool) -> None:
        grid = self.grid
        if not self._require_live():
            return
        row = grid.current_row()
        if row is None and grid.total_rows:
            return  # The row isn't loaded yet
        index = 0 if row is None else int(row[ROW_ID]) + (1 if below else 0)
        if self.apply_step(Step("insert_row", {"values": {}, "index": index})):
            position = self._view_row(index)
            if position >= grid.total_rows:
                grid.count_rows()  # The cursor can go no further than rows known to exist
            grid.move_cursor(row=position)

    def action_delete_rows(self) -> None:
        if not self._require_live():
            return
        r0 = self.grid.selection[0]
        rows = self._selected_rows("delete")
        if rows and self.apply_step(Step("delete_rows", {"rows": sorted(rows)})):
            self.grid.move_cursor(row=r0)

    def action_add_column(self) -> None:
        if not self._require_live():
            return
        grid = self.grid
        position = grid.cursor_column + 1 if grid.columns else 0

        def done(text: str | None) -> None:
            name, _, sql = (text or "").partition("=")
            name, sql = name.strip().strip("\"'`").strip(), sql.strip()
            if not name:
                if text and text.strip():
                    self.notify("Give the column a name: name = SQL", severity="warning")
                return
            if name not in self.view.columns:
                about = f"Add column: {name}" + (f" = {sql}" if sql else "")
                step = Step(
                    "mutate",
                    {"column": name, "sql": sql or "CAST(NULL AS VARCHAR)", "position": position},
                    description=about,
                )
                if self.apply_step(step):
                    grid.move_cursor(column=name)
            elif sql:
                # A new formula for a column that exists changes its values: preview it
                self._preview_new_step(Step("mutate", {"column": name, "sql": sql}))
            else:
                self.notify(f"There's already a column named {name}", severity="warning")

        self.push_screen(
            PromptScreen(
                "Add a column: a name, or [b]name = SQL[/b] to compute it",
                placeholder="margin = revenue - cost",
            ),
            done,
        )

    def action_rename_column(self, column: str | None = None) -> None:
        column = column or self.grid.current_column
        if column is None or not self._require_live():
            return

        def done(text: str | None) -> None:
            new = (text or "").strip()
            if not new or new == column:
                return
            if new in self.view.columns:
                self.notify(f"There's already a column named {new}", severity="warning")
                return
            self.apply_step(Step("rename", {"mapping": {column: new}}))

        self.push_screen(PromptScreen(f"Rename [b]{escape(column)}[/b]", column), done)

    def on_data_view_header_activated(self, event: DataView.HeaderActivated) -> None:
        self.action_rename_column(event.column)

    def action_drop_column(self) -> None:
        columns = self._selected_columns()
        if columns and self.apply_step(Step("drop", {"columns": columns})):
            self.grid.anchor = None

    def action_move_column(self, delta: int) -> None:
        """Move the selected columns one place left (-1) or right (1).

        Presses in a row make one step (and one undo); moving the columns back where
        they started removes it.
        """
        if not self._require_live():
            return
        grid, sheet = self.grid, self.view.sheet
        names = grid.columns
        _, _, c0, c1 = grid.selection
        block = names[c0 : c1 + 1]
        if not block or (delta < 0 and c0 == 0) or (delta > 0 and c1 >= len(names) - 1):
            return
        if delta < 0:
            params = {"columns": block, "before": names[c0 - 1]}
        else:
            params = {"columns": block, "after": names[c1 + 1]}
        steps = self.workspace.steps(sheet)
        last = steps[-1] if steps else None
        run = self._move_run
        if (
            run is not None
            and last is not None
            and last.id == run[0]
            and last.kind == "move"
            and list(last.params.get("columns", [])) == block
        ):
            try:
                self.workspace.amend_step(Step("move", params, id=last.id))
            except (StepError, ValueError):
                run = None
            else:
                if self.view.columns == run[1]:
                    self.workspace.undo()  # Back where they started
                    self._move_run = None
                self.view.invalidate()
                self._data_changed()
        else:
            run = None
        if run is None:
            step = Step("move", params)
            if not self.apply_step(step):
                return
            self._move_run = (step.id, names)
        self._shift_columns(delta)

    def action_move_column_to(self, where: str) -> None:
        columns = self._selected_columns()
        c0 = self.grid.selection[2]
        if columns and self.apply_step(Step("move", {"columns": columns, "to": where})):
            start = 0 if where == "first" else len(self.grid.columns) - len(columns)
            self._shift_columns(start - c0)

    def _shift_columns(self, delta: int) -> None:
        """Move the cursor and selection `delta` columns, with the columns they're on."""
        grid = self.grid
        if grid.anchor is not None:
            grid.anchor = (grid.anchor[0], grid.anchor[1] + delta)
        grid.move_cursor(column=grid.cursor_column + delta, extend=grid.anchor is not None)

    def _form_preview(self, step: Step):
        return self.workspace.preview_step(step, sheet_name=self.view.sheet)

    def _preview_from_form(self, result: tuple[Step, Any] | None) -> None:
        if result is not None and self.view is not None:
            step, diff = result
            self._start_preview(("add", step, step.label), diff)

    def action_cast_column(self) -> None:
        columns = self._selected_columns()
        if not columns or not self._require_live():
            return
        schema = self.view.schema
        sample = self.view.cached_chunk(0)
        suggestion, numbers = None, False
        if sample is not None and all(schema[c] == pl.String for c in columns):
            suggestion, numbers = suggest_cast([sample[c] for c in columns])
        dtypes = [schema[c] for c in columns]
        samples = [sample[c] for c in columns] if sample is not None else None
        form = CastForm(
            columns,
            dtypes,
            self._form_preview,
            suggestion=suggestion,
            numbers=numbers,
            samples=samples,
        )
        self.push_screen(form, self._preview_from_form)

    def action_fill_column(self) -> None:
        columns = self._selected_columns()
        if not columns or not self._require_live():
            return
        stats = self.view.cached_stats(columns[0]) if len(columns) == 1 else None
        self.push_screen(
            FillForm(
                columns,
                [self.view.schema[c] for c in columns],
                self._form_preview,
                sort=list(self.view.sort),
                nulls=stats.null_count if stats is not None else None,
            ),
            self._preview_from_form,
        )

    def action_dedupe(self) -> None:
        columns = self._selected_columns()
        if not columns or not self._require_live():
            return
        self.push_screen(DedupeForm(columns, self._form_preview), self._preview_from_form)

    def action_toggle_inspector(self) -> None:
        if self._toggle_panel(self.inspector):
            self._update_inspector()

    def action_overview(self) -> None:
        view = self.view
        if view is None:
            return
        stats = {c: s for c in view.columns if (s := view.cached_stats(c)) is not None}
        dtypes = [short_type(view.schema[c]) for c in view.columns]
        rows = view.known_row_count
        title = f"{view.sheet} · {rows:,} rows" if rows is not None else view.sheet
        self.push_screen(
            OverviewScreen(f"{title} · {len(view.columns)} columns", view.columns, dtypes, stats),
            lambda column: column and self.goto_column(column),
        )

    def action_undo(self) -> None:
        self._history("undo")

    def action_redo(self) -> None:
        self._history("redo")

    def _history(self, which: str) -> None:
        if not self._require_live():
            return
        try:
            getattr(self.workspace, which)(self.view.sheet)  # (Each sheet's history is its own)
        except ValueError as e:
            self.notify(escape(str(e)), severity="warning")
            return
        self._undone()

    def _undone(self) -> None:
        """Show the data as an undo (or a redo) left it: in each view, as a sheet another's
        made from may have changed too."""
        for view in self.views.values():
            view.invalidate()
        self._data_changed()

    def action_open_file(self) -> None:
        from ..file_browser import FileBrowserModal

        self.push_screen(FileBrowserModal(), lambda path: path and self.open_target(path))

    def action_new_sheet(self) -> None:
        """Start an empty sheet to type into: a few text columns of nulls."""
        self._start_sheet("untitled")

    def _start_sheet(self, name: str, frame: pl.DataFrame | None = None) -> None:
        """Start sheet `name` to type into: `frame` (by default, a few text columns), with
        blank rows if it has none."""
        if frame is None:
            columns = [f"column_{i}" for i in range(1, self.NEW_SHEET[0] + 1)]
            frame = pl.DataFrame(schema={c: pl.String for c in columns})
        filled = frame.height > 0
        if not filled:
            frame = pl.DataFrame(
                {c: [None] * self.NEW_SHEET[1] for c in frame.columns}, schema=frame.schema
            )
        name = self.workspace.make_sheet(frame, name)
        self._saved[name] = None if filled else ()  # (Typed in, it's nowhere else)
        self._add_sheet_view(name)
        self.grid.focus()
        size = f" ({_plural(frame.height, 'row')} × {_plural(frame.width, 'column')})"
        # (A blank text column takes its type from the first value typed into it)
        typing = "" if filled else " (a column's first value sets its type)"
        self.notify(
            f"New sheet [b]{escape(name)}[/b]{size if filled else ''} · ⏎ types into a "
            f"cell{typing}, + adds a row, = a column, R renames one",
            timeout=8,
        )

    def show_made_sheet(self, name: str, *, author: str = "human") -> None:
        """Show sheet `name`, just made through the session (by an agent, say)."""
        frame = self.workspace._workbook.sheets[name].df
        self._saved[name] = None if frame.height else ()  # (Its data is nowhere else)
        self._add_sheet_view(name)
        self.notify(
            f"Made the sheet [b]{escape(name)}[/b]: {_plural(frame.height, 'row')} × "
            f"{_plural(frame.width, 'column')}",
            title=author_label(author),
        )

    def action_query_database(self) -> None:
        view = self.view
        if view is None:
            return
        source = self.workspace._sources.get(view.sheet, {})
        if not is_database_source(source):
            self.notify(
                "This sheet isn't from a database: open a DuckDB or SQLite file "
                "(or a postgres:// or mysql:// server) to run SQL in it",
                severity="warning",
                timeout=6,
            )
            return
        # (A study's datasets, and a plugin's tables, are queried in DuckDB)
        kind = {"sqlite": "SQLite", "postgres": "Postgres", "mysql": "MySQL"}
        where = Path(source["path"]).name if "path" in source else source["uri"]
        table = source.get("table")
        default = f"SELECT * FROM {q(table)}" if table else source.get("query", "")
        self.push_screen(
            PromptScreen(
                f"A SELECT to run in [b]{escape(where)}[/b] "
                f"({kind.get(source['format'], 'DuckDB')} SQL)\n"
                "[dim]Over any of its tables; the rows open as a new sheet[/dim]",
                default,
            ),
            self._query_database,
        )

    def _query_database(self, sql: str | None) -> None:
        if not sql or not sql.strip() or self.view is None:
            return
        try:
            name = self.workspace.query_database(sql, self.view.sheet, lazy=self.lazy)
        except Exception as e:
            self.notify(f"Query failed: {e}", severity="error", timeout=8)
            return
        self._add_sheet_view(name)

    def action_save_data(self) -> None:
        view = self.view
        if not self._require_live():
            return
        source = self.workspace._sources.get(view.sheet, {})
        # (Data from a database saves as Parquet: Sweet doesn't write into databases. It
        # does write workbooks)
        database = is_database_source(source) and source.get("format") != "excel"
        path = "" if database else source.get("path", "")
        suffix = Path(path).suffix if path and "*" not in path else ".parquet"
        default = f"{view.sheet}_sweet{suffix or '.parquet'}"
        prompt = "Save data as"
        if self.workspace.table_steps(view.sheet):
            prompt += " (or the table, as .html, .png, .pdf, .docx, ...)"
        prompt += f"\n[dim]A {BUNDLE_EXTENSION} file keeps every sheet, with its steps[/dim]"
        self.push_screen(PromptScreen(prompt, default), self._save_data_to)

    def _save_data_to(self, path: str | None) -> None:
        if not path or self.view is None:
            return
        view = self.view
        if path.lower().endswith(BUNDLE_EXTENSION):
            self._save_bundle_to(path)
            return
        if view.sort:
            # Saved files keep the sort you see; record it as a step so the
            # pipeline reproduces the file.
            cols = [c for c, _ in view.sort]
            desc = [d for _, d in view.sort]
            self.workspace.apply_step(
                Step("sort", {"columns": cols, "descending": desc, "nulls_last": True})
            )
            view.set_sort([])
            view.invalidate()
            self._data_changed()
        # (A table's file, .docx or .html say, is the table, as `sweet do -o` has it)
        if is_table_path(path, bool(self.workspace.table_steps(view.sheet))):
            self._save_table_to(path)
            return
        try:
            write_file(self.workspace.df, path)
        except Exception as e:
            self.notify(f"Couldn't save {path}: {e}", severity="error", timeout=8)
            return
        self._mark_saved(view.sheet, "data")
        self.notify(f"Saved {path}")

    def _save_bundle_to(self, path: str) -> None:
        """Save every sheet, with its steps, table steps, and plot, as a .sweet bundle (as
        `sweet share` does), to open again with `sweet open`."""
        try:
            self.workspace.save(path)
        except Exception as e:
            self.notify(f"Couldn't save {path}: {e}", severity="error", timeout=8)
            return
        for name in self.views:
            self._mark_saved(name, "bundle")
        sheets = _plural(len(self.workspace.sheet_names), "sheet")
        self.notify(f"Saved {sheets} to {path} · [b]sweet open[/b] opens it again")

    def _save_table_to(self, path: str) -> None:
        sheet = self.view.sheet
        try:
            table = self.workspace.build_table(sheet)
            if renderer_for(path).browser:  # (A PNG or PDF, drawn in Chrome: in a thread)
                self.notify(f"Saving the table as {path}…")
                self._save_table_drawn(table, path)
                return
            save_table(table, path)
        except Exception as e:
            self.notify(f"Couldn't save the table: {e}", severity="error", timeout=8)
            return
        self._table_saved(table, path)

    @work(thread=True, group="save-table", exit_on_error=False)
    def _save_table_drawn(self, table: Any, path: str) -> None:
        try:
            save_table(table, path)
        except Exception as e:
            self.call_from_thread(
                self.notify, f"Couldn't save the table: {e}", severity="error", timeout=8
            )
            return
        self.call_from_thread(self._table_saved, table, path)

    def _table_saved(self, table: Any, path: str) -> None:
        # (Not saved as such: a table's file keeps no steps)
        warning = table_warning(table._tbl_data.shape[0])
        if warning:
            self.notify(f"Saved the table as {path}. {warning}", severity="warning", timeout=8)
        else:
            self.notify(f"Saved the table as {path}")

    def action_save_pipeline(self) -> None:
        view = self.view
        if view is None:
            return
        source = self.workspace._sources.get(view.sheet, {})
        path = source.get("path")
        if is_database_source(source) and path:
            stem = Path(path).parent / view.sheet  # (A pipeline per table, beside the database)
        elif path and "*" not in path:
            stem = Path(path).with_suffix("")
        else:
            stem = Path(view.sheet)
        self.push_screen(
            PromptScreen("Save pipeline as", f"{stem}{PIPELINE_SUFFIX}"), self._save_pipeline_to
        )

    def _save_pipeline_to(self, path: str | None) -> None:
        if not path or self.view is None:
            return
        pipeline = self.workspace.pipeline(self.view.sheet)
        try:
            pipeline.save(path)
        except Exception as e:
            self.notify(f"Couldn't save pipeline: {e}", severity="error", timeout=8)
            return
        self._mark_saved(self.view.sheet, "pipeline")
        manual = sum(1 for s in pipeline.steps if s.kind == "manual")
        note = f" ({_plural(manual, 'manual edit')} can't be replayed)" if manual else ""
        kept = [_plural(len(pipeline.steps), "step")]
        kept += [_plural(len(pipeline.table), "table step")] if pipeline.table else []
        kept += ["the plot"] if pipeline.plot else []
        self.notify(f"Saved {_listed(kept)} to {path}{note}")

    # -- quitting ------------------------------------------------------------------------

    def _saved_as(self, name: str, *, table: bool = True, plot: bool = True) -> tuple[str, ...]:
        """A sheet's steps (and table steps, and its plot, last), to compare with what it
        had when last saved."""
        steps = [*self.workspace.steps(name), *(self.workspace.table_steps(name) if table else [])]
        drawn = self.workspace.plot(name) if plot else None
        plotted = (f"{self.PLOTTED}{drawn.to_dict()!r}",) if drawn is not None else ()
        return tuple(repr(s.to_dict()) for s in steps) + plotted

    #: The exports that keep the table steps (besides the data's), and the plot
    KEEPS_TABLE = ("pipeline", "python", "r", "bundle")
    KEEPS_PLOT = ("pipeline", "bundle")
    #: The saves that keep the data itself (not just how to make it)
    KEEPS_DATA = ("data", "bundle")
    #: What a plot is, in what `_saved_as` gives (a step is a mapping, as "{...}")
    PLOTTED = "plot: "

    def _plot_apart(self, saved: tuple[str, ...]) -> tuple[tuple[str, ...], str | None]:
        """What `_saved_as` gives, as the steps, and the plot (None: there's none)."""
        if saved and saved[-1].startswith(self.PLOTTED):
            return saved[:-1], saved[-1]
        return saved, None

    def _mark_saved(self, name: str | None, what: str) -> None:
        """Note that sheet `name` was saved, as "data", in a "bundle", or as code (a
        pipeline, say). Code only keeps the changes to data read from somewhere, and only if
        it replays them. Data doesn't keep the table steps, and nor does code other than
        `KEEPS_TABLE`."""
        if name not in self.views:
            return
        if what not in self.KEEPS_DATA:
            replays = all(s.kind != "manual" for s in self.workspace.steps(name))
            if not self.workspace._sources.get(name) or not replays:
                return
        self._saved[name] = self._saved_as(
            name, table=what in self.KEEPS_TABLE, plot=what in self.KEEPS_PLOT
        )

    def _unsaved(self) -> list[str]:
        """What quitting would lose: a line for each sheet changed since it was saved."""
        lines = []
        for name in self.views:
            saved, now = self._saved.get(name, ()), self._saved_as(name)
            if saved is None:
                lines.append(f"[b]{escape(name)}[/b] · never saved")
                continue
            (saved, saved_plot), (now, plot) = self._plot_apart(saved), self._plot_apart(now)
            if now[: len(saved)] != saved:
                lines.append(f"[b]{escape(name)}[/b] · changed since it was saved")
            elif len(now) > len(saved):
                steps = _plural(len(now) - len(saved), "step")
                lines.append(f"[b]{escape(name)}[/b] · {steps} not saved")
            elif plot is not None and plot != saved_plot:
                lines.append(f"[b]{escape(name)}[/b] · the plot not saved")
        return lines

    async def action_quit(self) -> None:
        """Quit, asking first if there are changes that aren't saved (q again quits). A
        guest just leaves: the data stays with the host."""
        if self._quit_confirm is not None or self.host is not None:
            self.exit()
            return
        unsaved = self._unsaved()
        if not unsaved:
            self.exit()
            return
        shown = unsaved[:6] + ([f"and {len(unsaved) - 6} more"] if len(unsaved) > 6 else [])
        lines = "\n".join(f"  {line}" for line in shown)
        self._quit_confirm = QuitScreen(
            f"[b]Quit without saving?[/b]\n\n{lines}\n\n"
            "[dim]w saves a sheet's data, and p its steps as a pipeline[/dim]"
        )

        def done(quit: bool | None) -> None:
            self._quit_confirm = None
            if quit:
                self.exit()

        self.push_screen(self._quit_confirm, done)

    # -- steps, previews, and time travel ----------------------------------------------

    def _update_steps_panel(self) -> None:
        """Show the sheet's steps in the steps panel, its table in the table panel, its plot
        in the plot panel, and its rules in the rules panel (each if it's open)."""
        self._update_table_panel()
        self._update_plot_panel()
        self._update_plugin_panel()
        self._update_rules_panel()
        panel = self.steps_panel
        view = self.view
        if panel.has_class("hidden") or view is None:
            return
        source = self.workspace._sources.get(view.sheet, {})
        where = _source_where(source, view.sheet, 34, detail=True)
        where += " (view)" if self.workspace.is_view(view.sheet) else ""
        proposals = [
            (p.id, p.step, p.author) for p in self.workspace.proposals if p.sheet == view.sheet
        ]
        rules = {}  # (What each does to the rules)
        for proposal in self.workspace.pending(view.sheet):
            summary = rules_summary(proposal.guard)
            if summary is not None:
                rules[proposal.id] = (summary[0], COLORS[summary[1]])
        pipeline = self.workspace.pipeline(view.sheet)
        # (The SQL of a dedupe of whole rows names the columns it's given)
        columns = pipeline.input_columns() if panel.language == "sql" else None
        panel.show(
            where,
            pipeline.steps,
            proposals,
            at_step=view.at_step,
            columns=columns,
            table=pipeline.table,
            rules=rules,
        )

    def action_toggle_steps(self) -> None:
        panel = self.steps_panel
        if self._toggle_panel(panel):
            self._update_steps_panel()
            if self._pending is None:
                panel.highlight_first_proposal()  # (So ⏎ previews it)
            panel.option_list.focus()
        else:
            self.grid.focus()

    def on_steps_panel_selected(self, event: StepsPanel.Selected) -> None:
        view = self.view
        if view is None or self._pending is not None or self._lesson_here():
            return
        total = len(self.workspace.steps(view.sheet))
        try:
            view.set_mode(at_step=None if event.index >= total else event.index)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._data_changed()

    def on_steps_panel_action(self, event: StepsPanel.Action) -> None:
        view = self.view
        if view is None:
            return
        if event.kind == "refresh":
            self._update_steps_panel()
            return
        if event.kind == "preview_proposal":
            self._preview_proposal(str(event.target))
            return
        if event.kind == "show_table":
            self._show_table(str(event.target))
            return
        if not self._require_control():
            return
        if event.kind in ("accept", "reject"):
            accept = event.kind == "accept"
            if self._pending is not None or not event.target:
                self.action_accept() if accept else self.action_reject()
            else:
                self._decide(accept, str(event.target))
            return
        if event.kind == "branch":
            self._branch(int(event.target))
            return
        if self._lesson_here() or (self._pending is not None and self._pending[0] == "shown"):
            self._require_live()  # (Which says how to leave it)
            return
        if self._pending is not None:
            self.notify("Accept (a) or reject (r) the preview first", severity="warning")
            return
        ws, step_id = self.workspace, str(event.target)
        table = [s.id for s in ws.table_steps(view.sheet)]
        if event.kind == "edit":
            if step_id in table:
                self._edit_table_step(step_id)
            else:
                self._edit_step(step_id)
            return
        try:
            if event.kind == "toggle":
                ws.toggle_step(step_id, sheet_name=view.sheet)
            elif event.kind == "remove":
                ws.remove_step(step_id, sheet_name=view.sheet)
            elif event.kind == "move":
                ids = table if step_id in table else [s.id for s in ws.steps(view.sheet)]
                ws.move_step(step_id, ids.index(step_id) + int(event.value), sheet_name=view.sheet)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        if step_id in table:  # (A table step leaves the data as it is)
            self._update_steps_panel()
            self._update_topbar()
            return
        view.set_mode()
        self._data_changed()

    def action_new_step(self) -> None:
        if not self._require_live():
            return
        self.push_screen(ComposerScreen(self.grid.columns), self._preview_new_step)

    def _preview_new_step(self, step: Step | None) -> None:
        if step is None or self.view is None:
            return
        try:
            diff = self.workspace.preview_step(step, sheet_name=self.view.sheet)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._start_preview(("add", step, step.label), diff)

    def _edit_step(self, step_id: str) -> None:
        view = self.view
        steps = self.workspace.steps(view.sheet)
        step = next((s for s in steps if s.id == step_id), None)
        if step is None:
            return

        def done(new_step: Step | None) -> None:
            if new_step is None:
                return
            edited = [new_step if s.id == step_id else s for s in self.workspace.steps(view.sheet)]
            try:
                diff = self.workspace.preview_steps(edited, sheet_name=view.sheet)
            except (StepError, ValueError) as e:
                self.notify(str(e), severity="error", timeout=8)
                return
            self._start_preview(("replace", (step_id, new_step), f"Edit: {new_step.label}"), diff)

        self.push_screen(ComposerScreen(self.grid.columns, step), done)

    def _preview_proposal(self, proposal_id: str) -> None:
        """Preview a proposal on top of the ones before it."""
        proposal = next((p for p in self.workspace.proposals if p.id == proposal_id), None)
        if proposal is None or self.view is None:
            return
        # (Its place in the stack first, where a narrow window won't cut it off)
        stack = [p.id for p in self.workspace.pending(proposal.sheet)]
        where = f"{stack.index(proposal_id) + 1} of {len(stack)}: " if len(stack) > 1 else ""
        title = f"{where}{proposal.step.label} ({proposal.author})"
        if isinstance(proposal.step, TableStep):
            self._preview_table_proposal(proposal_id, title)
            return
        try:
            diff = self.workspace.preview_proposal(proposal_id)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._start_preview(("proposal", proposal_id, title), diff)

    # -- the table panel --------------------------------------------------------------

    #: Rows of the data a table is drawn from in the viewer
    TABLE_ROWS = 20

    #: The table steps T offers for the column under the cursor (or the selected
    #: columns): (key, what, the line it writes), with {col} for the column, {cols} for the
    #: columns, and | where the cursor goes, for the rest of the line
    TABLE_MENU = (
        ("l", "label", "label {col} '|'"),
        ("f", "format", "format {cols} |"),
        ("a", "align", "align {cols} |"),
        ("s", "style", "style {cols} |"),
        ("c", "color", "color {cols} |"),
        ("m", "missing", "missing {cols} as '|'"),
        ("w", "width", "width {col} |"),
        ("h", "hide", "hide {cols}|"),
        ("p", "place", "place {cols} |"),
        ("o", "spanner over", "spanner '|' over {cols}"),
        ("n", "footnote", "footnote '|' on {cols}"),
        ("r", "stub (row names)", "stub {col}|"),
        ("g", "group by", "group by {col}|"),
        ("t", "title", "title '|'"),
        ("d", "design the table (every part)", ""),
        ("i", "image or text", ""),
        ("T", "show or hide the table", ""),
    )

    def action_table_menu(self) -> None:
        """Choose a table step for the column under the cursor (or the selected columns):
        the command line opens with it written, but for what's the person's to say."""
        from ...core.text_form import _quoted_name

        column = self.grid.current_column
        if self.view is None or column is None:
            return
        columns = self._selected_columns()
        named = ", ".join(columns) if len(columns) < 4 else f"{columns[0]}, ... {columns[-1]}"
        # (i only where the terminal shows images)
        keys = [(key, what) for key, what, _ in self.TABLE_MENU if key != "i" or self.images]

        def done(key: str | None) -> None:
            line = next((line for k, _, line in self.TABLE_MENU if k == key), None)
            if key == "T":
                self.action_toggle_table()
            elif key == "d":
                self.action_table_designer()
            elif key == "i":
                self.action_table_image()
            elif line and self._require_control():
                names = {
                    "col": _quoted_name(column),
                    "cols": ", ".join(_quoted_name(c) for c in columns),
                }
                before, after = (part.format(**names) for part in line.split("|"))
                self._close_find()
                self.command_line.open(self.grid.columns, before + after, len(before))

        self.push_screen(KeyMenu(f"Table step for {named}", keys), done)

    def action_table_designer(self) -> None:
        """The table designer: each part of the sheet's table, a form for it, and the table
        as the form makes it (on the column under the cursor's cells, to start). Its changes
        are one change, which one undo takes back."""
        from .designer import TableDesigner

        view = self.view
        if view is None or not self._require_live():
            return
        sheet, ws = view.sheet, self.workspace
        head = ws._sheet(sheet).frame.head(self.TABLE_ROWS)
        head = head.collect() if isinstance(head, pl.LazyFrame) else head

        def done(steps: list[TableStep] | None) -> None:
            if steps is None:
                return
            before = len(ws.table_steps(sheet))
            try:
                ws.set_table_steps(steps, sheet_name=sheet)
            except (StepError, ValueError) as e:
                self.notify(str(e), severity="error", timeout=8)
                return
            after = len(ws.table_steps(sheet))
            self.notify(
                f"[b]{escape(sheet)}[/b]: the table, designed "
                f"({_plural(after, 'table step')}, from {before}) · u undoes it"
            )
            self.grid.focus()
            self._data_changed()
            self._open_table_panel()

        column = self.grid.current_column
        self.push_screen(TableDesigner(sheet, head, ws.table_steps(sheet), column=column), done)

    def action_toggle_table(self) -> None:
        if self._toggle_panel(self.table_panel):
            self._update_table_panel()

    def _table_image(self) -> bool:
        """Whether the table panel shows the table as an image (else it's in text)."""
        return bool(self.images) and self._table_as_image and self._image_problem is None

    def action_table_image(self) -> None:
        """Show the table as an image (a PNG of it, as it's published) or in text, in the
        table panel, opening it if it isn't."""
        if not self.images:
            self.notify(
                "This terminal doesn't show images, so the table is in text "
                "(SWEET_IMAGES=sixel or tgp says it does)",
                severity="warning",
            )
            return
        image = not self._table_image()
        self._table_as_image, self._image_problem = image, None
        self.notify(f"The table panel shows the table {'as an image' if image else 'in text'}")
        if self.table_panel.has_class("hidden"):
            self._open_table_panel(self._table_at)
        else:
            self._update_table_panel()

    def _open_table_panel(self, at: str | None = None) -> None:
        """Open the table panel (if it isn't), on the table as of table step `at` (None:
        with all of them, or with the table step previewed)."""
        self._table_at = at
        if self.table_panel.has_class("hidden"):
            self._toggle_panel(self.table_panel)
        self._update_table_panel()

    def _table_rows(self, sheet: str, table: Any) -> str:
        """Which of the sheet's rows `table` (drawn in the viewer) shows."""
        drawn = table._tbl_data.shape[0]
        frame = self.workspace._sheet(sheet).frame
        rows = frame.height if isinstance(frame, pl.DataFrame) else None
        if drawn < self.TABLE_ROWS or rows == drawn:
            return f"every row ({drawn:,})"
        return f"the first {drawn} of {rows:,} rows" if rows else f"the first {drawn} rows"

    def _update_table_panel(self) -> None:
        """Build the table the table panel shows (if it's open): with the sheet's table
        steps, as of one of them, or with the table step previewed."""
        panel, view, ws = self.table_panel, self.view, self.workspace
        if panel.has_class("hidden") or view is None:
            return
        pending = self._pending if self._pending and self._pending[0] == "table" else None
        if pending is not None and all(p.id != pending[1] for p in ws.pending(view.sheet)):
            self._pending = pending = None  # (Decided, or gone, since)
            self._update_topbar()
        steps = ws.table_steps(view.sheet)
        at = next((n for n, s in enumerate(steps, 1) if s.id == self._table_at), None)
        if at is None or at == len(steps):
            self._table_at = None
        frame, step = ws._sheet(view.sheet).frame, None
        if pending is not None:
            proposal = next(p for p in ws.proposals if p.id == pending[1])
            frame = ws.stacked_frame(view.sheet, until=proposal.id)
            steps, step = ws.stacked_table(view.sheet, until=proposal.id), proposal.step
            title = f"Proposed: {pending[2]}"
            hints = ["a accept", "r reject", "Esc back"]
        elif self._table_at is not None:
            title = f"Table as of T{at} (of {len(steps)} table steps)"
            hints, steps = ["Esc: with all of them"], steps[:at]
        else:
            title = f"Table · {_plural(len(steps), 'table step')}" if steps else "Table"
            hints = ["T on a column adds a table step", *(["t lists them"] if steps else [])]
        self._table_generation += 1
        image = self._table_image()
        self._build_table(
            self._table_generation, view.sheet, frame, steps, step, title, hints, image
        )

    @work(thread=True, exclusive=True, group="table", exit_on_error=False)
    def _build_table(
        self,
        generation: int,
        sheet: str,
        frame: Any,
        steps: list[TableStep],
        step: TableStep | None,
        title: str,
        hints: list[str],
        image: bool = False,
    ) -> None:
        """Make the table of the first `TABLE_ROWS` of `frame`, with `steps` (and `step`
        after them, checked as a proposal is), for the table panel: as an image, with
        `image`, drawn in Chrome here, so the viewer doesn't wait. (Until the first is, the
        panel shows the table in text.)"""
        from ...core.renderers import render
        from ...core.table_steps import build_table, check_step

        table, error = None, ""
        try:
            head = frame.head(self.TABLE_ROWS)
            head = head.collect() if isinstance(head, pl.LazyFrame) else head
            if step is not None:
                check_step(head, steps, step)
            table = build_table(head, [*steps, step] if step is not None else steps)
        except Exception as e:  # (A step's error, or the data's)
            error = str(e)
        built = (generation, sheet, table, title, hints, error)
        if table is None or not image or not self.table_panel.shows_image:
            self.call_from_thread(self._table_built, *built)
        if table is None or not image:
            return
        png, problem = None, None
        try:
            png = render(table, "png")
        except Exception as e:  # (There's no Chrome, say, or it didn't start)
            problem = str(e) or type(e).__name__
        self.call_from_thread(self._table_built, *built, png, problem)

    def _table_built(
        self,
        generation: int,
        sheet: str,
        table: Any,
        title: str,
        hints: list[str],
        error: str,
        png: bytes | None = None,
        problem: str | None = None,
    ) -> None:
        if problem and self._image_problem is None:
            self._image_problem = problem  # (Text from now on, till `T i` tries again)
            self.notify(f"The table is in text: {problem}", severity="warning", timeout=10)
        if generation != self._table_generation or self.view is None or self.view.sheet != sheet:
            return  # (A table built for what's no longer shown)
        if table is not None:
            hints = [*hints, self._table_rows(sheet, table)]
        self.table_panel.show(title, hints, table, error, png)
        self._layout_panels()  # (It takes the table's width, if there's room)

    def _preview_table_proposal(self, proposal_id: str, title: str) -> None:
        """Show the table a table step proposed would make, in the table panel: a accepts
        it, r rejects it, and Esc goes back to the table without it."""
        if self._pending is not None and self._pending[0] in ("add", "replace"):
            self.notify("Accept (a) or reject (r) the preview first", severity="warning")
            return
        if self._pending is not None and self._pending[0] != "table":
            self._end_preview()  # (A data step proposed, or one shown)
        self._pending = ("table", proposal_id, title)
        self._update_topbar()
        self._update_proposal_toasts()
        self._open_table_panel()

    def _show_table(self, step_id: str) -> None:
        """Show the sheet's table as of table step `step_id` (the steps up to it), in the
        table panel."""
        if self._pending is not None and self._pending[0] == "table":
            self._pending = None  # (The proposal waits on)
            self._update_topbar()
        self._open_table_panel(step_id)

    def _edit_table_step(self, step_id: str) -> None:
        """Edit a table step as its line (as on the command line)."""
        from ...core.text_form import parse_step, step_line

        view = self.view
        step = next((s for s in self.workspace.table_steps(view.sheet) if s.id == step_id), None)
        if step is None:
            return
        line = step_line(step)
        if line is None:
            self.notify("That table step has no line to edit: remove it and add another")
            return

        def done(text: str | None) -> None:
            if not text or not text.strip() or text.strip() == line:
                return
            try:
                schema = frame_schema(self.workspace._sheet(view.sheet).frame)
                new = parse_step(text.strip(), schema)
                if not isinstance(new, TableStep):
                    raise StepError(f"'{text.strip()}' is a data step: write a table step")
                new.enabled = step.enabled
                self.workspace.replace_step(step_id, new, sheet_name=view.sheet)
            except (StepError, ValueError) as e:
                self.notify(str(e), severity="error", timeout=8)
                return
            self._update_steps_panel()
            self._update_topbar()

        self.push_screen(PromptScreen(f"Edit table step: {step.label}", line), done)

    # -- the plot panel ---------------------------------------------------------------

    #: The plot in braille as the screen's state gives it (to an agent, say): its width and
    #: its height
    PLOT_TEXT = (60, 16)
    #: The P menu's plots, by key: (the kind, what it is of one column, and of two)
    PLOT_MENU = {
        "h": ("histogram", "histogram", None),
        "b": ("bins", "histogram in so many bins…", None),
        "s": ("scatter", "scatter plot against…", "scatter plot of {y} against {x}"),
        "l": ("line", "line chart over…", "line chart of {y} over {x}"),
    }

    def action_plot_menu(self) -> None:
        """Choose a plot of the column under the cursor (or of the two selected columns): a
        histogram, a scatter plot, or a line chart, which the plot panel shows."""
        view, column = self.view, self.grid.current_column
        if view is None or column is None:
            return
        columns, schema = self._selected_columns(), self._plot_schema()
        problem = self._unplottable(columns, schema)
        plotted = self.workspace.plot(view.sheet) is not None
        if problem and not plotted:
            self.notify(escape(problem), severity="warning", timeout=8)
            return
        keys = []
        if not problem:
            scales = plottable(schema)
            x, y = self._plot_axes("line", columns, scales) if len(columns) == 2 else ("", "")
            for key, (kind, one, two) in self.PLOT_MENU.items():
                if len(columns) == 1 and (kind != "scatter" or len(scales) > 1):
                    keys.append((key, one))
                elif len(columns) == 2 and two:
                    first, second = (columns if kind == "scatter" else (x, y))
                    keys.append((key, two.format(x=first, y=second)))
        keys.append(("P", "show or hide the plot"))
        keys += [("i", "image or braille")] if self.images else []
        keys += [("x", "remove the plot")] if plotted else []
        title = f"Plot {' and '.join(columns)}" if not problem else f"Plot · {problem}"

        def done(key: str | None) -> None:
            if key == "P":
                self.action_toggle_plot()
            elif key == "i":
                self.action_plot_image()
            elif key == "x":
                self.action_remove_plot()
            elif key in self.PLOT_MENU:
                self.action_plot(self.PLOT_MENU[key][0])

        self.push_screen(KeyMenu(title, keys), done)

    def _plot_schema(self) -> dict[str, pl.DataType]:
        """The sheet's columns (but Sweet's own) and their types, as a plot sees them."""
        frame = self.workspace._sheet(self.view.sheet).frame
        return {c: t for c, t in frame_schema(frame).items() if not is_internal(c)}

    def _unplottable(self, columns: list[str], schema: dict[str, pl.DataType]) -> str:
        """Why `columns` can't be plotted ("" if they can)."""
        if len(columns) > 2:
            return f"A plot is of one column or two, not {len(columns)}: select fewer"
        for column in columns:
            try:
                check_plot(Plot("histogram", column), schema)
            except StepError as e:
                return f"{e} (# counts its values, and C changes its type)"
        return ""

    def _plot_axes(
        self, kind: str, columns: list[str], scales: dict[str, str]
    ) -> tuple[str, str]:
        """The x and y of a plot of two columns: in order for a scatter plot, and for a line
        chart, the line is over the one of dates (if one is), or else the first."""
        if kind == "line":
            dated = [c for c in columns if scales[c] != "number"]
            if len(dated) == 1:
                return dated[0], next(c for c in columns if c != dated[0])
        return columns[0], columns[1]

    def action_plot(self, kind: str) -> None:
        """Plot the column under the cursor (or the two selected columns) in the plot panel:
        as a "histogram" (or in so many "bins", asked for), a "scatter" plot, or a "line"
        chart (of one column, asking what it's against, or over)."""
        view, column = self.view, self.grid.current_column
        if view is None or column is None or not self._require_live():
            return
        columns, schema = self._selected_columns(), self._plot_schema()
        if kind in ("histogram", "bins"):
            columns = [column]  # (A histogram is of one)
        problem = self._unplottable(columns, schema)
        if problem:
            self.notify(escape(problem), severity="warning", timeout=8)
            return
        scales = plottable(schema)
        if kind == "histogram":
            self._set_plot(Plot("histogram", column))
        elif kind == "bins":
            self._ask_bins(column)
        elif len(columns) == 2:
            self._set_plot(Plot(kind, *self._plot_axes(kind, columns, scales)))
        else:
            self._pick_plot(kind, column, scales, schema)

    def _ask_bins(self, column: str) -> None:
        """A histogram of `column`, in as many bins as the person says."""
        plot = self.workspace.plot(self.view.sheet)
        bins = plot.bins if plot is not None and plot.x == column and plot.bins else ""

        def done(text: str | None) -> None:
            text = (text or "").strip()
            if not text:
                return
            try:
                bins = int(text) if re.fullmatch(r"[+-]?\d+", text) else text
                self._set_plot(Plot("histogram", column, bins=bins))
            except StepError as e:
                self.notify(escape(str(e)), severity="error", timeout=8)

        prompt = f"A histogram of {escape(column)}, in how many bins? (1 to {MAX_BINS})"
        self.push_screen(PromptScreen(prompt, str(bins)), done)

    def _pick_plot(
        self, kind: str, column: str, scales: dict[str, str], schema: dict[str, pl.DataType]
    ) -> None:
        """A scatter plot of `column` against another (picked), or a line chart of it over
        one (or over the rows)."""
        others = [c for c in scales if c != column]
        if kind == "scatter" and not others:
            self.notify(
                f"There's no other column of numbers or dates to plot {escape(column)} against",
                severity="warning",
            )
            return
        choices = [(c, c, short_type(schema[c])) for c in others]
        if kind == "line":  # (Over a date first, or the rows, and then over a number)
            dated = [choice for choice in choices if scales[choice[0]] != "number"]
            numbers = [choice for choice in choices if scales[choice[0]] == "number"]
            choices = [*dated, ("", "the rows", "in order"), *numbers]
        what = "scatter plot of {} against…" if kind == "scatter" else "line chart of {} over…"

        def done(x: str | None) -> None:
            if x is not None:
                self._set_plot(Plot(kind, x or None, column))

        self.push_screen(ColumnPicker(f"A {what.format(column)}", choices), done)

    def _set_plot(self, plot: Plot | None) -> None:
        """Give the sheet `plot` (None: take its plot away), and show it in the plot panel."""
        try:
            self.workspace.set_plot(plot, sheet_name=self.view.sheet)
        except (StepError, ValueError) as e:
            self.notify(escape(str(e)), severity="error", timeout=8)
            return
        if plot is None:
            self.notify("Removed the plot · u undoes it")
        else:
            what = plot.describe()
            self.notify(f"{escape(what[0].upper() + what[1:])} · u undoes it")
            if self.plot_panel.has_class("hidden"):
                self._toggle_panel(self.plot_panel)
        self._update_plot_panel()

    def action_remove_plot(self) -> None:
        view = self.view
        if view is None or not self._require_live():
            return
        if self.workspace.plot(view.sheet) is None:
            self.notify(f"{escape(view.sheet)} has no plot to remove")
            return
        self._set_plot(None)

    def action_toggle_plot(self) -> None:
        if self._toggle_panel(self.plot_panel):
            self._update_plot_panel()

    def _plot_image(self) -> bool:
        """Whether the plot panel shows the plot as an image (else it's in braille)."""
        return bool(self.images) and self._plot_as_image and self._image_problem is None

    def action_plot_image(self) -> None:
        """Show the plot as an image (a PNG of it, as it's saved) or in braille, in the plot
        panel, opening it if it isn't."""
        if not self.images:
            self.notify(
                "This terminal doesn't show images, so the plot is in braille "
                "(SWEET_IMAGES=sixel or tgp says it does)",
                severity="warning",
            )
            return
        image = not self._plot_image()
        self._plot_as_image, self._image_problem = image, None
        self.notify(f"The plot panel shows the plot {'as an image' if image else 'in braille'}")
        if self.plot_panel.has_class("hidden"):
            self._toggle_panel(self.plot_panel)
        self._update_plot_panel()

    def _update_plot_panel(self) -> None:
        """Draw the sheet's plot of its data for the plot panel (if it's open): again only
        once the plot, the data, or how it's shown changes."""
        panel, view, ws = self.plot_panel, self.view, self.workspace
        if panel.has_class("hidden") or view is None:
            return
        plot, frame, image = ws.plot(view.sheet), ws._sheet(view.sheet).frame, self._plot_image()
        last = self._plot_basis
        if last is not None and last[2] is frame and (last[0], last[1], last[3]) == (
            view.sheet,
            plot,
            image,
        ):
            return
        self._plot_basis = (view.sheet, plot, frame, image)
        self._plot_generation += 1
        if plot is None:
            self._plot_text = ""
            panel.show("No plot yet", ["P on a column (or two) plots it"])
            return
        self._draw_plot(self._plot_generation, view.sheet, plot, frame, image)

    @work(thread=True, exclusive=True, group="plot", exit_on_error=False)
    def _draw_plot(
        self, generation: int, sheet: str, plot: Plot, frame: Any, image: bool = False
    ) -> None:
        """Work out the figure of `plot` of `frame` for the plot panel, and, with `image`,
        draw it as a PNG, in Chrome here, so the viewer doesn't wait. (Until it is, the
        panel shows it in braille.)"""
        from ...core.plots import braille, figure
        from ...core.renderers import render

        fig, error = None, ""
        try:
            fig = figure(plot, frame)
        except Exception as e:  # (Its column has gone, say, or no row has a value of it)
            error = str(e)
        text = braille(fig, *self.PLOT_TEXT) if fig is not None else error
        drawn = (generation, sheet, fig, error, text)
        if fig is None or not image or not self.plot_panel.shows_image:
            self.call_from_thread(self._plot_drawn, *drawn)
        if fig is None or not image:
            return
        png, problem = None, None
        try:
            png = render(fig, "png")
        except Exception as e:  # (There's no Chrome, say, or it didn't start)
            problem = str(e) or type(e).__name__
        self.call_from_thread(self._plot_drawn, *drawn, png, problem)

    def _plot_drawn(
        self,
        generation: int,
        sheet: str,
        fig: Any,
        error: str,
        text: str,
        png: bytes | None = None,
        problem: str | None = None,
    ) -> None:
        if problem and self._image_problem is None:
            self._image_problem = problem  # (Text from now on, till `P i` tries again)
            self.notify(f"The plot is in braille: {problem}", severity="warning", timeout=10)
        if generation != self._plot_generation or self.view is None or self.view.sheet != sheet:
            return  # (A plot drawn for what's no longer shown)
        self._plot_text = text
        hints = ["P on a column changes it", "P then x removes it"]
        self.plot_panel.show("Plot", hints, fig, error, png)

    # -- the plugin panel -------------------------------------------------------------

    def _say_failed_plugins(self) -> None:
        failed = [p.name for p in installed_plugins.failed()]
        if failed:
            which = f"The plugin{'s' if len(failed) > 1 else ''} {', '.join(failed)}"
            self.notify(
                escape(f"{which} didn't load: `sweet plugins doctor` says why"),
                severity="warning",
                timeout=10,
            )

    def action_plugin_panel(self) -> None:
        """Choose a panel a plugin adds to show beside the grid (with only one, show or
        hide it)."""
        names = PANELS.names()
        if not names:
            self.notify(
                "No plugin adds a panel (`sweet plugins list` says what the installed ones add)",
                severity="warning",
            )
            return
        if len(names) == 1:
            self.show_plugin_panel(names[0], toggle=True)
            return
        shown = self._panel if not self.plugin_panel.has_class("hidden") else None
        keys = [
            (str(n), PANELS.get(name).title + (" (shown)" if name == shown else ""))
            for n, name in enumerate(names[:9], 1)
        ]
        keys += [("I", "hide the panel")] if shown else []

        def done(key: str | None) -> None:
            if key == "I":
                self._toggle_panel(self.plugin_panel)
            elif key and key.isdigit():
                self.show_plugin_panel(names[int(key) - 1])

        self.push_screen(KeyMenu("Plugin panel", keys), done)

    def show_plugin_panel(self, name: str, toggle: bool = False) -> None:
        """Show the panel `name` (a plugin's) in the plugin panel, opening it; with `toggle`,
        close it instead if it's showing that panel."""
        widget = self.plugin_panel
        if toggle and not widget.has_class("hidden") and self._panel == name:
            self._toggle_panel(widget)
            return
        if name != self._panel:
            self._panel, self._panel_basis, self._panel_text = name, None, ""
            self._panel_failed, self._panel_image = False, None
        if widget.has_class("hidden"):
            self._toggle_panel(widget)
        self._update_plugin_panel()

    def _update_plugin_panel(self) -> None:
        """Draw the plugin panel's panel of the sheet (if it's open), away from the screen:
        again only once what it follows changes (the data, the cursor's column, or its
        cell), and one at a time."""
        widget, view = self.plugin_panel, self.view
        if widget.has_class("hidden") or view is None or self._panel not in PANELS:
            return
        panel = PANELS.get(self._panel)
        frame = self.workspace._sheet(view.sheet).frame
        linked = {
            table: self.workspace._sheet(sheet).frame
            for table, sheet in self.workspace.linked_sheets(view.sheet).items()
        }
        image = bool(self.images) and self._image_problem is None
        where: tuple[Any, ...] = ()
        if panel.follows != "sheet":
            where = (self.grid.current_column, tuple(self._selected_columns()))
        if panel.follows == "cell":
            where += (self.grid.cursor_row,)
        # (Drawn again when the sheet's data changes, or a linked sheet's)
        links = tuple((table, id(f)) for table, f in linked.items())
        basis = (view.sheet, panel.name, frame, image, where, links)
        last = self._panel_basis
        if last is not None and last[2] is frame and last[:2] + last[3:] == basis[:2] + basis[3:]:
            return
        if self._panel_busy:
            self._panel_again = True  # (Once the one being drawn is)
            return
        self._panel_basis = basis
        source = self.workspace._sources.get(view.sheet)
        data = PanelData(
            _without_internal(frame),
            sheet=view.sheet,
            column=self.grid.current_column,
            columns=self._selected_columns(),
            width=widget.scrollable_content_region.width or widget.WIDTH - widget.CHROME,
            source={k: v for k, v in source.items() if k != "schema"} if source else None,
            linked={table: _without_internal(f) for table, f in linked.items()},
        )
        if panel.follows == "cell":
            row = self.grid.current_row() or {}
            data.row = {k: v for k, v in row.items() if not is_internal(k)}
            data.value = self.grid.current_value()
        self._panel_busy = True
        self._draw_plugin_panel(view.sheet, panel, data, image)

    @work(thread=True, group="plugin-panel", exit_on_error=False)
    def _draw_plugin_panel(self, sheet: str, panel: Panel, data: PanelData, image: bool) -> None:
        """Draw `panel` of `data` for the plugin panel, and with `image`, its SVG as a PNG, in
        Chrome here, so the viewer doesn't wait."""
        from ...core.renderers import svg_png

        shown, error = draw_panel(panel, data)
        png, problem = (shown.png if image else None), None
        if png is None and image and shown.svg:
            try:
                png = svg_png(shown.svg)
            except Exception as e:  # (There's no Chrome, say, or it didn't start)
                problem = str(e) or type(e).__name__
        self.call_from_thread(self._plugin_panel_drawn, sheet, panel, shown, error, png, problem)

    def _plugin_panel_drawn(
        self,
        sheet: str,
        panel: Panel,
        shown: PanelView,
        error: str,
        png: bytes | None,
        problem: str | None,
    ) -> None:
        self._panel_busy = False
        if problem and self._image_problem is None:
            self._image_problem = problem  # (Text from now on, as for the plot)
            self.notify(
                f"The panel's image isn't shown: {escape(problem)}", severity="warning", timeout=10
            )
        if self.view is not None and self.view.sheet == sheet and panel.name == self._panel:
            from rich.text import Text

            self._panel_text = error or Text.from_ansi(shown.text).plain
            self._panel_failed, self._panel_image = bool(error), panel_image_uri(shown)
            owner = PANELS.owner(panel.name)
            hints = [f"from the plugin {owner}"] if owner else []
            hints.append("I chooses another" if len(PANELS) > 1 else "I hides it")
            self.plugin_panel.show(panel.title, hints, shown.text, error, png)
        if self._panel_again:
            self._panel_again = False
            self._update_plugin_panel()

    # -- the rules panel --------------------------------------------------------------

    def action_toggle_rules(self) -> None:
        if self._toggle_panel(self.rules_panel):
            self._update_rules_panel()

    def _open_rules_panel(self) -> None:
        if self.rules_panel.has_class("hidden"):
            self._toggle_panel(self.rules_panel)
        self._update_rules_panel()

    def _rules_image(self) -> bool:
        """Whether the rules panel shows the rules as their report's PNG (else in text)."""
        return bool(self.images) and self._rules_as_image and self._image_problem is None

    def action_rules_image(self) -> None:
        """Show the rules as Pointblank's report of them (a PNG of it) or in text, in the
        rules panel, opening it if it isn't."""
        if not self.images:
            self.notify(
                "This terminal doesn't show images, so the rules are in text "
                "(SWEET_IMAGES=sixel or tgp says it does)",
                severity="warning",
            )
            return
        image = not self._rules_image()
        self._rules_as_image, self._image_problem = image, None
        self.notify(f"The rules panel shows the rules {'as a report' if image else 'in text'}")
        self._open_rules_panel()

    def action_load_rules(self) -> None:
        """Check the sheet against data quality rules from a YAML file (asking for its
        path), or, with the path cleared, stop checking it."""
        view = self.view
        if view is None:
            return
        sheet, ws = view.sheet, self.workspace
        checked = bool(ws.rules(sheet))
        prompt = f"Check {escape(sheet)} against data quality rules from a YAML file"
        if checked:
            prompt += "\n[dim]Clear the path to stop checking it against rules[/dim]"

        def done(path: str | None) -> None:
            path = (path or "").strip()
            if path or checked:
                self._set_rules(sheet, str(Path(path).expanduser()) if path else None)

        source = ws.rules_source(sheet) or ""
        self.push_screen(PromptScreen(prompt, source, placeholder="rules.yaml"), done)

    def _set_rules(self, sheet: str, path: str | None) -> bool:
        """Check `sheet` against the rules in the file at `path` (None: stop), and show
        them; False (saying why) if they can't be read."""
        try:
            self.workspace.set_rules(path, sheet_name=sheet)
        except ValueError as e:
            self.notify(escape(str(e)), severity="error", timeout=10)
            return False
        if path is None:
            self.notify(f"{escape(sheet)} isn't checked against rules now")
            return True
        count = _plural(len(self.workspace.rules(sheet)), "rule")
        self.notify(f"Checking {escape(sheet)} against {count} from {escape(Path(path).name)}")
        self._open_rules_panel()
        return True

    def _start_rules(self, path: str) -> None:
        """Check each sheet opened on starting against the rules in `path` (`--rules`)."""
        for sheet in list(self.views):
            try:
                self.workspace.set_rules(path, sheet_name=sheet)
            except ValueError as e:
                self.notify(escape(str(e)), severity="error", timeout=10)
                return
        if self.views:
            self._open_rules_panel()

    def _update_rules_panel(self) -> None:
        """Check the sheet's rules on the data in view, for the rules panel (if it's open):
        as the change previewed leaves it, with what that does to them, or as of the step
        viewed."""
        panel, view, ws = self.rules_panel, self.view, self.workspace
        if panel.has_class("hidden") or view is None:
            return
        rules = ws.rules(view.sheet)
        changes, hints = None, []
        pending = self._pending
        if pending is not None and pending[0] in ("add", "replace", "proposal") and view.diff:
            changes = self._preview_guard() if rules else None
            hints.append("as the preview leaves the data")
        elif view.at_step is not None:
            hints.append(f"as of step {view.at_step}")
        source = ws.rules_source(view.sheet)
        if rules and source:
            hints.append(f"from {Path(source).name}")
        if rules and view.is_lazy:
            hints.append(f"on its first {ws.RULE_ROWS:,} rows")
        self._rules_generation += 1
        self._check_rules(
            self._rules_generation, view.sheet, rules, view.base, changes, hints,
            self._rules_image(),
        )  # fmt: skip

    @work(thread=True, exclusive=True, group="rules", exit_on_error=False)
    def _check_rules(
        self,
        generation: int,
        sheet: str,
        rules: list[Any],
        frame: Any,
        changes: list[RuleChange] | None,
        hints: list[str],
        image: bool = False,
    ) -> None:
        """Check `rules` on `frame` (the data in view) for the rules panel, and, with
        `image`, make their report as a PNG, drawn in Chrome here, so the viewer doesn't
        wait. (Until it is, the panel shows them in text.)"""
        from ...core.renderers import render

        ws = self.workspace
        title, text = "Rules", rules_text([], [])
        if rules:
            try:
                violations = ws.check_rules(sheet, frame=frame)
                title, text = rules_title(rules, violations), rules_text(rules, violations)
            except Exception as e:  # (The data's error: a step's, say)
                text, rules = f"[$error]The rules can't be checked: {escape(str(e))}[/]", []
        checked = (generation, sheet, title, hints, change_text(changes), text)
        if not rules or not image or not self.rules_panel.shows_image:
            self.call_from_thread(self._rules_checked, *checked)
        if not rules or not image:
            return
        png, problem = None, None
        try:
            png = render(ws.rule_report(sheet, frame=frame), "png")
        except Exception as e:  # (There's no Chrome, say, or it didn't start)
            problem = str(e) or type(e).__name__
        self.call_from_thread(self._rules_checked, *checked, png, problem)

    def _rules_checked(
        self,
        generation: int,
        sheet: str,
        title: str,
        hints: list[str],
        change: str,
        text: str,
        png: bytes | None = None,
        problem: str | None = None,
    ) -> None:
        if problem and self._image_problem is None:
            self._image_problem = problem  # (Text from now on, till `T i` tries again)
            self.notify(f"The rules are in text: {problem}", severity="warning", timeout=10)
        if generation != self._rules_generation or self.view is None or self.view.sheet != sheet:
            return  # (Rules checked for what's no longer shown)
        self.rules_panel.show(title, hints, change, text, png)
        self._layout_panels()  # (It takes the report's width, if there's room)

    def _preview_guard(self) -> list[RuleChange]:
        """What the change previewed does to the sheet's rules (nothing, with none)."""
        pending = self._pending
        if pending is not None and pending[0] in ("add", "replace"):
            return self._guard
        if pending is not None and pending[0] == "proposal":
            proposal = next((p for p in self.workspace.proposals if p.id == pending[1]), None)
            return list(proposal.guard or []) if proposal is not None else []
        return []

    def _check_guard(self) -> None:
        """Work out what the person's change previewed does to the sheet's rules (a
        proposal's says, in its `guard`)."""
        pending, view, ws = self._pending, self.view, self.workspace
        self._guard = []
        if pending is None or pending[0] not in ("add", "replace") or view is None:
            return
        if view.diff is None or not ws.rules(view.sheet):
            return
        try:
            self._guard = ws.rule_changes(view.diff.after, sheet_name=view.sheet)
        except (StepError, ValueError, pl.exceptions.PolarsError):
            pass  # (The rules panel says why they can't be checked)

    def _confirm_breaks(
        self,
        label: str,
        changes: list[RuleChange],
        accept: Callable[[], None],
        still: Callable[[], bool],
    ) -> None:
        """Ask before accepting a change that breaks error rules (or makes them fail more):
        `accept` accepts it, if `still` says it's still to decide."""
        lines = "\n".join(f"  {escape(c.text())}" for c in changes)
        message = (
            f"[b]{escape(label)}[/b] breaks rules the data is checked against:\n\n{lines}"
            "\n\nAccept it anyway?"
        )

        def done(yes: bool | None) -> None:
            if yes and still():
                accept()

        self.push_screen(ConfirmScreen(message, "Accept"), done)

    def _start_preview(self, pending: tuple[str, Any, str], diff) -> None:
        view = self.view
        if self._pending is None or self._pending[0] == "table":
            self._preview_sort = list(view.sort)  # (A preview in place of another keeps it)
        self._pending = pending
        view.set_mode(diff=diff)
        self._check_guard()
        self._data_changed(reset_cursor=True)

    def _end_preview(self) -> None:
        pending, self._pending = self._pending, None
        self._guard = []
        if pending is not None and pending[0] == "table":  # (The grid shows the data still)
            self._update_topbar()
            self._update_steps_panel()
            return
        view = self.view
        if view is not None:
            view.set_mode()
            # The view's sort comes back, for the columns that are still there
            sort = [(c, d) for c, d in self._preview_sort if c in view.columns]
            if sort:
                view.set_sort(sort)
        self._preview_sort = []
        self._data_changed()

    def action_accept(self) -> None:
        """Accept the preview, or else the oldest proposal waiting on this sheet. (A step
        shown in a demonstration is applied already: a closes it.)"""
        if self._lesson_here():
            self.notify(self.LESSON_KEYS)
            return
        if self._pending is not None and self._pending[0] == "shown":
            self._end_preview()
            return
        if self._pending is None:
            self._decide(True)
            return
        pending = self._pending
        breaks = [c for c in self._preview_guard() if c.blocks]
        if breaks:
            still = lambda: self._pending is pending  # noqa: E731
            self._confirm_breaks(pending[2], breaks, self._accept_preview, still)
            return
        self._accept_preview()

    def _accept_preview(self) -> None:
        """Accept the preview (of a change of the person's, or of a proposal)."""
        kind, payload, _ = self._pending
        sheet = self.view.sheet
        try:
            if kind == "add":
                self.workspace.apply_step(payload)
            elif kind == "replace":
                step_id, step = payload
                self.workspace.replace_step(step_id, step, sheet_name=sheet)
            elif kind in ("proposal", "table"):
                self.workspace.accept(payload)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._end_preview()
        if kind in ("proposal", "table"):
            self._preview_next()

    def _decide(
        self, accept: bool, proposal_id: str | None = None, *, confirmed: bool = False
    ) -> None:
        """Accept or reject a proposal without previewing it: `proposal_id`, or the oldest
        one waiting on this sheet. (Accepting one that breaks error rules asks first, unless
        it's `confirmed`.)"""
        view, ws = self.view, self.workspace
        if view is None or not self._require_live():
            return
        waiting = ws.pending(view.sheet)
        proposal = next((p for p in waiting if p.id == proposal_id), None)
        if proposal is None and proposal_id is None and waiting:
            proposal = waiting[0]
        if proposal is None:
            elsewhere = sorted({p.sheet for p in ws.proposals})
            if elsewhere:
                self.notify(f"The proposals waiting are on {', '.join(elsewhere)}")
            else:
                verb = "accept" if accept else "reject"
                self.notify(f"Nothing to {verb}: no preview or proposal is waiting")
            return
        breaks = [c for c in proposal.guard or [] if c.blocks]
        if accept and breaks and not confirmed:
            self._confirm_breaks(
                f"{proposal.step.label} ({proposal.author})",
                breaks,
                lambda: self._decide(True, proposal.id, confirmed=True),
                lambda: any(p.id == proposal.id for p in ws.pending(proposal.sheet)),
            )
            return
        try:
            self._settle(proposal, accept)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        verb = "Accepted" if accept else "Rejected"
        self.notify(f"{verb} {escape(proposal.step.label)} ({proposal.author})", timeout=3)

    def _settle(self, proposal: Any, accept: bool) -> None:
        """Accept or reject `proposal` (one not previewed), and show what it changes."""
        if accept:
            self.workspace.accept(proposal.id)
        else:
            self.workspace.reject(proposal.id)
        if isinstance(proposal.step, TableStep):
            self._update_topbar()  # (A table step leaves the data as it is)
        elif accept and not proposal.author.startswith("agent"):
            self.view.invalidate()  # (An agent's step refreshes the view when it arrives)
            self._data_changed()
        self._update_steps_panel()

    def _preview_next(self) -> None:
        """After deciding on a previewed proposal, preview the next one on this sheet."""
        view = self.view
        waiting = self.workspace.pending(view.sheet) if view is not None else []
        if waiting:
            self._preview_proposal(waiting[0].id)

    def action_next_change(self) -> None:
        """In a diff preview, jump to the next added, removed, or changed row."""
        view = self.view
        if view is None or not view.diff_rows:
            return
        positions = (
            view.frame()
            .with_row_index("__sweet_pos")
            .filter(pl.col(STATUS) != "=")
            .select("__sweet_pos")
        )
        current = self.grid.cursor_row
        after = positions.filter(pl.col("__sweet_pos") > current).head(1).collect()
        if after.height == 0:
            after = positions.head(1).collect()  # Wrap around
        if after.height == 0:
            self.notify("No changed rows", severity="information")
            return
        self.grid.move_cursor(row=int(after.item()))

    def action_reject(self) -> None:
        """Reject the preview, or else the oldest proposal waiting on this sheet."""
        if self._lesson_here():
            self.notify(self.LESSON_KEYS)
            return
        if self._pending is not None and self._pending[0] == "shown":
            self.notify("That step is applied already: u undoes it, and Esc shows the live data")
            return
        if self._pending is None:
            self._decide(False)
            return
        proposal = self._pending[0] in ("proposal", "table")
        if proposal:
            self.workspace.reject(self._pending[1])
        self._end_preview()
        if proposal:
            self._preview_next()

    def action_escape(self) -> None:
        """Close a drawer, or else leave a preview (rejecting a change of the person's; a
        proposal stays pending) or time travel, in the grid or in the table panel.

        Either way, the grid gets focus.
        """
        if not self.find_bar.has_class("hidden"):
            self._close_find()  # One thing per press
        elif self._close_drawer():
            pass  # One thing per press: the next Esc leaves the preview or time travel
        elif self._lesson_here():
            self._leave_lesson()
        elif self._pending is not None and self._pending[0] in ("proposal", "shown", "table"):
            self._end_preview()
        elif self._pending is not None:
            self.action_reject()
        elif self.view is not None and self.view.at_step is not None:
            self.view.set_mode()
            self._data_changed()
        elif self._table_at is not None and not self.table_panel.has_class("hidden"):
            self._table_at = None
            self._update_table_panel()
        self.grid.focus()

    # -- demonstrations -----------------------------------------------------------------

    #: What the keys do in a lesson
    LESSON_KEYS = "In a lesson, space shows the next step, backspace goes back, and Esc leaves it"

    def _lesson_here(self) -> bool:
        """Whether the sheet in view is playing a lesson."""
        return self._lesson is not None and self.sheet == self._lesson.sheet

    def show_step(self, sheet: str, step: Step, diff: TableDiff) -> None:
        """Show a step an agent just applied in a demonstration as its diff, under its
        caption, until the next one comes (or Esc)."""
        view = self.view
        if view is None or view.sheet != sheet or view.at_step is not None or self._lesson_here():
            return
        if self._pending is not None and self._pending[0] != "shown":
            return  # (The person's own preview stays)
        view.invalidate()
        self._start_preview(("shown", step, f"{step.label} ({step.author})"), diff)

    def play_lesson(
        self, pipeline: Pipeline, *, path: str | None = None, input: str | None = None
    ) -> str | None:
        """Open a lesson's data as a new sheet, before its first step, for the person to step
        through (see `sweet.core.lesson`): with `input`, that data instead of the lesson's
        own. Returns why it can't, or None."""
        if self._pending is not None and self._pending[0] in ("add", "replace"):
            return "The person is previewing a change of their own: decide on it first"
        if self._pending is not None:
            self._end_preview()
        steps = pipeline.active_steps
        if not steps:
            return "The lesson has no steps to play"
        name = lessons.title(pipeline, path)
        source = pipeline.source or {}
        if input is None and loads_itself(source):
            try:
                frame = pipeline.load_source(beside=path)
            except (StepError, ValueError) as e:
                return f"Couldn't read the lesson's data: {e}"
            kept = source if is_query(source) else None  # (A query's sheet keeps its query)
            sheet = self.workspace.make_sheet(frame, name, source=kept)
            self._add_sheet_view(sheet)
        else:
            target = input or lessons.source_path(pipeline, path)
            if target is None:
                return "The lesson has no data to start from: give it some with --input"
            own = input is None  # (Its source says how to read its own data)
            try:
                names = self.workspace.read_sheets(
                    target,
                    lazy=self.lazy,
                    format=source.get("format") if own else None,
                    table=source.get("table") if own else None,
                    query=source.get("query") if own else None,
                    union_by_name=bool(source.get("union_by_name")) if own else False,
                )
            except Exception as e:
                return f"Couldn't read {redact(target)}: {redact(str(e))}"
            for opened in names:
                self._add_sheet_view(opened, show=opened == names[0])
            sheet = names[0]
        self._lesson = _Lesson(name, sheet, steps, lessons.where(pipeline, input))
        self._saved[sheet] = ()  # (The lesson keeps its data, or says where it is)
        self._data_changed()
        self.grid.focus()
        return None

    def _lesson_next(self) -> None:
        """Apply the lesson's next step and show its diff (or, after the last, leave it)."""
        lesson, ws, view = self._lesson, self.workspace, self.view
        done = len(lesson.shown)
        if lesson.error:
            self.notify(
                f"{escape(lesson.steps[done].label)} fails here, so the lesson stops: "
                "backspace goes back, and Esc leaves it",
                severity="warning",
            )
            return
        if done == len(lesson.steps):
            self._leave_lesson()
            return
        step = Step.from_dict(lesson.steps[done].to_dict())  # (A copy, as the sheet keeps it)
        try:
            diff = ws.preview_step(step, sheet_name=lesson.sheet)
            ws.apply_step(step)
        except (StepError, ValueError) as e:
            lesson.error = lessons.why(step, e)
            self.notify(escape(lesson.error), severity="error", timeout=8)
            self._update_topbar()
            return
        lesson.shown.append((step, diff))
        self._saved[lesson.sheet] = self._saved_as(lesson.sheet)  # (As the lesson has them)
        view.invalidate()
        self._start_preview(("shown", step, step.label), diff)

    def _lesson_back(self) -> None:
        """Take back the lesson's last step, showing the one before it."""
        lesson, ws, view = self._lesson, self.workspace, self.view
        if lesson.error:
            lesson.error = ""  # (The failing step was never applied)
            self._update_topbar()
            return
        if not lesson.shown:
            self.notify("This is the start of the lesson: space shows its first step")
            return
        step, _ = lesson.shown.pop()
        last = next((op for op in reversed(ws._journal) if op.snapshot is not None), None)
        try:
            if last is not None and last.sheet == lesson.sheet and last.step.get("id") == step.id:
                ws.undo()  # (Leaving no trace in its history)
            else:
                ws.remove_step(step.id, sheet_name=lesson.sheet)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._saved[lesson.sheet] = self._saved_as(lesson.sheet)
        view.invalidate()
        if lesson.shown:
            before, diff = lesson.shown[-1]
            self._start_preview(("shown", before, before.label), diff)
        else:
            self._end_preview()

    def _leave_lesson(self) -> None:
        """Stop playing the lesson: its sheet keeps the steps shown so far."""
        lesson, self._lesson = self._lesson, None
        if self._pending is not None and self._pending[0] == "shown":
            self._end_preview()
        else:
            self._data_changed()
        done, total = len(lesson.shown), len(lesson.steps)
        if done == total:
            message = f"Lesson done: the sheet keeps its {_plural(done, 'step')}"
        elif done:
            kept = "it" if done == 1 else f"the {done} steps"
            message = f"Left the lesson after step {done} of {total}: the sheet keeps {kept}"
        else:
            message = f"Left the lesson before step 1 of {total}"
        if done:
            message += (
                " · u undoes it, and p saves it as a pipeline"
                if done == 1
                else " · u undoes one, and p saves them as a pipeline"
            )
        self.notify(message, timeout=8)

    def _branch(self, index: int) -> None:
        view = self.view
        if view is None:
            return

        def done(name: str | None) -> None:
            if not name:
                return
            try:
                self.workspace.branch_at(name, index, sheet_name=view.sheet)
            except (StepError, ValueError) as e:
                self.notify(str(e), severity="error", timeout=8)
                return
            self._saved[name] = ()  # (Its steps are saved nowhere yet)
            self._add_sheet_view(name)
            self.notify(f"Branched '{name}' after step {index}")

        self.push_screen(
            PromptScreen(f"Name for a branch after step {index}", f"{view.sheet}_branch"), done
        )

    # -- live data ---------------------------------------------------------------------

    def _live_tick(self) -> None:
        """Bring live sheets up to date (every 0.5 s); stats refresh every 2 s."""
        # (The timer can still fire while the app shuts down, after its widgets are gone)
        if not self.workspace._live or not self.is_running:
            return
        self._live_ticks += 1
        now = time.monotonic()
        if self._flash:
            self._flash = {seq: t for seq, t in self._flash.items() if t > now}
            if not self._flash:
                self.grid.refresh()
        refresh_stats = self._live_ticks % 4 == 0
        for name, view in self.views.items():
            if name in self._frozen or view.read_only:
                continue
            # (Its new rows, whoever brought the sheet up to date: an agent, another viewer)
            self.workspace.refresh_live(name)
            version = getattr(self.workspace._workbook.sheets.get(name), "live_version", None)
            if version is None:
                continue
            if self._live_seen.get(name) != version:
                self._live_seen[name] = version
                self._live_stale.add(name)
                if view is self.view:
                    self.grid.hold_rows()
                    # (Counted before reload, so the scroll area fits the new rows)
                    rows = view.refresh(stats=False)
                    self.grid.reload()
                    if self._following.get(name, False):
                        self.grid.move_cursor(row=rows - 1)
                else:
                    view.invalidate(stats=False, count=True)
            # (Stats kept, a little stale, till found again: new rows a tick or a session call
            # brought in since the last stats tick, or before the sheet was shown)
            if refresh_stats and view is self.view and name in self._live_stale:
                self._live_stale.discard(name)
                self._compute_stats(view, fresh=True)
                self._update_plot_panel()  # (The plot and the rules, as often as the stats)
                self._update_plugin_panel()
                self._update_rules_panel()
        if self.view is not None and self.workspace.live_table(self.view.sheet) is not None:
            self._update_topbar()

    def action_toggle_freeze(self) -> None:
        view = self.view
        table = self.workspace.live_table(view.sheet) if view is not None else None
        if table is None:
            self.notify("Freezing applies to live (followed) sheets", severity="information")
            return
        if view.sheet in self._frozen:
            del self._frozen[view.sheet]
            self._following[view.sheet] = True
            self._live_tick()
        else:
            # (New rows are the ones since what it shows: those since its last refresh too)
            sheet = self.workspace._workbook.sheets[view.sheet]
            self._frozen[view.sheet] = getattr(sheet, "live_total", table.total)
        self._update_topbar()

    def action_add_alert(self) -> None:
        view = self.view
        if view is None:
            return

        def done(text: str | None) -> None:
            if not text:
                return
            try:
                self.session.add_alert({"sql": text}, sheet=view.sheet)
            except Exception as e:
                self.notify(str(e), severity="error", timeout=8)
                return
            self.notify(f"Alert added: every row satisfies {text}")

        self.push_screen(
            PromptScreen(
                "Alert when a new row breaks this condition (SQL)", placeholder="temp_c < 60"
            ),
            done,
        )

    # -- live session: agents, attention, policy, demos --------------------------------

    def command_ids(self) -> list[str]:
        return [c.id for c in COMMANDS]

    def _share_selection(self) -> None:
        view = self.view
        if view is None or view.read_only or not self._in_control():
            return  # (Agents see the selection of the person in control)
        r0, r1, c0, c1 = self.grid.selection
        self.session.set_selection(
            Selection(view.sheet, r0, r1 + 1, self.grid.columns[c0 : c1 + 1])
        )

    def _highlight_for(self, row: dict[str, Any], column: str) -> str | None:
        if self._flash and row.get(LIVE_SEQ) in self._flash:
            return "red"
        row_id = row.get(ROW_ID)
        if not self.session.highlights or self.view is None:
            return None
        for h in self.session.highlights.values():
            if h.sheet != self.view.sheet:
                continue
            if (
                (h.kind == "cell" and h.row == row_id and h.column == column)
                or (h.kind == "row" and h.row == row_id)
                or (h.kind == "column" and h.column == column)
            ):
                return h.color
        return None

    def _highlight_note(self) -> str:
        row = self.grid.current_row()
        column = self.grid.current_column
        if row is None or self.view is None:
            return ""
        for h in self.session.highlights.values():
            if (
                h.sheet == self.view.sheet
                and h.note
                and (
                    (h.kind == "cell" and h.row == row.get(ROW_ID) and h.column == column)
                    or (h.kind == "row" and h.row == row.get(ROW_ID))
                    or (h.kind == "column" and h.column == column)
                )
            ):
                return f"{h.author}: {h.note}"
        return ""

    def _column_badge(self, column: str) -> str:
        view = self.view
        if view is None:  # (A preview's or an earlier step's columns are the sheet's too)
            return ""
        masked = self.session.masked_columns(view.sheet, EVERY_AGENT)
        if column in masked:
            return "🔒"
        if column in self.session.pii(view.sheet):
            return "PII?"
        return ""

    def _on_session_event(self, event: str, data: dict[str, Any], foreign: bool = False) -> None:
        """React to changes made through the session (mostly by agents, or the people at
        other viewers: their changes are `foreign`, heard in this viewer's turn)."""
        if not self.is_running:
            return
        if active_app.get(None) not in (self, None):  # (Another viewer's, or its agents')
            self.call_later(self._on_session_event, event, data, foreign=True)
            return
        author = str(data.get("author", ""))
        by_agent = author.startswith("agent")
        if foreign:
            self._sync_sheets()
        if event == "viewers":
            self._viewers_changed(data)
        if event in ("step", "amend", "transform", "undo", "redo") and (by_agent or foreign):
            for view in self.views.values():
                view.invalidate()
            if self._pending is not None and self._pending[0] == "shown":
                self._end_preview()  # (Its diff is out of date: a step comes with its own)
            else:
                self._data_changed()
        elif event in ("propose", "accept", "reject", "drop"):
            pending = self._pending
            if event == "propose" and by_agent and self._demo_previews(data.get("sheet")):
                self._preview_next()  # (A demonstration shows each proposal as it comes)
            if event == "drop":
                label = any_step(data["step"]).label if data.get("step") else "a step"
                self.notify(
                    f"{data.get('proposer', 'A')}'s proposal {escape(label)} no longer applies, "
                    f"so it's gone: {escape(str(data.get('reason', '')))}",
                    severity="warning",
                    timeout=10,
                )
                if (
                    pending
                    and pending[0] in ("proposal", "table")
                    and pending[1] == data.get("proposal")
                ):
                    self._end_preview()
            self._update_proposal_toasts()
            self._update_steps_panel()
        elif event == "table":
            self._update_steps_panel()
            self._update_topbar()
        elif event == "plot":
            self._update_plot_panel()
        elif event == "rules":
            self._check_guard()  # (The change previewed against the new rules)
            self._update_proposal_toasts()
            self._update_steps_panel()
            self._update_topbar()
        elif event == "export" and data.get("what") != "table":  # (A table keeps no steps)
            self._mark_saved(data.get("sheet"), str(data.get("what", "data")))
        elif event == "highlight":
            highlight = data.get("highlight")
            here = self.view is not None and self._in_control()  # (Others look on their own)
            if highlight and here and highlight["sheet"] == self.view.sheet:
                if (
                    highlight.get("row") is not None
                    and not self.view.sort
                    and not self.view.read_only
                ):
                    self.grid.move_cursor(row=int(highlight["row"]), column=highlight.get("column"))
                elif highlight.get("column"):
                    self.grid.move_cursor(column=highlight["column"])
            self.grid.refresh()
        elif event == "policy":
            self.grid.reload()
        elif event == "alert":
            alert = data.get("alert", {})
            self._alert_toast(alert)
            expiry = time.monotonic() + 3.0
            for seq in alert.get("seqs", [])[:500]:
                self._flash[seq] = expiry
            self.grid.refresh()
        if event == "demo" and self.session.demo is None:
            if self._pending is not None and self._pending[0] == "shown":
                self._end_preview()
        if event == "demo":
            self._update_topbar()  # (A demonstration captions proposals, and space takes them)
        if event in ("agent", "narrate", "demo", "control", "policy", "propose"):
            self._update_agent_strip()
        if event == "narrate" and data.get("text"):
            self._update_status()

    def _demo_previews(self, sheet: str | None) -> bool:
        """Whether a demonstration would preview a proposal on `sheet` as it comes: it's in
        view, live (or showing a step), and the person isn't busy with a preview."""
        view = self.view
        return (
            self.session.demo is not None
            and view is not None
            and view.sheet == sheet
            and view.at_step is None
            and not self._lesson_here()
            and (self._pending is None or self._pending[0] == "shown")
        )

    #: How many proposals an agent's toast lists, and how long it stays without a decision
    TOAST_PROPOSALS, TOAST_SECONDS = 3, 3600

    def _update_proposal_toasts(self) -> None:
        """One toast per agent with proposals waiting, listing them with the keys that
        decide them: replaced as the agent proposes more, and gone once they're decided."""
        waiting: dict[str, list[Any]] = {}
        pending = self._pending
        previewed = pending[1] if pending and pending[0] in ("proposal", "table") else None
        for proposal in self.workspace.proposals:
            if self.session.demo is not None and proposal.id == previewed:
                continue  # (A demonstration's caption says what it is, and space takes it)
            waiting.setdefault(proposal.author, []).append(proposal)
        for author in [a for a in self._proposal_toasts if a not in waiting]:
            self._unnotify(self._proposal_toasts.pop(author)[1])
        sheets = len(self.workspace.sheet_names)
        # (A toast is 60 cells wide, or half its rack (the screen less a 2-cell scrollbar), and
        # has 3 for its border and padding: a label is cut to fit its line, not left to wrap)
        room = min(60, (self.size.width - 2) // 2) - 3
        for author, proposals in waiting.items():
            lines = []
            for n, proposal in enumerate(proposals[: self.TOAST_PROPOSALS], 1):
                number = f"{n}. " if len(proposals) > 1 else ""
                where = f" (on {proposal.sheet})" if sheets > 1 else ""
                label, fits = proposal.step.label, max(room - len(number) - len(where), 20)
                label = label if len(label) <= fits else label[: fits - 1] + "…"
                lines.append(f"{number}{escape(label + where)}")
                summary = rules_summary(proposal.guard)  # (What it does to the rules)
                if summary is not None:
                    text, fits = summary[0], max(room - len(number), 20)
                    text = text if len(text) <= fits else text[: fits - 1] + "…"
                    lines.append(f"{' ' * len(number)}[${summary[1]}]{escape(text)}[/]")
            if len(proposals) > self.TOAST_PROPOSALS:
                lines.append(f"[dim]and {len(proposals) - self.TOAST_PROPOSALS} more[/dim]")
            keys = "[b]a[/b] accept · [b]r[/b] reject"
            if len(proposals) > 1:
                keys = "[b]a[/b] accepts 1 · [b]r[/b] rejects it"
            lines.append(f"{keys} · [b]t[/b] review")
            message = "\n".join(lines)
            old = self._proposal_toasts.get(author)
            if old is not None and old[0] == message:
                continue
            if old is not None:
                self._unnotify(old[1], refresh=False)
            title = f"{author} proposes"
            if len(proposals) > 1:
                title += f" {len(proposals)} steps"
            toast = Notification(message, title, timeout=self.TOAST_SECONDS, markup=True)
            self._proposal_toasts[author] = (message, toast)
            # (Added now, as App.notify's handler would, so that the next update replaces
            # it even if the proposals come in a burst before any message is handled)
            self._notifications.add(toast)
            self._refresh_notifications()

    ALERT_SECONDS = 8

    def _alert_toast(self, alert: dict[str, Any]) -> None:
        """Toast an alert, in place of its rule's last toast if that's still up: a rule that
        each batch of a fast feed breaks has one toast, counting the rows."""
        key = (alert.get("sheet", ""), alert.get("rule", ""))
        alerts, rows = 1, int(alert.get("count") or 0)
        old = self._alert_toasts.pop(key, None)
        if old is not None and not old[2].has_expired and old[2] in self._notifications:
            alerts, rows = old[0] + 1, old[1] + rows
            self._unnotify(old[2], refresh=False)
        message = escape(f"⚠ {alert.get('sheet')}: {alert.get('message')}")
        if alerts > 1 and alert.get("kind") == "row":
            message += f"\n[dim]{rows:,} rows so far, in {alerts:,} batches[/dim]"
        elif alerts > 1:
            message += f"\n[dim]{alerts:,} times so far[/dim]"
        severity = "error" if alert.get("severity") == "error" else "warning"
        toast = Notification(message, severity=severity, timeout=self.ALERT_SECONDS, markup=True)
        self._alert_toasts[key] = (alerts, rows, toast)
        # (Added now, as App.notify's handler would, so that the next alert replaces it)
        self._notifications.add(toast)
        self._refresh_notifications()

    def _viewers_changed(self, data: dict[str, Any]) -> None:
        """Someone attached or left, asked for control, or got it."""
        session, seen = self.session, self._seen_viewers
        joined = [n for n in session.viewers if n not in seen and n != self.seat]
        left = [n for n in seen if n not in session.viewers and n != self.seat]
        self._seen_viewers = list(session.viewers)
        for name in joined:
            self.notify(f"{escape(name)} is viewing the session too (sweet attach)", timeout=5)
        for name in left:
            self.notify(f"{escape(name)} left the session", timeout=5)
        has = self._in_control()
        if has != self._had_control:
            self._had_control = has
            if has:
                self.notify("You have control", timeout=4)
            else:
                if self._pending is not None and self._pending[0] in ("add", "replace"):
                    self._end_preview()  # (A change of one's own: it's for whoever has control)
                self._close_line()
                how = "^ takes it back" if self.host is None else "^ asks for it"
                holder = escape(session.holder or "Another viewer")
                self.notify(f"{holder} has control now · {how}", timeout=5)
        asking = [n for n in session.requests if n not in self._seen_requests]
        self._seen_requests = list(session.requests)
        if has and asking:
            self.notify(f"{escape(', '.join(asking))} asks for control · ^ hands it over")
        self._update_agent_strip()
        self.refresh_bindings()

    def _viewers_part(self) -> str:
        """The agent strip's part about the session's viewers: who has control, and who
        else is viewing it."""
        session = self.session
        names = [*([] if session.unattended else [session.host_name]), *session.viewers]

        def label(name: str) -> str:
            return "you" if name == self._seat_name else escape(name)

        holder = session.holder
        others = [label(n) for n in names if n != holder]
        part = f"control: [b]{label(holder)}[/b]" if holder else "no one has control"
        part += f" · viewing: {', '.join(others)}" if others else ""
        if self._in_control() and session.requests:
            hint = f"^ hands it to {escape(session.requests[0])}"
        elif self._in_control():
            hint = ""
        elif self.seat in session.requests:
            hint = "asked for control"
        else:
            hint = "^ takes it back" if self.host is None else "^ asks for control"
        return part + (f" [dim]{hint}[/dim]" if hint else "")

    def _update_agent_strip(self) -> None:
        strip = self.query_one("#agent-strip", Static)
        session = self.session
        agents = session.agents or session.demo is not None or session.narration
        if not agents and not session.viewers:
            strip.add_class("hidden")
            return
        strip.remove_class("hidden")
        parts = [self._viewers_part()] if session.viewers else []
        if session.agents:
            parts.append("● " + ", ".join(session.agents) + f" [dim]({session.policy.mode})[/dim]")
        if session.control == "human":
            parts.append("[b]you have control[/b] · ctrl+r resumes the agent")
        elif session.demo is not None:
            speed = session.demo["speed"]
            hint = "space: next" if session.demo["mode"] == "step" else f"{speed:g}× · +/- speed"
            parts.append(f"demo ({hint})")
        if session.narration:
            parts.append(f"[i]“{session.narration}”[/i]")
        if session.policy.active or session.policy.grants:
            rules = len(session.policy.masks) + (1 if session.policy.mask_pii else 0)
            grants = len(session.policy.grants)
            locks = [f"{rules} mask rule{'s' * (rules != 1)}"] if rules or not grants else []
            locks += [f"{grants} grant{'s' * (grants != 1)}"] if grants else []
            parts.append("🔒 " + ", ".join(locks))
        if agents:
            parts.append("[dim]ctrl+x stop agents · M mode[/dim]")
        strip.update("  ·  ".join(parts))

    def on_key(self, event) -> None:
        """In a lesson, space shows the next step and backspace goes back. During demos,
        space (or a) accepts a proposal previewed and lets the agent go on, r rejects it and
        lets the agent go on, +/- change speed, and other keys take control.

        (Space, +, = and backspace are also commands; in a lesson or a demo they're its.)
        """
        if self.screen.is_modal or isinstance(self.focused, Input):
            return  # (Typing)
        if self._lesson_here():
            if event.key in ("space", "backspace"):
                if self._require_control():  # (Its steps change the sheet)
                    self._lesson_next() if event.key == "space" else self._lesson_back()
                event.prevent_default()
                event.stop()
            return
        session = self.session
        if session.demo is None or not self._in_control():
            return  # (A demonstration is the viewer in control's to step through)
        stepping = session.demo["mode"] == "step" and session.control != "human"
        pending = self._pending
        proposal = pending is not None and pending[0] in ("proposal", "table")
        # (a accepts as space does; r rejects a proposal, and lets the agent go on too)
        if (event.key in ("space", "a") and (stepping or proposal)) or (
            event.key == "r" and proposal
        ):
            if proposal:
                self.action_reject() if event.key == "r" else self.action_accept()
            if stepping:
                session.advance()
            event.prevent_default()
            event.stop()
        elif event.key in ("a", "r"):
            pass  # (Deciding on the agent's proposals is part of the demonstration)
        elif event.key in ("plus", "equals_sign", "minus", "underscore"):
            faster = event.key in ("plus", "equals_sign")
            session.set_speed(session.demo["speed"] * (1.5 if faster else 1 / 1.5))
            self._update_agent_strip()
            event.prevent_default()
            event.stop()
        elif event.key != "ctrl+r" and session.control != "human":
            session.take_control()
            self.notify("You took control. The agent waits until you resume (ctrl+r).", timeout=5)
            self._update_agent_strip()

    def action_resume_agent(self) -> None:
        if self.session.control == "human":
            self.session.resume()
            self.notify("Agent resumed")
            self._update_agent_strip()

    def action_agent_mode(self) -> None:
        modes = ["read-only", "propose", "auto"]
        current = self.session.policy.mode
        new = modes[(modes.index(current) + 1) % len(modes)]
        self.session.set_policy(mode=new, author="human")
        self.notify(f"Agent mode: {new}")
        self._update_agent_strip()

    def action_stop_agents(self) -> None:
        self.session.set_policy(mode="read-only", author="human")
        if self.session.demo is not None:
            self.session.end_demo()
        self.session.clear_highlights(author="human")
        self.notify("Agents stopped: read-only mode", severity="warning")
        self.grid.refresh()
        self._update_agent_strip()

    def action_mask_column(self) -> None:
        column = self.grid.current_column
        view = self.view
        if column is None or view is None:
            return
        if column in self.session.policy.masks:
            self.session.set_policy(unmask=column, author="human")
            self.notify(f"{column} is visible to agents again")
        else:
            self.session.set_policy(mask=column, author="human")
            self.notify(f"{column} is masked from agents 🔒")
        self.grid.reload()
        self._update_agent_strip()

    def action_mask_pii(self) -> None:
        enabled = not self.session.policy.mask_pii
        self.session.set_policy(mask_pii=enabled, author="human")
        self.notify("Detected PII is masked from agents" if enabled else "PII masking off")
        self.grid.reload()
        self._update_agent_strip()

    def action_clear_highlights(self) -> None:
        self.session.clear_highlights(author="human")
        self.grid.refresh()

    # -- agent/test hooks -----------------------------------------------------------

    def screen_state(self, *, host: bool = False) -> dict[str, Any]:
        """What's on screen, as data (the agent-facing Screen IR): the screen of the viewer
        in control, this one's or a guest's (this one's, with `host`: the HTML view's)."""
        viewer = self if host else self._controlling()
        if active_app.get(None) is viewer:
            return viewer._screen_state()
        with viewer._context():  # (Its widgets, in its own turn: a guest's)
            return viewer._screen_state()

    def _screen_state(self) -> dict[str, Any]:
        state = self.grid.state() if self.view is not None else {}
        if self.view is not None:
            r0, r1, c0, c1 = self.grid.selection
            state["selection"] = {"rows": [r0, r1 + 1], "columns": self.grid.columns[c0 : c1 + 1]}
            state["visible_window"] = self.grid.visible_window()
        state.update(
            {
                "sheet": self.sheet,
                "sheets": list(self.views),
                "inspector_open": not self.inspector.has_class("hidden"),
                "steps_panel_open": not self.steps_panel.has_class("hidden"),
                "table_panel_open": not self.table_panel.has_class("hidden"),
                "plot_panel_open": not self.plot_panel.has_class("hidden"),
                "plugin_panel_open": not self.plugin_panel.has_class("hidden"),
                "rules_panel_open": not self.rules_panel.has_class("hidden"),
                "mode": self._mode(),
                "preview": self.view.diff.to_dict()
                if self.view is not None and self.view.diff
                else None,
                "steps": [s.label for s in self.workspace.pipeline(self.sheet).steps]
                if self.sheet
                else [],
            }
        )
        bar = self.find_bar
        if not bar.has_class("hidden"):
            state["find"] = {
                "query": bar.query,
                "match": bar.match,
                "ignore_case": bar.ignore_case,
                "columns": self._find_columns(),
                "matches": self._find_total,
            }
        if not self.command_line.has_class("hidden"):
            state["command_line"] = self.command_line.input.value
        if self._pending is not None and self._pending[0] in ("proposal", "table"):
            state["proposal"] = self._pending[1]  # (The proposal previewed)
        if not self.table_panel.has_class("hidden") and self.sheet:
            # (What the panel shows, not the table: an agent's `table` masks its values)
            pending = self._pending
            ids = [s.id for s in self.workspace.table_steps(self.sheet)]
            state["table_panel"] = (
                f"proposal {pending[1]}"
                if pending is not None and pending[0] == "table"
                else f"as of T{ids.index(self._table_at) + 1}"
                if self._table_at in ids
                else "every table step"
            )
            state["table_panel_shows"] = "image" if self.table_panel.shows_image else "text"
        if not self.plot_panel.has_class("hidden") and self.sheet:
            plot = self.workspace.plot(self.sheet)
            state["plot_panel"] = plot.describe() if plot is not None else "no plot"
            state["plot_panel_shows"] = "image" if self.plot_panel.shows_image else "text"
            state["plot_text"] = self._plot_text  # (Masked for an agent, of a masked column)
        if not self.plugin_panel.has_class("hidden") and self.sheet and self._panel:
            state["plugin_panel"] = self._panel
            state["panel_text"] = self._panel_text  # (Withheld from agents, of masked data)
            state["panel_failed"] = self._panel_failed
            state["panel_image"] = self._panel_image  # (For the HTML view: see Session.screen)
        lesson = self._lesson if self._lesson_here() else None
        if lesson is not None:
            state["lesson"] = {
                "name": lesson.name,
                "step": len(lesson.shown),
                "of": len(lesson.steps),
                "error": lesson.error or None,
            }
        caption = self._caption()
        if caption is not None:
            counter, label, does, note = caption
            state["caption"] = f"{counter}  {label}: {does}".strip() + (f"\n{note}" if note else "")
        return state

    def _mode(self) -> str:
        """What the grid shows: the live data, a lesson, a step applied in a demonstration,
        a preview, or the data as of an earlier step ("history")."""
        if self._lesson_here():
            return "lesson"
        if self._pending is not None:
            return "applied" if self._pending[0] == "shown" else "preview"
        return "history" if self.view is not None and self.view.at_step is not None else "live"


def _seat() -> str | None:
    """Which viewer is asking (see `Workspace.seat`): the seat of the app whose turn it is,
    or, in a thread worker, of the app the worker's for (the host's is None)."""
    app = active_app.get(None)
    if app is None and (worker := active_worker.get(None)) is not None:
        with contextlib.suppress(Exception):
            app = worker.node.app
    return getattr(app, "seat", None)


def _key_order(key: str) -> tuple[int, str, bool]:
    """Where a key goes in ?'s list: letters first (a, A, b, B, ...), then the other
    characters, then named keys (esc, space, ...), then Ctrl+ ones."""
    if len(key) == 1:
        return (0 if key.isalpha() else 1, key.lower(), key.isupper())
    return (3 if key.startswith("Ctrl+") else 2, key.lower(), False)


def _type_for(text: str) -> str:
    """The type a value typed into a cell suggests: a number, true or false, a date or a
    time, or else text."""
    kind = suggest_type(pl.Series([text.strip()]))
    if kind is None or (kind == "Boolean" and text.strip().lower() not in ("true", "false")):
        return "String"
    return kind


def _plural(count: int, word: str, words: str | None = None) -> str:
    return f"{count:,} {word if count == 1 else words or word + 's'}"


def _cells(rows: int, columns: int) -> str:
    """E.g. "6 cells (3 rows × 2 columns)"."""
    size = f"{_plural(rows, 'row')} × {_plural(columns, 'column')}"
    return f"{_plural(rows * columns, 'cell')} ({size})"


def _listed(names: list[str], limit: int = 3) -> str:
    """Names for a sentence: "a", "a and b", or "a, b, c and 2 more"."""
    if len(names) > limit:
        return ", ".join(names[:limit]) + f" and {len(names) - limit} more"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _pasted_value(text: str, dtype: pl.DataType) -> str | None:
    """A pasted cell's text for a column of `dtype`: blank is null, and numbers lose
    thousands separators (and read "−" as a minus)."""
    if not text.strip():
        return None
    return clean_number(text) if dtype.is_numeric() else text


def _without_internal(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """A sheet's data without Sweet's own columns (for a plugin's panel)."""
    schema = frame_schema(frame)
    shown = [c for c in schema if not is_internal(c)]
    return frame if len(shown) == len(schema) else frame.select(shown)


def _source_where(
    source: dict[str, Any], sheet: str, limit: int = 60, *, detail: bool = False
) -> str:
    """Where a sheet's data came from, to show: its file or URI (shortened to `limit`).

    With `detail`, a database's table, or the query (on a line of its own), or that the
    sheet was made in Sweet (so its pipeline holds its rows). A query of other sheets is
    the sheets it read (and, with `detail`, the query).
    """
    if detail and is_inline(source):
        return "made in Sweet"
    if is_query(source):
        where = describe_query(source)
        where = where if len(where) <= limit else where[: limit - 1] + "…"
        return where + (f"\n   {' '.join(source['sql'].split())}" if detail else "")
    where = _short_path(source.get("path") or source.get("uri") or sheet, limit)
    if not is_database_source(source):
        return where
    if source.get("query") is not None:
        query = " ".join(source["query"].split())
        return f"SQL on {where}" + (f"\n   {query}" if detail else "")
    table = source.get("table")  # (None for a workbook of one worksheet)
    return f"{where} › {table}" if detail and table is not None else where


def _short_path(path: str, limit: int = 60) -> str:
    """A display form of a path: relative to cwd or ~ where possible, middle-truncated."""
    if "://" not in path:
        try:
            p = Path(path).expanduser().resolve()
            try:
                path = str(p.relative_to(Path.cwd()))
            except ValueError:
                home = Path.home()
                path = "~/" + str(p.relative_to(home)) if p.is_relative_to(home) else str(p)
        except (OSError, ValueError):
            pass
    if len(path) <= limit:
        return path
    keep = (limit - 1) // 2
    return path[:keep] + "…" + path[-(limit - keep - 1) :]


class NoTerminal(RuntimeError):
    """The viewer was started with no terminal to draw on and read keys from: in a script,
    say, or an agent's shell, where it would wait for keys that never come."""


def _has_terminal() -> bool:
    return os.isatty(0) and os.isatty(2)  # (Textual reads keys from stdin, draws on stderr)


class BadPolicy(ValueError):
    """`.sweet/policy.yaml` can't be read. The viewer doesn't open without it, since that
    would show the columns it masks."""


def read_policy() -> Policy:
    """`.sweet/policy.yaml`, from the working directory or a parent, or the default policy
    when there's none.

    Raises:
        BadPolicy: When there's one and it can't be read.
    """
    path = Policy.find()
    try:
        return Policy.load(path) if path else Policy()
    except (OSError, ValueError) as e:
        raise BadPolicy(
            f"Can't read {path}: {e}. The viewer won't open without its masks: fix the file, "
            "or move it aside"
        ) from e


def run_viewer(
    targets: list[str],
    *,
    stdin_data: bytes | None = None,
    lazy: bool | None = None,
    session: str | None = "",
    mask_pii: bool = False,
    follow: bool = False,
    stdin_fd: int | None = None,
    new_sheet: tuple[str, pl.DataFrame | None] | None = None,
    lesson: tuple[Pipeline, str | None, str | None] | None = None,
    rules: str | None = None,
    union_by_name: bool = False,
) -> None:
    """Open the viewer on `targets` (checking each against the rules in the file at
    `rules`, if given; reading a glob's files by their columns' names, with
    `union_by_name`).

    Raises:
        BadPolicy: When `.sweet/policy.yaml` can't be read.
        NoTerminal: With no terminal (stdin and stderr) to run in.
    """
    from .images import probe

    policy = read_policy()
    if not _has_terminal():
        first = targets[0] if targets else ""
        if re.fullmatch(r"[a-z][a-z-]*", first) and not Path(first).exists():  # (A typo)
            raise NoTerminal(f"There's no command {first} (sweet --help lists them)")
        raise NoTerminal(
            "The viewer needs a terminal: for a look at data as text, use sweet peek"
        )
    images = probe()  # (Before the viewer starts: then Textual reads what the terminal says)
    ViewerApp(
        targets,
        stdin_data=stdin_data,
        lazy=lazy,
        session=session,
        mask_pii=mask_pii,
        policy=policy,
        follow=follow,
        stdin_fd=stdin_fd,
        new_sheet=new_sheet,
        lesson=lesson,
        images=images,
        rules=rules,
        union_by_name=union_by_name,
    ).run()


__all__ = ["BadPolicy", "NoTerminal", "ViewerApp", "read_policy", "run_viewer"]
