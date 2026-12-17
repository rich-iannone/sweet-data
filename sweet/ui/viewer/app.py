"""ViewerApp: the Sweet data viewer.

Opens files, globs, directories, remote URLs, or stdin as sheets of a
`Workspace` and shows them in a virtualized `DataView`. Every change is a
journaled step; sorting is a view (it becomes a step when data is saved).
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import polars as pl
from rich.markup import escape
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.events import Resize
from textual.widget import Widget
from textual.widgets import Footer, Static, Tab, Tabs

from ...core.diff import STATUS
from ...core.io import write_file
from ...core.pipeline import PIPELINE_SUFFIX
from ...core.steps import Step, StepError, dtype_name, typed_value, value_filter_step
from ...core.view import ROW_ID, TableView
from ...core.workspace import Workspace
from ...core.policy import Policy
from ...core.session import Selection, Session
from ...core.stream import LIVE_SEQ, is_stream_target
from ...session.server import SessionServer
from .commands import COMMANDS, COMMANDS_BY_ID, SweetCommands, bindings
from .data_view import DataView, format_value, short_type
from .forms import CastForm, DedupeForm, FillForm, suggest_type
from .panels import ConfirmScreen, Inspector, OverviewScreen, PromptScreen
from .steps_panel import ComposerScreen, StepsPanel

#: The actions of registry commands (without arguments)
_COMMAND_ACTIONS = frozenset(c.action.split("(")[0] for c in COMMANDS)


class ViewerApp(App):
    """Open anything; look, understand, and reshape it."""

    TITLE = "sweet"
    COMMANDS = App.COMMANDS | {SweetCommands}
    BINDINGS = bindings()

    CSS = """
    Screen { layout: vertical; }
    #topbar { height: 1; background: $panel; color: $text; padding: 0 1; }
    #topbar .muted { color: $text-muted; }
    #topbar, #status, #agent-strip { text-wrap: nowrap; text-overflow: ellipsis; }
    Tabs { height: 2; }
    Tabs.hidden { display: none; }
    #main { height: 1fr; layers: default drawer; }
    #main > .-drawer { layer: drawer; }
    #grid { width: 1fr; height: 1fr; }
    #status { height: 1; background: $panel; color: $text-muted; padding: 0 1; }
    #empty {
        width: 1fr; height: 1fr; content-align: center middle; color: $text-muted;
    }
    #agent-strip { height: 1; background: $primary-darken-2; color: $text; padding: 0 1; }
    #agent-strip.hidden { display: none; }
    """

    #: Columns the grid keeps beside side panels. With less room, a panel opens as a
    #: drawer over the grid instead (one at a time).
    GRID_MIN_WIDTH = 40

    #: Commands only the person may run (agents get an error)
    HUMAN_ONLY = frozenset(
        {"preview.accept", "preview.reject", "agent.mode", "agent.stop", "policy.mask_column",
         "policy.mask_pii", "demo.resume", "app.quit", "file.open", "file.save"}
    )  # fmt: skip
    #: Commands that change data (agents need 'auto' mode)
    DATA_COMMANDS = frozenset(
        {"edit.cell", "filter.equal", "filter.exclude", "column.drop", "history.undo",
         "history.redo", "step.new", "row.insert_below", "row.insert_above", "row.delete",
         "row.dedupe", "column.add", "column.rename", "column.cast", "column.fill",
         "column.move_left", "column.move_right", "column.move_first", "column.move_last"}
    )  # fmt: skip
    #: Rows `x` deletes at most (more is a job for a filter)
    MAX_DELETE = 10_000
    #: Actions of commands that work before any data is open (the rest are hidden)
    NO_DATA_ACTIONS = frozenset(
        {"open_file", "quit", "agent_mode", "stop_agents", "resume_agent"}
    )  # fmt: skip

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
    ) -> None:
        super().__init__()
        self.targets = list(targets or [])
        self.stdin_data = stdin_data
        # Live data: open targets as streams (`follow`), reading piped stdin from `stdin_fd`
        self.follow = follow
        self.stdin_fd = stdin_fd
        self._following: dict[str, bool] = {}  # sheet -> cursor sticks to the newest row
        self._frozen: dict[str, int] = {}  # sheet -> rows ingested when frozen
        self._flash: dict[int, float] = {}  # row sequence number -> flash expiry (alerts)
        self._live_ticks = 0
        self.lazy = lazy
        self.workspace = Workspace()
        # The live session agents attach to (`session` is its name; "" picks one;
        # None means no socket server, e.g. in tests)
        self.session_name = session
        if policy is None:
            try:
                policy = Policy.discover() or Policy()
            except (OSError, ValueError):
                policy = Policy()
        if mask_pii:
            policy.mask_pii = True
        self.session = Session(self.workspace, policy=policy, ui=self, name=session or "sweet")
        self.server: SessionServer | None = None
        self.views: dict[str, TableView] = {}
        self.sheet: str | None = None
        self._tab_sheets: dict[str, str] = {}  # tab id -> sheet name
        # A pending change shown as a diff preview: (kind, payload, title), where
        # kind is "add" (a Step), "replace" ((step id, Step)), or "proposal" (id)
        self._pending: tuple[str, Any, str] | None = None
        self._preview_sort: list[tuple[str, bool]] = []  # The view's sort before a preview
        self._last_panel: Widget | None = None  # The side panel opened most recently
        # Moving columns with < and >: (the move step's id, the column order before it)
        self._move_run: tuple[str, list[str]] | None = None

    # -- layout -------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static("sweet", id="topbar")
        yield Tabs(id="sheets", classes="hidden")
        with Horizontal(id="main"):
            yield StepsPanel(id="steps", classes="hidden")
            yield DataView(id="grid")
            yield Static("Open a file with [b]Ctrl+O[/b], or run [b]sweet <path>[/b]", id="empty")
            yield Inspector(id="inspector", classes="hidden")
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
    def view(self) -> TableView | None:
        return self.views.get(self.sheet) if self.sheet else None

    async def on_mount(self) -> None:
        self.grid.highlight_lookup = self._highlight_for
        self.grid.column_badge = self._column_badge
        self.session.subscribe(self._on_session_event)
        for target in self.targets:
            self.open_target(target, follow=self.follow)
        self._update_empty_state()
        self.grid.focus()
        self.set_interval(0.5, self._live_tick)
        if self.session_name is not None:
            stem = (
                Path(self.targets[0]).stem if self.targets and self.targets[0] != "-" else "sweet"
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
        if self.server is not None:
            await self.server.stop()

    def _update_empty_state(self) -> None:
        has_data = bool(self.views)
        self.grid.display = has_data
        self.query_one("#empty").display = not has_data
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide (and disable) commands that need data until a sheet is open."""
        if self.view is None and action in _COMMAND_ACTIONS:
            return action in self.NO_DATA_ACTIONS
        return True

    # -- side panels ----------------------------------------------------------------

    def on_resize(self, event: Resize) -> None:
        self._layout_panels(event.size.width)

    def _layout_panels(self, width: int | None = None) -> None:
        """Size the open side panels for a window `width` columns wide.

        Beside the grid, panels share what's left after `GRID_MIN_WIDTH` columns, each
        between its smallest and preferred width. If two don't fit, only the one opened
        last stays open; if one doesn't, it covers the grid as a drawer.
        """
        width = width or self.size.width
        panels = [p for p in (self.steps_panel, self.inspector) if not p.has_class("hidden")]
        room = width - self.GRID_MIN_WIDTH
        if len(panels) > 1 and room < sum(p.MIN_WIDTH for p in panels):
            keep = self._last_panel if self._last_panel in panels else panels[-1]
            for panel in panels:
                if panel is not keep:
                    self._close_panel(panel)
            panels = [keep]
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

    def _toggle_panel(self, panel: Widget) -> bool:
        """Open or close a side panel; True if it's now open."""
        opening = panel.has_class("hidden")
        if opening:
            panel.remove_class("hidden")
            self._last_panel = panel
        else:
            self._close_panel(panel)
        self._layout_panels()
        return opening

    def _close_panel(self, panel: Widget) -> None:
        panel.add_class("hidden")
        if self.focused is not None and panel in self.focused.ancestors_with_self:
            self.grid.focus()

    def _close_drawer(self) -> bool:
        """Close a side panel that covers the grid; True if there was one."""
        for panel in (self.steps_panel, self.inspector):
            if panel.has_class("-drawer") and not panel.has_class("hidden"):
                self._close_panel(panel)
                return True
        return False

    # -- sheets -------------------------------------------------------------------

    def open_target(self, target: str, follow: bool = False) -> bool:
        """Open `target` as a new sheet and show it. Returns False on failure.

        With `follow` (or a ws:// URL), the sheet is live and keeps updating.
        """
        if follow or is_stream_target(target):
            try:
                name = self.session.start_stream(
                    target, stdin=self.stdin_fd if target == "-" else None
                )
            except Exception as e:
                self.notify(f"Couldn't follow {target}: {e}", severity="error", timeout=8)
                return False
            self._following[name] = True
            self._add_sheet_view(name)
            return True
        stdin = io.BytesIO(self.stdin_data) if target == "-" and self.stdin_data else None
        try:
            self.workspace.read(target, lazy=self.lazy, stdin=stdin)
        except Exception as e:
            self.notify(f"Couldn't open {target}: {e}", severity="error", timeout=8)
            return False
        self._add_sheet_view(self.workspace.current_sheet_name)
        return True

    def _add_sheet_view(self, name: str) -> None:
        self.views[name] = TableView(self.workspace, name)
        tabs = self.query_one("#sheets", Tabs)
        tab_id = f"sheet-{len(self.views)}"
        self._tab_sheets[tab_id] = name
        tabs.add_tab(Tab(name, id=tab_id))
        tabs.set_class(len(self.views) < 2, "hidden")
        self.show_sheet(name)
        self._update_empty_state()

    def show_sheet(self, name: str) -> None:
        """Show sheet `name` and select its tab."""
        self._activate_sheet(name)
        # A just-added tab isn't mounted yet, so select it after the next refresh
        self.call_after_refresh(self._sync_tab, name)

    def _activate_sheet(self, name: str) -> None:
        self.sheet = name
        self.workspace._workbook.set_current_sheet(name)
        self.grid.set_view(self.views[name])
        self._data_changed(reset_cursor=False)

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

    @work(thread=True, exclusive=True, group="count", exit_on_error=False)
    def _count_rows(self, view: TableView) -> None:
        view.row_count()
        self.call_from_thread(self._after_background, view)

    @work(thread=True, exclusive=True, group="stats", exit_on_error=False)
    def _compute_stats(self, view: TableView) -> None:
        view.stats()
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
        view = self.view
        if view is None:
            return
        source = self.workspace._sources.get(view.sheet, {})
        where = source.get("path") or source.get("uri") or view.sheet
        rows = view.known_row_count
        shape = f"{rows:,}" if rows is not None else "counting…"
        mode = "lazy" if view.is_lazy else "in memory"
        steps = len(self.workspace._workbook.sheets[view.sheet].transform_steps)
        step_text = f" · {steps} step{'s' if steps != 1 else ''}" if steps else ""
        topbar = self.query_one("#topbar", Static)
        if self._pending is not None and view.diff is not None:
            topbar.update(
                f"[b reverse] PREVIEW [/] [b]{self._pending[2]}[/b]  {view.diff.summary()}"
                "   [b]a[/b] accept · [b]r[/b] reject"
            )
            return
        if view.at_step is not None:
            total = len(self.workspace.steps(view.sheet))
            topbar.update(
                f"[b reverse] AS OF STEP {view.at_step}/{total} [/] [b]{view.sheet}[/b]  "
                f"{shape} rows · read-only   [b]Esc[/b] back to live data"
            )
            return
        table = self.workspace.live_table(view.sheet)
        if table is not None:
            if view.sheet in self._frozen:
                behind = table.total - self._frozen[view.sheet]
                live = f"[b reverse] FROZEN [/] {behind:,} new rows · [b]space[/b] to catch up"
            else:
                state = "[b $success]● LIVE[/]" if table.running else "[b]■ ENDED[/]"
                live = f"{state} {table.rate:,.0f} rows/s"
            error = f"  [b $error]{table.error}[/]" if table.error else ""
            topbar.update(
                f"{live}  [b]{view.sheet}[/b]  {shape} rows × {len(self.grid.columns)} cols"
                f"  [dim]{table.total:,} ingested{step_text}   {_short_path(where)}[/dim]{error}"
            )
            return
        topbar.update(
            f"[b]{view.sheet}[/b]  {shape} rows × {len(self.grid.columns)} cols"
            f"  [dim]{mode}{step_text}   {_short_path(where)}[/dim]"
        )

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
        self._update_status()
        self._update_inspector()
        self._share_selection()

    def on_data_view_rows_loaded(self, event: DataView.RowsLoaded) -> None:
        self._update_status()

    def on_data_view_cell_activated(self, event: DataView.CellActivated) -> None:
        self.action_edit_cell()

    # -- applying changes -------------------------------------------------------------

    def _require_live(self) -> bool:
        """True if the live data is shown; otherwise explain how to get back to it."""
        view = self.view
        if view is None:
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
        """Run a registered command by id (see `commands.COMMANDS`)."""
        self.call_later(self.run_action, COMMANDS_BY_ID[command_id].action)

    def goto_column(self, column: str) -> None:
        if column in self.grid.columns:
            self.grid.move_cursor(column=column)
            self.grid.focus()

    # -- actions ------------------------------------------------------------------

    def action_sort(self, descending: bool) -> None:
        column = self.grid.current_column
        if column is None or not self._require_live():
            return
        self.view.toggle_sort(column, descending)
        self.grid.reload()
        self.grid.move_cursor(row=0)

    def action_clear_sort(self) -> None:
        if self.view is not None and self.view.sort:
            self.view.set_sort([])
            self.grid.reload()

    def action_filter_value(self, exclude: bool) -> None:
        column = self.grid.current_column
        row = self.grid.current_row()
        if self.view is None or column is None or row is None:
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

    def on_inspector_filter_requested(self, event: Inspector.FilterRequested) -> None:
        self._filter_on(event.column, event.value)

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
        column = self.grid.current_column
        row = self.grid.current_row()
        if column is None or row is None or not self._require_live():
            return
        row_id = int(row[ROW_ID])
        dtype = self.view.schema[column]
        current = row.get(column)

        def done(text: str | None) -> None:
            if text is None:
                return
            if text == "∅" or (text == "" and dtype != pl.String):
                self._edit_cell(row_id, column, None, dtype)
                return
            try:
                value = typed_value(text, dtype)
            except StepError:
                self._edit_with_new_type(row_id, column, text, dtype)
                return
            if dtype == pl.String and _type_for(text) != "String" and self._all_null(column):
                # The first value in an empty text column (a new one, say) sets its type
                self._edit_with_new_type(row_id, column, text, dtype, ask=False)
                return
            self._edit_cell(row_id, column, value, dtype)

        shown = "" if current is None else str(current)
        self.push_screen(
            PromptScreen(
                f"Edit [b]{column}[/b] (row {self.grid.cursor_row + 1:,}) · ∅ for null", shown
            ),
            done,
        )

    def _edit_cell(self, row_id: int, column: str, value: Any, dtype: pl.DataType) -> bool:
        return self.apply_step(
            Step(
                "edit_cell", {"row": row_id, "column": column, "value": value, "dtype": str(dtype)}
            )
        )

    def _edit_with_new_type(
        self, row_id: int, column: str, text: str, dtype: pl.DataType, *, ask: bool = True
    ) -> None:
        """Change `column` to a type `text` fits (asking first, with `ask`), then edit."""
        new = _type_for(text)
        new_dtype = getattr(pl, new)

        def convert(ok: bool | None) -> None:
            if not ok or not self.apply_step(Step("cast", {"columns": {column: new}})):
                return
            if not self._edit_cell(row_id, column, typed_value(text, new_dtype), new_dtype):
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
        r0, r1, _, _ = self.grid.selection
        count = min(r1 + 1, self.grid.total_rows) - r0
        if count <= 0:
            return
        if count > self.MAX_DELETE:
            self.notify(
                f"That's {count:,} rows; to delete more than {self.MAX_DELETE:,}, "
                "filter them out (! or n)",
                severity="warning",
                timeout=8,
            )
            return
        rows = self.view.fetch(r0, count)[ROW_ID].to_list()
        if self.apply_step(Step("delete_rows", {"rows": sorted(int(r) for r in rows)})):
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
        suggestion = None
        if len(columns) == 1 and sample is not None and schema[columns[0]] == pl.String:
            suggestion = suggest_type(sample[columns[0]])
        self.push_screen(
            CastForm(
                columns, [schema[c] for c in columns], self._form_preview, suggestion=suggestion
            ),
            self._preview_from_form,
        )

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
            getattr(self.workspace, which)()
        except ValueError as e:
            self.notify(str(e), severity="warning")
            return
        sheet = self.workspace.history()[-1].sheet if which == "redo" else None
        for view in self.views.values():
            view.invalidate()
        if sheet and sheet in self.views and sheet != self.sheet:
            self.show_sheet(sheet)
        else:
            self._data_changed()

    def action_open_file(self) -> None:
        from ..file_browser import FileBrowserModal

        self.push_screen(FileBrowserModal(), lambda path: path and self.open_target(path))

    def action_save_data(self) -> None:
        view = self.view
        if not self._require_live():
            return
        source = self.workspace._sources.get(view.sheet, {}).get("path", "")
        suffix = Path(source).suffix if source and "*" not in source else ".parquet"
        default = f"{view.sheet}_sweet{suffix or '.parquet'}"
        self.push_screen(PromptScreen("Save data as", default), self._save_data_to)

    def _save_data_to(self, path: str | None) -> None:
        if not path or self.view is None:
            return
        view = self.view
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
        try:
            write_file(self.workspace.df, path)
        except Exception as e:
            self.notify(f"Couldn't save {path}: {e}", severity="error", timeout=8)
            return
        self.notify(f"Saved {path}")

    def action_save_pipeline(self) -> None:
        view = self.view
        if view is None:
            return
        source = self.workspace._sources.get(view.sheet, {}).get("path")
        stem = Path(source).with_suffix("") if source and "*" not in source else Path(view.sheet)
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
        manual = sum(1 for s in pipeline.steps if s.kind == "manual")
        note = f" ({manual} manual edit(s) can't be replayed)" if manual else ""
        self.notify(f"Saved {len(pipeline.steps)} step(s) to {path}{note}")

    # -- steps, previews, and time travel ----------------------------------------------

    def _update_steps_panel(self) -> None:
        panel = self.steps_panel
        view = self.view
        if panel.has_class("hidden") or view is None:
            return
        source = self.workspace._sources.get(view.sheet, {})
        where = _short_path(source.get("path") or source.get("uri") or view.sheet, 34)
        proposals = [
            (p.id, p.step, p.author) for p in self.workspace.proposals if p.sheet == view.sheet
        ]
        panel.show(where, self.workspace.steps(view.sheet), proposals, at_step=view.at_step)

    def action_toggle_steps(self) -> None:
        panel = self.steps_panel
        if self._toggle_panel(panel):
            self._update_steps_panel()
            panel.option_list.focus()
        else:
            self.grid.focus()

    def on_steps_panel_selected(self, event: StepsPanel.Selected) -> None:
        view = self.view
        if view is None or self._pending is not None:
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
        if event.kind == "branch":
            self._branch(int(event.target))
            return
        if self._pending is not None:
            self.notify("Accept (a) or reject (r) the preview first", severity="warning")
            return
        if event.kind == "edit":
            self._edit_step(str(event.target))
            return
        ws, step_id = self.workspace, str(event.target)
        try:
            if event.kind == "toggle":
                ws.toggle_step(step_id, sheet_name=view.sheet)
            elif event.kind == "remove":
                ws.remove_step(step_id, sheet_name=view.sheet)
            elif event.kind == "move":
                index = [s.id for s in ws.steps(view.sheet)].index(step_id)
                ws.move_step(step_id, index + int(event.value), sheet_name=view.sheet)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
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
        proposal = next((p for p in self.workspace.proposals if p.id == proposal_id), None)
        if proposal is None or self.view is None:
            return
        try:
            diff = self.workspace.preview_step(proposal.step, sheet_name=proposal.sheet)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        title = f"{proposal.step.label} ({proposal.author})"
        self._start_preview(("proposal", proposal_id, title), diff)

    def _start_preview(self, pending: tuple[str, Any, str], diff) -> None:
        view = self.view
        self._pending = pending
        self._preview_sort = list(view.sort)
        view.set_mode(diff=diff)
        self._data_changed(reset_cursor=True)

    def _end_preview(self) -> None:
        self._pending = None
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
        if self._pending is None:
            return
        kind, payload, _ = self._pending
        sheet = self.view.sheet
        try:
            if kind == "add":
                self.workspace.apply_step(payload)
            elif kind == "replace":
                step_id, step = payload
                self.workspace.replace_step(step_id, step, sheet_name=sheet)
            elif kind == "proposal":
                self.workspace.accept(payload)
        except (StepError, ValueError) as e:
            self.notify(str(e), severity="error", timeout=8)
            return
        self._end_preview()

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
        if self._pending is None:
            return
        if self._pending[0] == "proposal":
            self.workspace.reject(self._pending[1])
        self._end_preview()

    def action_escape(self) -> None:
        """Close a drawer, or else leave a preview (rejecting it) or time travel.

        Either way, the grid gets focus.
        """
        if self._close_drawer():
            pass  # One thing per press: the next Esc leaves the preview or time travel
        elif self._pending is not None:
            self.action_reject()
        elif self.view is not None and self.view.at_step is not None:
            self.view.set_mode()
            self._data_changed()
        self.grid.focus()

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
            self._add_sheet_view(name)
            self.notify(f"Branched '{name}' after step {index}")

        self.push_screen(
            PromptScreen(f"Name for a branch after step {index}", f"{view.sheet}_branch"), done
        )

    # -- live data ---------------------------------------------------------------------

    def _live_tick(self) -> None:
        """Bring live sheets up to date (every 0.5 s); stats refresh every 2 s."""
        if not self.workspace._live:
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
            if not self.workspace.refresh_live(name):
                continue
            view.invalidate(stats=refresh_stats, count=True)
            if view is self.view:
                rows = view.row_count()  # Before reload, so the scroll area fits the new rows
                self.grid.reload()
                if self._following.get(name, False):
                    self.grid.move_cursor(row=rows - 1)
                if refresh_stats:
                    self._compute_stats(view)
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
            self._frozen[view.sheet] = table.total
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
        if view is None or view.read_only:
            return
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
        if view is None or view.read_only:
            return ""
        masked = self.session.masked_columns(view.sheet)
        if column in masked:
            return "🔒"
        if column in self.session.pii(view.sheet):
            return "PII?"
        return ""

    def _on_session_event(self, event: str, data: dict[str, Any]) -> None:
        """React to changes made through the session (mostly by agents)."""
        if not self.is_running:
            return
        author = str(data.get("author", ""))
        by_agent = author.startswith("agent")
        if event in ("step", "amend", "transform", "undo", "redo") and by_agent:
            for view in self.views.values():
                view.invalidate()
            self._data_changed()
        elif event == "propose":
            label = data.get("step", {}).get("kind", "a step")
            self.notify(f"{author} proposed a {label} step · press t to review", timeout=6)
            self._update_steps_panel()
        elif event in ("accept", "reject"):
            self._update_steps_panel()
        elif event == "highlight":
            highlight = data.get("highlight")
            if highlight and self.view is not None and highlight["sheet"] == self.view.sheet:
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
            severity = "error" if alert.get("severity") == "error" else "warning"
            self.notify(
                f"⚠ {alert.get('sheet')}: {alert.get('message')}", severity=severity, timeout=8
            )
            expiry = time.monotonic() + 3.0
            for seq in alert.get("seqs", [])[:500]:
                self._flash[seq] = expiry
            self.grid.refresh()
        if event in ("agent", "narrate", "demo", "control", "policy", "propose"):
            self._update_agent_strip()
        if event == "narrate" and data.get("text"):
            self._update_status()

    def _update_agent_strip(self) -> None:
        strip = self.query_one("#agent-strip", Static)
        session = self.session
        if not session.agents and session.demo is None and not session.narration:
            strip.add_class("hidden")
            return
        strip.remove_class("hidden")
        parts = []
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
        if session.policy.active:
            parts.append(
                f"🔒 {len(session.policy.masks) + (1 if session.policy.mask_pii else 0)} mask rule(s)"
            )
        parts.append("[dim]ctrl+x stop agents · M mode[/dim]")
        strip.update("  ·  ".join(parts))

    def on_key(self, event) -> None:
        """During demos: space advances, +/- change speed, other keys take control.

        (Space, + and = are also commands; during a demo they're the demo's.)
        """
        session = self.session
        if session.demo is None:
            return
        if event.key == "space" and session.demo["mode"] == "step" and session.control != "human":
            session.advance()
            event.prevent_default()
            event.stop()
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

    def screen_state(self) -> dict[str, Any]:
        """What's on screen, as data (the agent-facing Screen IR)."""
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
                "mode": "preview"
                if self._pending is not None
                else (
                    "history" if self.view is not None and self.view.at_step is not None else "live"
                ),
                "preview": self.view.diff.to_dict()
                if self.view is not None and self.view.diff
                else None,
                "steps": [s.label for s in self.workspace.pipeline(self.sheet).steps]
                if self.sheet
                else [],
            }
        )
        return state


def _type_for(text: str) -> str:
    """The type a value typed into a cell suggests: a number, true or false, a date or a
    time, or else text."""
    kind = suggest_type(pl.Series([text.strip()]))
    if kind is None or (kind == "Boolean" and text.strip().lower() not in ("true", "false")):
        return "String"
    return kind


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


def run_viewer(
    targets: list[str],
    *,
    stdin_data: bytes | None = None,
    lazy: bool | None = None,
    session: str | None = "",
    mask_pii: bool = False,
    follow: bool = False,
    stdin_fd: int | None = None,
) -> None:
    ViewerApp(
        targets,
        stdin_data=stdin_data,
        lazy=lazy,
        session=session,
        mask_pii=mask_pii,
        follow=follow,
        stdin_fd=stdin_fd,
    ).run()


__all__ = ["ViewerApp", "run_viewer"]
