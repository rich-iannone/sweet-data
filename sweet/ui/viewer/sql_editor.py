"""The SQL editor (`Q`): a DuckDB query over all the open sheets, each a table named after
its sheet, completed as it's typed.

Tab completes the word before the cursor (the sheets after FROM or JOIN, a sheet's columns
after its name and a dot, and otherwise the columns of the sheets the query names, then
the sheets, then SQL's keywords and functions), and Tab again cycles through the choices,
which show under the query. A line under them says what running it makes: a `sql` step of
the sheet the editor was opened on, if the query reads only that, or else a new sheet.
Ctrl+S runs it, and a query that fails says why in the editor (see `sweet.core.queries`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from rich.markup import escape
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TextArea

from ...core.queries import complete
from ...core.steps import StepError, sql_name

#: The choices shown under the query (more are cycled through with Tab)
SHOWN = 12


@dataclass
class _Cycle:
    """A completion Tab is cycling through: the choices for the word from `start`, the one
    in the text now, and the text and cursor it left (so a Tab after an edit starts over)."""

    start: int
    choices: list[str]
    index: int
    text: str
    cursor: int


def sheets_listed(names: list[str]) -> str:
    """Sheets, as a list in words: "orders", "orders and customers", "a, b, and c"."""
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


class SqlEditor(ModalScreen[str | None]):
    """Write a DuckDB query over the sheets. Ctrl+S (or the button) runs it with `run`, which
    returns what it made, as the toast says it, or raises (and the editor says why)."""

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancel"),
        Binding("ctrl+s", "run", "Run", priority=True),
        Binding("tab", "complete", "Complete", priority=True, show=False),
    ]

    #: In short windows the dialog fills the height and the query box takes what's left
    VERTICAL_BREAKPOINTS = [(0, "-short"), (22, "-tall")]

    DEFAULT_CSS = """
    SqlEditor { align: center middle; }
    SqlEditor > Vertical {
        width: 90; max-width: 100%; height: auto; max-height: 100%;
        border: thick $accent; border-title-color: $accent; border-title-style: bold;
        background: $surface; padding: 0 1;
    }
    SqlEditor.-short > Vertical { height: 100%; }
    SqlEditor .hint { color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis; }
    SqlEditor #sql-code { height: 8; margin-top: 1; }
    SqlEditor.-short #sql-code { height: 1fr; min-height: 3; margin-top: 0; }
    SqlEditor #sql-makes { margin-top: 1; }
    SqlEditor #sql-error { color: $error; height: auto; }
    SqlEditor #sql-buttons { height: auto; align-horizontal: right; }
    SqlEditor Button { margin-left: 2; min-width: 10; }
    SqlEditor #sql-cancel { background: $panel-lighten-1; }
    """

    def __init__(
        self,
        sheet: str,
        tables: Mapping[str, list[str]],
        describe: Callable[[str], str],
        run: Callable[[str], str],
        *,
        text: str | None = None,
    ) -> None:
        """`tables` are the sheets and their columns; `describe` says what a query makes,
        and `run` runs one. `text` is the query to start from (default: all of `sheet`)."""
        super().__init__()
        self._sheet = sheet
        self._tables = dict(tables)
        self._describe = describe
        self._run = run
        self._text = text if text is not None else f"select * from {sql_name(sheet)}"
        self._cycle: _Cycle | None = None

    def compose(self) -> ComposeResult:
        dialog = Vertical()
        dialog.border_title = "SQL over the sheets (DuckDB)"
        with dialog:
            yield Static(self._sheets_hint(), id="sql-sheets", classes="hint")
            yield TextArea(self._text, id="sql-code", language=None, soft_wrap=True)
            yield Static("", id="sql-choices", classes="hint")
            yield Static("", id="sql-makes", classes="hint")
            yield Static("", id="sql-error")
            with Horizontal(id="sql-buttons"):
                yield Button("Cancel", id="sql-cancel", compact=True)
                yield Button("Run (ctrl+s)", variant="primary", id="sql-run", compact=True)

    def _sheets_hint(self) -> str:
        shown = ", ".join(sql_name(name) for name in list(self._tables)[:20])
        more = " …" if len(self._tables) > 20 else ""
        return escape(f"The sheets are tables: {shown}{more}")

    @property
    def code(self) -> TextArea:
        return self.query_one("#sql-code", TextArea)

    def on_mount(self) -> None:
        self.query_one("#sql-error").display = False
        area = self.code
        area.focus()
        area.move_cursor(area.document.end)
        self._refresh()

    def _cursor(self) -> int:
        area = self.code
        return area.document.get_index_from_location(area.cursor_location)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.query_one("#sql-error").display = False  # (Errors are about the last run)
        self._refresh()

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        self._refresh_choices()

    def _refresh(self) -> None:
        self._refresh_choices()
        text = self.code.text
        makes = self._describe(text) if text.strip() else "Write a query: Tab completes"
        self.query_one("#sql-makes", Static).update(escape(makes))

    def _refresh_choices(self) -> None:
        line = self.query_one("#sql-choices", Static)
        cycle = self._cycle if self._cycling() else None
        if cycle is not None:
            choices, current = cycle.choices, cycle.index
        else:
            self._cycle = None
            text, cursor = self.code.text, self._cursor()
            choices, current = complete(text, cursor, self._tables, sheet=self._sheet).choices, -1
        if not choices:
            line.update("Tab completes the sheets, their columns, and SQL's keywords")
            return
        # (The one Tab put in is shown; the rest follow it, as many as fit)
        first = max(0, current - SHOWN + 1)
        shown = [
            f"[b reverse]{escape(c)}[/]" if i == current else escape(c)
            for i, c in enumerate(choices[first : first + SHOWN], first)
        ]
        more = " …" if len(choices) > first + SHOWN else ""
        line.update("Tab: " + "  ".join(shown) + more)

    def _cycling(self) -> bool:
        cycle = self._cycle
        return cycle is not None and (cycle.text, cycle.cursor) == (self.code.text, self._cursor())

    def action_complete(self) -> None:
        """Tab: complete the word before the cursor with the first choice (or the next, if it
        is the first already), and Tab again with each of the others in turn."""
        area = self.code
        if self.focused is not area:
            self.focus_next()
            return
        if self._cycling():
            cycle = self._cycle
            index = (cycle.index + 1) % len(cycle.choices)
            start, end, choices = cycle.start, cycle.cursor, cycle.choices
        else:
            found = complete(area.text, self._cursor(), self._tables, sheet=self._sheet)
            if not found.choices:
                return
            start, end, choices = found.start, found.end, found.choices
            typed = area.text[start:end]
            index = 1 if choices[0] == typed and len(choices) > 1 else 0
        document = area.document
        result = area.replace(
            choices[index],
            document.get_location_from_index(start),
            document.get_location_from_index(end),
            maintain_selection_offset=False,
        )
        area.move_cursor(result.end_location)
        self._cycle = _Cycle(start, choices, index, area.text, self._cursor())
        self._refresh_choices()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "sql-cancel":
            self.dismiss(None)
        else:
            self.action_run()

    def action_run(self) -> None:
        sql = self.code.text
        error = self.query_one("#sql-error", Static)
        if not sql.strip():
            error.update("Write a query first")
            error.display = True
            return
        try:
            made = self._run(sql)
        except (StepError, ValueError) as e:
            error.update(escape(str(e)))
            error.display = True
            return
        self.dismiss(made)
