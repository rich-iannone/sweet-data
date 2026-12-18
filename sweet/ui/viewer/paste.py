"""The paste dialog: a pasted table goes into the cells at the cursor, after the last row,
or into a new sheet.

The dialog shows the table as Sweet reads it (with a choice of whether its first row
names the columns) and where each choice puts it. The app does the pasting, through a
callback, so a value that doesn't fit a column shows its error in the dialog.
"""

from __future__ import annotations

from collections.abc import Callable

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import Checkbox, Label, OptionList, Static
from textual.widgets.option_list import Option

from ...core.clipboard import PastedTable, column_names
from ...core.steps import StepError
from .forms import StepForm

#: Rows and columns of a pasted table the dialog shows
PREVIEW_ROWS = 6
PREVIEW_COLUMNS = 8

#: The places to paste a table, as the dialog names them
PLACES = {"cells": "At the cursor", "rows": "After the last row", "sheet": "As a new sheet"}


def matched_columns(names: list[str], columns: list[str]) -> dict[int, str]:
    """The pasted columns (by index) named like a column of the sheet, in any case."""
    lookup: dict[str, str] = {}
    for column in columns:
        lookup.setdefault(column.strip().lower(), column)
    found: dict[int, str] = {}
    for j, name in enumerate(names):
        column = lookup.get(name.strip().lower())
        if column is not None and column not in found.values():
            found[j] = column
    return found


def row_columns(table: PastedTable, header: bool, columns: list[str]) -> dict[int, str]:
    """Where a table's columns go as new rows: by name (if its first row names any of
    the sheet's columns), else in order.

    Raises:
        StepError: If, in order, the table has more columns than the sheet.
    """
    if header:
        found = matched_columns(table.rows[0], columns)
        if found:
            return found
    if table.num_cols > len(columns):
        raise StepError(
            f"{table.num_cols} columns, the sheet has {len(columns)}, and no names match"
        )
    return dict(enumerate(columns[: table.num_cols]))


def cell_columns(table: PastedTable, columns: list[str], start: int) -> list[str]:
    """The columns a table pasted at column `start` (an index into `columns`) fills.

    Raises:
        StepError: If it's wider than the columns from `start` on.
    """
    targets = columns[start : start + table.num_cols]
    if len(targets) < table.num_cols:
        raise StepError(
            f"{table.num_cols} columns, but only {len(targets)} from {columns[start]} on"
        )
    return targets


def _span(first: str, last: str) -> str:
    return first if first == last else f"{first} to {last}"


class PasteScreen(StepForm):
    """Where to paste a table: into the cells at the cursor, as new rows, or as a sheet."""

    SUBMIT = "Paste"

    DEFAULT_CSS = """
    PasteScreen > Vertical { width: 96; }
    PasteScreen #paste-table { height: auto; margin: 1 0; }
    """

    def __init__(
        self,
        table: PastedTable,
        paste: Callable[[str, bool], None],
        *,
        columns: list[str] | None = None,
        start: tuple[int, int] = (0, 0),
        max_rows: int | None = None,
        why_not: str = "",
    ) -> None:
        """`columns` are the sheet's (None if the table can only be a new sheet, for
        `why_not`); `start` is the cursor's (row, column index); `paste(place, header)`
        pastes it, place being "cells", "rows", or "sheet"."""
        super().__init__("Paste a table", lambda step: None)
        self._table = table
        self._paste = paste
        self._columns = columns
        self._start = start
        self._max_rows = max_rows
        self._why_not = why_not

    @property
    def _header(self) -> bool:
        return self.query_one("#paste-header", Checkbox).value

    def fields(self) -> ComposeResult:
        yield Label("", id="paste-about", classes="hint")
        yield Static("", id="paste-table")
        yield Checkbox(
            "First row is column names", self._table.has_headers, id="paste-header", compact=True
        )
        yield Label("Paste it", classes="section")
        yield OptionList(
            Option("", id="cells"), Option("", id="rows"), Option("", id="sheet"), id="paste-place"
        )

    def on_mount(self) -> None:
        self._describe()
        places = self.query_one("#paste-place", OptionList)
        ids = ["cells", "rows", "sheet"]
        enabled = [i for i in ids if not places.get_option(i).disabled]
        default = self._default()
        places.highlighted = ids.index(default if default in enabled else enabled[0])

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        self._describe()

    def _default(self) -> str:
        """New rows if the column names mostly match the sheet's, a new sheet if none
        does, else the cells at the cursor."""
        if self._columns is None:
            return "sheet"
        if self._header:
            found = len(matched_columns(self._table.rows[0], self._columns))
            if not found:
                return "sheet"
            if found * 2 >= self._table.num_cols:
                return "rows"
        return "cells"

    def _describe(self) -> None:
        """Show the table, and where each choice puts it, as the header choice reads it."""
        table, header = self._table, self._header
        body = table.body(header)
        rows, cols = len(body), table.num_cols
        where = "a web page" if table.web_style else "the clipboard"
        about = f"{rows:,} row{'s' if rows != 1 else ''} × {cols} column{'s' if cols != 1 else ''}"
        self.query_one("#paste-about", Label).update(f"{about}, from {where}")
        self.query_one("#paste-table", Static).update(self._table_preview(body, header))

        places = self.query_one("#paste-place", OptionList)
        notes = {"sheet": f"{about}, each column with its own type"}
        problems: dict[str, str] = {}
        if self._columns is None:
            problems["cells"] = problems["rows"] = self._why_not
        elif self._max_rows is not None and rows > self._max_rows:
            problems["cells"] = problems["rows"] = f"more than {self._max_rows:,} rows"
        else:
            row, start = self._start
            try:
                targets = cell_columns(table, self._columns, start)
            except StepError as e:
                problems["cells"] = str(e)
            else:
                span = f"row {row + 1:,}" if rows == 1 else f"rows {row + 1:,}–{row + rows:,}"
                notes["cells"] = f"{span}, {_span(targets[0], targets[-1])}"
            try:
                found = row_columns(table, header, self._columns)
            except StepError as e:
                problems["rows"] = str(e)
            else:
                matched = header and bool(matched_columns(table.rows[0], self._columns))
                how = f"{len(found)} of {cols} columns by name" if matched else "column by column"
                notes["rows"] = f"{rows:,} row{'s' if rows != 1 else ''}, {how}"
        for place, title in PLACES.items():
            note = problems.get(place) or notes.get(place, "")
            style = "dim italic" if place in problems else "dim"
            # (A grid, so a note too long for the line wraps under itself)
            prompt = Table.grid(padding=(0, 2))
            prompt.add_column(min_width=max(map(len, PLACES.values())), style="bold")
            prompt.add_column()
            prompt.add_row(title, Text(note, style))
            places.replace_option_prompt(place, prompt)
            if place in problems:
                places.disable_option(place)
            else:
                places.enable_option(place)

    def _table_preview(self, body: list[list[str]], header: bool) -> Group:
        table = self._table
        names = column_names(table.rows[0], table.num_cols) if header else []
        shown = Table(
            box=box.SIMPLE_HEAD,
            show_header=header,
            show_edge=False,
            header_style="bold",
            pad_edge=False,
        )
        for j in range(min(table.num_cols, PREVIEW_COLUMNS)):
            shown.add_column(names[j] if names else "", no_wrap=True, max_width=18)
        more_columns = table.num_cols > PREVIEW_COLUMNS
        if more_columns:
            shown.add_column("…", no_wrap=True)
        for row in body[:PREVIEW_ROWS]:
            cells = [Text(c, overflow="ellipsis") for c in row[:PREVIEW_COLUMNS]]
            shown.add_row(*cells, *(["…"] if more_columns else []))
        more = len(body) - PREVIEW_ROWS
        if more > 0:
            return Group(shown, Text(f"and {more:,} more row{'s' if more != 1 else ''}", "dim"))
        return Group(shown)

    def action_submit(self) -> None:
        places = self.query_one("#paste-place", OptionList)
        index = places.highlighted
        option = places.get_option_at_index(index) if index is not None else None
        if option is None or option.disabled:
            self.show_error(StepError("Pick where to paste the table"))
            return
        try:
            self._paste(str(option.id), self._header)
        except (StepError, ValueError) as e:
            self.show_error(e)
            return
        self.dismiss(None)


__all__ = ["PasteScreen", "cell_columns", "matched_columns", "row_columns"]
