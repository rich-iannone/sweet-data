"""The viewer's command registry.

Every user-facing action is a named `Command`. Key bindings, the command
palette (Ctrl+P), and, in time, agents all go through this one list, so
anything a person can do from the keyboard can be discovered and invoked by
name.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider

from .markup import escape

if TYPE_CHECKING:
    from .app import ViewerApp


@dataclass(frozen=True)
class Command:
    """A named action.

    Attributes:
        id: Stable identifier, e.g. "view.sort_ascending".
        title: Palette title.
        action: Textual action string run on the app, e.g. "sort(False)".
        key: Key binding (Textual key names, comma-separated), if any.
        help: One-line description.
        footer: Show the key in the footer.
        key_display: How to show the key (defaults to Textual's rendering).
    """

    id: str
    title: str
    action: str
    key: str | None = None
    help: str = ""
    footer: bool = False
    key_display: str | None = None


COMMANDS: tuple[Command, ...] = (
    Command("edit.cell", "Edit cell", "edit_cell", "enter,e", "Edit the value under the cursor (or set the selected cells)", True, "⏎"),
    Command("edit.clear", "Clear cells", "clear_cells", "delete,backspace", "Set the cell under the cursor (or the selected cells) to null", key_display="del"),
    Command("edit.copy", "Copy cells", "copy_cells", "y", "Copy the cell under the cursor (or the selected cells, as tab-separated text)"),
    Command("edit.paste", "Paste", "paste", "ctrl+v", "Paste a value into the cell (or the selected cells), or a table from a spreadsheet or web page"),
    Command("find.open", "Find…", "find", "slash", "Find values in the sheet (or the selected columns)", True, "/"),
    Command("find.replace", "Find and replace…", "find(True)", None, "Replace values in the sheet (or the selected columns), with preview"),
    Command("view.sort_ascending", "Sort ascending", "sort(False)", "s", "Sort by this column, ascending (again to remove)", True),
    Command("view.sort_descending", "Sort descending", "sort(True)", "S", "Sort by this column, descending (again to remove)"),
    Command("view.clear_sort", "Clear sort", "clear_sort", "c", "Remove all sorting from the view"),
    Command("view.goto_row", "Go to row…", "goto_row", "ctrl+g", "Move the cursor to a row by its number (-1 is the last row)"),
    Command("filter.equal", "Filter to this value", "filter_value(False)", "f", "Keep rows equal to the value under the cursor (on a frequency or pivot sheet, in its sheet)", True),
    Command("filter.exclude", "Exclude this value", "filter_value(True)", "exclamation_mark", "Remove rows equal to the value under the cursor (on a frequency or pivot sheet, in its sheet)", key_display="!"),
    Command("history.undo", "Undo", "undo", "u", "Undo the last change", True),
    Command("history.redo", "Redo", "redo", "U", "Redo the last undone change"),
    Command("sheet.count", "Count values", "count_values", "number_sign", "A frequency sheet: the column's values (or the selected columns'), and how many rows have each", key_display="#"),
    Command("sheet.pivot", "Pivot…", "pivot", "W", "A pivot sheet: a row for each value of some columns, a column for each of another's"),
    Command("sheet.sql", "SQL…", "sql_editor", "Q", "Query the open sheets in DuckDB SQL: a step of this sheet, if the query reads only it, or else a new sheet"),
    Command("column.drop", "Drop column", "drop_column", "d", "Remove the column under the cursor (or the selected columns)"),
    Command("row.insert_below", "Insert row below", "insert_row(True)", "plus", "Add an empty row below the cursor", key_display="+"),
    Command("row.insert_above", "Insert row above", "insert_row(False)", "O", "Add an empty row above the cursor"),
    Command("row.delete", "Delete rows", "delete_rows", "x", "Delete the row under the cursor (or the selected rows)"),
    Command("row.dedupe", "Remove duplicate rows…", "dedupe", "D", "Keep one of each set of duplicate rows (with preview)"),
    Command("column.add", "Add column…", "add_column", "equals_sign", "Add a column: a name, or name = SQL expression", key_display="="),
    Command("column.rename", "Rename column…", "rename_column", "R", "Rename the column under the cursor (or double-click its header)"),
    Command("column.cast", "Change column type…", "cast_column", "C", "Change the type of the column (or the selected columns), with preview"),
    Command("column.fill", "Fill nulls…", "fill_column", "F", "Fill nulls with a value, or down or up (with preview)"),
    Command("column.move_left", "Move column left", "move_column(-1)", "less_than_sign", "Move the column (or the selected columns) left", key_display="<"),
    Command("column.move_right", "Move column right", "move_column(1)", "greater_than_sign", "Move the column (or the selected columns) right", key_display=">"),
    Command("column.move_first", "Move column to the start", "move_column_to('first')", None, "Make the column (or the selected columns) the first"),
    Command("column.move_last", "Move column to the end", "move_column_to('last')", None, "Make the column (or the selected columns) the last"),
    Command("panel.inspector", "Toggle column inspector", "toggle_inspector", "i", "Show statistics for the current column", True),
    Command("panel.overview", "Dataset overview", "overview", "o", "Summary of every column", True),
    Command("panel.steps", "Toggle steps panel", "toggle_steps", "t", "Show, edit, and time-travel through steps", True),
    Command("panel.table", "Toggle table panel", "toggle_table", None, "Show the table the table steps make, beside the grid (T, then T)"),
    Command("table.image", "Table as image or text", "table_image", None, "In a terminal that shows images, the table panel's table as a PNG of it, or in text (T, then i)"),
    Command("panel.rules", "Toggle rules panel", "toggle_rules", "V", "Show which of the sheet's data quality rules hold, and what a preview does to them"),
    Command("rules.image", "Rules as report or text", "rules_image", None, "In a terminal that shows images, the rules panel's rules as Pointblank's report of them, or in text"),
    Command("panel.plot", "Toggle plot panel", "toggle_plot", None, "Show the sheet's plot beside the grid (P, then P)"),
    Command("plot.image", "Plot as image or text", "plot_image", None, "In a terminal that shows images, the plot panel's plot as a PNG of it, or in braille (P, then i)"),
    Command("panel.plugin", "Plugin panel…", "plugin_panel", "I", "Show a panel a plugin adds beside the grid (sweet plugins list says what the installed ones add)"),
    Command("step.new", "New step…", "new_step", "n", "Write a filter, column, SQL, or Polars step (with preview)", True),
    Command("step.line", "Command line…", "command_line", "colon", "Write steps as lines, like filter revenue > 0 (Tab completes verbs and columns)", True, ":"),
    Command("table.column", "Table step…", "table_menu", "T", "A table step for the column (or the selected columns): a label, a format, a style, ..."),
    Command("table.design", "Design the table…", "table_designer", None, "The table designer: each part of the table (its header, labels, body, footer, ...), a form for it, and the table as it goes (T, then d)"),
    Command("plot.menu", "Plot…", "plot_menu", "P", "Plot the column (or the two selected columns): a histogram, a scatter plot, or a line chart"),
    Command("plot.histogram", "Histogram", "plot('histogram')", None, "A histogram of the column, in the plot panel (P, then h)"),
    Command("plot.bins", "Histogram in bins…", "plot('bins')", None, "A histogram of the column in as many bins as you say (P, then b)"),
    Command("plot.scatter", "Scatter plot…", "plot('scatter')", None, "A scatter plot of the two selected columns, or of the column against another (P, then s)"),
    Command("plot.line", "Line chart…", "plot('line')", None, "A line chart of the column over a date, a number, or the rows, or of the two selected columns (P, then l)"),
    Command("plot.remove", "Remove the plot", "remove_plot", None, "Take the sheet's plot away (P, then x)"),
    Command("preview.accept", "Accept preview", "accept", "a", "Apply the previewed change, or else the oldest proposal waiting"),
    Command("preview.reject", "Reject preview", "reject", "r", "Discard the previewed change, or else the oldest proposal waiting"),
    Command("preview.next_change", "Next change", "next_change", "N", "In a preview, jump to the next changed row"),
    Command("view.back", "Back to live data", "escape", "escape", "Leave a preview or an earlier step", key_display="esc"),
    Command("file.open", "Open file…", "open_file", "ctrl+o", "Open another file as a new sheet"),
    Command("file.database", "Open database…", "open_database", None, "Connect to a Postgres or MySQL server, or open a DuckDB or SQLite file"),
    Command("file.query", "Query database…", "query_database", None, "Run SQL in the sheet's database and open the rows as a new sheet"),
    Command("sheet.new", "New sheet", "new_sheet", "ctrl+n", "Start an empty sheet to type into"),
    Command("file.save", "Save data as…", "save_data", "w", "Write the current sheet to a file (or its table, as .html, .png, .docx, ...; or every sheet, with its steps, as .sweet)"),
    Command("file.pipeline", "Save pipeline as…", "save_pipeline", "p", "Save every step as a replayable .sweet.yaml file"),
    Command("file.rules", "Load rules…", "load_rules", None, "Check the sheet against data quality rules from a YAML file, as sweet validate does (V shows them)"),
    Command("sheet.next", "Next sheet", "sheet(1)", "right_square_bracket", "Switch to the next sheet", key_display="]"),
    Command("sheet.previous", "Previous sheet", "sheet(-1)", "left_square_bracket", "Switch to the previous sheet", key_display="["),
    Command("agent.mode", "Cycle agent mode", "agent_mode", "M", "Agents: read-only → propose → auto"),
    Command("agent.stop", "Stop agents", "stop_agents", "ctrl+x", "Switch agents to read-only and end any demo"),
    Command("demo.resume", "Resume agent", "resume_agent", "ctrl+r", "Hand control back to the agent after taking over"),
    Command("policy.mask_column", "Mask column from agents", "mask_column", "m", "Hide this column's values from agents (again to unmask)"),
    Command("policy.mask_pii", "Mask detected PII from agents", "mask_pii", None, "Hide every column that looks like personal data"),
    Command("view.clear_highlights", "Clear highlights", "clear_highlights", "H", "Remove agents' highlights"),
    Command("view.html", "Open in the browser", "html_view", "B", "The HTML view: the sheet, its steps, and its table in a browser that follows the viewer (a click there moves the cursor; a double-click edits a cell)"),
    Command("live.freeze", "Freeze / follow", "toggle_freeze", "space", "Live sheets: freeze the view, or catch up and follow"),
    Command("alert.add", "Add an alert…", "add_alert", "A", "Alert when a new row breaks a SQL condition"),
    Command("control.ask", "Ask for control", "control", "circumflex_accent", "With others viewing the session (sweet attach): ask for control, or hand it to the one asking", True, "^"),
    Command("help.keys", "Keys", "keys", "question_mark", "Every key that does something here, and what: press one to do it (T, P, and I then list the keys after them)", key_display="?"),
    Command("app.quit", "Quit", "quit", "q", "Exit Sweet", True),
)  # fmt: skip

COMMANDS_BY_ID = {c.id: c for c in COMMANDS}


def bindings() -> list[Binding]:
    """App key bindings derived from the registry."""
    return [
        Binding(c.key, c.action, c.title, show=c.footer, key_display=c.key_display)
        for c in COMMANDS
        if c.key
    ]


class SweetCommands(Provider):
    """Command palette provider: registry commands plus "go to column"."""

    @property
    def _app(self) -> ViewerApp:
        return self.app  # type: ignore[return-value]

    def _entries(self) -> list[tuple[str, str, object]]:
        entries = [
            # (Escaped: the palette reads help as markup, and "[/]" would close a tag)
            (c.title, escape(f"{c.help}  [{c.key_display or c.key or 'no key'}]"), c.action)
            for c in COMMANDS
            if c.action != "control" or self._app.session.viewers  # (^: with others viewing)
        ]
        from ...core.panels import PANELS

        for name in PANELS.names():
            panel = PANELS.get(name)
            about = panel.description or "A panel a plugin adds"
            entries.append((f"Plugin panel: {panel.title}", escape(f"{about}  [I]"), ("panel", name)))
        grid = getattr(self._app, "grid", None)
        for column in grid.columns if grid is not None else []:
            entries.append(
                (f"Go to column: {column}", "Move the cursor to this column", ("column", column))
            )
        return entries

    def _runner(self, target: object):
        if isinstance(target, tuple) and target[0] == "panel":
            return partial(self._app.show_plugin_panel, target[1])
        if isinstance(target, tuple):
            return partial(self._app.goto_column, target[1])
        return partial(self._app.run_action, target)

    async def discover(self) -> Hits:
        for title, help_text, target in self._entries():
            if not title.startswith("Go to column"):
                yield DiscoveryHit(title, self._runner(target), help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for title, help_text, target in self._entries():
            score = matcher.match(title)
            if score > 0:
                yield Hit(score, matcher.highlight(title), self._runner(target), help=help_text)
