"""The find bar: find values in a sheet, and replace them (with a preview).

The bar only collects the search and reports what's asked of it (`Changed`, `Next`,
`Replace`, `Closed`); the app runs the search over the view and moves the cursor.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import DescendantFocus
from textual.message import Message
from textual.widgets import Checkbox, Input, Label, Static

from ...core.display import NULL_TEXT, is_null_text

FIND_HINT = "⏎ or ↓ next · ↑ previous · Esc close"
REPLACE_HINT = "⏎ preview · Esc close"
#: (For a whole cell, whose value a blank replacement takes away)
CELL_HINT = "⏎ preview · blank for null · Esc close"


class FindBar(Vertical):
    """Find text, a whole cell's value, or a regular expression; and replace it."""

    #: (Unscoped, so a rule can start from the screen's breakpoint class)
    SCOPED_CSS = False
    DEFAULT_CSS = """
    FindBar { height: auto; background: $panel; padding: 0 1; }
    FindBar.hidden { display: none; }
    FindBar > Horizontal { height: 1; }
    FindBar Label { width: 8; color: $text-muted; }
    FindBar Input { width: 1fr; max-width: 44; background: $boost; }
    FindBar #find-count {
        width: 16; margin: 0 1; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis;
    }
    FindBar #find-count.-none { color: $error; }
    FindBar #find-options { width: auto; height: 1; }
    FindBar Checkbox { margin-right: 1; background: $panel; }
    FindBar #find-note {
        width: 1fr; margin-left: 1; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis;
    }
    FindBar #find-note.-error { color: $error; }
    /* In a narrow window, the options go on a line of their own under the search */
    Screen.-narrow FindBar #find-row {
        layout: grid; grid-size: 3; grid-columns: 8 30 18; height: 2;
    }
    Screen.-narrow FindBar #find-options { column-span: 3; padding-left: 8; }
    /* (And both fields are 30 wide, so the keys beside them fit at 80 columns) */
    Screen.-narrow FindBar #find-replace { width: 30; }
    """

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("down", "next(False)", "Next match", show=False),
        Binding("up", "next(True)", "Previous match", show=False),
    ]

    class Changed(Message):
        """The search (its text or options) changed."""

    class Next(Message):
        """Go to the next match (or the one before, `backwards`)."""

        def __init__(self, backwards: bool = False) -> None:
            super().__init__()
            self.backwards = backwards

    class Replace(Message):
        """Replace every match with `replacement` (None for null: a whole cell's, replaced
        by a blank; a blank in a text or regex replace removes what it matched)."""

        def __init__(self, replacement: str | None) -> None:
            super().__init__()
            self.replacement = replacement

    class Closed(Message):
        """The bar was closed (Esc)."""

    def compose(self) -> ComposeResult:
        with Horizontal(id="find-row"):
            yield Label("Find")
            yield Input(id="find-query", compact=True)
            yield Static("", id="find-count")
            with Horizontal(id="find-options"):
                yield Checkbox("Match case", id="find-case", compact=True)
                yield Checkbox("Whole cell", id="find-cell", compact=True)
                yield Checkbox("Regex", id="find-regex", compact=True)
        with Horizontal():
            yield Label("Replace")
            yield Input(placeholder="replacement", id="find-replace", compact=True)
            yield Static(FIND_HINT, id="find-note")

    @property
    def query(self) -> str:
        return self.query_one("#find-query", Input).value

    @property
    def match(self) -> str:
        """How the search matches: "text" within cells, a whole "cell", or a "regex"."""
        if self.query_one("#find-regex", Checkbox).value:
            return "regex"
        return "cell" if self.query_one("#find-cell", Checkbox).value else "text"

    @property
    def ignore_case(self) -> bool:
        return not self.query_one("#find-case", Checkbox).value

    def open(self, scope: str, *, replace: bool = False) -> None:
        """Show the bar, searching `scope` (e.g. "every column"), with the find (or
        replace) text selected."""
        self.remove_class("hidden")
        self.query_one("#find-query", Input).placeholder = f"text to find in {scope}"
        field = self.query_one("#find-replace" if replace else "#find-query", Input)
        field.focus()
        field.select_all()

    def show_count(self, text: str, *, none: bool = False) -> None:
        count = self.query_one("#find-count", Static)
        count.update(text)
        count.set_class(none, "-none")

    def show_note(self, text: str | None = None) -> None:
        """Show an error (or, with no `text`, the keys for the focused field)."""
        note = self.query_one("#find-note", Static)
        if text is None:
            focused = self.screen.focused
            text = FIND_HINT
            if focused is not None and focused.id == "find-replace":
                text = CELL_HINT if self.match == "cell" else REPLACE_HINT
            note.remove_class("-error")
        else:
            note.add_class("-error")
        note.update(text)

    def check_consume_key(self, key: str, character: str | None) -> bool:
        # Letters are typed (or ignored, on a checkbox), not the grid's commands
        return character is not None and character.isprintable()

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        if not self.query_one("#find-note").has_class("-error"):
            self.show_note()

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        if event.input.id == "find-query":
            self.post_message(self.Changed())
        self.show_note()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        # Whole cell and regex are different ways to match: one at a time
        other = {"find-cell": "#find-regex", "find-regex": "#find-cell"}.get(event.checkbox.id)
        if event.value and other is not None:
            self.query_one(other, Checkbox).value = False
        self.post_message(self.Changed())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.input.id == "find-replace":
            value = event.value
            null = is_null_text(value) if self.match == "cell" else value == NULL_TEXT
            self.post_message(self.Replace(None if null else value))
        else:
            self.post_message(self.Next())

    def action_next(self, backwards: bool) -> None:
        self.post_message(self.Next(backwards))

    def action_close(self) -> None:
        self.post_message(self.Closed())


__all__ = ["FindBar"]
