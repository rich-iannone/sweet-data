"""The command line (`:`): write steps as lines, like `filter revenue > 0`.

As a line is typed, the line under it says how its step is written and what fits next:
the verbs, then the sheet's columns and the words of the verb's form (see
`sweet.core.text_form.complete`). The bar only collects the line and reports it
(`Submitted`, `Closed`); the app runs it.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.suggester import Suggester
from textual.widgets import Input, Label, Static

from ...core.text_form import Completion, complete
from .markup import escape

START_HINT = (
    "Write a step, like filter revenue > 0 (or a row number to go to) · "
    "Tab completes · ↑ earlier lines · Esc closes"
)
#: Choices the hint shows at most
SHOWN = 12


class _Ghost(Suggester):
    """Shows the rest of the word being typed, dimmed (→ takes it)."""

    def __init__(self, bar: CommandLine) -> None:
        super().__init__(use_cache=False, case_sensitive=True)
        self.bar = bar

    async def get_suggestion(self, value: str) -> str | None:
        text = complete(value, self.bar.columns).text
        # (A choice that rewrites the word, quoting it, say, isn't a ghost)
        return text if text is not None and text.startswith(value) else None


class CommandLine(Vertical):
    """A line to write steps on, with completion and the lines run before."""

    SCOPED_CSS = False
    DEFAULT_CSS = """
    CommandLine { height: auto; background: $panel; padding: 0 1; }
    CommandLine.hidden { display: none; }
    CommandLine > Horizontal { height: 1; }
    CommandLine Label { width: 2; color: $text-muted; text-style: bold; }
    CommandLine Input { width: 1fr; background: $boost; }
    CommandLine #line-hint {
        color: $text-muted; padding-left: 2; text-wrap: nowrap; text-overflow: ellipsis;
    }
    CommandLine #line-hint.-error { color: $error; }
    """

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("tab", "complete", "Complete", show=False),
        Binding("up", "history(-1)", "Earlier line", show=False),
        Binding("down", "history(1)", "Later line", show=False),
    ]

    class Submitted(Message):
        """Run `text` (one step, or several between |s or on lines of their own)."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class Closed(Message):
        """The bar was closed (Esc)."""

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self.columns: list[str] = []
        self.history: list[str] = []
        self._at = 0  # Where ↑ and ↓ are in the history (its length: the line being written)
        self._draft = ""  # The line being written, while ↑ shows earlier ones
        # Tab's last completion (the line it finished, and how), to go on to the next choice
        self._tabbed: tuple[str, Completion] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Label(":")
            # (Not selecting the line on focus: a line written for the person, by T, say,
            # is to finish, not to type over)
            yield Input(
                id="line-input", compact=True, suggester=_Ghost(self), select_on_focus=False
            )
        yield Static(START_HINT, id="line-hint", markup=True)

    @property
    def input(self) -> Input:
        return self.query_one("#line-input", Input)

    def open(self, columns: list[str], value: str = "", cursor: int | None = None) -> None:
        """Show the bar, completing the sheet's `columns`: empty, or with `value` written
        and the cursor at `cursor` (else at its end)."""
        self.columns = list(columns)
        self.remove_class("hidden")
        self._at, self._draft = len(self.history), ""
        self._set(value)
        if cursor is not None:
            self.input.cursor_position = cursor
        self.input.focus()

    def close(self) -> None:
        self.add_class("hidden")

    def done(self, text: str) -> None:
        """`text` ran: keep it for ↑ (once, as the latest) and close."""
        self.history = [line for line in self.history if line != text] + [text]
        self.close()

    def show_error(self, text: str) -> None:
        """Say why the line can't run (until it changes)."""
        hint = self.query_one("#line-hint", Static)
        hint.add_class("-error")
        hint.update(escape(text.replace("\n", " ")))

    def check_consume_key(self, key: str, character: str | None) -> bool:
        # Letters are typed, not the grid's commands
        return character is not None and character.isprintable()

    def _set(self, value: str) -> None:
        field = self.input
        field.value = value
        field.cursor_position = len(value)

    def _show_hint(self, value: str) -> None:
        hint = self.query_one("#line-hint", Static)
        hint.remove_class("-error")
        if not value.strip():
            hint.update(START_HINT)
            return
        completion = complete(value, self.columns)
        choices = completion.choices[:SHOWN] + (["…"] if len(completion.choices) > SHOWN else [])
        parts = [escape(completion.form)] if completion.form else []
        if choices:
            parts.append("[b $text]" + escape("  ".join(choices)) + "[/]")
        hint.update("   ".join(parts) or "⏎ runs it · Esc closes")

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._show_hint(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.value.strip():
            self.post_message(self.Submitted(event.value))

    def action_complete(self) -> None:
        """Finish the word being typed; again, to go on to the next word that fits."""
        value = self.input.value
        if self._tabbed is not None:
            line, completion = self._tabbed
            finished = [line[: completion.start] + c for c in completion.choices]
            if value in finished and len(finished) > 1:
                self._set(finished[(finished.index(value) + 1) % len(finished)])
                return
        completion = complete(value, self.columns)
        if completion.text is not None:
            self._set(completion.text)
            self._tabbed = (value, completion)

    def action_history(self, delta: int) -> None:
        if not self.history:
            return
        if self._at == len(self.history):
            self._draft = self.input.value
        at = min(max(self._at + delta, 0), len(self.history))
        if at != self._at:
            self._at = at
            self._set(self.history[at] if at < len(self.history) else self._draft)

    def action_close(self) -> None:
        self.post_message(self.Closed())


__all__ = ["CommandLine"]
