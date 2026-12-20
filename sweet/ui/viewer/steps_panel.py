"""The steps panel and the step composer.

The steps panel lists a sheet's source, its steps, and any pending proposals.
Selecting an entry shows the data as of that point (time travel); keys toggle,
remove, reorder, edit, and branch from steps. Each step is shown with its code
in Polars or SQL (press L to switch). On a proposal, ⏎ previews it, and a and r
accept and reject it.
"""

from __future__ import annotations

from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Input,
    Label,
    OptionList,
    RadioButton,
    RadioSet,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option

from ...core.steps import NotExportable, Step, StepError


def step_code(step: Step, language: str, columns: list[str] | None = None) -> str:
    """A step's code in "polars" or "sql" (or a note if it has no such form). `columns`
    are the step's input columns, which some steps' SQL names (a dedupe of whole rows)."""
    try:
        if language == "sql":
            return step.to_sql("input", columns)
        return step.to_polars_statements()
    except NotExportable:
        return "(no SQL form)" if language == "sql" else "(no Polars form)"
    except Exception:
        return ""


#: The steps panel's keys, shown above the steps
HELP = ["⏎ view", "space toggle", "x remove", "K/J move", "e edit", "b branch", "L SQL"]


class KeyHints(Static):
    """Key hints, as "key what · key what", with lines broken between hints rather than
    inside one (so no key ends a line without what it does)."""

    def __init__(self, hints: list[str], **kwargs: Any) -> None:
        super().__init__(" · ".join(hints), markup=False, **kwargs)
        self._hints = hints

    def on_resize(self, event: Resize) -> None:
        items = [f"{hint} ·" for hint in self._hints[:-1]] + self._hints[-1:]
        lines = [""]
        for item in items:
            joined = f"{lines[-1]} {item}" if lines[-1] else item
            if lines[-1] and cell_len(joined) > self.size.width:
                lines.append(item)
            else:
                lines[-1] = joined
        self.update("\n".join(lines))


class StepsPanel(Vertical):
    """Source, steps, and proposals of the current sheet."""

    #: Preferred and smallest widths beside the grid (the app sizes the panel)
    WIDTH = 48
    MIN_WIDTH = 34

    DEFAULT_CSS = """
    StepsPanel {
        width: 48;
        dock: left;
        border-right: tall $panel-lighten-1;
        background: $panel;
        padding: 0 1;
    }
    StepsPanel.hidden { display: none; }
    StepsPanel.-drawer { border-right: none; }
    StepsPanel #steps-title {
        text-style: bold; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    StepsPanel #steps-help { color: $text-muted; margin-bottom: 1; }
    StepsPanel OptionList {
        height: 1fr; border: none; background: $panel; padding: 0;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    """

    BINDINGS = [
        Binding("space", "toggle_step", "Toggle step"),
        Binding("x,delete,backspace", "remove_step", "Remove step"),
        Binding("K,shift+up", "move_step(-1)", "Move up"),
        Binding("J,shift+down", "move_step(1)", "Move down"),
        Binding("e", "edit_step", "Edit step"),
        Binding("b", "branch", "Branch from here"),
        Binding("L", "toggle_language", "Polars/SQL"),
        Binding("a", "decide(True)", "Accept proposal", show=False),
        Binding("r", "decide(False)", "Reject proposal", show=False),
    ]

    class Selected(Message):
        """Show the data after the first `index` steps (index == len(steps): live)."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    class Action(Message):
        """A request to change the pipeline: kind is toggle/remove/move/edit/branch, or
        preview_proposal, or accept/reject (target: the proposal, or "" for the preview or
        the oldest proposal)."""

        def __init__(self, kind: str, target: str | int, value: Any = None) -> None:
            super().__init__()
            self.kind = kind
            self.target = target
            self.value = value

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.language = "polars"
        self._entries: list[
            tuple[str, Any]
        ] = []  # ("source", None) / ("step", Step) / ("proposal", id)
        self._steps: list[Step] = []

    def compose(self) -> ComposeResult:
        yield Static("Steps", id="steps-title")
        yield KeyHints(HELP, id="steps-help")
        yield OptionList(id="steps-list")

    @property
    def option_list(self) -> OptionList:
        return self.query_one("#steps-list", OptionList)

    def on_resize(self, event: Resize) -> None:
        if self._steps or len(self._entries) > 1:
            self.post_message(self.Action("refresh", 0))  # (Labels are cut to fit the width)

    def _line(self, head: Text, label: str, style: str, author: str) -> Text:
        """`head`, then `label`, then the author (unless it's the person), with the label
        cut short so the author still fits."""
        tail = f"  {author}" if author != "human" else ""
        options = self.option_list
        padding = options.get_component_styles("option-list--option").padding.width
        # (Leaving room for a scrollbar, which may come once the options are in)
        room = options.size.width - options.styles.scrollbar_size_vertical - padding
        room -= head.cell_len + cell_len(tail)
        text = Text(label, style)
        if options.size.width and text.cell_len > max(room, 1):
            text.truncate(max(room, 1), overflow="ellipsis")
        return Text.assemble(head, text, (tail, "italic dim"))

    def show(
        self,
        source: str,
        steps: list[Step],
        proposals: list[tuple[str, Step, str]],
        *,
        at_step: int | None = None,
        columns: list[list[str] | None] | None = None,
    ) -> None:
        """Render the source, steps, and proposals (id, step, author). `columns` are each
        step's input columns, for its SQL.

        The highlight stays where it was, unless a step has come or gone (one accepted,
        say): then it goes to what's shown, the latest step when live."""
        same = sorted(s.id for s in steps) == sorted(s.id for s in self._steps)
        self._steps = steps
        self._entries = [("source", None)]
        options = self.option_list
        highlighted = options.highlighted
        options.clear_options()
        options.add_option(
            Option(Text.assemble(("◆ ", "bold"), ("source ", "bold"), (source, "dim")))
        )
        for n, step in enumerate(steps, 1):
            self._entries.append(("step", step))
            mark = "●" if step.enabled else "○"
            label = self._line(
                Text(f"{mark} {n}. ", "bold" if step.enabled else "dim"),
                step.label,
                "" if step.enabled else "dim strike",
                step.author,
            )
            # The first line of code; the list cuts it to the panel's width
            inputs = columns[n - 1] if columns and n <= len(columns) else None
            code = step_code(step, self.language, inputs).splitlines()
            if code:
                label.append("\n   " + code[0] + (" …" if len(code) > 1 else ""), "dim")
            options.add_option(Option(label))
        # Proposals are numbered as the steps they'd be: they apply in order, each on top of
        # the ones before it
        for n, (proposal_id, step, author) in enumerate(proposals, len(steps) + 1):
            self._entries.append(("proposal", proposal_id))
            label = self._line(Text(f"◐ {n}. ", "bold yellow"), step.label, "", author)
            keys = "a accept · r reject" if n == len(steps) + 1 else f"r reject · a after {n - 1}"
            label.append(f"\n   ⏎ preview · {keys}", "dim")
            options.add_option(Option(label))
        title = self.query_one("#steps-title", Static)
        where = f" · viewing after step {at_step}" if at_step is not None else ""
        proposed = f" · {len(proposals)} proposed" if proposals else ""
        title.update(f"Steps ({len(steps)}){proposed} · {self.language}{where}")
        if same and highlighted is not None and highlighted < len(self._entries):
            options.highlighted = highlighted
        else:
            # Start on the entry matching what's shown (the latest step when live)
            options.highlighted = at_step if at_step is not None else len(steps)

    def highlight_first_proposal(self) -> None:
        """Move to the first pending proposal, if there is one."""
        for index, (kind, _) in enumerate(self._entries):
            if kind == "proposal":
                self.option_list.highlighted = index
                return

    def _current(self) -> tuple[int, str, Any] | None:
        index = self.option_list.highlighted
        if index is None or index >= len(self._entries):
            return None
        kind, value = self._entries[index]
        return index, kind, value

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        current = self._current()
        if current is None:
            return
        index, kind, value = current
        if kind == "proposal":
            self.post_message(self.Action("preview_proposal", value))
        else:
            self.post_message(self.Selected(index))  # source -> 0 steps, step n -> n steps

    def _step_action(self, kind: str, value: Any = None) -> None:
        current = self._current()
        if current is not None and current[1] == "step":
            self.post_message(self.Action(kind, current[2].id, value))

    def action_toggle_step(self) -> None:
        self._step_action("toggle")

    def action_remove_step(self) -> None:
        self._step_action("remove")

    def action_move_step(self, delta: int) -> None:
        current = self._current()
        if current is not None and current[1] == "step":
            self._step_action("move", delta)
            new_index = current[0] + delta
            if 1 <= new_index <= len(self._steps):
                self.call_after_refresh(setattr, self.option_list, "highlighted", new_index)

    def action_edit_step(self) -> None:
        self._step_action("edit")

    def action_branch(self) -> None:
        current = self._current()
        if current is not None and current[1] in ("source", "step"):
            self.post_message(self.Action("branch", current[0]))

    def action_toggle_language(self) -> None:
        self.language = "sql" if self.language == "polars" else "polars"
        self.post_message(self.Action("refresh", 0))

    def action_decide(self, accept: bool) -> None:
        """Accept or reject the highlighted proposal (or else, as on the grid, the preview
        or the oldest proposal)."""
        current = self._current()
        target = current[2] if current is not None and current[1] == "proposal" else ""
        self.post_message(self.Action("accept" if accept else "reject", target))


# -----------------------------------------------------------------------------
# Composer
# -----------------------------------------------------------------------------

#: Step kinds: (kind, button label, what it does)
KINDS = [
    ("filter", "Filter", "Keep the rows where an expression is true"),
    ("mutate", "Column", "Add or replace a column, computed from an expression"),
    ("sql", "SQL", "A SQL query over the table df"),
    ("polars", "Polars", "Polars code that turns df into a new frame"),
]


class ComposerScreen(ModalScreen[Step | None]):
    """Write a step in SQL or Polars. Ctrl+S (or the button) previews it."""

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancel"),
        Binding("ctrl+s", "submit", "Preview", priority=True),
    ]

    #: In short windows the dialog fills the height and the code box takes what's left
    VERTICAL_BREAKPOINTS = [(0, "-short"), (20, "-tall")]

    DEFAULT_CSS = """
    ComposerScreen { align: center middle; }
    ComposerScreen > Vertical {
        width: 90; max-width: 100%; height: auto; max-height: 100%;
        border: thick $accent; border-title-color: $accent; border-title-style: bold;
        background: $surface; padding: 0 1;
    }
    ComposerScreen.-short > Vertical { height: 100%; }
    ComposerScreen RadioSet { layout: horizontal; width: auto; background: $surface; }
    ComposerScreen RadioSet > RadioButton { width: auto; margin-right: 3; }
    ComposerScreen .hint { color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis; }
    ComposerScreen .row { height: auto; margin-top: 1; }
    ComposerScreen #composer-column { width: 1fr; background: $boost; }
    ComposerScreen #composer-code { height: 8; margin-top: 1; }
    ComposerScreen.-short .row, ComposerScreen.-short #composer-code { margin-top: 0; }
    ComposerScreen.-short #composer-code { height: 1fr; min-height: 3; }
    ComposerScreen #composer-error { color: $error; height: auto; }
    ComposerScreen #composer-buttons { height: auto; align-horizontal: right; }
    ComposerScreen Button { margin-left: 2; min-width: 10; }
    ComposerScreen #composer-cancel { background: $panel-lighten-1; }
    """

    def __init__(self, columns: list[str], step: Step | None = None) -> None:
        super().__init__()
        self._columns = columns
        self._editing = step
        self._kind, self._language, self._column, self._code = "filter", "sql", "", ""
        self._yaml_kind: str | None = None
        if step is not None:
            self._prefill(step)

    def _prefill(self, step: Step) -> None:
        params = step.params
        if step.kind in ("filter", "mutate") and ("sql" in params or "expr" in params):
            self._kind = step.kind
            self._language = "sql" if "sql" in params else "polars"
            self._code = params.get("sql") or params.get("expr", "")
            self._column = params.get("column", "")
        elif step.kind == "sql":
            self._kind, self._code = "sql", params.get("query", "")
        elif step.kind == "polars":
            self._kind, self._code = "polars", params.get("code", "")
        else:
            from yaml12 import format_yaml

            self._kind, self._yaml_kind = "yaml", step.kind
            self._code = format_yaml(params)

    def compose(self) -> ComposeResult:
        dialog = Vertical()
        dialog.border_title = (
            f"Edit step: {self._editing.label}" if self._editing is not None else "New step"
        )
        with dialog:
            if self._kind == "yaml":
                yield Label(f"Parameters for '{self._yaml_kind}' (YAML)", classes="hint")
            else:
                with RadioSet(id="composer-kind", compact=True):
                    for kind, label, _ in KINDS:
                        yield RadioButton(label, value=kind == self._kind, name=kind)
                yield Static("", id="composer-about", classes="hint")
                with Horizontal(classes="row", id="composer-language-row"):
                    with RadioSet(id="composer-language", compact=True):
                        yield RadioButton("SQL", value=self._language == "sql", name="sql")
                        yield RadioButton(
                            "Polars", value=self._language == "polars", name="polars"
                        )
                    yield Input(
                        self._column, placeholder="Column name", id="composer-column", compact=True
                    )
            yield TextArea(self._code, id="composer-code", language=None, soft_wrap=True)
            yield Static(self._columns_hint(), id="composer-columns", classes="hint")
            yield Static("", id="composer-error")
            with Horizontal(id="composer-buttons"):
                yield Button("Cancel", id="composer-cancel", compact=True)
                yield Button(
                    "Preview (ctrl+s)", variant="primary", id="composer-preview", compact=True
                )

    def _columns_hint(self) -> str:
        shown = ", ".join(self._columns[:30]) + (" …" if len(self._columns) > 30 else "")
        return f"Columns: {shown}"

    def on_mount(self) -> None:
        self._sync_fields()
        self.query_one("#composer-code", TextArea).focus()

    def on_radio_set_changed(self, event: RadioSet.Changed) -> None:
        name = event.pressed.name or ""
        if event.radio_set.id == "composer-kind":
            self._kind = name
        else:
            self._language = name
        self._sync_fields()

    def _sync_fields(self) -> None:
        self.query_one("#composer-error").display = False  # Errors are about the last try
        if self._kind == "yaml":
            return
        about = next(text for kind, _, text in KINDS if kind == self._kind)
        self.query_one("#composer-about", Static).update(about)
        self.query_one("#composer-language-row").display = self._kind in ("filter", "mutate")
        self.query_one("#composer-column").display = self._kind == "mutate"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "composer-cancel":
            self.dismiss(None)
        else:
            self.action_submit()

    def action_submit(self) -> None:
        code = self.query_one("#composer-code", TextArea).text.strip()
        try:
            step = self._build(code)
            step.validate()
        except (StepError, ValueError) as e:
            error = self.query_one("#composer-error", Static)
            error.update(str(e))
            error.display = True
            return
        if self._editing is not None:
            step.id = self._editing.id
            step.enabled = self._editing.enabled
        self.dismiss(step)

    def _build(self, code: str) -> Step:
        if not code:
            raise StepError("Write some code first")
        if self._kind == "yaml":
            from yaml12 import parse_yaml

            params = parse_yaml(code)
            if not isinstance(params, dict):
                raise StepError("Parameters must be a YAML mapping")
            return Step(self._yaml_kind, params)
        key = "sql" if self._language == "sql" else "expr"
        if self._kind == "filter":
            return Step("filter", {key: code})
        if self._kind == "mutate":
            column = self.query_one("#composer-column", Input).value.strip()
            if not column:
                raise StepError("Give the column a name")
            return Step("mutate", {"column": column, key: code})
        if self._kind == "sql":
            return Step("sql", {"query": code, "table": "df"})
        return Step("polars", {"code": code})
