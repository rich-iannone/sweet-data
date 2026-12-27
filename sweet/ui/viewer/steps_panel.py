"""The steps panel and the step composer.

The steps panel lists a sheet's source, its steps, and any pending proposals,
then (under "Table") its table steps. Selecting a step shows the data as of that
point (time travel), and a table step the table as of it; keys toggle, remove,
reorder, edit, and branch from steps. Each step is shown with its code in Polars
or SQL (press L to switch), and each table step with its Great Tables call. On a
proposal, ⏎ previews it, and a and r accept and reject it.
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

from ...core.policy import author_label
from ...core.steps import NotExportable, Step, StepError
from ...core.table_steps import TableStep


def step_code(step: Step | TableStep, language: str, columns: list[str] | None = None) -> str:
    """A step's code in "polars" or "sql" (or a note if it has no such form). `columns`
    are the step's input columns, which some steps' SQL names (a dedupe of whole rows).
    A table step's code is its Great Tables calls, in either."""
    try:
        if isinstance(step, TableStep):
            return "\n".join(step.to_python())
        if language == "sql":
            return step.to_sql("input", columns)
        return step.to_polars_statements()
    except NotExportable:
        return "(no SQL form)" if language == "sql" else "(no Polars form)"
    except Exception:
        return ""


#: The steps panel's keys, shown above the steps (with `L`'s, which says what it shows)
HELP = ["⏎ view", "space toggle", "x remove", "K/J move", "e edit", "b branch"]


def help_for(language: str) -> list[str]:
    """The steps panel's keys, with the code shown in `language`."""
    return [*HELP, "L as Polars" if language == "sql" else "L as SQL"]


class KeyHints(Static):
    """Key hints, as "key what · key what", with lines broken between hints rather than
    inside one (so no key ends a line without what it does)."""

    def __init__(self, hints: list[str], **kwargs: Any) -> None:
        super().__init__(" · ".join(hints), markup=False, **kwargs)
        self._hints = hints

    def set_hints(self, hints: list[str]) -> None:
        self._hints = hints
        self._wrap()

    def on_resize(self, event: Resize) -> None:
        self._wrap()

    def _wrap(self) -> None:
        if not self.size.width:
            self.update(" · ".join(self._hints))  # (Until it's laid out)
            return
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
        """A request to change the pipeline: kind is toggle/remove/move/edit/branch (target:
        a step's or a table step's id), or preview_proposal, or show_table (target: a table
        step), or accept/reject (target: the proposal, or "" for the preview or the oldest
        proposal)."""

        def __init__(self, kind: str, target: str | int, value: Any = None) -> None:
            super().__init__()
            self.kind = kind
            self.target = target
            self.value = value

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.language = "polars"
        # ("source", None) / ("step", Step) / ("proposal", id) / ("header", None) / ("table",
        # TableStep)
        self._entries: list[tuple[str, Any]] = []
        self._steps: list[Step] = []
        self._table: list[TableStep] = []

    def compose(self) -> ComposeResult:
        yield Static("Steps", id="steps-title")
        yield KeyHints(help_for(self.language), id="steps-help")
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
        tail = f"  {author_label(author)}" if author_label(author) else ""
        options = self.option_list
        padding = options.get_component_styles("option-list--option").padding.width
        # (Leaving room for a scrollbar, which may come once the options are in)
        room = options.size.width - options.styles.scrollbar_size_vertical - padding
        room -= head.cell_len + cell_len(tail)
        text = Text(label, style)
        if options.size.width and text.cell_len > max(room, 1):
            text.truncate(max(room, 1), overflow="ellipsis")
        return Text.assemble(head, text, (tail, "italic dim"))

    def _step_option(
        self, number: str, step: Step | TableStep, columns: list[str] | None = None
    ) -> Option:
        mark = "●" if step.enabled else "○"
        label = self._line(
            Text(f"{mark} {number}. ", "bold" if step.enabled else "dim"),
            step.label,
            "" if step.enabled else "dim strike",
            step.author,
        )
        # The first line of code; the list cuts it to the panel's width
        code = step_code(step, self.language, columns).splitlines()
        if code:
            label.append("\n   " + code[0] + (" …" if len(code) > 1 else ""), "dim")
        return Option(label)

    def show(
        self,
        source: str,
        steps: list[Step],
        proposals: list[tuple[str, Step | TableStep, str]],
        *,
        at_step: int | None = None,
        columns: list[list[str] | None] | None = None,
        table: list[TableStep] | None = None,
        rules: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """Render the source, steps, and proposals (id, step, author), then the table steps
        and the table steps proposed. `columns` are each step's input columns, for its SQL,
        and `rules` what a proposal does to the sheet's rules, by its id: a line, and its
        style.

        The highlight stays where it was, unless a step has come or gone (one accepted,
        say): then it goes to what's shown, the latest step when live."""
        table = table or []
        ids = sorted(s.id for s in [*steps, *table])
        same = ids == sorted(s.id for s in [*self._steps, *self._table])
        self._steps, self._table = steps, table
        self._entries = [("source", None)]
        options = self.option_list
        highlighted = options.highlighted
        options.clear_options()
        options.add_option(
            Option(Text.assemble(("◆ ", "bold"), ("source ", "bold"), (source, "dim")))
        )
        for n, step in enumerate(steps, 1):
            self._entries.append(("step", step))
            inputs = columns[n - 1] if columns and n <= len(columns) else None
            options.add_option(self._step_option(str(n), step, inputs))
        # Proposals are numbered as the steps they'd be (table steps as T1, T2, ...): they
        # apply in order, each on top of the ones before it
        numbers: dict[str, str] = {}
        counts = {"data": len(steps), "table": len(table)}
        for proposal_id, step, _ in proposals:
            stage = "table" if isinstance(step, TableStep) else "data"
            counts[stage] += 1
            numbers[proposal_id] = f"T{counts[stage]}" if stage == "table" else str(counts[stage])
        before = {p[0]: proposals[k - 1][0] if k else None for k, p in enumerate(proposals)}

        def add_proposal(proposal_id: str, step: Step | TableStep, author: str) -> None:
            self._entries.append(("proposal", proposal_id))
            number = numbers[proposal_id]
            label = self._line(Text(f"◐ {number}. ", "bold yellow"), step.label, "", author)
            previous, keys = before[proposal_id], "a accept · r reject"
            if previous is not None:
                keys = f"r reject · a after {numbers[previous]}"
            if rules and proposal_id in rules:
                text, style = rules[proposal_id]
                label.append(f"\n   {text}", style)
            label.append(f"\n   ⏎ preview · {keys}", "dim")
            options.add_option(Option(label))

        for proposal_id, step, author in proposals:
            if not isinstance(step, TableStep):
                add_proposal(proposal_id, step, author)
        tabled = [p for p in proposals if isinstance(p[1], TableStep)]
        if table or tabled:
            self._entries.append(("header", None))
            options.add_option(Option(Text("Table", "bold"), disabled=True))
            for n, step in enumerate(table, 1):
                self._entries.append(("table", step))
                options.add_option(self._step_option(f"T{n}", step))
            for proposal_id, step, author in tabled:
                add_proposal(proposal_id, step, author)
        title = self.query_one("#steps-title", Static)
        where = f" · viewing after step {at_step}" if at_step is not None else ""
        proposed = f" · {len(proposals)} proposed" if proposals else ""
        tables = f" · {len(table)} table" if table else ""
        title.update(f"Steps ({len(steps)}){tables}{proposed} · {self.language}{where}")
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
        elif kind == "table":
            self.post_message(self.Action("show_table", value.id))
        elif kind in ("source", "step"):
            self.post_message(self.Selected(index))  # source -> 0 steps, step n -> n steps

    def _step_action(self, kind: str, value: Any = None) -> None:
        current = self._current()
        if current is not None and current[1] in ("step", "table"):
            self.post_message(self.Action(kind, current[2].id, value))

    def action_toggle_step(self) -> None:
        self._step_action("toggle")

    def action_remove_step(self) -> None:
        self._step_action("remove")

    def action_move_step(self, delta: int) -> None:
        current = self._current()
        if current is not None and current[1] in ("step", "table"):
            self._step_action("move", delta)
            # (The highlight goes with it, within its own list)
            new_index = current[0] + delta
            if 0 <= new_index < len(self._entries) and self._entries[new_index][0] == current[1]:
                self.call_after_refresh(setattr, self.option_list, "highlighted", new_index)

    def action_edit_step(self) -> None:
        self._step_action("edit")

    def action_branch(self) -> None:
        current = self._current()
        if current is not None and current[1] in ("source", "step"):
            self.post_message(self.Action("branch", current[0]))

    def action_toggle_language(self) -> None:
        self.language = "sql" if self.language == "polars" else "polars"
        self.query_one("#steps-help", KeyHints).set_hints(help_for(self.language))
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
