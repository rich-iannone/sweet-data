"""The table designer: the sheet's table, part by part, as Great Tables makes it.

On the left, the table's parts (its header, stubhead, column labels and spanners, stub and
row groups, body, summary rows, footer, and options, and the code that makes it); in the
middle, a form for the part chosen; on the right, the table as the form makes it, on the
sheet's first rows: in text, or, in a terminal that shows images, as a PNG of it, as it's
published (Ctrl+T says which, starting as the table panel shows it).

Each field of a form is one table step: changing it changes that step where it is (or
adds one, at the end), and under it is the Great Tables call the step makes. A field for
a column changes only that column: a step it shares with other columns is left to them,
and the column gets a step of its own. Ctrl+G suggests formats, for the columns without
one, from their types, names, and values (see `sweet.core.format_suggestions`): each in its
column's Format field, to keep, change, or clear. Apply (Ctrl+S) gives the sheet the steps
as one change, which one undo takes back; Esc leaves the table as it was.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import polars as pl
from rich.cells import cell_len
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Checkbox, Input, Label, Select, Static, Tree
from textual.widgets.tree import TreeNode

from ...core.format_suggestions import suggest_formats
from ...core.steps import StepError
from ...core.table_steps import (
    DATE_STYLES,
    DURATION_STYLES,
    DURATION_UNITS,
    FORMAT_SPECS,
    TF_STYLES,
    TIME_STYLES,
    TableStep,
    _python,
    build_table,
    check_table,
    formats_for,
    python_table,
    r_table,
)
from ...core.text_form import TABLE_FORMS, parse_step, step_line
from .forms import _first_line
from .panels import ConfirmScreen
from .steps_panel import KeyHints

#: How each format option is written after the format's kind
OPTION_FORMS = {
    "currency": "[CODE]",
    "unit": "['unit']",
    "input": "[" + "|".join(DURATION_UNITS) + "]",
    "style": "[style]",
    "time_style": "[time style]",
    "accuracy": "[low|med|high]",
    "plot": "[line|bar]",
    "decimals": "[decimals n]",
    "compact": "[compact]",
    "scaled": "[unscaled]",
    "binary": "[binary]",
    "lower": "[lower]",
    "sign": "[sign]",
    "accounting": "[accounting]",
    "scale": "[scale n]",
    "pattern": "[pattern '{x}']",
    "label": "[label 'text']",
    "button": "[button]",
}
#: The styles of the formats that have them
FORMAT_STYLES = {
    "date": DATE_STYLES,
    "datetime": DATE_STYLES,
    "time": TIME_STYLES,
    "duration": DURATION_STYLES,
    "boolean": TF_STYLES,
}
#: The parts of the table, in the tree: (key, name, what it is)
PARTS = (
    ("header", "Header", "The title and subtitle, over the table"),
    ("stubhead", "Stubhead", "The label over the stub (the column of row names)"),
    ("labels", "Column labels", "The columns' labels, over the body"),
    ("spanners", "Spanners", "Labels over the labels of a few columns"),
    ("stub", "Stub and groups", "The rows' names, and the groups the rows are in"),
    ("body", "Body", "The cells: their formats, colors, and styles"),
    ("summary", "Summary rows", "Rows of sums, means, and so on, of a group or the table"),
    ("footer", "Footer", "Source notes and footnotes, under the table"),
    ("options", "Options", "The table as a whole: its font, stripes, theme, and so on"),
    ("code", "Code", "The Great Tables code that makes the table"),
)


def _column(name: str) -> str:
    """A column's name, as a line writes it (quoted, so it can't be read as a word)."""
    return '"' + name.replace('"', '""') + '"'


def _columns(step: TableStep) -> list[str]:
    return list(step.params.get("columns") or [])


def _on(step: TableStep) -> str:
    return step.params.get("on") or "body"


def _without(step: TableStep, column: str) -> TableStep:
    """A copy of `step` without `column` among its columns."""
    params = {**step.params, "columns": [c for c in _columns(step) if c != column]}
    return TableStep(step.kind, params, id=step.id, author=step.author, enabled=step.enabled,
                     note=step.note)


def _calls(step: TableStep) -> str:
    """The Great Tables calls a step makes, as a line under its field (or what it gives
    `GT()`: a stub's column, say)."""
    args = ", ".join(f"{k}={_python(v)}" for k, v in step.gt_args().items())
    return " ".join(step.to_python()) or (f"GT(df, {args})" if args else "")


class Field(Vertical):
    """One field of a part's form: a table step (`write` makes it from the field), or none
    while the field is blank. `column`: the column it's for (it changes only that one)."""

    DEFAULT_CSS = """
    Field { height: auto; margin-bottom: 1; }
    Field > .field-name { color: $text-accent; }
    Field .field-inputs, Field .field-inputs > Vertical { height: auto; }
    Field Input { width: 1fr; background: $boost; }
    Field Select { width: 18; }
    Field Checkbox { background: $surface; }
    Field .field-note { color: $text-muted; }
    Field .field-note.-error { color: $error; }
    """

    def __init__(
        self,
        name: str,
        kind: str,
        step: TableStep | None = None,
        *,
        column: str | None = None,
        more: bool = False,
    ) -> None:
        super().__init__(classes="field")
        self.field_name = name
        self.kind = kind
        self.column = column
        #: A field for another step of its kind (once it has one, ⏎ adds another)
        self.more = more
        shared = step is not None and column is not None and _columns(step) != [column]
        #: The step the field writes, and a step it shares with other columns (until the
        #: field changes, and the column has one of its own)
        self.step_id = step.id if step is not None and not shared else None
        self.shared_id = step.id if shared else None
        self.step = step
        self._at: int | None = None  # Where its step was, when the field went blank
        self.problem: str | None = None
        #: Why its step was suggested (Ctrl+G), till the field changes it
        self.suggested: str | None = None

    def compose(self) -> ComposeResult:
        yield Label(self.field_name, classes="field-name", markup=False)
        with Horizontal(classes="field-inputs"):
            yield from self.inputs()
        yield Static("", classes="field-note")

    def on_mount(self) -> None:
        self.show(self.step)

    def inputs(self) -> ComposeResult:
        """The field's own widgets, from its step (`self.step`, or None)."""
        yield from ()

    def is_blank(self) -> bool:
        raise NotImplementedError

    def make(self, schema: pl.Schema) -> TableStep:
        """The step the field says (raise StepError if it can't be one)."""
        raise NotImplementedError

    def write(self, steps: list[TableStep], schema: pl.Schema) -> list[TableStep]:
        """`steps`, with the field's step as the field says (in place of the one it had)."""
        steps = list(steps)
        at = next((n for n, s in enumerate(steps) if s.id == self.step_id), None)
        shared = next((n for n, s in enumerate(steps) if s.id == self.shared_id), None)
        if self.is_blank():
            if at is not None:
                del steps[at]
                self._at, self.step_id = at, None
            elif shared is not None and self.column is not None:
                steps[shared] = _without(steps[shared], self.column)
                self.shared_id = None
            return steps
        step = self.make(schema)
        step.validate(schema)
        if at is not None and (steps[at].kind, steps[at].params) == (step.kind, step.params):
            return steps  # (As it was)
        if shared is not None and self.column is not None:
            old = steps[shared]
            if (old.kind, {**old.params, "columns": [self.column]}) == (step.kind, step.params):
                return steps
        if at is not None:
            old = steps[at]
            step.id, step.enabled, step.note = old.id, old.enabled, old.note
            steps[at] = step
        elif shared is not None and self.column is not None:
            steps[shared] = _without(steps[shared], self.column)
            steps.insert(shared + 1, step)
            self.shared_id = None
        else:
            steps.insert(len(steps) if self._at is None else self._at, step)
        self.step_id = step.id
        return steps

    def current(self, steps: list[TableStep]) -> TableStep | None:
        """The field's step (or the step it shares) in `steps`, if it has one."""
        return next((s for s in steps if s.id in (self.step_id, self.shared_id)), None)

    def show(self, step: TableStep | None, problem: str | None = None) -> None:
        """Under the field: its step's Great Tables calls, or what's wrong with it."""
        self.problem = problem
        note = self.query_one(".field-note", Static)
        note.set_class(problem is not None, "-error")
        if problem is not None:
            note.update(Text(problem))
        elif step is not None:
            shared = [c for c in _columns(step) if c != self.column] if self.column else []
            also = f"(With {', '.join(shared)}: a change is {self.column}'s alone) " if (
                self.shared_id is not None and shared
            ) else ""
            if self.suggested is not None:
                also = f"(Suggested: {self.suggested}) " + also
            note.update(Text(also + _calls(step)))
        else:
            note.update("")
        note.display = problem is not None or step is not None

    def focus_first(self) -> None:
        widgets = self.query("Input, Select, Checkbox")
        if widgets:
            widgets.first().focus()


class LineField(Field):
    """A step written as the rest of its line, after its verb (and its column): with
    `fixed`, params the field gives (as on, for a part's style), and with `default`,
    params it gives unless the line does."""

    def __init__(
        self,
        name: str,
        kind: str,
        step: TableStep | None = None,
        *,
        column: str | None = None,
        more: bool = False,
        fixed: dict[str, Any] | None = None,
        default: dict[str, Any] | None = None,
        placeholder: str = "",
    ) -> None:
        super().__init__(name, kind, step, column=column, more=more)
        self.fixed = fixed or {}
        self.default = default or {}
        self.placeholder = placeholder or TABLE_FORMS[kind][0].removeprefix(f"{kind} ")

    def rest(self, step: TableStep | None) -> str:
        """The line of `step` after its verb (and the column), without the fixed params."""
        if step is None:
            return ""
        params = {k: v for k, v in step.params.items() if k not in self.fixed}
        if self.column is not None:
            params["columns"] = [self.column]
        line = step_line(TableStep(step.kind, params)) or ""
        rest = line.removeprefix(self.kind).strip()
        if self.column is not None:
            for name in (self.column, _column(self.column)):
                if rest.startswith(name + " ") or rest == name:
                    return rest[len(name) :].strip()
        return rest

    def inputs(self) -> ComposeResult:
        yield Input(self.rest(self.step), placeholder=self.placeholder, compact=True)

    def text(self) -> str:
        return self.query_one(Input).value.strip()

    def is_blank(self) -> bool:
        return not self.text()

    def make(self, schema: pl.Schema) -> TableStep:
        head = self.kind if self.column is None else f"{self.kind} {_column(self.column)}"
        step = parse_step(f"{head} {self.text()}", schema)
        if not isinstance(step, TableStep) or step.kind != self.kind:
            raise StepError(f"Write the rest of a {self.kind} step: {self.placeholder}")
        return TableStep(self.kind, {**self.default, **step.params, **self.fixed})


class FormatField(LineField):
    """A column's format: its kind (of those its type takes), and the kind's options."""

    def __init__(self, column: str, dtype: pl.DataType, step: TableStep | None) -> None:
        super().__init__("Format", "format", step, column=column)
        self.kinds = formats_for(dtype)
        kind = step.params.get("as") if step is not None else None
        if kind is not None and kind not in self.kinds:
            self.kinds.append(kind)  # (Its type takes it no longer: the field says so)

    def inputs(self) -> ComposeResult:
        rest = self.rest(self.step)
        kind, _, options = rest.partition(" ")
        yield Select(
            [(k, k) for k in self.kinds],
            value=kind if kind in self.kinds else Select.NULL,
            prompt="(none)",
            compact=True,
        )
        yield Input(options, placeholder=self._options(kind), compact=True)

    @staticmethod
    def _options(kind: str) -> str:
        if kind not in FORMAT_SPECS:
            return "a kind first, then its options"
        written = [OPTION_FORMS[o] for o in FORMAT_SPECS[kind].options]
        if kind in FORMAT_STYLES:
            written.append("styles: " + ", ".join(FORMAT_STYLES[kind][:3]) + ", ...")
        return " ".join(written) or "(no options)"

    def kind_chosen(self) -> str | None:
        value = self.query_one(Select).value
        return value if isinstance(value, str) else None

    def text(self) -> str:
        kind = self.kind_chosen()
        return f"{kind} {self.query_one(Input).value.strip()}".strip() if kind else ""

    @on(Select.Changed)
    def _kind_changed(self) -> None:
        self.query_one(Input).placeholder = self._options(self.kind_chosen() or "")


class SwitchField(LineField):
    """A step that's whole as its verb alone (rotate's, say): a checkbox for whether
    there's one, and the rest of its line, if it says more."""

    def __init__(
        self,
        name: str,
        kind: str,
        switch: str,
        step: TableStep | None = None,
        *,
        column: str | None = None,
        placeholder: str = "",
    ) -> None:
        super().__init__(name, kind, step, column=column, placeholder=placeholder)
        self.switch = switch

    def inputs(self) -> ComposeResult:
        yield Checkbox(self.switch, self.step is not None, compact=True)
        yield Input(self.rest(self.step), placeholder=self.placeholder, compact=True)

    def is_blank(self) -> bool:
        return not self.query_one(Checkbox).value


class ChoiceField(LineField):
    """A step of one word (of `words`) after its verb (and its column): align's."""

    def __init__(
        self,
        name: str,
        kind: str,
        words: tuple[str, ...],
        step: TableStep | None = None,
        *,
        column: str | None = None,
    ) -> None:
        super().__init__(name, kind, step, column=column)
        self.words = words

    def inputs(self) -> ComposeResult:
        word = self.rest(self.step)
        value = word if word in self.words else Select.NULL
        yield Select([(w, w) for w in self.words], value=value, prompt="(none)", compact=True)

    def text(self) -> str:
        value = self.query_one(Select).value
        return value if isinstance(value, str) else ""


class TextField(Field):
    """A step of one text param (`key`), written as it reads (not quoted): a stubhead's
    label, say, or a column's text for missing values."""

    def __init__(
        self,
        name: str,
        kind: str,
        key: str,
        step: TableStep | None = None,
        *,
        column: str | None = None,
        more: bool = False,
        placeholder: str = "",
    ) -> None:
        super().__init__(name, kind, step, column=column, more=more)
        self.key = key
        self.placeholder = placeholder

    def inputs(self) -> ComposeResult:
        value = (self.step.params.get(self.key) or "") if self.step is not None else ""
        yield Input(str(value), placeholder=self.placeholder, compact=True)

    def is_blank(self) -> bool:
        return not self.query_one(Input).value.strip()

    def make(self, schema: pl.Schema) -> TableStep:
        params: dict[str, Any] = {self.key: self.query_one(Input).value.strip()}
        if self.column is not None:
            params["columns"] = [self.column]
        return TableStep(self.kind, params)


class TitleField(Field):
    """The title and the subtitle: one step (`title`)."""

    def __init__(self, step: TableStep | None) -> None:
        super().__init__("Title", "title", step)

    def inputs(self) -> ComposeResult:
        params = self.step.params if self.step is not None else {}
        with Vertical():
            yield Input(params.get("title", ""), placeholder="Sales by region", compact=True,
                        classes="title")
            yield Input(params.get("subtitle", ""), placeholder="(a subtitle)", compact=True,
                        classes="subtitle")

    def _value(self, which: str) -> str:
        return self.query_one(f".{which}", Input).value.strip()

    def is_blank(self) -> bool:
        return not self._value("title") and not self._value("subtitle")

    def make(self, schema: pl.Schema) -> TableStep:
        if not self._value("title"):
            raise StepError("A subtitle goes under a title: write the title too")
        params = {"title": self._value("title")}
        if self._value("subtitle"):
            params["subtitle"] = self._value("subtitle")
        return TableStep("title", params)


class StubField(Field):
    """The column of the rows' names (`stub`)."""

    def __init__(self, columns: list[str], step: TableStep | None) -> None:
        super().__init__("Row names", "stub", step)
        self.columns = columns

    def inputs(self) -> ComposeResult:
        column = self.step.params.get("column") if self.step is not None else None
        value = column if column in self.columns else Select.NULL
        yield Select([(c, c) for c in self.columns], value=value, prompt="(none)", compact=True)

    def is_blank(self) -> bool:
        return not isinstance(self.query_one(Select).value, str)

    def make(self, schema: pl.Schema) -> TableStep:
        return TableStep("stub", {"column": self.query_one(Select).value})


class StripeField(Field):
    """Stripes on every other row (`stripe`), in a color, if given."""

    def __init__(self, step: TableStep | None) -> None:
        super().__init__("Stripes", "stripe", step)

    def inputs(self) -> ComposeResult:
        color = self.step.params.get("color") or "" if self.step is not None else ""
        yield Checkbox("Stripe the rows", self.step is not None, compact=True)
        yield Input(color, placeholder="(a color, like #f4f4f4)", compact=True)

    def is_blank(self) -> bool:
        return not self.query_one(Checkbox).value

    def make(self, schema: pl.Schema) -> TableStep:
        color = self.query_one(Input).value.strip()
        return TableStep("stripe", {"color": color} if color else {})


class EntryField(Field):
    """A column's entry in a step of entries by column (`key`): a label's or a width's.
    It's set in the step that has it (or the column gets a step of its own)."""

    def __init__(
        self, name: str, kind: str, key: str, column: str, steps: list[TableStep], **kw: Any
    ) -> None:
        mine = [s for s in steps if s.enabled and s.kind == kind and column in s.params[key]]
        super().__init__(name, kind, mine[-1] if mine else None)
        self.key, self.column_of = key, column
        self.placeholder = kw.get("placeholder", "")

    def inputs(self) -> ComposeResult:
        value = self.step.params[self.key][self.column_of] if self.step is not None else ""
        yield Input(str(value), placeholder=self.placeholder, compact=True)

    def is_blank(self) -> bool:
        return not self.query_one(Input).value.strip()

    def _entry(self, schema: pl.Schema) -> str:
        value = self.query_one(Input).value.strip()
        if self.kind == "width":
            step = parse_step(f"width {_column(self.column_of)} {value}", schema)
            return step.params["widths"][self.column_of]
        return value

    def write(self, steps: list[TableStep], schema: pl.Schema) -> list[TableStep]:
        steps = list(steps)
        at = next((n for n, s in enumerate(steps) if s.id == self.step_id), None)
        if at is None:
            if self.is_blank():
                return steps
            step = TableStep(self.kind, {self.key: {self.column_of: self._entry(schema)}})
            step.validate(schema)
            steps.append(step)
            self.step_id = step.id
            return steps
        old = steps[at]
        entries = dict(old.params[self.key])  # (In its place among them)
        if self.is_blank():
            entries.pop(self.column_of, None)
        else:
            entries[self.column_of] = self._entry(schema)
        if not entries:
            del steps[at]
            self.step_id = None
            return steps
        steps[at] = TableStep(old.kind, {**old.params, self.key: entries}, id=old.id,
                              enabled=old.enabled, note=old.note)
        return steps

    def show(self, step: TableStep | None, problem: str | None = None) -> None:
        if step is not None and problem is None:
            # (Its call, for this column's entry alone)
            step = TableStep(self.kind, {self.key: {self.column_of: step.params[self.key].get(
                self.column_of, "")}})
        super().show(step, problem)


class HideField(Field):
    """Whether a column is hidden (`hide`)."""

    def __init__(self, column: str, steps: list[TableStep]) -> None:
        super().__init__("Hidden", "hide", None)
        self.column_of = column
        self._hidden = any(
            s.enabled and s.kind == "hide" and column in _columns(s) for s in steps
        )

    def inputs(self) -> ComposeResult:
        yield Checkbox("Hide the column", self._hidden, compact=True)

    def is_blank(self) -> bool:
        return not self.query_one(Checkbox).value

    def write(self, steps: list[TableStep], schema: pl.Schema) -> list[TableStep]:
        column, kept = self.column_of, []
        for step in steps:
            if step.enabled and step.kind == "hide" and column in _columns(step):
                if _columns(step) == [column]:
                    continue
                step = _without(step, column)
            kept.append(step)
        if not self.is_blank():
            kept.append(TableStep("hide", {"columns": [column]}))
        return kept

    def show(self, step: TableStep | None, problem: str | None = None) -> None:
        shown = TableStep("hide", {"columns": [self.column_of]}) if not self.is_blank() else None
        super().show(shown, problem)


#: What makes a field of a part: (the field, given its step; which steps are its; and
#: whether there's a field for each, and a blank one for another)
Spec = tuple[Callable[[TableStep | None], Field], Callable[[TableStep], bool], bool]


def _kind(kind: str, column: str | None = None) -> Callable[[TableStep], bool]:
    """Steps of `kind` (on `column`, if given: else on no columns, if it has columns)."""

    def mine(step: TableStep) -> bool:
        if step.kind != kind:
            return False
        if column is None:
            return not _columns(step)
        return column in _columns(step)

    return mine


def _any(kind: str) -> Callable[[TableStep], bool]:
    return lambda step: step.kind == kind


def _style(part: str, column: str | None = None) -> Callable[[TableStep], bool]:
    """Styles of `part` (and of `column`'s cells or label, if given)."""

    def mine(step: TableStep) -> bool:
        if step.kind != "style" or _on(step) != part:
            return False
        if part == "spanners":
            return True
        return (column in _columns(step)) if column else not _columns(step)

    return mine


def _part_style(name: str, part: str, placeholder: str = "bold, size 16px") -> Spec:
    return (
        lambda s: LineField(name, "style", s, fixed={"on": part}, placeholder=placeholder),
        _style(part),
        False,
    )


def specs(part: Any, schema: pl.Schema, steps: list[TableStep] | None = None) -> list[Spec]:
    """The fields of a part (a key of `PARTS`, or ("labels" or "body", a column)), for a
    table of `steps`."""
    columns, steps = list(schema.names()), steps or []
    if part == "header":
        return [
            (TitleField, _any("title"), False),
            _part_style("Title's style", "title", "bold, size 20px"),
            _part_style("Subtitle's style", "subtitle", "italic, color 'gray'"),
            _part_style("Header's style", "header", "fill 'aliceblue'"),
        ]
    if part == "stubhead":
        return [
            (lambda s: TextField("Label", "stubhead", "label", s, placeholder="Region"),
             _any("stubhead"), False),
            _part_style("Style", "stubhead"),
        ]
    if part == "labels":
        return [
            _part_style("Every label's style", "labels", "bold, transform uppercase"),
            (lambda s: LineField("Place", "place", s, more=s is None), _any("place"), True),
            (lambda s: SwitchField("Rotate", "rotate", "Rotate the labels", s,
                                   placeholder="down align center"), _kind("rotate"), False),
        ]
    if part == "spanners":
        return [
            (lambda s: LineField("Spanner", "spanner", s, more=s is None), _any("spanner"), True),
            (lambda s: SwitchField("From names", "spanners", "Split the names", s,
                                   placeholder="by '_' limit 1"), _any("spanners"), False),
            (
                lambda s: LineField(
                    "Style", "style", s, more=s is None, default={"on": "spanners"},
                    placeholder="bold on spanners 'Money'",
                ),
                _style("spanners"),
                True,
            ),
        ]
    if part == "stub":
        return [
            (lambda s: StubField(columns, s), _any("stub"), False),
            (lambda s: LineField("Groups", "group", s, placeholder="by quarter order 'Q2', 'Q1'"),
             _any("group"), False),
            (lambda s: LineField("Indent", "indent", s, more=s is None,
                                 placeholder="2 'East', 'West'"), _any("indent"), True),
            _part_style("Stub's style", "stub", "italic where revenue > 1000"),
            _part_style("Groups' style", "groups", "bold, fill 'whitesmoke'"),
        ]
    if part == "body":
        return [
            (lambda s: TextField("Missing values", "missing", "text", s, placeholder="—"),
             _kind("missing"), False),
            (lambda s: ChoiceField("Align", "align", ("left", "center", "right", "decimal"), s),
             _kind("align"), False),
            (lambda s: LineField("Substitute", "substitute", s, more=s is None,
                                 placeholder="zero as '-'"), _kind("substitute"), True),
            (lambda s: LineField("Merge", "merge", s, more=s is None,
                                 placeholder="low, high as range"), _any("merge"), True),
            (lambda s: LineField("Style", "style", s, more=s is None,
                                 placeholder="fill 'lightyellow' where revenue > 1000"),
             _style("body"), True),
            (lambda s: LineField("Highlight", "highlight", s, more=s is None,
                                 placeholder="fill 'mistyrose' when < 0"),
             _kind("highlight"), True),
        ]
    if part == "summary":
        return [
            (lambda s: LineField("Summary rows", "summary", s, more=s is None,
                                 placeholder="sum, mean of revenue per group as currency USD"),
             _any("summary"), True),
            _part_style("Their style", "summary", "fill 'whitesmoke'"),
            _part_style("Grand summary's", "total", "bold"),
        ]
    if part == "footer":
        return [
            (lambda s: TextField("Source note", "source", "text", s, more=s is None,
                                 placeholder="Source: the sales team"), _any("source"), True),
            (lambda s: LineField("Footnote", "footnote", s, more=s is None,
                                 placeholder="'Before tax' on revenue"), _any("footnote"), True),
            _part_style("Source notes' style", "source", "size 12px"),
            _part_style("Footnotes' style", "footnotes", "italic"),
            _part_style("Footer's style", "footer", "color 'gray'"),
        ]
    if part == "options":
        return [
            (lambda s: LineField("Options", "options", s,
                                 placeholder="font google 'Inter', size 14px, caps"),
             _any("options"), False),
            (StripeField, _any("stripe"), False),
            (lambda s: LineField("Theme", "theme", s,
                                 placeholder="border '#9aa5b1', dark background '#101418'"),
             _any("theme"), False),
            (lambda s: LineField("Preset style", "stylize", s, placeholder="3 gray"),
             _any("stylize"), False),
            (lambda s: SwitchField("Interactive", "interactive", "Interactive HTML", s,
                                   placeholder="search, page 25"), _any("interactive"), False),
            (lambda s: LineField("Locale", "locale", s, placeholder="de-CH"),
             _any("locale"), False),
            (lambda s: LineField("Great Tables", "gt", s, more=s is None,
                                 placeholder="gt.tab_options(table_font_size='12px')"),
             _any("gt"), True),
        ]
    if isinstance(part, tuple) and part[0] == "labels":
        c = part[1]
        return [
            (lambda _: EntryField("Label", "label", "labels", c, steps, placeholder=c),
             lambda s: s.kind == "label" and c in s.params["labels"], False),
            (lambda _: EntryField("Width", "width", "widths", c, steps,
                                  placeholder="120px or 30%"),
             lambda s: s.kind == "width" and c in s.params["widths"], False),
            (lambda _: HideField(c, steps), _kind("hide", c), False),
            (lambda s: SwitchField("Rotate", "rotate", "Rotate the label", s, column=c,
                                   placeholder="down align center"), _kind("rotate", c), False),
            (lambda s: LineField("Style", "style", s, column=c, more=s is None,
                                 fixed={"on": "labels"}, placeholder="bold, color 'navy'"),
             _style("labels", c), True),
        ]
    if isinstance(part, tuple) and part[0] == "body":
        c = part[1]
        return [
            (lambda s: FormatField(c, schema[c], s), _kind("format", c), False),
            (lambda s: ChoiceField("Align", "align", ("left", "center", "right", "decimal"), s,
                                   column=c), _kind("align", c), False),
            (lambda s: LineField("Color", "color", s, column=c,
                                 placeholder="palette 'red', 'white', 'green' domain -1, 1"),
             _kind("color", c), False),
            (lambda s: TextField("Missing values", "missing", "text", s, column=c,
                                 placeholder="—"), _kind("missing", c), False),
            (lambda s: LineField("Substitute", "substitute", s, column=c, more=s is None,
                                 placeholder="small 0.001"), _kind("substitute", c), True),
            (lambda s: LineField("Style", "style", s, column=c, more=s is None,
                                 placeholder=f"bold where {_column(c)} > 0"),
             _style("body", c), True),
            (lambda s: LineField("Highlight", "highlight", s, column=c, more=s is None,
                                 placeholder="fill 'mistyrose' when < 0"),
             _kind("highlight", c), True),
        ]
    return []


def part_steps(part: Any, steps: list[TableStep], schema: pl.Schema) -> list[TableStep]:
    """The (enabled) steps a part's fields write."""
    tests = [mine for _, mine, _ in specs(part, schema)]
    return [s for s in steps if s.enabled and any(mine(s) for mine in tests)]


def fields(part: Any, steps: list[TableStep], schema: pl.Schema) -> list[Field]:
    """A part's fields, each with its step: a field for each step of a kind there can be
    more of, and a blank one for another."""
    made: list[Field] = []
    for field, mine, more in specs(part, schema, steps):
        found = [s for s in steps if s.enabled and mine(s)]
        if more:
            made += [field(s) for s in found] + [field(None)]
        else:
            made.append(field(found[-1] if found else None))
    return made


class Form(VerticalScroll, can_focus=False):
    """A part's form (Tab goes from the parts to its first field, not to it)."""


class Preview(VerticalScroll):
    """The designer's table, whose image is fitted to it again when its width changes."""

    def on_resize(self) -> None:
        if isinstance(self.screen, TableDesigner):
            self.screen._show_image()


class TableDesigner(ModalScreen[list[TableStep] | None]):
    """The table designer (see the module): the parts, a part's form, and the table."""

    BINDINGS = [
        Binding("escape", "leave", "Cancel"),
        Binding("ctrl+s", "apply", "Apply", priority=True),
        Binding("ctrl+t", "image", "Image or text", priority=True),
        Binding("ctrl+g", "suggest", "Suggest formats", priority=True),
    ]

    DEFAULT_CSS = """
    TableDesigner { background: $background; }
    TableDesigner > Vertical {
        border: thick $accent; border-title-color: $accent; border-title-style: bold;
        background: $surface;
    }
    TableDesigner #designer-body { height: 1fr; }
    TableDesigner #designer-parts {
        width: 24; height: 100%; background: $panel; border: none; padding: 0 1;
    }
    TableDesigner #designer-form { width: 46; height: 100%; padding: 0 1; }
    TableDesigner #designer-what { color: $text-muted; margin-bottom: 1; }
    TableDesigner #designer-code { text-wrap: nowrap; width: auto; }
    TableDesigner #designer-body.-code #designer-form { width: 1fr; overflow-x: auto; }
    TableDesigner #designer-body.-code #designer-right { display: none; }
    TableDesigner #designer-right {
        width: 1fr; height: 100%; border-left: tall $panel-lighten-1; background: $panel;
    }
    TableDesigner #designer-preview { height: 1fr; overflow-x: auto; padding: 0 1; }
    TableDesigner #designer-preview-title { text-style: bold; color: $accent; padding: 0 1; }
    TableDesigner #designer-table { width: auto; text-wrap: nowrap; }
    TableDesigner #designer-table.-error { width: 1fr; color: $error; text-wrap: wrap; }
    TableDesigner #designer-keys { dock: bottom; height: auto; color: $text-muted; padding: 0 1; }
    """

    #: Rows of the data the designer's table is drawn from
    ROWS = 20
    #: The keys, on the parts and in a form
    PARTS_KEYS = ["↑↓ the parts", "⏎ its form", "Ctrl+G formats", "Ctrl+S apply", "Esc leave"]
    FORM_KEYS = ["Tab or ⏎ the next field", "Esc the parts", "Ctrl+G formats", "Ctrl+S apply"]
    #: The key for the table as an image or in text, where the terminal shows images
    IMAGE_KEY = "Ctrl+T image or text"

    def __init__(
        self,
        sheet: str,
        frame: pl.DataFrame,
        steps: list[TableStep],
        *,
        column: str | None = None,
    ) -> None:
        """`frame`: the sheet's first rows (the table's drawn from them); `steps`: its table
        steps (the designer changes copies); `column`: the column to start on."""
        super().__init__()
        self.sheet = sheet
        self.frame = frame.head(self.ROWS)
        self.schema = frame.schema
        self.steps = copy.deepcopy(steps)
        self._before = self._lines(self.steps)
        self._start = ("body", column) if column in self.schema else "header"
        self.part: Any = None
        self._generation = 0
        self._plain = ""  # (The table as drawn, in plain text, to find a column in it)
        #: Whether the table's drawn as an image (else in text), the image, and why it
        #: couldn't be drawn (if it couldn't: in text, then, till Ctrl+T tries again)
        self.image = False
        self._png: bytes | None = None
        self._image_problem: str | None = None
        #: The formats suggested (Ctrl+G), by their steps' ids, and why each was
        self._suggested: dict[str, str] = {}

    @staticmethod
    def _lines(steps: list[TableStep]) -> list[tuple[str, str, bool]]:
        return [(s.kind, repr(s.params), s.enabled) for s in steps]

    @property
    def changed(self) -> bool:
        return self._lines(self.steps) != self._before

    def compose(self) -> ComposeResult:
        dialog = Vertical()
        dialog.border_title = f"Design the table · {self.sheet}"
        with dialog:
            with Horizontal(id="designer-body"):
                yield Tree("The table", id="designer-parts")
                with Form(id="designer-form"):
                    yield Static("", id="designer-what")
                with Vertical(id="designer-right"):
                    yield Static("The table", id="designer-preview-title")
                    with Preview(id="designer-preview"):
                        yield Static("", id="designer-table")
            yield KeyHints(self._keys(self.PARTS_KEYS), id="designer-keys")

    def _keys(self, keys: list[str]) -> list[str]:
        return [*keys, self.IMAGE_KEY] if getattr(self.app, "images", None) else keys

    async def on_mount(self) -> None:
        shown_as_image = getattr(self.app, "_table_image", None)  # (As the table panel does)
        self.image = bool(shown_as_image and shown_as_image())
        tree = self.query_one(Tree)
        tree.show_root, tree.auto_expand = False, False
        tree.root.expand()
        start = None
        for key, name, _ in PARTS:
            if key not in ("labels", "body"):
                node = tree.root.add_leaf(name, data=key)
            else:
                node = tree.root.add(name, data=key, expand=key == "body")
                for column in self.schema.names():
                    child = node.add_leaf(column, data=(key, column))
                    if (key, column) == self._start:
                        start = child
            if key == self._start:
                start = node
        self._label_parts()
        tree.focus()
        if start is not None:
            shown: list[TreeNode[Any]] = []  # (The tree's lines, which move_cursor wants)

            def walk(node: TreeNode[Any]) -> None:
                for child in node.children:
                    shown.append(child)
                    if child.is_expanded:
                        walk(child)

            walk(tree.root)
            tree.move_cursor_to_line(shown.index(start))
        await self.show_part(self._start)
        self._rebuild()

    # -- the parts --------------------------------------------------------------------

    def _label_parts(self) -> None:
        """Each part's name, with how many steps make it."""
        tree = self.query_one(Tree)

        def label(node: TreeNode[Any]) -> None:
            name = node.data[1] if isinstance(node.data, tuple) else dict(
                (k, n) for k, n, _ in PARTS
            )[node.data]
            ids = {s.id for s in part_steps(node.data, self.steps, self.schema)}
            if node.data in ("labels", "body"):
                for column in self.schema.names():
                    ids |= {s.id for s in part_steps((node.data, column), self.steps, self.schema)}
            count = len(ids)
            node.set_label(Text.assemble(name, (f" {count}", "dim") if count else ""))
            for child in node.children:
                label(child)

        for node in tree.root.children:
            label(node)

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        """⏎ on a part: its form."""
        event.stop()
        fields = self.query(Field)
        if fields:
            fields.first().focus_first()

    def on_descendant_focus(self) -> None:
        tree = self.query_one(Tree)
        keys = self.PARTS_KEYS if self.focused is tree else self.FORM_KEYS
        self.query_one("#designer-keys", KeyHints).set_hints(self._keys(keys))

    async def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        event.stop()
        if event.node.data is not None and event.node.data != self.part:
            await self.show_part(event.node.data)

    async def show_part(self, part: Any, focus: int | None = None) -> None:
        """Show a part's form (and focus its field `focus`, if given)."""
        self.part = part
        form = self.query_one("#designer-form", Form)
        await form.remove_children(".field, #designer-code")
        what = self.query_one("#designer-what", Static)
        self.query_one("#designer-body").set_class(part == "code", "-code")  # (As wide as it is)
        if part == "code":
            what.update("The table's Great Tables code, in Python and in R")
            await form.mount(Static(self._code(), id="designer-code", markup=False))
            return
        if isinstance(part, tuple):
            where = "label" if part[0] == "labels" else "cells"
            what.update(Text(f"{part[1]}'s {where}: {self.schema[part[1]]}"))
        else:
            what.update(next(w for k, _, w in PARTS if k == part))
        made = fields(part, self.steps, self.schema)
        for field in made:
            field.suggested = self._suggested.get(field.step_id or "")
        await form.mount_all(made)
        if focus is not None and focus < len(made):
            made[focus].focus_first()
        self.call_after_refresh(self._follow)

    def _code(self) -> Text:
        imports, lines = python_table(self.steps, schema=self.schema)
        r = r_table(self.steps)
        return Text("\n".join([*imports, "", *lines, "", "# In R", *r]))

    # -- the fields -------------------------------------------------------------------

    @on(Input.Changed)
    @on(Select.Changed)
    @on(Checkbox.Changed)
    def _field_changed(self, event: Input.Changed | Select.Changed | Checkbox.Changed) -> None:
        event.stop()
        try:
            field = event.control.query_ancestor(Field)
        except Exception:
            return
        before, step_id = self._lines(self.steps), field.step_id
        try:
            self.steps = field.write(self.steps, self.schema)
        except (StepError, ValueError) as e:
            field.show(None, _first_line(e))
            return
        if self._lines(self.steps) != before:  # (Changed: it's the person's, not suggested)
            self._suggested.pop(step_id or "", None)
            field.suggested = None
        field.show(field.current(self.steps))
        if self._lines(self.steps) != before:
            self._label_parts()
            self._rebuild()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """⏎: the next field (after a field for another step, now with one: a field for
        another still)."""
        event.stop()
        try:
            field = event.control.query_ancestor(Field)
        except Exception:
            return
        if field.more and field.step_id is not None:
            await self.show_part(self.part, focus=list(self.query(Field)).index(field) + 1)
        else:
            self.focus_next()

    async def action_suggest(self) -> None:
        """Ctrl+G: formats for the columns without one, suggested from their types, names,
        and values (on the sheet's first rows), each in its column's Format field."""
        found = suggest_formats(self.frame, self.steps)
        if not found:
            self.notify("No formats to suggest: each column has one, or is best as it is")
            return
        for suggested in found:
            self.steps.append(suggested.step)
            self._suggested[suggested.step.id] = suggested.why
        shown = list(self.query(Field))
        at = next((n for n, f in enumerate(shown) if f.has_focus_within), None)
        await self.show_part(self.part, focus=at)  # (Its fields, with the formats)
        self._label_parts()
        self._rebuild()
        said = [f"{f.column} ({f.step.params['as']})" for f in found]
        if len(said) > 6:
            said = [*said[:5], f"and {len(said) - 5} more"]
        self.notify(
            f"Suggested formats: {', '.join(said)}. Ctrl+S applies them (a column's Format "
            "field changes or clears its own)",
            timeout=10,
        )

    # -- the table --------------------------------------------------------------------

    def _rebuild(self) -> None:
        self._generation += 1
        self._draw(self._generation, list(self.steps), self.image)

    @work(thread=True, exclusive=True, group="designer", exit_on_error=False)
    def _draw(self, generation: int, steps: list[TableStep], image: bool = False) -> None:
        """Make the table, and draw it in text, and as a PNG, with `image` (in Chrome,
        here, so the designer doesn't wait: the table's last image, or its text, shows
        till it's drawn)."""
        from textual.worker import get_current_worker

        from ...core.renderers import render, table_text

        table = None
        try:
            table = build_table(self.frame, steps)
            text, error = table_text(table, color=True), None
        except Exception as e:  # (A step's error, or the data's)
            text, error = None, _first_line(e)
        if table is None or not image or self._png is None:
            self.app.call_from_thread(self._drawn, generation, text, error)
        if table is None or not image or get_current_worker().is_cancelled:
            return  # (Drawn for a table that's changed since: the next draws it)
        png, problem = None, None
        try:
            png = render(table, "png")
        except Exception as e:  # (There's no Chrome, say, or it didn't start)
            problem = str(e) or type(e).__name__
        self.app.call_from_thread(self._drawn, generation, text, error, png, problem)

    def _drawn(
        self,
        generation: int,
        text: str | None,
        error: str | None,
        png: bytes | None = None,
        problem: str | None = None,
    ) -> None:
        if problem is not None and self._image_problem is None:
            self._image_problem, self.image = problem, False
            self.notify(f"The table is in text: {problem}", severity="warning", timeout=10)
        if generation != self._generation:
            return
        shown = self.query_one("#designer-table", Static)
        shown.set_class(error is not None, "-error")
        table = Text(error) if error is not None else Text.from_ansi(text or "")
        shown.update(table)
        self._plain = "" if error is not None else table.plain
        self._png = png if error is None else None
        self._show_image()
        rows = self.frame.height
        title = f"The table · its first {rows} rows" if rows == self.ROWS else "The table"
        self.query_one("#designer-preview-title", Static).update(title)
        if self.part == "code":
            self.query_one("#designer-code", Static).update(self._code())
        self.call_after_refresh(self._follow)

    def _show_image(self) -> None:
        """Show the table's image, to fit the preview's width, in place of its text (or
        its text, with no image)."""
        from .images import show_png

        preview = self.query_one("#designer-preview", Preview)
        room = preview.scrollable_content_region.width if self._png is not None else 0
        self.query_one("#designer-table", Static).display = not room
        show_png(preview, self._png, room, "designer-image")

    def action_image(self) -> None:
        """Ctrl+T: the table as an image (a PNG of it, as it's published) or in text."""
        if not getattr(self.app, "images", None):
            self.notify(
                "This terminal doesn't show images, so the table is in text "
                "(SWEET_IMAGES=sixel or tgp says it does)",
                severity="warning",
            )
            return
        self.image = not (self.image and self._image_problem is None)
        self._image_problem = None
        if not self.image:
            self._png = None
        self.notify(f"The designer shows the table {'as an image' if self.image else 'in text'}")
        self._rebuild()

    def _follow(self) -> None:
        """Scroll the table sideways to the column whose part it is (or to its left edge,
        for the other parts), so a change to it is in view."""
        if self.part == "code" or self._png is not None:
            return
        preview = self.query_one("#designer-preview", VerticalScroll)
        if not isinstance(self.part, tuple):
            preview.scroll_to(x=0, animate=False)
            return
        column = self.part[1]
        label = column
        for step in self.steps:
            if step.kind == "label" and step.enabled and column in step.params["labels"]:
                label = step.params["labels"][column]
        for line in self._plain.splitlines():  # (Its first cell of the label: its head)
            x = 0
            for cell in line.split("│"):
                if cell.strip() == label:  # (From its left border to its right one)
                    width = preview.scrollable_content_region.width
                    start, end = max(0, x - 1), x + cell_len(cell) + 1
                    if start < preview.scroll_x:
                        preview.scroll_to(x=start, animate=False)
                    elif end > preview.scroll_x + width:
                        preview.scroll_to(x=end - width, animate=False)
                    return
                x += cell_len(cell) + 1

    # -- leaving ----------------------------------------------------------------------

    def action_apply(self) -> None:
        problems = [f for f in self.query(Field) if f.problem]
        if problems:
            self.notify(
                f"{problems[0].field_name}: {problems[0].problem} (mend it, or clear it)",
                severity="error",
                timeout=8,
            )
            problems[0].focus_first()
            return
        if not self.changed:
            self.dismiss(None)
            return
        try:
            check_table(self.frame, self.steps)
        except StepError as e:
            self.notify(_first_line(e), severity="error", timeout=8)
            return
        self.dismiss(self.steps)

    def action_leave(self) -> None:
        """Esc: from a form, back to the parts; from the parts, leave (asking first, if
        there are changes)."""
        tree = self.query_one(Tree)
        if self.focused is not tree:
            tree.focus()
            return
        if not self.changed:
            self.dismiss(None)
            return

        def done(leave: bool | None) -> None:
            if leave:
                self.dismiss(None)

        self.app.push_screen(
            ConfirmScreen("Leave the designer, and the table as it was?", "Leave"), done
        )


__all__ = ["PARTS", "TableDesigner", "fields", "part_steps", "specs"]
