"""Forms for steps that change values: change type (cast), fill nulls, and dedupe; and the
pivot builder, which makes a new sheet.

Each form builds a step from a few choices and previews it before closing, so a step
that fails (a strict cast meeting text it can't read, say) shows its error in the form.
The form returns the step and its preview (a `TableDiff`), which the app shows to be
accepted or rejected. (The pivot builder's "preview" makes the sheet, and is its name.)
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from typing import Any

import polars as pl
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import DescendantFocus
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    OptionList,
    RadioButton,
    RadioSet,
    Static,
)
from textual.widgets.option_list import Option

from ...core.steps import (
    Step,
    StepError,
    cast_expr,
    dtype_name,
    number_text,
    text_formats,
    typed_value,
)
from ...core.text_form import parse_step, step_line
from .data_view import short_type

#: Types a column can be changed to, with what each holds
CAST_TYPES = [
    ("String", "text"),
    ("Int64", "whole numbers"),
    ("Float64", "decimal numbers"),
    ("Boolean", "true/false (text like yes/no and 1/0 too)"),
    ("Date", "dates (text like 2026-12-16)"),
    ("Datetime", "dates and times (text like 2026-12-16 09:30)"),
    ("Time", "times of day (text like 09:30:00)"),
    ("Categorical", "text from a small set of values"),
]


#: The types a cast reads text as in a format (`01/13/2024` as `%m/%d/%Y`)
TEMPORAL_TYPES = ("Date", "Datetime", "Time")


def suggest_type(sample: pl.Series) -> str | None:
    """The narrowest type all of a text sample reads as (None if it's just text): dates and
    times in a format a cast can be given, too (see `text_formats`)."""
    values = sample.drop_nulls()
    if values.dtype != pl.String or values.len() == 0:
        return None
    frame = values.to_frame("v")
    for name in ("Int64", "Float64", "Boolean", "Date", "Datetime", "Time"):
        try:
            frame.select(cast_expr(pl.col("v"), pl.String, getattr(pl, name)))
        except Exception:
            if name in TEMPORAL_TYPES and text_formats([values], name):
                return name
            continue
        return name
    return None


def _reading(value: Any) -> str:
    """A date or a time as a form shows it read: 2 Jan 2024, 2 Jan 2024 21:30, or 21:30."""
    if isinstance(value, dt.datetime):
        return f"{value.day} {value:%b %Y %H:%M}"
    if isinstance(value, dt.date):
        return f"{value.day} {value:%b %Y}"
    return f"{value:%H:%M}"


def read_as(samples: list[pl.Series], target: str) -> list[tuple[str, str]]:
    """The formats text `samples` read as `target` (a date or a time) in, when it takes one
    (see `text_formats`), each with how it reads a value, as `01/02/2024 is 2 Jan 2024`: the
    first value the formats read differently, if there are two or more. Empty if the cast
    reads them without a format, or none reads them."""
    formats = [f for f in text_formats(samples, target) if f is not None]
    text = next((s.drop_nulls() for s in samples if s.dtype == pl.String), None)
    if not formats or text is None:
        return []
    dtype = getattr(pl, target)
    read = [
        text.to_frame("v").select(cast_expr(pl.col("v"), pl.String, dtype, format=f))["v"]
        for f in formats
    ]
    # (The first value the formats disagree on, else the first)
    at = next((i for i in range(text.len()) if len({r[i] for r in read}) > 1), 0)
    return [(f, f"{text[at]} is {_reading(r[at])}") for f, r in zip(formats, read)]


def suggest_numbers(sample: pl.Series) -> str | None:
    """Int64 or Float64 if all of a text sample is numbers in text (as "$1,234.50", "12%",
    or "1,234 kg"), with little else in it; else None."""
    values = sample.drop_nulls()
    if values.dtype != pl.String or values.len() == 0:
        return None
    v = pl.col("v")
    # (A few characters besides the number, as a currency or a unit, and no more)
    found = number_text(v).is_not_null() & (v.str.replace_all(r"[\d,.\s]", "").str.len_chars() <= 3)
    frame = values.to_frame("v")
    if not frame.select(found.all()).item():
        return None
    for name in ("Int64", "Float64"):
        try:
            frame.select(cast_expr(v, pl.String, getattr(pl, name), numbers=True))
        except Exception:
            continue
        return name
    return None


def suggest_cast(samples: list[pl.Series]) -> tuple[str | None, bool]:
    """The type text columns' samples all read as, and whether as numbers in text (see
    `suggest_type` and `suggest_numbers`): Int64 and Float64 columns together read as
    Float64. (None, False) if any is just text, or they don't agree."""
    guesses = []
    for sample in samples:
        if (name := suggest_type(sample)) is not None:
            guesses.append((name, False))
        elif (name := suggest_numbers(sample)) is not None:
            guesses.append((name, True))
        else:
            return None, False
    names = {name for name, _ in guesses}
    numbers = any(numbers for _, numbers in guesses)
    if names and names <= {"Int64", "Float64"}:
        return ("Float64" if "Float64" in names else "Int64"), numbers
    if len(names) == 1 and not numbers:
        return names.pop(), False
    return None, False


def _subject(columns: list[str]) -> str:
    """What a form's title says it works on: the column, or how many."""
    return columns[0] if len(columns) == 1 else f"{len(columns)} columns"


def _first_line(error: Exception) -> str:
    """What went wrong, without the step (the form says what it is)."""
    first = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    return re.sub(r"^(?:Table )?[Ss]tep '.*?' failed: ", "", first)


class StepForm(ModalScreen[tuple[Step, Any] | None]):
    """A dialog that builds a step and previews it. ⏎ (or Ctrl+S) previews; Esc cancels."""

    #: The submit button's label
    SUBMIT = "Preview"

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancel"),
        Binding("ctrl+s", "submit", "Preview", priority=True),
    ]

    #: Below 24 lines, the screen has the class "-short": lists lose their top and bottom
    #: borders
    VERTICAL_BREAKPOINTS = [(0, "-short"), (24, "-tall")]

    DEFAULT_CSS = """
    StepForm { align: center middle; }
    StepForm > Vertical {
        width: 64; max-width: 100%; height: auto; max-height: 100%;
        border: thick $accent; border-title-color: $accent; border-title-style: bold;
        background: $surface; padding: 0 1;
    }
    StepForm #form-fields { height: auto; max-height: 100%; }
    StepForm #form-foot { dock: bottom; height: auto; }
    StepForm .hint { width: 100%; color: $text-muted; }
    StepForm .section { margin-top: 1; }
    StepForm OptionList {
        height: auto; max-height: 10; border: none; padding: 0; background: $surface;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    StepForm.-short OptionList { border: none; border-left: tall $border-blurred; }
    StepForm.-short OptionList:focus { border: none; border-left: tall $border; }
    StepForm Input { background: $boost; }
    StepForm RadioSet { layout: horizontal; width: auto; background: $surface; }
    StepForm RadioSet > RadioButton { width: auto; margin-right: 3; }
    StepForm Checkbox { background: $surface; text-wrap: nowrap; text-overflow: ellipsis; }
    StepForm #form-error { color: $error; height: auto; margin-top: 1; }
    StepForm #form-buttons { height: auto; align-horizontal: right; margin-top: 1; }
    StepForm Button { margin-left: 2; min-width: 10; }
    StepForm #form-cancel { background: $panel-lighten-1; }
    """

    def __init__(self, title: str, preview: Callable[[Step], Any]) -> None:
        super().__init__()
        self._title = title
        self._preview = preview

    def compose(self) -> ComposeResult:
        dialog = Vertical()
        dialog.border_title = self._title
        with dialog:
            # The fields scroll if the screen is too short for them; the buttons stay
            with VerticalScroll(id="form-fields", can_focus=False):
                yield from self.fields()
            with Vertical(id="form-foot"):
                yield Static("", id="form-error")
                with Horizontal(id="form-buttons"):
                    yield Button("Cancel", id="form-cancel", compact=True)
                    yield Button(
                        f"{self.SUBMIT} (⏎)", variant="primary", id="form-preview", compact=True
                    )

    def fields(self) -> ComposeResult:
        """The form's own widgets."""
        yield from ()

    def build(self) -> Step:
        """The step the form describes (raise StepError to show a problem)."""
        raise NotImplementedError

    def on_mount(self) -> None:
        self.query_one("#form-error").display = False
        for options in self.query(OptionList):
            if options.highlighted is None:
                options.action_first()
        self.query_one("Input, OptionList").focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.action_submit()

    @on(Checkbox.Changed)
    @on(Input.Changed)
    @on(OptionList.OptionHighlighted)
    @on(RadioSet.Changed)
    def _hide_error(self) -> None:
        """Hide the last error once the form changes, as it may not apply now."""
        self.query_one("#form-error").display = False

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "form-cancel":
            self.dismiss(None)
        else:
            self.action_submit()

    def action_submit(self) -> None:
        try:
            step = self.build()
            step.validate()
            diff = self._preview(step)
        except (StepError, ValueError) as e:
            self.show_error(e)
            return
        self.dismiss((step, diff))

    def show_error(self, error: Exception) -> None:
        shown = self.query_one("#form-error", Static)
        # Polars' messages go on with advice; the first line says what went wrong
        shown.update(Text(_first_line(error)))
        shown.display = True


class CastForm(StepForm):
    """Change the type of one or more columns."""

    def __init__(
        self,
        columns: list[str],
        dtypes: list[pl.DataType],
        preview: Callable[[Step], Any],
        *,
        suggestion: str | None = None,
        numbers: bool = False,
        samples: list[pl.Series] | None = None,
    ) -> None:
        """`suggestion` is the type the values look like, and `numbers` says they're
        numbers in text (so the form starts with "Numbers in text" ticked). `samples`, the
        columns' first values, say the format a date or a time in text is in (`%m/%d/%Y`):
        a type they read as two ways in (`01/02/2024`) is offered once for each."""
        super().__init__(f"Change type: {_subject(columns)}", preview)
        self._columns = columns
        self._current = {dtype_name(d) for d in dtypes}
        self._dtypes = dtypes
        self._suggestion = suggestion
        self._numbers = numbers
        self._samples = samples or []
        text = [s for s, d in zip(self._samples, dtypes) if d == pl.String]
        self._read_as = {name: read_as(text, name) for name in TEMPORAL_TYPES} if text else {}
        #: Each option's type and format (an option for each format a type reads them in)
        self._options: dict[str, tuple[str, str | None]] = {}

    def fields(self) -> ComposeResult:
        if len(self._columns) == 1:
            now = f"{self._columns[0]} is {short_type(self._dtypes[0])} now"
        else:
            now = ", ".join(f"{c} ({short_type(d)})" for c, d in zip(self._columns, self._dtypes))
        whose = "its" if len(self._columns) == 1 else "their"
        ways = len(self._read_as.get(self._suggestion or "", []))
        if self._suggestion and self._numbers:
            now += f" · {whose} values look like numbers in text ({self._suggestion})"
        elif self._suggestion and ways > 1:
            said = {2: "two", 3: "three"}.get(ways, str(ways))
            now += f" · {whose} values look like {self._suggestion}, read {said} ways: pick one"
        elif self._suggestion:
            now += f" · {whose} values look like {self._suggestion}"
        yield Label(now, classes="hint")
        options = []
        for name, about in CAST_TYPES:
            current = self._current == {name}
            ways = self._read_as.get(name) or [(None, about)]
            for fmt, reads in ways:
                # (`Date`, or `Date %d/%m/%Y` for a second format)
                key = name if fmt == ways[0][0] else f"{name} {fmt}"
                self._options[key] = (name, fmt)
                label = Text.assemble((f"{name:<12}", "bold"), (reads, "dim"))
                if fmt is not None:
                    label.append(f"  as {fmt}", "dim italic")
                if current:
                    label.append("  (now)", "dim italic")
                options.append(Option(label, id=key, disabled=current))
        yield OptionList(*options, id="cast-types", classes="section")
        yield Checkbox(
            "Numbers in text: read $1,234.50 as 1234.5, 12% as 12",
            self._numbers,
            id="cast-numbers",
            compact=True,
        )
        yield Checkbox(
            "Strict: stop if a value doesn't fit (else it's null)",
            True,
            id="cast-strict",
            compact=True,
        )

    def on_mount(self) -> None:
        types = self.query_one("#cast-types", OptionList)
        names = [name for name, _ in CAST_TYPES]
        start = self._suggestion if self._suggestion in names else None
        if start is None:
            start = next(n for n in ("String", "Float64", "Int64") if self._current != {n})
        types.highlighted = list(self._options).index(start)
        self._show_numbers(start)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self._show_numbers(self._options[event.option.id][0])

    def _show_numbers(self, target: str | None) -> None:
        """Offer "Numbers in text" for text columns changing to a number."""
        text = any(d == pl.String for d in self._dtypes)
        self.query_one("#cast-numbers").display = text and target in ("Int64", "Float64")

    def _target(self) -> tuple[str, str | None]:
        """The type picked, and the format its text is read in (None for a cast's own)."""
        types = self.query_one("#cast-types", OptionList)
        if types.highlighted is None:
            raise StepError("Pick a type")
        return self._options[types.get_option_at_index(types.highlighted).id]

    def build(self) -> Step:
        target, fmt = self._target()
        params: dict[str, Any] = {"columns": {c: target for c in self._columns}}
        if fmt is not None:
            text = [c for c, d in zip(self._columns, self._dtypes) if d == pl.String]
            params["formats"] = dict.fromkeys(text, fmt)
        numbers = self.query_one("#cast-numbers", Checkbox)
        if numbers.display and numbers.value:
            params["numbers"] = True
        if not self.query_one("#cast-strict", Checkbox).value:
            params["strict"] = False
        return Step("cast", params)

    def show_error(self, error: Exception) -> None:
        super().show_error(error)
        numbers = self.query_one("#cast-numbers", Checkbox)
        first = _first_line(error)
        # (As "'$1,234' in amount doesn't fit Int64": a value with a number in it)
        misfit = re.search(r"'([^']*)' in .* doesn't fit", first)
        if misfit is None:
            return
        hints = []
        if numbers.display and not numbers.value and re.search(r"\d", misfit[1]):
            hints.append("Tick “Numbers in text” to read the number in each value")
        else:
            fits = self._fits()
            if fits is not None:
                hints.append(f"They fit {fits}")
            # (Not where it'd make every value null, as `$59.00` as a whole number)
            if self.query_one("#cast-strict", Checkbox).value and not self._empties():
                hints.append("Untick “Strict” to make the values that don't fit null")
        if hints:
            self.query_one("#form-error", Static).update(Text("\n".join([first, *hints])))

    def _fits(self) -> str | None:
        """Another type the text columns' first values all read as (see `suggest_cast`),
        with "Numbers in text" if it takes that and it isn't ticked: for a cast that failed."""
        if not self._samples or any(d != pl.String for d in self._dtypes):
            return None
        target, _ = self._target()
        name, numbers = suggest_cast(self._samples)
        if name is None or name == target or name in self._current:
            return None
        ticked = self.query_one("#cast-numbers", Checkbox).value
        return f"{name}, with “Numbers in text”" if numbers and not ticked else name

    def _empties(self) -> bool:
        """Whether the cast, not strict, makes each of the columns' first values null (that
        isn't null already), so that unticking “Strict” leaves nothing."""
        if not self._samples:
            return False
        step = self.build()
        target = step.params["columns"][self._columns[0]]
        formats = step.params.get("formats") or {}
        for column, sample, dtype in zip(self._columns, self._samples, self._dtypes):
            options = {"numbers": step.params.get("numbers", False), "format": formats.get(column)}
            try:
                cast = sample.to_frame("v").select(
                    cast_expr(pl.col("v"), dtype, getattr(pl, target), strict=False, **options)
                )["v"]
            except pl.exceptions.PolarsError:
                return False
            if (cast.is_not_null() & sample.is_not_null()).any():
                return False
        return True


class FillForm(StepForm):
    """Fill nulls with a value, or from the row above (down) or below (up)."""

    def __init__(
        self,
        columns: list[str],
        dtypes: list[pl.DataType],
        preview: Callable[[Step], Any],
        *,
        sort: list[tuple[str, bool]] | None = None,
        nulls: int | None = None,
    ) -> None:
        super().__init__(f"Fill nulls: {_subject(columns)}", preview)
        self._columns = columns
        self._dtypes = dtypes
        self._sort = sort or []
        self._nulls = nulls
        self._choice = "value"

    def fields(self) -> ComposeResult:
        if self._nulls is not None:
            nulls = f"{self._nulls:,} null{'s' if self._nulls != 1 else ''}"
            yield Label(f"{nulls} in {self._columns[0]}", classes="hint")
        yield Label("Fill with a value", classes="section")
        yield Input(placeholder="Type a value, then ⏎", id="fill-value", compact=True)
        yield Label("Or fill from the next row with a value", classes="section")
        down = Text.assemble(("Down  ", "bold"), ("each null takes the value above it", "dim"))
        up = Text.assemble(("Up    ", "bold"), ("each null takes the value below it", "dim"))
        yield OptionList(Option(down, id="down"), Option(up, id="up"), id="fill-strategy")
        if self._sort:
            order = ", ".join(f"{c} {'↓' if d else '↑'}" for c, d in self._sort)
            yield Label(f"Above and below as the view is sorted ({order})", classes="hint")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        if isinstance(event.widget, Input):
            self._choice = "value"
        elif isinstance(event.widget, OptionList):
            self._choice = self._highlighted_strategy()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.has_focus:
            self._choice = event.option.id or "down"

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        # (Textual then calls StepForm's handler, which submits)
        self._choice = event.option.id or "down"

    def _highlighted_strategy(self) -> str:
        options = self.query_one("#fill-strategy", OptionList)
        index = options.highlighted if options.highlighted is not None else 0
        return options.get_option_at_index(index).id or "down"

    def build(self) -> Step:
        params: dict[str, Any] = {"columns": list(self._columns)}
        if self._choice == "value":
            text = self.query_one("#fill-value", Input).value
            if not text.strip():
                raise StepError("Type a value to fill with (or pick down or up)")
            dtypes = {str(d) for d in self._dtypes}
            if len(dtypes) == 1:
                params["value"] = typed_value(text, self._dtypes[0])
                params["dtype"] = dtypes.pop()
            else:
                params["value"] = text  # Read as each column's type
            return Step("fill", params)
        params["strategy"] = self._choice
        if self._sort:
            params["order_by"] = [c for c, _ in self._sort]
            params["descending"] = [d for _, d in self._sort]
        return Step("fill", params)


class DedupeForm(StepForm):
    """Remove duplicate rows, matching on every column or the selected ones."""

    DEFAULT_CSS = """
    DedupeForm #dedupe-keep-row { height: auto; }
    """

    def __init__(self, columns: list[str], preview: Callable[[Step], Any]) -> None:
        super().__init__("Remove duplicate rows", preview)
        self._columns = columns

    def fields(self) -> ComposeResult:
        yield Label("Rows are duplicates when they match on", classes="hint")
        shown = ", ".join(self._columns[:6]) + (" …" if len(self._columns) > 6 else "")
        selected = f"just {shown}" if len(self._columns) == 1 else f"the selected columns: {shown}"
        yield OptionList(
            Option(Text("every column", "bold"), id="all"),
            Option(Text(selected, "bold"), id="selected"),
            id="dedupe-on",
        )
        with Horizontal(classes="section", id="dedupe-keep-row"):
            yield Label("Keep the  ")
            with RadioSet(id="dedupe-keep", compact=True):
                yield RadioButton("first", value=True, name="first")
                yield RadioButton("last", name="last")
        yield Label("of each set of duplicates, in the data's order", classes="hint")

    def build(self) -> Step:
        on = self.query_one("#dedupe-on", OptionList)
        keep = self.query_one("#dedupe-keep", RadioSet).pressed_button
        params: dict[str, Any] = {"keep": keep.name if keep is not None else "first"}
        if on.highlighted is not None and on.get_option_at_index(on.highlighted).id == "selected":
            params = {"columns": list(self._columns), **params}
        return Step("dedupe", params)


class PivotForm(StepForm):
    """Pivot the sheet into a new sheet: a row for each value of some columns, a column for
    each value of another, and in each cell the values of a third that land there, combined
    (or the rows that do, counted)."""

    SUBMIT = "Make sheet"

    DEFAULT_CSS = """
    PivotForm #pivot-lists { height: auto; }
    PivotForm #pivot-lists > Vertical { width: 1fr; height: auto; margin-right: 1; }
    PivotForm #pivot-lists Label { text-style: bold; }
    PivotForm #pivot-line { margin-top: 1; color: $text-muted; }
    """

    #: How the values landing in a cell can combine (the first is the default)
    AGGS = ("sum", "mean", "min", "max", "median", "count", "first", "last")

    def __init__(
        self,
        sheet: str,
        columns: list[str],
        make: Callable[[Step], Any],
        *,
        on: str,
        rows: list[str] | None = None,
    ) -> None:
        """`on` is the column whose values start as the columns (the cursor's), and `rows`
        those whose values start as the rows (the other selected columns)."""
        super().__init__(f"Pivot {sheet} into a new sheet", make)
        self._sheet = sheet
        self._columns = columns
        self._on = on
        self._rows = rows or []

    def fields(self) -> ComposeResult:
        yield Label(f"{self._sheet} stays as it is", classes="hint")
        yield Label("A row for each value of (blank: of all the other columns)", classes="section")
        rows = step_line(Step("select", {"columns": self._rows})) if self._rows else ""
        yield Input(
            rows.removeprefix("select "),
            placeholder="columns, like region, year",
            id="pivot-rows",
            compact=True,
        )
        with Horizontal(id="pivot-lists", classes="section"):
            with Vertical():
                yield Label("A column for each")
                yield OptionList(*map(Text, self._columns), id="pivot-on")
            with Vertical():
                yield Label("Cells from")
                rows_counted = Option(Text("(the rows: count)", "italic"))
                yield OptionList(rows_counted, *map(Text, self._columns), id="pivot-values")
            with Vertical():
                yield Label("Combined by")
                yield OptionList(*self.AGGS, id="pivot-agg")
        yield Static("", id="pivot-line")

    def on_mount(self) -> None:
        self.query_one("#pivot-on", OptionList).highlighted = self._columns.index(self._on)
        self._show_line()

    @on(Input.Changed)
    @on(OptionList.OptionHighlighted)
    def _show_line(self) -> None:
        """The step as a line, as it's made now (or what's wrong with it)."""
        counting = self.query_one("#pivot-values", OptionList).highlighted in (0, None)
        self.query_one("#pivot-agg", OptionList).disabled = counting
        line = self.query_one("#pivot-line", Static)
        try:
            step = self.build()
            step.validate()
            line.update(Text(step_line(step) or ""))
        except StepError as e:
            line.update(Text(str(e).strip().splitlines()[0]))

    def _picked(self, which: str) -> int:
        options = self.query_one(f"#pivot-{which}", OptionList)
        return options.highlighted if options.highlighted is not None else 0

    def build(self) -> Step:
        params: dict[str, Any] = {"on": self._columns[self._picked("on")]}
        values = self._picked("values")
        agg = "count" if values == 0 else self.AGGS[self._picked("agg")]
        if values:
            params["values"] = self._columns[values - 1]
        if agg != "first":
            params["agg"] = agg
        rows = self.query_one("#pivot-rows", Input).value.strip()
        if rows:
            params["index"] = parse_step(f"select {rows}", self._columns).params["columns"]
        return Step("pivot", params)


__all__ = [
    "CAST_TYPES",
    "CastForm",
    "DedupeForm",
    "FillForm",
    "PivotForm",
    "StepForm",
    "suggest_cast",
    "suggest_numbers",
    "suggest_type",
]
