"""Table steps: a sheet's second stage, which says how its data is shown as a table.

Data steps get the data into shape; table steps then make it a presentation table, with
Great Tables (GT): a title, column labels, number formats, colors, notes. Each has a line
of its own (see `sweet.core.text_form`):

    title 'Sales by region' subtitle 'First quarter'
    label revenue 'Revenue', growth 'Growth'
    format revenue currency USD
    color growth palette 'red', 'green'

A `TableStep` is a record like a data `Step` (kind, params, id, author, enabled), and its
registered `TableStepType` says which GT calls it makes. The same calls build the table in
the session (`build_table`) and are written out as the GT chain of a Python script, so the
script makes the table the session showed. Most are written for R's gt too (`to_r`).

Table steps apply in order, to the data steps' result. `stub`, `group`, and `locale` are
arguments to `GT()` itself rather than calls, so wherever they are in the list they apply
to the whole table (and the last of each kind wins).
"""

from __future__ import annotations

import ast
import json
import keyword
import math
import operator
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from .registry import Registry
from .renderers import renderer_for
from .steps import (
    _SAFE_BUILTINS,
    STEP_TYPES,
    Frame,
    Step,
    StepError,
    _as_query,
    _check_expression_source,
    columns_not_found,
    float_literals,
)

#: The table's HTML id, the same each time, so the same steps make the same HTML
TABLE_ID = "sweet-table"
#: Rows above which Sweet says a table is long for a presentation table
TABLE_ROWS = 1_000
#: Rows a table step is tried on as it's added, to catch what only rendering finds
CHECK_ROWS = 20
#: Suffixes R's gt saves a table as (`gtsave`). (What Sweet saves one as is its renderers':
#: see `sweet.core.renderers`.)
R_SUFFIXES = (".html", ".htm", ".rtf", ".docx", ".tex", ".ltx", ".png", ".pdf")

#: Formats (`format`), each a GT `fmt_` method
FORMATS = (
    "number", "integer", "currency", "percent", "scientific", "engineering", "si", "bytes",
    "roman", "fraction", "duration", "date", "time", "datetime", "boolean", "markdown",
    "units", "flag", "url", "email", "nanoplot",
)  # fmt: skip
#: `stylize` colors
STYLIZE_COLORS = ("blue", "cyan", "pink", "green", "red", "gray")
#: `fmt_date` styles (GT's `DateStyle`; a test checks they match)
DATE_STYLES = (
    "iso", "wday_month_day_year", "wd_m_day_year", "wday_day_month_year", "month_day_year",
    "m_day_year", "day_m_year", "day_month_year", "day_month", "day_m", "year", "month",
    "day", "year.mn.day", "y.mn.day", "year_week", "year_quarter", "yMd", "yMEd", "yMMM",
    "yMMMM", "yMMMd", "yMMMEd", "GyMd", "GyMMMd", "GyMMMEd", "yM", "Md", "MEd", "MMMd",
    "MMMEd", "MMMMd", "GyMMM", "yQQQ", "yQQQQ", "Gy", "y", "M", "MMM", "d", "Ed",
)  # fmt: skip
#: `fmt_time` styles (GT's `TimeStyle`)
TIME_STYLES = (
    "iso", "iso-short", "h_m_s_p", "h_m_p", "h_p", "Hms", "Hm", "H", "EHm", "EHms", "Hmsv",
    "Hmv", "hms", "hm", "h", "Ehm", "Ehms", "EBhms", "Bhms", "EBhm", "Bhm", "Bh", "hmsv",
    "hmv", "ms",
)  # fmt: skip
#: `fmt_duration` styles (GT's `DurationStyle`), and the units a number of them is in
DURATION_STYLES = ("narrow", "wide", "colon-sep", "iso")
DURATION_UNITS = ("seconds", "minutes", "hours", "days", "weeks")
#: `fmt_tf` styles, for true/false values
TF_STYLES = (
    "true-false", "yes-no", "up-down", "check-mark", "circles", "squares", "diamonds",
    "arrows", "triangles", "triangles-lr",
)  # fmt: skip
#: `opt_table_font`'s font stacks
FONT_STACKS = (
    "system-ui", "transitional", "old-style", "humanist", "geometric-humanist",
    "classical-humanist", "neo-grotesque", "monospace-slab-serif", "monospace-code",
    "industrial", "rounded-sans", "slab-serif", "antique", "didone", "handwritten",
)  # fmt: skip
#: A summary row's aggregates, and the label each has by default
SUMMARY_AGGS = {
    "sum": "Total", "mean": "Mean", "median": "Median", "min": "Min", "max": "Max",
    "count": "Count", "sd": "SD",
}  # fmt: skip
#: The parts of a table a `style` is on (the body by default)
STYLE_PARTS = (
    "body", "title", "subtitle", "header", "labels", "spanners", "stubhead", "stub",
    "groups", "summary", "total", "footer", "source", "footnotes",
)  # fmt: skip
#: A column width: pixels or a percentage of the table's width
WIDTH = re.compile(r"\d+(?:\.\d+)?(?:px|%)")
#: A size in pixels (a font's, a border's)
PIXELS = re.compile(r"\d+(?:\.\d+)?px")


def _great_tables():
    try:
        import great_tables
    except ImportError as e:  # pragma: no cover - a dependency
        raise StepError("Table steps need great-tables: pip install great-tables") from e
    return great_tables


def _why(error: Exception) -> str:
    """The first paragraph of an error's message."""
    return str(error).split("\n\n")[0].strip() or type(error).__name__


# -----------------------------------------------------------------------------
# The TableStep record
# -----------------------------------------------------------------------------


@dataclass
class TableStep:
    """A serializable description of one change to how a sheet's table looks.

    Attributes:
        kind: Registered table step type name (e.g. "title", "format", "color").
        params: Parameters for the step type.
        id: Stable identifier, unique within a pipeline.
        author: Who created the step ("human", "agent:<name>", ...).
        enabled: Disabled steps are kept in the pipeline but skipped.
        description: Optional human-readable label. Defaults to the step's line.
        note: Optional line for the person about why the step is there.
    """

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    author: str = "human"
    enabled: bool = True
    description: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        self.note = " ".join(str(self.note or "").split())

    @property
    def type(self) -> TableStepType:
        return TABLE_STEP_TYPES.get(self.kind)

    @property
    def label(self) -> str:
        """The step's description, or else its line, or else its type's description."""
        from .text_form import step_line

        return self.description or step_line(self) or self.type.describe(self.params)

    def validate(self, schema: pl.Schema | None = None) -> None:
        """Check the params, and with the data's `schema`, the columns they name."""
        self.type.validate(self.params, schema)

    def gt_args(self) -> dict[str, Any]:
        """What the step passes to `GT()` (`stub`, `group`, `locale`), if anything."""
        return self.type.gt_args(self.params)

    def apply(self, table: Any) -> Any:
        """The GT `table`, with this step's calls made on it."""
        self.validate()
        try:
            return self.type.apply(table, self.params)
        except StepError:
            raise
        except Exception as e:
            raise StepError(f"Table step '{self.label}' failed: {_why(e)}") from e

    def to_python(self) -> list[str]:
        """The step's GT calls, as lines of a method chain (`.tab_header(title="Sales")`)."""
        return [f".{call}" for call in self.type.python(self.params)]

    def imports(self) -> set[str]:
        """The names from great_tables (other than GT) that `to_python` uses."""
        return self.type.imports(self.params)

    def to_r(self) -> list[str] | None:
        """The step's calls in R's gt (`tab_header(title = "Sales")`), or None if it has
        none Sweet can write."""
        return self.type.to_r(self.params)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "params": self.params}
        if self.description:
            d["description"] = self.description
        if self.note.strip():
            d["note"] = " ".join(self.note.split())
        if self.author != "human":
            d["author"] = self.author
        if not self.enabled:
            d["enabled"] = False
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any] | str) -> TableStep:
        """A table step from its dict form: its `kind` and `params`, or its line as `do`
        (with any params the line doesn't say), or just its line."""
        from .text_form import parse_step

        if isinstance(d, str):
            d = {"do": d}
        if "do" in d:
            if "kind" in d:
                raise StepError(f"A step has 'do' (its line) or 'kind', not both: {d!r}")
            if not isinstance(d["do"], str):
                raise StepError(f"A step's 'do' is its line, as text: {d!r}")
            parsed = parse_step(d["do"])
            if not isinstance(parsed, TableStep):
                raise StepError(
                    f"'{d['do']}' is a data step: it goes under the pipeline's steps:, "
                    "not table:"
                )
            kind, params = parsed.kind, {**parsed.params, **(d.get("params") or {})}
        elif "kind" in d:
            kind, params = d["kind"], dict(d.get("params") or {})
            if kind not in TABLE_STEP_TYPES:
                if kind in STEP_TYPES:
                    raise StepError(
                        f"'{kind}' is a data step: it goes under the pipeline's steps:, "
                        "not table:"
                    )
                raise StepError(
                    f"Unknown table step '{kind}'. Table steps are: "
                    + ", ".join(TABLE_STEP_TYPES.names())
                )
        else:
            raise StepError(f"Table step is missing 'kind': {d!r}")
        kwargs: dict[str, Any] = {
            "kind": kind,
            "params": params,
            "author": d.get("author", "human"),
            "enabled": d.get("enabled", True),
            "description": d.get("description", ""),
            "note": d.get("note") or "",
        }
        if d.get("id"):
            kwargs["id"] = str(d["id"])
        return cls(**kwargs)


def any_step(d: Step | TableStep | dict[str, Any] | str) -> Step | TableStep:
    """A data step or a table step, whichever `d` (a dict, or a line) says it is."""
    from .text_form import parse_step

    if isinstance(d, (Step, TableStep)):
        return d
    if isinstance(d, str):
        return parse_step(d)
    if "kind" not in d and isinstance(d.get("do"), str):
        verb = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", d["do"])
        if verb is not None and verb.group(1).lower() in TABLE_STEP_TYPES:
            return TableStep.from_dict(d)
    elif d.get("kind") in TABLE_STEP_TYPES:
        return TableStep.from_dict(d)
    return Step.from_dict(d)


# -----------------------------------------------------------------------------
# Calls: GT's methods and their arguments, made for the table or written as code
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Call:
    """A call in a GT method's arguments, like `loc.body(columns=["a"])`: made when the
    table is built, and written as it is in the script."""

    name: str
    args: tuple[Any, ...] = ()
    kwargs: tuple[tuple[str, Any], ...] = ()
    #: What the call is a method of (`pl.col("a")` in `pl.col("a").sum()`), if anything
    on: _Call | None = None


@dataclass(frozen=True)
class _Fn:
    """A function of one value, like `vals.fmt_number`; with keyword arguments, a lambda
    that passes them (`lambda x: vals.fmt_currency(x, currency="USD")`)."""

    name: str
    kwargs: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class _Rows:
    """The rows where a SQL condition holds, as a function of the table's data: for a
    condition with a date or a time in quotes, which Polars' SQL compares to a date column in
    a query, not an expression (see `sweet.core.steps._as_query`)."""

    sql: str

    @property
    def query(self) -> str:
        return f"SELECT ({float_literals(self.sql)}) AS holds FROM self"


#: A `highlight`'s comparisons of a cell's value with another
_TESTS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "!=": operator.ne,
}  # fmt: skip


@dataclass(frozen=True)
class _Test:
    """A test of a cell's value, for `tab_style_body`'s `fn`: a comparison (`op`, one of
    `_TESTS`) with `value`, or (`op` "between") whether it's from `value`'s low to its high,
    both in. A value is compared with text as text (a date in its ISO form, 2025-01-31), and
    a missing one (None) passes no test."""

    op: str
    value: Any

    def _text(self) -> bool:
        return isinstance(self.value[0] if self.op == "between" else self.value, str)

    def __call__(self, x: Any) -> bool:
        if x is None:
            return False
        x = str(x) if self._text() else x
        if self.op == "between":
            return self.value[0] <= x <= self.value[1]
        return _TESTS[self.op](x, self.value)

    @property
    def python(self) -> str:
        """The test as a Python lambda."""
        x = "str(x)" if self._text() else "x"
        if self.op == "between":
            test = f"{_python(self.value[0])} <= {x} <= {_python(self.value[1])}"
        else:
            test = f"{x} {self.op} {_python(self.value)}"
        return f"lambda x: x is not None and {test}"


def _call(name: str, *args: Any, **kwargs: Any) -> _Call:
    return _Call(name, args, tuple(kwargs.items()))


def _where(sql: str) -> _Call | _Rows:
    """A `where`'s rows, for GT's `rows=`: a Polars expression of the condition, or (with a
    date or a time in quotes) a function of the table's data."""
    return _Rows(sql) if _as_query(sql) else _call("pl.sql_expr", float_literals(sql))


def _method(on: _Call, name: str, *args: Any, **kwargs: Any) -> _Call:
    return _Call(name, args, tuple(kwargs.items()), on)


def _namespace() -> dict[str, Any]:
    gt = _great_tables()
    return {
        "loc": gt.loc, "style": gt.style, "pl": pl, "px": gt.px, "pct": gt.pct, "md": gt.md,
        "html": gt.html, "google_font": gt.google_font, "vals": gt.vals, "Theme": gt.Theme,
    }  # fmt: skip


def _resolved(name: str, names: dict[str, Any]) -> Any:
    root, *attrs = name.split(".")
    found = names[root]
    for attr in attrs:
        found = getattr(found, attr)
    return found


def _made(value: Any, names: dict[str, Any]) -> Any:
    """`value`, with its `_Call`s made."""
    if isinstance(value, _Call):
        if value.on is not None:
            function = getattr(_made(value.on, names), value.name)
        else:
            function = _resolved(value.name, names)
        args = [_made(a, names) for a in value.args]
        return function(*args, **{k: _made(v, names) for k, v in value.kwargs})
    if isinstance(value, _Fn):
        function = _resolved(value.name, names)
        if not value.kwargs:
            return function
        kwargs = {k: _made(v, names) for k, v in value.kwargs}
        return lambda x: function(x, **kwargs)
    if isinstance(value, _Rows):
        query = value.query
        return lambda df: df.sql(query)["holds"]
    if isinstance(value, list):
        return [_made(v, names) for v in value]
    if isinstance(value, dict):
        return {k: _made(v, names) for k, v in value.items()}
    return value


def _python(value: Any) -> str:
    """`value` as Python source (strings in double quotes)."""
    if isinstance(value, _Call):
        parts = [_python(a) for a in value.args]
        parts += [f"{k}={_python(v)}" for k, v in value.kwargs]
        call = f"{value.name}({', '.join(parts)})"
        return call if value.on is None else f"{_python(value.on)}.{call}"
    if isinstance(value, _Fn):
        if not value.kwargs:
            return value.name
        kwargs = ", ".join(f"{k}={_python(v)}" for k, v in value.kwargs)
        return f"lambda x: {value.name}(x, {kwargs})"
    if isinstance(value, _Rows):
        return f'lambda df: df.sql({_python(value.query)})["holds"]'
    if isinstance(value, _Test):
        return value.python
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_python(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_python(k)}: {_python(v)}" for k, v in value.items()) + "}"
    return repr(value)


def _roots(value: Any) -> set[str]:
    """The names the `_Call`s in `value` start from (`loc`, `style`, ...)."""
    if isinstance(value, (_Call, _Fn)):
        on = getattr(value, "on", None)
        found = _roots(on) if on is not None else {value.name.split(".")[0]}
        for item in [*getattr(value, "args", ()), *(v for _, v in value.kwargs)]:
            found |= _roots(item)
        return found
    if isinstance(value, (list, tuple)):
        return set().union(*(_roots(v) for v in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(_roots(v) for v in value.values())) if value else set()
    return set()


# -----------------------------------------------------------------------------
# R
# -----------------------------------------------------------------------------

_R_RESERVED = frozenset(
    "if else repeat while function for next break TRUE FALSE NULL Inf NaN NA NA_integer_ "
    "NA_real_ NA_character_ NA_complex_ in".split()
)


def r_name(name: str) -> str:
    """A column's name in R: bare where it can be (`revenue`), else in backticks."""
    plain = re.fullmatch(r"(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*", name) is not None
    if plain and name not in _R_RESERVED:
        return name
    return "`" + name.replace("\\", "\\\\").replace("`", "\\`") + "`"


def r_string(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def r_value(value: Any) -> str:
    """`value` (text, a number, a flag, None, or a list of them) as R source."""
    if isinstance(value, str):
        return r_string(value)
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if value is None:
        return "NULL"
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Inf" if value > 0 else "-Inf")
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "c(" + ", ".join(r_value(v) for v in value) + ")"
    raise StepError(f"Sweet can't write {value!r} in R")


def r_columns(columns: list[str]) -> str:
    """Columns for a gt argument: one bare, more as `c(a, b)`."""
    if len(columns) == 1:
        return r_name(columns[0])
    return "c(" + ", ".join(r_name(c) for c in columns) + ")"


def _r_call(name: str, *args: str, **kwargs: str) -> str:
    """An R call, from arguments already written in R."""
    return f"{name}({', '.join([*args, *(f'{k} = {v}' for k, v in kwargs.items())])})"


#: The parts of gt's `tab_options` names that keep their underscores, as in
#: `column_labels.text_transform` (where Great Tables has `_` for each `.`)
_R_OPTION_PARTS = re.compile(
    r"(?:grand_summary_row|stub_row_group|column_labels|source_notes|summary_row|table_body"
    r"|row_group|data_row|text_transform|additional_css|as_column|indent_length|spec_ref"
    r"|spec_ftr|default_label|units_pattern|no_data_message)(?=_|$)|[^_]+"
)


def r_option(name: str) -> str:
    """A `tab_options` option's name in Great Tables as gt names it: `table_font_size` is
    `table.font.size`, `column_labels_font_weight` is `column_labels.font.weight`, and
    `row_striping_include_stub` is `row.striping.include_stub`."""
    for head in ("ihtml_", "quarto_", "row_striping_"):  # (Whose options are one part)
        if name.startswith(head):
            return f"{head[:-1].replace('_', '.')}.{name[len(head) :]}"
    return ".".join(_R_OPTION_PARTS.findall(name))


def r_px(size: str) -> str:
    """A size in pixels (`2px`) as gt writes it, `px(2)`."""
    return f"px({size.removesuffix('px')})"


def r_raw(text: str) -> str:
    """`text` as an R raw string, on lines of its own."""
    dashes = ""
    while f"){dashes}\"" in text:
        dashes += "-"
    return f'r"{dashes}(\n{text}\n){dashes}"'


_SQL_TOKEN = re.compile(
    r"\s+|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+"
    r"|[A-Za-z_][A-Za-z0-9_]*|<=|>=|<>|!=|\|\||[=<>+\-*/%(),]"
)


def sql_condition_r(sql: str) -> str | None:
    """A SQL condition (`revenue > 100 AND region = 'East'`) as R, for gt's `rows =`, or
    None if it has more than comparisons, AND/OR/NOT, IS NULL, and IN."""
    tokens: list[str] = []
    position = 0
    while position < len(sql):
        m = _SQL_TOKEN.match(sql, position)
        if m is None:
            return None
        if not m.group(0).isspace():
            tokens.append(m.group(0))
        position = m.end()
    out: list[str] = []
    names: set[int] = set()  # (Where in `out` a bare column name is)
    i = 0
    while i < len(tokens):
        token, word = tokens[i], tokens[i].lower()
        following = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
        if token.startswith("'"):
            out.append(r_string(token[1:-1].replace("''", "'")))
        elif token.startswith('"'):
            names.add(len(out))
            out.append(r_name(token[1:-1].replace('""', '"')))
        elif token[0].isdigit() or token[0] == ".":
            out.append(token)
        elif word in ("and", "or"):
            out.append("&" if word == "and" else "|")
        elif word == "is":
            negated = following == "not"
            rest = [t.lower() for t in tokens[i + 1 : i + 3]]
            if (rest[1:2] if negated else rest[:1]) != ["null"] or len(out) - 1 not in names:
                return None
            out[-1] = f"{'!' if negated else ''}is.na({out[-1]})"
            names.discard(len(out) - 1)
            i += 3 if negated else 2
            continue
        elif word == "in" or (word == "not" and following == "in"):
            negated = word == "not"
            i += 2 if negated else 1
            if len(out) - 1 not in names or i >= len(tokens) or tokens[i] != "(":
                return None
            values, i = [], i + 1
            while i < len(tokens) and tokens[i] != ")":
                item = tokens[i]
                if item.startswith("'"):
                    values.append(r_string(item[1:-1].replace("''", "'")))
                elif item[0].isdigit() or item[0] == ".":
                    values.append(item)
                elif item != ",":
                    return None  # (Only text and numbers, in a list)
                i += 1
            test = f"{out[-1]} %in% c({', '.join(values)})"
            out[-1] = f"!({test})" if negated else test
            names.discard(len(out) - 1)
            i += 1
            continue
        elif word == "not":
            out.append("!")
        elif word in ("true", "false"):
            out.append(word.upper())
        elif token[0].isalpha() or token[0] == "_":
            if following == "(" or word in ("like", "ilike", "between", "case", "null"):
                return None  # (A function, or SQL R writes another way)
            names.add(len(out))
            out.append(r_name(token))
        elif token in ("=", "<>", "!=", "<", ">", "<=", ">=", "+", "-", "*", "/"):
            out.append({"=": "==", "<>": "!="}.get(token, token))
        elif token in ("(", ")"):
            out.append(token)
        else:
            return None  # (|| and %, which mean other things in R)
        i += 1
    text = ""
    for part in out:
        if text and not text.endswith(("(", "!")) and part != ")":
            text += " "
        text += part
    return text


# -----------------------------------------------------------------------------
# Table step types
# -----------------------------------------------------------------------------


def _cols(params: dict[str, Any], kind: str, key: str = "columns", required: bool = True):
    """The columns a param names, as a list (or [] if it's optional and absent)."""
    value = params.get(key)
    if value is None and not required:
        return []
    if isinstance(value, str):
        return [value]
    if (
        not isinstance(value, (list, tuple))
        or not value
        or not all(isinstance(v, str) for v in value)
    ):
        raise StepError(f"'{kind}' table step's '{key}' must name at least one column")
    return list(value)


def _text(params: dict[str, Any], kind: str, key: str, required: bool = True) -> str | None:
    value = params.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise StepError(f"'{kind}' table step's '{key}' must be text, not {value!r}")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class TableStepType:
    """Base class for table step implementations. Subclasses register via
    `@table_step_type`; most just say their GT calls (`calls`), and the base class makes
    them on the table and writes them as Python."""

    kind: ClassVar[str] = ""
    required: ClassVar[tuple[str, ...]] = ()

    def validate(self, params: dict[str, Any], schema: pl.Schema | None = None) -> None:
        missing = [k for k in self.required if k not in params]
        if missing:
            said = "a parameter" if len(missing) == 1 else "parameters"
            raise StepError(f"'{self.kind}' table step is missing {said}: {', '.join(missing)}")
        self.check(params)
        if schema is not None:
            names = list(schema.names())
            absent = [c for c in self.columns(params) if c not in names]
            if absent:
                raise StepError(columns_not_found(absent, names))
            self.check_types(params, schema)

    def check(self, params: dict[str, Any]) -> None:
        """Check the params' shapes (raising StepError)."""

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        """Check the columns' types suit the step (raising StepError)."""

    def columns(self, params: dict[str, Any]) -> list[str]:
        """The columns the step names."""
        return []

    def gt_args(self, params: dict[str, Any]) -> dict[str, Any]:
        """Arguments to `GT()` itself."""
        return {}

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """The GT methods the step calls, with their keyword arguments."""
        return []

    def apply(self, table: Any, params: dict[str, Any]) -> Any:
        names = _namespace()
        for method, kwargs in self.calls(params):
            table = getattr(table, method)(**_made(kwargs, names))
        return table

    def python(self, params: dict[str, Any]) -> list[str]:
        """The calls as Python (without the leading dot)."""
        return [
            f"{method}({', '.join(f'{k}={_python(v)}' for k, v in kwargs.items())})"
            for method, kwargs in self.calls(params)
        ]

    def imports(self, params: dict[str, Any]) -> set[str]:
        return {
            root
            for _, kwargs in self.calls(params)
            for root in _roots(list(kwargs.values()))
            if root != "pl"
        }

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        """The calls in R's gt, or None if Sweet can't write them."""
        return None

    def describe(self, params: dict[str, Any]) -> str:
        return self.kind


TABLE_STEP_TYPES: Registry[TableStepType] = Registry("table step type")


def table_step_type(kind: str):
    """Class decorator: register a TableStepType under `kind` (which no data step has)."""

    def _register(cls: type[TableStepType]) -> type[TableStepType]:
        if kind in STEP_TYPES:
            raise ValueError(f"'{kind}' is a data step: a table step needs another name")
        cls.kind = kind
        TABLE_STEP_TYPES.register(kind, cls())
        return cls

    return _register


class _ConstructorStep(TableStepType):
    """A step that's an argument to `GT()` (`argument`), naming a column or not."""

    argument: ClassVar[str] = ""
    key: ClassVar[str] = "column"

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, self.key)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return [params[self.key]] if self.key == "column" else []

    def gt_args(self, params: dict[str, Any]) -> dict[str, Any]:
        return {self.argument: params[self.key]}

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return []  # (Written into gt() itself)


@table_step_type("stub")
class StubStep(_ConstructorStep):
    """Make a column the stub: row labels, at the table's left."""

    required = ("column",)
    argument = "rowname_col"

    def describe(self, params: dict[str, Any]) -> str:
        return f"Row labels from {params['column']}"


@table_step_type("group")
class GroupStep(_ConstructorStep):
    """Group the rows by a column's values, under a heading for each: in the order of
    `order` (the groups' names), if given, and with `as_column`, in a column of their own."""

    required = ("column",)
    argument = "groupname_col"

    def check(self, params: dict[str, Any]) -> None:
        super().check(params)
        order = params.get("order")
        if order is not None and not (
            isinstance(order, list) and order and all(isinstance(g, str) for g in order)
        ):
            raise StepError(f"A group's order is its groups' names, as text, not {order!r}")
        if not isinstance(params.get("as_column", False), bool):
            raise StepError(f"'as_column' is true or false, not {params['as_column']!r}")

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        calls: list[tuple[str, dict[str, Any]]] = []
        if params.get("order"):
            calls.append(("row_group_order", {"groups": list(params["order"])}))
        if params.get("as_column"):
            calls.append(("tab_options", {"row_group_as_column": True}))
        return calls

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        calls = []
        if params.get("order"):
            calls.append(_r_call("row_group_order", groups=r_value(list(params["order"]))))
        if params.get("as_column"):
            calls.append(_r_call("tab_options", **{"row_group.as_column": "TRUE"}))
        return calls  # (The column itself is written into gt())

    def describe(self, params: dict[str, Any]) -> str:
        return f"Group rows by {params['column']}"


@table_step_type("locale")
class LocaleStep(_ConstructorStep):
    """Format numbers and dates for a locale (`de-CH`, `fr`)."""

    required = ("locale",)
    argument = "locale"
    key = "locale"

    def describe(self, params: dict[str, Any]) -> str:
        return f"Locale {params['locale']}"


@table_step_type("title")
class TitleStep(TableStepType):
    """Give the table a title, and a subtitle."""

    required = ("title",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "title")
        _text(params, self.kind, "subtitle", required=False)

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs = {"title": params["title"]}
        if params.get("subtitle") is not None:
            kwargs["subtitle"] = params["subtitle"]
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("tab_header", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [_r_call("tab_header", **{k: r_string(v) for k, v in self._kwargs(params).items()})]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Title: {params['title']}"


@table_step_type("spanner")
class SpannerStep(TableStepType):
    """A label over a group of columns."""

    required = ("label", "columns")

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "label")
        _cols(params, self.kind)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("tab_spanner", {"label": params["label"], "columns": self.columns(params)})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [
            _r_call(
                "tab_spanner",
                label=r_string(params["label"]),
                columns=r_columns(self.columns(params)),
            )
        ]

    def describe(self, params: dict[str, Any]) -> str:
        return f"'{params['label']}' over {', '.join(self.columns(params))}"


@table_step_type("spanners")
class SpannersStep(TableStepType):
    """Spanners from the columns' names (or some columns'), split at a delimiter (`delim`, a
    dot by default; GT's `tab_spanner_delim`): a name's last piece is its column's label,
    and the pieces before it are spanners over the columns that share them, so `2024_q1` and
    `2024_q2`, split at `_`, are q1 and q2 under 2024. With `limit`, a name is split that many
    times at most, from its end (or its start, with `split` "first"); with `reverse`, its
    first piece is the label."""

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        delim = _text(params, self.kind, "delim", required=False)
        if delim == "":
            raise StepError("A delimiter is some text, like '_'")
        limit = params.get("limit")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise StepError(f"A limit is a number of splits, 1 or more, not {limit!r}")
        split = params.get("split", "last")
        if split not in ("last", "first"):
            raise StepError(f"A split is from the last delimiter or the first, not {split!r}")
        if split == "first" and limit is None:
            raise StepError(
                "A split from the first delimiter is for a limit on the splits: limit 1 first"
            )
        if not isinstance(params.get("reverse", False), bool):
            raise StepError(f"'reverse' is true or false, not {params['reverse']!r}")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if params.get("delim") is not None:
            kwargs["delim"] = params["delim"]
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("split", "last") == "first":
            kwargs["split"] = "first"
        if params.get("limit") is not None:
            kwargs["limit"] = params["limit"]
        if params.get("reverse"):
            kwargs["reverse"] = True
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("tab_spanner_delim", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = {"delim": ".", **self._kwargs(params)}  # (gt's has no delimiter by default)
        written = {k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()}
        return [_r_call("tab_spanner_delim", **written)]

    def describe(self, params: dict[str, Any]) -> str:
        columns = self.columns(params)
        return f"Spanners from the names of {', '.join(columns) if columns else 'the columns'}"


@table_step_type("label")
class LabelStep(TableStepType):
    """Label columns: the text shown at their heads in place of their names."""

    required = ("labels",)

    def check(self, params: dict[str, Any]) -> None:
        labels = params["labels"]
        if (
            not isinstance(labels, dict)
            or not labels
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items())
        ):
            raise StepError("'label' table step's 'labels' must give columns their labels, as text")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return list(params["labels"])

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        labels = dict(params["labels"])
        plain = all(
            k.isidentifier() and not keyword.iskeyword(k) and k != "cases" for k in labels
        )
        return [("cols_label", labels if plain else {"cases": labels})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        labels = params["labels"]
        return [_r_call("cols_label", *(f"{r_name(k)} = {r_string(v)}" for k, v in labels.items()))]

    def describe(self, params: dict[str, Any]) -> str:
        return "Label " + ", ".join(params["labels"])


@table_step_type("place")
class PlaceStep(TableStepType):
    """Put columns first, last, or after another column, in the table (not the data)."""

    required = ("columns",)

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind)
        if ("to" in params) == ("after" in params):
            raise StepError("'place' table step needs 'to' (first or last) or 'after' (a column)")
        if "to" in params and params["to"] not in ("first", "last"):
            raise StepError(f"'place' table step's 'to' is first or last, not {params['to']!r}")
        _text(params, self.kind, "after", required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        after = [params["after"]] if isinstance(params.get("after"), str) else []
        return _cols(params, self.kind) + after

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        columns = _cols(params, self.kind)
        if "after" in params:
            return [("cols_move", {"columns": columns, "after": params["after"]})]
        method = "cols_move_to_start" if params["to"] == "first" else "cols_move_to_end"
        return [(method, {"columns": columns})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        columns = r_columns(_cols(params, self.kind))
        if "after" in params:
            return [_r_call("cols_move", columns=columns, after=r_name(params["after"]))]
        method = "cols_move_to_start" if params["to"] == "first" else "cols_move_to_end"
        return [_r_call(method, columns=columns)]

    def describe(self, params: dict[str, Any]) -> str:
        where = f"after {params['after']}" if "after" in params else params.get("to", "")
        return f"Place {', '.join(_cols(params, self.kind))} {where}"


@table_step_type("hide")
class HideStep(TableStepType):
    """Leave columns out of the table (they're still in the data, for other steps)."""

    required = ("columns",)

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("cols_hide", {"columns": self.columns(params)})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [_r_call("cols_hide", columns=r_columns(self.columns(params)))]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Hide {', '.join(self.columns(params))}"


@table_step_type("align")
class AlignStep(TableStepType):
    """Align columns (or all of them) left, center, or right, or numbers on their decimal
    points."""

    required = ("align",)

    def check(self, params: dict[str, Any]) -> None:
        if params["align"] not in ("left", "center", "right", "decimal"):
            raise StepError(
                f"'align' is left, center, right, or decimal, not {params['align']!r}"
            )
        _cols(params, self.kind, required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        decimal = params["align"] == "decimal"
        kwargs: dict[str, Any] = {} if decimal else {"align": params["align"]}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        return [("cols_align_decimal" if decimal else "cols_align", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        decimal = params["align"] == "decimal"
        kwargs = {} if decimal else {"align": r_string(params["align"])}
        if self.columns(params):
            kwargs["columns"] = r_columns(self.columns(params))
        return [_r_call("cols_align_decimal" if decimal else "cols_align", **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Align {', '.join(self.columns(params)) or 'all'} {params['align']}"


@table_step_type("width")
class WidthStep(TableStepType):
    """Set columns' widths, in pixels (`120px`) or as a share of the table (`30%`)."""

    required = ("widths",)

    def check(self, params: dict[str, Any]) -> None:
        widths = params["widths"]
        if not isinstance(widths, dict) or not widths:
            raise StepError("'width' table step's 'widths' must give columns their widths")
        for column, width in widths.items():
            if not isinstance(width, str) or not WIDTH.fullmatch(width):
                raise StepError(
                    f"A column's width is in pixels or a percentage (120px or 30%), "
                    f"not {width!r} (for {column})"
                )

    def columns(self, params: dict[str, Any]) -> list[str]:
        return list(params["widths"])

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("cols_width", {"cases": dict(params["widths"])})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        cases = []
        for column, width in params["widths"].items():
            unit = "pct" if width.endswith("%") else "px"
            cases.append(f"{r_name(column)} ~ {unit}({width.removesuffix('%').removesuffix('px')})")
        return [_r_call("cols_width", *cases)]

    def describe(self, params: dict[str, Any]) -> str:
        return "Width of " + ", ".join(params["widths"])


@table_step_type("rotate")
class RotateStep(TableStepType):
    """Turn columns' labels (or all of them) on their sides, to read up (the default) or
    down, or stand their letters one above another (`upright`), aligned left, center, or
    right (`align`). GT's `cols_label_rotate` does it in the HTML's CSS, so it shows in the
    HTML (and a PNG or PDF), not in the table's text or its other files."""

    #: Each direction, and GT's for it (CSS's `writing-mode`)
    DIRECTIONS: ClassVar[dict[str, str]] = {
        "up": "sideways-lr", "down": "sideways-rl", "upright": "vertical-lr",
    }  # fmt: skip
    ALIGNS = ("left", "center", "right")

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        if params.get("direction", "up") not in self.DIRECTIONS:
            raise StepError(
                f"A label's direction is up, down, or upright, not {params['direction']!r}"
            )
        if params.get("align") not in (None, *self.ALIGNS):
            raise StepError(f"A label's align is left, center, or right, not {params['align']!r}")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("direction", "up") != "up":
            kwargs["dir"] = self.DIRECTIONS[params["direction"]]
        if params.get("align") is not None:
            kwargs["align"] = params["align"]
        return [("cols_label_rotate", kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Rotate the labels of {', '.join(self.columns(params)) or 'the columns'}"


@dataclass(frozen=True)
class _Format:
    """A format: its GT method, the values it takes, and its options (beyond the columns)."""

    method: str
    takes: str
    options: tuple[str, ...] = ()


_NUMBER = ("compact", "sign", "accounting", "scale", "pattern")
#: Each format (`format`'s `as`)
FORMAT_SPECS: dict[str, _Format] = {
    "number": _Format("fmt_number", "numbers", ("decimals", *_NUMBER)),
    "integer": _Format("fmt_integer", "numbers", _NUMBER),
    "currency": _Format("fmt_currency", "numbers", ("currency", "decimals", *_NUMBER)),
    "percent": _Format(
        "fmt_percent", "numbers", ("decimals", "scaled", "sign", "accounting", "pattern")
    ),
    "scientific": _Format("fmt_scientific", "numbers", ("decimals", "sign", "scale", "pattern")),
    "engineering": _Format(
        "fmt_engineering", "numbers", ("decimals", "sign", "scale", "pattern")
    ),
    "si": _Format("fmt_number_si", "numbers", ("unit", "decimals", "sign", "scale", "pattern")),
    "bytes": _Format("fmt_bytes", "numbers", ("binary", "decimals", "sign", "pattern")),
    "roman": _Format("fmt_roman", "numbers", ("lower", "pattern")),
    "fraction": _Format("fmt_fraction", "numbers", ("accuracy", "pattern")),
    "duration": _Format("fmt_duration", "durations", ("input", "style", "sign", "pattern")),
    "date": _Format("fmt_date", "dates", ("style", "pattern")),
    "time": _Format("fmt_time", "times", ("style", "pattern")),
    "datetime": _Format("fmt_datetime", "datetimes", ("style", "time_style", "pattern")),
    "boolean": _Format("fmt_tf", "booleans", ("style", "pattern")),
    "markdown": _Format("fmt_markdown", "text"),
    "units": _Format("fmt_units", "text", ("pattern",)),
    "flag": _Format("fmt_flag", "text"),
    "url": _Format("fmt_url", "text", ("label", "button")),
    "email": _Format("fmt_email", "text", ("label", "button")),
    "nanoplot": _Format("fmt_nanoplot", "lists", ("plot",)),
}
#: The formats a summary's values can have (the ones GT's `vals` has, of numbers)
SUMMARY_FORMATS = (
    "number", "integer", "currency", "percent", "scientific", "engineering", "si", "bytes",
    "roman", "fraction",
)  # fmt: skip
#: Every format option, in the order Sweet writes them
FORMAT_OPTIONS = (
    "currency", "unit", "input", "style", "time_style", "accuracy", "plot", "decimals",
    "compact", "scaled", "binary", "lower", "sign", "accounting", "scale", "pattern", "label",
    "button",
)  # fmt: skip
#: Format options that are flags, and the value each has when it's off
FORMAT_FLAGS = {
    "compact": False, "scaled": True, "binary": False, "lower": False, "sign": False,
    "accounting": False, "button": False,
}  # fmt: skip
#: Each option's argument to GT's method (where a format names it otherwise, by
#: `(format, option)`), and what a flag passes when it's on (True, if not here)
_FORMAT_ARGS = {
    "currency": "currency", "unit": "unit", "input": "input_units", "style": "date_style",
    "time_style": "time_style", "accuracy": "accuracy", "plot": "plot_type",
    "decimals": "decimals", "compact": "compact", "scaled": "scale_values",
    "binary": "standard", "lower": "case", "sign": "force_sign", "accounting": "accounting",
    "scale": "scale_by", "pattern": "pattern", "label": "label", "button": "as_button",
    ("scientific", "sign"): "force_sign_m", ("engineering", "sign"): "force_sign_m",
    ("time", "style"): "time_style", ("duration", "style"): "duration_style",
    ("boolean", "style"): "tf_style", ("email", "label"): "display_name",
}  # fmt: skip
_FLAG_VALUES = {"scaled": False, "binary": "binary", "lower": "lower"}
#: The styles each format with a style has, and what they're called
_FORMAT_STYLES = {
    "date": ("date", DATE_STYLES), "datetime": ("date", DATE_STYLES),
    "time": ("time", TIME_STYLES), "duration": ("duration", DURATION_STYLES),
    "boolean": ("true/false", TF_STYLES),
}  # fmt: skip
#: What each kind of values is called, and the type a column is cast to for it
_TAKES = {
    "numbers": ("numbers", "Float64"),
    "durations": ("numbers or durations", "Float64"),
    "dates": ("dates", "Date"),
    "times": ("times", "Time"),
    "datetimes": ("dates or datetimes", "Datetime"),
    "booleans": ("true/false values", "Boolean"),
    "text": ("text", "String"),
    "lists": ("lists of numbers (or text of them, like '1 2 3')", "List(Float64)"),
}


def _a(kind: str) -> str:
    """`A number format`, `An integer format`."""
    return f"{'An' if kind[0] in 'aeiou' else 'A'} {kind}"


def _given(params: dict[str, Any], option: str) -> bool:
    """Whether a format option is given (a flag, other than its default)."""
    value = params.get(option)
    return value is not None and not (option in FORMAT_FLAGS and value is FORMAT_FLAGS[option])


def check_format(kind: Any, params: dict[str, Any]) -> None:
    """Check a format's options (`format`'s, or a summary's), raising StepError."""
    if kind not in FORMAT_SPECS:
        raise StepError(f"A format is {', '.join(FORMATS)}, not {kind!r}")
    allowed = FORMAT_SPECS[kind].options
    for option in FORMAT_OPTIONS:
        if not _given(params, option):
            continue
        if option not in allowed:
            raise StepError(f"{_a(kind)} format doesn't take '{option}'")
        value = params[option]
        if option in FORMAT_FLAGS:
            if not isinstance(value, bool):
                raise StepError(f"'{option}' is true or false, not {value!r}")
        elif option == "decimals":
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StepError(f"'decimals' is a whole number, 0 or more, not {value!r}")
        elif option == "currency":
            if not isinstance(value, str):
                raise StepError(f"'currency' is a currency's code (like USD), not {value!r}")
        elif option == "scale":
            if not _is_number(value) or not math.isfinite(value) or value == 0:
                raise StepError(f"'scale' is a number to multiply by (not 0), not {value!r}")
        elif option == "pattern":
            if not isinstance(value, str) or "{x}" not in value:
                raise StepError(
                    f"A pattern is text with {{x}} for the value, like '{{x}} kg', not {value!r}"
                )
        elif option in ("unit", "label"):
            if not isinstance(value, str):
                raise StepError(f"'{option}' is text, not {value!r}")
        elif option == "accuracy":
            if value not in ("low", "med", "high"):
                raise StepError(f"A fraction's accuracy is low, med, or high, not {value!r}")
        elif option == "input":
            if value not in DURATION_UNITS:
                raise StepError(
                    f"A duration's numbers are in {', '.join(DURATION_UNITS)}, not {value!r}"
                )
        elif option == "plot":
            if value not in ("line", "bar"):
                raise StepError(f"A nanoplot is a line or a bar plot, not {value!r}")
        else:  # (A style)
            what, styles = ("time", TIME_STYLES) if option == "time_style" else _FORMAT_STYLES[kind]
            if value not in styles:
                raise StepError(
                    f"Unknown {what} style {value!r}. "
                    f"{what[0].upper()}{what[1:]} styles are: {', '.join(styles)}"
                )


def format_kwargs(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """A format's options as the keyword arguments of its GT method (or of GT's `vals`)."""
    kwargs: dict[str, Any] = {}
    for option in FORMAT_SPECS[kind].options:
        if _given(params, option):
            value = _FLAG_VALUES.get(option, True) if option in FORMAT_FLAGS else params[option]
            kwargs[_FORMAT_ARGS.get((kind, option), _FORMAT_ARGS[option])] = value
    return kwargs


def r_format_args(kind: str, params: dict[str, Any]) -> dict[str, str] | None:
    """A format's options as gt's arguments, in R, or None if gt hasn't them."""
    if kind == "nanoplot" or (kind == "units" and _given(params, "pattern")):
        return None  # (Sweet doesn't write gt's nanoplots; its fmt_units has no pattern)
    return {
        ("suffixing" if arg == "compact" else arg): r_value(value)
        for arg, value in format_kwargs(kind, params).items()
    }


def _fits(takes: str, dtype: pl.DataType) -> bool:
    if dtype == pl.Null:
        return True
    base = dtype.base_type()
    if takes == "numbers":
        return dtype.is_numeric()
    if takes == "durations":
        return dtype.is_numeric() or base == pl.Duration
    if takes in ("dates", "datetimes"):
        return base in (pl.Date, pl.Datetime)
    if takes == "times":
        return base in (pl.Time, pl.Datetime)
    if takes == "booleans":
        return dtype == pl.Boolean
    if takes == "text":
        return dtype in (pl.String, pl.Categorical) or base == pl.Enum
    return dtype == pl.String or (
        base in (pl.List, pl.Array) and dtype.inner.is_numeric()  # type: ignore[attr-defined]
    )


def formats_for(dtype: pl.DataType) -> list[str]:
    """The formats (`FORMATS`) a column of `dtype` takes, in their order."""
    return [kind for kind in FORMATS if _fits(FORMAT_SPECS[kind].takes, dtype)]


@table_step_type("format")
class FormatStep(TableStepType):
    """Format columns' values: as numbers (whole, money, percentages, scientific, SI,
    bytes, roman, fractions), durations, dates and times, true/false, Markdown, units,
    flags, links, or nanoplots. Each is a GT `fmt_` method (`FORMAT_SPECS`), and its
    options (`FORMAT_OPTIONS`) are the method's arguments."""

    required = ("columns", "as")

    def check(self, params: dict[str, Any]) -> None:
        columns = _cols(params, self.kind)
        check_format(params["as"], params)
        if params["as"] == "nanoplot" and len(columns) != 1:
            raise StepError("A nanoplot format is on one column at a time")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        kind = params["as"]
        takes = FORMAT_SPECS[kind].takes
        for column in self.columns(params):
            dtype = schema[column]
            if not _fits(takes, dtype):
                needs, to = _TAKES[takes]
                raise StepError(
                    f"{_a(kind)} format needs {needs}, and {column} is {dtype}: cast it first "
                    f"(cast {column}: {to})"
                )
            if kind == "duration" and dtype.is_numeric() and params.get("input") is None:
                raise StepError(
                    f"A duration format of numbers needs their units: format {column} "
                    f"duration seconds (or {', '.join(DURATION_UNITS[1:])})"
                )

    def _kwargs(self, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        kind = params["as"]
        columns = self.columns(params)
        kwargs: dict[str, Any] = {"columns": columns[0] if kind == "nanoplot" else columns}
        return FORMAT_SPECS[kind].method, {**kwargs, **format_kwargs(kind, params)}

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [self._kwargs(params)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kind = params["as"]
        written = r_format_args(kind, params)
        if written is None:
            return None
        columns = r_columns(self.columns(params))
        return [_r_call(FORMAT_SPECS[kind].method, columns=columns, **written)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Format {', '.join(self.columns(params))} as {params['as']}"


@table_step_type("missing")
class MissingStep(TableStepType):
    """Show missing values (nulls) as some text, a dash by default."""

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        _text(params, self.kind, "text", required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("text") is not None:
            kwargs["missing_text"] = params["text"]
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("sub_missing", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = self._kwargs(params)
        written = {k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()}
        return [_r_call("sub_missing", **written)]

    def describe(self, params: dict[str, Any]) -> str:
        return "Show missing values"


@table_step_type("color")
class ColorStep(TableStepType):
    """Color cells by their values, along a palette (over a domain, low to high, and around
    a midpoint, if given; reversed, with `reverse`), and missing values in `na`'s color."""

    required = ("columns",)

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind)
        palette = params.get("palette")
        if palette is not None and not (
            isinstance(palette, str)
            or (isinstance(palette, list) and palette and all(isinstance(p, str) for p in palette))
        ):
            raise StepError(f"A palette is a name or a list of colors, not {palette!r}")
        if palette is not None:
            from great_tables._data_color.constants import ALL_PALETTES

            one = palette if isinstance(palette, str) else palette[0] if len(palette) == 1 else None
            if one is not None and one not in ALL_PALETTES:
                raise StepError(
                    "A palette is two or more colors, or a palette's name (like 'viridis' or "
                    f"'Blues'), not just {one!r}"
                )
        domain = params.get("domain")
        if domain is not None and not (
            isinstance(domain, list)
            and len(domain) == 2
            and all(_is_number(d) for d in domain)
            and domain[0] < domain[1]
        ):
            raise StepError(f"A domain is two numbers, low then high, not {domain!r}")
        midpoint = params.get("midpoint")
        if midpoint is not None and not (_is_number(midpoint) and math.isfinite(midpoint)):
            raise StepError(f"A midpoint is a number, not {midpoint!r}")
        if not isinstance(params.get("reverse", False), bool):
            raise StepError(f"'reverse' is true or false, not {params['reverse']!r}")
        _text(params, self.kind, "na", required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"columns": self.columns(params)}
        for key, arg in (("palette", "palette"), ("domain", "domain"), ("midpoint", "midpoint"),
                         ("na", "na_color")):  # fmt: skip
            if params.get(key) is not None:
                kwargs[arg] = params[key]
        if params.get("reverse"):
            kwargs["reverse"] = True
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("data_color", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        if params.get("midpoint") is not None:
            return None  # (gt's data_color has no midpoint)
        kwargs = self._kwargs(params)
        written = {k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()}
        return [_r_call("data_color", **written)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Color {', '.join(self.columns(params))}"


#: Where a `style` on each part is (GT's `loc`, and R's gt's `cells_`), for the parts that
#: take neither columns nor rows
_STYLE_PLACES = {
    "title": ("loc.title", 'cells_title(groups = "title")'),
    "subtitle": ("loc.subtitle", 'cells_title(groups = "subtitle")'),
    "header": ("loc.header", "cells_title()"),
    "stubhead": ("loc.stubhead", "cells_stubhead()"),
    "groups": ("loc.row_groups", "cells_row_groups()"),
    "footer": ("loc.footer", "list(cells_footnotes(), cells_source_notes())"),
    "source": ("loc.source_notes", "cells_source_notes()"),
    "footnotes": ("loc.footnotes", "cells_footnotes()"),
}
#: The parts that take columns, and their places
_STYLE_COLUMNS = {
    "body": ("loc.body", "cells_body"),
    "labels": ("loc.column_labels", "cells_column_labels"),
    "summary": ("loc.summary", "cells_summary"),
    "total": ("loc.grand_summary", "cells_grand_summary"),
}


@table_step_type("style")
class StyleStep(TableStepType):
    """Style a part of the table, the body's cells by default (in columns, or all, and rows
    where a SQL condition holds, or all): its text bold, italic, colored, in a size, a
    font, a case, an alignment, or a line (underline, strike); its fill; its borders."""

    #: The params that style text, and each one's argument to `style.text`
    TEXT: ClassVar[dict[str, str]] = {
        "bold": "weight", "italic": "style", "color": "color", "size": "size", "font": "font",
        "transform": "transform", "align": "align", "underline": "decorate",
        "strike": "decorate",
    }  # fmt: skip
    TRANSFORMS = ("uppercase", "lowercase", "capitalize")
    ALIGNS = ("left", "center", "right", "justify")
    SIDES = ("all", "top", "bottom", "left", "right")

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        self._check_style(params)
        on = params.get("on", "body")
        if on not in STYLE_PARTS:
            raise StepError(f"A style is on {', '.join(STYLE_PARTS)}, not {on!r}")
        if params.get("columns") and on not in _STYLE_COLUMNS:
            raise StepError(
                f"A style on {on} doesn't take columns: only on body, labels, summary, or total"
            )
        if params.get("where") and on not in ("body", "stub"):
            raise StepError(f"A style on {on} doesn't take where: only on the body or the stub")
        spanners = params.get("spanners")
        if on == "spanners":
            if not (
                isinstance(spanners, list)
                and spanners
                and all(isinstance(s, str) for s in spanners)
            ):
                raise StepError("A style on spanners names them (their labels)")
        elif spanners is not None:
            raise StepError("A style's spanners are for a style on spanners")

    def _check_style(self, params: dict[str, Any]) -> None:
        """Check the params that say the style, and `where` (raising StepError)."""
        if not any(params.get(k) for k in (*self.TEXT, "fill", "border")):
            raise StepError(
                f"'{self.kind}' table step needs bold, italic, color, fill, size, font, "
                "transform, align, underline, strike, or border"
            )
        for key in ("bold", "italic", "underline", "strike"):
            if not isinstance(params.get(key, False), bool):
                raise StepError(f"'{key}' is true or false, not {params[key]!r}")
        if params.get("underline") and params.get("strike"):
            raise StepError("A style is underline or strike, not both")
        for key in ("fill", "color", "font", "where", "border_color"):
            _text(params, self.kind, key, required=False)
        for key in ("size", "border_weight"):
            value = params.get(key)
            if value is not None and not (isinstance(value, str) and PIXELS.fullmatch(value)):
                what = key.replace("_", " ")
                raise StepError(f"A style's {what} is in pixels, like 2px, not {value!r}")
        if params.get("transform") not in (None, *self.TRANSFORMS):
            raise StepError(
                f"A style's transform is {', '.join(self.TRANSFORMS)}, "
                f"not {params['transform']!r}"
            )
        if params.get("align") not in (None, *self.ALIGNS):
            raise StepError(
                f"A style's align is {', '.join(self.ALIGNS)}, not {params['align']!r}"
            )
        border = params.get("border")
        if border is not None and not (
            isinstance(border, list) and border and all(s in self.SIDES for s in border)
        ):
            raise StepError(
                f"A border's sides are {', '.join(self.SIDES)}, not {border!r}"
            )
        if (params.get("border_color") or params.get("border_weight")) and not border:
            raise StepError("A border's color and weight need its sides (border: [all])")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def _text(self, params: dict[str, Any]) -> dict[str, Any]:
        """`style.text`'s arguments (and `cell_text`'s)."""
        text: dict[str, Any] = {}
        for key, arg in self.TEXT.items():
            value = params.get(key)
            if value:
                text[arg] = {
                    "bold": "bold", "italic": "italic", "underline": "underline",
                    "strike": "line-through",
                }.get(key, value)  # fmt: skip
        return text

    def _borders(self, params: dict[str, Any]) -> dict[str, Any]:
        border = params.get("border")
        if not border:
            return {}
        kwargs: dict[str, Any] = {"sides": border[0] if len(border) == 1 else list(border)}
        if params.get("border_color"):
            kwargs["color"] = params["border_color"]
        if params.get("border_weight"):
            kwargs["weight"] = params["border_weight"]
        return kwargs

    def _location(self, params: dict[str, Any]) -> _Call:
        on = params.get("on", "body")
        if on == "spanners":
            return _call("loc.spanner_labels", ids=list(params["spanners"]))
        if on in _STYLE_PLACES:
            return _call(_STYLE_PLACES[on][0])
        kwargs: dict[str, Any] = {}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("where"):
            kwargs["rows"] = _where(params["where"])
        return _call(_STYLE_COLUMNS[on][0] if on in _STYLE_COLUMNS else "loc.stub", **kwargs)

    def _styles(self, params: dict[str, Any]) -> Any:
        """The style, for GT's `style=`: `style.text`, `style.fill`, `style.borders`, or a
        list of them."""
        text, borders = self._text(params), self._borders(params)
        styles = [_call("style.text", **text)] if text else []
        if params.get("fill"):
            styles.append(_call("style.fill", color=params["fill"]))
        if borders:
            styles.append(_call("style.borders", **borders))
        return styles[0] if len(styles) == 1 else styles

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        style, locations = self._styles(params), self._location(params)
        return [("tab_style", {"style": style, "locations": locations})]

    def _r_location(self, params: dict[str, Any]) -> str | None:
        on = params.get("on", "body")
        if on == "spanners":
            return _r_call("cells_column_spanners", spanners=r_value(list(params["spanners"])))
        if on in _STYLE_PLACES:
            return _STYLE_PLACES[on][1]
        kwargs = {}
        if self.columns(params):
            kwargs["columns"] = r_columns(self.columns(params))
        if params.get("where"):
            rows = sql_condition_r(params["where"])
            if rows is None:
                return None
            kwargs["rows"] = rows
        return _r_call(_STYLE_COLUMNS[on][1] if on in _STYLE_COLUMNS else "cells_stub", **kwargs)

    def _r_styles(self, params: dict[str, Any]) -> str:
        """The style in R's gt: `cell_text`, `cell_fill`, `cell_borders`, or a list of them."""

        def written(args: dict[str, Any], pixels: str) -> dict[str, str]:
            return {k: r_px(v) if k == pixels else r_value(v) for k, v in args.items()}

        text, borders = self._text(params), self._borders(params)
        styles = [_r_call("cell_text", **written(text, "size"))] if text else []
        if params.get("fill"):
            styles.append(_r_call("cell_fill", color=r_string(params["fill"])))
        if borders:
            styles.append(_r_call("cell_borders", **written(borders, "weight")))
        return styles[0] if len(styles) == 1 else _r_call("list", *styles)

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        location = self._r_location(params)
        if location is None:
            return None
        return [_r_call("tab_style", style=self._r_styles(params), locations=location)]

    def describe(self, params: dict[str, Any]) -> str:
        on = params.get("on", "body")
        if on == "body":
            return f"Style {', '.join(self.columns(params)) or 'cells'}"
        return f"Style {on}"


@table_step_type("highlight")
class HighlightStep(StyleStep):
    """Style the body's cells by their values, as `style` does (GT's `tab_style_body`): the
    cells (in columns, or all, and rows where a SQL condition holds, or all) whose value is
    one of `values` (None for a missing one), has a match for a regular expression
    (`pattern`), passes a comparison (`test`, like `<`, with `value`), or is `between` a low
    and a high value. With `target`, it styles each one's row or column (of the cells it
    looks at), and with `stub`, the rows' labels too."""

    TARGETS = ("cell", "row", "column")
    #: The comparisons of a `test`
    TESTS = tuple(_TESTS)

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        self._check_style(params)
        for key in ("on", "spanners"):
            if params.get(key) is not None:
                raise StepError(f"A highlight is on the body's cells: it doesn't take '{key}'")
        ways = [k for k in ("values", "pattern", "test", "between") if params.get(k) is not None]
        if len(ways) != 1:
            raise StepError(
                "'highlight' table step needs one test of the cells' values: values, pattern, "
                "test (and value), or between"
            )
        values = params.get("values")
        if values is not None and not (
            isinstance(values, list)
            and values
            and all(v is None or isinstance(v, (str, int, float)) for v in values)
        ):
            raise StepError(f"A highlight's values are text, numbers, or null, not {values!r}")
        pattern = params.get("pattern")
        if pattern is not None:
            _text(params, self.kind, "pattern")
            try:
                re.compile(pattern)
            except re.error as e:
                raise StepError(f"A highlight's pattern isn't a regular expression: {e}") from e
        test, value = params.get("test"), params.get("value")
        if test is not None and test not in _TESTS:
            raise StepError(f"A highlight's test is {', '.join(_TESTS)}, not {test!r}")
        if (test is None) != (value is None):
            raise StepError("A highlight's test and value go together, like test: <, value: 0")
        if value is not None and not (isinstance(value, str) or _is_number(value)):
            raise StepError(f"A highlight's value is text or a number, not {value!r}")
        between = params.get("between")
        if between is not None and not (
            isinstance(between, list)
            and len(between) == 2
            and (
                all(_is_number(b) for b in between) or all(isinstance(b, str) for b in between)
            )
            and between[0] <= between[1]
        ):
            raise StepError(
                f"A highlight's between is a low and a high value (numbers, or text), not "
                f"{between!r}"
            )
        target = params.get("target", "cell")
        if target not in self.TARGETS:
            raise StepError(f"A highlight's target is cell, row, or column, not {target!r}")
        if not isinstance(params.get("stub", False), bool):
            raise StepError(f"'stub' is true or false, not {params['stub']!r}")

    def _compared(self, params: dict[str, Any]) -> list[Any]:
        """The values the cells are compared with (not null)."""
        if params.get("test") is not None:
            return [params["value"]]
        return [v for v in params.get("values") or params.get("between") or [] if v is not None]

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        compared = self._compared(params)
        for column in self.columns(params):
            dtype = schema[column]
            if dtype == pl.Null or not compared:
                continue
            if dtype == pl.Boolean:
                wanted, fits = "true or false", all(isinstance(v, bool) for v in compared)
            elif dtype.is_numeric():
                wanted, fits = "a number", all(_is_number(v) for v in compared)
            else:
                wanted, fits = "text, in quotes", all(isinstance(v, str) for v in compared)
            if not fits:
                raise StepError(f"{column} is {dtype}: compare it with {wanted}")
            if dtype.is_temporal() and params.get("values") is not None:
                one = compared[0]
                raise StepError(
                    f"{column} is {dtype}, so = '{one}' (text) matches none of its values: "
                    f"compare them as text, like when >= '{one}', or by a pattern, like when "
                    f"matches '^{one}'"
                )

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {"style": self._styles(params)}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("where"):
            kwargs["rows"] = _where(params["where"])
        if params.get("values") is not None:
            kwargs["values"] = list(params["values"])
        elif params.get("pattern") is not None:
            kwargs["pattern"] = params["pattern"]
        elif params.get("test") is not None:
            kwargs["fn"] = _Test(params["test"], params["value"])
        else:
            kwargs["fn"] = _Test("between", tuple(params["between"]))
        if params.get("target", "cell") != "cell":
            kwargs["targets"] = params["target"]
        if params.get("stub"):
            kwargs["extents"] = ["body", "stub"]
        return [("tab_style_body", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        columns = self.columns(params)
        if not columns or params.get("target", "cell") != "cell":
            return None  # (gt's looks at the stub too, and styles whole rows and columns)
        kwargs = {"style": self._r_styles(params), "columns": r_columns(columns)}
        if params.get("where"):
            rows = sql_condition_r(params["where"])
            if rows is None:
                return None
            kwargs["rows"] = rows
        values, compared = params.get("values"), self._compared(params)
        if values == [None]:
            kwargs["fn"] = "function(x) is.na(x)"
        elif values is not None:
            if None in values:
                return None
            kwargs["values"] = r_value(list(values))
        elif params.get("pattern") is not None:  # (gt's pattern is for text only)
            kwargs["fn"] = f"function(x) grepl({r_string(params['pattern'])}, x, perl = TRUE)"
        elif not all(_is_number(v) for v in compared):
            return None  # (R compares text in its locale's order)
        elif params.get("test") is not None:
            kwargs["fn"] = f"function(x) x {params['test']} {r_value(params['value'])}"
        else:
            low, high = (r_value(v) for v in params["between"])
            kwargs["fn"] = f"function(x) x >= {low} & x <= {high}"
        if params.get("stub"):
            kwargs["extents"] = r_value(["body", "stub"])
        return [_r_call("tab_style_body", **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Highlight {', '.join(self.columns(params)) or 'cells'}"


@table_step_type("footnote")
class FootnoteStep(TableStepType):
    """A footnote, marked on the title, the subtitle, columns' labels, or (with `where`, a
    SQL condition) the columns' cells in the rows where it holds; or unmarked."""

    required = ("text",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "text")
        if params.get("on") not in (None, "title", "subtitle"):
            raise StepError(f"A footnote is on the title or subtitle, not {params['on']!r}")
        if params.get("on") and params.get("columns"):
            raise StepError("A footnote is on the title, the subtitle, or columns: one of them")
        _cols(params, self.kind, required=False)
        _text(params, self.kind, "where", required=False)
        if params.get("where") and not params.get("columns"):
            raise StepError(
                "A footnote's where is on columns' cells: footnote 'text' on revenue where "
                "revenue > 1000"
            )

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {"footnote": params["text"]}
        if params.get("on"):
            kwargs["locations"] = _call(f"loc.{params['on']}")
        elif params.get("where"):
            rows = _where(params["where"])
            kwargs["locations"] = _call("loc.body", columns=self.columns(params), rows=rows)
        elif self.columns(params):
            kwargs["locations"] = _call("loc.column_labels", columns=self.columns(params))
        return [("tab_footnote", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = {"footnote": r_string(params["text"])}
        if params.get("on"):
            kwargs["locations"] = _r_call("cells_title", groups=r_string(params["on"]))
        elif params.get("where"):
            rows = sql_condition_r(params["where"])
            if rows is None:
                return None
            columns = r_columns(self.columns(params))
            kwargs["locations"] = _r_call("cells_body", columns=columns, rows=rows)
        elif self.columns(params):
            kwargs["locations"] = _r_call(
                "cells_column_labels", columns=r_columns(self.columns(params))
            )
        return [_r_call("tab_footnote", **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Footnote: {params['text']}"


@table_step_type("source")
class SourceStep(TableStepType):
    """A source note, under the table."""

    required = ("text",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "text")

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("tab_source_note", {"source_note": params["text"]})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [_r_call("tab_source_note", source_note=r_string(params["text"]))]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Source: {params['text']}"


@table_step_type("stylize")
class StylizeStep(TableStepType):
    """One of GT's six looks (1 to 6), in a color."""

    required = ("style",)

    def check(self, params: dict[str, Any]) -> None:
        style = params["style"]
        if not isinstance(style, int) or isinstance(style, bool) or not 1 <= style <= 6:
            raise StepError(f"A look (stylize) is 1 to 6, not {style!r}")
        color = params.get("color")
        if color is not None and color not in STYLIZE_COLORS:
            raise StepError(f"A look's color is {', '.join(STYLIZE_COLORS)}, not {color!r}")

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"style": params["style"]}
        if params.get("color") is not None:
            kwargs["color"] = params["color"]
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("opt_stylize", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [_r_call("opt_stylize", **{k: r_value(v) for k, v in self._kwargs(params).items()})]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Look {params['style']}"


@table_step_type("theme")
class ThemeStep(TableStepType):
    """A theme (GT's `opt_theme`): the table's colors (its background, its text's, its
    borders', its strong borders', its stripes', and an accent), font, and text size, with
    other colors on a dark page (`dark`); or a brand's (`brand`: true for the `_brand.yml`
    found from the working folder up, or its path, and `brand_dark`, the path of another
    brand's for a dark page). `mode` says when the dark colors show: on a dark page (auto,
    as every table's do), always (dark), or never (light). The table's own options win over
    its theme's. The HTML (and a PNG or PDF) shows a theme: the table's text and its other
    files show its light colors that they can."""

    COLORS = ("background", "foreground", "border", "border_strong", "stripe", "accent")
    #: The colors a theme has on a dark page
    DARK = ("background", "foreground", "border", "border_strong", "stripe")
    MODES = ("auto", "light", "dark")

    def check(self, params: dict[str, Any]) -> None:
        for key in (*self.COLORS, "font", "brand_dark"):
            _text(params, self.kind, key, required=False)
        size = params.get("size")
        if size is not None and not (isinstance(size, str) and PIXELS.fullmatch(size)):
            raise StepError(f"A theme's size is in pixels, like 14px, not {size!r}")
        dark = params.get("dark")
        if dark is not None and not (
            isinstance(dark, dict)
            and dark
            and all(k in self.DARK and isinstance(v, str) for k, v in dark.items())
        ):
            raise StepError(
                f"A theme's dark colors are its {', '.join(self.DARK)}, as text, not {dark!r}"
            )
        brand = params.get("brand")
        if brand is not None and not isinstance(brand, (bool, str)):
            raise StepError(
                "A theme's brand is true (for the _brand.yml found from the working folder "
                f"up) or its file's path, not {brand!r}"
            )
        if params.get("brand_dark") is not None and not brand:
            raise StepError("A brand's file for a dark page is for a brand's theme (brand)")
        own = [k for k in (*self.COLORS, "font", "size", "dark") if params.get(k) is not None]
        if brand and own:
            raise StepError(
                f"A theme is a brand's or its own colors and font, not both (it has {own[0]})"
            )
        if params.get("mode") not in (None, *self.MODES):
            raise StepError(f"A theme's mode is auto, light, or dark, not {params['mode']!r}")
        if not (brand or own or params.get("mode")):
            raise StepError(
                "'theme' table step needs colors (background, foreground, border, "
                "border_strong, stripe, accent), a font, a size, dark colors, a brand, or a mode"
            )

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {}
        brand = params.get("brand")
        if brand:
            path = "." if brand is True else brand  # (brand_yml looks from a folder up)
            dark = {"dark": params["brand_dark"]} if params.get("brand_dark") else {}
            kwargs["theme"] = _call("Theme.from_brand", path, **dark)
        else:
            tokens = {k: params[k] for k in (*self.COLORS, "font") if params.get(k) is not None}
            if params.get("size") is not None:
                tokens["font_size"] = params["size"]
            if params.get("dark"):
                colors = {k: params["dark"][k] for k in self.DARK if k in params["dark"]}
                tokens["dark"] = _call("Theme", **colors)
            if tokens:
                kwargs["theme"] = _call("Theme", **tokens)
        if params.get("mode") is not None:
            kwargs["mode"] = params["mode"]
        return [("opt_theme", kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return "Brand theme" if params.get("brand") else "Theme"


@table_step_type("stripe")
class StripeStep(TableStepType):
    """Shade every other row (in a color, if given)."""

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "color", required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        calls: list[tuple[str, dict[str, Any]]] = [("opt_row_striping", {})]
        if params.get("color"):
            calls.append(("tab_options", {"row_striping_background_color": params["color"]}))
        return calls

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        calls = ["opt_row_striping()"]
        if params.get("color"):
            color = r_string(params["color"])
            calls.append(_r_call("tab_options", **{"row.striping.background_color": color}))
        return calls

    def describe(self, params: dict[str, Any]) -> str:
        return "Stripe rows"


@table_step_type("substitute")
class SubstituteStep(TableStepType):
    """Show some values as other text: zeros (as `nil`, by default), values below a
    threshold (`<0.01`) or above one (`>=1e12`), or given values. `text` is what's shown
    (for small and large values, a pattern with `{x}` for the threshold)."""

    required = ("what",)
    #: What's substituted, GT's method for it, and its argument for the text
    WHAT: ClassVar[dict[str, tuple[str, str]]] = {
        "zero": ("sub_zero", "zero_text"),
        "small": ("sub_small_vals", "small_pattern"),
        "large": ("sub_large_vals", "large_pattern"),
        "values": ("sub_values", "replacement"),
    }

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        what = params["what"]
        if what not in self.WHAT:
            raise StepError(f"A substitute is for zero, small, large, or values, not {what!r}")
        threshold = params.get("threshold")
        if threshold is not None:
            if what not in ("small", "large"):
                raise StepError("A threshold is for small or large values")
            if not _is_number(threshold) or not math.isfinite(threshold):
                raise StepError(f"A threshold is a number, not {threshold!r}")
        values = params.get("values")
        if what == "values":
            if not (
                isinstance(values, list)
                and values
                and all(isinstance(v, str) or _is_number(v) for v in values)
            ):
                raise StepError("'substitute values' needs the values, as text or numbers")
        elif values is not None:
            raise StepError("A substitute's values are for substitute values")
        _text(params, self.kind, "text", required=what == "values")

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        if params["what"] == "values":
            return
        for column in self.columns(params):
            dtype = schema[column]
            if not (dtype.is_numeric() or dtype == pl.Null):
                raise StepError(
                    f"A substitute for {params['what']} values needs numbers, and {column} is "
                    f"{dtype}: cast it first (cast {column}: Float64)"
                )

    def _kwargs(self, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        what = params["what"]
        method, text = self.WHAT[what]
        kwargs: dict[str, Any] = {}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        if params.get("threshold") is not None:
            kwargs["threshold"] = params["threshold"]
        if what == "values":
            kwargs["values"] = list(params["values"])
        if params.get("text") is not None:
            kwargs[text] = params["text"]
        return method, kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [self._kwargs(params)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        method, kwargs = self._kwargs(params)
        written = {k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()}
        return [_r_call(method, **written)]

    def describe(self, params: dict[str, Any]) -> str:
        what = {"zero": "zeros", "small": "small values", "large": "large values"}
        return f"Show {what.get(params['what'], 'values')} as text"


@table_step_type("merge")
class MergeStep(TableStepType):
    """Merge columns into the first of them (hiding the rest): as a range (`1–5`), a value
    and its uncertainty (`1 ± 0.2`), a count and its percentage (`10 (10%)`), or by a
    pattern of them, where `{0}` is the first column's value, `{1}` the next's, and on."""

    required = ("columns",)
    #: Each way to merge two columns, GT's method for it, and its arguments for them
    AS: ClassVar[dict[str, tuple[str, str, str]]] = {
        "range": ("cols_merge_range", "col_begin", "col_end"),
        "uncertainty": ("cols_merge_uncert", "col_val", "col_uncert"),
        "n_pct": ("cols_merge_n_pct", "col_n", "col_pct"),
    }

    def check(self, params: dict[str, Any]) -> None:
        columns = _cols(params, self.kind)
        if len(columns) < 2:
            raise StepError("'merge' table step merges two or more columns")
        how, pattern = params.get("as"), params.get("pattern")
        if how is not None and pattern is not None:
            raise StepError("A merge is as range, uncertainty, or n_pct, or by a pattern: one")
        if how is not None:
            if how not in self.AS:
                raise StepError(
                    f"A merge is as range, uncertainty, or n_pct (or a pattern), not {how!r}"
                )
            if len(columns) != 2:
                raise StepError(f"A merge as {how} is of two columns, not {len(columns)}")
        if pattern is not None:
            _text(params, self.kind, "pattern")
            used = {int(n) for n in re.findall(r"\{(\d+)\}", pattern)}
            if not used or max(used) >= len(columns):
                raise StepError(
                    f"A merge's pattern has {{0}} to {{{len(columns) - 1}}} for its columns' "
                    f"values, like '{{0}}–{{1}}', not {pattern!r}"
                )

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        columns = self.columns(params)
        how = params.get("as")
        if how is not None:
            method, first, second = self.AS[how]
            return [(method, {first: columns[0], second: columns[1]})]
        kwargs: dict[str, Any] = {"columns": columns}
        if params.get("pattern") is not None:
            kwargs["pattern"] = params["pattern"]
        return [("cols_merge", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        columns = self.columns(params)
        how = params.get("as")
        if how is not None:
            method, first, second = self.AS[how]
            return [_r_call(method, **{first: r_name(columns[0]), second: r_name(columns[1])})]
        kwargs = {"columns": r_columns(columns)}
        if params.get("pattern") is not None:  # (gt counts the columns from 1)
            one_based = re.sub(r"\{(\d+)\}", lambda m: f"{{{int(m[1]) + 1}}}", params["pattern"])
            kwargs["pattern"] = r_string(one_based)
        return [_r_call("cols_merge", **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Merge {', '.join(self.columns(params))}"


@table_step_type("stubhead")
class StubheadStep(TableStepType):
    """A label over the stub, the row labels' column."""

    required = ("label",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "label")

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("tab_stubhead", {"label": params["label"]})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return [_r_call("tab_stubhead", label=r_string(params["label"]))]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Stubhead: {params['label']}"


@table_step_type("indent")
class IndentStep(TableStepType):
    """Indent rows' labels in the stub: the rows with given labels (`rows`), or where a SQL
    condition holds (`where`); to a level, 0 to 5, or one more than they are."""

    def check(self, params: dict[str, Any]) -> None:
        rows, where = params.get("rows"), params.get("where")
        if (rows is None) == (where is None):
            raise StepError("'indent' table step needs rows (their labels) or where (a condition)")
        if rows is not None and not (
            isinstance(rows, list) and rows and all(isinstance(r, str) for r in rows)
        ):
            raise StepError(f"An indent's rows are the stub's labels, as text, not {rows!r}")
        _text(params, self.kind, "where", required=False)
        level = params.get("level")
        if level is not None and (
            not isinstance(level, int) or isinstance(level, bool) or not 0 <= level <= 5
        ):
            raise StepError(f"An indent's level is 0 to 5, not {level!r}")

    def _rows(self, params: dict[str, Any]) -> Any:
        if params.get("rows") is not None:
            return list(params["rows"])
        return _where(params["where"])

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {"rows": self._rows(params)}
        if params.get("level") is not None:
            kwargs["indent"] = params["level"]
        return [("tab_stub_indent", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        if params.get("rows") is not None:
            rows = r_value(list(params["rows"]))
        else:
            rows = sql_condition_r(params["where"])
            if rows is None:
                return None
        kwargs = {"rows": rows}
        if params.get("level") is not None:
            kwargs["indent"] = r_value(params["level"])
        return [_r_call("tab_stub_indent", **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Indent {', '.join(params['rows']) if params.get('rows') else 'rows'}"


#: Each summary aggregate in R's gt (`fns`)
_R_AGGS = {
    "sum": "~ sum(., na.rm = TRUE)", "mean": "~ mean(., na.rm = TRUE)",
    "median": "~ median(., na.rm = TRUE)", "min": "~ min(., na.rm = TRUE)",
    "max": "~ max(., na.rm = TRUE)", "count": "~ sum(!is.na(.))", "sd": "~ sd(., na.rm = TRUE)",
}  # fmt: skip


@table_step_type("summary")
class SummaryStep(TableStepType):
    """Summary rows: aggregates (`aggs`: each row's label and its aggregate) of columns, or
    of all the numeric ones; for the whole table, or for each group (`per_group`); at the
    bottom, or the top (`side`); formatted as a format says (`as`, and its options)."""

    required = ("aggs",)

    def check(self, params: dict[str, Any]) -> None:
        aggs = params["aggs"]
        if not (isinstance(aggs, dict) and aggs and all(isinstance(k, str) and k for k in aggs)):
            raise StepError(
                "'summary' table step's 'aggs' gives each row's label its aggregate, like "
                "{Total: sum}"
            )
        for label, agg in aggs.items():
            if agg not in SUMMARY_AGGS:
                raise StepError(
                    f"A summary's aggregate is {', '.join(SUMMARY_AGGS)}, not {agg!r} "
                    f"(for {label})"
                )
        _cols(params, self.kind, required=False)
        if not isinstance(params.get("per_group", False), bool):
            raise StepError(f"'per_group' is true or false, not {params['per_group']!r}")
        if params.get("side", "bottom") not in ("bottom", "top"):
            raise StepError(f"A summary's side is bottom or top, not {params['side']!r}")
        kind = params.get("as")
        if kind is None:
            given = [o for o in FORMAT_OPTIONS if _given(params, o)]
            if given:
                raise StepError(f"A summary's {given[0]} is its format's: give the format (as)")
        elif kind not in SUMMARY_FORMATS:
            raise StepError(f"A summary's format is {', '.join(SUMMARY_FORMATS)}, not {kind!r}")
        else:
            check_format(kind, params)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        if all(agg == "count" for agg in params["aggs"].values()):
            return
        for column in self.columns(params):
            dtype = schema[column]
            if not (dtype.is_numeric() or dtype == pl.Null):
                raise StepError(
                    f"A summary aggregates numbers, and {column} is {dtype}: cast it first "
                    f"(cast {column}: Float64)"
                )

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        columns = self.columns(params)
        of = _call("pl.col", *columns) if columns else _call("pl.selectors.numeric")
        fns = {
            label: _method(of, "std" if agg == "sd" else agg)
            for label, agg in params["aggs"].items()
        }
        kwargs: dict[str, Any] = {"fns": fns}
        kind = params.get("as")
        if kind is not None:
            options = tuple(format_kwargs(kind, params).items())
            kwargs["fmt"] = _Fn(f"vals.{FORMAT_SPECS[kind].method}", options)
        if params.get("side") == "top":
            kwargs["side"] = "top"
        return [("summary_rows" if params.get("per_group") else "grand_summary_rows", kwargs)]

    def apply(self, table: Any, params: dict[str, Any]) -> Any:
        try:
            return super().apply(table, params)
        except ValueError as e:
            if "requires row groups" not in str(e):
                raise
            raise StepError(
                "A summary per group needs the rows in groups first: group by a column"
            ) from None

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        columns = self.columns(params)
        fns = [f"{r_name(label)} = {_R_AGGS[agg]}" for label, agg in params["aggs"].items()]
        kwargs = {
            "columns": r_columns(columns) if columns else "where(is.numeric)",
            "fns": _r_call("list", *fns),
        }
        kind = params.get("as")
        if kind is not None:
            written = r_format_args(kind, params) or {}
            kwargs["fmt"] = "~ " + _r_call(FORMAT_SPECS[kind].method, ".", **written)
        if params.get("side") == "top":
            kwargs["side"] = r_string("top")
        method = "summary_rows" if params.get("per_group") else "grand_summary_rows"
        return [_r_call(method, **kwargs)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Summary: {', '.join(params['aggs'])}"


@table_step_type("options")
class OptionsStep(TableStepType):
    """The table's options: its font (by name, from Google Fonts with `google`, or a stack
    of fonts), its text's size, its width, its background, its header's alignment, its
    rows' padding (`padding`, and `hpadding` across), its labels in capitals (`caps`), an
    outline, and its footnotes' marks."""

    MARKS = ("numbers", "letters", "standard", "extended")
    #: The options, and the ones that are flags
    KEYS = (
        "font", "google", "stack", "size", "width", "background", "header", "padding",
        "hpadding", "caps", "outline", "outline_color", "outline_weight", "marks",
    )  # fmt: skip
    FLAGS = ("google", "caps", "outline")

    def check(self, params: dict[str, Any]) -> None:
        if not any(
            params.get(k) if k in self.FLAGS else params.get(k) is not None
            for k in self.KEYS
            if k not in ("outline_color", "outline_weight")
        ):
            raise StepError(
                "'options' table step needs a font, stack, size, width, background, header, "
                "padding, hpadding, caps, outline, or marks"
            )
        for key in self.FLAGS:
            if not isinstance(params.get(key, False), bool):
                raise StepError(f"'{key}' is true or false, not {params[key]!r}")
        for key in ("font", "background", "outline_color"):
            _text(params, self.kind, key, required=False)
        if params.get("google") and params.get("font") is None:
            raise StepError("google is for a font from Google Fonts: give its name (font)")
        if params.get("stack") not in (None, *FONT_STACKS):
            raise StepError(f"A font stack is {', '.join(FONT_STACKS)}, not {params['stack']!r}")
        for key in ("size", "outline_weight"):
            value = params.get(key)
            if value is not None and not (isinstance(value, str) and PIXELS.fullmatch(value)):
                what = key.replace("_", " ")
                raise StepError(f"The table's {what} is in pixels, like 14px, not {value!r}")
        width = params.get("width")
        if width is not None and not (isinstance(width, str) and WIDTH.fullmatch(width)):
            raise StepError(
                f"The table's width is in pixels or a percentage (800px or 100%), not {width!r}"
            )
        if params.get("header") not in (None, "left", "center", "right"):
            raise StepError(f"A header is left, center, or right, not {params['header']!r}")
        for key in ("padding", "hpadding"):
            value = params.get(key)
            if value is not None and not (_is_number(value) and 0 <= value <= 3):
                raise StepError(f"'{key}' is a scale from 0 to 3 (1 is as it is), not {value!r}")
        if params.get("marks") not in (None, *self.MARKS):
            raise StepError(
                f"A footnote's marks are {', '.join(self.MARKS)}, not {params['marks']!r}"
            )
        if (params.get("outline_color") or params.get("outline_weight")) and not params.get(
            "outline"
        ):
            raise StepError("An outline's color and weight need the outline (outline: true)")

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        calls: list[tuple[str, dict[str, Any]]] = []
        font: dict[str, Any] = {}
        if params.get("font") is not None:
            name = params["font"]
            font["font"] = _call("google_font", name) if params.get("google") else name
        if params.get("stack") is not None:
            font["stack"] = params["stack"]
        if font:
            calls.append(("opt_table_font", font))
        options = {
            arg: params[key]
            for key, arg in (("size", "table_font_size"), ("width", "table_width"),
                             ("background", "table_background_color"))  # fmt: skip
            if params.get(key) is not None
        }
        if options:
            calls.append(("tab_options", options))
        if params.get("header") is not None:
            calls.append(("opt_align_table_header", {"align": params["header"]}))
        if params.get("padding") is not None:
            calls.append(("opt_vertical_padding", {"scale": params["padding"]}))
        if params.get("hpadding") is not None:
            calls.append(("opt_horizontal_padding", {"scale": params["hpadding"]}))
        if params.get("caps"):
            calls.append(("opt_all_caps", {}))
        if params.get("outline"):
            outline = {}
            if params.get("outline_color"):
                outline["color"] = params["outline_color"]
            if params.get("outline_weight"):
                outline["width"] = params["outline_weight"]
            calls.append(("opt_table_outline", outline))
        if params.get("marks") is not None:
            calls.append(("opt_footnote_marks", {"marks": params["marks"]}))
        return calls

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        out = []
        for method, kwargs in self.calls(params):
            if method == "tab_options":
                kwargs = {r_option(k): v for k, v in kwargs.items()}
            written = {}
            for k, v in kwargs.items():
                if isinstance(v, _Call):  # (google_font("Inter"))
                    written[k] = _r_call("google_font", r_string(v.args[0]))
                elif method == "opt_table_outline" and k == "width":
                    written[k] = r_px(v)
                else:
                    written[k] = r_value(v)
            out.append(_r_call(method, **written))
        return out

    def describe(self, params: dict[str, Any]) -> str:
        given = [k for k in self.KEYS if params.get(k) not in (None, False)]
        return "Options: " + ", ".join(k for k in given if k not in ("google", "outline_color",
                                                                    "outline_weight"))


@table_step_type("interactive")
class InteractiveStep(TableStepType):
    """Make the table's HTML interactive (GT's `opt_interactive`): its rows sorted by a click
    on a column's label, and in pages (of `page` rows, 10 by default, or all on one, with
    `paginate` false); with a search box (`search`), a filter for each column (`filters`),
    columns resized by dragging their edges (`resize`), the row under the pointer
    highlighted (`highlight`), and compact rows (`compact`). Only the HTML is interactive: a
    PNG or a PDF shows it as it opens (its first page), and the table's text and its other
    files show all its rows, as they are."""

    #: The options that are flags, and GT's argument for each
    FLAGS: ClassVar[dict[str, str]] = {
        "search": "use_search", "filters": "use_filters", "resize": "use_resizers",
        "highlight": "use_highlight", "compact": "use_compact_mode",
    }  # fmt: skip

    def check(self, params: dict[str, Any]) -> None:
        for key in (*self.FLAGS, "paginate"):
            if not isinstance(params.get(key, False), bool):
                raise StepError(f"'{key}' is true or false, not {params[key]!r}")
        page = params.get("page")
        if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
            raise StepError(f"A page is a number of rows, 1 or more, not {page!r}")
        if page is not None and params.get("paginate") is False:
            raise StepError("A page's rows are for a table in pages, not all its rows on one")

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {arg: True for key, arg in self.FLAGS.items() if params.get(key)}
        if params.get("page") is not None:
            kwargs["page_size_default"] = params["page"]
        if params.get("paginate") is False:
            kwargs["use_pagination"] = False
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("opt_interactive", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        written = {k: r_value(v) for k, v in self._kwargs(params).items()}
        return [_r_call("opt_interactive", **written)]

    def describe(self, params: dict[str, Any]) -> str:
        return "Interactive"


#: GT methods a `gt` step can't call: they save, show, or run other code
_DENIED = frozenset(
    {"gtsave", "save", "show", "pipe", "write_raw_html", "open", "exec", "eval", "compile"}
)
_DENIED_PREFIXES = ("write_", "sink_", "read_", "scan_")
#: Names a `gt` step's chain can use (beyond the safe builtins)
GT_NAMES = ("gt", "loc", "style", "pl", "px", "pct", "md", "html", "google_font")
#: GT methods with no R equivalent Sweet writes
_R_UNTRANSLATED = frozenset(
    {"with_locale", "with_id", "pipe", "save", "gtsave", "show", "write_raw_html", "as_raw_html"}
)


def _chain(code: str) -> tuple[ast.Expression, list[ast.Call]]:
    """A `gt` step's code, checked: one chain of GT methods on `gt` (and its calls, in order)."""
    tree = _check_expression_source(code)
    calls: list[ast.Call] = []
    node = tree.body
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        calls.append(node)
        node = node.func.value
    if not calls or not (isinstance(node, ast.Name) and node.id == "gt"):
        raise StepError(
            "A gt step is a chain of GT methods on gt, like "
            f"gt.tab_options(table_font_size='12px'), not {code!r}"
        )
    for n in ast.walk(tree):
        name = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ""
        if name in _DENIED or name.startswith(_DENIED_PREFIXES):
            raise StepError(f"A gt step can't call {name}: it changes how the table looks, only")
        if isinstance(n, ast.Name) and n.id not in GT_NAMES and n.id not in _SAFE_BUILTINS:
            raise StepError(f"A gt step can use {', '.join(GT_NAMES)}, not {n.id}")
    if sum(isinstance(n, ast.Name) and n.id == "gt" for n in ast.walk(tree)) != 1:
        raise StepError("A gt step uses gt once, at the start of its chain")
    return tree, calls[::-1]


def _r_literal(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and (
        node.value is None or isinstance(node.value, (str, int, float, bool))
    ):
        return r_value(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _r_literal(node.operand)
        return None if inner is None else f"-{inner}"
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_r_literal(e) for e in node.elts]
        return None if None in items else "c(" + ", ".join(items) + ")"  # type: ignore[arg-type]
    return None


@table_step_type("gt")
class GtStep(TableStepType):
    """Any other GT methods, as a chain on `gt`: `gt.tab_options(table_font_size='12px')`."""

    required = ("code",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "code")
        _chain(params["code"])

    def apply(self, table: Any, params: dict[str, Any]) -> Any:
        tree, _ = _chain(params["code"])
        names = {**_namespace(), "gt": table}
        result = eval(compile(tree, "<gt>", "eval"), {"__builtins__": _SAFE_BUILTINS}, names)
        if not isinstance(result, _great_tables().GT):
            raise StepError(f"A gt step makes a table (GT), not {type(result).__name__}")
        return result

    def python(self, params: dict[str, Any]) -> list[str]:
        code = params["code"]
        _, calls = _chain(code)
        lines = []
        for call in calls:
            whole = ast.get_source_segment(code, call) or ast.unparse(call)
            on = call.func.value  # type: ignore[attr-defined]
            before = ast.get_source_segment(code, on) or ast.unparse(on)
            lines.append(whole[len(before) :].strip().lstrip("."))
        return lines

    def imports(self, params: dict[str, Any]) -> set[str]:
        tree, _ = _chain(params["code"])
        return {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id in GT_NAMES and n.id not in ("gt", "pl")
        }

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        _, calls = _chain(params["code"])
        written = []
        for call in calls:
            method = call.func.attr  # type: ignore[attr-defined]
            if method in _R_UNTRANSLATED:
                return None
            args = [_r_literal(a) for a in call.args]
            kwargs = []
            for k in call.keywords:
                if k.arg is None:
                    return None
                # (R's tab_options names its options with dots: table.font.size)
                name = r_option(k.arg) if method == "tab_options" else k.arg
                kwargs.append((name, _r_literal(k.value)))
            if None in args or any(v is None for _, v in kwargs):
                return None
            written.append(_r_call(method, *args, **dict(kwargs)))  # type: ignore[arg-type]
        return written

    def describe(self, params: dict[str, Any]) -> str:
        return params["code"]


# -----------------------------------------------------------------------------
# Building, checking, showing, and saving tables
# -----------------------------------------------------------------------------

#: The order of `GT()`'s arguments, as Sweet writes them
_GT_ARGS = ("rowname_col", "groupname_col", "locale")


def gt_args(steps: list[TableStep]) -> dict[str, Any]:
    """The arguments the (enabled) steps pass to `GT()` (the last of each kind wins)."""
    args: dict[str, Any] = {}
    for step in steps:
        if step.enabled:
            args.update(step.gt_args())
    return {k: args[k] for k in _GT_ARGS if k in args}


def text_group(steps: list[TableStep], schema: pl.Schema | None = None) -> str | None:
    """The group column the table casts to text, if the (enabled) steps group the rows by
    a column that isn't (or whose type `schema` doesn't say). A group's label is text: the
    outputs Great Tables makes through gridwell need it to be, and `order` names the groups
    as text."""
    group = gt_args(steps).get("groupname_col")
    if group is None or (schema is not None and group in schema and _fits("text", schema[group])):
        return None
    return group


def build_table(frame: Frame, steps: list[TableStep], *, id: str = TABLE_ID) -> Any:
    """The GT table the (enabled) steps make of `frame`'s data."""
    GT = _great_tables().GT
    df = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    active = [s for s in steps if s.enabled]
    for step in active:
        try:
            step.validate(df.schema)
        except StepError as e:
            raise StepError(f"Table step '{step.label}' failed: {_why(e)}") from e
    cast = text_group(active, df.schema)
    try:
        if cast is not None:
            df = df.with_columns(pl.col(cast).cast(pl.String))
        table = GT(df, **gt_args(active), id=id)
    except Exception as e:
        raise StepError(f"The table couldn't be made: {_why(e)}") from e
    for step in active:
        try:
            table = step.apply(table)
        except StepError as e:
            where = step.params.get("where")
            named = isinstance(where, str) and re.search(rf"\b{re.escape(cast or '')}\b", where)
            if cast is None or not named:
                raise
            raise StepError(
                f"{e} ({cast} groups the rows, so in the table its values are text: compare "
                "it to text, in quotes)"
            ) from e
    return table


def check_table(frame: Frame, steps: list[TableStep]) -> None:
    """Make and render the steps' table of `frame`'s first rows, raising a StepError that
    names the first step it fails at (if it does)."""
    head = frame.head(CHECK_ROWS)
    head = head.collect() if isinstance(head, pl.LazyFrame) else head
    active = [s for s in steps if s.enabled]
    try:
        build_table(head, active).as_raw_html()
        return
    except Exception as e:
        error = e
    for n in range(1, len(active) + 1):
        try:
            build_table(head, active[:n]).as_raw_html()
        except Exception as e:
            step = active[n - 1]
            why = _why(e).removeprefix(f"Table step '{step.label}' failed: ")
            raise StepError(f"Table step '{step.label}' failed: {why}") from e
    raise StepError(f"The table couldn't be made: {_why(error)}") from error


def check_step(frame: Frame, steps: list[TableStep], step: TableStep) -> None:
    """Check `step`, added after `steps`: it fits `frame`'s columns, and the table still
    renders with it (unless it didn't before: that's for the step it fails at to mend)."""
    head = frame.head(CHECK_ROWS)
    head = head.collect() if isinstance(head, pl.LazyFrame) else head
    step.validate(head.schema)
    try:
        check_table(head, [*steps, step])
    except StepError:
        try:
            check_table(head, steps)
        except StepError:
            return
        raise


def table_warning(rows: int) -> str | None:
    """What to say about a table of `rows` rows, if it's long for a presentation table."""
    if rows <= TABLE_ROWS:
        return None
    return (
        f"The table has {rows:,} rows: a presentation table is usually far fewer "
        "(filter or aggregate the data first)"
    )


def is_table_path(path: str | Path, has_steps: bool) -> bool:
    """Whether a file at `path` is the table rather than the data (a renderer saves it).
    An .xlsx is the table only if there are table steps: else it's the data, as a
    spreadsheet."""
    suffix = Path(str(path)).suffix.lower()
    if suffix == ".xlsx":
        return has_steps
    return renderer_for(path) is not None


# -----------------------------------------------------------------------------
# Scripts
# -----------------------------------------------------------------------------


def python_table(
    steps: list[TableStep], output: str | None = None, schema: pl.Schema | None = None
) -> tuple[list[str], list[str]]:
    """The imports and lines of a Python script's table: `table = (GT(df) ...)`, made
    from `df` (whose types `schema` says, if they're known), then saved at `output` if
    given."""
    active = [s for s in steps if s.enabled]
    names: set[str] = set()
    for step in active:
        names |= step.imports()
    imports = ["from great_tables import " + ", ".join(["GT", *sorted(names)])]
    args = "".join(f", {k}={_python(v)}" for k, v in gt_args(active).items())
    data = "df"
    cast = text_group(active, schema)
    if cast is not None:  # (As `build_table` makes it)
        data = f"df.with_columns(pl.col({_python(cast)}).cast(pl.String))"
    lines = ["table = (", f"    GT({data}{args}, id={_python(TABLE_ID)})"]
    for step in active:
        calls = step.to_python()
        if not calls:
            continue
        lines.append(f"    # {step.label}")
        if step.note:
            lines.append(f"    # {step.note}")
        lines += [f"    {call}" for call in calls]
    lines.append(")")
    if output is not None:
        renderer = renderer_for(output)
        if renderer is None:
            raise StepError(f"A table isn't saved as {Path(output).suffix or 'that'}")
        imports += renderer.imports
        lines.append(renderer.python.format(path=_python(output)))
    return imports, lines


def r_untranslated(steps: list[TableStep]) -> list[TableStep]:
    """The (enabled) steps Sweet can't write in R's gt."""
    return [s for s in steps if s.enabled and s.to_r() is None]


def r_table(steps: list[TableStep], output: str | None = None) -> list[str]:
    """An R script's table: `table <- gt(df) |> ...`, then saved at `output` if given.
    A step Sweet can't write in R is a comment saying so."""
    active = [s for s in steps if s.enabled]
    args = {k: r_value(v) for k, v in gt_args(active).items()}
    lines = ["table <- " + _r_call("gt", "df", **args, id=r_string(TABLE_ID))]
    last = 0  # (The line that gets " |>" if another call comes)
    for step in active:
        calls = step.to_r()
        if calls is None:
            lines.append(f"  # Not translated: {step.label}")
            continue
        if not calls:
            continue
        lines.append(f"  # {step.label}")
        for call in calls:
            lines[last] += " |>"
            lines.append(f"  {call}")
            last = len(lines) - 1
    if output is not None:
        lines.append(r_save(output, bool(active)))
    return lines


def r_save(output: str, has_steps: bool) -> str:
    """An R script's last line: saving the table at `output`, if it's a table's file, or
    else the data, or a comment saying why it can't."""
    suffix = Path(output).suffix.lower()
    if is_table_path(output, has_steps):
        if suffix in R_SUFFIXES:
            return f"gtsave(table, {r_string(output)})"
        return f"# gt can't save a table as {suffix}: the Python script can"
    if suffix == ".csv":
        return f'write.csv(df, {r_string(output)}, row.names = FALSE, na = "")'
    return f"# The R script saves the data only as .csv: the Python script can save it as {suffix}"
