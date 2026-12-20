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
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from .registry import Registry
from .steps import (
    _SAFE_BUILTINS,
    STEP_TYPES,
    Frame,
    Step,
    StepError,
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
#: What a table is saved as, by suffix. (An .xlsx is the table only when there are table
#: steps: otherwise it's the data, as a spreadsheet.)
TABLE_SUFFIXES = (
    ".html", ".htm", ".tex", ".typ", ".rtf", ".svg", ".txt", ".docx", ".pptx", ".xlsx",
)  # fmt: skip
#: Suffixes Sweet can't save a table as yet (but R's gt can)
LATER_SUFFIXES = (".png", ".pdf")
#: Suffixes R's gt saves a table as (`gtsave`)
R_SUFFIXES = (".html", ".htm", ".rtf", ".docx", ".tex", ".ltx", ".png", ".pdf")

#: Number formats (`format`)
FORMATS = ("number", "integer", "currency", "percent", "date")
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
#: A column width: pixels or a percentage of the table's width
WIDTH = re.compile(r"\d+(?:\.\d+)?(?:px|%)")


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


def _call(name: str, *args: Any, **kwargs: Any) -> _Call:
    return _Call(name, args, tuple(kwargs.items()))


def _namespace() -> dict[str, Any]:
    gt = _great_tables()
    return {
        "loc": gt.loc, "style": gt.style, "pl": pl, "px": gt.px, "pct": gt.pct, "md": gt.md,
        "html": gt.html, "google_font": gt.google_font,
    }  # fmt: skip


def _made(value: Any, names: dict[str, Any]) -> Any:
    """`value`, with its `_Call`s made."""
    if isinstance(value, _Call):
        root, *attrs = value.name.split(".")
        function = names[root]
        for attr in attrs:
            function = getattr(function, attr)
        args = [_made(a, names) for a in value.args]
        return function(*args, **{k: _made(v, names) for k, v in value.kwargs})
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
        return f"{value.name}({', '.join(parts)})"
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
    if isinstance(value, _Call):
        found = {value.name.split(".")[0]}
        for item in [*value.args, *(v for _, v in value.kwargs)]:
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
            raise StepError(
                f"'{self.kind}' table step is missing parameter(s): {', '.join(missing)}"
            )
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
    """Group the rows by a column's values, under a heading for each."""

    required = ("column",)
    argument = "groupname_col"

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
    """Align columns (or all of them) left, center, or right."""

    required = ("align",)

    def check(self, params: dict[str, Any]) -> None:
        if params["align"] not in ("left", "center", "right"):
            raise StepError(f"'align' is left, center, or right, not {params['align']!r}")
        _cols(params, self.kind, required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {"align": params["align"]}
        if self.columns(params):
            kwargs["columns"] = self.columns(params)
        return [("cols_align", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = {"align": r_string(params["align"])}
        if self.columns(params):
            kwargs["columns"] = r_columns(self.columns(params))
        return [_r_call("cols_align", **kwargs)]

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


@table_step_type("format")
class FormatStep(TableStepType):
    """Format columns' values: as numbers, whole numbers, money, percentages, or dates."""

    required = ("columns", "as")

    #: The params each format takes, beyond `columns` and `as`
    OPTIONS: ClassVar[dict[str, tuple[str, ...]]] = {
        "number": ("decimals",),
        "integer": (),
        "currency": ("currency", "decimals"),
        "percent": ("decimals", "scaled"),
        "date": ("style",),
    }

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind)
        kind = params["as"]
        if kind not in FORMATS:
            raise StepError(f"A format is {', '.join(FORMATS)}, not {kind!r}")
        allowed = self.OPTIONS[kind]
        for option in ("decimals", "currency", "scaled", "style"):
            value = params.get(option)
            if value is None or (option == "scaled" and value is True):
                continue
            if option not in allowed:
                raise StepError(f"A {kind} format doesn't take '{option}'")
            if option == "decimals" and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise StepError(f"'decimals' is a whole number, 0 or more, not {value!r}")
            if option == "currency" and not isinstance(value, str):
                raise StepError(f"'currency' is a currency's code (like USD), not {value!r}")
            if option == "scaled" and not isinstance(value, bool):
                raise StepError(f"'scaled' is true or false, not {value!r}")
            if option == "style" and value not in DATE_STYLES:
                raise StepError(
                    f"Unknown date style {value!r}. Date styles are: {', '.join(DATE_STYLES)}"
                )

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def check_types(self, params: dict[str, Any], schema: pl.Schema) -> None:
        kind = params["as"]
        for column in self.columns(params):
            dtype = schema[column]
            if kind == "date":
                fits = dtype.base_type() in (pl.Date, pl.Datetime)
            else:
                fits = dtype.is_numeric() or dtype == pl.Null
            if not fits:
                needs = "dates" if kind == "date" else "numbers"
                to = "Date" if kind == "date" else "Float64"
                raise StepError(
                    f"A {kind} format needs {needs}, and {column} is {dtype}: cast it first "
                    f"(cast {column}: {to})"
                )

    def _kwargs(self, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        kind = params["as"]
        kwargs: dict[str, Any] = {"columns": self.columns(params)}
        if kind == "currency" and params.get("currency") is not None:
            kwargs["currency"] = params["currency"]
        if kind in ("number", "currency", "percent") and params.get("decimals") is not None:
            kwargs["decimals"] = params["decimals"]
        if kind == "percent" and params.get("scaled") is False:
            kwargs["scale_values"] = False
        if kind == "date" and params.get("style") is not None:
            kwargs["date_style"] = params["style"]
        return f"fmt_{kind}", kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [self._kwargs(params)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        method, kwargs = self._kwargs(params)
        written = {
            k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()
        }
        return [_r_call(method, **written)]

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
    """Color cells by their values, along a palette (and over a domain: low, high)."""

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

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind)

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"columns": self.columns(params)}
        for key in ("palette", "domain"):
            if params.get(key) is not None:
                kwargs[key] = params[key]
        return kwargs

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("data_color", self._kwargs(params))]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = self._kwargs(params)
        written = {k: r_columns(v) if k == "columns" else r_value(v) for k, v in kwargs.items()}
        return [_r_call("data_color", **written)]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Color {', '.join(self.columns(params))}"


@table_step_type("style")
class StyleStep(TableStepType):
    """Make cells bold or italic, or color their text or fill, in columns (or all) and
    rows where a SQL condition holds (or all)."""

    def check(self, params: dict[str, Any]) -> None:
        _cols(params, self.kind, required=False)
        if not any(params.get(k) for k in ("bold", "italic", "fill", "color")):
            raise StepError("'style' table step needs bold, italic, fill, or color")
        for key in ("bold", "italic"):
            if not isinstance(params.get(key, False), bool):
                raise StepError(f"'{key}' is true or false, not {params[key]!r}")
        for key in ("fill", "color", "where"):
            _text(params, self.kind, key, required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def _parts(self, params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        text: dict[str, Any] = {}
        if params.get("bold"):
            text["weight"] = "bold"
        if params.get("italic"):
            text["style"] = "italic"
        if params.get("color"):
            text["color"] = params["color"]
        return text, params.get("fill") or None

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        text, fill = self._parts(params)
        styles = ([_call("style.text", **text)] if text else []) + (
            [_call("style.fill", color=fill)] if fill else []
        )
        body: dict[str, Any] = {}
        if self.columns(params):
            body["columns"] = self.columns(params)
        if params.get("where"):
            body["rows"] = _call("pl.sql_expr", float_literals(params["where"]))
        style = styles[0] if len(styles) == 1 else styles
        return [("tab_style", {"style": style, "locations": _call("loc.body", **body)})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        text, fill = self._parts(params)
        styles = [_r_call("cell_text", **{k: r_string(v) for k, v in text.items()})] if text else []
        if fill:
            styles.append(_r_call("cell_fill", color=r_string(fill)))
        body = {}
        if self.columns(params):
            body["columns"] = r_columns(self.columns(params))
        if params.get("where"):
            rows = sql_condition_r(params["where"])
            if rows is None:
                return None
            body["rows"] = rows
        style = styles[0] if len(styles) == 1 else _r_call("list", *styles)
        return [_r_call("tab_style", style=style, locations=_r_call("cells_body", **body))]

    def describe(self, params: dict[str, Any]) -> str:
        return f"Style {', '.join(self.columns(params)) or 'cells'}"


@table_step_type("footnote")
class FootnoteStep(TableStepType):
    """A footnote, marked on the title, the subtitle, or columns' labels (or unmarked)."""

    required = ("text",)

    def check(self, params: dict[str, Any]) -> None:
        _text(params, self.kind, "text")
        if params.get("on") not in (None, "title", "subtitle"):
            raise StepError(f"A footnote is on the title or subtitle, not {params['on']!r}")
        if params.get("on") and params.get("columns"):
            raise StepError("A footnote is on the title, the subtitle, or columns: one of them")
        _cols(params, self.kind, required=False)

    def columns(self, params: dict[str, Any]) -> list[str]:
        return _cols(params, self.kind, required=False)

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kwargs: dict[str, Any] = {"footnote": params["text"]}
        if params.get("on"):
            kwargs["locations"] = _call(f"loc.{params['on']}")
        elif self.columns(params):
            kwargs["locations"] = _call("loc.column_labels", columns=self.columns(params))
        return [("tab_footnote", kwargs)]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        kwargs = {"footnote": r_string(params["text"])}
        if params.get("on"):
            kwargs["locations"] = _r_call("cells_title", groups=r_string(params["on"]))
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


@table_step_type("stripe")
class StripeStep(TableStepType):
    """Shade every other row."""

    def calls(self, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [("opt_row_striping", {})]

    def to_r(self, params: dict[str, Any]) -> list[str] | None:
        return ["opt_row_striping()"]

    def describe(self, params: dict[str, Any]) -> str:
        return "Stripe rows"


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
                name = k.arg.replace("_", ".") if method == "tab_options" else k.arg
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
    try:
        table = GT(df, **gt_args(active), id=id)
    except Exception as e:
        raise StepError(f"The table couldn't be made: {_why(e)}") from e
    for step in active:
        table = step.apply(table)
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


def table_text(table: Any, *, width: int | None = None, color: bool = False) -> str:
    """The table drawn in text (with box drawing), at most `width` columns wide. With
    `color`, cells have their fills (a `color` step's, or `stripe`'s) as well as their text
    colors."""
    import gridwell

    options: dict[str, Any] = {"color": color, "background_colors": color}
    if width:
        options["max_width"] = width
    text = gridwell.Table.from_gt(table).render_ansi(**options).rstrip("\n")
    return _readable(text) if color else text


_SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _readable(text: str) -> str:
    """Give a fill with no text color of its own (`style fill 'lightyellow'`, say) black or
    white text, whichever reads on it: else it's the terminal's, which may not."""
    out, at, fg = [], 0, False
    for m in _SGR.finditer(text):
        out.append(text[at : m.start()])
        at = m.end()
        codes = m.group(1)
        if codes in ("", "0", "39"):
            fg = False
        elif codes.startswith("38;") or re.fullmatch(r"3[0-7]|9[0-7]", codes):
            fg = True
        out.append(m.group(0))
        fill = re.fullmatch(r"48;2;(\d+);(\d+);(\d+)", codes)
        if fill and not fg and not re.match(r"\x1b\[38;", text[at:]):
            r, g, b = (int(n) for n in fill.groups())
            light = 0.299 * r + 0.587 * g + 0.114 * b > 140
            out.append("\x1b[38;2;0;0;0m" if light else "\x1b[38;2;255;255;255m")
            fg = True
    out.append(text[at:])
    return "".join(out)


def table_warning(rows: int) -> str | None:
    """What to say about a table of `rows` rows, if it's long for a presentation table."""
    if rows <= TABLE_ROWS:
        return None
    return (
        f"The table has {rows:,} rows: a presentation table is usually far fewer "
        "(filter or aggregate the data first)"
    )


def is_table_path(path: str | Path, has_steps: bool) -> bool:
    """Whether a file at `path` is the table rather than the data. An .xlsx is the table
    only if there are table steps."""
    suffix = Path(str(path)).suffix.lower()
    if suffix == ".xlsx":
        return has_steps
    return suffix in TABLE_SUFFIXES or suffix in LATER_SUFFIXES


def save_table(table: Any, path: str | Path) -> Path:
    """Save a GT table at `path`, as its suffix says: HTML from GT; LaTeX, Typst, RTF,
    SVG, text, Word, PowerPoint, and Excel through gridwell."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in LATER_SUFFIXES:
        raise StepError(f"Sweet can't save a table as {suffix} yet: save it as .svg or .html")
    if suffix not in TABLE_SUFFIXES:
        raise StepError(
            f"A table is saved as {', '.join(TABLE_SUFFIXES)}, "
            f"not {suffix or 'a file without a suffix'}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in (".html", ".htm"):
        path.write_text(table.as_raw_html(make_page=True), encoding="utf-8")
    else:
        import gridwell

        gridwell.Table.from_gt(table).save(str(path))
    return path


# -----------------------------------------------------------------------------
# Scripts
# -----------------------------------------------------------------------------


def python_table(steps: list[TableStep], output: str | None = None) -> tuple[list[str], list[str]]:
    """The imports and lines of a Python script's table: `table = (GT(df) ...)`, made
    from `df`, then saved at `output` if given."""
    active = [s for s in steps if s.enabled]
    names: set[str] = set()
    for step in active:
        names |= step.imports()
    imports = ["from great_tables import " + ", ".join(["GT", *sorted(names)])]
    args = "".join(f", {k}={_python(v)}" for k, v in gt_args(active).items())
    lines = ["table = (", f"    GT(df{args}, id={_python(TABLE_ID)})"]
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
        if Path(output).suffix.lower() in (".html", ".htm"):
            lines.append(f"table.write_raw_html({_python(output)}, make_page=True)")
        else:
            imports.append("import gridwell")
            lines.append(f"gridwell.Table.from_gt(table).save({_python(output)})")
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
