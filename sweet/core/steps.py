"""Steps: the unit of change in Sweet.

Every change to a sheet (a filter, a cast, a cell edit, a free-form Polars or
SQL snippet) is a `Step`: a small, serializable record of *what* to do. A
registered `StepType` knows *how* to do it, and how to render it as Polars code
and (for most steps) as DuckDB SQL. Steps whose result depends on row order (sort,
fill down or up, dedupe) number the rows first, so their SQL keeps Polars' order.

Structured steps call the Polars API directly instead of evaluating strings.
Expression parameters may be written in either language:

- ``expr``: a Polars expression, e.g. ``pl.col("revenue") > 0``
- ``sql``:  a SQL expression, e.g. ``revenue > 0`` (applied via ``pl.sql_expr``)

Sweet's SQL is DuckDB's dialect: SQL expressions evaluated by Polars are adjusted
so that ``/`` is true (float) division, as in DuckDB, rather than Polars'
PostgreSQL-style integer division. A step therefore gives the same result in the
session, in exported Polars code, and in exported SQL.

Steps written with ``sql`` expressions can be exported to both Polars and SQL.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from .registry import Registry


class StepError(ValueError):
    """Raised when a step has invalid parameters or fails to apply."""


class NotExportable(StepError):
    """Raised when a step can't be rendered in the requested language."""


# -----------------------------------------------------------------------------
# The Step record
# -----------------------------------------------------------------------------


@dataclass
class Step:
    """A serializable description of one change to a sheet.

    Attributes:
        kind: Registered step type name (e.g. "filter", "cast", "sql").
        params: Parameters for the step type.
        id: Stable identifier, unique within a pipeline.
        author: Who created the step ("human", "agent:<name>", ...).
        enabled: Disabled steps are kept in the pipeline but skipped.
        description: Optional human-readable label. Defaults to the step
            type's own description of `params`.
        note: Optional line for the person about why the step is there. A
            demonstration shows it under the step's caption.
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
    def type(self) -> StepType:
        return STEP_TYPES.get(self.kind)

    @property
    def stateful(self) -> bool:
        """Whether the step needs to see all rows at once (vs. row-by-row)."""
        return self.type.is_stateful(self.params)

    @property
    def label(self) -> str:
        """The step's description, or else its line (see `sweet.core.text_form`), or else
        its type's description of it."""
        from .text_form import step_line

        return self.description or step_line(self) or self.type.describe(self.params)

    def validate(self) -> None:
        self.type.validate(self.params)

    def apply(self, df: Frame) -> Frame:
        """Apply to a DataFrame or LazyFrame (returning the same kind).

        Step types that can't run lazily collect the LazyFrame first.
        """
        self.validate()
        try:
            if isinstance(df, pl.LazyFrame) and not self.type.lazy:
                return self.type.apply(df.collect(), self.params).lazy()
            result = self.type.apply(df, self.params)
            if isinstance(result, pl.LazyFrame):
                result.collect_schema()  # Surface plan errors now, not at first fetch
            return result
        except StepError:
            raise
        except Exception as e:
            raise self.failure(df, e) from e

    def failure(self, df: Frame, error: Exception) -> StepError:
        """The StepError for `error`, raised applying this step to `df` (or reading the
        result, for a LazyFrame). It says why in plain words if the step type can tell."""
        try:
            why = self.type.explain(df, self.params)
        except Exception:
            why = None
        why = why or _missing_column(df, error) or error
        return StepError(f"Step '{self.label}' failed: {why}")

    def to_polars(self) -> str:
        """Render as a Polars expression producing the new `df`.

        Raises:
            NotExportable: If the step's type has no Polars form (a plugin's may not).
        """
        try:
            return self.type.to_polars(self.params)
        except NotImplementedError:
            raise self._no_polars() from None

    def to_polars_statements(self) -> str:
        """Render as Python statement(s) that update `df`."""
        try:
            return self.type.to_polars_statements(self.params)
        except NotImplementedError:
            raise self._no_polars() from None

    def _no_polars(self) -> NotExportable:
        return NotExportable(f"Step '{self.label}' ({self.kind}) can't be written as Polars code")

    def to_sql(self, input_ref: str, columns: list[str] | None = None) -> str:
        """Render as a DuckDB query reading from `input_ref`.

        Raises:
            NotExportable: If this step has no SQL equivalent.
        """
        if isinstance(self.params.get("sql"), str):
            try:  # (Written in as it is, an expression that isn't one can make other SQL)
                sql_expr(self.params["sql"])
            except Exception as e:
                why = str(e).split("\n\n")[0].strip()
                raise NotExportable(f"Step '{self.label}' can't be exported to SQL: {why}") from e
        sql = self.type.to_sql(self.params, input_ref, columns)
        if sql is None:
            raise NotExportable(
                f"Step '{self.label}' ({self.kind}) can't be exported to SQL. "
                f"Rewrite it with a SQL expression or export the pipeline as Polars."
            )
        return sql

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
    def from_dict(cls, d: dict[str, Any] | str) -> Step:
        """A step from its dict form: its `kind` and `params`, or its line as `do` (with
        any params the line doesn't say), or just its line (see `sweet.core.text_form`)."""
        from .table_steps import TABLE_STEP_TYPES
        from .text_form import parse_step

        def data_step(step: Any, line: str) -> Any:
            if step.kind in TABLE_STEP_TYPES:
                raise StepError(
                    f"'{line}' is a table step: it goes under the pipeline's table:, not steps:"
                )
            return step

        if isinstance(d, str):
            return data_step(parse_step(d), d)
        if "do" in d:
            if "kind" in d:
                raise StepError(f"A step has 'do' (its line) or 'kind', not both: {d!r}")
            if not isinstance(d["do"], str):
                raise StepError(f"A step's 'do' is its line, as text: {d!r}")
            parsed = data_step(parse_step(d["do"]), d["do"])
            kind, params = parsed.kind, {**parsed.params, **(d.get("params") or {})}
        elif "kind" in d:
            kind, params = d["kind"], dict(d.get("params") or {})
            if kind in TABLE_STEP_TYPES:
                raise StepError(
                    f"'{kind}' is a table step: it goes under the pipeline's table:, not steps:"
                )
        else:
            raise StepError(f"Step is missing 'kind': {d!r}")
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


# -----------------------------------------------------------------------------
# Step types
# -----------------------------------------------------------------------------


class StepType:
    """A kind of step: what it does to a frame, and how it's written as Polars code and SQL.

    Each of Sweet's steps (and each a plugin adds, with `@plugin.step_type`) is a subclass,
    registered under its kind. A plugin's subclass sets the class attributes below that its
    line needs, and has `apply` (and should have `to_polars`).

    Attributes:
        kind: The step's verb: its line starts with it (set by the decorator).
        required: The params the step needs, given in order in its line.
        options: The params it can do without: a line gives each after the required ones,
            as its name and value (`zscore fare into fare_z`).
        column_params: The params that name a column (a line gives the name bare, or in
            double quotes).
        column_list_params: The params that are lists of columns (a line gives names and
            ranges: `a, c..e`).
        example: A line of this kind, for help and errors (`zscore fare into fare_z`).
        imports: What a script with the step imports, beyond Polars
            (`("import numpy as np",)`).
        stateful: Whether the step needs all the rows at once (a sort's does), rather than
            working row by row.
        lazy: Whether `apply` works on a LazyFrame (otherwise the frame is collected first).
        columns_from_data: Whether the result's columns come from the data's values (a
            pivot's do), so an empty frame can't tell what they'll be.
        makes_sheet: Whether the result is a table of its own (a model's results, say),
            rather than the data changed: the viewer's command line makes it a new sheet,
            as `#` makes a sheet of a column's counts, and leaves the sheet as it was.
    """

    kind: ClassVar[str] = ""
    stateful: ClassVar[bool] = False
    lazy: ClassVar[bool] = True
    columns_from_data: ClassVar[bool] = False
    makes_sheet: ClassVar[bool] = False
    required: ClassVar[tuple[str, ...]] = ()
    options: ClassVar[tuple[str, ...]] = ()
    column_params: ClassVar[tuple[str, ...]] = ()
    column_list_params: ClassVar[tuple[str, ...]] = ()
    example: ClassVar[str] = ""
    imports: ClassVar[tuple[str, ...]] = ()

    def validate(self, params: dict[str, Any]) -> None:
        """Make sure `params` are what the step needs (by default, that it has each of
        `required`).

        Raises:
            StepError: Saying what's wrong with them.
        """
        missing = [k for k in self.required if k not in params]
        if missing:
            said = "a parameter" if len(missing) == 1 else "parameters"
            raise StepError(f"'{self.kind}' step is missing {said}: {', '.join(missing)}")

    def is_stateful(self, params: dict[str, Any]) -> bool:
        """Whether a step with these params needs all rows at once (default: `stateful`)."""
        return self.stateful

    def apply(self, df: pl.DataFrame, params: dict[str, Any]) -> pl.DataFrame:
        """The step, done to `df` (a LazyFrame, too, if the step is `lazy`)."""
        raise NotImplementedError

    def to_polars(self, params: dict[str, Any]) -> str:
        """The step as a Polars expression of `df` (`df.filter(pl.col('fare') > 0)`), for
        scripts and the steps panel's code."""
        raise NotImplementedError

    def to_polars_statements(self, params: dict[str, Any]) -> str:
        """The step as Python statements that leave its result in `df` (by default,
        `df = ` and `to_polars`)."""
        return f"df = {self.to_polars(params)}"

    def to_sql(
        self, params: dict[str, Any], input_ref: str, columns: list[str] | None
    ) -> str | None:
        """The step as a DuckDB query of `input_ref` (a table, or a query in parentheses),
        whose columns are `columns` if they're known; or None, if it has no SQL."""
        return None

    def describe(self, params: dict[str, Any]) -> str:
        """The step in words, for where its line isn't shown (by default, its kind)."""
        return self.kind

    def explain(self, df: Frame, params: dict[str, Any]) -> str | None:
        """Why applying to `df` failed, in plainer words than the error's (or None)."""
        return None


STEP_TYPES: Registry[StepType] = Registry("step type")


def step_type(kind: str):
    """Class decorator registering a `StepType` subclass under `kind`."""

    def _register(cls: type[StepType]) -> type[StepType]:
        cls.kind = kind
        STEP_TYPES.register(kind, cls())
        return cls

    return _register


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
        "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    )
}  # fmt: skip


def _check_expression_source(code: str) -> ast.Expression:
    """Parse `code` as a single expression and reject dunder/private access."""
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as e:
        raise StepError(f"Invalid expression {code!r}: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise StepError(f"Access to private attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise StepError(f"Access to private name '{node.id}' is not allowed")
    return tree


def eval_polars_expr(code: str) -> pl.Expr:
    """Evaluate a Polars expression string in a restricted namespace."""
    tree = _check_expression_source(code)
    try:
        result = eval(compile(tree, "<expr>", "eval"), {"__builtins__": _SAFE_BUILTINS}, {"pl": pl})
    except Exception as e:
        raise StepError(f"Could not evaluate expression {code!r}: {e}") from e
    if not isinstance(result, pl.Expr):
        raise StepError(f"Expected a Polars expression, got {type(result).__name__}: {code!r}")
    return result


def sql_expr(sql: str) -> pl.Expr:
    """A Polars expression from a SQL expression.

    Polars SQL (2.0 and later) divides integers like DuckDB does (``7 / 2 = 3.5``), so
    expressions mean the same thing in a step, its Polars export, and its SQL export. A
    number with a point in it is a float in each (see `float_literals`).
    """
    return pl.sql_expr(float_literals(sql))


# A quoted string or name, or a number with a point in it (`0.1`, `1.`, `.5`)
_QUOTED_OR_DECIMAL = re.compile(
    r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|(?<![\w.])(\d+\.\d*|\.\d+)(?![\w.])"
)


def float_literals(sql: str) -> str:
    """`sql` with each number that has a point in it written as a float (`0.1` as `0.1e0`).

    Polars SQL and DuckDB both read `0.1` as a decimal, so `revenue * 0.1` would make a
    decimal column, where people expect a float (as `revenue / 3` makes).
    """

    def as_float(m: re.Match) -> str:
        number = m.group(1)
        if number is None:
            return m.group(0)  # (A quoted string or name)
        return f"{'0' if number.startswith('.') else ''}{number.rstrip('.')}e0"

    return _QUOTED_OR_DECIMAL.sub(as_float, sql)


# A quoted string or name, or `mean` called (for `aggregate_sql`)
_QUOTED_OR_MEAN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\b(mean)(?=\s*\()", re.IGNORECASE)


def aggregate_sql(sql: str) -> str:
    """An aggregate as Polars' SQL reads it: `mean(...)` (as DuckDB and `pivot` take it) as
    `avg(...)`, Polars' only name for it."""
    return _QUOTED_OR_MEAN.sub(lambda m: "avg" if m.group(1) else m.group(0), sql)


# A quoted date or time (`'1973-07-01'`, `'1973-07-01 12:00'`, `'12:30'`)
_QUOTED_TEMPORAL = re.compile(r"'(?:\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2})[^']*'")


def _as_query(sql: str) -> bool:
    """Whether a filter on `sql` runs as a query: when it has a date or a time written as
    text, which Polars' SQL compares to a date, datetime, or time column in a query (as DuckDB
    does), and not in an expression."""
    return bool(_QUOTED_TEMPORAL.search(sql))


def filter_sql(frame: pl.DataFrame | pl.LazyFrame, sql: str) -> pl.DataFrame | pl.LazyFrame:
    """`frame`'s rows for which `sql`, a SQL condition, is true, in their order.

    `d >= '1973-07-01'` compares the date column `d` to the date (see `_as_query`).
    """
    condition = sql_expr(sql)  # (One expression, so no ORDER BY or LIMIT follows it)
    if not _as_query(sql):
        return frame.filter(condition)
    return frame.sql(f"SELECT * FROM self WHERE {float_literals(sql)}")


def sql_holds(frame: pl.DataFrame, sql: str) -> pl.Series:
    """Whether `sql`, a SQL condition, is true for each of `frame`'s rows (null where it's
    unknown), as `filter_sql` reads it: `d >= '1973-07-01'` compares the date column `d` to
    the date. (A rule's check, and a live alert's.)"""
    condition = sql_expr(sql)  # (One expression, as in `filter_sql`)
    if not _as_query(sql):
        return frame.select(condition.alias("holds"))["holds"]
    return frame.sql(f"SELECT ({float_literals(sql)}) AS holds FROM self")["holds"]


def _expr_param(params: dict[str, Any], kind: str) -> pl.Expr:
    if "sql" in params:
        return sql_expr(params["sql"])
    if "expr" in params:
        return eval_polars_expr(params["expr"])
    raise StepError(f"'{kind}' step needs an 'expr' (Polars) or 'sql' parameter")


def _expr_code(params: dict[str, Any]) -> str:
    if "sql" in params:
        return f"pl.sql_expr({json.dumps(float_literals(params['sql']))})"
    return params["expr"]


def _expr_text(params: dict[str, Any]) -> str:
    return params.get("sql") or params.get("expr", "")


def _py(value: Any) -> str:
    """Render a scalar as Python source (strings with double quotes)."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    return repr(value)


def _list_py(values: list[Any]) -> str:
    return "[" + ", ".join(_py(v) for v in values) + "]"


def _cols_py(columns: list[str]) -> str:
    return "[" + ", ".join(json.dumps(c) for c in columns) + "]"


def q(name: str) -> str:
    """Quote a SQL identifier."""
    return '"' + str(name).replace('"', '""') + '"'


#: Words a column can't be called in SQL without quotes: DuckDB's and Polars' keywords,
#: and names that mean something else bare (true, current_date, ...)
SQL_KEYWORDS = frozenset(
    """
    all analyse analyze and anti any array as asc asof asymmetric at authorization between
    binary both by case cast check cluster collate collation column constraint create cross
    current_date current_time current_timestamp current_user default deferrable desc
    describe distinct do else end except exclude exists explain false fetch for foreign
    freeze from full glob group having ilike in initially inner intersect interval into is
    isnull join lambda lateral leading left like limit localtime localtimestamp natural not
    notnull null offset on only or order outer overlaps pivot pivot_longer pivot_wider
    placing positional primary qualify references returning right select semi session_user
    show similar some struct summarize symmetric table tablesample then to trailing trim
    true union unique unpack unpivot user using values variadic verbose view when where
    window with
    """.split()
)


def sql_name(name: str) -> str:
    """A column's name in SQL: bare where it can be (`revenue`), else quoted."""
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None
    return name if plain and name.lower() not in SQL_KEYWORDS else q(name)


#: Each row's position in a step's SQL input, for steps whose result depends on row order
ROW_N = "__sweet_n"
WHOLE_ROW, ROW_SOURCE = "__sweet_row", "__sweet_input"  # (A row as a struct, in DuckDB)


def _numbered(input_ref: str) -> str:
    """`input_ref` with each row's position as `ROW_N` (DuckDB keeps the input's order)."""
    return f"(SELECT *, row_number() OVER () AS {ROW_N} FROM {input_ref})"


def sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _columns(params: dict[str, Any], key: str = "columns") -> list[str]:
    cols = params.get(key)
    if isinstance(cols, str):
        return [cols]
    if not cols:
        raise StepError(f"Parameter '{key}' must name at least one column")
    return list(cols)


Frame = pl.DataFrame | pl.LazyFrame


def frame_schema(frame: Frame) -> pl.Schema:
    """A frame's schema (resolving a LazyFrame's plan if needed)."""
    return frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema


def columns_not_found(missing: list[str], names: list[str]) -> str:
    """The message for `missing` columns, with the column each looks like, if one does."""
    lower = {str(n).lower(): n for n in reversed(names)}  # (Ignoring case; the first wins)
    shown = []
    for name in missing:
        close = difflib.get_close_matches(str(name).lower(), list(lower), n=1, cutoff=0.7)
        shown.append(f"{name} (did you mean {lower[close[0]]}?)" if close else str(name))
    return f"{'Column' if len(shown) == 1 else 'Columns'} not found: {', '.join(shown)}"


def _missing_column(df: Frame, error: Exception) -> str | None:
    """`columns_not_found` for the column `error` (Polars' or DuckDB's) says isn't there."""
    found = re.search(
        r'unable to find column "([^"]+)"|Referenced column "([^"]+)" not found', str(error)
    )
    if found is None:
        return None
    return columns_not_found([found.group(1) or found.group(2)], frame_schema(df).names())


def _require_columns(df: Frame, columns: list[str]) -> None:
    names = frame_schema(df).names()
    missing = [c for c in columns if c not in names]
    if missing:
        raise StepError(columns_not_found(missing, names))


# Polars dtype names <-> DuckDB types, for `cast`.
_DTYPE_ALIASES: dict[str, str] = {
    "str": "String", "string": "String", "utf8": "String", "text": "String",
    "int": "Int64", "integer": "Int64", "float": "Float64", "double": "Float64",
    "bool": "Boolean", "boolean": "Boolean", "date": "Date", "datetime": "Datetime",
    "time": "Time", "categorical": "Categorical",
}  # fmt: skip

_SQL_TYPES: dict[str, str] = {
    "Int8": "TINYINT", "Int16": "SMALLINT", "Int32": "INTEGER", "Int64": "BIGINT",
    "UInt8": "UTINYINT", "UInt16": "USMALLINT", "UInt32": "UINTEGER", "UInt64": "UBIGINT",
    "Float32": "FLOAT", "Float64": "DOUBLE", "String": "VARCHAR", "Utf8": "VARCHAR",
    "Boolean": "BOOLEAN", "Date": "DATE", "Datetime": "TIMESTAMP", "Time": "TIME",
}  # fmt: skip


def normalize_dtype_name(name: str) -> str:
    """Map user-friendly names ("int", "str", "date") to Polars dtype names."""
    name = str(name).strip()
    if name.startswith("pl."):
        name = name[3:]
    return _DTYPE_ALIASES.get(name.lower(), name)


#: Polars' data types by name, for reading parameterized types like `Datetime(time_unit='ms')`
_DTYPE_NAMESPACE = {
    name: value
    for name in dir(pl)
    if isinstance(value := getattr(pl, name), type) and issubclass(value, pl.DataType)
}


def parse_dtype(name: str) -> pl.DataType:
    """Resolve a dtype name like "Int64", "date", or "Datetime(time_unit='ms')" (as
    `str(dtype)` writes it) to a Polars dtype."""
    normalized = normalize_dtype_name(name)
    if "(" in normalized:
        try:
            tree = _check_expression_source(normalized)
            dtype = eval(compile(tree, "<dtype>", "eval"), {"__builtins__": {}}, _DTYPE_NAMESPACE)
        except Exception:
            dtype = None
    else:
        dtype = getattr(pl, normalized, None)
    if dtype is None or not (
        isinstance(dtype, pl.DataType)
        or (isinstance(dtype, type) and issubclass(dtype, pl.DataType))
    ):
        raise StepError(f"Unknown data type '{name}'")
    return dtype


def dtype_name(dtype: pl.DataType) -> str:
    """The base name of a Polars dtype (e.g. Datetime(time_unit='us') -> 'Datetime')."""
    return dtype.base_type().__name__ if hasattr(dtype, "base_type") else str(dtype)


#: Text read as booleans (after trimming and lowercasing), as DuckDB reads it
BOOLEAN_TEXT = {
    "true": True, "false": False, "t": True, "f": False, "yes": True, "no": False,
    "y": True, "n": False, "1": True, "0": False,
}  # fmt: skip

#: Types Polars can't cast text to; text is parsed instead
_PARSED_TYPES = ("Date", "Datetime", "Time", "Boolean")


def _parse_text(
    expr: pl.Expr, dtype: pl.DataType, strict: bool, format: str | None = None
) -> pl.Expr:
    """Text `expr` read as `dtype` (one of `_PARSED_TYPES`): a date or a time in `format`
    (as `%m/%d/%Y`), or as Polars guesses it without one."""
    name = dtype_name(dtype)
    if name == "Date":
        return expr.str.to_date(format, strict=strict)
    if name == "Time":
        return expr.str.to_time(format, strict=strict)
    if name == "Datetime":
        if isinstance(dtype, pl.Datetime):
            return expr.str.to_datetime(
                format, time_unit=dtype.time_unit, time_zone=dtype.time_zone, strict=strict
            )
        return expr.str.to_datetime(format, strict=strict)
    default = {} if strict else {"default": None}
    return (
        expr.str.strip_chars()
        .str.to_lowercase()
        .replace_strict(BOOLEAN_TEXT, return_dtype=pl.Boolean, **default)
    )


def _parse_text_code(expr: str, dtype: str, strict: bool, format: str | None = None) -> str:
    """Polars code for `_parse_text` (`dtype` as written in a step's params)."""
    parsed = parse_dtype(dtype)
    name = dtype_name(parsed)
    flag = "" if strict else "strict=False"
    if name in ("Date", "Time"):
        args = [json.dumps(format)] if format else []
        return f"{expr}.str.to_{name.lower()}({', '.join([*args, flag] if flag else args)})"
    if name == "Datetime":
        args = [json.dumps(format)] if format else []
        if isinstance(parsed, pl.Datetime):
            args += [f"time_unit={parsed.time_unit!r}", f"time_zone={parsed.time_zone!r}"]
        return f"{expr}.str.to_datetime({', '.join([*args, flag] if flag else args)})"
    default = "" if strict else ", default=None"
    return (
        f"{expr}.str.strip_chars().str.to_lowercase()"
        f".replace_strict({BOOLEAN_TEXT!r}, return_dtype=pl.Boolean{default})"
    )


def cast_expr(
    expr: pl.Expr,
    source: pl.DataType,
    target: pl.DataType,
    *,
    strict: bool = True,
    numbers: bool = False,
    format: str | None = None,
) -> pl.Expr:
    """`expr` (of type `source`) as `target`. Text is parsed as dates, times, and booleans
    (which Polars won't cast it to), as SQL's CAST does: dates and times in `format`, if
    it's given (see `text_formats`). With `numbers`, text cast to a number is read for the
    number in it (see `number_text`)."""
    if source == pl.String and numbers and target.is_numeric():
        text = number_text(expr)
        if strict:  # Text with no number in it fails, as it does without `numbers`
            text = pl.coalesce(text, expr)
        return text.cast(target, strict=strict)
    if source == pl.String and dtype_name(target) in _PARSED_TYPES:
        return _parse_text(expr, target, strict, format)
    return expr.cast(target, strict=strict)


#: The formats `text_formats` tries for text read as dates, each with the shape of the text
#: it reads (a month's name in full for `%B`, as DuckDB reads it). None is a cast's own
#: reading, of dates written as ISO's are (2024-01-02), which needs no format.
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE_FORMATS: tuple[tuple[str | None, str], ...] = (
    (None, r"\d{4}-\d{1,2}-\d{1,2}"),
    ("%m/%d/%Y", r"\d{1,2}/\d{1,2}/\d{4}"),
    ("%d/%m/%Y", r"\d{1,2}/\d{1,2}/\d{4}"),
    ("%m/%d/%y", r"\d{1,2}/\d{1,2}/\d{2}"),
    ("%d/%m/%y", r"\d{1,2}/\d{1,2}/\d{2}"),
    ("%Y/%m/%d", r"\d{4}/\d{1,2}/\d{1,2}"),
    ("%d.%m.%Y", r"\d{1,2}\.\d{1,2}\.\d{4}"),
    ("%m-%d-%Y", r"\d{1,2}-\d{1,2}-\d{4}"),
    ("%d-%m-%Y", r"\d{1,2}-\d{1,2}-\d{4}"),
    ("%d-%b-%Y", r"\d{1,2}-[A-Za-z]{3}-\d{4}"),
    ("%d %b %Y", r"\d{1,2} [A-Za-z]{3} \d{4}"),
    ("%b %d, %Y", r"[A-Za-z]{3} \d{1,2}, \d{4}"),
    ("%d %B %Y", rf"\d{{1,2}} (?i:{_MONTHS}) \d{{4}}"),
    ("%B %d, %Y", rf"(?i:{_MONTHS}) \d{{1,2}}, \d{{4}}"),
    ("%Y%m%d", r"\d{8}"),
)
#: The same, for times of day (and the times in dates and times)
_TIME_FORMATS: tuple[tuple[str | None, str], ...] = (
    (None, r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?"),
    ("%I:%M %p", r"\d{1,2}:\d{2} [AaPp][Mm]"),
    ("%I:%M:%S %p", r"\d{1,2}:\d{2}:\d{2} [AaPp][Mm]"),
)


def _formats(target: str) -> list[tuple[str | None, str]]:
    """The formats `text_formats` tries for `target` (Date, Datetime, or Time)."""
    if target == "Date":
        return list(_DATE_FORMATS)
    if target == "Time":
        return list(_TIME_FORMATS)
    # A date alone, or a date and a time (a cast reads ISO's, with a space or a T, itself)
    iso_date, iso_time = _DATE_FORMATS[0][1], _TIME_FORMATS[0][1]
    out: list[tuple[str | None, str]] = [(None, rf"{iso_date}(?:[ T]{iso_time})?")]
    for date, date_shape in _DATE_FORMATS[1:]:
        out.append((date, date_shape))
        times = [("%H:%M:%S", r"\d{1,2}:\d{2}:\d{2}"), ("%H:%M", r"\d{1,2}:\d{2}")]
        for time, time_shape in [*times, *_TIME_FORMATS[1:]]:
            out.append((f"{date} {time}", rf"{date_shape} {time_shape}"))
    return out


def text_formats(columns: list[pl.Series], target: str) -> list[str | None]:
    """The formats that read every value of each text column in `columns` as `target`
    (Date, Datetime, or Time), one for each way of reading them, in the order of
    `_DATE_FORMATS`: `01/02/2024` reads as `%m/%d/%Y` (the 2nd of January) and as
    `%d/%m/%Y` (the 1st of February), and `01/13/2024` only as the first. None is a cast's
    own reading, with no format (of ISO's dates, as `2024-01-02`). Empty if no format reads
    them all."""
    values = [c.drop_nulls() for c in columns if c.dtype == pl.String]
    values = [v for v in values if v.len()]
    if not values or target not in ("Date", "Datetime", "Time"):
        return []
    found: list[tuple[str | None, list[pl.Series]]] = []
    for fmt, shape in _formats(target):
        if not all(v.str.contains(f"^(?:{shape})$").all() for v in values):
            continue
        parse = _parse_text(pl.col("v"), getattr(pl, target), True, fmt)
        try:
            read = [v.to_frame("v").select(parse)["v"] for v in values]
        except pl.exceptions.PolarsError:
            continue
        if not any(all(a.equals(b) for a, b in zip(read, other)) for _, other in found):
            found.append((fmt, read))  # (A format that reads them as another did isn't one)
    return [fmt for fmt, _ in found]


# Reading numbers in text: "(7)" as accounts write -7, then without currency signs, spaces,
# and thousands separators, the first number
_ACCOUNTING = r"^\((.*)\)$"
_NUMBER_NOISE = r"[\s$€£¥₹]"
_THOUSANDS_SEP = r",(\d{3})"
_FIRST_NUMBER = r"(-?(?:\d+(?:\.\d+)?|\.\d+))"


def number_text(expr: pl.Expr) -> pl.Expr:
    """The number in text, as text a cast reads: "$1,234.50" is 1234.50, "12%" is 12,
    "-€5" is -5, "1 234 kg" is 1234, and "(7)" (as accounts write it) is -7. Null where
    there's no number."""
    return (
        expr.str.strip_chars()
        .str.replace_all("−", "-", literal=True)
        .str.replace(_ACCOUNTING, "-${1}")
        .str.replace_all(_NUMBER_NOISE, "")
        .str.replace_all(_THOUSANDS_SEP, "${1}")
        .str.extract(_FIRST_NUMBER, 1)
    )


def _number_text_code(expr: str) -> str:
    """Polars code for `number_text`."""
    return (
        f"{expr}.str.strip_chars().str.replace_all('−', '-', literal=True)"
        f".str.replace({_ACCOUNTING!r}, '-${{1}}')"
        f".str.replace_all({_NUMBER_NOISE!r}, '')"
        f".str.replace_all({_THOUSANDS_SEP!r}, '${{1}}')"
        f".str.extract({_FIRST_NUMBER!r}, 1)"
    )


def _number_text_sql(expr: str) -> str:
    """DuckDB SQL for `number_text` (over `expr` as text)."""
    text = f"replace(trim(CAST({expr} AS VARCHAR)), '−', '-')"
    text = f"regexp_replace({text}, '{_ACCOUNTING}', '-\\1')"
    text = f"regexp_replace({text}, '{_NUMBER_NOISE}', '', 'g')"
    text = f"regexp_replace({text}, '{_THOUSANDS_SEP}', '\\1', 'g')"
    return f"NULLIF(regexp_extract({text}, '{_FIRST_NUMBER}', 1), '')"


def literal(value: Any, dtype: pl.DataType) -> pl.Expr:
    """`value` as a literal of `dtype`. Text is read as it's typed into a cell: numbers,
    ISO dates and times, and booleans as true/false (or yes/no, 1/0)."""
    if value is None:
        return pl.lit(None, dtype=dtype)
    if isinstance(value, float) and dtype.is_integer() and not value.is_integer():
        raise StepError(f"{value} isn't a whole number")
    if isinstance(value, str) and dtype != pl.String:
        return cast_expr(pl.lit(value.strip()), pl.String, dtype)
    return pl.lit(value).cast(dtype)


def literal_code(value: Any, dtype: str | None) -> str:
    """Polars code for `literal(value, dtype)` (`dtype` as `str(dtype)` writes it).
    Without a dtype, the plain value."""
    if dtype is None:
        return f"pl.lit({_py(value)})"
    name = normalize_dtype_name(dtype)
    if value is None:
        return f"pl.lit(None, dtype=pl.{name})"
    if isinstance(value, str) and dtype_name(parse_dtype(dtype)) in _PARSED_TYPES:
        return _parse_text_code(f"pl.lit({json.dumps(value.strip())})", dtype, True)
    return f"pl.lit({_py(value)}).cast(pl.{name})"


def literal_sql(value: Any, dtype: str | None) -> str:
    """DuckDB SQL for `literal(value, dtype)` (`dtype` as `str(dtype)` writes it)."""
    text = sql_literal(value)
    if not dtype:
        return text
    name = dtype_name(parse_dtype(dtype))
    if isinstance(value, str) and name == "Boolean":
        text = sql_literal(BOOLEAN_TEXT.get(value.strip().lower(), value))
    elif isinstance(value, str) and name != "String":
        text = sql_literal(value.strip())
    sql_type = _SQL_TYPES.get(name)
    return f"CAST({text} AS {sql_type})" if sql_type is not None else text


def typed_value(text: str, dtype: pl.DataType) -> Any:
    """Text typed for a cell of `dtype`, as a step's value: a number or boolean where the
    type is one, else the text (dates stay ISO text, which `literal` reads).

    Raises:
        StepError: If the text doesn't fit the type.
    """
    try:
        value = pl.select(literal(text, dtype)).item()
    except StepError:
        raise
    except Exception:
        raise StepError(f"{text!r} isn't a valid {dtype_name(dtype)}") from None
    return value if isinstance(value, (bool, int, float)) else text


def _cell_text(value: Any) -> str | None:
    """A cell value as the text `_parse_cells` reads (numbers as Python writes them)."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return str(int(value))
    return str(value)


def _clean_cells(texts: list[str | None], dtype: pl.DataType) -> list[str | None]:
    """Cell text as `_parse_cells` reads it: trimmed, and empty as null, outside text."""
    if dtype == pl.String:
        return texts
    return [t.strip() or None if t is not None else None for t in texts]


def _parse_cells(values: list[Any], dtype: pl.DataType, column: str | None = None) -> pl.Series:
    """Values for cells of `dtype` (text read as it's typed into a cell; empty text is
    null outside text columns) as a Series of `dtype`.

    Raises:
        StepError: Naming the first value that doesn't fit the type.
    """
    texts = _clean_cells([_cell_text(v) for v in values], dtype)
    if dtype == pl.String:
        return pl.Series(column or "", texts, dtype=pl.String)
    series = pl.Series("v", texts, dtype=pl.String)
    parsed = series.to_frame().select(cast_expr(pl.col("v"), pl.String, dtype, strict=False))
    parsed = parsed.to_series().rename(column or "")
    misfit = series.is_not_null() & parsed.is_null()
    if misfit.any():
        where = f" ({column})" if column else ""
        raise StepError(f"{texts[misfit.arg_true()[0]]!r} isn't a valid {dtype_name(dtype)}{where}")
    return parsed


def typed_values(texts: list[str | None], dtype: pl.DataType) -> list[Any]:
    """`typed_value` for many cells at once: numbers and booleans where the type is one,
    else the text. Empty text is null outside text columns.

    Raises:
        StepError: Naming the first text that doesn't fit the type.
    """
    parsed = _parse_cells(texts, dtype)
    if dtype.is_integer() or dtype.is_float() or dtype == pl.Boolean:
        return parsed.to_list()
    return _clean_cells([_cell_text(t) for t in texts], dtype)


def escape_regex(text: str) -> str:
    """`text` as a regular expression matching it literally, in Polars, DuckDB (RE2),
    and Python alike."""
    return "".join("\\" + ch if ch in "\\.+*?()|[]{}^$#&-~" else ch for ch in text)


#: How `replace` (and the viewer's find) match: text within cells, whole cells, or a
#: regular expression within cells
MATCH_MODES = ("text", "cell", "regex")


def find_pattern(find: str, match: str, ignore_case: bool) -> str | None:
    """The regular expression a text or regex search uses (None: search for `find` as
    literal text, matching case)."""
    if match == "regex":
        return f"(?i){find}" if ignore_case else find
    return "(?i)" + escape_regex(find) if ignore_case else None


def regex_problem(pattern: str) -> str | None:
    """What's wrong with a regular expression, in a few words (None if nothing)."""
    try:
        pl.select(pl.lit("").str.contains(pattern))
    except Exception as e:
        lines = [line.strip() for line in str(e).splitlines() if line.strip()]
        return next((ln[7:] for ln in lines if ln.startswith("error: ")), lines[0] if lines else "")
    return None


def _sql_replacement(replace: str) -> str | None:
    """A Polars (Rust regex) replacement as DuckDB's `regexp_replace` reads it: `$1` and
    `${1}` as `\\1`, and `$$` as `$`. None if it names a group, which DuckDB can't."""
    out, i = [], 0
    while i < len(replace):
        ch = replace[i]
        if ch == "$" and replace.startswith("$$", i):
            out.append("$")
            i += 2
            continue
        group = re.match(r"\$(?:\{([^}]*)\}|([A-Za-z0-9_]+))", replace[i:]) if ch == "$" else None
        if group is not None:
            name = group.group(1) if group.group(1) is not None else group.group(2)
            if not name.isdigit() or int(name) > 9:
                return None
            out.append(f"\\{int(name)}")
            i += group.end()
            continue
        out.append("\\\\" if ch == "\\" else ch)
        i += 1
    return "".join(out)


def _names(columns: list[str]) -> str:
    """Columns as a step's description lists them."""
    more = f" and {len(columns) - 3} more" if len(columns) > 3 else ""
    return ", ".join(columns[:3]) + more


# -----------------------------------------------------------------------------
# Built-in step types
# -----------------------------------------------------------------------------


@step_type("filter")
class FilterStep(StepType):
    """Keep rows matching a condition. Params: `expr` or `sql`."""

    def apply(self, df, params):
        if "sql" in params:
            return filter_sql(df, params["sql"])
        return df.filter(_expr_param(params, self.kind))

    def to_polars(self, params):
        if "sql" in params and _as_query(params["sql"]):
            query = f"SELECT * FROM self WHERE {float_literals(params['sql'])}"
            return f"df.sql({json.dumps(query)})"
        return f"df.filter({_expr_code(params)})"

    def to_sql(self, params, input_ref, columns):
        if "sql" not in params:
            return None
        return f"SELECT * FROM {input_ref} WHERE {float_literals(params['sql'])}"

    def describe(self, params):
        return f"Filter: {_expr_text(params)}"


@step_type("sort")
class SortStep(StepType):
    """Sort rows (stable). Params: `columns`, optional `descending` (bool or list of
    bools) and `nulls_last` (default False)."""

    stateful = True
    required = ("columns",)

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        return df.sort(
            cols,
            descending=params.get("descending", False),
            nulls_last=params.get("nulls_last", False),
            maintain_order=True,
        )

    def to_polars(self, params):
        extra = ", nulls_last=True" if params.get("nulls_last") else ""
        return (
            f"df.sort({_cols_py(_columns(params))}, "
            f"descending={params.get('descending', False)}{extra})"
        )

    def to_sql(self, params, input_ref, columns):
        cols = _columns(params)
        desc = params.get("descending", False)
        flags = desc if isinstance(desc, list) else [desc] * len(cols)
        nulls = " NULLS LAST" if params.get("nulls_last") else " NULLS FIRST"
        order = ", ".join(f"{q(c)}{' DESC' if d else ''}{nulls}" for c, d in zip(cols, flags))
        # Ties keep their order, as in Polars (DuckDB's ORDER BY alone isn't stable)
        return f"SELECT * EXCLUDE ({ROW_N}) FROM {_numbered(input_ref)} ORDER BY {order}, {ROW_N}"

    def describe(self, params):
        direction = "desc" if params.get("descending") else "asc"
        return f"Sort by: {', '.join(_columns(params))} ({direction})"


@step_type("select")
class SelectStep(StepType):
    """Keep only the given columns, in order. Params: `columns`."""

    required = ("columns",)

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        return df.select(cols)

    def to_polars(self, params):
        return f"df.select({_cols_py(_columns(params))})"

    def to_sql(self, params, input_ref, columns):
        return f"SELECT {', '.join(q(c) for c in _columns(params))} FROM {input_ref}"

    def describe(self, params):
        return f"Select columns: {', '.join(_columns(params))}"


@step_type("drop")
class DropStep(StepType):
    """Remove columns. Params: `columns`."""

    required = ("columns",)

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        return df.drop(cols)

    def to_polars(self, params):
        return f"df.drop({_cols_py(_columns(params))})"

    def to_sql(self, params, input_ref, columns):
        return f"SELECT * EXCLUDE ({', '.join(q(c) for c in _columns(params))}) FROM {input_ref}"

    def describe(self, params):
        return f"Drop columns: {', '.join(_columns(params))}"


@step_type("rename")
class RenameStep(StepType):
    """Rename columns. Params: `mapping` ({old: new})."""

    required = ("mapping",)

    def apply(self, df, params):
        mapping = dict(params["mapping"])
        _require_columns(df, list(mapping))
        return df.rename(mapping)

    def to_polars(self, params):
        return f"df.rename({json.dumps(dict(params['mapping']))})"

    def to_sql(self, params, input_ref, columns):
        renames = ", ".join(f"{q(a)} AS {q(b)}" for a, b in params["mapping"].items())
        return f"SELECT * RENAME ({renames}) FROM {input_ref}"

    def describe(self, params):
        return "Rename: " + ", ".join(f"{a} → {b}" for a, b in params["mapping"].items())


@step_type("move")
class MoveStep(StepType):
    """Move columns, keeping their order. Params: `columns`, plus `before` or `after` (a
    column), or `to` ("first" or "last").

    Positions are relative to other columns, so the step still means the same thing
    when an earlier step adds or removes columns.
    """

    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        cols = _columns(params)
        where = [k for k in ("before", "after", "to") if params.get(k) is not None]
        if len(where) != 1:
            raise StepError("'move' step needs one of 'before', 'after', or 'to'")
        if params.get("to") not in (None, "first", "last"):
            raise StepError("'to' must be 'first' or 'last'")
        if _anchor(params) in cols:
            raise StepError(f"Can't move '{_anchor(params)}' next to itself")

    def apply(self, df, params):
        return df.select(_moved(frame_schema(df).names(), params))

    def to_polars(self, params):
        cols = ", ".join(json.dumps(c) for c in _columns(params))
        if params.get("to") == "first":
            return f"df.select(pl.col({cols}), pl.exclude({cols}))"
        if params.get("to") == "last":
            return f"df.select(pl.exclude({cols}), pl.col({cols}))"
        return (
            f"df.select((others := {_others_code(params)})[:(at := {_at_code(params)})] "
            f"+ [{cols}] + others[at:])"
        )

    def to_polars_statements(self, params):
        if params.get("to"):
            return super().to_polars_statements(params)
        cols = ", ".join(json.dumps(c) for c in _columns(params))
        return (
            f"others = {_others_code(params)}\n"
            f"at = {_at_code(params)}\n"
            f"df = df.select(others[:at] + [{cols}] + others[at:])"
        )

    def to_sql(self, params, input_ref, columns):
        cols = ", ".join(q(c) for c in _columns(params))
        if params.get("to") == "first":
            return f"SELECT {cols}, * EXCLUDE ({cols}) FROM {input_ref}"
        if params.get("to") == "last":
            return f"SELECT * EXCLUDE ({cols}), {cols} FROM {input_ref}"
        if columns is None:
            return None
        return f"SELECT {', '.join(q(c) for c in _moved(columns, params))} FROM {input_ref}"

    def describe(self, params):
        where = params.get("to") or (
            f"before {params['before']}" if params.get("before") is not None
            else f"after {params.get('after')}"
        )  # fmt: skip
        return f"Move: {', '.join(_columns(params))} {where}"


def _anchor(params: dict[str, Any]) -> str | None:
    """The column a `move` step places columns next to (None for first/last)."""
    return params["before"] if params.get("before") is not None else params.get("after")


def _moved(names: list[str], params: dict[str, Any]) -> list[str]:
    """Column `names` in the order a `move` step leaves them."""
    cols, anchor = _columns(params), _anchor(params)
    missing = [c for c in [*cols, *([anchor] if anchor is not None else [])] if c not in names]
    if missing:
        raise StepError(columns_not_found(missing, names))
    others = [n for n in names if n not in cols]
    if params.get("to") == "first":
        return [*cols, *others]
    if params.get("to") == "last":
        return [*others, *cols]
    at = others.index(anchor) + (0 if params.get("before") is not None else 1)
    return [*others[:at], *cols, *others[at:]]


def _others_code(params: dict[str, Any]) -> str:
    """Code for the columns a `move` step doesn't move, in order."""
    return f"[c for c in df.collect_schema().names() if c not in {_cols_py(_columns(params))}]"


def _at_code(params: dict[str, Any]) -> str:
    after = " + 1" if params.get("before") is None else ""
    return f"others.index({json.dumps(_anchor(params))}){after}"


@step_type("cast")
class CastStep(StepType):
    """Change column types. Params: `columns` ({name: dtype}), optional `strict` (default
    True), optional `numbers` (default False): text cast to a number is read for the
    number in it, so "$1,234.50" is 1234.5 (see `number_text`); and optional `formats`
    ({name: format}), for text cast to a date or a time, as `%m/%d/%Y` (without one, it's
    read as Polars guesses, right for ISO's dates: see `text_formats`)."""

    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        if not isinstance(params["columns"], dict) or not params["columns"]:
            raise StepError("'cast' step needs 'columns' as a mapping of column -> type")
        for dtype in params["columns"].values():
            parse_dtype(dtype)
        formats = params.get("formats") or {}
        if not isinstance(formats, dict) or not all(isinstance(f, str) for f in formats.values()):
            raise StepError("'cast' step's 'formats' is a mapping of column -> format")
        for column in formats:
            dtype = params["columns"].get(column)
            if dtype is None or dtype_name(parse_dtype(dtype)) not in ("Date", "Datetime", "Time"):
                raise StepError(f"A format is for a column cast to a date or a time, not {column}")

    def apply(self, df, params):
        mapping = params["columns"]
        _require_columns(df, list(mapping))
        options = {"strict": params.get("strict", True), "numbers": params.get("numbers", False)}
        formats = params.get("formats") or {}
        schema = frame_schema(df)
        return df.with_columns(
            [
                cast_expr(pl.col(c), schema[c], parse_dtype(t), format=formats.get(c), **options)
                for c, t in mapping.items()
            ]
        )

    def to_polars(self, params):
        strict = params.get("strict", True)
        suffix = "" if strict else ", strict=False"
        casts = []
        for c, t in params["columns"].items():
            col = f"pl.col({json.dumps(c)})"
            cast = f"{col}.cast(pl.{normalize_dtype_name(t)}{suffix})"
            parse = None
            if params.get("numbers") and parse_dtype(t).is_numeric():
                parse = _number_text_code(col)
                if strict:
                    parse = f"pl.coalesce({parse}, {col})"
                parse = f"{parse}.cast(pl.{normalize_dtype_name(t)}{suffix})"
            elif dtype_name(parse_dtype(t)) in _PARSED_TYPES:
                # Polars parses text to these types rather than casting it
                parse = _parse_text_code(col, t, strict, (params.get("formats") or {}).get(c))
            if parse is not None:
                cast = f"({parse} if df.collect_schema()[{json.dumps(c)}] == pl.String else {cast})"
            casts.append(cast)
        return f"df.with_columns([{', '.join(casts)}])"

    def to_sql(self, params, input_ref, columns):
        strict = params.get("strict", True)
        fn = "CAST" if strict else "TRY_CAST"
        parts = []
        for c, t in params["columns"].items():
            sql_type = _SQL_TYPES.get(normalize_dtype_name(t))
            if sql_type is None:
                return None
            value = q(c)
            if params.get("numbers") and parse_dtype(t).is_numeric():
                # (SQL here can't see the column's type, so any column is read as text)
                value = _number_text_sql(q(c))
                if strict:
                    value = f"COALESCE({value}, CAST({q(c)} AS VARCHAR))"
            elif (fmt := (params.get("formats") or {}).get(c)) is not None:
                parse = "strptime" if strict else "try_strptime"
                value = f"{parse}({q(c)}, {sql_literal(fmt)})"
            parts.append(f"{fn}({value} AS {sql_type}) AS {q(c)}")
        return f"SELECT * REPLACE ({', '.join(parts)}) FROM {input_ref}"

    def describe(self, params):
        formats = params.get("formats") or {}
        casts = ", ".join(
            f"{c} → {normalize_dtype_name(t)}" + (f" (as {formats[c]})" if c in formats else "")
            for c, t in params["columns"].items()
        )
        return f"Cast: {casts}" + (" (numbers in text)" if params.get("numbers") else "")

    def explain(self, df, params):
        """The first value a strict cast met that doesn't fit, and how many others don't."""
        if not params.get("strict", True):
            return None
        numbers = params.get("numbers", False)
        formats = params.get("formats") or {}
        schema = frame_schema(df)
        for c, t in params["columns"].items():
            col = pl.col(c)
            options = {"strict": False, "numbers": numbers, "format": formats.get(c)}
            cast = cast_expr(col, schema[c], parse_dtype(t), **options)
            misfit = col.is_not_null() & cast.is_null()
            value, n = (
                df.lazy()
                .select(col.filter(misfit).first().alias("value"), misfit.sum().alias("n"))
                .collect()
                .row(0)
            )
            if n:
                more = {1: "", 2: " (nor does 1 other)"}.get(n, f" (nor do {n - 1:,} others)")
                why = f"{value!r} in {c} doesn't fit {normalize_dtype_name(t)}{more}"
                return why + _format_hint(df, c, schema[c], t, formats.get(c))
        return None


def _format_hint(df: Frame, column: str, source: pl.DataType, dtype: str, fmt: str | None) -> str:
    """For text a cast to a date or a time doesn't read: the formats that read it (of its
    first 1,000 values), as `: as '%m/%d/%Y' reads them`."""
    target = dtype_name(parse_dtype(dtype))
    if source != pl.String or target not in ("Date", "Datetime", "Time"):
        return ""
    values = df.lazy().select(pl.col(column).drop_nulls().head(1000)).collect()[column]
    found = [f for f in text_formats([values], target) if f is not None and f != fmt]
    if not found:
        return ""
    return f": as {' or as '.join(repr(f) for f in found[:2])} reads them"


@step_type("fill")
class FillStep(StepType):
    """Fill nulls. Params: `columns`, plus a `value`, or `strategy` "down" (each null takes
    the value above it) or "up" (the value below it).

    Optional `dtype` is the columns' type when the step was made, for exact Polars code
    (text values are read as each column's type). For down and up, optional `order_by`
    and `descending` fill in that row order, as a sorted view shows the rows, without
    moving them.
    """

    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        _columns(params)
        strategy = params.get("strategy", "value")
        if strategy not in ("value", "down", "up"):
            raise StepError("strategy must be 'value', 'down', or 'up'")
        if strategy == "value" and params.get("value") is None:
            raise StepError("'fill' step needs a 'value' (or strategy 'down' or 'up')")

    def is_stateful(self, params):
        return params.get("strategy", "value") != "value"

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        strategy = params.get("strategy", "value")
        if strategy == "value":
            schema = frame_schema(df)
            return df.with_columns(
                [pl.col(c).fill_null(literal(params["value"], schema[c])) for c in cols]
            )
        filled = pl.col(cols).forward_fill() if strategy == "down" else pl.col(cols).backward_fill()
        if params.get("order_by"):
            _require_columns(df, _columns(params, "order_by"))
            order = _view_order(params)
            filled = filled.over(order_by=order)
        return df.with_columns(filled)

    def to_polars(self, params):
        cols = _columns(params)
        target = f"pl.col({', '.join(json.dumps(c) for c in cols)})"
        strategy = params.get("strategy", "value")
        if strategy == "value":
            value, dtype = params["value"], params.get("dtype")
            if dtype:
                return f"df.with_columns({target}.fill_null({literal_code(value, dtype)}))"
            fills = ", ".join(
                f"pl.col({json.dumps(c)}).fill_null("
                f"pl.lit({_py(value)}).cast(df.collect_schema()[{json.dumps(c)}]))"
                for c in cols
            )
            return f"df.with_columns([{fills}])"
        filled = f"{target}.{'forward_fill' if strategy == 'down' else 'backward_fill'}()"
        if params.get("order_by"):
            filled += f".over(order_by={_view_order_code(params)})"
        return f"df.with_columns({filled})"

    def to_sql(self, params, input_ref, columns):
        strategy = params.get("strategy", "value")
        if strategy == "value":
            fill = literal_sql(params["value"], params.get("dtype"))
            parts = ", ".join(f"COALESCE({q(c)}, {fill}) AS {q(c)}" for c in _columns(params))
            return f"SELECT * REPLACE ({parts}) FROM {input_ref}"
        order = ROW_N
        if params.get("order_by"):
            cols = _columns(params, "order_by")
            desc = params.get("descending", False)
            flags = list(desc) if isinstance(desc, list) else [bool(desc)] * len(cols)
            # (As a sorted view shows the rows: nulls last, ties in their order)
            keys = ", ".join(
                f"{q(c)}{' DESC' if d else ''} NULLS LAST" for c, d in zip(cols, flags)
            )
            order = f"{keys}, {ROW_N}"
        if strategy == "down":
            value, frame = "last_value", "UNBOUNDED PRECEDING AND CURRENT ROW"
        else:
            value, frame = "first_value", "CURRENT ROW AND UNBOUNDED FOLLOWING"
        parts = ", ".join(
            f"{value}({q(c)} IGNORE NULLS) OVER w AS {q(c)}" for c in _columns(params)
        )
        return (
            f"SELECT * EXCLUDE ({ROW_N}) REPLACE ({parts}) FROM {_numbered(input_ref)} "
            f"WINDOW w AS (ORDER BY {order} ROWS BETWEEN {frame}) ORDER BY {ROW_N}"
        )

    def describe(self, params):
        cols = ", ".join(_columns(params))
        strategy = params.get("strategy", "value")
        if strategy == "value":
            return f"Fill: {cols} with {params.get('value')!r}"
        order = ""
        if params.get("order_by"):
            desc = params.get("descending", False)
            flags = desc if isinstance(desc, list) else [desc] * len(_columns(params, "order_by"))
            order = " in order of " + ", ".join(
                f"{c}{' desc' if d else ''}" for c, d in zip(_columns(params, "order_by"), flags)
            )
        return f"Fill: {cols} {strategy}{order}"


def _view_order(params: dict[str, Any]) -> pl.Expr:
    """Each row's place in `order_by` order: stable, with nulls last, as a sorted view."""
    cols = _columns(params, "order_by")
    desc = params.get("descending", False)
    flags = list(desc) if isinstance(desc, list) else [bool(desc)] * len(cols)
    return (
        pl.int_range(pl.len())
        .sort_by(cols, descending=flags, nulls_last=True, maintain_order=True)
        .arg_sort()
    )


def _view_order_code(params: dict[str, Any]) -> str:
    cols = _columns(params, "order_by")
    desc = params.get("descending", False)
    flags = list(desc) if isinstance(desc, list) else [bool(desc)] * len(cols)
    return (
        f"pl.int_range(pl.len()).sort_by({_cols_py(cols)}, descending={flags}, "
        "nulls_last=True, maintain_order=True).arg_sort()"
    )


@step_type("replace")
class ReplaceStep(StepType):
    """Find and replace. Params: `columns`, `find`, and `replace` (null to set each
    matching cell to null), optional `match` and `ignore_case` (default false).

    `match` is "text" (default) to replace `find` wherever it's in a cell, "regex" to
    replace matches of the regular expression `find` (`$1` in `replace` is its first
    group), or "cell" to replace cells whose whole value is `find`. Text and regex
    replace in text columns; whole cells are read as each column's type, as they're typed
    into a cell. Optional `dtypes` ({column: dtype}) are the columns' types when the step
    was made, for exact Polars code and SQL of whole-cell replacements.
    """

    required = ("columns", "find", "replace")

    def validate(self, params):
        super().validate(params)
        _columns(params)
        find, match = params["find"], params.get("match", "text")
        if match not in MATCH_MODES:
            raise StepError("match must be 'text', 'cell', or 'regex'")
        if not isinstance(find, str):
            raise StepError("'find' must be text")
        if match != "cell" and not find:
            raise StepError("Type the text to find")
        if match != "cell" and not isinstance(params["replace"], (str, type(None))):
            raise StepError("'replace' must be text (or null)")
        if match == "regex" and (problem := regex_problem(find)):
            raise StepError(f"Invalid regular expression: {problem}")

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        schema = frame_schema(df)
        if params.get("match", "text") == "cell":
            return df.with_columns([self._cell(c, schema[c], params) for c in cols])
        not_text = [c for c in cols if schema[c] != pl.String]
        if not_text:
            raise StepError(f"Text is replaced in text columns only ({_names(not_text)} isn't)")
        return df.with_columns([self._text(pl.col(c), params).alias(c) for c in cols])

    @staticmethod
    def _text(expr: pl.Expr, params: dict[str, Any]) -> pl.Expr:
        find, replace, match = params["find"], params["replace"], params.get("match", "text")
        pattern = find_pattern(find, match, params.get("ignore_case", False))
        if replace is None:
            hit = (
                expr.str.contains(find, literal=True)
                if pattern is None
                else expr.str.contains(pattern)
            )
            return pl.when(hit).then(pl.lit(None, dtype=pl.String)).otherwise(expr)
        if pattern is None:
            return expr.str.replace_all(find, replace, literal=True)
        return expr.str.replace_all(
            pattern, replace.replace("$", "$$") if match == "text" else replace
        )

    @staticmethod
    def _text_code(col: str, params: dict[str, Any]) -> str:
        """Polars code for `_text`, over the column(s) `col` (as code)."""
        find, replace, match = params["find"], params["replace"], params.get("match", "text")
        pattern = find_pattern(find, match, params.get("ignore_case", False))
        if replace is None:
            if pattern is None:
                hit = f"{col}.str.contains({_py(find)}, literal=True)"
            else:
                hit = f"{col}.str.contains({_py(pattern)})"
            return f"pl.when({hit}).then(pl.lit(None, dtype=pl.String)).otherwise({col})"
        if pattern is None:
            return f"{col}.str.replace_all({_py(find)}, {_py(replace)}, literal=True)"
        replace = replace.replace("$", "$$") if match == "text" else replace
        return f"{col}.str.replace_all({_py(pattern)}, {_py(replace)})"

    @staticmethod
    def _replacement(params: dict[str, Any], dtype: pl.DataType | None) -> Any:
        """A whole-cell replacement as a value of the column (empty text is null, but in text)."""
        value = params["replace"]
        if (
            dtype is not None
            and dtype != pl.String
            and isinstance(value, str)
            and not value.strip()
        ):
            return None
        return value

    def _cell(self, column: str, dtype: pl.DataType, params: dict[str, Any]) -> pl.Expr:
        find, col = params["find"], pl.col(column)
        if dtype == pl.String:
            hit = (
                col.str.to_lowercase() == find.lower() if params.get("ignore_case") else col == find
            )
        else:
            try:
                typed_value(find, dtype)
            except StepError as e:
                raise StepError(f"{e} ({column})") from None
            hit = col == literal(find, dtype)
        value = self._replacement(params, dtype)
        if isinstance(value, str) and dtype != pl.String:
            try:
                typed_value(value, dtype)
            except StepError as e:
                raise StepError(f"{e} ({column})") from None
        return pl.when(hit).then(literal(value, dtype)).otherwise(col).alias(column)

    def _cell_code(self, column: str, params: dict[str, Any]) -> str:
        find, col = params["find"], f"pl.col({json.dumps(column)})"
        dtype = (params.get("dtypes") or {}).get(column)
        parsed = parse_dtype(dtype) if dtype else None
        if params.get("ignore_case"):
            text_hit = f"{col}.str.to_lowercase() == {_py(find.lower())}"
        else:
            text_hit = f"{col} == {_py(find)}"
        if dtype:
            hit = text_hit if parsed == pl.String else f"{col} == {literal_code(find, dtype)}"
            new = literal_code(self._replacement(params, parsed), dtype)
        else:  # Text or not, as the column is when the code runs (exact for numbers)
            schema = f"df.collect_schema()[{json.dumps(column)}]"
            value = params["replace"]
            typed = value.strip() or None if isinstance(value, str) else value
            hit = (
                f"({text_hit} if {schema} == pl.String "
                f"else {col} == pl.lit({_py(find.strip())}).cast({schema}))"
            )
            new = f"(pl.lit({_py(value)}) if {schema} == pl.String else pl.lit({_py(typed)}).cast({schema}))"
        return f"pl.when({hit}).then({new}).otherwise({col}).alias({json.dumps(column)})"

    def to_polars(self, params):
        cols = _columns(params)
        if params.get("match", "text") == "cell":
            exprs = [self._cell_code(c, params) for c in cols]
        elif params["replace"] is None:
            exprs = [
                f"{self._text_code(f'pl.col({json.dumps(c)})', params)}.alias({json.dumps(c)})"
                for c in cols
            ]
        else:  # One expression for every column
            exprs = [self._text_code(f"pl.col({', '.join(json.dumps(c) for c in cols)})", params)]
        return f"df.with_columns({exprs[0] if len(exprs) == 1 else '[' + ', '.join(exprs) + ']'})"

    def to_sql(self, params, input_ref, columns):
        parts = []
        for c in _columns(params):
            sql = self._sql(c, params)
            if sql is None:
                return None
            parts.append(f"{sql} AS {q(c)}")
        return f"SELECT * REPLACE ({', '.join(parts)}) FROM {input_ref}"

    def _sql(self, column: str, params: dict[str, Any]) -> str | None:
        find, replace, match = params["find"], params["replace"], params.get("match", "text")
        col = q(column)
        if match == "cell":
            dtype = (params.get("dtypes") or {}).get(column)
            if not dtype:  # (DuckDB reads a text literal as the column's type, as Sweet does)
                blank = isinstance(replace, str) and not replace.strip()
                if params.get("ignore_case") or blank:
                    return None  # (Each depends on whether it's text)
                new = "NULL" if replace is None else sql_literal(replace)
                return f"CASE WHEN {col} = {sql_literal(find)} THEN {new} ELSE {col} END"
            parsed = parse_dtype(dtype)
            if parsed != pl.String:
                hit = f"{col} = {literal_sql(find, dtype)}"
            elif params.get("ignore_case"):
                hit = f"lower({col}) = {sql_literal(find.lower())}"
            else:
                hit = f"{col} = {sql_literal(find)}"
            new = literal_sql(self._replacement(params, parsed), dtype)
            return f"CASE WHEN {hit} THEN {new} ELSE {col} END"
        pattern = find_pattern(find, match, params.get("ignore_case", False))
        if replace is None:
            if pattern is None:
                hit = f"contains({col}, {sql_literal(find)})"
            else:
                hit = f"regexp_matches({col}, {sql_literal(pattern)})"
            return f"CASE WHEN {hit} THEN NULL ELSE {col} END"
        if pattern is None:
            return f"replace({col}, {sql_literal(find)}, {sql_literal(replace)})"
        replace = replace.replace("\\", "\\\\") if match == "text" else _sql_replacement(replace)
        if replace is None:
            return None
        return f"regexp_replace({col}, {sql_literal(pattern)}, {sql_literal(replace)}, 'g')"

    def describe(self, params):
        find, replace, match = params["find"], params["replace"], params.get("match", "text")
        what = {"text": json.dumps(find), "cell": f"cells {json.dumps(find)}"}.get(
            match, f"/{find}/"
        )
        to = "null" if replace is None else _py(replace)
        case = " (any case)" if params.get("ignore_case") else ""
        return f"Replace: {what} → {to} in {_names(_columns(params))}{case}"


@step_type("mutate")
class MutateStep(StepType):
    """Add or replace a column. Params: `column`, plus `expr` or `sql`.

    Optional `position` (0-based) places a *new* column at that index instead of
    at the end; it's an error if the column already exists.
    """

    required = ("column",)

    def apply(self, df, params):
        expr = _expr_param(params, self.kind).alias(params["column"])
        position = params.get("position")
        if position is None:
            return df.with_columns(expr)
        names = frame_schema(df).names()
        if params["column"] in names:
            raise StepError(f"Column '{params['column']}' already exists")
        position = min(int(position), len(names))
        order = [*names[:position], params["column"], *names[position:]]
        return df.with_columns(expr).select(order)

    def to_polars(self, params):
        expr = f"({_expr_code(params)}).alias({json.dumps(params['column'])})"
        if params.get("position") is None:
            return f"df.with_columns({expr})"
        return f"df.clone().insert_column({int(params['position'])}, {expr})"

    def to_sql(self, params, input_ref, columns):
        if "sql" not in params:
            return None
        col, sql = params["column"], float_literals(params["sql"])
        position = params.get("position")
        if position is not None:
            if columns is None:
                return None
            names = [q(c) for c in columns]
            names.insert(min(int(position), len(names)), f"{sql} AS {q(col)}")
            return f"SELECT {', '.join(names)} FROM {input_ref}"
        if columns is not None and col in columns:
            return f"SELECT * REPLACE ({sql} AS {q(col)}) FROM {input_ref}"
        return f"SELECT *, {sql} AS {q(col)} FROM {input_ref}"

    def describe(self, params):
        return f"Mutate: {params['column']} = {_expr_text(params)}"


@step_type("edit_cell")
class EditCellStep(StepType):
    """Set one cell. Params: `row` (0-based position), `column`, `value`, optional `dtype`
    (the column's type, for exact Polars code). Text is read as the column's type.

    Positional, so it has no SQL rendering (SQL relations are unordered).
    """

    required = ("row", "column", "value")

    def apply(self, df, params):
        row, col, value = int(params["row"]), params["column"], params["value"]
        _require_columns(df, [col])
        if isinstance(df, pl.DataFrame) and not 0 <= row < df.height:
            raise StepError(f"Row {row} is out of range (0..{df.height - 1})")
        new_value = literal(value, frame_schema(df)[col])
        return df.with_columns(
            pl.when(pl.int_range(pl.len()) == row).then(new_value).otherwise(pl.col(col)).alias(col)
        )

    def to_polars(self, params):
        col = json.dumps(params["column"])
        value = literal_code(params["value"], params.get("dtype"))
        return (
            f"df.with_columns(pl.when(pl.int_range(pl.len()) == {int(params['row'])})"
            f".then({value}).otherwise(pl.col({col})).alias({col}))"
        )

    def describe(self, params):
        return f"Edit cell: {params['column']}[{params['row']}] = {params['value']!r}"


@step_type("insert_row")
class InsertRowStep(StepType):
    """Insert a row. Params: `values` ({column: value}), optional `index` (default: append)."""

    stateful = True

    def apply(self, df, params):
        values = params.get("values") or {}
        schema = frame_schema(df)
        unknown = [c for c in values if c not in schema]
        if unknown:
            raise StepError(columns_not_found(unknown, schema.names()))
        new_row = pl.DataFrame(
            {c: [values.get(c)] for c in schema.names()}, schema=schema, strict=False
        )
        if isinstance(df, pl.LazyFrame):
            new_row = new_row.lazy()
        index = params.get("index")
        if index is None or (isinstance(df, pl.DataFrame) and index >= df.height):
            return pl.concat([df, new_row])
        index = max(int(index), 0)
        return pl.concat([df.slice(0, index), new_row, df.slice(index)])

    def to_polars(self, params):
        values = json.dumps(params.get("values") or {})
        new_row = f"pl.DataFrame({{c: [{values}.get(c)] for c in df.columns}}, schema=df.schema, strict=False)"
        index = params.get("index")
        if index is None:
            return f"pl.concat([df, {new_row}])"
        return f"pl.concat([df.slice(0, {int(index)}), {new_row}, df.slice({int(index)})])"

    def describe(self, params):
        where = "end" if params.get("index") is None else f"index {params['index']}"
        return f"Insert row at {where}"


@step_type("delete_rows")
class DeleteRowsStep(StepType):
    """Delete rows by 0-based position. Params: `rows` (list of ints)."""

    stateful = True
    required = ("rows",)

    def apply(self, df, params):
        rows = [int(r) for r in params["rows"]]
        return df.filter(~pl.int_range(pl.len()).is_in(rows))

    def to_polars(self, params):
        rows = [int(r) for r in params["rows"]]
        return f"df.filter(~pl.int_range(pl.len()).is_in({rows}))"

    def describe(self, params):
        rows = list(params["rows"])
        shown = ", ".join(str(r) for r in rows[:5]) + ("…" if len(rows) > 5 else "")
        return f"Delete {f'{len(rows)} rows' if len(rows) != 1 else 'row'} at index {shown}"


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'s' if n != 1 else ''}"


@step_type("edit_cells")
class EditCellsStep(StepType):
    """Set a block of cells. Params: `columns`, `rows` (0-based positions, with null for
    a new row at the end), and `values` (a list per row, with a value per column) or a
    `value` for every cell.

    Text is read as each column's type, as it's typed into a cell (empty text is null
    outside text columns). Optional `dtypes` (a type per column, as `str(dtype)` writes
    it) are the columns' types when the step was made, for exact Polars code.

    Positional, so it has no SQL rendering (SQL relations are unordered).
    """

    required = ("columns", "rows")

    def validate(self, params):
        super().validate(params)
        cols, rows = _columns(params), params["rows"]
        if not isinstance(rows, list) or not rows:
            raise StepError("'rows' must list at least one row")
        positions = [r for r in rows if r is not None]
        if len(set(positions)) != len(positions):
            raise StepError("'rows' lists a row more than once")
        if "values" in params:
            values = params["values"]
            if (
                not isinstance(values, list)
                or len(values) != len(rows)
                or any(not isinstance(v, list) or len(v) != len(cols) for v in values)
            ):
                raise StepError(
                    f"'values' must have a list per row ({_count(len(rows), 'row')}), "
                    f"each with a value per column ({_count(len(cols), 'column')})"
                )
        elif "value" not in params:
            raise StepError("'edit_cells' step needs 'values' (or a 'value' for every cell)")
        dtypes = params.get("dtypes")
        if dtypes is not None and len(dtypes) != len(cols):
            raise StepError("'dtypes' must have a type for each column")

    def is_stateful(self, params):
        return any(r is None for r in params.get("rows", []))

    @staticmethod
    def _split(params: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
        """Indexes into `rows` of rows that exist and rows to add, and the existing rows'
        positions."""
        rows = params["rows"]
        existing = [i for i, r in enumerate(rows) if r is not None]
        added = [i for i, r in enumerate(rows) if r is None]
        return existing, added, [int(rows[i]) for i in existing]

    @staticmethod
    def _column_values(params: dict[str, Any], j: int) -> list[Any]:
        """The values for the `j`th column, a value per row."""
        if "values" in params:
            return [row[j] for row in params["values"]]
        return [params["value"]] * len(params["rows"])

    def apply(self, df, params):
        cols = _columns(params)
        _require_columns(df, cols)
        schema = frame_schema(df)
        existing, added, positions = self._split(params)
        if isinstance(df, pl.DataFrame):
            bad = [p for p in positions if not 0 <= p < df.height]
            if bad:
                raise StepError(f"Row {bad[0]} is out of range (0..{df.height - 1})")
        parsed = {
            c: _parse_cells(self._column_values(params, j), schema[c], c)
            for j, c in enumerate(cols)
        }
        if positions and "values" not in params:
            at = pl.int_range(pl.len()).is_in(positions)
            df = df.with_columns(
                pl.when(at).then(pl.lit(parsed[c]).first()).otherwise(pl.col(c)).alias(c)
                for c in cols
            )
        elif positions:
            df = df.with_columns(
                pl.int_range(pl.len())
                .replace_strict(
                    positions, parsed[c].gather(existing), default=pl.col(c), return_dtype=schema[c]
                )
                .alias(c)
                for c in cols
            )
        if added:
            new = pl.DataFrame([parsed[c].gather(added) for c in cols])
            df = pl.concat(
                [df, new.lazy() if isinstance(df, pl.LazyFrame) else new], how="diagonal"
            )
        return df

    def _series_code(self, params: dict[str, Any], j: int, index: list[int]) -> str:
        """Code for a Series of the `j`th column's values in the rows at `index`."""
        values = self._column_values(params, j)
        dtypes = params.get("dtypes")
        if not dtypes:
            texts = [_cell_text(values[i]) for i in index]
            schema = f"df.collect_schema()[{json.dumps(_columns(params)[j])}]"
            return f"pl.Series({_list_py(texts)}, dtype=pl.String).cast({schema})"
        dtype = parse_dtype(dtypes[j])
        name, typed = dtype_name(dtype), typed_values([values[i] for i in index], dtype)
        if name in _PARSED_TYPES and name != "Boolean":
            return _parse_text_code(
                f"pl.Series({_list_py(typed)}, dtype=pl.String)", dtypes[j], True
            )
        code = f"pl.{normalize_dtype_name(dtypes[j])}"
        if dtype.is_integer() or dtype.is_float() or name in ("Boolean", "String"):
            return f"pl.Series({_list_py(typed)}, dtype={code})"
        return f"pl.Series({_list_py(typed)}, dtype=pl.String).cast({code})"

    def to_polars(self, params):
        cols, dtypes = _columns(params), params.get("dtypes")
        existing, added, positions = self._split(params)
        code, exprs = "df", []
        for j, c in enumerate(cols):
            col = json.dumps(c)
            if not positions:
                break
            if "values" not in params:
                value = params["value"]
                if dtypes:
                    new = literal_code(typed_values([value], parse_dtype(dtypes[j]))[0], dtypes[j])
                else:
                    new = f"pl.lit({_py(value)}).cast(df.collect_schema()[{col}])"
                at = f"pl.int_range(pl.len()).is_in({positions})"
                exprs.append(f"pl.when({at}).then({new}).otherwise(pl.col({col})).alias({col})")
                continue
            if dtypes:
                dtype = f"pl.{normalize_dtype_name(dtypes[j])}"
            else:
                dtype = f"df.collect_schema()[{col}]"
            exprs.append(
                f"pl.int_range(pl.len()).replace_strict({positions}, "
                f"{self._series_code(params, j, existing)}, default=pl.col({col}), "
                f"return_dtype={dtype}).alias({col})"
            )
        if exprs:
            code = (
                f"df.with_columns({exprs[0] if len(exprs) == 1 else '[' + ', '.join(exprs) + ']'})"
            )
        if added:
            columns = ", ".join(
                f"{json.dumps(c)}: {self._series_code(params, j, added)}"
                for j, c in enumerate(cols)
            )
            code = f'pl.concat([{code}, pl.DataFrame({{{columns}}})], how="diagonal")'
        return code

    def describe(self, params):
        cols, rows = _columns(params), params["rows"]
        added = sum(r is None for r in rows)
        cells = _count((len(rows) - added) * len(cols), "cell")
        if "values" not in params and not added:
            value = params["value"]
            if value is None:
                return f"Clear {cells} in {_names(cols)}"
            return f"Set {cells} in {_names(cols)} to {value!r}"
        if added == len(rows):
            return f"Add {_count(added, 'row')}"
        more = f" and add {_count(added, 'row')}" if added else ""
        return f"Edit {cells} in {_names(cols)}{more}"


def _is_expression(code: str) -> bool:
    try:
        ast.parse(code.strip(), mode="eval")
        return True
    except SyntaxError:
        return False


@step_type("polars")
class PolarsStep(StepType):
    """Free-form Polars code. Params: `code`.

    `code` is either an expression returning the new DataFrame (``df.head(5)``)
    or statements that reassign `df` (``df = df.filter(...)``). Both see `df`
    and `pl`. Statements run with a restricted set of builtins and no imports.
    """

    stateful = True
    lazy = False
    required = ("code",)

    def apply(self, df, params):
        code = params["code"].strip()
        if _is_expression(code):
            from .transforms import apply_expr

            return apply_expr(df, code, params.get("extra_cells") or None)
        return self._run_statements(df, code)

    @staticmethod
    def _run_statements(df: pl.DataFrame, code: str) -> pl.DataFrame:
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as e:
            raise StepError(f"Invalid Polars code: {e.msg} (line {e.lineno})") from e
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise StepError("Imports aren't allowed in Polars steps (only `pl` and `df`)")
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                raise StepError(f"Access to private attribute '{node.attr}' is not allowed")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                raise StepError(f"Access to private name '{node.id}' is not allowed")
        namespace: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "pl": pl, "df": df}
        exec(compile(tree, "<polars step>", "exec"), namespace)
        result = namespace.get("df")
        if not isinstance(result, pl.DataFrame):
            raise StepError(
                f"Polars code must leave a DataFrame in `df`, got {type(result).__name__}"
            )
        return result

    def to_polars(self, params):
        code = params["code"].strip()
        if code.startswith("df = ") and _is_expression(code[len("df = ") :]):
            return code[len("df = ") :]
        if _is_expression(code):
            return code
        raise NotExportable(
            "Multi-statement Polars code can only be exported as statements "
            "(use to_polars_statements())"
        )

    def to_polars_statements(self, params):
        code = params["code"].strip()
        if _is_expression(code):
            return f"df = {code}"
        return code

    def describe(self, params):
        first_line = params["code"].strip().splitlines()[0] if params["code"].strip() else ""
        return f"Polars: {first_line}"


@step_type("sql")
class SqlStep(StepType):
    """Free-form DuckDB SQL. Params: `query`, optional `table` (default "df").

    The incoming data is visible to the query under the name `table`.
    """

    stateful = True
    lazy = False
    required = ("query",)

    def apply(self, df, params):
        import duckdb

        from .queries import rows_of

        table = params.get("table") or "df"
        conn = duckdb.connect()
        try:
            conn.register(table, df.to_arrow())
            return pl.from_arrow(rows_of(conn, params["query"]).to_arrow_table())
        except duckdb.CatalogException as e:
            found = re.search(r"Table with name (\S+) does not exist", str(e))
            if found and found.group(1) != table:
                raise StepError(
                    f"There's no table {found.group(1)}: the query reads the data as {table}"
                ) from e
            raise
        finally:
            conn.close()

    def to_polars(self, params):
        table = json.dumps(params.get("table") or "df")
        return f"duckdb.connect().register({table}, df).sql({json.dumps(params['query'])}).pl()"

    def to_sql(self, params, input_ref, columns):
        from .queries import with_tables

        table = params.get("table") or "df"
        return with_tables([(table, f"SELECT * FROM {input_ref}")], params["query"])

    def describe(self, params):
        return f"SQL: {params['query']}"


@step_type("manual")
class ManualStep(StepType):
    """A change made outside the step system (e.g. by a legacy UI code path).

    It's recorded so the change is undoable and audited, but it can't be
    replayed or exported. Sweet reports these instead of silently producing a
    pipeline that doesn't match the session.
    """

    stateful = True
    lazy = False

    def apply(self, df, params):
        raise StepError(
            f"'{self.describe(params)}' was a manual edit and can't be replayed. "
            "Redo it as a step (or remove it) to make the pipeline reproducible."
        )

    def to_polars(self, params):
        raise NotExportable(
            f"'{self.describe(params)}' was a manual edit and can't be exported. "
            "Redo it as a step (or remove it) to make the pipeline reproducible."
        )

    def describe(self, params):
        return params.get("description") or "Manual edit"


def value_filter_step(
    column: str, value: Any, dtype: pl.DataType, *, exclude: bool = False
) -> Step:
    """A `filter` step keeping (or excluding) rows where `column` equals `value`.

    Uses a SQL expression where the value has an exact SQL literal, so the step
    exports to both Polars and SQL (and its line reads like `filter region = 'East'`).
    Excluding a value keeps null rows.

    Raises:
        StepError: For values that can't be compared (lists, structs, ...).
    """
    col = sql_name(column)
    if value is None:
        return Step("filter", {"sql": f"{col} is not null" if exclude else f"{col} is null"})

    literal = _value_literal(value, dtype)
    if literal is not None:
        sql = f"{col} != {literal} or {col} is null" if exclude else f"{col} = {literal}"
        return Step("filter", {"sql": sql})

    if dtype.is_temporal():
        physical = pl.Series([value], dtype=dtype).to_physical()[0]
        target = f"pl.col({json.dumps(column)}).to_physical()"
        expr = (
            f"({target} != {physical}) | {target}.is_null()"
            if exclude
            else f"{target} == {physical}"
        )
        return Step("filter", {"expr": expr}, description=_value_label(column, value, exclude))
    raise StepError(f"Can't filter on {type(value).__name__} values")


def _value_literal(value: Any, dtype: pl.DataType) -> str | None:
    """`value` as an exact SQL literal (for Polars and DuckDB both), if it has one."""
    if isinstance(value, float) and not math.isfinite(value):
        return f"'{value}'::double"  # (NaN equals itself, in Polars and DuckDB)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return sql_literal(value)
    if dtype == pl.Date:
        return f"DATE '{value.isoformat()}'"
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is None:
        return f"TIMESTAMP '{value.isoformat(sep=' ')}'"
    return None


def rows_filter_step(
    rows: list[dict[str, Any]], dtypes: dict[str, pl.DataType], *, exclude: bool = False
) -> Step:
    """A `filter` step keeping (or excluding) the rows that match one of `rows`: a row
    matches where each of its columns equals the value given (null matching null).

    One value is `value_filter_step`'s; more are a SQL expression, such as
    `region in ('East', 'West')` or `(region = 'East' and month = 3) or ...`. Excluding
    keeps the rows with nulls that don't match.

    Raises:
        StepError: For values with no SQL literal (lists, structs, zoned datetimes, ...),
            unless there's just the one.
    """
    if not rows or not all(rows):
        raise StepError("There are no values to filter on")
    if len(rows) == 1 and len(rows[0]) == 1:
        [(column, value)] = rows[0].items()
        return value_filter_step(column, value, dtypes[column], exclude=exclude)

    def lit(column: str, value: Any) -> str:
        text = _value_literal(value, dtypes[column])
        if text is None:
            raise StepError(f"Can't filter on several {dtype_name(dtypes[column])} values")
        return text

    columns = list(rows[0])
    if len(columns) == 1 and all(list(row) == columns for row in rows):
        col, values = sql_name(columns[0]), [row[columns[0]] for row in rows]
        literals = list(dict.fromkeys(lit(columns[0], v) for v in values if v is not None))
        nulls, listed = None in values, ", ".join(literals)
        if exclude:
            sql = f"{col} != {listed}" if len(literals) == 1 else f"{col} not in ({listed})"
            sql += "" if nulls else f" or {col} is null"
            return Step("filter", {"sql": sql if listed else f"{col} is not null"})
        sql = f"{col} = {listed}" if len(literals) == 1 else f"{col} in ({listed})"
        sql = (sql if listed else "") + (f" or {col} is null" if nulls else "")
        return Step("filter", {"sql": sql.removeprefix(" or ")})

    def match(row: dict[str, Any]) -> str:
        if exclude:  # (The row differs from it somewhere)
            parts = [
                f"{sql_name(c)} is not null" if v is None
                else f"{sql_name(c)} is distinct from {lit(c, v)}"
                for c, v in row.items()
            ]  # fmt: skip
            joined = " or ".join(parts)
        else:
            parts = [
                f"{sql_name(c)} is null" if v is None else f"{sql_name(c)} = {lit(c, v)}"
                for c, v in row.items()
            ]
            joined = " and ".join(parts)
        return f"({joined})" if len(parts) > 1 and len(rows) > 1 else joined

    return Step("filter", {"sql": (" and " if exclude else " or ").join(map(match, rows))})


def _value_label(column: str, value: Any, exclude: bool) -> str:
    shown = value if not isinstance(value, str) else repr(value)
    return f"Filter: {column} {'≠' if exclude else '='} {shown}"


def keep_lineage(step: Step) -> Step:
    """A version of `step` that keeps Sweet's row-id column (`__sweet_row`) if present.

    Used for diffs: most steps carry extra columns through unchanged, but a
    column selection would drop it.
    """
    if step.kind == "select":
        columns = [*_columns(step.params), "__sweet_row"]
        return Step("select", {**step.params, "columns": columns}, id=step.id, enabled=step.enabled)
    return step


@step_type("dedupe")
class DedupeStep(StepType):
    """Drop duplicate rows. Params: optional `columns` (default: all), `keep` (first/last)."""

    stateful = True

    def apply(self, df, params):
        subset = params.get("columns") or None
        if subset:
            _require_columns(df, list(subset))
        else:
            # Whole rows, not counting Sweet's own columns (row ids, in previews)
            subset = [c for c in frame_schema(df).names() if not c.startswith("__sweet_")]
        keep = params.get("keep", "first")
        if keep not in ("first", "last"):
            raise StepError("keep must be 'first' or 'last'")
        return df.unique(subset=subset, keep=keep, maintain_order=True)

    def to_polars(self, params):
        subset = params.get("columns")
        cols = _cols_py(subset) if subset else "None"
        return f"df.unique(subset={cols}, keep={_py(params.get('keep', 'first'))}, maintain_order=True)"

    def to_sql(self, params, input_ref, columns):
        latest = " DESC" if params.get("keep", "first") == "last" else ""
        if params.get("columns"):
            subset = _columns(params)
        elif columns is not None:
            subset = [c for c in columns if not c.startswith("__sweet_")]
        else:  # (Whole rows, whose columns aren't known: each row as one value)
            return (
                f"SELECT * EXCLUDE ({ROW_N}, {WHOLE_ROW}) FROM (SELECT *, row_number() OVER () "
                f"AS {ROW_N}, {ROW_SOURCE} AS {WHOLE_ROW} FROM {input_ref} AS {ROW_SOURCE}) "
                f"QUALIFY row_number() OVER (PARTITION BY {WHOLE_ROW} ORDER BY {ROW_N}{latest}) "
                f"= 1 ORDER BY {ROW_N}"
            )
        return (
            f"SELECT * EXCLUDE ({ROW_N}) FROM {_numbered(input_ref)} QUALIFY row_number() "
            f"OVER (PARTITION BY {', '.join(q(c) for c in subset)} ORDER BY {ROW_N}{latest}) = 1 "
            f"ORDER BY {ROW_N}"
        )

    def describe(self, params):
        on = f" on {', '.join(params['columns'])}" if params.get("columns") else ""
        return f"Dedupe{on} (keep {params.get('keep', 'first')})"


_INTERVAL_UNITS = {"s": "second", "m": "minute", "h": "hour", "d": "day", "w": "week"}


def _interval_sql(every: str) -> str | None:
    import re as _re

    match = _re.fullmatch(r"(\d+)([smhdw])", every.strip())
    if not match:
        return None
    n, unit = match.groups()
    return f"INTERVAL '{n} {_INTERVAL_UNITS[unit]}{'s' if n != '1' else ''}'"


@step_type("window_agg")
class WindowAggStep(StepType):
    """Aggregate over tumbling time windows.

    Params: `time` (a datetime column, or text that reads as one, as a CSV's times are),
    `every` (e.g. "30s", "1m", "1h", "1d"), `aggs` ({output column: SQL aggregate, e.g.
    "AVG(temp)"}), optional `by` (group columns). Output columns: time, by..., aggs, sorted
    by time then `by`.
    """

    stateful = True
    required = ("time", "every", "aggs")

    def validate(self, params):
        super().validate(params)
        if not isinstance(params["aggs"], dict) or not params["aggs"]:
            raise StepError(
                "'aggs' must map output names to SQL aggregates, e.g. {'avg_temp': 'AVG(temp)'}"
            )

    def apply(self, df, params):
        time_col, by = params["time"], list(params.get("by") or [])
        _require_columns(df, [time_col, *by])
        if frame_schema(df)[time_col] == pl.String:
            df = df.with_columns(pl.col(time_col).str.to_datetime())
        aggs = [sql_expr(aggregate_sql(expr)).alias(name) for name, expr in params["aggs"].items()]
        grouped = df.sort(time_col).group_by_dynamic(
            time_col, every=params["every"], group_by=by or None
        )
        return grouped.agg(aggs).select([time_col, *by, *params["aggs"]]).sort([time_col, *by])

    def to_polars(self, params):
        time = json.dumps(params["time"])
        read = f"df.with_columns(pl.col({time}).str.to_datetime())"
        return self._windows_code(
            params, f"({read} if df.collect_schema()[{time}] == pl.String else df)"
        )

    def to_polars_statements(self, params):
        time = json.dumps(params["time"])
        return (
            f"if df.collect_schema()[{time}] == pl.String:  # (Times read as text)\n"
            f"    df = df.with_columns(pl.col({time}).str.to_datetime())\n"
            f"df = {self._windows_code(params, 'df')}"
        )

    def _windows_code(self, params, df):
        time_col, by = params["time"], list(params.get("by") or [])
        aggs = ", ".join(
            f"pl.sql_expr({json.dumps(float_literals(aggregate_sql(expr)))}).alias({json.dumps(name)})"
            for name, expr in params["aggs"].items()
        )
        group = f", group_by={_cols_py(by)}" if by else ""
        order = _cols_py([time_col, *by])
        return (
            f"{df}.sort({json.dumps(time_col)}).group_by_dynamic({json.dumps(time_col)}, "
            f"every={json.dumps(params['every'])}{group}).agg([{aggs}])"
            f".select({_cols_py([time_col, *by, *params['aggs']])}).sort({order})"
        )

    def to_sql(self, params, input_ref, columns):
        interval = _interval_sql(params["every"])
        if interval is None:
            return None
        time_col, by = params["time"], list(params.get("by") or [])
        select = [f"time_bucket({interval}, {q(time_col)}) AS {q(time_col)}", *[q(b) for b in by]]
        select += [f"{float_literals(expr)} AS {q(name)}" for name, expr in params["aggs"].items()]
        keys = ", ".join([f"time_bucket({interval}, {q(time_col)})", *[q(b) for b in by]])
        order = ", ".join([q(time_col), *[q(b) for b in by]])
        return f"SELECT {', '.join(select)} FROM {input_ref} GROUP BY {keys} ORDER BY {order}"

    def describe(self, params):
        by = f" by {', '.join(params['by'])}" if params.get("by") else ""
        return f"Every {params['every']} of {params['time']}{by}: {', '.join(params['aggs'])}"


@step_type("join")
class JoinStep(StepType):
    """Join a static lookup file onto each row. Params: `path`, `on` (column or list),
    optional `how` (left/inner, default left) and `format`.

    It only reads the lookup, so it runs on streams too (each row is enriched on its own).
    """

    required = ("path", "on")

    def apply(self, df, params):
        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        how = params.get("how", "left")
        if how not in ("left", "inner"):
            raise StepError("how must be 'left' or 'inner'")
        _require_columns(df, on)
        lookup = _read_file(params)
        if isinstance(df, pl.DataFrame):
            return df.join(lookup.collect(), on=on, how=how, coalesce=True, maintain_order="left")
        return df.join(lookup, on=on, how=how, coalesce=True, maintain_order="left")

    def to_polars(self, params):
        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        how = json.dumps(params.get("how", "left"))
        return (
            f"df.join({_read_file_code(params)}, on={_cols_py(on)}, how={how}, coalesce=True, "
            f"maintain_order='left')"
        )

    def to_sql(self, params, input_ref, columns):
        read = _read_file_sql(params)
        if read is None:
            return None
        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        kind = "LEFT JOIN" if params.get("how", "left") == "left" else "JOIN"
        return f"SELECT * FROM {input_ref} {kind} {read} USING ({', '.join(q(c) for c in on)})"

    def describe(self, params):
        on = params["on"] if isinstance(params["on"], str) else ", ".join(params["on"])
        return f"Join {Path(params['path']).name} on {on}"


def _read_file(params: dict[str, Any]) -> pl.LazyFrame:
    """The file a step reads (a join's lookup, or the rows a concat stacks), lazily."""
    from .io import READERS, format_for_path

    reader = READERS.get(params.get("format") or format_for_path(params["path"]))
    return reader.scan(params["path"]) if reader.scan else reader.read(params["path"]).lazy()


def _read_file_code(params: dict[str, Any]) -> str:
    from .io import READERS, format_for_path

    return READERS.get(params.get("format") or format_for_path(params["path"])).code(params["path"])


def _read_file_sql(params: dict[str, Any]) -> str | None:
    """DuckDB's table function reading a step's file (None for formats it can't read)."""
    from .io import format_for_path

    fmt = params.get("format") or format_for_path(params["path"])
    fn = {"csv": "read_csv_auto", "parquet": "read_parquet", "json": "read_json_auto",
          "ndjson": "read_json_auto"}.get(fmt)  # fmt: skip
    if fn is None:
        return None
    return f"{fn}({sql_literal(params['path'])})"


# -----------------------------------------------------------------------------
# Summarizing and reshaping
# -----------------------------------------------------------------------------


def _list_param(params: dict[str, Any], key: str) -> list[str]:
    """An optional parameter naming columns (one name, or a list), as a list."""
    value = params.get(key)
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _user_columns(names: list[str]) -> list[str]:
    """`names` without Sweet's own columns (row ids, in previews)."""
    return [n for n in names if not n.startswith("__sweet_")]


def _check_new_columns(names: list[str], new: list[str], replacing: list[str] = ()) -> None:
    """Raise if a new column's name is taken (by a column other than those it replaces)."""
    taken = [n for n in new if n in names and n not in replacing]
    if taken:
        said = "Column already exists" if len(taken) == 1 else "Columns already exist"
        raise StepError(f"{said}: {', '.join(taken)}")


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_text(value: float) -> str:
    """A number as a label shows it (10, not 10.0)."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _after(column: str, expr: pl.Expr) -> pl.Expr:
    """`column`, followed by the column(s) `expr` makes, as a struct for `unnest(column)`
    (which puts them in `column`'s place)."""
    return pl.struct(pl.col(column), expr).alias(column)


def _after_code(column: str, expr: str) -> str:
    return f"pl.struct(pl.col({json.dumps(column)}), {expr}).alias({json.dumps(column)})"


@step_type("aggregate")
class AggregateStep(StepType):
    """Group rows and summarize each group. Params: `aggs` ({output column: SQL aggregate,
    e.g. "sum(revenue)" or "count()"}), optional `by` (group columns).

    The result has a row for each group (or one row, without `by`): the `by` columns,
    then the aggregates, sorted by the `by` columns with nulls last.
    """

    stateful = True
    required = ("aggs",)

    def validate(self, params):
        super().validate(params)
        aggs = params["aggs"]
        if not isinstance(aggs, dict) or not aggs:
            raise StepError(
                "'aggs' must map output names to SQL aggregates, e.g. {'total': 'sum(revenue)'}"
            )
        clash = [name for name in aggs if name in _list_param(params, "by")]
        if clash:
            said = (
                "Aggregate name is also a group column"
                if len(clash) == 1
                else "Aggregate names are also group columns"
            )
            raise StepError(f"{said}: {', '.join(clash)}")

    def apply(self, df, params):
        by = _list_param(params, "by")
        _require_columns(df, by)
        aggs = [sql_expr(aggregate_sql(expr)).alias(name) for name, expr in params["aggs"].items()]
        _check_aggregates(df, params["aggs"], aggs)
        if not by:
            return df.select(aggs)
        return df.group_by(by).agg(aggs).sort(by, nulls_last=True)

    def to_polars(self, params):
        by = _list_param(params, "by")
        aggs = ", ".join(
            f"pl.sql_expr({json.dumps(float_literals(aggregate_sql(expr)))}).alias({json.dumps(name)})"
            for name, expr in params["aggs"].items()
        )
        if not by:
            return f"df.select([{aggs}])"
        return f"df.group_by({_cols_py(by)}).agg([{aggs}]).sort({_cols_py(by)}, nulls_last=True)"

    def to_sql(self, params, input_ref, columns):
        by = [q(c) for c in _list_param(params, "by")]
        aggs = params["aggs"].items()
        select = [*by, *(f"{float_literals(expr)} AS {q(name)}" for name, expr in aggs)]
        sql = f"SELECT {', '.join(select)} FROM {input_ref}"
        if by:
            order = ", ".join(f"{c} NULLS LAST" for c in by)
            sql += f" GROUP BY {', '.join(by)} ORDER BY {order}"
        return sql

    def describe(self, params):
        by = _list_param(params, "by")
        groups = f" by {', '.join(by)}" if by else ""
        aggs = ", ".join(f"{name} = {expr}" for name, expr in params["aggs"].items())
        return f"Aggregate{groups}: {aggs}"


def _check_aggregates(df: Frame, aggs: dict[str, str], exprs: list[pl.Expr]) -> None:
    """Raise if an aggregate isn't one: grouped, it would give each group a list."""
    frame = df.lazy()
    grouped = frame.group_by(pl.lit(0).alias("__sweet_group")).agg(exprs).collect_schema()
    plain = frame.select(exprs).collect_schema()
    for name, expr in aggs.items():
        if isinstance(grouped[name], pl.List) and not isinstance(plain[name], pl.List):
            raise StepError(
                f"'{name} = {expr}' isn't an aggregate (like sum(...), avg(...), or count())"
            )


def count_names(columns: list[str]) -> tuple[str, str]:
    """The names of a `count` step's two new columns: `count` and `percent`, or `count_2`
    (and so on) where a column counted has the name."""

    def free(base: str) -> str:
        name, n = base, 2
        while name in columns:
            name, n = f"{base}_{n}", n + 1
        return name

    return free("count"), free("percent")


@step_type("count")
class CountStep(StepType):
    """Count the rows with each value of some columns: a frequency table. Params: `columns`.

    The result has a row for each value (each combination, for several columns), nulls
    too: the columns, then `count` (the rows with it) and `percent` (their share of all the
    rows, out of 100). The most common come first, and rows with the same count are in
    order of their values (nulls last).
    """

    stateful = True
    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        if not _list_param(params, "columns"):
            raise StepError("'count' needs the columns to count the values of")

    def apply(self, df, params):
        columns = _list_param(params, "columns")
        _require_columns(df, columns)
        n, share = count_names(columns)
        counts = df.group_by(columns).agg(pl.len().cast(pl.Int64).alias(n))
        return counts.with_columns((pl.col(n) * 100 / pl.col(n).sum()).alias(share)).sort(
            [n, *columns], descending=[True] + [False] * len(columns), nulls_last=True
        )

    def to_polars(self, params):
        columns = _list_param(params, "columns")
        n, share = (json.dumps(name) for name in count_names(columns))
        return (
            f"df.group_by({_cols_py(columns)}).agg(pl.len().cast(pl.Int64).alias({n}))"
            f".with_columns((pl.col({n}) * 100 / pl.col({n}).sum()).alias({share}))"
            f".sort([{n}, *{_cols_py(columns)}], "
            f"descending=[True] + [False] * {len(columns)}, nulls_last=True)"
        )

    def to_sql(self, params, input_ref, columns):
        names = _list_param(params, "columns")
        n, share = (q(name) for name in count_names(names))
        cols = ", ".join(q(c) for c in names)
        order = ", ".join(f"{q(c)} NULLS LAST" for c in names)
        return (
            f"SELECT {cols}, count(*) AS {n}, count(*) * 100e0 / sum(count(*)) OVER () "
            f"AS {share} FROM {input_ref} GROUP BY {cols} ORDER BY {n} DESC, {order}"
        )

    def describe(self, params):
        return f"Count the values of {_names(_list_param(params, 'columns'))}"


#: How a pivot can combine the values that land in one cell
PIVOT_AGGS = ("first", "last", "sum", "mean", "avg", "min", "max", "median", "count")


def _pivot_agg(params: dict[str, Any]) -> str:
    agg = params.get("agg") or "first"
    return "mean" if agg == "avg" else agg


def _pivot_index(params: dict[str, Any], names: list[str]) -> list[str]:
    """The columns a pivot keeps on each row (default: all but `on` and `values`)."""
    index = _list_param(params, "index")
    if index:
        return index
    spread = (params["on"], params.get("values"))
    return [c for c in _user_columns(names) if c not in spread]


def _pivot_function(params: dict[str, Any]) -> tuple[str | pl.Expr, str]:
    """The pivot's `aggregate_function` for Polars, and its code."""
    agg = _pivot_agg(params)
    if agg != "count":
        return agg, json.dumps(agg)
    if params.get("values") is None:
        return "len", '"len"'  # (Rows; the values pivoted are `on`'s own)
    return pl.element().count(), "pl.element().count()"


def _pivot_sql(params: dict[str, Any]) -> str:
    agg, values = _pivot_agg(params), params.get("values")
    if agg == "count":
        return f"count({q(values)})" if values is not None else "count(*)"
    if agg in ("first", "last"):
        return f"{agg}({q(values)} ORDER BY {ROW_N})"
    if agg == "sum":
        return f"coalesce(sum({q(values)}), 0)"  # (As in Polars, a sum of nothing is 0)
    return f"{'avg' if agg == 'mean' else agg}({q(values)})"


@step_type("pivot")
class PivotStep(StepType):
    """Spread a column's values out into columns. Params: `on` (the column whose values
    become columns), `values` (the column that fills them), optional `agg` (how the values
    landing in one cell combine: first, last, sum, mean or avg, min, max, median, or
    count; default first) and `index` (the columns that identify a row; default: all the
    others).

    `count` without `values` counts rows. Rows whose `on` is null are left out. The new
    columns are sorted by name, as text (so "10" comes before "2", as DuckDB sorts them),
    and the rows by `index` (nulls last). A cell with nothing to sum is 0, as in Polars;
    with nothing to count, 0; otherwise null.
    """

    stateful = True
    lazy = False
    columns_from_data = True
    required = ("on",)

    def validate(self, params):
        super().validate(params)
        agg = params.get("agg") or "first"
        if agg not in PIVOT_AGGS:
            raise StepError(f"agg must be one of: {', '.join(PIVOT_AGGS)}")
        if params.get("values") is None and agg != "count":
            raise StepError(f"'pivot' needs 'values' (the column to {agg})")
        index = _list_param(params, "index")
        spread = [c for c in (params["on"], params.get("values")) if c in index]
        if spread:
            raise StepError(f"'{spread[0]}' is pivoted, so it can't be in 'index' too")

    def apply(self, df, params):
        on, values = params["on"], params.get("values")
        index = _pivot_index(params, df.columns)
        _require_columns(df, [on, *index, *([values] if values is not None else [])])
        if not index:
            raise StepError("'pivot' needs columns to group the rows by ('index')")
        function, _ = _pivot_function(params)
        # (As text, the values sort as the new columns' names do in DuckDB)
        rows = df.filter(pl.col(on).is_not_null()).with_columns(pl.col(on).cast(pl.String))
        wide = rows.pivot(
            on, index=index, values=on if values is None else values,
            aggregate_function=function, sort_columns=True,
        )  # fmt: skip
        return wide.sort(index, nulls_last=True)

    def explain(self, df, params):
        """The new columns that 'index' already has, if any."""
        on, index = params["on"], _pivot_index(params, frame_schema(df).names())
        values = df.lazy().select(pl.col(on).cast(pl.String).unique()).collect()
        clash = sorted(set(index) & set(values.get_column(on).drop_nulls().to_list()))
        if not clash:
            return None
        return (
            f"the pivot would make columns that 'index' already has: {_names(clash)} "
            "(rename them, or leave them out of 'index')"
        )

    def _code(self, params: dict[str, Any], index: str) -> str:
        on, values = json.dumps(params["on"]), params.get("values")
        return (
            f"df.filter(pl.col({on}).is_not_null()).with_columns(pl.col({on}).cast(pl.String))"
            f".pivot({on}, index={index}, values={on if values is None else json.dumps(values)}, "
            f"aggregate_function={_pivot_function(params)[1]}, sort_columns=True)"
        )

    def _index_code(self, params: dict[str, Any]) -> str:
        spread = [c for c in (params["on"], params.get("values")) if c is not None]
        return f"[c for c in df.collect_schema().names() if c not in {_cols_py(spread)}]"

    def to_polars(self, params):
        index = _list_param(params, "index")
        if index:
            return f"{self._code(params, _cols_py(index))}.sort({_cols_py(index)}, nulls_last=True)"
        index_code = f"(index := {self._index_code(params)})"
        return f"{self._code(params, index_code)}.sort(index, nulls_last=True)"

    def to_polars_statements(self, params):
        if _list_param(params, "index"):
            return super().to_polars_statements(params)
        return (
            f"index = {self._index_code(params)}\n"
            f"df = {self._code(params, 'index')}.sort(index, nulls_last=True)"
        )

    def to_sql(self, params, input_ref, columns):
        on, values = params["on"], params.get("values")
        index = _list_param(params, "index")
        if not index:
            if columns is None:
                return None  # (The other columns, but which they are isn't known)
            index = _pivot_index(params, columns)
        kept = ", ".join(q(c) for c in [*index, on, *([values] if values is not None else [])])
        rows = f"(SELECT {kept}, {ROW_N} FROM {_numbered(input_ref)} WHERE {q(on)} IS NOT NULL)"
        keys = ", ".join(q(c) for c in index)
        order = ", ".join(f"{q(c)} NULLS LAST" for c in index)
        return (
            f"PIVOT {rows} ON {q(on)} USING {_pivot_sql(params)} GROUP BY {keys} ORDER BY {order}"
        )

    def describe(self, params):
        index = _list_param(params, "index")
        rows = f" {', '.join(index)}" if index else ""
        values = params.get("values")
        return f"Pivot{rows} by {params['on']}: {params.get('agg') or 'first'}({values or ''})"


def drill_keys(step: Step, names: list[str]) -> tuple[list[str], str | None] | None:
    """What a sheet made by a `count` or `pivot` step (on data with the columns `names`)
    says of the rows it came from: the columns whose values each of its rows has (those
    counted, or the pivot's index), and the column whose values became its columns (the
    pivot's `on`). None for other steps."""
    if step.kind == "count":
        return _list_param(step.params, "columns"), None
    if step.kind == "pivot":
        return _pivot_index(step.params, names), step.params["on"]
    return None


def _unpivot_into(params: dict[str, Any]) -> tuple[str, str]:
    into = params.get("into") or ["variable", "value"]
    return into[0], into[1]


@step_type("unpivot")
class UnpivotStep(StepType):
    """Gather columns into rows: a row for each column, with its name and its value.
    Params: `columns`, optional `into` ([name column, value column], default ["variable",
    "value"]) and `index` (the columns kept on each row; default: all the others).

    Each row's values stay together, in the order of `columns`. Columns of different
    types are read as a type they all fit (in SQL, cast them to one type first).
    """

    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        into = params.get("into")
        if into is not None and (isinstance(into, str) or len(into) != 2 or into[0] == into[1]):
            raise StepError("'into' must name two columns: [name column, value column]")

    def apply(self, df, params):
        cols = _columns(params)
        name, value = _unpivot_into(params)
        index = _list_param(params, "index") or [
            c for c in _user_columns(frame_schema(df).names()) if c not in cols
        ]
        _require_columns(df, [*cols, *index])
        _check_new_columns(index, [name, value])
        # (Polars gathers column by column; sorting by row number keeps each row's together)
        return (
            df.with_row_index(ROW_N)
            .unpivot(cols, index=[ROW_N, *index], variable_name=name, value_name=value)
            .sort(ROW_N, maintain_order=True)
            .drop(ROW_N)
        )

    def to_polars(self, params):
        cols = _cols_py(_columns(params))
        name, value = _unpivot_into(params)
        index = _list_param(params, "index")
        index_code = _cols_py([ROW_N, *index]) if index else f"pl.selectors.exclude({cols})"
        return (
            f'df.with_row_index("{ROW_N}").unpivot({cols}, index={index_code}, '
            f"variable_name={json.dumps(name)}, value_name={json.dumps(value)})"
            f'.sort("{ROW_N}", maintain_order=True).drop("{ROW_N}")'
        )

    def to_sql(self, params, input_ref, columns):
        cols = _columns(params)
        name, value = _unpivot_into(params)
        index = _list_param(params, "index")
        select = ", ".join(q(c) for c in [*index, name, value]) if index else f"* EXCLUDE ({ROW_N})"
        gathered = (
            f"{_numbered(input_ref)} UNPIVOT INCLUDE NULLS ({q(value)} FOR {q(name)} "
            f"IN ({', '.join(q(c) for c in cols)}))"
        )
        order = f"list_position([{', '.join(sql_literal(c) for c in cols)}], {q(name)})"
        return f"SELECT {select} FROM {gathered} ORDER BY {ROW_N}, {order}"

    def describe(self, params):
        name, value = _unpivot_into(params)
        return f"Unpivot {_names(_columns(params))} into {name}, {value}"


#: The statistics a tabulate gives a column of numbers, in order
TABULATE_STATS = ("n", "Mean (SD)", "Median", "Min, Max")


def _tabulate_kind(dtype: pl.DataType) -> str:
    """How a tabulate summarizes a column of `dtype`: as whole numbers, numbers, or values
    (counted)."""
    if dtype.is_integer():
        return "integer"
    return "number" if dtype.is_numeric() else "values"


def _tabulate_kinds(params: dict[str, Any]) -> dict[str, str] | None:
    """Each tabulated column's kind, from the types the step records (None if it doesn't
    record them all)."""
    dtypes = params.get("dtypes")
    if not isinstance(dtypes, dict) or any(c not in dtypes for c in _columns(params)):
        return None
    try:
        return {c: _tabulate_kind(parse_dtype(dtypes[c])) for c in _columns(params)}
    except StepError:
        return None


def _rounded(expr: str, places: int) -> str:
    """`expr` (a number) as text, to `places` decimals, a half rounded away from zero (as a
    clinical study's tables have it, and SAS does).

    A half in decimals is seldom one in binary (93.55 is 93.549999...), so, as SAS does, the
    number is nudged away from zero first, by a trillionth of itself; and DuckDB's versions
    (in Python and in R) round it the same.
    """
    return f"printf('%.{places}f', round(({expr}) * (1 + 1e-12), {places}))"


def _tabulate_numbers(v: int, label: str, column: str, kind: str, decimals: int) -> str:
    """A column of numbers' rows: its count, mean (SD), median, and min and max."""
    c, x = q(column), f"CAST({q(column)} AS DOUBLE)"
    if kind == "integer":
        ends = f"CAST(min({c}) AS VARCHAR) || ', ' || CAST(max({c}) AS VARCHAR)"
    else:
        ends = f"{_rounded(f'min({x})', decimals)} || ', ' || {_rounded(f'max({x})', decimals)}"
    sd = f"coalesce({_rounded(f'stddev_samp({x})', decimals + 1)}, '-')"
    # (A statistic with too few values, like the SD of one, is "-")
    stats = [
        f"CAST(count({c}) AS VARCHAR)",
        f"coalesce({_rounded(f'avg({x})', decimals)} || ' (' || {sd} || ')', '-')",
        f"coalesce({_rounded(f'median({x})', decimals)}, '-')",
        f"coalesce({ends}, '-')",
    ]
    names = ", ".join(sql_literal(s) for s in TABULATE_STATS)
    order = ", ".join(str(i) for i in range(1, len(TABULATE_STATS) + 1))
    values = "".join(f"\n            {s}," for s in stats).rstrip(",")
    return (
        f"SELECT {v} AS __sweet_v, unnest([{order}]) AS __sweet_o, {label} AS variable,\n"
        f"          unnest([{names}]) AS statistic, __sweet_g, __sweet_t,\n"
        f"          unnest([{values}\n          ]) AS __sweet_x\n"
        "        FROM __sweet_per GROUP BY __sweet_g, __sweet_t"
    )


def _tabulate_values(v: int, label: str, column: str, decimals: int) -> str:
    """A column of values' rows: each value's count and percent of its group (null's as
    Missing), in the values' order."""
    c, k = q(column), "coalesce(k.__sweet_k, 0)"
    percent = _rounded(f"100e0 * {k} / g.__sweet_n", decimals)
    # (Named, as the first of the UNION's queries names its columns)
    return (
        f"SELECT {v} AS __sweet_v, l.__sweet_o, {label} AS variable,\n"
        "          coalesce(CAST(l.__sweet_l AS VARCHAR), 'Missing') AS statistic,\n"
        "          g.__sweet_g, g.__sweet_t,\n"
        f"          CAST({k} AS VARCHAR) || ' (' || {percent} || '%)' AS __sweet_x\n"
        "        FROM (\n"
        "          SELECT __sweet_l,\n"
        "            row_number() OVER (ORDER BY __sweet_l NULLS LAST) AS __sweet_o\n"
        f"          FROM (SELECT DISTINCT {c} AS __sweet_l FROM __sweet_per)\n"
        "        ) AS l\n"
        "        CROSS JOIN __sweet_groups AS g\n"
        "        LEFT JOIN (\n"
        f"          SELECT {c} AS __sweet_l, __sweet_g, __sweet_t, count(*) AS __sweet_k\n"
        "          FROM __sweet_per GROUP BY ALL\n"
        "        ) AS k ON k.__sweet_l IS NOT DISTINCT FROM l.__sweet_l\n"
        "          AND k.__sweet_g = g.__sweet_g AND k.__sweet_t = g.__sweet_t"
    )


def _tabulate_sql(params: dict[str, Any], input_ref: str, kinds: dict[str, str]) -> str:
    """The tabulate's DuckDB query on `input_ref`, given its columns' `kinds`.

    The statistics are worked out for each group (and for all the rows, as Total) in the
    long, and a pivot spreads the groups into columns. (A pivot sorts its columns by name,
    so each header starts with 0, or 1 for Total, which puts Total last; the outer SELECT
    takes the digit off.)
    """
    columns, by = _columns(params), params.get("by")
    labels = params.get("labels") or {}
    decimals = params.get("decimals", 1)
    cols = ", ".join(q(c) for c in columns)
    per = []
    if by is not None:
        per.append(f"SELECT CAST({q(by)} AS VARCHAR) AS __sweet_g, 0 AS __sweet_t, {cols}")
    if params.get("total") or by is None:
        per.append(f"SELECT 'Total' AS __sweet_g, 1 AS __sweet_t, {cols}")
    stats = []
    for v, column in enumerate(columns, 1):
        label = sql_literal(labels.get(column, column))
        if kinds[column] == "values":
            stats.append(_tabulate_values(v, label, column, decimals))
        else:
            stats.append(_tabulate_numbers(v, label, column, kinds[column], decimals))
    where = f" WHERE {q(by)} IS NOT NULL" if by is not None else ""
    keys = "__sweet_v, __sweet_o, variable, statistic"
    return (
        "SELECT variable, statistic, COLUMNS('^[01](.*)$') AS '\\1'\n"
        "FROM (\n"
        "  PIVOT (\n"
        "    WITH\n"
        f"      __sweet_rows AS (SELECT * FROM {input_ref}{where}),\n"
        "      __sweet_per AS (\n"
        + "\n        UNION ALL\n".join(f"        {s} FROM __sweet_rows" for s in per)
        + "\n      ),\n"
        "      __sweet_groups AS (\n"
        "        SELECT __sweet_g, __sweet_t, count(*) AS __sweet_n,\n"
        "          __sweet_g || ' (N=' || count(*) || ')' AS __sweet_header\n"
        "        FROM __sweet_per GROUP BY __sweet_g, __sweet_t\n"
        "      ),\n"
        "      __sweet_stats AS (\n"
        + "\n        UNION ALL\n".join(f"        {s}" for s in stats)
        + "\n      )\n"
        f"    SELECT {keys}, __sweet_t || __sweet_header AS __sweet_header, __sweet_x\n"
        "    FROM __sweet_stats JOIN __sweet_groups USING (__sweet_g, __sweet_t)\n"
        f"  ) ON __sweet_header USING first(__sweet_x) GROUP BY {keys}\n"
        ")\n"
        "ORDER BY __sweet_v, __sweet_o"
    )


@step_type("tabulate")
class TabulateStep(StepType):
    """Summarize columns for a table of them by group, as a clinical study's demographics
    table does. Params: `columns`, optional `labels` ({column: label}), `by` (the column of
    groups), `total` (a Total column too; it's the only one without `by`), `decimals`
    (default 1), and `dtypes` ({column: type}, recorded for the step's code).

    The result has a row for each statistic: `variable` (the column's label), `statistic`,
    and a column for each group, `<group> (N=<rows>)`, sorted by name as text, then
    `Total (N=<rows>)`; every cell is text. A column of numbers gives n, Mean (SD), Median,
    and Min, Max (the mean and median to `decimals`, the SD to one more, and "-" where
    there are too few values, as for the SD of one); any other column gives each of its
    values (in order, with null as Missing) and its count and percent of the group's rows
    (to `decimals`). A half is rounded away from zero, as in SAS. Rows whose `by` is null
    are left out. The step runs in DuckDB, as its code does.
    """

    stateful = True
    lazy = False
    columns_from_data = True
    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        columns, by = _columns(params), params.get("by")
        if len(set(columns)) < len(columns):
            raise StepError("'tabulate' names a column twice")
        if by is not None and by in columns:
            raise StepError(f"'{by}' is the groups, so it can't be tabulated too")
        labels = params.get("labels") or {}
        if not isinstance(labels, dict) or not all(isinstance(t, str) for t in labels.values()):
            raise StepError("'labels' must map columns to their labels, e.g. {'AGE': 'Age'}")
        extra = [c for c in labels if c not in columns]
        if extra:
            said = "a column" if len(extra) == 1 else "columns"
            raise StepError(f"'labels' names {said} not tabulated: {', '.join(extra)}")
        decimals = params.get("decimals", 1)
        if not _is_whole(decimals) or not 0 <= decimals <= 9:
            raise StepError("'decimals' must be a whole number from 0 to 9")

    def apply(self, df, params):
        import duckdb

        columns, by = _columns(params), params.get("by")
        _require_columns(df, [*columns, *([by] if by is not None else [])])
        if (df if by is None else df.filter(pl.col(by).is_not_null())).height == 0:
            raise StepError(f"There are no rows to tabulate{f' (with a {by})' if by else ''}")
        kinds = {c: _tabulate_kind(df.schema[c]) for c in columns}
        conn = duckdb.connect()
        try:
            conn.register("df", df.to_arrow())
            return pl.from_arrow(conn.sql(_tabulate_sql(params, "df", kinds)).to_arrow_table())
        finally:
            conn.close()

    def _query(self, params: dict[str, Any], input_ref: str) -> str:
        kinds = _tabulate_kinds(params)
        if kinds is None:
            raise NotExportable(
                f"'{self.describe(params)}' needs its columns' types for its code: make it in "
                "Sweet, or give the pipeline the source's schema"
            )
        return _tabulate_sql(params, input_ref, kinds)

    def to_polars(self, params):
        query = self._query(params, "df")
        text = f'r"""\n{query}\n"""' if '"""' not in query else json.dumps(query)
        return f'duckdb.connect().register("df", df).sql({text}).pl()'

    def to_sql(self, params, input_ref, columns):
        return self._query(params, input_ref)

    def describe(self, params):
        by = params.get("by")
        groups = f" by {by}" if by is not None else ""
        total = " with a total" if params.get("total") and by is not None else ""
        return f"Tabulate {_names(_columns(params))}{groups}{total}"


@step_type("split")
class SplitStep(StepType):
    """Split a text column into several at a separator. Params: `column`, `by` (the
    separator), `into` (the new columns' names), optional `keep` (keep `column` too;
    default False).

    The new columns take `column`'s place (or follow it, with `keep`). What's past the
    last separator used stays in the last column, separators and all; missing parts are
    null.
    """

    required = ("column", "by", "into")

    def validate(self, params):
        super().validate(params)
        into = _columns(params, "into")
        if len(into) < 2:
            raise StepError("'into' must name at least two columns")
        if len(set(into)) < len(into):
            raise StepError("'into' names a column twice")
        if not isinstance(params["by"], str) or not params["by"]:
            raise StepError('\'by\' must be a separator, such as "," or " "')
        if params.get("keep") and params["column"] in into:
            raise StepError(f"'{params['column']}' is kept, so it can't be in 'into' too")

    def _parts(self, params: dict[str, Any]) -> pl.Expr:
        into = _columns(params, "into")
        parts = pl.col(params["column"]).str.splitn(params["by"], len(into))
        return parts.struct.rename_fields(into)

    def _parts_code(self, params: dict[str, Any]) -> str:
        into = _columns(params, "into")
        return (
            f"pl.col({json.dumps(params['column'])}).str.splitn({json.dumps(params['by'])}, "
            f"{len(into)}).struct.rename_fields({_cols_py(into)})"
        )

    def apply(self, df, params):
        column = params["column"]
        _require_columns(df, [column])
        replacing = [] if params.get("keep") else [column]
        _check_new_columns(frame_schema(df).names(), _columns(params, "into"), replacing)
        if params.get("keep"):
            return df.with_columns(_after(column, self._parts(params).struct.unnest())).unnest(
                column
            )
        return df.with_columns(self._parts(params).alias(column)).unnest(column)

    def to_polars(self, params):
        column = json.dumps(params["column"])
        if params.get("keep"):
            parts = _after_code(params["column"], f"{self._parts_code(params)}.struct.unnest()")
            return f"df.with_columns({parts}).unnest({column})"
        return f"df.with_columns({self._parts_code(params)}.alias({column})).unnest({column})"

    def to_sql(self, params, input_ref, columns):
        if columns is None:
            return None  # (The parts go in the column's place, which isn't known)
        column, into, by = params["column"], _columns(params, "into"), sql_literal(params["by"])
        parts, n = f"string_split({q(column)}, {by})", len(into)
        new = [f"{parts}[{i}] AS {q(name)}" for i, name in enumerate(into[:-1], 1)]
        new.append(
            f"CASE WHEN len({parts}) >= {n} THEN array_to_string({parts}[{n}:], {by}) END "
            f"AS {q(into[-1])}"
        )
        select = []
        for c in columns:
            if c != column or params.get("keep"):
                select.append(q(c))
            if c == column:
                select += new
        return f"SELECT {', '.join(select)} FROM {input_ref}"

    def describe(self, params):
        into = ", ".join(_columns(params, "into"))
        return f"Split {params['column']} by {json.dumps(params['by'])} into {into}"


@step_type("combine")
class CombineStep(StepType):
    """Join columns' values into one text column. Params: `columns`, `into` (the new
    column's name), optional `separator` (default " ") and `keep` (keep `columns` too;
    default False).

    Nulls are skipped (a row of nulls gives empty text), and other types are written as
    text. The new column takes the first column's place (or, with `keep`, follows the last).
    """

    required = ("columns", "into")

    def validate(self, params):
        super().validate(params)
        cols = _columns(params)
        if len(cols) < 2 or len(set(cols)) < len(cols):
            raise StepError("'combine' needs at least two different columns")
        if not isinstance(params.get("separator", " "), str):
            raise StepError("'separator' must be text")
        if params.get("keep") and params["into"] in cols:
            raise StepError(f"'{params['into']}' is kept, so it can't be 'into' too")

    def _joined(self, params: dict[str, Any]) -> pl.Expr:
        separator = params.get("separator", " ")
        return pl.concat_str(_columns(params), separator=separator, ignore_nulls=True)

    def _joined_code(self, params: dict[str, Any]) -> str:
        separator = json.dumps(params.get("separator", " "))
        return (
            f"pl.concat_str({_cols_py(_columns(params))}, separator={separator}, ignore_nulls=True)"
        )

    def apply(self, df, params):
        cols, into = _columns(params), params["into"]
        _require_columns(df, cols)
        _check_new_columns(frame_schema(df).names(), [into], [] if params.get("keep") else cols)
        if params.get("keep"):
            return df.with_columns(_after(cols[-1], self._joined(params).alias(into))).unnest(
                cols[-1]
            )
        combined = df.with_columns(self._joined(params).alias(cols[0])).drop(cols[1:])
        return combined.rename({cols[0]: into}) if into != cols[0] else combined

    def to_polars(self, params):
        cols, into = _columns(params), params["into"]
        joined = self._joined_code(params)
        if params.get("keep"):
            new = _after_code(cols[-1], f"{joined}.alias({json.dumps(into)})")
            return f"df.with_columns({new}).unnest({json.dumps(cols[-1])})"
        code = f"df.with_columns({joined}.alias({json.dumps(cols[0])})).drop({_cols_py(cols[1:])})"
        return code + (f".rename({json.dumps({cols[0]: into})})" if into != cols[0] else "")

    def to_sql(self, params, input_ref, columns):
        if columns is None:
            return None  # (The new column's place isn't known)
        cols, into = _columns(params), params["into"]
        separator = sql_literal(params.get("separator", " "))
        joined = f"concat_ws({separator}, {', '.join(q(c) for c in cols)}) AS {q(into)}"
        select = []
        for c in columns:
            if params.get("keep"):
                select += [q(c), joined] if c == cols[-1] else [q(c)]
            elif c == cols[0]:
                select.append(joined)
            elif c not in cols:
                select.append(q(c))
        return f"SELECT {', '.join(select)} FROM {input_ref}"

    def describe(self, params):
        separator = json.dumps(params.get("separator", " "))
        return f"Combine {_names(_columns(params))} into {params['into']} with {separator}"


def _bin_into(params: dict[str, Any]) -> str:
    return params.get("into") or f"{params['column']}_bin"


def _bin_labels(params: dict[str, Any]) -> list[str]:
    """Each range's label: the given ones, or like "(10, 20]"."""
    if params.get("labels"):
        return [str(label) for label in params["labels"]]
    left = params.get("closed", "right") == "left"
    edges = ["-inf", *(_number_text(b) for b in params["breaks"]), "inf"]
    last = len(edges) - 2
    return [
        f"{'[' if left and i else '('}{lo}, {hi}{')' if left or i == last else ']'}"
        for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
    ]


@step_type("bin")
class BinStep(StepType):
    """Put numbers into ranges. Params: `column`, and `breaks` (the ranges' edges, in
    order) or `width` (ranges of that size, from 0); optional `labels` (one for each range,
    one more than `breaks`), `closed` ("right", the default, for ranges like (10, 20], or
    "left" for [10, 20)), and `into` (default "{column}_bin"; `column` itself bins in place).

    With `breaks`, each value gets its range's label. With `width`, it gets its range's
    lower edge, a number (whole, if `width` is). Nulls stay null. The new column goes right
    after `column`.
    """

    required = ("column",)

    def validate(self, params):
        super().validate(params)
        breaks, width = params.get("breaks"), params.get("width")
        if breaks is None and width is None:
            raise StepError("'bin' needs 'breaks' (edges) or 'width' (a range's size)")
        if breaks is not None and width is not None:
            raise StepError("'bin' takes 'breaks' or 'width', not both")
        if width is not None:
            if not _is_number(width) or width <= 0:
                raise StepError("'width' must be a number above 0")
            if params.get("labels") or params.get("closed"):
                raise StepError("'labels' and 'closed' go with 'breaks', not 'width'")
            return
        if not isinstance(breaks, list) or not breaks or not all(map(_is_number, breaks)):
            raise StepError("'breaks' must be a list of numbers")
        if any(a >= b for a, b in zip(breaks, breaks[1:])):
            raise StepError("'breaks' must go up, with no number twice")
        labels = params.get("labels")
        if labels is not None and len(labels) != len(breaks) + 1:
            raise StepError(
                f"'labels' needs one label for each range: {len(breaks) + 1} for "
                f"{_count(len(breaks), 'break')}"
            )
        if params.get("closed", "right") not in ("right", "left"):
            raise StepError("'closed' must be 'right' or 'left'")

    def _expr(self, params: dict[str, Any]) -> pl.Expr:
        col = pl.col(params["column"])
        if params.get("width") is not None:
            width = params["width"]
            lower = (col / width).floor()
            return lower.cast(pl.Int64) * width if _is_whole(width) else lower * width
        left = params.get("closed", "right") == "left"
        labels = _bin_labels(params)
        expr = pl
        for edge, label in zip(params["breaks"], labels):
            expr = expr.when(col < edge if left else col <= edge).then(pl.lit(label))
        return expr.when(col.is_not_null()).then(pl.lit(labels[-1]))

    def _code(self, params: dict[str, Any]) -> str:
        col = f"pl.col({json.dumps(params['column'])})"
        if params.get("width") is not None:
            width = params["width"]
            if _is_whole(width):
                return f"({col} / {width}).floor().cast(pl.Int64) * {width}"
            return f"({col} / {width!r}).floor() * {width!r}"
        op = "<" if params.get("closed", "right") == "left" else "<="
        labels = _bin_labels(params)
        code = "pl"
        for edge, label in zip(params["breaks"], labels):
            code += f".when({col} {op} {edge!r}).then(pl.lit({json.dumps(label)}))"
        return code + f".when({col}.is_not_null()).then(pl.lit({json.dumps(labels[-1])}))"

    def _sql(self, params: dict[str, Any]) -> str:
        col = q(params["column"])
        if params.get("width") is not None:
            width = params["width"]
            if _is_whole(width):
                return f"CAST(floor({col} / {width}) AS BIGINT) * {width}"
            return f"floor({col} / {width!r}) * {width!r}"
        op = "<" if params.get("closed", "right") == "left" else "<="
        labels = _bin_labels(params)
        cases = " ".join(
            f"WHEN {col} {op} {edge!r} THEN {sql_literal(label)}"
            for edge, label in zip(params["breaks"], labels)
        )
        return f"CASE {cases} WHEN {col} IS NOT NULL THEN {sql_literal(labels[-1])} END"

    def apply(self, df, params):
        column, into = params["column"], _bin_into(params)
        _require_columns(df, [column])
        if into == column:
            return df.with_columns(self._expr(params).alias(column))
        _check_new_columns(frame_schema(df).names(), [into])
        return df.with_columns(_after(column, self._expr(params).alias(into))).unnest(column)

    def to_polars(self, params):
        column, into = params["column"], _bin_into(params)
        if into == column:
            return f"df.with_columns(({self._code(params)}).alias({json.dumps(column)}))"
        new = _after_code(column, f"({self._code(params)}).alias({json.dumps(into)})")
        return f"df.with_columns({new}).unnest({json.dumps(column)})"

    def to_sql(self, params, input_ref, columns):
        column, into = params["column"], _bin_into(params)
        if into == column:
            return f"SELECT * REPLACE ({self._sql(params)} AS {q(column)}) FROM {input_ref}"
        if columns is None:
            return None  # (The new column's place isn't known)
        select = []
        for c in columns:
            select.append(q(c))
            if c == column:
                select.append(f"{self._sql(params)} AS {q(into)}")
        return f"SELECT {', '.join(select)} FROM {input_ref}"

    def describe(self, params):
        if params.get("width") is not None:
            how = f"every {_number_text(params['width'])}"
        else:
            how = f"at {', '.join(_number_text(b) for b in params['breaks'])}"
        into = f" into {params['into']}" if params.get("into") else ""
        closed = ", closed left" if params.get("closed") == "left" else ""
        return f"Bin {params['column']} {how}{into}{closed}"


@step_type("slice")
class SliceStep(StepType):
    """Keep a run of rows by position. Params: optional `offset` (the first row's 0-based
    position; negative counts from the end, so -10 is ten rows from the end; default 0)
    and `length` (how many rows; default: to the end).

    A run that starts before the first row keeps the part of it that's there.
    """

    stateful = True

    def validate(self, params):
        offset, length = params.get("offset"), params.get("length")
        if offset is None and length is None:
            raise StepError("'slice' needs an 'offset' or a 'length'")
        if offset is not None and not _is_whole(offset):
            raise StepError("'offset' must be a whole number")
        if length is not None and (not _is_whole(length) or length < 0):
            raise StepError("'length' must be a whole number, 0 or more")

    def apply(self, df, params):
        return df.slice(params.get("offset") or 0, params.get("length"))

    def to_polars(self, params):
        offset, length = params.get("offset") or 0, params.get("length")
        if offset == 0 and length is not None:
            return f"df.head({length})"
        if offset < 0 and length is None:
            return f"df.tail({-offset})"
        return f"df.slice({offset}{f', {length}' if length is not None else ''})"

    def to_sql(self, params, input_ref, columns):
        offset, length = params.get("offset") or 0, params.get("length")
        # (Positions count from 0 and ROW_N from 1, so the first row kept has ROW_N start + 1)
        start = str(offset) if offset >= 0 else f"count(*) OVER () - {-offset}"
        keep = [f"{ROW_N} > {start}"] if offset else []
        if length is not None:
            keep.append(f"{ROW_N} <= {start} + {length}")
        where = f" {'QUALIFY' if offset < 0 else 'WHERE'} {' AND '.join(keep)}" if keep else ""
        return f"SELECT * EXCLUDE ({ROW_N}) FROM {_numbered(input_ref)}{where} ORDER BY {ROW_N}"

    def describe(self, params):
        offset, length = params.get("offset") or 0, params.get("length")
        if length is None:
            if offset < 0:
                return f"Slice: last {_count(-offset, 'row')}"
            return f"Slice: rows from index {offset}"
        if offset == 0:
            return f"Slice: first {_count(length, 'row')}"
        start = f"index {offset}" if offset > 0 else f"{-offset} before the end"
        return f"Slice: {_count(length, 'row')} from {start}"


#: The constants of the hash that orders a sample's rows (MurmurHash3's 32-bit finalizer,
#: on each row's position plus a multiple of the golden ratio for the seed)
_GOLDEN, _MIX1, _MIX2 = 2654435769, 2246822507, 3266489909


def _sample_start(params: dict[str, Any]) -> int:
    return (int(params.get("seed") or 0) + 1) * _GOLDEN % 2**32


def _sample_key(params: dict[str, Any]) -> pl.Expr:
    """A hash of each row's position: the sample is the rows that hash lowest."""
    key = (pl.int_range(pl.len(), dtype=pl.UInt64) + _sample_start(params)) % 2**32
    key = (key ^ key // 65536) * _MIX1 % 2**32
    key = (key ^ key // 8192) * _MIX2 % 2**32
    return key ^ key // 65536


def _sample_size(params: dict[str, Any]) -> tuple[Any, str, str]:
    """How many rows a sample keeps, as a Polars expression, its code, and SQL."""
    if params.get("n") is not None:
        n = int(params["n"])
        return n, str(n), str(n)
    fraction = float(params["fraction"])
    return (
        (pl.len() * fraction + 0.5).floor(),
        f"(pl.len() * {fraction!r} + 0.5).floor()",
        f"floor(count(*) OVER () * {fraction!r} + 0.5)",
    )


@step_type("sample")
class SampleStep(StepType):
    """Keep a sample of the rows, in their order. Params: `n` (how many rows) or
    `fraction` (a share of them, from 0 to 1, rounded to the nearest row), and optional
    `seed` (a whole number; default 0).

    The sample is the rows whose positions hash lowest, so a seed picks the same rows
    every time, in Polars and in SQL alike.
    """

    stateful = True

    def validate(self, params):
        n, fraction = params.get("n"), params.get("fraction")
        if n is None and fraction is None:
            raise StepError("'sample' needs 'n' (rows) or 'fraction' (a share of them)")
        if n is not None and fraction is not None:
            raise StepError("'sample' takes 'n' or 'fraction', not both")
        if n is not None and (not _is_whole(n) or n < 0):
            raise StepError("'n' must be a whole number, 0 or more")
        if fraction is not None and (not _is_number(fraction) or not 0 <= fraction <= 1):
            raise StepError("'fraction' must be a number from 0 to 1")
        if params.get("seed") is not None and not _is_whole(params["seed"]):
            raise StepError("'seed' must be a whole number")

    def apply(self, df, params):
        size, _, _ = _sample_size(params)
        return df.filter(_sample_key(params).rank("ordinal") <= size)

    def to_polars(self, params):
        _, size, _ = _sample_size(params)
        return (
            f"df.filter(((pl.int_range(pl.len(), dtype=pl.UInt64) + {_sample_start(params)}) "
            f"% 2**32).pipe(lambda key: (key ^ key // 65536) * {_MIX1} % 2**32)"
            f".pipe(lambda key: (key ^ key // 8192) * {_MIX2} % 2**32)"
            f'.pipe(lambda key: key ^ key // 65536).rank("ordinal") <= {size})'
        )

    def to_polars_statements(self, params):
        _, size, _ = _sample_size(params)
        return (
            f"sample_key = (pl.int_range(pl.len(), dtype=pl.UInt64) + {_sample_start(params)}) "
            f"% 2**32\n"
            f"sample_key = (sample_key ^ sample_key // 65536) * {_MIX1} % 2**32\n"
            f"sample_key = (sample_key ^ sample_key // 8192) * {_MIX2} % 2**32\n"
            f'df = df.filter((sample_key ^ sample_key // 65536).rank("ordinal") <= {size})'
        )

    def to_sql(self, params, input_ref, columns):
        _, _, size = _sample_size(params)
        h, big = "__sweet_h", "4294967296"
        keys = (
            f"(CAST({ROW_N} - 1 AS UBIGINT) + CAST({_sample_start(params)} AS UBIGINT)) % {big} "
            f"AS {h}0, xor({h}0, {h}0 >> 16) * CAST({_MIX1} AS UBIGINT) % {big} AS {h}1, "
            f"xor({h}1, {h}1 >> 13) * CAST({_MIX2} AS UBIGINT) % {big} AS {h}2"
        )
        return (
            f"SELECT * EXCLUDE ({ROW_N}, {h}0, {h}1, {h}2) FROM (SELECT *, {keys} FROM "
            f"{_numbered(input_ref)}) QUALIFY row_number() OVER (ORDER BY xor({h}2, {h}2 >> 16)) "
            f"<= {size} ORDER BY {ROW_N}"
        )

    def describe(self, params):
        if params.get("n") is not None:
            size = _count(int(params["n"]), "row")
        else:
            size = f"{float(params['fraction']) * 100:g}% of rows"
        seed = f" (seed {params['seed']})" if params.get("seed") else ""
        return f"Sample: {size}{seed}"


@step_type("concat")
class ConcatStep(StepType):
    """Stack a file's rows below the data. Params: `path`, optional `format`.

    Columns are matched by name: a column only one side has is null in the other side's
    rows, and a column with a different type on each side takes a type both fit. The
    file's own columns come last.
    """

    stateful = True
    required = ("path",)

    def apply(self, df, params):
        rows = _read_file(params)
        if isinstance(df, pl.DataFrame):
            rows = rows.collect()
        return pl.concat([df, rows], how="diagonal_relaxed")

    def to_polars(self, params):
        return f'pl.concat([df, {_read_file_code(params)}], how="diagonal_relaxed")'

    def to_sql(self, params, input_ref, columns):
        read = _read_file_sql(params)
        if read is None:
            return None
        part = "__sweet_part"
        sides = " UNION ALL BY NAME ".join(
            f"SELECT *, {i} AS {part}, row_number() OVER () AS {ROW_N} FROM {source}"
            for i, source in enumerate([input_ref, read], 1)
        )
        return f"SELECT * EXCLUDE ({part}, {ROW_N}) FROM ({sides}) ORDER BY {part}, {ROW_N}"

    def describe(self, params):
        return f"Concat rows from {Path(params['path']).name}"
