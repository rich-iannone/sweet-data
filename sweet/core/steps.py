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
    """

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    author: str = "human"
    enabled: bool = True
    description: str = ""

    @property
    def type(self) -> StepType:
        return STEP_TYPES.get(self.kind)

    @property
    def stateful(self) -> bool:
        """Whether the step needs to see all rows at once (vs. row-by-row)."""
        return self.type.is_stateful(self.params)

    @property
    def label(self) -> str:
        return self.description or self.type.describe(self.params)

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
        return StepError(f"Step '{self.label}' failed: {why or error}")

    def to_polars(self) -> str:
        """Render as a Polars expression producing the new `df`."""
        return self.type.to_polars(self.params)

    def to_polars_statements(self) -> str:
        """Render as Python statement(s) that update `df`."""
        return self.type.to_polars_statements(self.params)

    def to_sql(self, input_ref: str, columns: list[str] | None = None) -> str:
        """Render as a DuckDB query reading from `input_ref`.

        Raises:
            NotExportable: If this step has no SQL equivalent.
        """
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
        if self.author != "human":
            d["author"] = self.author
        if not self.enabled:
            d["enabled"] = False
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Step:
        if "kind" not in d:
            raise StepError(f"Step is missing 'kind': {d!r}")
        kwargs: dict[str, Any] = {
            "kind": d["kind"],
            "params": dict(d.get("params") or {}),
            "author": d.get("author", "human"),
            "enabled": d.get("enabled", True),
            "description": d.get("description", ""),
        }
        if d.get("id"):
            kwargs["id"] = str(d["id"])
        return cls(**kwargs)


# -----------------------------------------------------------------------------
# Step types
# -----------------------------------------------------------------------------


class StepType:
    """Base class for step implementations. Subclasses register via `@step_type`."""

    kind: ClassVar[str] = ""
    stateful: ClassVar[bool] = False
    #: Whether `apply` works on a LazyFrame (otherwise the frame is collected first).
    lazy: ClassVar[bool] = True
    required: ClassVar[tuple[str, ...]] = ()

    def validate(self, params: dict[str, Any]) -> None:
        missing = [k for k in self.required if k not in params]
        if missing:
            raise StepError(f"'{self.kind}' step is missing parameter(s): {', '.join(missing)}")

    def is_stateful(self, params: dict[str, Any]) -> bool:
        """Whether a step with these params needs all rows at once (default: `stateful`)."""
        return self.stateful

    def apply(self, df: pl.DataFrame, params: dict[str, Any]) -> pl.DataFrame:
        raise NotImplementedError

    def to_polars(self, params: dict[str, Any]) -> str:
        raise NotImplementedError

    def to_polars_statements(self, params: dict[str, Any]) -> str:
        return f"df = {self.to_polars(params)}"

    def to_sql(
        self, params: dict[str, Any], input_ref: str, columns: list[str] | None
    ) -> str | None:
        return None

    def describe(self, params: dict[str, Any]) -> str:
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
    expressions mean the same thing in a step, its Polars export, and its SQL export.
    """
    return pl.sql_expr(sql)


def _expr_param(params: dict[str, Any], kind: str) -> pl.Expr:
    if "sql" in params:
        return sql_expr(params["sql"])
    if "expr" in params:
        return eval_polars_expr(params["expr"])
    raise StepError(f"'{kind}' step needs an 'expr' (Polars) or 'sql' parameter")


def _expr_code(params: dict[str, Any]) -> str:
    if "sql" in params:
        return f"pl.sql_expr({json.dumps(params['sql'])})"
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


#: Each row's position in a step's SQL input, for steps whose result depends on row order
ROW_N = "__sweet_n"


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


def _require_columns(df: Frame, columns: list[str]) -> None:
    names = frame_schema(df).names()
    missing = [c for c in columns if c not in names]
    if missing:
        raise StepError(f"Column(s) not found: {', '.join(missing)}")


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


def _parse_text(expr: pl.Expr, dtype: pl.DataType, strict: bool) -> pl.Expr:
    """Text `expr` read as `dtype` (one of `_PARSED_TYPES`)."""
    name = dtype_name(dtype)
    if name == "Date":
        return expr.str.to_date(strict=strict)
    if name == "Time":
        return expr.str.to_time(strict=strict)
    if name == "Datetime":
        if isinstance(dtype, pl.Datetime):
            return expr.str.to_datetime(
                time_unit=dtype.time_unit, time_zone=dtype.time_zone, strict=strict
            )
        return expr.str.to_datetime(strict=strict)
    default = {} if strict else {"default": None}
    return (
        expr.str.strip_chars()
        .str.to_lowercase()
        .replace_strict(BOOLEAN_TEXT, return_dtype=pl.Boolean, **default)
    )


def _parse_text_code(expr: str, dtype: str, strict: bool) -> str:
    """Polars code for `_parse_text` (`dtype` as written in a step's params)."""
    parsed = parse_dtype(dtype)
    name = dtype_name(parsed)
    flag = "" if strict else "strict=False"
    if name in ("Date", "Time"):
        return f"{expr}.str.to_{name.lower()}({flag})"
    if name == "Datetime":
        args = [flag] if flag else []
        if isinstance(parsed, pl.Datetime):
            args = [f"time_unit={parsed.time_unit!r}", f"time_zone={parsed.time_zone!r}", *args]
        return f"{expr}.str.to_datetime({', '.join(args)})"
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
) -> pl.Expr:
    """`expr` (of type `source`) as `target`. Text is parsed as dates, times, and booleans
    (which Polars won't cast it to), as SQL's CAST does. With `numbers`, text cast to a
    number is read for the number in it (see `number_text`)."""
    if source == pl.String and numbers and target.is_numeric():
        text = number_text(expr)
        if strict:  # Text with no number in it fails, as it does without `numbers`
            text = pl.coalesce(text, expr)
        return text.cast(target, strict=strict)
    if source == pl.String and dtype_name(target) in _PARSED_TYPES:
        return _parse_text(expr, target, strict)
    return expr.cast(target, strict=strict)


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
        return df.filter(_expr_param(params, self.kind))

    def to_polars(self, params):
        return f"df.filter({_expr_code(params)})"

    def to_sql(self, params, input_ref, columns):
        if "sql" not in params:
            return None
        return f"SELECT * FROM {input_ref} WHERE {params['sql']}"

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
        raise StepError(f"Column(s) not found: {', '.join(missing)}")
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
    True), and optional `numbers` (default False): text cast to a number is read for the
    number in it, so "$1,234.50" is 1234.5 (see `number_text`)."""

    required = ("columns",)

    def validate(self, params):
        super().validate(params)
        if not isinstance(params["columns"], dict) or not params["columns"]:
            raise StepError("'cast' step needs 'columns' as a mapping of column -> type")
        for dtype in params["columns"].values():
            parse_dtype(dtype)

    def apply(self, df, params):
        mapping = params["columns"]
        _require_columns(df, list(mapping))
        options = {"strict": params.get("strict", True), "numbers": params.get("numbers", False)}
        schema = frame_schema(df)
        return df.with_columns(
            [cast_expr(pl.col(c), schema[c], parse_dtype(t), **options) for c, t in mapping.items()]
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
                parse = _parse_text_code(col, t, strict)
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
            parts.append(f"{fn}({value} AS {sql_type}) AS {q(c)}")
        return f"SELECT * REPLACE ({', '.join(parts)}) FROM {input_ref}"

    def describe(self, params):
        casts = ", ".join(f"{c} → {normalize_dtype_name(t)}" for c, t in params["columns"].items())
        return f"Cast: {casts}" + (" (numbers in text)" if params.get("numbers") else "")

    def explain(self, df, params):
        """The first value a strict cast met that doesn't fit, and how many others don't."""
        if not params.get("strict", True):
            return None
        numbers = params.get("numbers", False)
        schema = frame_schema(df)
        for c, t in params["columns"].items():
            col = pl.col(c)
            misfit = (
                col.is_not_null()
                & cast_expr(col, schema[c], parse_dtype(t), strict=False, numbers=numbers).is_null()
            )
            value, n = (
                df.lazy()
                .select(col.filter(misfit).first().alias("value"), misfit.sum().alias("n"))
                .collect()
                .row(0)
            )
            if n:
                more = {1: "", 2: " (nor does 1 other)"}.get(n, f" (nor do {n - 1:,} others)")
                return f"{value!r} in {c} doesn't fit {normalize_dtype_name(t)}{more}"
        return None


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
            if not dtype:
                return None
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
        col = params["column"]
        position = params.get("position")
        if position is not None:
            if columns is None:
                return None
            names = [q(c) for c in columns]
            names.insert(min(int(position), len(names)), f"{params['sql']} AS {q(col)}")
            return f"SELECT {', '.join(names)} FROM {input_ref}"
        if columns is not None and col in columns:
            return f"SELECT * REPLACE ({params['sql']} AS {q(col)}) FROM {input_ref}"
        return f"SELECT *, {params['sql']} AS {q(col)} FROM {input_ref}"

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
            raise StepError(f"Column(s) not found: {', '.join(unknown)}")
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

        conn = duckdb.connect()
        try:
            conn.register(params.get("table") or "df", df.to_arrow())
            return pl.from_arrow(conn.sql(params["query"]).to_arrow_table())
        finally:
            conn.close()

    def to_polars(self, params):
        table = json.dumps(params.get("table") or "df")
        return f"duckdb.connect().register({table}, df).sql({json.dumps(params['query'])}).pl()"

    def to_sql(self, params, input_ref, columns):
        table = params.get("table") or "df"
        return f"WITH {q(table)} AS (SELECT * FROM {input_ref}) {params['query']}"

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
    exports to both Polars and SQL. Excluding a value keeps null rows.

    Raises:
        StepError: For values that can't be compared (lists, structs, ...).
    """
    col = q(column)
    if value is None:
        sql = f"{col} IS NOT NULL" if exclude else f"{col} IS NULL"
        return Step("filter", {"sql": sql})
    if isinstance(value, float) and value != value:  # NaN
        target = f"pl.col({json.dumps(column)})"
        expr = f"~{target}.is_nan() | {target}.is_null()" if exclude else f"{target}.is_nan()"
        return Step("filter", {"expr": expr}, description=_value_label(column, value, exclude))

    literal: str | None = None
    if isinstance(value, (bool, int, float, str)):
        literal = sql_literal(value)
    elif dtype == pl.Date:
        literal = f"CAST('{value.isoformat()}' AS DATE)"
    elif isinstance(dtype, pl.Datetime) and dtype.time_zone is None:
        literal = f"CAST('{value.isoformat()}' AS TIMESTAMP)"

    if literal is not None:
        sql = f"{col} <> {literal} OR {col} IS NULL" if exclude else f"{col} = {literal}"
        return Step("filter", {"sql": sql}, description=_value_label(column, value, exclude))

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
        if params.get("columns"):
            subset = _columns(params)
        elif columns is not None:
            subset = [c for c in columns if not c.startswith("__sweet_")]
        else:
            return None  # (Whole rows, but which columns they have isn't known)
        latest = " DESC" if params.get("keep", "first") == "last" else ""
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

    Params: `time` (a datetime column), `every` (e.g. "30s", "1m", "1h", "1d"),
    `aggs` ({output column: SQL aggregate, e.g. "AVG(temp)"}), optional `by`
    (group columns). Output columns: time, by..., aggs, sorted by time then `by`.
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
        aggs = [sql_expr(expr).alias(name) for name, expr in params["aggs"].items()]
        grouped = df.sort(time_col).group_by_dynamic(
            time_col, every=params["every"], group_by=by or None
        )
        return grouped.agg(aggs).select([time_col, *by, *params["aggs"]]).sort([time_col, *by])

    def to_polars(self, params):
        time_col, by = params["time"], list(params.get("by") or [])
        aggs = ", ".join(
            f"pl.sql_expr({json.dumps(expr)}).alias({json.dumps(name)})"
            for name, expr in params["aggs"].items()
        )
        group = f", group_by={_cols_py(by)}" if by else ""
        order = _cols_py([time_col, *by])
        return (
            f"df.sort({json.dumps(time_col)}).group_by_dynamic({json.dumps(time_col)}, "
            f"every={json.dumps(params['every'])}{group}).agg([{aggs}])"
            f".select({_cols_py([time_col, *by, *params['aggs']])}).sort({order})"
        )

    def to_sql(self, params, input_ref, columns):
        interval = _interval_sql(params["every"])
        if interval is None:
            return None
        time_col, by = params["time"], list(params.get("by") or [])
        select = [f"time_bucket({interval}, {q(time_col)}) AS {q(time_col)}", *[q(b) for b in by]]
        select += [f"{expr} AS {q(name)}" for name, expr in params["aggs"].items()]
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
        from .io import READERS, format_for_path

        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        how = params.get("how", "left")
        if how not in ("left", "inner"):
            raise StepError("how must be 'left' or 'inner'")
        _require_columns(df, on)
        fmt = params.get("format") or format_for_path(params["path"])
        reader = READERS.get(fmt)
        lookup = reader.scan(params["path"]) if reader.scan else reader.read(params["path"]).lazy()
        if isinstance(df, pl.DataFrame):
            return df.join(lookup.collect(), on=on, how=how, coalesce=True, maintain_order="left")
        return df.join(lookup, on=on, how=how, coalesce=True, maintain_order="left")

    def to_polars(self, params):
        from .io import READERS, format_for_path

        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        fmt = params.get("format") or format_for_path(params["path"])
        read = READERS.get(fmt).code(params["path"])
        how = json.dumps(params.get("how", "left"))
        return (
            f"df.join({read}, on={_cols_py(on)}, how={how}, coalesce=True, maintain_order='left')"
        )

    def to_sql(self, params, input_ref, columns):
        from .io import format_for_path

        on = [params["on"]] if isinstance(params["on"], str) else list(params["on"])
        fmt = params.get("format") or format_for_path(params["path"])
        fn = {"csv": "read_csv_auto", "parquet": "read_parquet", "json": "read_json_auto",
              "ndjson": "read_json_auto"}.get(fmt)  # fmt: skip
        if fn is None:
            return None
        path = params["path"].replace("'", "''")
        kind = "LEFT JOIN" if params.get("how", "left") == "left" else "JOIN"
        return (
            f"SELECT * FROM {input_ref} {kind} {fn}('{path}') USING ({', '.join(q(c) for c in on)})"
        )

    def describe(self, params):
        on = params["on"] if isinstance(params["on"], str) else ", ".join(params["on"])
        return f"Join {Path(params['path']).name} on {on}"
