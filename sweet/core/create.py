"""Making sheets: small tables from rows, a CSV snippet, or column names and types.

`make_frame` builds the table, for `sweet new`, the agents' `create_sheet`, and the
viewer's new and pasted sheets. Rows are JSON-like values (objects, or lists named by
`columns`); a CSV snippet is read as a paste is, each column as numbers, true/false, or
dates where all of its values are. `columns` names and types them::

    make_frame(rows=[{"region": "East", "revenue": 120}])
    make_frame(csv="region,revenue\\nEast,120", columns=["revenue: Float64"])
    make_frame(columns=["region", "revenue: Int64"])  # No rows yet

A sheet made this way has no file behind it, so its pipeline keeps the data itself, as
an inline source (CSV text, read back with the pipeline's schema). The pipeline then
replays, and exports to Polars and SQL with the data written out::

    source:
      data: |
        region,revenue
        East,120
      format: csv
"""

from __future__ import annotations

import csv as csv_module
import datetime as dt
import io
import json
from collections.abc import Mapping
from typing import Any

import polars as pl

from .clipboard import _DATE, column_names, infer_column
from .steps import _SQL_TYPES, StepError, _parse_cells, _py, dtype_name, parse_dtype, q, sql_literal

#: The most cells (rows × columns) a made sheet holds; more belongs in a file
MAX_CELLS = 10_000

TYPES = "String, Int64, Float64, Boolean, Date, Datetime, or Time"

#: How each temporal type is written, for the error when a value doesn't fit
_EXAMPLES = {"Date": "2026-01-31", "Datetime": "2026-01-31 14:30", "Time": "14:30"}


def parse_columns(columns: Any) -> dict[str, pl.DataType | None]:
    """Column specs as {name: type, or None where none is given}.

    `columns` is a list of names, each with an optional type after a colon ("region",
    "revenue: Int64"), or a mapping of names to types.

    Raises:
        ValueError: For a blank or repeated name, or a type Sweet can't make.
    """
    if columns is None:
        return {}
    if isinstance(columns, str):
        raise ValueError('columns is a list, like ["region", "revenue: Int64"]')
    if isinstance(columns, Mapping):
        items = [(str(n), str(t) if t else None) for n, t in columns.items()]
    else:
        items = []
        for spec in columns:
            if not isinstance(spec, str):
                raise ValueError(f'A column is a name, or "name: type", not {json.dumps(spec)}')
            name, colon, type_name = spec.rpartition(":")
            items.append((name, type_name.strip() or None) if colon else (spec, None))
    specs: dict[str, pl.DataType | None] = {}
    for name, type_name in items:
        name = name.strip()
        if not name:
            raise ValueError("A column needs a name")
        if name in specs:
            raise ValueError(f"The column '{name}' is named twice")
        specs[name] = column_type(type_name, name) if type_name else None
    return specs


def column_type(type_name: str, column: str | None = None) -> pl.DataType:
    """The type `type_name` names ("Int64", "int", "date", ...), if a made sheet can have it.

    Raises:
        ValueError: If it names no type, or one Sweet doesn't make.
    """
    where = f" for '{column}'" if column else ""
    try:
        dtype = parse_dtype(type_name)
    except StepError:
        raise ValueError(f"Unknown type '{type_name}'{where}: use {TYPES}") from None
    dtype = dtype() if isinstance(dtype, type) else dtype
    if not _storable(dtype):
        raise ValueError(f"A made sheet's columns are {TYPES}, not {dtype}{where}")
    return dtype


def _storable(dtype: pl.DataType) -> bool:
    """Whether a column of `dtype` can be made (and kept as inline CSV, and read by SQL)."""
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return False
    return dtype_name(dtype) in _SQL_TYPES


def make_frame(
    *,
    rows: list[Any] | None = None,
    csv: str | None = None,
    columns: Any = None,
    header: bool = True,
) -> pl.DataFrame:
    """A small table from `rows`, a `csv` snippet, or just `columns` (with no rows).

    Args:
        rows: Objects ({column: value}, the columns in the order the rows first use
            them), or lists of values in the order of `columns`.
        csv: Comma- or tab-separated text, its first line the column names (unless
            `header` is false, when `columns` names them, or they're column_1, ...).
        columns: Names, each with an optional type ("revenue: Int64"), or a mapping of
            names to types. They name list rows (and a CSV without a header), and type
            the columns of objects and of a CSV with one.
        header: Whether the CSV's first line names its columns.

    Untyped values keep their JSON kind (ISO dates, like 2026-01-31, are read as dates);
    a CSV's columns are read as a paste's are. Typed values are read as they would be
    typed into a cell.

    Raises:
        ValueError: Saying what doesn't fit: mixed kinds of value, a value that isn't
            its column's type, rows longer than the columns, or more than `MAX_CELLS`.
    """
    if rows is not None and csv is not None:
        raise ValueError("Give rows or csv, not both")
    specs = parse_columns(columns)
    if csv is not None:
        names, body = _read_csv(csv, header, specs)
        return _frame(names, body, specs, text=True)
    if rows:
        names, body = _read_rows(rows, specs)
        return _frame(names, body, specs, text=False)
    if not specs:
        raise ValueError("A sheet needs columns: give rows, csv, or column names")
    _check_size(0, len(specs))
    return pl.DataFrame(schema={n: t or pl.String for n, t in specs.items()})


def _read_rows(rows: list[Any], specs: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """Column names and rows of values, from objects or lists."""
    if not isinstance(rows, list):
        raise ValueError("rows is a list of objects ({column: value}) or of lists")
    if all(isinstance(r, Mapping) for r in rows):
        names: list[str] = []
        for row in rows:
            names += [str(k) for k in row if str(k) not in names]
        if any(not n.strip() for n in names):
            raise ValueError("A column needs a name")
        unknown = [n for n in specs if n not in names]
        if unknown:
            raise ValueError(
                f"columns names {_quoted(unknown)}, which the rows don't have (they have "
                f"{_quoted(names)})"
            )
        _check_size(len(rows), len(names))
        return names, [[row.get(n) for n in names] for row in rows]
    if all(isinstance(r, list) for r in rows):
        if not specs:
            raise ValueError(
                "Rows given as lists need names: give columns (in order), or give the rows "
                'as objects, like {"region": "East"}'
            )
        names = list(specs)
        _check_size(len(rows), len(names))
        for n, row in enumerate(rows, 1):
            if len(row) > len(names):
                raise ValueError(
                    f"Row {n} has {len(row)} values, but {_there_are(names)} ({_quoted(names)})"
                )
        return names, [row + [None] * (len(names) - len(row)) for row in rows]
    raise ValueError("Rows are all objects ({column: value}) or all lists of values")


def _read_csv(
    text: str, header: bool, specs: dict[str, Any]
) -> tuple[list[str], list[list[str | None]]]:
    """Column names and rows of trimmed text (blank as null), from a CSV snippet."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("The CSV is empty")
    delimiter = "\t" if "\t" in lines[0] else ","
    reader = csv_module.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True
    )
    try:
        parsed = [row for row in reader if any(cell.strip() for cell in row) or len(row) > 1]
    except csv_module.Error as e:
        raise ValueError(f"Couldn't read the CSV: {e}") from None
    body = [[cell.strip() or None for cell in row] for row in parsed]
    if header:
        first, body = parsed[0], body[1:]
        names = column_names(first, len(first))
        unknown = [n for n in specs if n not in names]
        if unknown:
            raise ValueError(
                f"columns names {_quoted(unknown)}, which the CSV's header doesn't (it has "
                f"{_quoted(names)})"
            )
        where = f"the header names {_plural(len(names), 'column')}"
    else:
        width = max(len(row) for row in body)
        names = list(specs) or [f"column_{i}" for i in range(1, width + 1)]
        where = f"{_there_are(names)} ({_quoted(names)})"
    _check_size(len(body), len(names))
    for n, row in enumerate(body, 1):
        if len(row) > len(names):
            line = delimiter.join(cell or "" for cell in row)
            raise ValueError(
                f"Row {n} ({line}) has {len(row)} values, but {where}: quote a value with a "
                'comma in it ("1,234")'
            )
    return names, [row + [None] * (len(names) - len(row)) for row in body]


def _check_size(rows: int, columns: int) -> None:
    if columns and rows * columns > MAX_CELLS:
        raise ValueError(
            f"That's {rows * columns:,} cells ({_plural(rows, 'row')} × "
            f"{_plural(columns, 'column')}), and a made sheet holds up to {MAX_CELLS:,}: "
            "write the data to a file and open it instead"
        )


def _frame(
    names: list[str], body: list[list[Any]], specs: dict[str, Any], *, text: bool
) -> pl.DataFrame:
    columns = []
    for j, name in enumerate(names):
        values = [row[j] for row in body]
        dtype = specs.get(name)
        if dtype is not None:
            columns.append(_typed(name, values, dtype))
        elif text:
            columns.append(infer_column(name, [v or "" for v in values]))
        else:
            columns.append(_untyped(name, values))
    return pl.DataFrame(columns)


def _typed(name: str, values: list[Any], dtype: pl.DataType) -> pl.Series:
    """Values read as `dtype`, as they'd be typed into a cell."""
    _check_flat(name, values)
    try:
        return _parse_cells(values, dtype, name)
    except StepError as e:
        example = _EXAMPLES.get(dtype_name(dtype))
        raise ValueError(f"{e}" + (f": write it like {example}" if example else "")) from None


#: What a JSON value is, for saying what a column mixes
_KINDS = {bool: "true/false", int: "numbers", float: "numbers", str: "text"}


def _untyped(name: str, values: list[Any]) -> pl.Series:
    """JSON values as a column of their kind (text that's all ISO dates as dates)."""
    _check_flat(name, values)
    present = [(i, v) for i, v in enumerate(values) if v is not None]
    kinds = {type(v) for _, v in present}
    if not kinds:
        return pl.Series(name, values, pl.String)
    if kinds == {bool}:
        return pl.Series(name, values, pl.Boolean)
    if kinds == {int}:
        if any(not -(2**63) <= v < 2**63 for _, v in present):
            raise ValueError(f"'{name}' has a number too big for Int64: give it type String")
        return pl.Series(name, values, pl.Int64)
    if kinds <= {int, float}:
        return pl.Series(name, [float(v) if v is not None else None for v in values], pl.Float64)
    if kinds == {str}:
        if all(_DATE.match(v) for _, v in present):
            dates = infer_column(name, [v or "" for v in values])
            if dates.dtype == pl.Date:
                return dates
        return pl.Series(name, values, pl.String)
    i, a = present[0]
    k, b = next((k, v) for k, v in present if _KINDS[type(v)] != _KINDS[type(a)])
    raise ValueError(
        f"'{name}' mixes {_KINDS[type(a)]} and {_KINDS[type(b)]} ({json.dumps(a)} in row "
        f"{i + 1}, {json.dumps(b)} in row {k + 1}): give it one kind of value (null for a "
        f'missing one), or a type in columns, like "{name}: String"'
    )


def _check_flat(name: str, values: list[Any]) -> None:
    for i, v in enumerate(values):
        if v is not None and not isinstance(v, (str, int, float, bool)):
            raise ValueError(
                f"'{name}' has {json.dumps(v, default=str)} in row {i + 1}: a cell holds one "
                "value (text, a number, true/false, or null)"
            )


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _there_are(names: list[str]) -> str:
    return f"there {'is' if len(names) == 1 else 'are'} {_plural(len(names), 'column')}"


def _quoted(names: list[str]) -> str:
    return ", ".join(f"'{n}'" for n in names)


# -----------------------------------------------------------------------------
# Inline sources: a made sheet's data, kept in its pipeline
# -----------------------------------------------------------------------------


def inline_source(frame: pl.DataFrame) -> dict[str, Any] | None:
    """A pipeline source holding `frame` as CSV text, for a sheet made in Sweet (None
    if it's too big to keep there, or has columns of other types)."""
    if not frame.width or frame.height * frame.width > MAX_CELLS:
        return None
    if not all(_storable(t) for t in frame.dtypes):
        return None
    return {"data": frame.write_csv(), "format": "csv"}


def is_inline(source: dict[str, Any] | None) -> bool:
    """Whether a pipeline source holds its data (see `inline_source`)."""
    return bool(source) and "data" in source


def read_inline(source: dict[str, Any], schema: dict[str, str] | None) -> pl.DataFrame:
    """An inline source's data, read with the pipeline's `schema` (types inferred
    without one).

    Raises:
        StepError: If the data isn't CSV, or doesn't fit the schema.
    """
    if source.get("format", "csv") != "csv":
        raise StepError("A pipeline's inline data is CSV text (format: csv)")
    try:
        types = {c: parse_dtype(t) for c, t in schema.items()} if schema else None
        return pl.read_csv(io.StringIO(str(source["data"])), schema=types)
    except StepError:
        raise
    except Exception as e:
        raise StepError(f"Couldn't read the pipeline's inline data: {e}") from None


def inline_code(
    source: dict[str, Any], schema: dict[str, str] | None, var: str
) -> tuple[list[str], list[str]]:
    """(imports, statements) making an inline source's data as `var`, in Polars."""
    frame = read_inline(source, schema)
    types = schema or {c: str(t) for c, t in frame.schema.items()}
    imports = ["import datetime"] if any(t.is_temporal() for t in frame.dtypes) else []
    lines = [f"{var} = pl.DataFrame(", "    {"]
    for name, series in frame.to_dict().items():
        lines += _list_lines(_str_py(name), [_value_py(v) for v in series.to_list()], 8)
    entries = [f"{_str_py(c)}: pl.{t}" for c, t in types.items()]
    lines.append("    },")
    if len(one := f"    schema={{{', '.join(entries)}}},") <= 88:
        lines.append(one)
    else:
        lines += ["    schema={", *[f"        {e}," for e in entries], "    },"]
    return imports, [*lines, ")"]


def _str_py(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _value_py(value: Any) -> str:
    """A cell value as Python source (dates as `datetime.date(...)`)."""
    if isinstance(value, str):
        return _str_py(value)
    if isinstance(value, (dt.date, dt.time)):
        return repr(value)  # (A datetime.datetime is a date too)
    return _py(value)


def _list_lines(key: str, items: list[str], indent: int, width: int = 88) -> list[str]:
    """`key: [items],` as lines of source, wrapped to `width`."""
    pad = " " * indent
    one = f"{pad}{key}: [{', '.join(items)}],"
    if len(one) <= width:
        return [one]
    lines, line = [f"{pad}{key}: ["], ""
    for item in items:
        if line and len(pad) + 4 + len(line) + len(item) + 1 > width:
            lines.append(f"{pad}    {line.rstrip()}")
            line = ""
        line += f"{item}, "
    if line:
        lines.append(f"{pad}    {line.rstrip()}")
    return [*lines, f"{pad}],"]


def inline_sql(source: dict[str, Any], schema: dict[str, str] | None) -> str:
    """A DuckDB query for an inline source's data: its values, cast to the schema's types."""
    frame = read_inline(source, schema)
    sql_types = {c: _SQL_TYPES[dtype_name(t)] for c, t in frame.schema.items()}
    if not frame.height:
        nulls = ", ".join(f"CAST(NULL AS {t}) AS {q(c)}" for c, t in sql_types.items())
        return f"SELECT {nulls} WHERE false"
    casts = ", ".join(f"CAST({q(c)} AS {t}) AS {q(c)}" for c, t in sql_types.items())
    text = frame.select(pl.all().cast(pl.String))
    values = ",\n    ".join(
        "(" + ", ".join(sql_literal(v) for v in row) + ")" for row in text.iter_rows()
    )
    names = ", ".join(q(c) for c in frame.columns)
    return f"SELECT {casts} FROM (VALUES\n    {values}\n  ) AS t({names})"
