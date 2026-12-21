"""SQL over the sheets: one DuckDB query reading any of the open sheets, each a table named
after its sheet.

`Workspace.query` runs one. A query that reads only the sheet it's run on is a `sql` step
of that sheet; any other (a join of two sheets, say) makes a new sheet, whose pipeline's
source is the query and the pipelines of the sheets it read, so it replays::

    source:
      sql: select o.*, c.segment from orders o join customers c using (customer)
      sheets:
        orders:
          source:
            path: orders.csv
            format: csv
          steps:
            - do: filter amount > 0
        customers:
          source:
            path: customers.csv
            format: csv

Each sheet is made again (its source read, then its steps), then the query runs over them.
The source exports to SQL (each sheet a CTE of the query), and to Polars, Python, and
marimo, which make each sheet and register it in DuckDB.

`complete` completes a query as it's typed: the sheets after FROM and JOIN, their columns,
and SQL's keywords (see `sweet.ui.viewer.sql_editor`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from .create import is_inline
from .steps import SQL_KEYWORDS, NotExportable, StepError, frame_schema, q, sql_name

if TYPE_CHECKING:
    from .pipeline import Pipeline


def is_query(source: Mapping[str, Any] | None) -> bool:
    """Whether a pipeline's source is a query of other sheets."""
    return bool(source) and "sql" in source and "sheets" in source


def loads_itself(source: Mapping[str, Any] | None) -> bool:
    """Whether a pipeline makes its data itself (data it keeps, or a query of other sheets)
    rather than reading a file or a database it names."""
    return is_inline(source) or is_query(source)


def clean(sql: str) -> str:
    """`sql` without the space and semicolons around it."""
    return sql.strip().rstrip(";").rstrip()


# -- what a query reads ---------------------------------------------------------------


def tables_read(sql: str) -> list[str] | None:
    """The tables `sql` reads, in order (not its CTEs; a file it reads, as 'a.csv', is one
    by the file's name), or None if DuckDB can't parse it to say."""
    import duckdb

    conn = duckdb.connect()
    try:
        tree = json.loads(conn.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
        if not tree.get("error"):
            found: list[str] = []
            ctes: set[str] = set()
            _walk(tree, found, ctes)
            return _unique(t for t in found if t.lower() not in ctes)
        # (Only a SELECT serializes; the binder still knows the tables of the rest)
        names = conn.get_table_names(sql)
        return sorted(names, key=lambda t: _position(sql, t))
    except (duckdb.Error, json.JSONDecodeError, TypeError):
        return None
    finally:
        conn.close()


def _walk(node: Any, found: list[str], ctes: set[str]) -> None:
    if isinstance(node, dict):
        if node.get("type") == "BASE_TABLE" and node.get("schema_name", "") in ("", "main"):
            if node.get("catalog_name", "") in ("", "memory") and node.get("table_name"):
                found.append(node["table_name"])
        for entry in (node.get("cte_map") or {}).get("map") or []:
            ctes.add(str(entry.get("key", "")).lower())
        for value in node.values():
            _walk(value, found, ctes)
    elif isinstance(node, list):
        for value in node:
            _walk(value, found, ctes)


def _position(sql: str, name: str) -> int:
    found = re.search(rf"(?<![\w\"]){re.escape(name)}(?![\w\"])|{re.escape(q(name))}", sql, re.I)
    return found.start() if found else len(sql)


def _unique(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for name in names:
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def sheets_read(sql: str, sheets: Iterable[str]) -> list[str]:
    """The sheets (of `sheets`) that `sql` reads, in order. Names match as SQL's do,
    without regard to case. Where DuckDB can't parse the query, it's every sheet named in it.
    """
    by_name = {s.lower(): s for s in sheets}
    tables = tables_read(sql)
    if tables is None:
        words = re.finditer(r'"((?:[^"]|"")+)"|([A-Za-z_][A-Za-z0-9_]*)', sql)
        tables = [w.group(1).replace('""', '"') if w.group(1) else w.group(2) for w in words]
    return _unique(by_name[t.lower()] for t in tables if t.lower() in by_name)


# -- running one ----------------------------------------------------------------------


def run(
    sql: str,
    frames: Mapping[str, pl.DataFrame | pl.LazyFrame],
    *,
    sheets: Iterable[str] | None = None,
) -> pl.DataFrame:
    """Run `sql` in DuckDB over `frames`, each a table by its name. (Sweet's own columns,
    named `__sweet_...`, are left out.) `sheets` are all the sheets, for the message when
    the query reads one that isn't there.

    Raises:
        StepError: If the query fails, or its last statement makes no rows.
    """
    import duckdb

    conn = duckdb.connect()
    try:
        for name, frame in frames.items():
            internal = [c for c in frame_schema(frame).names() if c.startswith("__sweet_")]
            conn.register(name, frame.drop(internal) if internal else frame)
        return pl.from_arrow(rows_of(conn, clean(sql)).to_arrow_table())
    except duckdb.CatalogException as e:
        found = re.search(r"Table with name (\S+) does not exist", str(e))
        if found is None:
            raise StepError(_message(e)) from e
        names = list(sheets if sheets is not None else frames)
        listed = f" (the sheets are {', '.join(names)})" if names else ""
        raise StepError(f"There's no sheet {found.group(1)}{listed}") from e
    except duckdb.Error as e:
        raise StepError(_message(e)) from e
    finally:
        conn.close()


#: The statements that make rows (a PIVOT is several, made one)
_MAKES_ROWS = frozenset({"SELECT", "MULTI", "PRAGMA", "EXPLAIN", "CALL"})


def rows_of(conn: Any, sql: str) -> Any:
    """The relation `sql` makes on a DuckDB connection, running its statements in turn.

    Raises:
        StepError: If its last statement makes no rows (a CREATE TABLE, say, whose count
            of rows DuckDB returns).
    """
    statements = conn.extract_statements(sql)
    relation = conn.sql(sql) if statements and statements[-1].type.name in _MAKES_ROWS else None
    if relation is None:
        raise StepError("The query makes no rows: its last statement is to be a SELECT")
    return relation


def _message(error: Exception) -> str:
    """DuckDB's message, without its suggestions of system tables."""
    lines = [line for line in str(error).splitlines() if not line.startswith("Did you mean")]
    return "\n".join(lines).strip()


# -- the source of a query's sheet ----------------------------------------------------


def query_source(sql: str, pipelines: Mapping[str, Pipeline]) -> dict[str, Any]:
    """A query sheet's source: the query, and the pipeline of each sheet it read (without
    their names, tables, or plots)."""
    sheets = {}
    for name, pipeline in pipelines.items():
        d = replace(pipeline, name=None, table=[], plot=None).to_dict()
        d.pop("version", None)  # (The file's says it)
        sheets[name] = d
    return {"sql": clean(sql), "sheets": sheets}


def _pipelines(source: Mapping[str, Any]) -> dict[str, Pipeline]:
    from .pipeline import Pipeline

    sheets = source.get("sheets")
    if not isinstance(sheets, Mapping):
        raise StepError("A query's source names its sheets under sheets:")
    return {str(name): Pipeline.from_dict(d or {}) for name, d in sheets.items()}


def read(source: Mapping[str, Any], *, beside: str | Path | None = None) -> pl.DataFrame:
    """Run a query sheet's source: each of its sheets made again (from its source, which
    is looked for `beside` a file, as a lesson's is, if it's missing here), then the query.

    Raises:
        StepError: If a sheet can't be made again, or the query fails.
    """
    from .lesson import load_input

    frames = {}
    for name, pipeline in _pipelines(source).items():
        try:
            if not pipeline.source:
                raise StepError("it has no source to read")
            frames[name] = pipeline.run(load_input(pipeline, beside))
        except StepError as e:
            raise StepError(f"The sheet {name} couldn't be made again: {e}") from e
    return run(source["sql"], frames)


def keeps_data(source: Mapping[str, Any] | None) -> bool:
    """Whether a query's source keeps any data itself: a sheet made in Sweet it read."""
    if is_inline(source):
        return True
    if not is_query(source):
        return False
    sheets = source.get("sheets") or {}
    return any(keeps_data((d or {}).get("source")) for d in sheets.values())


def describe(source: Mapping[str, Any]) -> str:
    """What a query's source reads, as "SQL on orders, customers"."""
    sheets = list(source.get("sheets") or {})
    return f"SQL on {', '.join(sheets)}" if sheets else "SQL"


def with_tables(tables: list[tuple[str, str]], query: str) -> str:
    """`query` with `tables` ([(name, SQL)]) as CTEs before it: added to its own WITH, if
    it has one."""
    query = clean(query)
    if not tables:
        return query
    ctes = ", ".join(f"{q(name)} AS ({sql})" for name, sql in tables)
    lead = re.match(r"\s*(?:(?:--[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*", query, re.S).end()
    own = re.compile(r"with(\s+recursive)?\b", re.I).match(query, lead)
    if own is None:
        return f"WITH {ctes} {query}"
    recursive = " RECURSIVE" if own.group(1) else ""
    return f"{query[:lead]}WITH{recursive} {ctes}, {query[own.end() :].lstrip()}"


def to_sql(source: Mapping[str, Any]) -> str:
    """A query sheet's source as one DuckDB query: each sheet's pipeline a CTE of it.

    Raises:
        NotExportable: If a sheet's data can't be made in SQL.
    """
    tables = []
    for name, pipeline in _pipelines(source).items():
        if not pipeline.source:
            raise NotExportable(f"The sheet {name} has no source for the SQL to read")
        if not loads_itself(pipeline.source) and pipeline._sql_source_ref() == q("input"):
            fmt = pipeline.source.get("format")
            kind = f" ({fmt})" if fmt else ""
            raise NotExportable(f"The sheet {name} reads a file DuckDB doesn't{kind}")
        try:
            # (A sheet as it was read is its source's query alone)
            sql = pipeline.to_sql() if pipeline.active_steps else pipeline._source_sql()
        except NotExportable as e:
            raise NotExportable(f"The sheet {name}: {e}") from e
        tables.append((name, sql))
    return with_tables(tables, source["sql"])


def load_code(source: Mapping[str, Any], var: str) -> tuple[list[str], list[str]]:
    """(imports, statements) making a query sheet's data in Python: each of its sheets made
    (as `df`) and registered in DuckDB, then the query, into `var`.

    Raises:
        NotExportable: If a sheet has no source to read.
    """
    imports = ["import duckdb"]
    lines = ["con = duckdb.connect()"]
    for name, pipeline in _pipelines(source).items():
        if not pipeline.source:
            raise NotExportable(f"The sheet {name} has no source for the code to read")
        more, code = pipeline._data_code(sheet=name)
        imports += more
        lines += ["", f"# The sheet {name}", *code, f"con.register({json.dumps(name)}, df)"]
    lines += ["", "# The query", f"{var} = con.sql({json.dumps(clean(source['sql']))}).pl()"]
    return imports, lines


# -- completion -----------------------------------------------------------------------

#: The keywords and functions that complete, beside the sheets and their columns
KEYWORDS = tuple(
    k.strip()
    for k in """
    select, from, where, group by, order by, having, qualify, limit, offset, join, left join,
    right join, inner join, full join, cross join, asof join, positional join, on, using, as,
    and, or, not, in, is null, is not null, like, ilike, between, case, when, then, else, end,
    distinct, union, union all, except, intersect, with, asc, desc, nulls first, nulls last,
    over, partition by, filter, exists, exclude, replace, pivot, unpivot, true, false, null,
    cast, try_cast, count, sum, avg, min, max, median, mode, stddev, quantile_cont, abs, round,
    floor, ceil, coalesce, nullif, ifnull, greatest, least, lower, upper, length, trim, concat,
    substring, split_part, starts_with, contains, regexp_matches, regexp_replace,
    regexp_extract, strftime, strptime, date_trunc, date_part, date_diff, extract, now,
    current_date, any_value, arg_max, arg_min, first, last, string_agg, list, unnest,
    row_number, rank, dense_rank, lag, lead
    """.split(",")
)

_NAME = r'"(?:[^"]|"")+"|[A-Za-z_][A-Za-z0-9_]*'
_TOKEN = re.compile(rf'{_NAME}|"(?:[^"]|"")*$|\S')
#: The words that start a part of a query where a column (rather than a table) goes
_CLAUSES = frozenset(
    """select where on using by having qualify limit offset union intersect except when then
    else and or not case set values with over partition order group window in is like
    ilike between""".split()
)


@dataclass(frozen=True)
class Completion:
    """What completes the word before the cursor: the choices for the text from `start`
    (where the word starts) to `end` (the cursor), best first."""

    start: int
    end: int
    choices: list[str]


def complete(
    text: str, cursor: int, tables: Mapping[str, list[str]], *, sheet: str | None = None
) -> Completion:
    """Completions for the word before `cursor` in a query `text`, over `tables` ({sheet:
    its columns}). `sheet` is the sheet the query is run on, whose columns are the ones
    offered before the query names a table.

    After FROM or JOIN (or a comma between tables) they're the sheets; after a sheet's name
    or alias and a dot, its columns; and anywhere else the columns of the sheets the query
    names, then the sheets, then SQL's keywords and functions. They're the ones that start
    with what's typed, without regard to case (and a keyword is in the case it's typed in).
    A name that isn't a plain word is quoted. Nothing completes in a string or a comment,
    and nothing but a column or a sheet with nothing typed.
    """
    before = text[:cursor]
    state, opened = _state(before)
    none = Completion(cursor, cursor, [])
    if state in ("string", "comment"):
        return none
    if state == "name":
        start, typed, quoted = opened, before[opened + 1 :].replace('""', '"'), True
    else:
        word = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", before)
        start = word.start() if word else cursor
        typed, quoted = (word.group() if word else ""), False
    head = before[:start]
    names = {name.lower(): name for name in tables}
    aliases = _aliases(text, names)

    def done(choices: Iterable[str]) -> Completion:
        found = [c for c in _unique(choices) if _starts(c, typed)]
        return Completion(start, cursor, found)

    qualifier = re.search(rf"({_NAME})\.$", head)
    if qualifier:
        table = aliases.get(_unquote(qualifier.group(1)).lower())
        return done(sql_name(c) for c in tables.get(table, [])) if table else none
    tokens = _TOKEN.findall(head)
    last = tokens[-1].lower() if tokens else ""
    clause = next((t.lower() for t in reversed(tokens) if _is_clause(t)), "")
    keywords = [] if quoted or not typed else _keywords(typed)
    if clause in ("from", "join"):
        if last in ("from", "join", ","):
            return done(sql_name(name) for name in tables)
        return done(keywords)  # (After a table or its alias: WHERE, JOIN, ...)
    if not typed and not quoted and tokens and _is_name(tokens[-1]) and last not in _CLAUSES:
        return none  # (After a name: an expression has just ended)
    named = _named(text, names) or ([sheet] if sheet in tables else [])
    columns = [sql_name(c) for t in named for c in tables.get(t, [])]
    return done([*columns, *(sql_name(n) for n in tables), *keywords])


def _state(before: str) -> tuple[str, int]:
    """What the end of `before` is in: "code", a "string", a quoted "name" (and where its
    quote opened), or a "comment"."""
    state, opened, i = "code", 0, 0
    while i < len(before):
        c = before[i]
        if state == "code":
            if c == "'":
                state = "string"
            elif c == '"':
                state, opened = "name", i
            elif before.startswith("--", i):
                state = "line"
            elif before.startswith("/*", i):
                state, i = "block", i + 1
        elif state == "string" and c == "'":
            state = "code"
        elif state == "name" and c == '"':
            state = "code"
        elif state == "line" and c == "\n":
            state = "code"
        elif state == "block" and before.startswith("*/", i):
            state, i = "code", i + 1
        i += 1
    return ("comment" if state in ("line", "block") else state), opened


def _is_clause(token: str) -> bool:
    low = token.lower()
    return low in ("from", "join") or low in _CLAUSES or token in ("(", ")")


def _is_name(token: str) -> bool:
    return token.startswith('"') or token == ")" or bool(re.fullmatch(r"\w+", token))


def _unquote(name: str) -> str:
    return name[1:-1].replace('""', '"') if name.startswith('"') else name


def _starts(choice: str, typed: str) -> bool:
    return _unquote(choice).lower().startswith(typed.lower())


def _keywords(typed: str) -> list[str]:
    upper = typed.isupper()
    return [k.upper() if upper else k for k in KEYWORDS]


def _refs(text: str, names: Mapping[str, str]) -> list[tuple[str, str | None]]:
    """[(sheet, alias)] for each sheet after FROM or JOIN (or a comma after one)."""
    refs = []
    ref = re.compile(rf"\s*({_NAME})(?:\s+(?:as\s+)?({_NAME}))?", re.I)
    for found in re.finditer(r"\b(?:from|join)\b", text, re.I):
        at = found.end()
        while (m := ref.match(text, at)) is not None:
            name = _unquote(m.group(1))
            alias = m.group(2)
            if alias is not None and alias.lower() in SQL_KEYWORDS | {"left", "right"}:
                alias, end = None, m.start(2)
            else:
                end = m.end()
            if name.lower() in names:
                refs.append((names[name.lower()], _unquote(alias) if alias else None))
            comma = re.compile(r"\s*,").match(text, end)
            if comma is None:
                break
            at = comma.end()
    return refs


def _aliases(text: str, names: Mapping[str, str]) -> dict[str, str]:
    """{name or alias, in lower case: its sheet} for the sheets a query reads."""
    aliases = dict(names)
    for sheet, alias in _refs(text, names):
        if alias:
            aliases[alias.lower()] = sheet
    return aliases


def _named(text: str, names: Mapping[str, str]) -> list[str]:
    """The sheets a query names after FROM or JOIN, in order."""
    return _unique(sheet for sheet, _ in _refs(text, names))
