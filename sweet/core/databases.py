"""Databases: DuckDB and SQLite files, and database servers, read as frames.

A database opens as one frame per table and view, or one for a query. Like files, small
databases are read into memory and large ones (and servers) are scanned lazily: each
scan runs on its own connection (so the viewer's background threads can read at once),
reads only the columns asked for, and stops at the rows asked for.

DuckDB files and servers (``postgres://`` and ``mysql://``, through DuckDB's extensions)
are read with DuckDB. SQLite files are read with Python's `sqlite3`, so they open offline
(DuckDB's SQLite extension is a download). SQLite lets a column hold any type, so a
column's type comes from its declared type and its values: whole numbers are Int64, any
fractions make it Float64, DATE and DATETIME text that parses becomes Date and Datetime,
and a column of mixed types is text.

Databases are only ever read: files open read-only, servers attach read-only, and a
query must be a single SELECT.

Examples of targets::

    shop.duckdb
    app.sqlite
    data.db                                  # DuckDB or SQLite (the file says which)
    sqlite:///relative/app.db                # three slashes: relative; four: absolute
    postgres://user:password@host:5432/analytics
    mysql://user:password@host:3306/shop

A mock clinical study (``trialforge://parallel_continuous?seed=1``) opens as a database
of its datasets, too; see `sweet.core.studies`. So do the tables a plugin reads from a file
or a URL (a graph's nodes and edges, a Hugging Face dataset's splits); see
`sweet.core.table_sets`.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import polars as pl
from polars.io.plugins import register_io_source

from .steps import q

#: Database files by extension (None: the file's first bytes say which kind it is)
EXTENSIONS = {
    ".duckdb": "duckdb", ".ddb": "duckdb", ".sqlite": "sqlite", ".sqlite3": "sqlite", ".db": None,
}  # fmt: skip
#: Connection-string schemes, and the kind of database each is
SCHEMES = {
    "duckdb": "duckdb", "sqlite": "sqlite", "sqlite3": "sqlite",
    "postgres": "postgres", "postgresql": "postgres", "mysql": "mysql",
    "trialforge": "trialforge",
}  # fmt: skip
#: Every kind of database (a source's "format")
FORMATS = frozenset(SCHEMES.values())
#: Databases on a server, reached through a connection string
SERVERS = frozenset({"postgres", "mysql"})

#: Rows of a SQLite table that settle its columns' types, when it's scanned lazily
SAMPLE_ROWS = 10_000
#: Rows in a SQLite scan's first batch (small, so the first screenful comes quickly),
#: doubling up to the last
SQLITE_BATCHES = (2_048, 65_536)

SELECT_ONLY = "Only a single SELECT query can open as a sheet"

_SQLITE_MAGIC = b"SQLite format 3\x00"
#: A query that starts (after any comments) as a SELECT does
_SELECT = re.compile(
    r"\s*(?:(?:--[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*(?:select|with|values)\b", re.I | re.S
)
#: The semicolon ending a query, and any comments after it
_END = re.compile(r";(?:\s*(?:--[^\n]*|/\*.*?\*/))*\s*$", re.S)

# DuckDB sums whole numbers as HUGEINT, which reaches Polars as a decimal with no places
WHOLE = {pl.Decimal(38, 0): pl.Int128}
_WHOLE = "{pl.Decimal(38, 0): pl.Int128}"  # (The same, as code)


def database_format(target: str) -> str | None:
    """The kind of database `target` is ("duckdb", "sqlite", "postgres", or "mysql"), or
    the format of the tables a plugin reads it as (see `sweet.core.table_sets`).

    A connection string's scheme says which; for a file, its first bytes do (so a `.db`
    file can be either kind), or else its extension. None if `target` isn't a database.
    """
    from .table_sets import format_of

    if "://" in target:
        return SCHEMES.get(target.split("://", 1)[0].lower()) or format_of(target)
    path = Path(target).expanduser()
    suffix = path.suffix.lower()
    if suffix not in EXTENSIONS:
        return format_of(target)
    return _sniff(path) or EXTENSIONS[suffix] or "sqlite"


def is_format(fmt: str | None) -> bool:
    """Whether `fmt` (a source's "format") is a kind of database, or a plugin's tables'."""
    from .table_sets import is_format as tables_format

    return fmt in FORMATS or tables_format(fmt)


def _sniff(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            head = f.read(16)
    except OSError:
        return None
    if head.startswith(_SQLITE_MAGIC):
        return "sqlite"
    if head[8:12] == b"DUCK":
        return "duckdb"
    return None


def redact(text: str) -> str:
    """`text` (a connection string, or an error quoting one) without its passwords."""
    text = re.sub(r"(://[^:/@\s]+):\S*@", r"\1:***@", text)  # (Up to the last "@")
    return re.sub(r"(?i)\b(password=)[^&\s]+", r"\1***", text)


def connect(target: str, format: str | None = None) -> Database:
    """Open the database at `target` (a file or a connection string).

    Raises:
        FileNotFoundError: If a database file doesn't exist.
        ValueError: If `target` isn't a database, or it can't be opened.
    """
    format = format or database_format(target)
    if not is_format(format):
        raise ValueError(f"{redact(target)} isn't a database")
    if format == "sqlite":
        return SQLite(target, format)
    if format == "trialforge":
        from .studies import Study

        return Study(target, format)
    if format not in FORMATS:
        from .table_sets import TableSet

        return TableSet(target, format)
    return DuckDB(target, format)


class Database:
    """A database's tables and views, read as frames.

    Attributes:
        format: "duckdb", "sqlite", "postgres", or "mysql".
        target: The file, or the connection string (with any password).
        path: The file, for a DuckDB or SQLite database (None for a server).
    """

    def __init__(self, target: str, format: str) -> None:
        self.format = format
        self.target = target
        self.path: Path | None = None
        if format not in SERVERS:
            path = Path(_url_path(target) if "://" in target else target).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            self.path = path

    @property
    def name(self) -> str:
        """A name for the database: the file's stem, or the server's database."""
        if self.path is not None:
            return self.path.stem
        return Path(self.target.split("?", 1)[0]).name or self.format

    @property
    def label(self) -> str:
        """Where the database is, to show: the file, or the connection string (no password)."""
        return str(self.path) if self.path is not None else redact(self.target)

    def size(self) -> int | None:
        """The file's size in bytes (None for a server)."""
        return self.path.stat().st_size if self.path is not None else None

    def source(self, table: str | None = None, *, query: str | None = None) -> dict[str, Any]:
        """Provenance for a frame read from `table` or `query`, as recorded in pipelines."""
        where = {"path": str(self.path)} if self.path is not None else {"uri": self.label}
        what = {"query": query} if query is not None else {"table": table}
        return {**where, "format": self.format, **what}

    def tables(self) -> list[str]:
        """Names of the tables, then the views, each in name order.

        A table outside the default schema is named ``schema.table``.
        """
        raise NotImplementedError

    def views(self) -> set[str]:
        """Names of the views, as `tables` names them."""
        return set()

    def read(
        self, table: str | None = None, *, query: str | None = None, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        """Read `table`, or the rows of `query` (one SELECT, in the database's own SQL).

        Raises:
            ValueError: If there's no such table, the query isn't a SELECT, or it fails.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Let go of the database (it reconnects if read again)."""

    def default_table(self) -> str | None:
        """The table it's read as when one is wanted and none is named (None: if it has
        several, one has to be)."""
        return None

    def sheet_name(self, table: str) -> str:
        """What a sheet of `table` is named."""
        return table

    def _no_table(self, table: str | None) -> ValueError:
        tables = self.tables()
        listed = ", ".join(tables[:12]) + (", …" if len(tables) > 12 else "")
        return ValueError(f"{self.label} has no table {table!r} (it has: {listed or 'none'})")


def _url_path(target: str) -> str:
    """The file in a duckdb:// or sqlite:// URL: ``sqlite:///a.db`` is a.db, here."""
    rest = target.split("://", 1)[1].split("?", 1)[0]
    return rest[1:] if rest.startswith("/") else rest


def _statement(query: str) -> str:
    """`query` without its ending semicolon (and the comments after it)."""
    return _END.sub("", query.strip()).strip()


def _sorted(entries: list[tuple[str, bool, bool]]) -> list[str]:
    """Names of (name, is a view, outside the default schema), tables first, by name."""
    return [name for name, *_ in sorted(entries, key=lambda e: (e[1], e[2], e[0].casefold()))]


def _scan_source(
    schema: pl.Schema, batches: Callable[[list[str], int | None], Iterator[pl.DataFrame]]
) -> pl.LazyFrame:
    """A lazy frame reading `batches(columns, limit)`, with filters applied as they arrive."""

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        for batch in batches(with_columns or list(schema), n_rows):
            yield batch.filter(predicate) if predicate is not None else batch

    return register_io_source(source, schema=schema, is_pure=True)


# -- DuckDB (files and servers) --------------------------------------------------------


class DuckDB(Database):
    """A DuckDB file, or a Postgres or MySQL server attached to DuckDB read-only."""

    def __init__(self, target: str, format: str) -> None:
        super().__init__(target, format)
        self._con: Any = None
        self._lock = threading.Lock()
        self._refs: dict[str, str] | None = None  # table name -> its SQL reference
        self._views: set[str] = set()
        self._cursor().close()  # Connect now, so a bad file or server fails here

    def _root(self) -> Any:
        with self._lock:
            if self._con is None:
                self._con = self._connect()
            return self._con

    def _connect(self) -> Any:
        import duckdb

        try:
            if self.path is not None:
                return duckdb.connect(str(self.path), read_only=True)
            con = duckdb.connect()
            con.execute(f"INSTALL {self.format}")
            con.execute(f"LOAD {self.format}")
            uri = self.target.replace("postgresql://", "postgres://", 1)
            uri = "'" + uri.replace("'", "''") + "'"
            con.execute(f"ATTACH {uri} AS remote (TYPE {self.format}, READ_ONLY)")
            return con
        except duckdb.Error as e:
            raise ValueError(f"Couldn't open {self.label}: {redact(str(e))}") from None

    def _cursor(self) -> Any:
        """A connection of its own, to run one statement on (any thread)."""
        cursor = self._root().cursor()
        if self.path is None:
            cursor.execute("USE remote")
        return cursor

    def close(self) -> None:
        with self._lock:
            if self._con is not None:
                self._con.close()
                self._con = None

    def _tables(self) -> dict[str, str]:
        if self._refs is None:
            cursor = self._cursor()
            try:
                rows = cursor.execute(
                    "SELECT table_schema, table_name, table_type = 'VIEW', current_schema() "
                    "FROM information_schema.tables WHERE table_catalog = current_database() "
                    "AND table_schema NOT IN ('information_schema', 'pg_catalog')"
                ).fetchall()
            finally:
                cursor.close()
            entries = {}
            for schema, table, view, default in rows:
                name = table if schema == default else f"{schema}.{table}"
                entries[name] = (f"{q(schema)}.{q(table)}", view, schema != default)
            order = _sorted([(name, view, other) for name, (_, view, other) in entries.items()])
            self._views = {name for name, (_, view, _) in entries.items() if view}
            self._refs = {name: entries[name][0] for name in order}
        return self._refs

    def tables(self) -> list[str]:
        return list(self._tables())

    def views(self) -> set[str]:
        self._tables()
        return self._views

    def read(
        self, table: str | None = None, *, query: str | None = None, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        import duckdb

        if query is not None:
            # (On its own lines, so a comment at the end of the query can't swallow the ")")
            sql = f"SELECT * FROM (\n{self._select(query)}\n)"
        elif table in self._tables():
            sql = f"SELECT * FROM {self._tables()[table]}"
        else:
            raise self._no_table(table)
        cursor = self._cursor()
        try:
            relation = cursor.sql(sql)
            if not lazy:
                return pl.from_arrow(relation.to_arrow_table()).cast(WHOLE)
            schema = pl.from_arrow(relation.limit(0).to_arrow_table()).cast(WHOLE).schema
        except duckdb.Error as e:
            raise ValueError(redact(str(e))) from None
        finally:
            cursor.close()
        return _scan_source(schema, lambda columns, limit: self._batches(sql, columns, limit))

    def _select(self, query: str) -> str:
        import duckdb

        cursor = self._cursor()
        try:
            statements = cursor.extract_statements(query)
        except duckdb.Error as e:
            raise ValueError(redact(str(e))) from None
        finally:
            cursor.close()
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError(SELECT_ONLY)
        return _statement(statements[0].query)

    def _batches(self, sql: str, columns: list[str], limit: int | None) -> Iterator[pl.DataFrame]:
        cursor = self._cursor()
        try:
            text = f"SELECT {', '.join(map(q, columns))} FROM ({sql})"
            if limit is not None:
                text += f" LIMIT {limit}"
            reader = cursor.sql(text).to_arrow_reader(100_000)
            try:
                for batch in reader:
                    yield pl.from_arrow(batch).cast(WHOLE)
            finally:
                reader.close()
        finally:
            cursor.close()


# -- SQLite ----------------------------------------------------------------------------


class SQLite(Database):
    """A SQLite file, read with Python's `sqlite3`."""

    def __init__(self, target: str, format: str = "sqlite") -> None:
        super().__init__(target, format)
        try:
            with closing(self._connect()) as con:
                con.execute("SELECT 1 FROM sqlite_master LIMIT 1")
        except sqlite3.DatabaseError as e:
            raise ValueError(f"{self.path.name} isn't a SQLite or DuckDB database ({e})") from None
        self._names: list[str] | None = None
        self._views: set[str] = set()

    def _connect(self, *, guard: bool = False) -> sqlite3.Connection:
        """A read-only connection; with `guard`, one that can only run SELECTs."""
        uri = self.path.resolve().as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        if guard:
            con.set_authorizer(_select_only)
        return con

    def tables(self) -> list[str]:
        if self._names is None:
            self._names = self._list()
        return self._names

    def views(self) -> set[str]:
        self.tables()
        return self._views

    def _list(self) -> list[str]:
        with closing(self._connect()) as con:
            try:
                rows = [
                    (name, kind)
                    for schema, name, kind, *_ in con.execute("PRAGMA table_list").fetchall()
                    if schema == "main" and kind in ("table", "view", "virtual")
                ]
            except sqlite3.DatabaseError:  # (Before SQLite 3.37)
                rows = con.execute(
                    "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view')"
                ).fetchall()
        rows = [(n, k) for n, k in rows if not n.startswith("sqlite_")]
        self._views = {n for n, k in rows if k == "view"}
        return _sorted([(n, k == "view", False) for n, k in rows])

    def read(
        self, table: str | None = None, *, query: str | None = None, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        declared: dict[str, str] = {}
        if query is not None:
            if not _SELECT.match(query):
                raise ValueError(SELECT_ONLY)
            sql = f"SELECT * FROM (\n{_statement(query)}\n)"
        elif table in self.tables():
            sql = f"SELECT * FROM {q(table)}"
            with closing(self._connect()) as con:
                info = con.execute(f"PRAGMA table_info({q(table)})").fetchall()
            declared = {row[1]: row[2] or "" for row in info}
        else:
            raise self._no_table(table)
        with closing(self._connect(guard=True)) as con:
            try:
                cursor = con.execute(sql + (f" LIMIT {SAMPLE_ROWS}" if lazy else ""))
                columns = [d[0] for d in cursor.description or []]
                rows = cursor.fetchall()
            except sqlite3.DatabaseError as e:
                if "not authorized" in str(e):
                    raise ValueError(SELECT_ONLY) from None
                raise ValueError(str(e)) from None
        if not columns:
            raise ValueError("Only a query that returns rows can open as a sheet")
        values = list(zip(*rows)) if rows else [()] * len(columns)
        schema = pl.Schema(
            {c: _sqlite_dtype(declared.get(c, ""), v) for c, v in zip(columns, values)}
        )
        if not lazy:
            return _sqlite_frame(schema, rows)
        return _scan_source(schema, lambda cols, limit: self._batches(sql, schema, cols, limit))

    def _batches(
        self, sql: str, schema: pl.Schema, columns: list[str], limit: int | None
    ) -> Iterator[pl.DataFrame]:
        text = f"SELECT {', '.join(map(q, columns))} FROM ({sql})"
        if limit is not None:
            text += f" LIMIT {limit}"
        wanted = pl.Schema({c: schema[c] for c in columns})
        size, most = SQLITE_BATCHES
        with closing(self._connect(guard=True)) as con:
            cursor = con.execute(text)
            while rows := cursor.fetchmany(size):
                yield _sqlite_frame(wanted, rows)
                size = min(size * 2, most)


def _select_only(action: int, *args: Any) -> int:
    """A SQLite authorizer allowing only reads."""
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    if action in allowed or action == getattr(sqlite3, "SQLITE_RECURSIVE", -1):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _sqlite_dtype(declared: str, values: tuple) -> pl.DataType:
    """A Polars type for a SQLite column, from its declared type and some of its values."""
    declared = declared.upper()
    kinds = {type(v) for v in values if v is not None}
    if not kinds:
        return _affinity(declared)
    if kinds == {int}:
        if "BOOL" in declared and all(v in (0, 1) for v in values if v is not None):
            return pl.Boolean()
        return pl.Int64()
    if kinds <= {int, float}:
        return pl.Float64()
    if kinds == {bytes}:
        return pl.Binary()
    if kinds == {str} and ("DATE" in declared or "TIME" in declared):
        text = pl.Series(values, dtype=pl.String)
        kinds_to_try = [pl.Date(), pl.Datetime()] if "TIME" not in declared else [pl.Datetime()]
        for dtype in kinds_to_try:
            try:
                return _parse(text, dtype).dtype
            except pl.exceptions.PolarsError:
                continue
    return pl.String()


def _affinity(declared: str) -> pl.DataType:
    """A type for a column with no values (yet), from its declared type (as SQLite would)."""
    if "BOOL" in declared:
        return pl.Boolean()
    if "INT" in declared:
        return pl.Int64()
    if any(k in declared for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return pl.Float64()
    if "BLOB" in declared:
        return pl.Binary()
    return pl.String()


def _parse(text: pl.Series, dtype: pl.DataType) -> pl.Series:
    if isinstance(dtype, pl.Date):
        return text.str.to_date(strict=True)
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return text.str.to_datetime(strict=True).dt.convert_time_zone(dtype.time_zone)
    return text.str.to_datetime(strict=True)


def _sqlite_frame(schema: pl.Schema, rows: list[tuple]) -> pl.DataFrame:
    """Rows from SQLite as a frame of `schema`'s types."""
    columns = list(zip(*rows)) if rows else [()] * len(schema)
    return pl.DataFrame(
        [
            _sqlite_series(name, list(values), dtype)
            for (name, dtype), values in zip(schema.items(), columns)
        ]
    )


def _sqlite_series(name: str, values: list, dtype: pl.DataType) -> pl.Series:
    try:
        if dtype == pl.String:
            values = [v if v is None or isinstance(v, str) else _text(v) for v in values]
        elif dtype == pl.Boolean:
            if any(v not in (0, 1) for v in values if v is not None):
                raise TypeError("not 0 or 1")
            values = [None if v is None else bool(v) for v in values]
        elif isinstance(dtype, (pl.Date, pl.Datetime)):
            parsed = _parse(pl.Series(name, values, pl.String, strict=True), dtype)
            return parsed.cast(dtype, strict=True)
        return pl.Series(name, values, dtype, strict=True)
    except (TypeError, pl.exceptions.PolarsError):
        raise ValueError(
            f"Column {name!r} has values that aren't {dtype} past the first {SAMPLE_ROWS:,} "
            "rows; open it with --eager to read it whole"
        ) from None


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


# -- pipelines -------------------------------------------------------------------------


def is_database_source(source: dict[str, Any] | None) -> bool:
    return bool(source) and is_format(source.get("format"))


def read_source(source: dict[str, Any], *, lazy: bool = False) -> pl.DataFrame | pl.LazyFrame:
    """Read a recorded database source (a pipeline's input) again."""
    target = source.get("path") or source.get("uri")
    if target is None:
        raise ValueError("The source has no database path or connection string")
    if "***" in target:
        raise ValueError(
            f"The source {target} has its password removed; give the connection string instead"
        )
    db = connect(target, source["format"])
    try:
        return db.read(source.get("table"), query=source.get("query"), lazy=lazy)
    finally:
        if not lazy:
            db.close()


def load_code(source: dict[str, Any], var: str = "df") -> tuple[list[str], list[str]]:
    """Python (imports, statements) that read a database source into `var` as Polars."""
    fmt = source["format"]
    if fmt == "trialforge":
        from .studies import load_code as study_code

        return study_code(source, var)
    if fmt not in FORMATS:
        from .table_sets import load_code as tables_code

        return tables_code(source, var)
    sql = source.get("query") or f"SELECT * FROM {_ref(source)}"
    if fmt == "sqlite":
        path = source["path"]
        return ["import sqlite3"], [
            f"{var} = pl.read_database(",
            f"    {sql!r}, sqlite3.connect({path!r}), infer_schema_length=None",
            ")",
        ]
    if fmt == "duckdb":
        connect_to = f"duckdb.connect({source['path']!r}, read_only=True)"
        return ["import duckdb"], [f"{var} = {connect_to}.sql({sql!r}).pl().cast({_WHOLE})"]
    uri = source["uri"]
    attach = f"ATTACH '{uri}' AS remote (TYPE {fmt}, READ_ONLY)"
    lines = ["con = duckdb.connect()"]
    if "***" in uri:
        lines.insert(0, "# Put the password back into the connection string")
    lines += [f"con.execute({attach!r})", 'con.execute("USE remote")']
    return ["import duckdb"], [*lines, f"{var} = con.sql({sql!r}).pl().cast({_WHOLE})"]


def sql_ref(source: dict[str, Any]) -> str | None:
    """A DuckDB SQL relation for a database source, or None if DuckDB can't name it.

    A DuckDB or server table is named as it is in its database (run the SQL there), as is a
    study's dataset; a SQLite table is read with DuckDB's `sqlite_scan`. (DuckDB can't name
    a plugin's tables.)
    """
    fmt = source["format"]
    if fmt not in FORMATS:
        return None
    if source.get("query") is not None:
        return f"(\n{source['query']}\n)" if fmt != "sqlite" else None
    if fmt == "sqlite":
        path, table = (str(source[k]).replace("'", "''") for k in ("path", "table"))
        return f"sqlite_scan('{path}', '{table}')"
    return _ref(source)


def _ref(source: dict[str, Any]) -> str:
    table = source["table"]
    if "." in table and source["format"] != "sqlite":
        schema, name = table.split(".", 1)
        return f"{q(schema)}.{q(name)}"
    return q(table)
