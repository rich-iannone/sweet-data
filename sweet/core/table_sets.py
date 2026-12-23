"""Sets of tables a plugin reads: from one file (a graph's nodes and edges) or a URL (a
dataset's splits), opened as a database is.

A plugin's reader of tables (`@plugin.reader("graphml", extensions=".graphml", tables=True)`)
reads a file as several, and a plugin's source (`@plugin.source("kaggle")`, for
``kaggle://owner/dataset``) reads a URL as them. Either opens as a database does (see
`sweet.core.databases`): a sheet per table, Query database runs DuckDB SQL over all of them,
and a pipeline of a sheet reads its table again.

Examples of targets::

    lesmis.graphml                          # with a plugin's graphml reader of tables
    q4-orders.xlsx                          # a workbook's worksheets (built in)
    hf://datasets/org/name                  # a Hugging Face dataset's splits (built in)
    kaggle://owner/dataset                  # a Kaggle dataset's files (built in)
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl

from .databases import _WHOLE, SELECT_ONLY, WHOLE, Database, _statement, redact
from .io import READERS, format_for_path
from .registry import Registry

Frame = pl.DataFrame | pl.LazyFrame


@dataclass(frozen=True)
class Source:
    """A plugin's source of tables: the URLs with its scheme (``kaggle://owner/dataset``).

    Attributes:
        scheme: The URLs' scheme ("kaggle").
        open: A function of a URL returning its tables ({name: DataFrame or LazyFrame}).
        code: A function of a URL and a table's name returning a Polars expression that
            reads the table (for scripts).
        imports: What a script reading the tables imports, beyond Polars.
        match: A function of a URL saying whether the source opens it (by default, it
            opens all of the scheme's): a URL it doesn't goes on to be read as a file.
    """

    scheme: str
    open: Callable[[str], Mapping[str, Frame]]
    code: Callable[[str, str], str]
    imports: tuple[str, ...] = ()
    match: Callable[[str], bool] | None = None


SOURCES: Registry[Source] = Registry("source")


def format_of(target: str) -> str | None:
    """The format a plugin reads `target` as tables in: its source's scheme, or its reader
    of tables' name. None if no plugin does."""
    if "://" in target:
        scheme = target.split("://", 1)[0].lower()
        if scheme not in SOURCES:
            return None
        match = SOURCES.get(scheme).match
        return scheme if match is None or match(target) else None
    if not Path(target).suffix:
        return None
    try:
        fmt = format_for_path(target)
    except ValueError:
        return None
    return fmt if READERS.get(fmt).tables is not None else None


def is_format(fmt: str | None) -> bool:
    """Whether `fmt` (a source's "format") is a plugin's source or reader of tables."""
    if not fmt:
        return False
    return fmt in SOURCES or (fmt in READERS and READERS.get(fmt).tables is not None)


def _checked(tables: Any, fmt: str) -> dict[str, Frame]:
    """A source's or reader's tables, made sure of: {name: frame}."""
    what = f"The {fmt} {'source' if fmt in SOURCES else 'reader'}"
    if not isinstance(tables, Mapping):
        raise TypeError(f"{what} gave a {type(tables).__name__}, not a dict of Polars frames")
    out = {}
    for table, frame in tables.items():
        if not isinstance(frame, (pl.DataFrame, pl.LazyFrame)):
            raise TypeError(
                f"{what} gave its table {table!r} as a {type(frame).__name__}, "
                "not a Polars DataFrame or LazyFrame"
            )
        out[str(table)] = frame
    if not out:
        raise ValueError(f"{what} found no tables")
    return out


def _url_name(target: str) -> str:
    """A name for what a URL is: the last part of its path (or its host)."""
    parsed = urlparse(target)
    parts = [p for p in f"{parsed.netloc}/{parsed.path}".split("/") if p]
    return Path(parts[-1]).stem if parts else parsed.scheme


class TableSet(Database):
    """The tables a plugin reads from a file (with its reader of tables) or a URL (with its
    source), as a database's.

    Attributes:
        format: The reader's name, or the source's scheme.
        target: The file, or the URL.
        path: The file (None for a URL).
    """

    def __init__(self, target: str, format: str) -> None:
        self.format = format
        self.target = target
        self.path = None
        if format not in SOURCES:
            path = Path(target).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            self.path = path
        self._tables: dict[str, Frame] | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.path.stem if self.path is not None else _url_name(self.target)

    @property
    def label(self) -> str:
        return str(self.path) if self.path is not None else redact(self.target)

    def size(self) -> int | None:
        """The file's size in bytes; for a URL, the tables' (None if any is read lazily)."""
        if self.path is not None:
            return self.path.stat().st_size
        frames = self.datasets().values()
        if any(isinstance(f, pl.LazyFrame) for f in frames):
            return None
        return sum(f.estimated_size() for f in frames)

    def datasets(self) -> dict[str, Frame]:
        """The tables, read the first time they're asked for."""
        with self._lock:
            if self._tables is None:
                if self.path is not None:
                    tables = READERS.get(self.format).tables(self.path)
                else:
                    tables = SOURCES.get(self.format).open(self.target)
                self._tables = _checked(tables, self.format)
            return self._tables

    def tables(self) -> list[str]:
        return list(self.datasets())

    def default_table(self) -> str | None:
        """A workbook's first worksheet (as Polars reads a workbook, and as a pipeline saved
        before Sweet opened each worksheet did)."""
        return self.tables()[0] if self.format == "excel" else None

    def source(self, table: str | None = None, *, query: str | None = None) -> dict[str, Any]:
        source = super().source(table, query=query)
        if self.format == "excel" and query is None and len(self.tables()) == 1:
            # (A workbook of one worksheet is read as its first, so a pipeline reads next
            # month's workbook whatever its worksheet is named)
            del source["table"]
        return source

    def sheet_name(self, table: str) -> str:
        """A table's name, but a workbook of one worksheet's is the file's (a worksheet is
        most often Sheet1)."""
        if self.format == "excel" and len(self.tables()) == 1:
            return self.name
        return table

    def read(
        self, table: str | None = None, *, query: str | None = None, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        if query is not None:
            frame: Frame = self._query(query)
        else:
            tables = self.datasets()
            if table is None:
                table = next(iter(tables)) if len(tables) == 1 else self.default_table()
            if table not in tables:
                raise self._no_table(table)
            frame = tables[table]
            if isinstance(frame, pl.DataFrame):
                frame = frame.clone()  # (A sheet's edits don't reach the others)
        if lazy:
            return frame.lazy()
        return frame.collect() if isinstance(frame, pl.LazyFrame) else frame

    def _query(self, query: str) -> pl.DataFrame:
        import duckdb

        con = duckdb.connect()
        try:
            statements = con.extract_statements(query)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError(SELECT_ONLY)
            # (A lazy table is read only if the query reads it)
            for name, frame in self.datasets().items():
                con.register(name, frame)
            sql = f"SELECT * FROM (\n{_statement(statements[0].query)}\n)"
            return pl.from_arrow(con.sql(sql).to_arrow_table()).cast(WHOLE)
        except duckdb.Error as e:
            raise ValueError(str(e)) from None
        finally:
            con.close()


# -- pipelines -------------------------------------------------------------------------


def _reads(source: Mapping[str, Any], table: str) -> str:
    """A Polars expression reading a source's table, as the source or reader writes it."""
    if source.get("path") is not None:
        return READERS.get(source["format"]).code(source["path"], table)
    return SOURCES.get(source["format"]).code(source["uri"], table)


def _imports(source: Mapping[str, Any]) -> list[str]:
    fmt = source["format"]
    found = SOURCES.get(fmt) if fmt in SOURCES else READERS.get(fmt)
    return list(found.imports)


def load_code(source: Mapping[str, Any], var: str = "df") -> tuple[list[str], list[str]]:
    """Python (imports, statements) that read a table set's table (or query) into `var`."""
    query = source.get("query")
    if query is None:
        return _imports(source), [f"{var} = {_reads(source, source.get('table'))}"]
    lines = ["con = duckdb.connect()"]
    for name in _read_by(query):
        lines.append(f"con.register({name!r}, {_reads(source, name)})")
    lines.append(f"{var} = con.sql({query!r}).pl().cast({_WHOLE})")
    return ["import duckdb", *_imports(source)], lines


def _read_by(query: str) -> list[str]:
    """The tables a query reads, by name (not its CTEs), as DuckDB parses it."""
    import duckdb

    con = duckdb.connect()
    try:
        tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [query]).fetchone()[0])
    finally:
        con.close()
    names: list[str] = []
    ctes: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if node.get("type") == "BASE_TABLE" and not node.get("schema_name"):
                names.append(node["table_name"])
            if isinstance(node.get("cte_map"), dict):
                ctes.update(entry["key"].casefold() for entry in node["cte_map"].get("map", []))
            for value in node.values():
                walk(value)

    walk(tree)
    return list(dict.fromkeys(n for n in names if n.casefold() not in ctes))
