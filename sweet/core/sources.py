"""Open data from anywhere: files, globs, directories, remote URLs, and stdin.

`open_source()` resolves a target string to a lazy scan where the format
supports it, so large and remote data can be explored without reading it all.
Small local files are read eagerly, since that's faster for everything after.

Examples of targets::

    data.parquet
    'logs/2026-*.csv'
    exports/                       # a directory (e.g. hive-partitioned Parquet)
    s3://bucket/events/*.parquet
    hf://datasets/org/name         # all Parquet files in a Hugging Face dataset
    https://example.com/data.csv
    -                              # stdin

A database (a DuckDB or SQLite file, or a ``postgres://`` or ``mysql://`` server) opens
as one frame per table and view with `open_sources()`; see `sweet.core.databases`. So does
a mock clinical study (``trialforge://parallel_continuous``), one frame per dataset, and a
file or URL a plugin reads as several tables (see `sweet.core.table_sets`).
"""

from __future__ import annotations

import glob
import io as _io
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import polars as pl

from .databases import Database, connect, database_format
from .databases import is_format as is_database_format
from .io import READERS, format_for_path

REMOTE_SCHEMES = (
    "s3", "s3a", "gs", "gcs", "az", "abfs", "abfss", "azure", "hf", "http", "https",
)  # fmt: skip
GLOB_CHARS = frozenset("*?[")

#: Local files smaller than this are read into memory instead of scanned lazily.
EAGER_THRESHOLD_BYTES = 64 * 1024 * 1024

#: Compressed columnar formats (DuckDB's too) expand a lot in memory, and SQLite is read
#: row by row through Python, so they get lower cutoffs.
COMPRESSED_FORMATS = {"parquet": 8, "ipc": 4, "duckdb": 8, "sqlite": 4}  # format -> divisor


@dataclass
class OpenedSource:
    """The result of opening a target.

    Attributes:
        frame: A LazyFrame (lazy) or DataFrame (eager).
        name: A sheet name derived from the target.
        source: Provenance, recorded in pipelines (``{"path": ..., "format": ...}``, and
            for a database, its ``"table"`` or ``"query"``).
        database: The database the frame came from, if any (to run more queries in).
    """

    frame: pl.DataFrame | pl.LazyFrame
    name: str
    source: dict[str, Any]
    database: Database | None = None

    @property
    def lazy(self) -> bool:
        return isinstance(self.frame, pl.LazyFrame)


def is_remote(target: str) -> bool:
    scheme = urlparse(target).scheme.lower()
    return scheme in REMOTE_SCHEMES


def is_database(target: str) -> bool:
    """Whether `target` is a database file or connection string (or a mock study)."""
    if target == "-" or ("://" not in target and GLOB_CHARS & set(target)):
        return False  # (A connection string's "?" starts its parameters)
    return bool(database_format(target))


def open_sources(
    target: str,
    *,
    format: str | None = None,
    lazy: bool | None = None,
    stdin: BinaryIO | None = None,
    eager_threshold: int = EAGER_THRESHOLD_BYTES,
    table: str | None = None,
    query: str | None = None,
    on_skip: Callable[[str, Exception], None] | None = None,
) -> list[OpenedSource]:
    """Open `target` as frames: one, or one per table and view of a database.

    Takes `open_source()`'s arguments, and:

    Args:
        on_skip: Called with (table, error) for each of a database's tables that can't
            be read; the rest still open. Without it, such a table raises.

    Raises:
        ValueError: If a database has no tables (or none can be read).
    """
    fmt = _database_format(target, format)
    if fmt is None:
        opened = open_source(
            target, format=format, lazy=lazy, stdin=stdin, eager_threshold=eager_threshold
        )
        return [opened]
    return _open_database(
        target,
        fmt,
        lazy=lazy,
        eager_threshold=eager_threshold,
        table=table,
        query=query,
        on_skip=on_skip,
    )


def open_source(
    target: str,
    *,
    format: str | None = None,
    lazy: bool | None = None,
    stdin: BinaryIO | None = None,
    eager_threshold: int = EAGER_THRESHOLD_BYTES,
    table: str | None = None,
    query: str | None = None,
) -> OpenedSource:
    """Open `target` as a frame.

    Args:
        target: Path, glob, directory, remote URL, database, or "-" for stdin.
        format: Registered reader name (or kind of database), to override detection.
        lazy: Force lazy (True) or eager (False) loading. By default, remote,
            glob, and directory targets, database servers, and large local files are lazy.
        stdin: Stream to read for "-" (defaults to `sys.stdin.buffer`).
        eager_threshold: Size below which local files are read eagerly.
        table: For a database, the table or view to open (needed if it has several).
        query: For a database, a SELECT to run there (in its own SQL), opened instead.

    Raises:
        FileNotFoundError: If a local target doesn't exist.
        ValueError: If the format can't be determined or isn't supported, or a
            database has several tables and none was picked.
    """
    if target == "-":
        return _open_stdin(stdin or sys.stdin.buffer, format)
    fmt = _database_format(target, format)
    if fmt is not None:
        opened = _open_database(
            target,
            fmt,
            lazy=lazy,
            eager_threshold=eager_threshold,
            table=table,
            query=query,
            only=True,
        )
        return opened[0]
    if is_remote(target):
        return _open_remote(target, format, lazy)

    path = Path(target).expanduser()
    if path.is_dir():
        return _open_directory(path, format)
    if GLOB_CHARS & set(target):
        fmt = format or format_for_path(target)
        name = path.parent.name if path.parent.name else "data"
        return OpenedSource(_scan(target, fmt), name, {"path": target, "format": fmt})
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    fmt = format or _format_or_csv(path)
    reader = READERS.get(fmt)
    if lazy is None:
        threshold = eager_threshold // COMPRESSED_FORMATS.get(fmt, 1)
        lazy = path.stat().st_size >= threshold
    source = {"path": str(path), "format": fmt}
    if lazy and reader.scan is not None:
        return OpenedSource(reader.scan(str(path)), path.stem, source)
    return OpenedSource(reader.read(path), path.stem, source)


def _database_format(target: str, format: str | None) -> str | None:
    if format is not None:
        return format if is_database_format(format) else None
    return database_format(target) if is_database(target) else None


def _open_database(
    target: str,
    fmt: str,
    *,
    lazy: bool | None,
    eager_threshold: int,
    table: str | None,
    query: str | None,
    only: bool = False,
    on_skip: Callable[[str, Exception], None] | None = None,
) -> list[OpenedSource]:
    """Open a database's `table`, or `query`, or (unless `only`) every table and view."""
    db = connect(target, fmt)
    if lazy is None:
        size = db.size()
        lazy = size is None or size >= eager_threshold // COMPRESSED_FORMATS.get(fmt, 1)
    if query is not None or table is not None:
        tables = [table]
    else:
        tables = db.tables()
        if not tables:
            raise ValueError(f"{db.label} has no tables")
        if only and len(tables) > 1:
            listed = ", ".join(tables[:12]) + (", …" if len(tables) > 12 else "")
            raise ValueError(f"{db.label} has {len(tables)} tables ({listed}); pick one")
    opened = []
    for name in tables:
        try:
            frame = db.read(name, query=query, lazy=lazy)
        except Exception as e:
            if on_skip is None or len(tables) == 1:
                raise
            on_skip(name, e)
            continue
        source = db.source(name, query=query)
        opened.append(OpenedSource(frame, name or "query", source, database=db))
    if not opened:
        raise ValueError(f"None of the tables in {db.label} could be read")
    if not lazy:
        db.close()  # (Until it's queried again)
    return opened


def _format_or_csv(path: Path) -> str:
    try:
        return format_for_path(path)
    except ValueError:
        return "csv"  # e.g. .txt, .dat, or no extension


def _scan(target: str, fmt: str) -> pl.LazyFrame:
    reader = READERS.get(fmt)
    if reader.scan is None:
        raise ValueError(f"Format '{fmt}' can't be scanned lazily; open a single file instead")
    files = sorted(glob.glob(str(Path(target).expanduser()), recursive=True))
    if not files:
        raise FileNotFoundError(f"No files match {target}")
    same_columns(files, fmt)
    return reader.scan(target)


# (Formats whose files are matched by column name, not position, when they're read as one)
BY_NAME = {"parquet", "ipc"}


def same_columns(files: list[str], fmt: str) -> None:
    """Check that `files` (read as one table) have the same columns, as the first has.

    Polars says only `schema lengths differ`, or `did not find column b`. This says which
    file, and how.

    Raises:
        ValueError: Naming the first file that differs.
    """
    if len(files) < 2:
        return
    reader = READERS.get(fmt)
    first = reader.scan(files[0]).collect_schema().names()
    for path in files[1:]:
        names = reader.scan(path).collect_schema().names()
        if names == first or (fmt in BY_NAME and sorted(names) == sorted(first)):
            continue
        missing = [c for c in first if c not in names]
        extra = [c for c in names if c not in first]
        if missing or extra:
            how = [f"it has no {_some(missing)}"] if missing else []
            how += [f"it has {_some(extra)}, which {files[0]} hasn't"] if extra else []
            why = f"{path} doesn't have the columns {files[0]} has: {', and '.join(how)}"
        else:
            why = (
                f"{path} has the columns {files[0]} has in another order: {_some(names)}, "
                f"where {files[0]} has {_some(first)}"
            )
        raise ValueError(f"{why}. (The files are read as one table, so they need the same columns)")


def _some(names: list[str], most: int = 6) -> str:
    """`names`, in a list cut short after `most` of them."""
    if len(names) <= most:
        return ", ".join(names)
    return f"{', '.join(names[:most])}, and {len(names) - most} more"


def _open_remote(target: str, format: str | None, lazy: bool | None) -> OpenedSource:
    parsed = urlparse(target)
    path_part = parsed.path
    suffix = Path(path_part).suffix.lower()

    # A bare Hugging Face dataset (hf://datasets/org/name): scan all its Parquet files
    if parsed.scheme == "hf" and not suffix and not (GLOB_CHARS & set(target)):
        target = target.rstrip("/") + "/**/*.parquet"
        path_part = urlparse(target).path

    fmt = format or format_for_path(path_part)
    reader = READERS.get(fmt)
    name = Path(path_part.replace("*", "")).stem or Path(path_part).parent.name or "data"
    source = {"path": target, "format": fmt}
    if lazy is not False and reader.scan is not None:
        return OpenedSource(reader.scan(target), name, source)
    return OpenedSource(reader.read(target), name, source)


def _open_directory(path: Path, format: str | None) -> OpenedSource:
    """Scan every file of the directory's dominant (scannable) format."""
    counts: dict[str, int] = {}
    for name in READERS:
        reader = READERS.get(name)
        if reader.scan is None or (format and name != format):
            continue
        counts[name] = sum(1 for ext in reader.extensions for _ in path.rglob(f"*{ext}"))
    counts = {k: v for k, v in counts.items() if v}
    if not counts:
        raise ValueError(f"No readable data files found in {path}")
    fmt = max(counts, key=counts.get)
    ext = READERS.get(fmt).extensions[0]
    pattern = str(path / "**" / f"*{ext}")
    same_columns(sorted(glob.glob(pattern, recursive=True)), fmt)
    opts = {"hive_partitioning": True} if fmt == "parquet" else {}
    lf = READERS.get(fmt).scan(pattern, **opts)
    return OpenedSource(lf, path.name, {"path": pattern, "format": fmt})


def sniff_format(data: bytes) -> str:
    """Guess the format of raw bytes (stdin): json, ndjson, or csv."""
    head = data.lstrip()[:4096]
    if head.startswith(b"["):
        return "json"
    if head.startswith(b"{"):
        return "ndjson"
    return "csv"


def _open_stdin(stream: BinaryIO, format: str | None) -> OpenedSource:
    data = stream.read()
    if not data.strip():
        raise ValueError("No data on stdin")
    fmt = format or sniff_format(data)
    buffer = _io.BytesIO(data)
    if fmt == "csv":
        first_line = data.split(b"\n", 1)[0]
        separator = "\t" if first_line.count(b"\t") > first_line.count(b",") else ","
        df = pl.read_csv(buffer, separator=separator)
    else:
        df = READERS.get(fmt).read(buffer)
    return OpenedSource(df, "stdin", {"uri": "stdin", "format": fmt})
