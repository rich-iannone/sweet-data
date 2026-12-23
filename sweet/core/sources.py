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
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import polars as pl

from .databases import Database, connect, database_format
from .databases import is_format as is_database_format
from .io import READERS, date_options, dates_code, format_for_path, shared_dates

REMOTE_SCHEMES = (
    "s3", "s3a", "gs", "gcs", "az", "abfs", "abfss", "azure", "hf", "http", "https",
)  # fmt: skip
GLOB_CHARS = frozenset("*?[")

#: Local files smaller than this are read into memory instead of scanned lazily.
EAGER_THRESHOLD_BYTES = 64 * 1024 * 1024

#: Compressed columnar formats (DuckDB's too) expand a lot in memory, and SQLite is read
#: row by row through Python, so they get lower cutoffs.
COMPRESSED_FORMATS = {"parquet": 8, "ipc": 4, "duckdb": 8, "sqlite": 4}  # format -> divisor


class ManyTables(ValueError):
    """A database (or another file of tables) has several, and none was picked: what to do
    ends the message (the command line's way, say, as `saying()` has it)."""

    def __init__(self, label: str, tables: list[str], hint: str = "pick one"):
        self.label, self.tables = label, list(tables)
        super().__init__(self.saying(hint))

    def saying(self, hint: str) -> str:
        listed = ", ".join(self.tables[:12]) + (", …" if len(self.tables) > 12 else "")
        return f"{self.label} has {len(self.tables)} tables ({listed}): {hint}"


class ColumnsDiffer(ValueError):
    """The files of a glob or folder, read as one table, don't have the same columns: `why`
    says which file, and how; `target` is the glob or folder."""

    def __init__(self, why: str, target: str = ""):
        self.why, self.target = why, target
        super().__init__(
            self.saying(
                "--union-by-name reads them by the columns' names, with nulls where a file "
                "hasn't one"
            )
        )

    def saying(self, hint: str) -> str:
        return f"{self.why}. (The files are read as one table, so they need the same columns: {hint})"  # fmt: skip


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
    union_by_name: bool = False,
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
            target,
            format=format,
            lazy=lazy,
            stdin=stdin,
            eager_threshold=eager_threshold,
            union_by_name=union_by_name,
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
    union_by_name: bool = False,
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
        union_by_name: For a local glob or directory, read files whose columns differ, matching
            them by name (see `union_by_name`). The source records it, for a pipeline's replay.

    Raises:
        FileNotFoundError: If a local target doesn't exist.
        ValueError: If the format can't be determined or isn't supported, or a
            database has several tables and none was picked, or the files of a glob have
            different columns (without `union_by_name`).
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
        if union_by_name and GLOB_CHARS & set(urlparse(target).path):
            raise ValueError(f"Union by name reads local files (a glob or a folder), not {target}")
        return _open_remote(target, format, lazy)
    scheme = urlparse(target).scheme.lower()
    if scheme and "://" in target:  # (As a path, its "//" would fold into "/")
        from .stream import is_stream_target

        if is_stream_target(target):
            raise ValueError(
                f"{target} is a live feed, not a table to read: follow it in the viewer, "
                f"with sweet {target}"
            )
        raise ValueError(
            f"Sweet can't read {scheme}:// URLs (it reads s3://, gs://, az://, hf://, and "
            "https:// ones)"
        )

    path = Path(target).expanduser()
    if path.is_dir():
        return _open_directory(path, format, union_by_name)
    if GLOB_CHARS & set(target):
        fmt = format or format_for_path(target)
        name = path.parent.name if path.parent.name else "data"
        source = {"path": target, "format": fmt}
        if union_by_name:
            source["union_by_name"] = True
        return OpenedSource(_scan(target, fmt, union_by_name), name, source)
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
            if db.default_table() is None:
                raise ManyTables(db.label, tables)
            tables = [db.default_table()]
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
        sheet = db.sheet_name(name) if name is not None else "query"
        opened.append(OpenedSource(frame, sheet, source, database=db))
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


def _scan(target: str, fmt: str, by_name: bool = False) -> pl.LazyFrame:
    reader = READERS.get(fmt)
    if reader.scan is None:
        raise ValueError(f"Format '{fmt}' can't be scanned lazily; open a single file instead")
    files = sorted(glob.glob(str(Path(target).expanduser()), recursive=True))
    if not files:
        raise FileNotFoundError(f"No files match {target}")
    if by_name:
        return union_by_name(files, fmt)
    same_columns(files, fmt, target)
    return reader.scan(target)


def union_by_name(files: list[str], fmt: str, **options: Any) -> pl.LazyFrame:
    """`files` read as one table, their columns matched by name: a file without a column
    has nulls in it, and a column whose type differs from file to file has a type that holds
    each (an integer and a float are a float). The columns are in the order they first come.

    (DuckDB's `union_by_name`, which a pipeline's SQL reads them with; `options` go to each
    file's scan. CSVs' dates are those they agree on, as in `union_code`'s.)
    """
    reader = READERS.get(fmt)
    if fmt == "csv":
        dates = shared_dates(files)
        overrides = {name: getattr(pl, t) for name, t in dates.items()}
        options = {**options, "schema_overrides": overrides}
    return pl.concat([reader.scan(f, **options) for f in files], how="diagonal_relaxed")


# (Stands for each file's path in a reader's code: see `union_code`)
_EACH = "\0sweet-each-file\0"


def union_code(pattern: str, fmt: str) -> str:
    """Polars code reading the files `pattern` matches as `union_by_name` does (it needs
    `import glob`)."""
    read = READERS.get(fmt).code(_EACH)
    for quoted in (json.dumps(_EACH), repr(_EACH)):
        read = read.replace(quoted, "path")
    if fmt == "csv":  # (A placeholder's dates aren't looked for: these are the files')
        matched = sorted(glob.glob(str(Path(pattern).expanduser()), recursive=True))
        read = read[:-1] + dates_code(shared_dates(matched)) + ")"
    files = f"sorted(glob.glob({json.dumps(pattern)}, recursive=True))"
    return f'pl.concat([{read} for path in {files}], how="diagonal_relaxed")'


# (Formats whose files are matched by column name, not position, when they're read as one)
BY_NAME = {"parquet", "ipc"}


def same_columns(files: list[str], fmt: str, target: str = "") -> None:
    """Check that `files` (read as one table: those of `target`, a glob or folder) have the
    same columns, as the first has.

    Polars says only `schema lengths differ`, or `did not find column b`. This says which
    file, and how.

    Raises:
        ColumnsDiffer: Naming the first file that differs.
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
        raise ColumnsDiffer(why, target)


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


def _open_directory(path: Path, format: str | None, by_name: bool = False) -> OpenedSource:
    """Scan every file of the directory's dominant (scannable) format (matching their columns
    by name, with `by_name`)."""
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
    files = sorted(glob.glob(pattern, recursive=True))
    opts = {"hive_partitioning": True} if fmt == "parquet" else {}
    source = {"path": pattern, "format": fmt}
    if by_name:
        return OpenedSource(
            union_by_name(files, fmt, **opts), path.name, {**source, "union_by_name": True}
        )
    same_columns(files, fmt, str(path))
    lf = READERS.get(fmt).scan(pattern, **opts)
    return OpenedSource(lf, path.name, source)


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
        df = pl.read_csv(buffer, **date_options(buffer, {"separator": separator}))
    else:
        df = READERS.get(fmt).read(buffer)
    return OpenedSource(df, "stdin", {"uri": "stdin", "format": fmt})
