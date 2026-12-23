"""File readers and writers, registered by format name.

Each reader knows how to load a file *and* how to render the equivalent Polars
code, so pipelines can be exported as standalone scripts.
"""

from __future__ import annotations

import glob
import io as _io
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from .registry import Registry


@dataclass(frozen=True)
class Reader:
    """A file format that Sweet can load."""

    name: str
    extensions: tuple[str, ...]
    read: Callable[..., pl.DataFrame]
    #: path -> Polars source expression (for a reader of tables, (path, table) -> one)
    code: Callable[..., str]
    #: Lazy scan (path, glob, or remote URL -> LazyFrame), if the format supports it
    scan: Callable[..., pl.LazyFrame] | None = None
    #: What a script reading this format imports (beyond Polars): a plugin's module, say
    imports: tuple[str, ...] = ()
    #: For a format whose files hold several tables (a graph's nodes and edges): path ->
    #: {table: DataFrame or LazyFrame}. Such a file opens as a database does (see
    #: `sweet.core.table_sets`), and `read` says to open it (or, for a workbook, reads its
    #: first worksheet)
    tables: Callable[[Path], dict[str, pl.DataFrame | pl.LazyFrame]] | None = None


@dataclass(frozen=True)
class Writer:
    """A file format that Sweet can write."""

    name: str
    extensions: tuple[str, ...]
    write: Callable[[pl.DataFrame, Path], None]
    code: Callable[[str], str]  # path -> Polars statement writing `df`
    options: dict[str, Any] = field(default_factory=dict)
    #: What a script writing this format imports (beyond Polars)
    imports: tuple[str, ...] = ()


READERS: Registry[Reader] = Registry("reader")
WRITERS: Registry[Writer] = Registry("writer")


def _lit(path: str) -> str:
    return json.dumps(path)


# -----------------------------------------------------------------------------
# Readers
# -----------------------------------------------------------------------------


#: A CSV's text column whose values are all ISO dates (`2024-01-02`) or times (`2024-01-02
#: 10:00`, `2024-01-02T10:00:30.25`) is read as dates: not one of `01/02/2024`, which could be a
#: day or a month first (Polars' `try_parse_dates` reads it as a day, and `1/2/24` as the year 24)
ISO_DATES = {
    "Date": r"^\d{4}-\d{2}-\d{2}$",
    "Datetime": r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d{1,9})?)?$",
}
#: The rows a CSV's dates are looked for in (as many as a scan infers its types from)
DATE_ROWS = 10_000
_dates_seen: dict[tuple[Any, ...], dict[str, str]] = {}


def csv_dates(path: Any, separator: str = ",") -> dict[str, str]:
    """The columns of a local CSV (a path, a glob, or bytes) whose first `DATE_ROWS` values are
    ISO dates or times, with their type (`"Date"` or `"Datetime"`). Reading it, and the code
    reading it, give them as `schema_overrides`."""
    key: tuple[Any, ...] | None = None
    if isinstance(path, (str, Path)):
        if "://" in str(path):
            return {}  # (A remote file's are text, in its read and its code)
        local = Path(path).expanduser()
        files = [str(local)] if local.is_file() else sorted(glob.glob(str(local), recursive=True))
        if not files:
            return {}  # (A file that isn't there: a placeholder in a reader's code, say)
        stat = Path(files[0]).stat()
        key = (str(path), separator, stat.st_mtime_ns, stat.st_size)
        if key in _dates_seen:
            return _dates_seen[key]

    def scan(**options: Any) -> pl.DataFrame:  # (Its first rows, as its types are inferred)
        source = _io.BytesIO(path.getvalue()) if isinstance(path, _io.BytesIO) else path
        return pl.read_csv(source, separator=separator, n_rows=DATE_ROWS, **options)

    def parses(dates: dict[str, str]) -> bool:  # (As Polars reads them: `2024-02-30` isn't)
        try:
            scan(schema_overrides={name: getattr(pl, dtype) for name, dtype in dates.items()})
        except Exception:
            return False
        return True

    found: dict[str, str] = {}
    try:
        for name, column in scan(infer_schema=False).to_dict().items():
            values = column.drop_nulls()
            for dtype, pattern in ISO_DATES.items():
                if len(values) and values.str.contains(pattern).all():
                    found[name] = dtype
    except Exception:
        found = {}
    if found and not parses(found):
        found = {name: dtype for name, dtype in found.items() if parses({name: dtype})}
    if key is not None:
        _dates_seen[key] = found
    return found


def shared_dates(files: list[str]) -> dict[str, str]:
    """The dates (`csv_dates`) the CSVs `files` agree on: a column that's dates in each that
    has it (for reading them as one, matching their columns by name)."""
    seen: dict[str, set[str | None]] = {}
    for path in files:
        separator = "\t" if path.lower().endswith(".tsv") else ","
        dates = csv_dates(path, separator)
        for name in pl.scan_csv(path, separator=separator).collect_schema().names():
            seen.setdefault(name, set()).add(dates.get(name))
    return {name: types.pop() for name, types in seen.items() if len(types) == 1 and None not in types}


def date_options(path: Any, opts: dict[str, Any]) -> dict[str, Any]:
    """`opts` (for reading the CSV at `path`) with its dates (`csv_dates`) as their
    `schema_overrides`, unless they have some (which say what the types are)."""
    if "schema_overrides" in opts:
        return opts
    dates = csv_dates(path, opts.get("separator", ","))
    if not dates:
        return opts
    return {**opts, "schema_overrides": {name: getattr(pl, t) for name, t in dates.items()}}


def dates_code(dates: dict[str, str]) -> str:
    """`dates` (from `csv_dates`) as a `schema_overrides` argument (empty for none)."""
    if not dates:
        return ""
    types = ", ".join(f"{_lit(name)}: pl.{dtype}" for name, dtype in dates.items())
    return f", schema_overrides={{{types}}}"


def _read_csv(path: Path, **opts: Any) -> pl.DataFrame:
    if Path(path).suffix.lower() == ".tsv":
        opts.setdefault("separator", "\t")
    dated = date_options(path, opts)
    try:
        return pl.read_csv(path, **dated)
    except Exception:
        pass
    try:  # Retry with tolerance for ragged lines (messy CSVs)
        return pl.read_csv(path, truncate_ragged_lines=True, **dated)
    except Exception:
        if dated is opts:
            raise
    # (A value past the rows its dates were looked for in isn't one: they're text)
    return pl.read_csv(path, truncate_ragged_lines=True, **opts)


def _scan_csv(path: str, **opts: Any) -> pl.LazyFrame:
    if str(path).lower().endswith(".tsv"):
        opts.setdefault("separator", "\t")
    opts.setdefault("infer_schema_length", 10_000)
    return pl.scan_csv(path, **date_options(path, opts))


def _csv_code(path: str) -> str:
    separator = "\t" if path.lower().endswith(".tsv") else ","
    options = ", separator='\\t'" if separator == "\t" else ""
    return f"pl.read_csv({_lit(path)}{options}{dates_code(csv_dates(path, separator))})"


READERS.register("csv", Reader("csv", (".csv", ".tsv"), _read_csv, _csv_code, _scan_csv))
READERS.register(
    "parquet",
    Reader(
        "parquet",
        (".parquet", ".pq"),
        lambda p, **o: pl.read_parquet(p, **o),
        lambda p: f"pl.read_parquet({_lit(p)})",
        lambda p, **o: pl.scan_parquet(p, **o),
    ),
)
READERS.register(
    "json",
    Reader(
        "json",
        (".json",),
        lambda p, **o: pl.read_json(p, **o),
        lambda p: f"pl.read_json({_lit(p)})",
    ),
)
READERS.register(
    "ndjson",
    Reader(
        "ndjson",
        (".jsonl", ".ndjson"),
        lambda p, **o: pl.read_ndjson(p, **o),
        lambda p: f"pl.read_ndjson({_lit(p)})",
        lambda p, **o: pl.scan_ndjson(p, **o),
    ),
)
READERS.register(
    "ipc",
    Reader(
        "ipc",
        (".arrow", ".feather", ".ipc"),
        lambda p, **o: pl.read_ipc(p, **o),
        lambda p: f"pl.read_ipc({_lit(p)})",
        lambda p, **o: pl.scan_ipc(p, **o),
    ),
)
READERS.register(
    "avro",
    Reader(
        "avro",
        (".avro",),
        lambda p, **o: pl.read_avro(p, **o),
        lambda p: f"pl.read_avro({_lit(p)})",
    ),
)
def _excel_tables(path: Path) -> dict[str, pl.DataFrame]:
    """A workbook's worksheets, by name (but the empty ones, unless all are)."""
    sheets = pl.read_excel(path, sheet_id=0, raise_if_empty=False)
    return {name: df for name, df in sheets.items() if df.width} or dict([next(iter(sheets.items()))])


def _excel_code(path: str, table: str | None = None) -> str:
    if table is None:
        return f"pl.read_excel({_lit(path)})"
    return f"pl.read_excel({_lit(path)}, sheet_name={_lit(table)})"


# A workbook opens as a database does, a sheet per worksheet. Read as one table, it's its first
# worksheet, unless another is named (see `TableSet.default_table`)
READERS.register(
    "excel",
    Reader(
        "excel",
        (".xlsx", ".xls"),
        lambda p, **o: pl.read_excel(p, **o),
        _excel_code,
        tables=_excel_tables,
    ),
)


def _read_bundle(path: Any, **options: Any) -> pl.DataFrame:
    raise ValueError(f"{path} is a .sweet bundle, which holds sheets: open it to read each")


def _bundle_tables(path: Path) -> dict[str, pl.DataFrame]:
    from .bundle import read_tables

    return read_tables(path)


def _bundle_code(path: str, table: str) -> str:
    from .bundle import table_code

    return table_code(path, table)


# A bundle opens as a database does, a sheet per sheet it keeps (the viewer opens one with
# its steps, as `Workspace.open` does)
READERS.register(
    "sweet",
    Reader(
        "sweet", (".sweet",), _read_bundle, _bundle_code, imports=("zipfile",),
        tables=_bundle_tables,
    ),
)  # fmt: skip


# -----------------------------------------------------------------------------
# Writers
# -----------------------------------------------------------------------------

WRITERS.register(
    "csv",
    Writer("csv", (".csv",), lambda df, p: df.write_csv(p), lambda p: f"df.write_csv({_lit(p)})"),
)
WRITERS.register(
    "parquet",
    Writer(
        "parquet",
        (".parquet", ".pq"),
        lambda df, p: df.write_parquet(p),
        lambda p: f"df.write_parquet({_lit(p)})",
    ),
)
WRITERS.register(
    "json",
    Writer(
        "json", (".json",), lambda df, p: df.write_json(p), lambda p: f"df.write_json({_lit(p)})"
    ),
)
WRITERS.register(
    "ndjson",
    Writer(
        "ndjson",
        (".jsonl", ".ndjson"),
        lambda df, p: df.write_ndjson(p),
        lambda p: f"df.write_ndjson({_lit(p)})",
    ),
)
WRITERS.register(
    "ipc",
    Writer(
        "ipc",
        (".arrow", ".feather", ".ipc"),
        lambda df, p: df.write_ipc(p),
        lambda p: f"df.write_ipc({_lit(p)})",
    ),
)
WRITERS.register(
    "excel",
    Writer(
        "excel",
        (".xlsx",),
        lambda df, p: df.write_excel(p),
        lambda p: f"df.write_excel({_lit(p)})",
    ),
)


# -----------------------------------------------------------------------------
# Lookup helpers
# -----------------------------------------------------------------------------


def format_for_path(path: str | Path, registry: Registry = READERS) -> str:
    """Return the registered format name for a file path's extension.

    Raises:
        ValueError: If no registered format handles the extension.
    """
    suffix = Path(path).suffix.lower()
    match = registry.find(lambda _name, item: suffix in item.extensions)
    if match is None:
        supported = sorted({ext for name in registry for ext in registry.get(name).extensions})
        raise ValueError(
            f"Cannot detect format from extension '{suffix}'. Supported: {', '.join(supported)}"
        )
    return match[0]


def read_file(path: str | Path, format: str | None = None, **opts: Any) -> pl.DataFrame:
    """Read a file using the registered reader for `format` (or its extension)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    name = format.lower() if format else format_for_path(path)
    if name not in READERS:
        raise ValueError(f"Unsupported file format: {name}")
    return READERS.get(name).read(path, **opts)


def write_file(df: pl.DataFrame, path: str | Path, format: str | None = None) -> None:
    """Write `df` using the registered writer for `format` (or the path's extension)."""
    path = Path(path)
    name = format.lower() if format else format_for_path(path, WRITERS)
    if name not in WRITERS:
        raise ValueError(f"Unsupported file format: {name}")
    WRITERS.get(name).write(df, path)
