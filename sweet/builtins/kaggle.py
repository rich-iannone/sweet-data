"""Kaggle datasets: ``kaggle://owner/dataset`` opens as a sheet per data file.

kagglehub downloads the dataset (once: it keeps a copy, and downloads again only for a
newer version), and each file in it that Sweet reads (CSV, Parquet, JSON, Excel, ...) opens
as a sheet, named by its path in the dataset. A URL can name a version:
``kaggle://owner/dataset/versions/3``. Kaggle may want to know who's downloading:
kagglehub finds your credentials as it always does (see its docs); this module doesn't
read them.

Needs kagglehub: pip install 'sweet-data[kaggle]'.

Examples::

    kaggle://uciml/iris
    kaggle://uciml/iris/versions/2
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

from sweet import plugin
from sweet.core.io import READERS, format_for_path
from sweet.core.sources import open_source

#: The extra that installs what this needs (`sweet plugins doctor` says, if it's missing)
EXTRA = "kaggle"
NEEDS = ("kagglehub",)
MISSING = "A kaggle:// dataset needs kagglehub: pip install 'sweet-data[kaggle]'"

_HANDLE = re.compile(r"[\w.-]+/[\w.-]+(?:/versions/\d+)?")
#: Stands for a file's path in a reader's code, to put the download in its place
_MARK = "__sweet_kaggle_file__"


def handle_of(url: str) -> str:
    """The dataset's handle (``owner/dataset``, with its version if the URL has one).

    Raises:
        ValueError: If the URL doesn't name a dataset.
    """
    handle = url.split("://", 1)[1].strip("/")
    if not _HANDLE.fullmatch(handle):
        raise ValueError(
            f"{url} isn't a Kaggle dataset: write kaggle://owner/dataset "
            "(or kaggle://owner/dataset/versions/3)"
        )
    return handle


def _download(handle: str) -> Path:
    try:
        import kagglehub
    except ImportError:
        raise ValueError(MISSING) from None
    return Path(kagglehub.dataset_download(handle))


def _format(path: Path) -> str | None:
    """The format Sweet reads a file in (not as a set of tables), or None."""
    try:
        fmt = format_for_path(path)
    except ValueError:
        return None
    return None if READERS.get(fmt).tables is not None else fmt


def code(url: str, table: str) -> str:
    """A script's Polars code reading a file of the dataset (downloading it with kagglehub)."""
    fmt = _format(Path(table)) or "csv"
    mark = _MARK + Path(table).suffix
    read = READERS.get(fmt).code(mark)
    handle = json.dumps(handle_of(url))
    download = f"kagglehub.dataset_download({handle}, path={json.dumps(table)})"
    for quoted in (json.dumps(mark), repr(mark)):
        read = read.replace(quoted, download)
    return read


@plugin.source("kaggle", code=code, imports=("import kagglehub",))
def open_dataset(url: str) -> dict[str, pl.DataFrame | pl.LazyFrame]:
    """A Kaggle dataset's data files, by their paths in it."""
    root = _download(handle_of(url))
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    tables = {}
    for path in files:
        fmt = _format(path)
        if fmt is None:
            continue
        name = path.name if path == root else path.relative_to(root).as_posix()
        tables[name] = open_source(str(path), format=fmt).frame
    if not tables:
        raise ValueError(f"{url} has no files Sweet reads (CSV, Parquet, JSON, Excel, ...)")
    return tables
