"""Hugging Face datasets: ``hf://datasets/org/name`` opens as a sheet per split.

Hugging Face keeps each public dataset as Parquet files too, a folder per config and split,
and its datasets server lists them. A dataset's splits (its "default" config's, or else its
first config's, or those of the config that ``?config=`` names) open as lazy scans of those
files, so nothing more is read than is asked for. A dataset the server doesn't list (a
private one, say) opens as one sheet of all its Parquet files. A URL to files in a dataset
(``hf://datasets/org/name/data/train-*.parquet``) isn't this plugin's: it's read as files
are.

Polars reads the files, with a Hugging Face token if HF_TOKEN has one. This module doesn't
read it: it asks the datasets server without one (so a private dataset opens whole).

Examples::

    hf://datasets/cornell-movie-review-data/rotten_tomatoes
    hf://datasets/nyu-mll/glue?config=cola
"""

from __future__ import annotations

import functools
import json
from pathlib import PurePosixPath
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import urlopen

import polars as pl

from sweet import plugin

#: Where the datasets server lists a dataset's Parquet files
LISTING = "https://datasets-server.huggingface.co/parquet?dataset={}"
TIMEOUT = 20  # seconds
#: The splits that open first, in this order (the server lists them alphabetically)
FIRST = ("train", "validation", "valid", "dev", "test")


def dataset_of(url: str) -> tuple[str, str | None] | None:
    """The dataset a URL names whole (``org/name``), and the config it picks (or None);
    None if it names files in a dataset instead."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "hf" or parsed.netloc != "datasets":
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if not 1 <= len(parts) <= 2 or set("*?[@") & set(parsed.path):
        return None
    if PurePosixPath(parts[-1]).suffix:
        return None  # (A file)
    config = parse_qs(parsed.query).get("config", [None])[0]
    return "/".join(parts), config


@functools.cache
def _listing(dataset: str) -> tuple[tuple[str, str], ...]:
    """The dataset's (config, split) pairs, in the datasets server's order (asked once)."""
    with urlopen(LISTING.format(quote(dataset, safe="/")), timeout=TIMEOUT) as response:
        files = json.load(response).get("parquet_files") or []
    return tuple(dict.fromkeys((f["config"], f["split"]) for f in files))


def _splits(dataset: str, config: str | None) -> tuple[str | None, list[str]]:
    """The config to open (the one asked for, else "default", else the first), and its
    splits (train, validation and test first); no splits if the server doesn't list the
    dataset."""
    try:
        pairs = _listing(dataset)
    except (OSError, ValueError):
        return config, []
    configs = list(dict.fromkeys(c for c, _ in pairs))
    if config is None and configs:
        config = "default" if "default" in configs else configs[0]
    elif configs and config not in configs:
        listed = ", ".join(configs[:12]) + (", …" if len(configs) > 12 else "")
        raise ValueError(f"{dataset} has no config {config!r} (it has: {listed})")
    splits = [s for c, s in pairs if c == config]
    return config, sorted(splits, key=lambda s: FIRST.index(s) if s in FIRST else len(FIRST))


def _files(dataset: str, config: str | None, split: str | None) -> str:
    """The Parquet files of a split (or, with no split, all of the dataset's)."""
    if split is None:
        return f"hf://datasets/{dataset}/**/*.parquet"
    return f"hf://datasets/{dataset}@~parquet/{config}/{split}/*.parquet"


def _scan(files: str) -> pl.LazyFrame:
    return pl.scan_parquet(files)


def _all_name(dataset: str) -> str:
    return dataset.rsplit("/", 1)[-1]


def code(url: str, table: str) -> str:
    """A script's Polars code reading a split (as the table it opened as)."""
    dataset, config = dataset_of(url)
    config, splits = _splits(dataset, config)
    split = None if table not in splits and table == _all_name(dataset) else table
    files = _files(dataset, config or "default", split)
    return f"pl.scan_parquet({json.dumps(files)}).collect()"


@plugin.source("hf", code=code, imports=(), match=lambda url: dataset_of(url) is not None)
def open_dataset(url: str) -> dict[str, pl.LazyFrame]:
    """A Hugging Face dataset's splits, as lazy scans of their Parquet files."""
    dataset, config = dataset_of(url)
    config, splits = _splits(dataset, config)
    if not splits:
        return {_all_name(dataset): _scan(_files(dataset, config, None))}
    return {split: _scan(_files(dataset, config, split)) for split in splits}
