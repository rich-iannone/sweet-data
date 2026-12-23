"""Shareable workspace bundles — save/restore full workspace state as .sweet files.

A .sweet bundle is a ZIP archive containing:
- manifest.json  — metadata, sheet list, schema, creation info, and each sheet's source
- data/<name>.parquet  — Parquet-serialized data for each sheet
- base/<name>.parquet  — the data each sheet with steps had before them, so its steps can
  be edited again
- transforms.json  — transform history per sheet (reproducible steps)
- journal.json  — operation journal (without DataFrame snapshots)
- tables.json  — table steps per sheet (how each sheet's table looks)
- plots.json  — the plot of each sheet that has one
"""

from __future__ import annotations

import json
import os
import secrets
import stat
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import polars as pl

BUNDLE_VERSION = 1
BUNDLE_EXTENSION = ".sweet"
_REQUIRED_METADATA = {"manifest.json", "transforms.json"}
_OPTIONAL_METADATA = {"journal.json", "tables.json", "plots.json"}


def is_bundle(target: Any, format: str | None = None) -> bool:
    """Whether `target` is a .sweet bundle (a file, by its extension, or `format`)."""
    if format is not None:
        return format == "sweet"
    target = str(target)
    return "://" not in target and target.lower().endswith(BUNDLE_EXTENSION) and Path(target).is_file()  # fmt: skip


@contextmanager
def _new_archive(path: Path) -> Iterator[zipfile.ZipFile]:
    """Publish a complete ZIP, leaving any previous save in place on failure."""
    # Follow existing symlinks as writing to the destination directly would.
    target = path.resolve() if path.is_symlink() else path
    try:
        mode = target.stat().st_mode
    except FileNotFoundError:
        previous_mode = None
    else:
        if not stat.S_ISREG(mode):
            raise OSError(f"Bundle destination is not a regular file: {path}")
        # Directory write permission alone can allow replacing a read-only file
        # on POSIX. Preserve the write check without truncating the old archive.
        os.close(os.open(target, os.O_WRONLY))
        previous_mode = stat.S_IMODE(mode)
    # The same directory keeps replacement on one filesystem. Close both the
    # archive (so its directory is written) and the file before replacing on Windows.
    # The name is hidden and says whose it is, in case a save is killed outright, and the
    # mode is 0o666 less the umask, as a new file's is (mkstemp's would be 0o600).
    pending = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    tmp = os.fdopen(os.open(pending, flags, 0o666), "wb")
    try:
        with tmp:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
                yield archive
            # On disk before the rename, so a power cut can't publish an empty file
            tmp.flush()
            os.fsync(tmp.fileno())
        if previous_mode is not None and os.name != "nt":
            pending.chmod(previous_mode)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def _entries(archive: zipfile.ZipFile, folder: str) -> dict[str, zipfile.ZipInfo]:
    """The Parquet files in a folder of the archive, by sheet name."""
    entries = {}
    for info in archive.infolist():
        if info.filename.startswith(folder) and info.filename.endswith(".parquet"):
            name = info.filename[len(folder) : -len(".parquet")]
            if name in entries:
                what = folder.rstrip("/")
                raise ValueError(f"Invalid .sweet bundle: duplicate {what} for sheet {name!r}")
            entries[name] = info
    return entries


def _sheet_inventory(
    archive: zipfile.ZipFile,
) -> tuple[dict[str, Any], dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo]]:
    """Match the declared sheets (and their bases) to ZIP entries without reading any
    Parquet data."""
    counts = Counter(archive.namelist())
    missing = sorted(_REQUIRED_METADATA - counts.keys())
    if missing:
        raise ValueError(f"Invalid .sweet bundle: missing {', '.join(missing)}")
    for name in sorted(_REQUIRED_METADATA | _OPTIONAL_METADATA):
        if counts[name] > 1:
            raise ValueError(f"Invalid .sweet bundle: duplicate metadata entry {name}")

    manifest = json.loads(archive.read("manifest.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sheets"), list):
        raise ValueError("Invalid .sweet bundle: expected a list of sheets in manifest.json")

    entries, bases = _entries(archive, "data/"), _entries(archive, "base/")
    ordered, based = {}, {}
    for sheet in manifest["sheets"]:
        if not isinstance(sheet, dict) or not isinstance(sheet.get("name"), str):
            raise ValueError("Invalid .sweet bundle: missing or invalid sheet name in manifest")
        name = sheet["name"]
        if name in ordered:
            raise ValueError(f"Invalid .sweet bundle: duplicate sheet {name!r} in manifest")
        if name not in entries:
            raise ValueError(f"Invalid .sweet bundle: missing data for sheet {name!r}")
        ordered[name] = entries[name]
        if sheet.get("base"):
            if name not in bases:
                raise ValueError(f"Invalid .sweet bundle: missing base for sheet {name!r}")
            based[name] = bases[name]
    extra = (entries.keys() - ordered.keys()) | (bases.keys() - based.keys())
    if extra:
        raise ValueError(f"Invalid .sweet bundle: undeclared sheet data: {sorted(extra)!r}")
    return manifest, ordered, based


def save_bundle(
    workspace: Any,
    path: str | Path,
    *,
    description: str = "",
    include_journal: bool = True,
) -> Path:
    """Save a workspace as a .sweet bundle file.

    Args:
        workspace: The Workspace instance to serialize.
        path: Output file path. Extension .sweet is added if missing.
        description: Optional description for the bundle.
        include_journal: Whether to include operation history.

    Returns:
        Path to the created bundle file.

    Raises:
        ValueError: If the workspace has no sheets or no data.
    """
    path = Path(path)
    if path.suffix != BUNDLE_EXTENSION:
        path = path.with_suffix(BUNDLE_EXTENSION)

    if not workspace.sheet_names:
        raise ValueError("Cannot save an empty workspace — no sheets loaded.")

    # Build manifest
    sheets_meta: list[dict[str, Any]] = []
    bases: dict[str, pl.DataFrame] = {}
    for name in workspace.sheet_names:
        sheet = workspace._workbook.sheets[name]
        if sheet.df is None:
            continue
        meta = {
            "name": name,
            "shape": list(sheet.df.shape),
            "schema": {col: str(dtype) for col, dtype in sheet.df.schema.items()},
            "n_transforms": len(sheet.transform_steps),
        }
        # (Where the data came from, as its pipeline has it: a database's has no password)
        source = workspace._sources.get(name)
        if source:
            meta["source"] = source
        # The data before the steps, so they can be edited (and replayed) once it's opened
        if sheet.transform_steps and sheet.base is not None:
            base = sheet.base
            bases[name] = base.collect() if isinstance(base, pl.LazyFrame) else base
            meta["base"] = True
        sheets_meta.append(meta)

    if not sheets_meta:
        raise ValueError("No sheets with data to save.")

    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": description,
        "current_sheet": workspace.current_sheet_name,
        "source_file": getattr(workspace, "_source_file", None),
        "sheets": sheets_meta,
    }

    # Build transforms
    transforms: dict[str, list[dict[str, Any]]] = {}
    for name in workspace.sheet_names:
        sheet = workspace._workbook.sheets[name]
        steps = []
        for step in sheet.transform_steps:
            steps.append(
                {
                    "expr": step.expr,
                    "input_hash": step.input_hash,
                    "output_schema": step.output_schema,
                    "metadata": step.metadata,
                }
            )
        transforms[name] = steps

    tables = {
        name: [step.to_dict() for step in workspace._workbook.sheets[name].table_steps]
        for name in workspace.sheet_names
        if workspace._workbook.sheets[name].table_steps
    }

    plots = {
        name: workspace._workbook.sheets[name].plot.to_dict()
        for name in workspace.sheet_names
        if workspace._workbook.sheets[name].plot is not None
    }

    # Build journal (without snapshots)
    journal_data: list[dict[str, Any]] = []
    if include_journal:
        for op in workspace.history():
            journal_data.append(
                {
                    "id": op.id,
                    "timestamp": op.timestamp.isoformat(),
                    "kind": op.kind.value,
                    "sheet": op.sheet,
                    "expr": op.expr,
                    "metadata": op.metadata,
                    "input_hash": op.input_hash,
                    "output_hash": op.output_hash,
                }
            )

    # Write ZIP
    with _new_archive(path) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("transforms.json", json.dumps(transforms, indent=2))
        zf.writestr("journal.json", json.dumps(journal_data, indent=2))
        if tables:
            zf.writestr("tables.json", json.dumps(tables, indent=2, ensure_ascii=False))
        if plots:
            zf.writestr("plots.json", json.dumps(plots, indent=2, ensure_ascii=False))

        for name in workspace.sheet_names:
            sheet = workspace._workbook.sheets[name]
            if sheet.df is not None:
                buf = BytesIO()
                sheet.df.write_parquet(buf)
                zf.writestr(f"data/{name}.parquet", buf.getvalue())
        for name, base in bases.items():
            buf = BytesIO()
            base.write_parquet(buf)
            zf.writestr(f"base/{name}.parquet", buf.getvalue())

    return path


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Load a .sweet bundle and return its contents.

    Returns a dict that can be used to restore a Workspace:
    - "manifest": bundle metadata
    - "sheets": dict of {name: pl.DataFrame}
    - "transforms": dict of {name: list of transform step dicts}
    - "journal": list of operation dicts
    - "tables": dict of {name: list of table step dicts}
    - "plots": dict of {name: plot dict}
    - "bases": dict of {name: pl.DataFrame}, the data before the steps (for the sheets
      with steps, in a bundle that keeps it)

    Args:
        path: Path to the .sweet bundle file.

    Returns:
        Dict with manifest, sheets, transforms, journal, tables, plots, and bases.

    Raises:
        ValueError: If the file is not a valid .sweet bundle.
        FileNotFoundError: If the file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Bundle not found: {path}")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            manifest, entries, base_entries = _sheet_inventory(zf)

            # Read transforms
            transforms = json.loads(zf.read("transforms.json"))

            # Read journal
            journal: list[dict[str, Any]] = []
            if "journal.json" in zf.namelist():
                journal = json.loads(zf.read("journal.json"))

            tables: dict[str, list[dict[str, Any]]] = {}
            if "tables.json" in zf.namelist():
                tables = json.loads(zf.read("tables.json"))
            plots: dict[str, dict[str, Any]] = {}
            if "plots.json" in zf.namelist():
                plots = json.loads(zf.read("plots.json"))

            sheets = {
                name: pl.read_parquet(BytesIO(zf.read(entry)))
                for name, entry in entries.items()
            }
            bases = {
                name: pl.read_parquet(BytesIO(zf.read(entry)))
                for name, entry in base_entries.items()
            }

    except (zipfile.BadZipFile, KeyError) as e:
        raise ValueError(f"Invalid .sweet bundle: {e}") from e

    return {
        "manifest": manifest,
        "sheets": sheets,
        "transforms": transforms,
        "journal": journal,
        "tables": tables,
        "plots": plots,
        "bases": bases,
    }


def read_tables(path: str | Path) -> dict[str, pl.DataFrame]:
    """A bundle's sheets' data, by name (without their steps): the bundle read as a set
    of tables, as `sweet peek` and `sweet query` read one."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            _, entries, _ = _sheet_inventory(zf)
            return {name: pl.read_parquet(BytesIO(zf.read(e))) for name, e in entries.items()}
    except (zipfile.BadZipFile, KeyError) as e:
        raise ValueError(f"Invalid .sweet bundle: {e}") from e


def table_code(path: str, table: str) -> str:
    """A Polars expression reading a bundle's sheet's data, for a script."""
    member = json.dumps(f"data/{table}.parquet")
    return f"pl.read_parquet(zipfile.ZipFile({json.dumps(path)}).read({member}))"


def inspect_bundle(path: str | Path) -> dict[str, Any]:
    """Inspect a .sweet bundle without fully loading data.

    Returns metadata about the bundle without reading Parquet data.

    Args:
        path: Path to the .sweet bundle file.

    Returns:
        Dict with manifest info, file size, and sheet summaries.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Bundle not found: {path}")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            manifest, entries, _ = _sheet_inventory(zf)
            data_sizes = {name: entry.file_size for name, entry in entries.items()}

    except (zipfile.BadZipFile, KeyError) as e:
        raise ValueError(f"Invalid .sweet bundle: {e}") from e

    return {
        "manifest": manifest,
        "file_size": path.stat().st_size,
        "data_sizes": data_sizes,
    }
