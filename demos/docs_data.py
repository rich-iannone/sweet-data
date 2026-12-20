"""Tables for the docs site's recordings: the demos' tables, with the README's ten million taxi
trips (with boroughs, tips, and payments) and its fares with refunds in them in place of the
demos' own trips. `FILES` maps a file name to a function that writes it, as `tools.demo`'s
`data:` module and `python -m tools.docs` read it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _files(path: Path) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(f"_{path.parent.name}_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FILES


_README = _files(HERE.parent / "tools" / "readme" / "data.py")

FILES = _files(HERE / "data.py") | {
    name: _README[name] for name in ("trips.parquet", "fares.parquet")
}
