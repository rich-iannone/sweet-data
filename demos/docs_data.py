"""Tables for the docs site's recordings: the demos' tables, with the README's ten million taxi
trips (with boroughs, tips, and payments) and its fares with refunds in them in place of the
demos' own trips, and eight fares as text, for the proposals. `FILES` maps a file name to a
function that writes it, as `tools.demo`'s `data:` module and `python -m tools.docs` read it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent


def _files(path: Path) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(f"_{path.parent.name}_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FILES


_README = _files(HERE.parent / "tools" / "readme" / "data.py")


def fares_text(path: Path) -> None:
    """Eight fares as a spreadsheet exports them, as text (`$12.50`), two of them refunds: the
    table an agent proposes a cast and a filter of, on the proposals page."""
    pl.DataFrame(
        {
            "trip_id": list(range(1, 9)),
            "borough": [
                "Manhattan",
                "Brooklyn",
                "Queens",
                "Manhattan",
                "Bronx",
                "Manhattan",
                "Queens",
                "Brooklyn",
            ],
            "fare": ["$12.50", "$8.75", "-$9.00", "$23.40", "$15.00", "-$6.25", "$31.80", "$10.25"],
            "tip": [2.0, 0.0, 0.0, 4.5, 1.5, 0.0, 5.0, 1.0],
        }
    ).write_csv(path)


FILES = (
    _files(HERE / "data.py")
    | {name: _README[name] for name in ("trips.parquet", "fares.parquet")}
    | {"fares.csv": fares_text}
)
