"""Tables as text, drawn by gridwell: for `sweet peek`, `sweet do`, and the other commands.

`draw()` puts a frame's rows in a box, under each column's name and type (and, given the
columns' stats, their share of nulls and a sparkline of their values, as the viewer's header
shows them), fitted to a width: the columns that don't fit are listed under the table, as
are the rows past those shown. Given a budget in tokens, it shows fewer rows, then fewer
columns, to stay under it, so an agent can ask for a look that fits in its context.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass

import gridwell
import polars as pl
from rich.cells import cell_len, set_cell_size

from .display import float_decimals, format_cell, share, short_type
from .stats import ColumnStats, column_kind

CELL_WIDTH = 32  # Longer values (and names) are cut with "…", as in the viewer
SPARK_WIDTH = 10
DEFAULT_WIDTH = 120
_NARROWEST = 12  # gridwell's narrowest column, padding included
_STYLES = {
    "dim": {"color": "#888888", "font_weight": "normal"},
    "spark": {"color": "#5f87af", "font_weight": "normal"},
}


def estimate_tokens(text: str) -> int:
    """About how many tokens `text` costs a model: a token is about four bytes."""
    return math.ceil(len(text.encode()) / 4)


def output_width() -> int:
    """The width to fit tables to: the terminal's, else $COLUMNS, else 120."""
    if sys.stdout.isatty():
        return shutil.get_terminal_size((DEFAULT_WIDTH, 24)).columns
    try:
        return max(int(os.environ["COLUMNS"]), 20)
    except (KeyError, ValueError):
        return DEFAULT_WIDTH


def use_color() -> bool:
    """Color for a terminal, unless $NO_COLOR says not; none for files, pipes, and agents."""
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _cut(text: str) -> str:
    return text if cell_len(text) <= CELL_WIDTH else set_cell_size(text, CELL_WIDTH - 1) + "…"


@dataclass
class _Column:
    name: str
    type: str
    right: bool
    labels: list[tuple[str, str | None]]  # The header's lines, each with its style
    cells: list[str]
    nulls: list[bool]

    @property
    def width(self) -> int:
        """The column's width in the box, padding included, as gridwell sizes it."""
        texts = [text for text, _ in self.labels] + self.cells
        return max(_NARROWEST, max(cell_len(text) for text in texts) + 2)


def _columns(frame: pl.DataFrame, stats: Mapping[str, ColumnStats] | None) -> list[_Column]:
    columns = []
    for name, dtype in frame.schema.items():
        values = frame[name].to_list()
        places = float_decimals(values) if dtype.is_float() else None
        label = short_type(dtype)
        labels = [(_cut(name), None), (label, "dim")]
        if stats is not None:
            column = stats.get(name)
            if column is not None and column.null_count:
                labels[1] = (f"{label} · {share(column.null_fraction)} ∅", "dim")
            labels.append((column.sparkline(SPARK_WIDTH) if column else "", "spark"))
        columns.append(
            _Column(
                name=name,
                type=label,
                right=column_kind(dtype) == "numeric",
                labels=labels,
                cells=[_cut(format_cell(value, places)) for value in values],
                nulls=[value is None for value in values],
            )
        )
    if stats is not None and not any(column.labels[2][0] for column in columns):
        for column in columns:  # No sparklines (no rows, say): no line for them
            column.labels.pop()
    return columns


def _fitting(columns: list[_Column], width: int) -> int:
    """How many of the columns, from the left, fit in `width` (always at least one)."""
    total = 1
    for i, column in enumerate(columns):
        total += column.width + 1
        if total > width and i:
            return i
    return len(columns)


def _text(value: str) -> list[dict]:
    return [{"type": "text", "value": value}]


def _render(
    columns: list[_Column],
    shown: int,
    rows: int,
    *,
    total: int,
    title: str | None,
    width: int,
    color: bool,
    budget: int | None,
) -> str:
    visible, hidden = columns[:shown], columns[shown:]
    notes = []
    if hidden:
        listed = ", ".join(f"{column.name} ({column.type})" for column in hidden)
        if len(listed) > 3 * width:
            listed = listed[: 3 * width].rsplit(", ", 1)[0] + ", …"
        notes.append(f"+ {len(hidden)} more column{'s' * (len(hidden) != 1)}: {listed}")
    if total > rows:
        more = f"… {total - rows:,} more row{'s' * (total - rows != 1)}"
        if budget is not None and rows < len(columns[0].cells):
            more += f" ({rows} shown, to stay under {budget:,} tokens)"
        notes.append(more)
    elif not total:
        notes.append("(no rows)")

    header_rows = [
        {
            "role": "column_label",
            "cells": [
                {"content": _text(column.labels[line][0]), "scope": "col"}
                | ({"style_id": column.labels[line][1]} if column.labels[line][1] else {})
                for column in visible
            ],
        }
        for line in range(len(visible[0].labels))
    ]
    body = [
        {
            "cells": [
                {"content": _text(column.cells[row])}
                | ({"style_id": "dim"} if column.nulls[row] else {})
                for column in visible
            ]
        }
        for row in range(rows)
    ]
    ir = {
        "ir_version": "1.0",
        "config": {
            "table_cols": len(visible),
            "header_rows": len(header_rows),
            "body_rows": rows,
        },
        "styles": {"defs": _STYLES},
        "column_spec": [
            {"id": f"c{i}", "align": "right" if column.right else "left"}
            for i, column in enumerate(visible)
        ],
        "table": {"thead": {"rows": header_rows}, "tbody": [{"rows": body}]},
    }
    if notes:
        lines = [
            line
            for note in notes
            for line in textwrap.wrap(note, max(width - 2, 20), subsequent_indent="  ")
        ]
        ir["footer"] = {"source_notes": [{"content": _text(line)} for line in lines]}
    table = gridwell.Table(ir)
    text = table.render_ansi(color=color, box_drawing=True, max_width=width).rstrip("\n")
    if not title:
        return text
    # The title is wrapped here, to the width (gridwell's isn't, and a path can be long)
    heading = textwrap.wrap(title, width, subsequent_indent="  ", break_on_hyphens=False)
    return "\n".join([f"\x1b[1m{line}\x1b[0m" if color else line for line in heading] + [text])


def draw(
    frame: pl.DataFrame,
    *,
    total: int | None = None,
    stats: Mapping[str, ColumnStats] | None = None,
    title: str | None = None,
    width: int | None = None,
    color: bool | None = None,
    budget: int | None = None,
) -> str:
    """`frame`'s rows as a text table, fitted to `width` (default: the terminal's).

    `total` is how many rows the table has in all, when `frame` holds only its first rows;
    `stats` adds each column's share of nulls and a sparkline to its header; and `budget`
    (in tokens, about four bytes each) shows fewer rows, then fewer columns, to stay under
    it. Color is for a terminal, by default.
    """
    width = output_width() if width is None else max(width, 20)
    color = use_color() if color is None else color
    total = frame.height if total is None else max(total, frame.height)
    columns = _columns(frame, stats)
    if not columns:
        return "\n".join(filter(None, [title, "(no columns)"]))

    def render(shown: int, rows: int) -> str:
        return _render(
            columns, shown, rows, total=total, title=title, width=width, color=color,
            budget=budget,
        )  # fmt: skip

    def fits(text: str) -> bool:
        return budget is None or estimate_tokens(text) <= budget

    shown, rows = _fitting(columns, width), frame.height
    text = render(shown, rows)
    if fits(text):
        return text
    if fits(render(shown, 0)):  # The most rows that fit
        low, high = 0, rows - 1
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fits(render(shown, middle)) else (low, middle - 1)
        return render(shown, low)
    low, high = 1, shown - 1  # With no rows, the most columns that fit
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if fits(render(middle, 0)) else (low, middle - 1)
    return render(low, 0)


__all__ = ["draw", "estimate_tokens", "output_width", "use_color"]
