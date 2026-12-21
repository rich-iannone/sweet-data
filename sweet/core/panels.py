"""Panels that plugins add to the viewer: drawings of the data where the cursor is.

A panel is a function of `PanelData` (the sheet's data, and the column and cell the cursor's
on) that returns what to show: text, or a `PanelView` with an image (an SVG, or a PNG) as
well. The viewer shows it beside the grid (key `I` chooses which), and draws it again when
what it follows changes: the sheet's data, the cursor's column, or the cursor's cell. It's
drawn away from the screen, so a slow one doesn't hold up the viewer, and one that fails
says why in the panel.

    @plugin.panel("spread", title="Spread")
    def spread(data):
        values = data.collect()[data.column]
        return f"{data.column}: {values.min()} to {values.max()}"

A panel shows the person what's in their data, masked columns and all, so agents don't see
what a panel says on a sheet with masked columns (or whose linked sheets have them).
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from .registry import Registry

#: What a panel can follow: it's drawn again when this changes
FOLLOWS = ("sheet", "column", "cell")


@dataclass
class PanelData:
    """What a panel's drawn from: a sheet's data, and where the cursor is in it.

    Attributes:
        frame: The sheet's data (without Sweet's own columns): a DataFrame, or a
            LazyFrame for a sheet read lazily (`collect()` reads it either way).
        sheet: The sheet's name.
        column: The column the cursor's in.
        columns: The columns selected (just the cursor's, if none are).
        row: The cursor's row, as {column: value} (for a panel that follows the cell).
        value: The value in the cursor's cell (for a panel that follows the cell).
        width: The panel's width, in characters (for text that fits it).
        source: Where the sheet's data is from: {"path" (or "uri"), "format"}, and the
            "table" for one of several read from the same place (a database's, or the
            nodes a plugin's reader read from a graph's file). None if it's not from one.
        linked: The other tables from the same place, as the sheets of them (with the
            sheets' steps): {table: frame}. A panel of a graph's nodes gets its edges here.
    """

    frame: pl.DataFrame | pl.LazyFrame
    sheet: str = ""
    column: str | None = None
    columns: list[str] = field(default_factory=list)
    row: dict[str, Any] | None = None
    value: Any = None
    width: int = 60
    source: dict[str, Any] | None = None
    linked: dict[str, pl.DataFrame | pl.LazyFrame] = field(default_factory=dict)

    @property
    def table(self) -> str | None:
        """The table the sheet is of (see `source`), or None."""
        return (self.source or {}).get("table")

    def collect(self) -> pl.DataFrame:
        """The sheet's data as a DataFrame (reading it, if it's lazy)."""
        if isinstance(self.frame, pl.LazyFrame):
            return self.frame.collect()
        return self.frame


@dataclass
class PanelView:
    """What a panel shows: text (with ANSI colors, if it likes), and an image under it, as
    an SVG or a PNG's bytes. (The viewer draws the image where the terminal shows images;
    elsewhere the panel shows only the text.)"""

    text: str = ""
    svg: str | None = None
    png: bytes | None = None


@dataclass(frozen=True)
class Panel:
    """A panel a plugin adds: its name and title, the function that draws it, and what it
    follows (`FOLLOWS`)."""

    name: str
    title: str
    draw: Callable[[PanelData], PanelView | str | None]
    follows: str = "column"
    description: str = ""


PANELS: Registry[Panel] = Registry("panel")


def draw(panel: Panel, data: PanelData) -> tuple[PanelView, str]:
    """`panel` drawn for `data`: what it shows, and why drawing it failed ("" if it didn't)."""
    try:
        out = panel.draw(data)
    except Exception as e:
        text = str(e).strip().split("\n")[0].strip()
        return PanelView(), f"{type(e).__name__}: {text}" if text else type(e).__name__
    if out is None:
        return PanelView(), ""
    if isinstance(out, str):
        return PanelView(text=out), ""
    if not isinstance(out, PanelView):
        return PanelView(), f"It drew a {type(out).__name__}, not text or a PanelView"
    if not isinstance(out.text, str):
        return PanelView(), f"Its text is a {type(out.text).__name__}, not a string"
    if out.png is not None and not (isinstance(out.png, bytes) and out.png[:8] == _PNG):
        return PanelView(), "It drew an image that isn't a PNG"
    if out.svg is not None and not isinstance(out.svg, str):
        return PanelView(), f"Its SVG is a {type(out.svg).__name__}, not a string"
    return out, ""


def image_uri(view: PanelView) -> str | None:
    """A panel's image as a `data:` URI (for a page to show as an image, which runs nothing
    in it), or None if it has none."""
    if view.png is not None:
        return "data:image/png;base64," + base64.b64encode(view.png).decode()
    if view.svg:
        return "data:image/svg+xml;base64," + base64.b64encode(view.svg.encode()).decode()
    return None


_PNG = b"\x89PNG\r\n\x1a\n"
