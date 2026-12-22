"""Images in the viewer: the table panel's table, and the rules panel's report, as PNGs, in
a terminal that shows images.

Whether the terminal shows them, and how, is asked before the viewer starts (`probe`):
once it runs, Textual reads the terminal's replies as keys. It's Sixel (iTerm2, WezTerm,
foot, Windows Terminal, ...), or the Terminal Graphics Protocol (Kitty, Ghostty), or else
none: a table drawn in half-cell blocks is harder to read than the table in text, so the
panel shows it in text.

`SWEET_IMAGES` says otherwise: `0` (or `off`, `text`) for text in any terminal, or `sixel`,
`tgp`, or `halfcell` for that, whatever the terminal answers (one that shows images but
doesn't say so, as through some multiplexers).
"""

from __future__ import annotations

import io
import logging
import os
import sys
from typing import Any

from textual.widget import Widget

#: The ways the viewer shows an image (half cells for tests and the demo recorder)
MODES = ("sixel", "tgp", "halfcell")
#: What `SWEET_IMAGES` says for text
OFF = ("0", "off", "no", "false", "text", "none")
#: A cell's size, in pixels, where the terminal doesn't say (textual-image's)
CELL = (10, 20)
#: The PNG's pixels per CSS pixel (GT's `gtsave` draws at twice the size), and the size of
#: its text in CSS pixels: so a cell's height of the terminal's text shows `FONT * ZOOM`
#: of the PNG's pixels
ZOOM, FONT = 2.0, 16


def _terminal() -> bool:
    return all(f is not None and os.isatty(f.fileno()) for f in (sys.__stdin__, sys.__stdout__))


def probe() -> str | None:
    """How the terminal shows images ("sixel" or "tgp"), or None, for text. Call it before
    the viewer starts: it asks the terminal, and reads its reply."""
    said = os.environ.get("SWEET_IMAGES", "").strip().lower()
    if said in OFF:
        return None
    try:
        if not _terminal():
            return None
        from textual_image import _terminal as asked

        # (A terminal that doesn't answer is one without images: textual-image warns, with
        # a traceback, which Python prints, there being no logging set up)
        log = logging.getLogger(asked.__name__)
        quiet, log.disabled = log.disabled, True
        try:
            found = asked.probe_terminal()  # (Kept: textual-image's widgets use its cell size)
        except asked.TerminalError:
            return None
        finally:
            log.disabled = quiet
    except (OSError, ValueError):  # (A closed stream, say)
        return None
    if said in MODES:
        return said
    return "sixel" if found.sixel else "tgp" if found.tgp else None


def _unasked() -> None:
    """Keep textual-image from asking the terminal when the viewer's started without
    `probe` (in tests, say): it can't once Textual runs, and its widgets ask on import."""
    from textual_image import _terminal

    if not hasattr(_terminal.probe_terminal, "_result"):
        found = _terminal.TerminalCapabilities(_terminal.CellSize(*CELL), False, False)
        setattr(_terminal.probe_terminal, "_result", found)


def cell_size() -> tuple[int, int]:
    """A cell's width and height, in pixels (as the terminal said, or `CELL`)."""
    _unasked()
    from textual_image._terminal import get_cell_size

    size = get_cell_size()
    return size.width, size.height


def fit(width: int, height: int, room: int) -> tuple[int, int]:
    """The cells (columns, rows) a PNG of `width` × `height` pixels takes so its text is the
    size of the terminal's, or narrower, to fit in `room` columns."""
    cell_w, cell_h = cell_size()
    scale = cell_h * 5 / 6 / (FONT * ZOOM)  # (A cell is about 1.2 times its text's height)
    columns = max(1, min(round(width * scale / cell_w), room))
    rows = max(1, round(columns * cell_w * height / width / cell_h))
    return columns, rows


def image_widget(mode: str, png: bytes, **kwargs: Any) -> Widget:
    """A widget showing `png` as `mode` says ("sixel", "tgp", or "halfcell")."""
    _unasked()
    from PIL import Image
    from textual_image.widget import HalfcellImage, SixelImage, TGPImage

    kind = {"sixel": SixelImage, "tgp": TGPImage, "halfcell": HalfcellImage}[mode]
    image = Image.open(io.BytesIO(png))
    image.load()
    widget = kind(image, **kwargs)
    widget.png = png  # (For the demo recorder, which shows the PNG itself)
    return widget


def show_png(parent: Widget, png: bytes | None, room: int, image_id: str) -> None:
    """Show `png` in `parent`, in the image widget `image_id` (mounted, last, the first
    time), to fit in `room` columns; or hide it, with no `png` or no `room`."""
    from ...core.renderers import png_size

    found = parent.query(f"#{image_id}")
    image = found.first() if found else None
    if not room or png is None:
        if image is not None:
            image.display = False
        return
    if image is None:
        image = image_widget(parent.app.images, png, id=image_id)
        parent.mount(image)
    elif image.png is not png:
        from PIL import Image

        image.image = Image.open(io.BytesIO(png))
        image.png = png
    image.styles.width, image.styles.height = fit(*png_size(png), room)
    image.display = True
