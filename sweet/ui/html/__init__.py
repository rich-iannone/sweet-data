"""The HTML view: the viewer's session in a browser, following the viewer.

`B` in the viewer opens it: a page showing the sheet as the viewer does (the rows on its
screen and the ones after, the cursor, the selection, agents' highlights, a preview's
changes), the sheet's steps and the proposals waiting (each with its diff), and the table
its table steps make (as Great Tables' HTML). The page follows the viewer as it changes,
and a click on a cell, a column, or a sheet moves the viewer's cursor there (a shift-click
or a drag selects cells). A change made on the page is made as the viewer makes it, when
the viewer's in control: a cell's value (or the selected cells'), a paste, an undo, a line
of steps, a proposal accepted or rejected. A guest's viewer (`sweet attach`, `sweet web`)
opens one of its own, following it.

- `server.py`: the server (in the viewer's process, on 127.0.0.1) and the following.
- `parts.py`: the page's parts, as HTML.
- `page.py`: the page, its styles, and its script.
"""

from __future__ import annotations

import os
import sys
import webbrowser

from .server import HtmlView

__all__ = ["HtmlView", "can_open_browser", "open_browser"]


def can_open_browser() -> bool:
    """Whether there's a browser here to open: not over SSH (the browser is on the other
    machine), and not on Linux without a display (where the browser would be a text one,
    in the viewer's terminal)."""
    if any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def open_browser(url: str) -> bool:
    """Open `url` in the person's browser, if there's one here (see `can_open_browser`)."""
    if not can_open_browser():
        return False
    try:
        return bool(webbrowser.open(url, new=2))
    except Exception:  # (No browser it knows of, or it didn't start)
        return False
