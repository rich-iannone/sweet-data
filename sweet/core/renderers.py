"""Renderers: what a table (or a plot) is made into, on a screen or in a file.

Each `Renderer` makes a GT table into one form: text (gridwell's box drawing), HTML (Great
Tables'), a PNG or PDF (its HTML drawn in a headless browser, with nokap), or a document
(Word, PowerPoint, Excel, RTF, Typst, LaTeX, or SVG, through gridwell). They're registered
in `RENDERERS`, each with the suffixes it saves as:

    render(table, "png")          # The PNG's bytes (for the viewer's table panel, say)
    save_table(table, "t.docx")   # The renderer for .docx saves it
    renderer_for("t.pdf").python  # How a Python script saves it

Some draw a plot's figure (see `sweet.core.plots`) too: text (in braille), SVG, HTML (the
SVG in a page), and a PNG or PDF (the SVG drawn in the browser). `render(figure, "png")`
and `save_plot(figure, "p.svg")` ask the same registry.

The viewer's table and plot panels, the `table` tool, and saved tables and plots all ask
the registry, so a table (or a plot) looks the same wherever it's shown. A PNG or PDF needs
Chrome or Chromium: nokap finds one that's installed, or `sweet install-chrome` downloads
one for it (`missing` says when there's none).
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .registry import Registry
from .steps import StepError

#: What to say when there's no browser for a PNG or PDF
NO_CHROME = (
    "A PNG or PDF of the table needs Chrome or Chromium: install one, or run "
    "`sweet install-chrome` to download one for Sweet"
)


class RenderError(StepError):
    """A table couldn't be rendered (or saved) in a form: there's no browser, say."""


@dataclass(frozen=True)
class Renderer:
    """One form a table is made into.

    Attributes:
        name: The form's name ("png", "word", ...).
        suffixes: The files it saves, by suffix (lowercase, with the dot).
        save: Saves a GT table at a path.
        python: How a Python script saves `table` at `{path}` (a string literal).
        imports: What that line needs imported.
        render: Makes a GT table into the form in memory (text, HTML, or a file's bytes),
            with options of its own (text's `width`, say), if it can.
        needs: Says what's missing for it to render here (None when nothing is).
        browser: Whether it's drawn in a browser: slow (a third of a second, or seconds for
            the first), so the viewer draws it in a thread.
        draw: Makes a plot's `Figure` into the form (text, SVG, or a file's bytes), with
            options of its own (text's `width` and `height`), if it can.
    """

    name: str
    suffixes: tuple[str, ...]
    save: Callable[[Any, Path], None]
    python: str
    imports: tuple[str, ...] = ()
    render: Callable[..., str | bytes] | None = None
    needs: Callable[[], str | None] = lambda: None
    browser: bool = False
    draw: Callable[..., str | bytes] | None = None


RENDERERS: Registry[Renderer] = Registry("renderer")


def renderer_for(path: str | Path) -> Renderer | None:
    """The renderer that saves a file at `path`, by its suffix (None for none)."""
    suffix = Path(str(path)).suffix.lower()
    found = RENDERERS.find(lambda _, renderer: suffix in renderer.suffixes)
    return found[1] if found else None


def table_suffixes() -> list[str]:
    """Each suffix a table can be saved as."""
    return [suffix for name in RENDERERS for suffix in RENDERERS.get(name).suffixes]


def render(table: Any, form: str, **options: Any) -> str | bytes:
    """`table` (a GT table, or a plot's `Figure`) made into `form` (a renderer's name) in
    memory.

    Raises:
        RenderError: When it can't be (there's no browser for a PNG, say).
    """
    from .plots import Figure

    renderer = RENDERERS.get(form)
    plot = isinstance(table, Figure)
    if plot and renderer.draw is None:
        raise RenderError(f"A plot isn't drawn as {form}")
    if not plot and renderer.render is None:
        raise RenderError(f"A table is saved as {form}, not made into it in memory")
    problem = renderer.needs()
    if problem:
        raise RenderError(_of_plot(problem) if plot else problem)
    return renderer.draw(table, **options) if plot else renderer.render(table, **options)


def missing(form: str) -> str | None:
    """What's missing for a table to be made into `form` here, if anything."""
    return RENDERERS.get(form).needs()


def plot_suffixes() -> list[str]:
    """Each suffix a plot can be saved as."""
    return [
        suffix
        for name in RENDERERS
        if RENDERERS.get(name).draw is not None
        for suffix in RENDERERS.get(name).suffixes
    ]


def is_plot_path(path: str | Path) -> bool:
    """Whether a file at `path` is a plot's, by its suffix."""
    return Path(str(path)).suffix.lower() in plot_suffixes()


def save_plot(figure: Any, path: str | Path) -> Path:
    """Save a plot's `Figure` at `path`, as its suffix says: .txt (in braille), .svg, .html,
    .png, or .pdf.

    Raises:
        StepError: If it's saved as none of those (a RenderError if there's no browser for
            a PNG or PDF).
    """
    path = Path(path)
    renderer = renderer_for(path)
    if renderer is None or renderer.draw is None:
        raise StepError(
            f"A plot is saved as {', '.join(plot_suffixes())}, "
            f"not {path.suffix.lower() or 'a file without a suffix'}"
        )
    drawn = render(figure, renderer.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(drawn, bytes):
        path.write_bytes(drawn)
    else:
        path.write_text(drawn if drawn.endswith("\n") else drawn + "\n", encoding="utf-8")
    return path


def save_table(table: Any, path: str | Path) -> Path:
    """Save a GT table at `path`, as its suffix says (see `RENDERERS`)."""
    path = Path(path)
    renderer = renderer_for(path)
    if renderer is None:
        raise StepError(
            f"A table is saved as {', '.join(table_suffixes())}, "
            f"not {path.suffix.lower() or 'a file without a suffix'}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    renderer.save(table, path)
    return path


# -----------------------------------------------------------------------------
# Text
# -----------------------------------------------------------------------------


def table_text(table: Any, *, width: int | None = None, color: bool = False) -> str:
    """The table drawn in text (with box drawing), at most `width` columns wide. With
    `color`, cells have their fills (a `color` step's, or `stripe`'s) as well as their text
    colors."""
    import gridwell

    options: dict[str, Any] = {"color": color, "background_colors": color}
    if width:
        options["max_width"] = width
    text = gridwell.Table.from_gt(table).render_ansi(**options).rstrip("\n")
    return _readable(text) if color else text


_SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _readable(text: str) -> str:
    """Give a fill with no text color of its own (`style fill 'lightyellow'`, say) black or
    white text, whichever reads on it: else it's the terminal's, which may not."""
    out, at, fg = [], 0, False
    for m in _SGR.finditer(text):
        out.append(text[at : m.start()])
        at = m.end()
        codes = m.group(1)
        if codes in ("", "0", "39"):
            fg = False
        elif codes.startswith("38;") or re.fullmatch(r"3[0-7]|9[0-7]", codes):
            fg = True
        out.append(m.group(0))
        fill = re.fullmatch(r"48;2;(\d+);(\d+);(\d+)", codes)
        if fill and not fg and not re.match(r"\x1b\[38;", text[at:]):
            r, g, b = (int(n) for n in fill.groups())
            light = 0.299 * r + 0.587 * g + 0.114 * b > 140
            out.append("\x1b[38;2;0;0;0m" if light else "\x1b[38;2;255;255;255m")
            fg = True
    out.append(text[at:])
    return "".join(out)


def _gridwell_save(table: Any, path: Path) -> None:
    import gridwell

    gridwell.Table.from_gt(table).save(str(path))


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------


def _html(table: Any) -> str:
    return table.as_raw_html(make_page=True)


def _html_save(table: Any, path: Path) -> None:
    path.write_text(_html(table), encoding="utf-8")


# -----------------------------------------------------------------------------
# PNG and PDF, in a browser
# -----------------------------------------------------------------------------

#: One render at a time: nokap's browser, which every render shares, takes one at a time
_BROWSER = threading.Lock()

#: Chrome's switch to draw text's edges in gray. On Linux it draws them in color, for the red,
#: green, and blue of an LCD's pixels, which shows when the image is scaled or seen on another
#: screen (macOS draws them gray)
GRAY_TEXT = "--disable-lcd-text"
_gray = False


@contextmanager
def _browser() -> Iterator[None]:
    """The browser, to render in, one render at a time, drawing text in gray (see GRAY_TEXT).

    nokap starts its browser with the switches in NOKAP_CHROME_ARGS, for every render that
    shares it: Great Tables' (a table's `gtsave`) as well as Sweet's own.
    """
    global _gray
    import nokap

    with _BROWSER:
        if not _gray:
            _gray = True
            switches = os.environ.get("NOKAP_CHROME_ARGS", "")
            if GRAY_TEXT not in switches.split():
                os.environ["NOKAP_CHROME_ARGS"] = f"{switches} {GRAY_TEXT}".strip()
                nokap.close()  # (A browser started without it starts again, with it)
        yield


def _no_chrome() -> str | None:
    import nokap

    try:
        nokap.find_chrome()
    except nokap.ChromeNotFoundError:
        return NO_CHROME
    return None


def _browser_save(table: Any, path: Path) -> None:
    """Save the table as GT's `gtsave` does (a PNG at twice the size, or a PDF), as the
    published table looks: its light colors, even where the terminal's are dark."""
    import nokap

    problem = _no_chrome()
    if problem:
        raise RenderError(problem)
    with _browser():
        try:
            table.gtsave(str(path))
        except nokap.ChromeNotFoundError as e:
            raise RenderError(NO_CHROME) from e
        except nokap.NokapError as e:
            raise RenderError(f"The browser couldn't draw the table: {e}") from e


def _browser_render(suffix: str) -> Callable[[Any], bytes]:
    def render(table: Any) -> bytes:
        with tempfile.TemporaryDirectory(prefix="sweet-table-") as folder:
            path = Path(folder) / f"table{suffix}"
            _browser_save(table, path)
            return path.read_bytes()

    return render


def _of_plot(problem: str) -> str:
    return problem.replace("of the table", "of the plot")


def _browser_draw(suffix: str) -> Callable[[Any], bytes]:
    """Draws a figure's SVG in the browser: a PNG at twice its size, or a PDF of it."""

    def draw(figure: Any) -> bytes:
        import nokap

        from .plots import page

        options = {"zoom": 2} if suffix == ".png" else {}
        with tempfile.TemporaryDirectory(prefix="sweet-plot-") as folder:
            path = Path(folder) / f"plot{suffix}"
            with _browser():
                try:
                    nokap.from_html(page(figure), path, selector="svg", base_url=None, **options)
                except nokap.ChromeNotFoundError as e:
                    raise RenderError(_of_plot(NO_CHROME)) from e
                except nokap.NokapError as e:
                    raise RenderError(f"The browser couldn't draw the plot: {e}") from e
            return path.read_bytes()

    return draw


def svg_png(svg: str) -> bytes:
    """An SVG drawn in the browser, as a PNG at twice its size (a plugin's panel's image,
    say), on white.

    Raises:
        RenderError: If there's no browser, or it couldn't draw the SVG.
    """
    import nokap

    problem = _no_chrome()
    if problem:
        raise RenderError(problem.replace("of the table", "of the image"))
    page = (
        '<!doctype html>\n<html><head><meta charset="utf-8"></head>\n'
        f'<body style="margin:0;background:#ffffff">\n{svg}\n</body></html>\n'
    )
    with tempfile.TemporaryDirectory(prefix="sweet-image-") as folder:
        path = Path(folder) / "image.png"
        with _browser():
            try:
                nokap.from_html(page, path, selector="svg", base_url=None, zoom=2)
            except nokap.ChromeNotFoundError as e:
                raise RenderError(NO_CHROME.replace("of the table", "of the image")) from e
            except nokap.NokapError as e:
                raise RenderError(f"The browser couldn't draw the image: {e}") from e
        return path.read_bytes()


def _drawn(name: str) -> Callable[..., str]:
    def draw(figure: Any, **options: Any) -> str:
        from . import plots

        return plots.DRAWN[name](figure, **options)

    return draw


def png_size(data: bytes) -> tuple[int, int]:
    """A PNG's width and height, in pixels (from its header)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("That isn't a PNG")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


# -----------------------------------------------------------------------------
# The registered forms, in the order they're listed
# -----------------------------------------------------------------------------

_GRIDWELL = ("import gridwell",)
_GRIDWELL_SAVE = "gridwell.Table.from_gt(table).save({path})"

for _renderer in (
    Renderer(
        "html",
        (".html", ".htm"),
        _html_save,
        "table.write_raw_html({path}, make_page=True)",
        render=_html,
        draw=_drawn("html"),
    ),
    Renderer(
        "png",
        (".png",),
        _browser_save,
        "table.gtsave({path})",
        render=_browser_render(".png"),
        needs=_no_chrome,
        browser=True,
        draw=_browser_draw(".png"),
    ),
    Renderer(
        "pdf",
        (".pdf",),
        _browser_save,
        "table.gtsave({path})",
        render=_browser_render(".pdf"),
        needs=_no_chrome,
        browser=True,
        draw=_browser_draw(".pdf"),
    ),
    Renderer("word", (".docx",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("powerpoint", (".pptx",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("excel", (".xlsx",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("rtf", (".rtf",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("typst", (".typ",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("latex", (".tex",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL),
    Renderer("svg", (".svg",), _gridwell_save, _GRIDWELL_SAVE, _GRIDWELL, draw=_drawn("svg")),
    Renderer(
        "text",
        (".txt",),
        _gridwell_save,
        _GRIDWELL_SAVE,
        _GRIDWELL,
        table_text,
        draw=_drawn("text"),
    ),
):
    RENDERERS.register(_renderer.name, _renderer)
