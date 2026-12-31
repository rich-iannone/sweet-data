"""Run a demo's scenes against Sweet's viewer and capture the screen after each step.

A capture is plain data (it crosses a process boundary for "before" captures):

    {"id", "size", "fg", "bg", "shots": [{"time", "size", "lines", "images"?}], "steps": [...],
     "keys": [{"time", "label"}], "duration", "images"?, "browsers"?}

Each shot's `lines` are rows in Termshow's version 2 form, `[bg_spans, text_spans]`, with
`bg_spans` as `[col, len, color]` and `text_spans` as `[col, text, color, classes?]`. Its
`images` are the PNGs on screen (the table panel's table, say), each `{"image", "region",
"shown"}`: an index into the capture's `images` (base64 PNGs), where it is, and the
regions of it that aren't covered (by a toast, say). A step with a `browser` still has its
index in the capture's `browsers` (base64 PNGs of the HTML view's page, from headless Chrome).
Its `keys` are the keys the steps press, at their times, for the player's keycast: each key of
a `press`, a `type` of one character, and Cmd+V for a `paste`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib
import inspect
import json
import os
import tempfile
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rich.cells import get_character_cell_size
from rich.color import Color, blend_rgb
from rich.style import Style
from rich.terminal_theme import DEFAULT_TERMINAL_THEME
from textual import events

from ..keys import written

#: Recording time between keys of one step, per typed character, and on a captioned step
KEY_GAP = 0.45
TYPE_GAP = 0.07
HOLD = 2.5

#: Who an `agent` step's session calls come from
AGENT = "agent:claude"

#: The size of a `browser` step's window on the HTML view's page, in CSS pixels
BROWSER_SIZE = (1100, 700)

#: Characters in the player's embedded font (`unicode-range` in termshow.css). Others are
#: drawn from a fallback font, so each gets a span of its own and can't shift its neighbors.
FONT_RANGES = [
    (0x20, 0x7E), (0xA0, 0xFF), (0x2010, 0x2027), (0x2190, 0x219F), (0x2500, 0x257F),
    (0x2580, 0x259F), (0x25A0, 0x25C0), (0x2298, 0x2298), (0x2605, 0x2606), (0x2705, 0x2705),
    (0x2714, 0x2714), (0x2716, 0x2716), (0x2718, 0x2718), (0x26A0, 0x26A0),
]  # fmt: skip


def in_font(ch: str) -> bool:
    code = ord(ch[0])
    return any(lo <= code <= hi for lo, hi in FONT_RANGES)


# -----------------------------------------------------------------------------
# Screens to rows
# -----------------------------------------------------------------------------


def _hex(color: Color | None, default: str) -> str:
    if color is None or color.is_default:
        return default
    return color.get_truecolor(DEFAULT_TERMINAL_THEME).hex


def _cell_style(style: Style, fg: str, bg: str) -> tuple[str, str, str]:
    """(fg, bg, classes) of a cell, resolved as Rich's SVG export does."""
    color, bgcolor = _hex(style.color, fg), _hex(style.bgcolor, bg)
    if style.reverse:
        color, bgcolor = bgcolor, color
    if style.dim:
        color = blend_rgb(Color.parse(color).triplet, Color.parse(bgcolor).triplet, 0.4).hex
    classes = " ".join(
        name
        for on, name in (
            (style.bold, "gd-tp-bold"),
            (style.italic, "gd-tp-italic"),
            (style.underline, "gd-tp-underline"),
            (style.strike, "gd-tp-strikethrough"),
        )
        if on
    )
    return color, bgcolor, classes


def screen_cells(app: Any) -> list[list[list[Any]]]:
    """The app's screen, including any screens under a modal, as rows of cells
    `[text, fg, bg, classes, width]`. A wide character is followed by a width-0 cell."""
    width, height = app.size
    fg = _hex(app.screen.rich_style.color, "#e0e0e0")
    bg = _hex(app.screen.rich_style.bgcolor, "#121212")
    update = app.screen._compositor.render_update(full=True, screen_stack=app._background_screens)
    rows = []
    for line in update.strips:
        cells: list[list[Any]] = []
        for strip in line:
            for text, style, control in strip:
                if control:
                    continue
                color, bgcolor, classes = _cell_style(style or Style.null(), fg, bg)
                for ch in text:
                    size = get_character_cell_size(ch)
                    if size == 0 and cells:
                        cells[-1][0] += ch
                        continue
                    cells.append([ch, color, bgcolor, classes, size])
                    if size == 2:
                        cells.append(["", color, bgcolor, classes, 0])
        cells = cells[:width]
        cells += [[" ", fg, bg, "", 1] for _ in range(width - len(cells))]
        rows.append(cells)
    return rows[:height]


def row_line(cells: list[list[Any]], screen_bg: str) -> list[list[list[Any]]]:
    """A row of cells as a Termshow line: `[bg_spans, text_spans]`.

    A full block (as in histograms) is drawn as background, so a bar has no seams."""
    cells = [
        [" ", fg, fg, "", 1] if ch == "█" else [ch, fg, bg, c, w] for ch, fg, bg, c, w in cells
    ]
    bg_spans: list[list[Any]] = []
    for col, (_, _, bg, _, _) in enumerate(cells):
        if bg == screen_bg:
            continue
        if bg_spans and bg_spans[-1][2] == bg and bg_spans[-1][0] + bg_spans[-1][1] == col:
            bg_spans[-1][1] += 1
        else:
            bg_spans.append([col, 1, bg])

    text_spans: list[list[Any]] = []
    run: list[Any] | None = None  # [col, text, fg, classes], open for more characters

    def close() -> None:
        nonlocal run
        if run is not None:
            run[1] = run[1].rstrip(" ")
            if run[1]:
                text_spans.append(run if run[3] else run[:3])
            run = None

    for col, (ch, fg, _, classes, size) in enumerate(cells):
        if size == 0:
            continue
        decorated = "underline" in classes or "strike" in classes
        if ch == " " and not decorated:
            if run is not None:
                run[1] += " "
            continue
        if size == 2 or not in_font(ch):
            close()
            text_spans.append([col, ch, fg, classes] if classes else [col, ch, fg])
            continue
        if run is None or run[2] != fg or run[3] != classes:
            close()
            run = [col, "", fg, classes]
        run[1] += ch
    close()
    return [bg_spans, text_spans]


def row_text(cells: list[list[Any]]) -> tuple[str, list[int]]:
    """A row's text, and the column of each character in it."""
    text, cols = "", []
    for col, cell in enumerate(cells):
        for ch in cell[0]:
            text += ch
            cols.append(col)
    return text, cols


# -----------------------------------------------------------------------------
# Highlights
# -----------------------------------------------------------------------------


def _region(x: int, y: int, width: int, height: int) -> dict[str, int] | None:
    if width <= 0 or height <= 0:
        return None
    return {"row": y, "col": x, "width": width, "height": height}


def _widget_region(app: Any, selector: str) -> dict[str, int] | None:
    """The part of a widget that's on screen (not what's scrolled out of its container)."""
    from textual.errors import NoWidget

    for screen in reversed(app.screen_stack):
        for widget in screen.query(selector):
            if not widget.display:
                continue
            try:
                geometry = screen.find_widget(widget)
            except NoWidget:
                continue
            visible = geometry.region.intersection(geometry.clip)
            if visible.area:
                return _region(*visible)
    return None


#: The widgets that show a PNG: the table panel's table, the rules panel's report, the plot
#: panel's plot, a plugin panel's image, and the table designer's table
IMAGES = "#table-image, #rules-image, #plot-image, #panel-image, #designer-image"


def _images(app: Any, pngs: dict[str, int]) -> list[dict[str, Any]]:
    """The PNGs on screen (`IMAGES`, where the viewer shows images), for the page to show
    over the half cells they're drawn in here: each one's index in `pngs` (base64 PNGs, in
    the order first seen), its region, and the runs of cells of it that are on top (not
    under a toast, or the bottom of the screen's key menu)."""
    from textual.errors import NoWidget

    top = app.screen
    out = []
    for screen in app.screen_stack:
        for widget in screen.query(IMAGES):
            png = getattr(widget, "png", None)
            if not png or not widget.display:
                continue
            try:
                geometry = screen.find_widget(widget)
            except NoWidget:
                continue
            region = geometry.region
            visible = region.intersection(geometry.clip)
            runs = []
            for y in range(visible.y, visible.bottom):
                start = None
                for x in range(visible.x, visible.right + 1):
                    on_top = x < visible.right and _on_top(top, screen, widget, x, y)
                    if on_top and start is None:
                        start = x
                    elif not on_top and start is not None:
                        runs.append((start, y, x - start))
                        start = None
            if runs:
                index = pngs.setdefault(base64.b64encode(png).decode("ascii"), len(pngs))
                out.append({"image": index, "region": _region(*region), "shown": _merged(runs)})
    return out


def _merged(runs: list[tuple[int, int, int]]) -> list[dict[str, int]]:
    """Runs of cells (x, y, width), a row high each, as regions: a run just like the one in
    the row above joins it."""
    out: list[dict[str, int]] = []
    for x, y, width in runs:
        last = out[-1] if out else None
        if last and (last["col"], last["width"], last["row"] + last["height"]) == (x, width, y):
            last["height"] += 1
        else:
            out.append({"row": y, "col": x, "width": width, "height": 1})
    return out


def _on_top(top: Any, screen: Any, widget: Any, x: int, y: int) -> bool:
    """Whether cell (x, y) of `widget` (on `screen`) shows: on the screen on top, or under
    one with no background there (a modal's see-through part)."""
    from textual.errors import NoWidget

    try:
        if screen.get_widget_at(x, y)[0] is not widget:
            return False
        return top is screen or (top.get_widget_at(x, y)[0] is top and top.styles.background.a == 0)
    except NoWidget:
        return False


def _column_region(app: Any, name: str) -> dict[str, int] | None:
    """Where a column of the grid is on screen, header to last visible row."""
    from sweet.ui.viewer.data_view import HEADER_LINES, DataView

    grids = list(app.screen.query(DataView))
    grid = grids[0] if grids else None
    if grid is None or name not in grid.columns:
        return None
    i = grid.columns.index(name)
    area = grid.scrollable_content_region  # Without the scrollbars
    left = area.x + grid.gutter_width
    start = left + grid._offsets[i] - int(grid.scroll_x)
    x0, x1 = max(start, left), min(start + grid._widths[i], area.right)
    rows = HEADER_LINES + max(grid.total_rows - int(grid.scroll_y), 0)
    return _region(x0, area.y, x1 - x0, min(rows, area.height))


def _match_region(cells: list[list[list[Any]]], pattern: str) -> dict[str, int] | None:
    regex = re.compile(pattern)
    for y, row in enumerate(cells):
        text, cols = row_text(row)
        found = regex.search(text)
        if found and found.group(0):
            start, end = found.span()
            last = cols[end - 1]
            return _region(cols[start], y, last - cols[start] + max(row[last][4], 1), 1)
    return None


def resolve_highlights(app: Any, cells: list, spec: Any) -> list[dict[str, Any]]:
    """Highlights for a step, as regions on the screen just captured.

    A highlight is a CSS selector, or a mapping with one of `selector`, `column` (a column
    of the grid), `match` (a regular expression over the screen's text), or `region`
    (`[col, row, width, height]`), and optionally `label`, `style`, and `color`."""
    items = spec if isinstance(spec, list) else [spec] if spec else []
    found = []
    for item in items:
        item = {"selector": item} if isinstance(item, str) else dict(item)
        try:
            if "selector" in item:
                region = _widget_region(app, item["selector"])
            elif "column" in item:
                region = _column_region(app, item["column"])
            elif "match" in item:
                region = _match_region(cells, item["match"])
            else:
                region = _region(*item["region"])
        except Exception as e:  # An older checkout ("before") may lack what's asked for
            print(f"  highlight {item}: {e!r}", file=sys.stderr)
            region = None
        if region is None:
            continue
        found.append(
            {"region": region, **{k: item[k] for k in ("label", "style", "color") if k in item}}
        )
    return found


# -----------------------------------------------------------------------------
# Running scenes
# -----------------------------------------------------------------------------


async def settle(pilot: Any, seconds: float = 0.3) -> None:
    """Let background work (row counts, column stats) finish, with steady cursors."""
    from textual.worker import WorkerCancelled

    await pilot.pause(seconds)
    # (A DirectoryTree's "_loader" worker waits for folders to open until it's unmounted;
    # and given no workers, wait_for_complete waits for all of them)
    workers = [w for w in pilot.app.workers if w.group != "_loader"]
    try:
        if workers:
            await pilot.app.workers.wait_for_complete(workers)
    except WorkerCancelled:
        pass
    for widget in pilot.app.screen.query("Input, TextArea"):
        widget.cursor_blink = False
    await pilot.pause(0.05)


def _grid_state(app: Any) -> tuple:
    grid, view = app.grid, app.view
    return (id(view), view and view.version, grid.cursor_row, int(grid.scroll_y))


async def rows_shown(app: Any, since: tuple, timeout: float = 120) -> None:
    """Wait until the grid has moved (or changed its view) from `since`, a `_grid_state`,
    and the rows on its screen, the cursor's among them, are loaded."""
    from sweet.ui.viewer.data_view import HEADER_LINES

    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        grid, view = app.grid, app.view
        if view is not None and grid.total_rows and _grid_state(app) != since:
            top = int(grid.scroll_y)
            bottom = min(top + grid._viewport.height - HEADER_LINES, grid.total_rows) - 1
            if (
                top <= grid.cursor_row <= bottom
                and view.row(top) is not None
                and view.row(bottom) is not None
            ):
                return
        await asyncio.sleep(0.002)
    raise TimeoutError(f"the rows took over {timeout:.0f}s to load")


def _keys(value: Any) -> list[str]:
    return value.split() if isinstance(value, str) else list(value)


#: Until the HTML view's page has its parts. With a click, the page's first parts are
#: clicked on, and it waits for the parts after (the click moves the viewer's cursor, and
#: the viewer sends the page where it went)
PAGE_READY = "document.documentElement.dataset.ready === '1'"
PAGE_CLICKED = """(() => {
  const root = document.documentElement;
  if (root.dataset.ready !== '1') return false;
  if (window.sweetClicked) return true;
  const target = document.querySelector(%s);
  if (!target) return false;
  window.sweetClicked = true;
  root.dataset.ready = '0';
  target.click();
  return false;
})()"""
#: With `run`, what a person does on the page (the body of an async function, with
#: `sweet`'s helpers: `dblclick(selector)`, `click(selector)`, `shiftclick(selector)`,
#: `drag(from, to)` (selectors), `type(selector, text)`, `key(selector, key, mods)` (mods
#: like `{metaKey: true}`), `paste(text)`, `copy()` (what the browser's copy put on a
#: clipboard of its own), `board(copied)` (a box on the page showing it), `submit(selector)`,
#: `until(selector)`, and `wait(ms)`), once it has its parts; the page is shot when it's
#: done. `confirm()` says yes. (A selector that never shows ends it: "before", say, where the
#: page couldn't.) The system's clipboard is never written: the page's `navigator.clipboard`
#: refuses.
PAGE_RUN = """(() => {
  const root = document.documentElement;
  if (window.sweetRun === undefined) {
    if (root.dataset.ready !== '1') return false;
    window.sweetRun = 'running';
    window.confirm = () => true;
    if (navigator.clipboard) {
      const refuse = () => Promise.reject(new Error('No clipboard in a demo'));
      for (const name of ['write', 'writeText', 'read', 'readText']) {
        Object.defineProperty(navigator.clipboard, name, {value: refuse});
      }
    }
    const wait = (ms) => new Promise((done) => setTimeout(done, ms));
    const until = async (selector) => {
      for (let i = 0; i < 60; i++) {
        const found = document.querySelector(selector);
        if (found) return found;
        await wait(50);
      }
      throw new Error(`No ${selector} on the page`);
    };
    const sweet = {
      wait, until,
      click: async (selector) => (await until(selector)).click(),
      dblclick: async (selector) => {
        const target = await until(selector);
        target.click();
        target.click();
        target.dispatchEvent(new MouseEvent('dblclick', {bubbles: true}));
      },
      type: async (selector, text) => {
        const field = await until(selector);
        field.focus();
        field.value = text;
        field.dispatchEvent(new Event('input', {bubbles: true}));
      },
      key: async (selector, key, mods) => (await until(selector)).dispatchEvent(
        new KeyboardEvent('keydown', {key, bubbles: true, ...mods})),
      submit: async (selector) => (await until(selector)).requestSubmit(),
      shiftclick: async (selector) => {
        const target = await until(selector);
        const how = {bubbles: true, shiftKey: true, button: 0};
        target.dispatchEvent(new MouseEvent('mousedown', how));
        target.dispatchEvent(new MouseEvent('mouseup', how));
        target.dispatchEvent(new MouseEvent('click', how));
      },
      // (Pressed on one cell, moved over the other with the button down, and let go there)
      drag: async (from, to) => {
        const start = await until(from), end = await until(to);
        start.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, button: 0, buttons: 1}));
        end.dispatchEvent(new MouseEvent('mouseover', {bubbles: true, buttons: 1}));
        await wait(400);
        end.dispatchEvent(new MouseEvent('mouseup', {bubbles: true, button: 0}));
        end.dispatchEvent(new MouseEvent('click', {bubbles: true, button: 0}));
      },
      paste: async (text) => {
        const data = new DataTransfer();
        data.setData('text/plain', text);
        document.body.dispatchEvent(
          new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true}));
      },
      copy: async () => {
        const data = new DataTransfer();
        document.body.dispatchEvent(
          new ClipboardEvent('copy', {clipboardData: data, bubbles: true, cancelable: true}));
        return {text: data.getData('text/plain'), html: data.getData('text/html')};
      },
      board: (copied) => {
        const box = document.createElement('aside');
        box.style.cssText = 'position: fixed; right: 14px; bottom: 14px; z-index: 9; ' +
          'max-width: 44%%; padding: 8px 12px; font: 12px/1.4 ui-monospace, monospace; ' +
          'background: #fffbe8; color: #222; border: 1px solid #d8c27a; border-radius: 6px; ' +
          'box-shadow: 0 2px 10px rgba(0, 0, 0, 0.18)';
        const part = (label, node) => {
          const title = document.createElement('div');
          title.style.cssText = 'font-weight: bold; margin: 4px 0 2px';
          title.textContent = label;
          box.append(title, node);
        };
        const plain = document.createElement('pre');
        plain.style.cssText = 'margin: 0; tab-size: 10; white-space: pre';
        plain.textContent = copied.text || '(nothing)';
        part('On the clipboard, as text/plain (tabs between cells)', plain);
        const html = document.createElement('div');
        if (copied.html) {
          html.innerHTML = copied.html;
          for (const cell of html.querySelectorAll('td')) {
            cell.style.cssText = 'border: 1px solid #b9b9b9; padding: 1px 6px';
          }
          const table = html.querySelector('table');
          if (table) table.style.borderCollapse = 'collapse';
        } else {
          html.textContent = '(nothing)';
        }
        part('and as text/html (a table, as a spreadsheet reads it)', html);
        document.body.append(box);
      },
    };
    (async () => { %s })().catch(() => {}).then(() => { window.sweetRun = 'done'; });
    return false;
  }
  return window.sweetRun === 'done';
})()"""


def browser_shot(url: str, spec: dict[str, Any]) -> bytes:
    """The HTML view's page at `url`, in headless Chrome (nokap), as a PNG at twice its size.
    `spec` may have `click` (a CSS selector on the page, clicked once it has its parts),
    `run` (what a person does on the page: see `PAGE_RUN`), `size` ([width, height]),
    `scheme` ("light" or "dark"), `delay` (seconds), and `window` (true: only what's in the
    window, not the whole page, which is longer). (And `did`, for the still: what was done
    there, "a double-click on a cell", say)"""
    import nokap

    width, height = spec.get("size", BROWSER_SIZE)
    click, run = spec.get("click"), spec.get("run")
    wait = PAGE_CLICKED % json.dumps(click) if click else PAGE_READY
    if run:
        wait = PAGE_RUN % run
    with tempfile.TemporaryDirectory(prefix="sweet-demo-page-") as tmp:
        file = Path(tmp) / "page.png"
        nokap.webshot(
            url,
            file,
            vwidth=width,
            vheight=height,
            zoom=2,
            wait_js=wait,
            delay=spec.get("delay", 0.8 if click or run else 0.3),
            color_scheme=spec.get("scheme", "light"),
            cliprect=(0, 0, width, height) if spec.get("window") else None,
        )
        return file.read_bytes()


@contextlib.contextmanager
def plugins_installed(folders: list[str], workdir: Path) -> Iterator[None]:
    """A scene's `plugins` (package folders in the working directory, each with its
    pyproject.toml and its module under src/), installed as `pip install -e` would: each
    one's src on sys.path, with a dist-info (see `plugin_paths`), so Sweet finds them as it
    starts. They're gone after the scene. (A Sweet without plugins, recording "before",
    doesn't look for them.)"""
    paths = plugin_paths(folders, workdir)
    sys.path[:0] = paths
    importlib.invalidate_caches()
    _forget_plugins()
    try:
        yield
    finally:
        for path in paths:
            sys.path.remove(path)
        _forget_plugins()
        importlib.invalidate_caches()


def plugin_paths(folders: list[str], workdir: Path) -> list[str]:
    """The src of each of `folders` (plugins' package folders in the working directory), to
    put on a Python's path, each given a dist-info of the package's name, version, needs,
    and entry points, as `pip install -e` would."""
    import tomllib

    paths = []
    for folder in folders:
        project = tomllib.loads((workdir / folder / "pyproject.toml").read_text())["project"]
        src = workdir / folder / "src"
        name, version = project["name"], project["version"]
        info = src / f"{re.sub(r'[-_.]+', '_', name).lower()}-{version}.dist-info"
        info.mkdir(exist_ok=True)
        needs = "".join(f"Requires-Dist: {r}\n" for r in project.get("dependencies", []))
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{needs}"
        )
        (info / "entry_points.txt").write_text(
            "".join(
                f"[{group}]\n" + "".join(f"{key} = {target}\n" for key, target in points.items())
                for group, points in project.get("entry-points", {}).items()
            )
        )
        paths.append(str(src))
    return paths


def _forget_plugins() -> None:
    """Have Sweet find the plugins again, at its next registry read."""
    try:
        from sweet.core import plugins
    except ImportError:
        return  # (An older Sweet, recording "before", has none)
    plugins.reset()


@contextlib.contextmanager
def environment(changes: dict[str, Any]) -> Iterator[None]:
    """A scene's `env`: environment variables set (or, given null, unset) while it records,
    and put back after it."""
    was = {name: os.environ.get(name) for name in changes}
    try:
        for name, value in changes.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        yield
    finally:
        for name, value in was.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


async def run_scene(scene: dict[str, Any], workdir: Path) -> dict[str, Any]:
    with plugins_installed(scene.get("plugins", []), workdir), environment(scene.get("env", {})):
        return await _record(scene, workdir)


async def _record(scene: dict[str, Any], workdir: Path) -> dict[str, Any]:
    from sweet.ui.viewer import ViewerApp

    size = tuple(scene.get("size", (100, 30)))
    # As typed in the working directory (the viewer reads them once it's there), so a step
    # or the code naming a file says `teams.csv`, not the recording's temporary folder
    targets = list(scene.get("open", []))
    app = ViewerApp(targets)
    app.system_clipboard = False  # Recording never reads or writes the real clipboard
    if scene.get("images"):
        app.images = scene["images"]  # (As the terminal said; an older viewer ignores it)
    if scene.get("rules"):
        app.rules_file = str(workdir / scene["rules"])  # (As `--rules`; an older one ignores it)
    # Nor opens a browser: `B` starts the HTML view, and a `browser` step shoots its page
    app.open_browser = lambda url: True
    pngs: dict[str, int] = {}
    browsers: list[str] = []
    shots: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    presses: list[dict[str, Any]] = []  # (The keycast's keys)
    t = 0.0
    previous = os.getcwd()
    os.chdir(workdir)  # The top bar shows paths relative to the working directory
    try:
        async with app.run_test(size=size, notifications=True) as pilot:
            await settle(pilot)
            fg = _hex(app.screen.rich_style.color, "#e0e0e0")
            bg = _hex(app.screen.rich_style.bgcolor, "#121212")

            def shot() -> list:
                cells = screen_cells(app)
                shots.append(
                    {
                        "time": round(t, 3),
                        "size": list(app.size),
                        "lines": [row_line(row, bg) for row in cells],
                    }
                )
                if pngs or any(screen.query(IMAGES) for screen in app.screen_stack):
                    shots[-1]["images"] = _images(app, pngs)
                return cells

            for key in _keys(scene.get("setup", [])):
                await pilot.press(key)
                await settle(pilot, 0.1)
            cells = shot()
            t += scene.get("intro", 1.5)

            for step in scene.get("steps", []):
                # A toast lasts about as long as a step shows, not as long as recording takes
                if not step.get("keep_toasts"):
                    app.clear_notifications()
                start, keys, calls = t, [], []
                took = 0.0 if step.get("timed") else None  # (Real seconds, for the rows)
                if "resize" in step:
                    await pilot.resize_terminal(*step["resize"])
                    await settle(pilot)
                    cells = shot()
                if "press" in step:
                    for n, key in enumerate(_keys(step["press"])):
                        if n:
                            t += scene.get("key_gap", KEY_GAP)
                        if took is None:
                            await pilot.press(key)
                        else:
                            # (Pilot waits for the app to be idle, which includes loading
                            # the rows past the screen, so the rows are watched alongside)
                            since, began = _grid_state(app), time.perf_counter()
                            pressed = asyncio.create_task(pilot.press(key))
                            await rows_shown(app, since)
                            took += time.perf_counter() - began
                            await pressed
                        await settle(pilot, 0.1)
                        keys.append(written(key))
                        presses.append({"time": round(t, 3), "label": keys[-1]})
                        cells = shot()
                if "type" in step:
                    # (As Termshow's keycast has it: a key for one character, not for text)
                    if len(step["type"]) == 1:
                        label = written("space" if step["type"] == " " else step["type"])
                        presses.append({"time": round(t, 3), "label": label})
                    for ch in step["type"]:
                        await pilot.press("space" if ch == " " else ch)
                        await pilot.pause()
                        t += TYPE_GAP
                        cells = shot()
                    await settle(pilot, 0.1)
                    cells = shot()
                if "paste" in step:
                    # As the terminal delivers Cmd+V (a bracketed paste)
                    app.post_message(events.Paste(step["paste"]))
                    await settle(pilot)
                    keys.append("Cmd+V")
                    presses.append({"time": round(t, 3), "label": "Cmd+V"})
                    cells = shot()
                if "click" in step:
                    await pilot.click(step["click"])
                    await settle(pilot)
                    cells = shot()
                for n, call in enumerate(step.get("agent", [])):
                    # What an agent does over MCP, as calls on the viewer's session
                    if n:
                        t += KEY_GAP
                    ((method, args),) = call.items()
                    done = getattr(app.session, method)(**{"author": AGENT, **(args or {})})
                    if inspect.isawaitable(done):
                        await done  # (The table as a PNG, say)
                    await settle(pilot)
                    calls.append(method)
                    cells = shot()
                if step.get("wait"):
                    await settle(pilot, step["wait"])
                    cells = shot()
                browser = None
                if step.get("browser"):
                    # The HTML view's page, beside the terminal in the step's still
                    if getattr(app, "html_view", None) is None:
                        raise ValueError("A browser step needs the HTML view: press B first")
                    spec = step["browser"] if isinstance(step["browser"], dict) else {}
                    png = await asyncio.to_thread(browser_shot, app.html_view.url, spec)
                    browser = {
                        "image": len(browsers),
                        "width": spec.get("size", BROWSER_SIZE)[0],
                        "clicked": spec.get("click"),
                        "did": spec.get("did"),
                    }
                    browsers.append(base64.b64encode(png).decode("ascii"))
                    await settle(pilot)
                    cells = shot()
                caption = step.get("caption")
                hold = step.get("hold", HOLD if caption else 1.0)
                steps.append(
                    {
                        "time": round(start, 3),
                        "shown": round(t, 3),
                        "hold": hold,
                        "shot": len(shots) - 1,
                        "keys": keys,
                        "calls": calls,
                        "caption": caption,
                        "still": step.get("still", caption is not None),
                        "compare": step.get("compare", True),
                        "took": None if took is None else round(took, 3),
                        "highlights": resolve_highlights(app, cells, step.get("highlight")),
                        "browser": browser,
                    }
                )
                t += hold
    finally:
        os.chdir(previous)
    return {
        "id": scene["id"],
        "size": list(size),
        "fg": fg,
        "bg": bg,
        "duration": round(t, 3),
        "shots": shots,
        "steps": steps,
        "keys": presses,
        **({"images": list(pngs)} if pngs else {}),
        **({"browsers": browsers} if browsers else {}),
    }
