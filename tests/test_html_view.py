"""The HTML view (sweet.ui.html): B opens it, its page follows the viewer, and a click on
it moves the viewer's cursor. (Its requests are made here as a browser makes them.)"""

import asyncio
import json
import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

import polars as pl
import pytest

from sweet.core.policy import PolicyError
from sweet.core.session import SessionError
from sweet.core.steps import Step
from sweet.core.text_form import parse_step
from sweet.ui import html
from sweet.ui.html import parts, server
from sweet.ui.viewer import ViewerApp

SIZE = (120, 32)


@pytest.fixture
def sales(tmp_path):
    df = pl.DataFrame(
        {
            "region": ["North", "South", "East", "West", "North", "South"] * 5,
            "units": list(range(10, 40)),
            "price": [1.5, 2.25, 3.0, None, 4.75, 5.5] * 5,
            "rep": ["<script>alert(1)</script>", "Bo", "Cy", "Di", "Ed", None] * 5,
        }
    )
    path = tmp_path / "sales.parquet"
    df.write_parquet(path)
    return path


@pytest.fixture
def opened(monkeypatch):
    """What the viewer asked the browser to open (in place of opening it)."""
    urls: list[str] = []
    monkeypatch.setattr(ViewerApp, "open_browser", lambda self, url: urls.append(url) or True)
    return urls


async def settle(pilot, seconds: float = 0.3):
    await pilot.pause(seconds)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause(0.05)


async def request(
    view,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    host: str | None = None,
    raw: tuple[str, ...] = (),
) -> tuple[int, dict[str, str], str]:
    """A request to the HTML view, as a browser makes it (with `raw`'s header lines after
    its headers): (status, headers, body)."""
    reader, writer = await asyncio.open_connection("127.0.0.1", view.port)
    head = {"Host": host or f"127.0.0.1:{view.port}", **(headers or {})}
    if body:
        head["Content-Length"] = str(len(body))
    lines = [f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in head.items()), *raw]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
    await writer.drain()
    data = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    top, _, text = data.partition(b"\r\n\r\n")
    status, *fields = top.decode("latin-1").split("\r\n")
    names = dict(f.split(": ", 1) for f in fields)
    return int(status.split()[1]), {k.lower(): v for k, v in names.items()}, text.decode()


async def goto(view, where: dict, *, token: str | None = None, origin: str | None = None):
    """A click on the page: its post to /goto."""
    return await request(
        view,
        "POST",
        "/goto",
        body=json.dumps(where).encode(),
        headers={
            "Origin": origin or f"http://127.0.0.1:{view.port}",
            "Content-Type": "application/json",
            "X-Sweet-Token": token or view.token,
        },
    )


class Page:
    """A page following the viewer: its stream of events, and the parts it has."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.parts: dict[str, str] = {}
        self.cursor = None
        self.title = None
        self.events: list[str] = []
        self._buffer = b""

    @classmethod
    async def open(cls, view, token: str | None = None) -> "Page":
        reader, writer = await asyncio.open_connection("127.0.0.1", view.port)
        writer.write(
            f"GET /events?token={token or view.token} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{view.port}\r\nAccept: text/event-stream\r\n\r\n".encode()
        )
        await writer.drain()
        page = cls(reader, writer)
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
        assert head.startswith(b"HTTP/1.1 200"), head
        assert b"text/event-stream" in head
        return page

    async def event(self, timeout: float = 5.0) -> tuple[str, dict]:
        while b"\n\n" not in self._buffer:
            chunk = await asyncio.wait_for(self.reader.read(65536), timeout)
            if not chunk:
                raise EOFError("The stream has ended")
            self._buffer += chunk
        block, self._buffer = self._buffer.split(b"\n\n", 1)
        lines = block.decode().split("\n")
        name = next((x[7:] for x in lines if x.startswith("event: ")), "")
        data = next((x[6:] for x in lines if x.startswith("data: ")), "")
        if not name:
            return await self.event(timeout)  # (`retry`, or a keep-alive)
        self.events.append(name)
        update = json.loads(data)
        if name == "update":
            self.parts.update(update["parts"])
            self.cursor, self.title = update["cursor"], update["title"]
        return name, update

    async def until(self, predicate, timeout: float = 8.0) -> None:
        """Take events until `predicate(page)` holds."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not predicate(self):
            if loop.time() > deadline:
                raise AssertionError(f"The page didn't get there: {self.parts.get('bar')}")
            await self.event(max(deadline - loop.time(), 0.1))

    def close(self) -> None:
        self.writer.close()


def table_panel(app) -> tuple[str, str, str]:
    """The table panel's title, hints, and table (or error), as text (as test_viewer's)."""
    panel = app.table_panel
    return tuple(
        str(panel.query_one(f"#table-{part}").render()) for part in ("title", "note", "text")
    )


def toasts(app) -> list[str]:
    return [str(n.message) for n in app._notifications]


async def open_view(pilot) -> "server.HtmlView":
    await pilot.press("B")
    await settle(pilot)
    assert pilot.app.html_view is not None and pilot.app.html_view.running
    return pilot.app.html_view


# -----------------------------------------------------------------------------
# Opening it
# -----------------------------------------------------------------------------


async def test_b_opens_the_page_in_the_browser(sales, opened):
    """B starts the server and opens a file that sends the browser on to the page: the
    link's token isn't on the browser's command line."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        assert len(opened) == 1 and opened[0].startswith("file://")
        launcher = Path(unquote(urlsplit(opened[0]).path))
        assert view.url in launcher.read_text() and launcher.stat().st_mode & 0o077 == 0
        assert any("Opened the HTML view" in t for t in toasts(app))
        status, headers, body = await request(view, "GET", f"/?token={view.token}")
        assert status == 200 and headers["content-type"].startswith("text/html")
        assert "script-src 'self'" in headers["content-security-policy"]
        assert headers["x-frame-options"] == "DENY" and headers["cache-control"] == "no-store"
        assert f'content="{view.token}"' in body and '<script src="/sweet.js"' in body
        status, headers, body = await request(view, "GET", "/sweet.js")
        assert status == 200 and "javascript" in headers["content-type"]
        assert "EventSource" in body
        await pilot.press("B")  # (Again: the same server, opened again)
        await settle(pilot)
        assert app.html_view is view and len(opened) == 2
    assert not launcher.exists()


async def test_over_ssh_it_says_where_the_page_is(sales, monkeypatch):
    """Over SSH there's no browser to open here: the viewer says the page's link, and how to
    forward its port."""
    tried = []
    monkeypatch.setattr(html.webbrowser, "open", lambda *a, **k: tried.append(a) or True)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.1 22")
    assert not html.can_open_browser() and not html.open_browser("http://example.com")
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        said = " ".join(toasts(app))
        assert view.url in said and f"ssh -L {view.port}:127.0.0.1:{view.port}" in said
        assert "rex forward open" in said
    assert tried == []


def test_a_linux_without_a_display_has_no_browser(monkeypatch):
    """(Where the browser would be a text one, in the viewer's own terminal.)"""
    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert not html.can_open_browser()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert html.can_open_browser()


async def test_the_port_can_be_chosen(sales, opened, monkeypatch):
    monkeypatch.setenv("SWEET_HTML_PORT", "not a port")
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("B")
        await settle(pilot)
        assert app.html_view is None and opened == []
        assert any("SWEET_HTML_PORT must be a port number" in t for t in toasts(app))
    monkeypatch.setenv("SWEET_HTML_PORT", "70000")
    with pytest.raises(ValueError):
        server.port_from_env()
    monkeypatch.setenv("SWEET_HTML_PORT", "0")
    assert server.port_from_env() == 0


async def test_agents_cant_open_it_or_move_the_cursor(sales, opened):
    """It's the person's browser, and their cursor: an agent points with highlights."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        with pytest.raises(PolicyError):
            app.session.command("view.html", author="agent:x")
        with pytest.raises(PolicyError):
            app.session.goto(app.sheet, row=3, author="agent:x")
        await settle(pilot)
        assert opened == [] and app.html_view is None
        app.session.goto(app.sheet, row=3, column="price")
        await settle(pilot)
        assert (app.grid.cursor_row, app.grid.current_column) == (3, "price")
        with pytest.raises(SessionError, match="Unknown column"):
            app.session.goto(app.sheet, column="__sweet_row")


# -----------------------------------------------------------------------------
# Requests
# -----------------------------------------------------------------------------


async def test_requests_need_the_token_this_machine_and_the_page(sales, opened):
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        status, _, body = await request(view, "GET", "/?token=wrong")
        assert status == 403 and "press B in it for a new one" in body
        assert (await request(view, "GET", "/"))[0] == 403
        assert (await request(view, "GET", "/events?token=wrong"))[0] == 403
        # (A web page whose name points here, to read the viewer through it)
        status, _, body = await request(view, "GET", f"/?token={view.token}", host="evil.com")
        assert status == 403 and "this machine only" in body
        host = f"127.0.0.1:{view.port}@evil.com"
        assert (await request(view, "GET", f"/?token={view.token}", host=host))[0] == 403
        # (A forwarded port: the same machine, as the browser sees it, at another port)
        status, _, _ = await request(view, "GET", f"/?token={view.token}", host="localhost:9")
        assert status == 200
        assert (await goto(view, {"sheet": app.sheet}, origin="http://evil.com"))[0] == 403
        assert (await goto(view, {"sheet": app.sheet}, token="wrong"))[0] == 403
        status, _, _ = await request(
            view, "POST", "/goto", body=b"{}", headers={"Content-Type": "application/json"}
        )
        assert status == 403  # (No Origin: not the page)
        assert (await request(view, "GET", "/goto"))[0] == 405
        assert (await request(view, "GET", "/nothing"))[0] == 404
        twice = (f"Host: 127.0.0.1:{view.port}",)
        status, _, _ = await request(view, "GET", "/sweet.js", raw=twice)
        assert status == 400
        status, _, _ = await request(
            view, "POST", "/goto", headers={"Content-Length": "99999", "Origin": "x"}
        )
        assert status == 413
        status, _, _ = await request(view, "GET", "/sweet.js", headers={"Transfer-Encoding": "x"})
        assert status == 400


async def test_a_click_moves_the_viewers_cursor(sales, tmp_path, opened):
    """The page posts where it was clicked: a cell (its row and column), a column, or a
    sheet's tab. The viewer's cursor goes there, and stays where it was in what's not said."""
    other = tmp_path / "other.csv"
    pl.DataFrame({"city": ["Oslo", "Lima"], "pop": [1, 2]}).write_csv(other)
    app = ViewerApp([str(sales), str(other)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.show_sheet("sales")
        await settle(pilot)
        view = await open_view(pilot)
        assert (await goto(view, {"sheet": "sales", "row": 4, "column": "units"}))[0] == 204
        await settle(pilot, 0.1)
        assert (app.grid.cursor_row, app.grid.current_column) == (4, "units")
        assert (await goto(view, {"sheet": "sales", "column": "rep"}))[0] == 204
        await settle(pilot, 0.1)
        assert (app.grid.cursor_row, app.grid.current_column) == (4, "rep")
        assert (await goto(view, {"sheet": "other"}))[0] == 204
        await settle(pilot)
        assert app.sheet == "other"
        status, _, body = await goto(view, {"sheet": "other", "column": "nope"})
        assert status == 400 and "Unknown column 'nope'" in body
        status, _, body = await goto(view, {"sheet": "gone"})
        assert status == 400 and "No such sheet" in body
        for bad in ({"sheet": "other", "row": -1}, {"sheet": "other", "row": True}, [1], {}):
            assert (await goto(view, bad))[0] == 400
        status, _, _ = await request(
            view,
            "POST",
            "/goto",
            body=b"{",
            headers={"Origin": f"http://127.0.0.1:{view.port}", "Content-Type": "text/plain",
                     "X-Sweet-Token": view.token},
        )  # fmt: skip
        assert status == 415


# -----------------------------------------------------------------------------
# Following the viewer
# -----------------------------------------------------------------------------


async def test_the_page_follows_the_viewer(sales, opened):
    """The page has the bar, the grid, the steps, and the table; as the cursor moves (and
    the view's sorted, and scrolled), the parts that changed come again."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: {"bar", "grid", "steps", "table"} <= set(p.parts))
        assert page.cursor == ["sales", 0, "region"] and page.title == "sales · sweet"
        assert "Row <b>1</b> of 30" in page.parts["bar"]
        grid = page.parts["grid"]
        assert '<table class="grid" data-sheet="sales">' in grid
        assert 'data-c="0" data-name="region" class="cursor">North</td>' in grid
        assert '<tr data-r="0" class="cursor-row onscreen">' in grid
        assert 'class="num">1.50</td>' in grid and 'class="num null">∅</td>' in grid
        assert page.parts["steps"] == "" and page.parts["table"] == ""  # (Nothing to show)
        await pilot.press("down", "right")
        await page.until(lambda p: p.cursor == ["sales", 1, "units"])
        assert "Row <b>2</b> of 30 · <b>units</b>" in page.parts["bar"]
        await pilot.press("S")  # (Sorted, which sends no event: the page looks again)
        await page.until(lambda p: "sorted by units ▼" in p.parts["bar"])
        assert '<span class="sort">▼</span>' in page.parts["grid"]
        assert ">39</td>" in page.parts["grid"].split("</tr>")[1]
        await pilot.press("G")
        await page.until(lambda p: p.cursor[1] == 29)
        assert 'data-r="29" class="cursor-row onscreen"' in page.parts["grid"]
        page.close()


async def test_values_are_text_on_the_page(sales, opened):
    """A value is escaped, so a script in one is text (and the page runs /sweet.js alone)."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.parts["grid"]
        assert "<script>" not in page.parts["grid"]
        page.close()


async def test_steps_and_a_proposals_diff(sales, opened):
    """The steps part lists the sheet's steps, and a proposal waiting with its diff: what it
    does, in words, and a few of the rows it changes. Previewed in the viewer, it's marked,
    and the grid shows the preview as the viewer does."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        app.workspace.apply_step(Step("filter", {"sql": "units > 12"}))
        await settle(pilot)
        await page.until(lambda p: "units &gt; 12" in p.parts.get("steps", ""))
        assert '<span class="num">1.</span>' in page.parts["steps"]
        app.session.set_policy(mode="propose")
        app.session.propose_step("filter region != 'North'", author="agent:scout")
        await settle(pilot)
        await page.until(lambda p: "Proposed" in p.parts["steps"])
        steps = page.parts["steps"]
        assert "agent:scout" in steps and "Removes 9 of 27 rows" in steps
        assert '<tr class="removed">' in steps and "North" in steps
        proposal = app.workspace.proposals[0]
        app._preview_proposal(proposal.id)
        await settle(pilot)
        await page.until(lambda p: "In the viewer" in p.parts["steps"])
        assert 'class="proposal previewing"' in page.parts["steps"]
        assert '<span class="chip preview">Preview: ' in page.parts["bar"]
        assert 'class="removed' in page.parts["grid"]
        page.close()


async def test_table_steps_show_as_the_table_panel_shows_them(sales, opened):
    """The table part is the table the table steps make, as Great Tables' HTML: as the table
    panel shows it, as of a table step, or with one proposed (its title, the panel's)."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        app.workspace.apply_step(parse_step("title 'Sales by region'"))
        app.workspace.apply_step(parse_step("label units 'Units sold'"))
        await settle(pilot)
        await page.until(lambda p: "Sales by region" in p.parts.get("table", ""))
        table = page.parts["table"]
        assert "<h2>Table · 2 table steps</h2>" in table and '<div class="gt-card">' in table
        assert "Units sold" in table and "<style>" in table and "@import" not in table
        assert "T1." in page.parts["steps"] and "T2." in page.parts["steps"]
        first = app.workspace.table_steps()[0]
        app._show_table(first.id)
        await settle(pilot)
        title = table_panel(app)[0]
        assert title == "Table as of T1 (of 2 table steps)"
        await page.until(lambda p: f"<h2>{title}</h2>" in p.parts["table"])
        assert "Units sold" not in page.parts["table"]
        app.workspace.propose(parse_step("label price 'Price'"), author="agent:test")
        await settle(pilot)
        proposal = app.workspace.proposals[0]
        app._preview_proposal(proposal.id)
        await settle(pilot)
        title = table_panel(app)[0]
        assert title.startswith("Proposed: ")
        await page.until(lambda p: f"<h2>{escape(title)}</h2>" in p.parts["table"])
        assert "Price" in page.parts["table"]
        page.close()


async def test_highlights_and_the_selection(sales, opened):
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        app.session.highlight(row=2, column="price", color="red", note="Too low?",
                              author="agent:x")  # fmt: skip
        await page.until(lambda p: "hl-red" in p.parts["grid"])
        # (The highlight takes the cursor to its cell)
        assert 'class="hl-red cursor num" title="Too low?"' in page.parts["grid"]
        await pilot.press("shift+down", "shift+down")
        selected = re.compile(r'class="[^"]*\bsel\b')
        await page.until(lambda p: len(selected.findall(p.parts["grid"])) == 3)
        assert 'class="hl-red sel num" title="Too low?"' in page.parts["grid"]
        page.close()


#: A plugin's panel: its text (with a value of the data, which may be anything), and an
#: SVG with a script in it
PANEL = '''
from sweet import plugin


@plugin.panel("first", title="First <value>")
def first(data):
    return plugin.PanelView(
        text=f"{data.column}: {data.collect()[data.column][0]}",
        svg='<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
    )
'''


async def test_a_plugins_panel_shows_as_the_viewer_draws_it(sales, opened, install_plugin):
    """The panel the viewer shows is on the page: its text as text, and its SVG as an image
    (so nothing in it runs)."""
    install_plugin("sweet-first", {"sweet_first/__init__.py": PANEL})
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        assert page.parts["panel"] == ""
        await pilot.press("right", "right", "right", "I")
        await page.until(lambda p: "<h2>" in p.parts["panel"])
        panel = page.parts["panel"]
        assert "<h2>First &lt;value&gt;</h2>" in panel
        assert '<pre class="panel-text">rep: &lt;script&gt;alert(1)&lt;/script&gt;</pre>' in panel
        assert '<img alt="First &lt;value&gt;" src="data:image/svg+xml;base64,' in panel
        assert "<script>" not in panel and "<svg" not in panel
        assert '<p class="hint">From the plugin first</p>' in panel
        await pilot.press("I")
        await page.until(lambda p: p.parts["panel"] == "")
        page.close()


def test_the_panel_part_says_why_a_panel_failed():
    out = parts.panel("Spread", error="The panel can't be drawn: boom")
    assert out == (
        '<div class="panel"><h2>Spread</h2>'
        "<p class=\"problem\">The panel can&#x27;t be drawn: boom</p></div>"
    )
    # (An image is a PNG's or an SVG's data: URI, or none)
    assert "<img" not in parts.panel("P", "text", image="javascript:alert(1)")


async def test_a_newer_page_takes_over(sales, opened):
    """One page follows the viewer: a newer one's stream ends the older one's, which says
    it stopped (and can follow again)."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        first = await Page.open(view)
        await first.until(lambda p: "grid" in p.parts)
        second = await Page.open(view)
        await second.until(lambda p: "grid" in p.parts)
        await first.until(lambda p: "moved" in p.events)
        assert view.following == 1
        first.close()
        await pilot.press("down")
        await second.until(lambda p: p.cursor[1] == 1)
        second.close()


async def test_the_page_is_told_when_the_viewer_closes(sales, opened):
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        port = view.port
    await page.until(lambda p: "closed" in p.events)
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", port)


# -----------------------------------------------------------------------------
# Parts
# -----------------------------------------------------------------------------


def test_the_grid_shows_the_cursors_columns_of_many():
    """With more columns than the page shows, it shows those around the cursor's."""
    columns = [f"c{i}" for i in range(100)]
    assert parts.column_window(columns[:60], "c5", 60) is None
    assert parts.column_window(columns, "c70", 60) == (40, 100)
    assert parts.column_window(columns, "c20", 60) == (5, 65)
    rows = pl.DataFrame({c: [1] for c in columns}).with_columns(pl.lit(0).alias("__sweet_row"))
    data = parts.GridData(
        sheet="wide",
        columns=columns,
        schema=dict(rows.schema),
        rows=rows,
        first=0,
        total=1,
        known=True,
        onscreen=(0, 1),
        cursor=(0, "c20"),
        shown=(5, 65),
    )
    grid = parts.grid(data)
    assert 'data-name="c5"' in grid and 'data-name="c64"' in grid
    assert 'data-name="c4"' not in grid and 'data-name="c65"' not in grid
    assert 'data-c="20" data-name="c20" class="cursor num"' in grid
    assert "columns 6 to 65 of 100" in grid


def test_the_bar_says_the_mode():
    state = {"sheets": ["a", "b"], "sheet": "b", "columns": ["x"], "total_rows": 1200,
             "row_count_known": False, "cursor": {"row": 9, "column": "x"}, "sort": [],
             "mode": "history", "steps": ["one", "two", "three"]}  # fmt: skip
    bar = parts.bar(state, at_step=2)
    assert '<button type="button" data-sheet="b" aria-current="page">b</button>' in bar
    assert "Row <b>10</b> of 1,200+" in bar and "As of step 2 of 3" in bar
    bar = parts.bar({**state, "mode": "lesson", "lesson": {"name": "tidy", "step": 1, "of": 4}})
    assert "Lesson tidy: step 1 of 4" in bar
    assert "Nothing is open" in parts.bar({"sheets": []})
