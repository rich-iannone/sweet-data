"""The HTML view (sweet.ui.html): B opens it, its page follows the viewer, a click on it
moves the viewer's cursor, and its changes (a cell's value, a line of steps, a decision on a
proposal) are the viewer's. (Its requests are made here as a browser makes them.)"""

import asyncio
import json
import re
import sys
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import polars as pl
import pytest

from sweet.core.policy import PolicyError
from sweet.core.session import SessionError
from sweet.core.steps import Step
from sweet.core.text_form import parse_step
from sweet.ui import html
from sweet.ui.html import page as html_page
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


async def post(view, path: str, body: Any, *, token: str | None = None) -> tuple[int, Any]:
    """A change from the page: its post to `path` (the status, and the answer's JSON, or its
    text)."""
    status, headers, text = await request(
        view,
        "POST",
        path,
        body=json.dumps(body).encode(),
        headers={
            "Origin": f"http://127.0.0.1:{view.port}",
            "Content-Type": "application/json",
            "X-Sweet-Token": token or view.token,
        },
    )
    if headers.get("content-type", "").startswith("application/json"):
        return status, json.loads(text)
    return status, text


class Page:
    """A page following the viewer: its stream of events, and the parts it has."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.parts: dict[str, str] = {}
        self.cursor = None
        self.title = None
        self.locked = None
        self.selection = None
        self.undo = self.redo = None
        self.version = None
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
            self.locked = update.get("locked")
            self.selection = update.get("selection")
            self.undo, self.redo = update.get("undo"), update.get("redo")
            self.version = update.get("version")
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
        assert (await goto(view, {"sheet": "sales", "row": 4, "column": "units"}))[0] == 200
        await settle(pilot, 0.1)
        assert (app.grid.cursor_row, app.grid.current_column) == (4, "units")
        assert (await goto(view, {"sheet": "sales", "column": "rep"}))[0] == 200
        await settle(pilot, 0.1)
        assert (app.grid.cursor_row, app.grid.current_column) == (4, "rep")
        assert (await goto(view, {"sheet": "other"}))[0] == 200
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


async def test_a_shift_click_or_a_drag_selects(sales, opened):
    """A shift-click selects from the cursor (`extend`), and a drag from where it started
    (`anchor`): the answer is the selection then, which the page is shown too (with the
    view's sort: which rows they are)."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: p.selection is not None)
        assert page.selection == {"rows": [0, 1], "columns": ["region"], "sort": []}
        status, _, body = await goto(view, {"sheet": "sales", "row": 1, "column": "units"})
        assert (status, json.loads(body)) == (
            200, {"selection": {"rows": [1, 2], "columns": ["units"], "sort": []}}
        )  # fmt: skip
        where = {"sheet": "sales", "row": 3, "column": "price", "extend": True}
        status, _, body = await goto(view, where)
        chosen = {"rows": [1, 4], "columns": ["units", "price"], "sort": []}
        assert (status, json.loads(body)["selection"]) == (200, chosen)
        assert app.grid.selection == (1, 3, 1, 2)
        await page.until(lambda p: p.selection == chosen)
        # A drag: from its start, wherever the cursor was
        where = {"sheet": "sales", "row": 6, "column": "units", "anchor": [5, "region"]}
        status, _, body = await goto(view, where)
        chosen = {"rows": [5, 7], "columns": ["region", "units"], "sort": []}
        assert json.loads(body)["selection"] == chosen and app.grid.selection == (5, 6, 0, 1)
        await pilot.press("right", "S")  # (By price, descending)
        await settle(pilot)
        await page.until(lambda p: p.selection["sort"] != [])
        assert page.selection["sort"] == [{"column": "price", "descending": True}]
        for bad in (["x"], [1, 2], [-1, "units"], "a", [1, "units", 2]):
            where = {"sheet": "sales", "row": 1, "column": "units", "anchor": bad}
            assert (await goto(view, where))[0] == 400
        where = {"sheet": "sales", "row": 1, "column": "units", "extend": "yes"}
        assert (await goto(view, where))[0] == 400
        page.close()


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
        assert re.search(r'<table class="grid editable" data-basis="\w+" data-sheet="sales">', grid)
        assert 'data-c="0" data-name="region" class="cursor">North</td>' in grid
        assert '<tr data-r="0" data-id="0" class="cursor-row onscreen">' in grid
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
        assert 'data-r="29" data-id="0" class="cursor-row onscreen"' in page.parts["grid"]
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
# Changes from the page
# -----------------------------------------------------------------------------


def basis(page) -> str:
    """The grid's basis: the sheet's steps, in short, which an edit is sent with."""
    found = re.search(r'data-basis="(\w+)"', page.parts["grid"])
    assert found, "The grid isn't editable"
    return found.group(1)


def cell(app, row: int, column: str):
    """A value in the data (as it is: no step filters it here)."""
    return app.workspace.df[column][row]


async def test_a_cell_is_edited_on_the_page(sales, opened):
    """A double-click on a cell asks for its value, as it's typed, and Enter sets it, as Enter
    in the viewer's grid does: a step, the person's in the audit log."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))
        assert page.locked == "" and "Double-click a cell to edit it." in page.parts["grid"]
        at = {"sheet": "sales", "row": 2, "id": 2, "column": "price", "basis": basis(page)}
        status, found = await post(view, "/cell", at)
        assert status == 200
        assert found == {"text": "3.0", "type": "f64", "id": 2, "column": "price",
                         "basis": at["basis"]}  # fmt: skip
        edit = {"sheet": "sales", "id": 2, "column": "price", "basis": at["basis"]}
        status, done = await post(view, "/edit", {**edit, "text": "3.25"})
        assert (status, done) == (200, {"ok": True, "said": ""})
        await settle(pilot)
        assert cell(app, 2, "price") == 3.25
        step = app.workspace.steps()[-1]
        assert (step.kind, step.params["row"], step.author) == ("edit_cell", 2, "human")
        assert app.workspace.audit.entries[-1].author == "human"
        await page.until(lambda p: basis(p) != at["basis"])
        assert 'data-name="price" class="num">3.25</td>' in page.parts["grid"]
        # (Sent with the steps as they were, it's out of step: the page asks again)
        status, text = await post(view, "/edit", {**edit, "text": "4"})
        assert status == 409 and text == server.CHANGED and cell(app, 2, "price") == 3.25
        # (And a row that isn't where the page saw it: the viewer's been sorted, say)
        at = {**at, "basis": basis(page), "id": 5}
        status, text = await post(view, "/cell", at)
        assert status == 409 and text == server.MOVED
        # A value that doesn't fit: 400, and the page's cell stays open, to try again
        edit = {**edit, "basis": basis(page), "column": "units"}
        status, text = await post(view, "/edit", {**edit, "text": "lots"})
        assert status == 400 and "C in the viewer changes units's type" in text
        # Blank (or ∅) is null, in a text column too
        status, _ = await post(view, "/edit", {**edit, "column": "rep", "text": " "})
        assert status == 200 and cell(app, 2, "rep") is None
        page.close()


async def test_a_cell_edited_in_a_sorted_view(sales, opened):
    """A row's `id` is its place in the data, wherever the view's sort puts it."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("right", "S")  # (By units, descending: row 0 is the data's last)
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "sorted by units" in p.parts.get("bar", ""))
        assert '<tr data-r="0" data-id="29" class="cursor-row onscreen">' in page.parts["grid"]
        at = {"sheet": "sales", "row": 0, "id": 29, "column": "rep", "basis": basis(page)}
        status, found = await post(view, "/cell", at)
        assert status == 200 and found["text"] == ""  # (Null)
        status, _ = await post(view, "/edit", {**at, "text": "Flo"})
        assert status == 200 and cell(app, 29, "rep") == "Flo"
        # The first value in an empty text column sets its type, as in the viewer
        status, done = await post(view, "/step", {"sheet": "sales",
                                                  "text": "mutate note = CAST(NULL AS VARCHAR)"})
        assert (status, done["said"]) == (200, "Added 1 step")
        await settle(pilot)
        await page.until(lambda p: 'data-name="note"' in p.parts["grid"])
        at = {**at, "column": "note", "basis": basis(page)}
        status, done = await post(view, "/edit", {**at, "text": "12"})
        assert (status, done["said"]) == (200, "note is now Int64")
        assert app.view.schema["note"] == pl.Int64 and cell(app, 29, "note") == 12
        assert [s.kind for s in app.workspace.steps()][-2:] == ["cast", "edit_cell"]
        page.close()


async def test_steps_from_the_page(sales, opened):
    """The line under the bar runs steps as : does in the viewer: all of them, or none if
    one fails; a number goes to its row."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        status, done = await post(
            view, "/step", {"sheet": "sales", "text": "filter units > 20 | sort -units"}
        )
        assert (status, done) == (200, {"ok": True, "said": "Added 2 steps"})
        await settle(pilot)
        assert [s.kind for s in app.workspace.steps()] == ["filter", "sort"]
        assert app.view.row_count() == 19
        status, text = await post(view, "/step", {"sheet": "sales", "text": "drop rep | drop no"})
        assert status == 400 and len(app.workspace.steps()) == 2
        status, text = await post(view, "/step", {"sheet": "sales", "text": "  "})
        assert status == 400 and text == "Write a step, like filter revenue > 0"
        status, done = await post(view, "/step", {"sheet": "sales", "text": "5"})
        await settle(pilot)
        assert (status, done["said"], app.grid.cursor_row) == (200, "", 4)
        status, text = await post(view, "/step", {"sheet": "gone", "text": "drop rep"})
        assert status == 400 and text.startswith("No such sheet")
        for bad in ({"sheet": "sales"}, {"sheet": "sales", "text": 3}, ["drop rep"]):
            assert (await post(view, "/step", bad))[0] == 400
        assert (await post(view, "/step", {"sheet": "sales", "text": "x"}, token="no"))[0] == 403
        assert (await request(view, "GET", "/step"))[0] == 405
        with pytest.raises(PolicyError):
            app.session.page_line("sales", "drop rep", author="agent:x")
        with pytest.raises(PolicyError):
            app.session.page_edit("sales", 0, "rep", "x", author="agent:x")


async def test_proposals_decided_on_the_page(sales, tmp_path, opened):
    """A proposal's buttons accept or reject it (accepting the first only: they apply in
    order). One that breaks an error rule asks first, as a does in the viewer."""
    rules = tmp_path / "rules.yaml"
    rules.write_text("rules:\n  - name: units positive\n    column: units\n    check: '> 0'\n")
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        app.workspace.propose(parse_step("mutate units = units - 100"), author="agent:scout")
        app.workspace.propose(parse_step("filter region != 'South'"), author="agent:scout")
        await settle(pilot)
        await page.until(lambda p: p.parts["steps"].count('data-decide="reject"') == 2)
        steps = page.parts["steps"]
        assert steps.count('data-decide="accept">Accept') == 1
        assert steps.count('data-decide="accept" disabled') == 1
        first, second = app.workspace.proposals
        assert f'<p class="decide" data-proposal="{second.id}">' in steps
        decide = {"sheet": "sales", "proposal": second.id, "accept": False}
        status, done = await post(view, "/decide", decide)
        assert (status, done["said"]) == (200, "Rejected filter region != 'South' (agent:scout)")
        status, text = await post(view, "/decide", decide)
        assert status == 409 and text == "That proposal isn't waiting any more"
        # (It breaks an error rule: the page asks, and sends it again, confirmed)
        decide = {"sheet": "sales", "proposal": first.id, "accept": True}
        status, asked = await post(view, "/decide", decide)
        assert status == 409 and "breaks rules the data is checked against" in asked["confirm"]
        assert asked["confirm"].endswith("Accept it anyway?") and app.workspace.proposals
        status, done = await post(view, "/decide", {**decide, "confirmed": True})
        assert status == 200 and done["said"].startswith("Accepted ")
        await settle(pilot)
        assert app.workspace.proposals == [] and cell(app, 0, "units") == -90
        decisions = [e for e in app.workspace.audit.entries if e.action in ("accept", "reject")]
        assert [(e.action, e.author) for e in decisions] == [("reject", "human"),
                                                             ("accept", "human")]  # fmt: skip
        assert (await post(view, "/decide", {**decide, "accept": "yes"}))[0] == 400
        page.close()


async def test_the_page_changes_nothing_the_viewer_cant(sales, opened):
    """A change from the page is the viewer's, as if it were made there: so it's refused
    (409, saying why) while another viewer has control, or the viewer has a dialog open, or
    shows something other than the live data. The page is told why (and its grid can't be
    edited); deciding on the proposal previewed is the exception."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: p.locked == "")
        line = {"sheet": "sales", "text": "drop rep"}
        # Another viewer has control
        app.session.attach("ann")
        app.session.give_control("ann")
        await page.until(lambda p: p.locked == "ann has control: ^ in the viewer takes it back")
        assert "data-basis" not in page.parts["grid"] and "data-id" not in page.parts["grid"]
        status, text = await post(view, "/step", line)
        assert status == 409 and text.startswith("ann has control")
        app.session.ask_control(None)  # (The host takes it back)
        await page.until(lambda p: p.locked == "")
        # A dialog's open
        await pilot.press("R")
        await settle(pilot)
        await page.until(lambda p: "dialog open" in p.locked)
        status, text = await post(view, "/step", line)
        assert status == 409 and text == "The viewer has a dialog open: finish it there first"
        await pilot.press("escape")
        await settle(pilot)
        # A preview: of the proposal it is, which the page may decide on
        app.workspace.propose(parse_step("filter region != 'North'"), author="agent:scout")
        await settle(pilot)
        proposal = app.workspace.proposals[0]
        app._preview_proposal(proposal.id)
        await settle(pilot)
        await page.until(lambda p: (p.locked or "").startswith("The viewer is previewing"))
        at = {"sheet": "sales", "row": 0, "id": 0, "column": "rep", "basis": "x"}
        status, text = await post(view, "/cell", at)
        assert status == 409 and "accept (a) or reject (r) it there first" in text
        decide = {"sheet": "sales", "proposal": proposal.id, "accept": True}
        status, done = await post(view, "/decide", decide)
        assert status == 200 and done["said"].startswith("Accepted")
        await settle(pilot)
        assert app._pending is None and app.view.row_count() == 20
        # An earlier step
        app.workspace.apply_step(parse_step("drop rep"))
        await settle(pilot)
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.focus()
        await pilot.press("up", "enter")
        await settle(pilot)
        await page.until(lambda p: (p.locked or "").startswith("The viewer shows an earlier"))
        status, _ = await post(view, "/step", line)
        assert status == 409
        page.close()


async def select(view, page, start: tuple[int, str], end: tuple[int, str]) -> dict:
    """A drag on the page from `start` to `end` (a row and a column each): the selection,
    once the page is shown it."""
    where = {"sheet": "sales", "row": end[0], "column": end[1], "anchor": list(start)}
    status, _, body = await goto(view, where)
    assert status == 200
    chosen = json.loads(body)["selection"]
    await page.until(lambda p: p.selection == chosen)
    return chosen


async def test_selected_cells_are_set_on_the_page(sales, opened, monkeypatch):
    """Enter (or F2) with cells selected asks for one value for them all, as Enter in the
    viewer's grid does, and Delete clears them: one step. Sent with the selection the page
    was shown, it's refused (409) if the viewer's selection has changed since."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))
        chosen = await select(view, page, (0, "units"), (2, "price"))
        change = {"sheet": "sales", "basis": basis(page), "selection": chosen}
        status, done = await post(view, "/cells", {**change, "text": "7"})
        assert (status, done) == (200, {"ok": True, "said": "Set 6 cells (3 rows × 2 columns)"})
        await settle(pilot)
        assert [cell(app, r, "units") for r in range(4)] == [7, 7, 7, 13]
        assert [cell(app, r, "price") for r in range(3)] == [7.0, 7.0, 7.0]
        step = app.workspace.steps()[-1]
        assert (step.kind, step.params["rows"], step.author) == ("edit_cells", [0, 1, 2], "human")
        # (Sent with the steps as they were, it's out of step)
        status, text = await post(view, "/cells", {**change, "text": "8"})
        assert status == 409 and text == server.CHANGED
        await page.until(lambda p: basis(p) != change["basis"])
        change["basis"] = basis(page)
        # A value that doesn't fit a column: 400, and nothing's changed
        status, text = await post(view, "/cells", {**change, "text": "lots"})
        assert status == 400 and cell(app, 0, "price") == 7.0
        units = await select(view, page, (0, "units"), (1, "units"))
        status, text = await post(view, "/cells", {**change, "selection": units, "text": "x"})
        assert status == 400 and text.endswith(": C in the viewer changes units's type")
        # Delete: blank is null
        status, done = await post(view, "/cells", {**change, "selection": units, "text": ""})
        assert (status, done["said"]) == (200, "Cleared 2 cells (2 rows × 1 column)")
        assert cell(app, 0, "units") is None and cell(app, 2, "units") == 7
        await page.until(lambda p: basis(p) != change["basis"])
        change["basis"] = basis(page)
        # The selection the page was shown isn't the viewer's now
        await pilot.press("down")
        await settle(pilot)
        status, text = await post(view, "/cells", {**change, "selection": units, "text": "1"})
        assert status == 409 and text.startswith("The selection has changed since")
        for bad in (None, [0, 2], "units"):
            assert (await post(view, "/cells", {**change, "selection": bad, "text": "1"}))[0] == 400
        # Too many rows for the page: a step, which says which rows
        monkeypatch.setattr(ViewerApp, "MAX_ROWS", 2)
        many = await select(view, page, (0, "rep"), (2, "rep"))
        status, text = await post(view, "/cells", {**change, "selection": many, "text": "Al"})
        assert status == 400 and text.startswith("That's 3 rows; to change more than 2, use")
        page.close()


async def test_pasting_into_the_page(sales, opened):
    """What's pasted on the page goes where the viewer's paste puts it: a value into the
    cells selected, and a table from a spreadsheet where it's told (see the next test: the
    page asks first), here into the cells from the first of them. A line with commas is a
    value. A paste may be longer than the page's other requests (`PASTE_LIMIT`)."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))

        async def paste(start, end, text, **where):
            chosen = await select(view, page, start, end)
            change = {"sheet": "sales", "basis": basis(page), "selection": chosen, "text": text}
            found = await post(view, "/paste", {**change, **where})
            await settle(pilot)
            changed = found[0] == 200 and "ask" not in found[1]
            await page.until(lambda p: basis(p) != change["basis"] or not changed)
            return found

        status, done = await paste((0, "rep"), (0, "rep"), "Smith, Ana\n")
        assert (status, done["said"]) == (200, "Pasted into rep")
        assert cell(app, 0, "rep") == "Smith, Ana"
        status, done = await paste((3, "units"), (4, "units"), "5")
        assert (status, done["said"]) == (200, "Set 2 cells (2 rows × 1 column)")
        assert [cell(app, r, "units") for r in (3, 4)] == [5, 5]
        # A table, with its names: they're the columns it goes into
        text = "Units\tprice\n50\t9.5\n60\t\n"
        status, done = await paste((1, "units"), (1, "units"), text)
        assert status == 200 and done["ask"]["header"] and cell(app, 1, "units") == 11
        status, done = await paste((1, "units"), (1, "units"), text, place="cells", header=True)
        assert (status, done["said"]) == (200, "Pasted 4 cells (2 rows × 2 columns)")
        assert [cell(app, r, "units") for r in (1, 2)] == [50, 60]
        assert [cell(app, r, "price") for r in (1, 2)] == [9.5, None]
        step = app.workspace.steps()[-1]
        assert (step.kind, step.params["rows"], step.author) == ("edit_cells", [1, 2], "human")
        status, done = await paste((6, "units"), (6, "units"), "70\t8\n", place="cells")
        assert (status, done["said"]) == (200, "Pasted 2 cells (1 row × 2 columns)")
        assert (cell(app, 6, "units"), cell(app, 6, "price")) == (70, 8.0)
        status, text = await paste((0, "rep"), (0, "rep"), "a\tb\nc\td\n", place="cells")
        assert status == 400 and text == "Not at the cursor: 2 columns, but only 1 from rep on"
        status, text = await paste((0, "rep"), (0, "rep"), "\n")
        assert status == 400 and text == "There's nothing to paste"
        status, done = await paste((7, "rep"), (7, "rep"), "x" * 5000)
        assert status == 200 and cell(app, 7, "rep") == "x" * 5000
        headers = {"Origin": f"http://127.0.0.1:{view.port}", "Content-Type": "application/json",
                   "X-Sweet-Token": view.token}  # fmt: skip
        for path, limit in (("/paste", server.PASTE_LIMIT), ("/cells", server.BODY_LIMIT)):
            length = {"Content-Length": str(limit + 1)}
            status, _, text = await request(view, "POST", path, headers={**headers, **length})
            assert (status, text) == (413, "The request's body is too long")
        page.close()


async def test_a_table_pasted_on_the_page_asks_where_it_goes(sales, opened, monkeypatch):
    """A table pasted on the page (without a `place`) changes nothing yet: the answer asks
    where it goes, as the viewer's paste dialog does, with the table both ways (without its
    first row as names, and with them) and what each place makes of it. Sent again with a
    place, it goes there: into the cells, after the last row, or into a new sheet."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))
        chosen = await select(view, page, (0, "units"), (0, "units"))
        change = {"sheet": "sales", "basis": basis(page), "selection": chosen,
                  "text": "units\tprice\n50\t9.5\n60\t7\n"}  # fmt: skip
        status, done = await post(view, "/paste", change)
        assert status == 200 and set(done) == {"ok", "ask"}
        ask = done["ask"]
        assert (ask["from"], ask["names"], ask["header"], ask["wide"]) == (
            "the clipboard", True, True, False
        )
        plain, named = ask["choices"]
        assert named == {
            "size": "2 rows × 2 columns",
            "names": ["units", "price"],
            "rows": [["50", "9.5"], ["60", "7"]],
            "more": 0,
            "places": [
                {"place": "cells", "title": "At the cursor", "note": "rows 1–2, units to price",
                 "problem": False},
                {"place": "rows", "title": "After the last row",
                 "note": "2 rows, 2 of 2 columns by name", "problem": False},
                {"place": "sheet", "title": "As a new sheet",
                 "note": "2 rows × 2 columns, each column with its own type", "problem": False},
            ],
            "default": "rows",
        }  # fmt: skip
        assert (plain["size"], plain["names"], plain["default"]) == (
            "3 rows × 2 columns", None, "cells"
        )
        assert plain["rows"][0] == ["units", "price"]
        assert plain["places"][1]["note"] == "3 rows, column by column"
        assert app.view.row_count() == 30 and app.workspace.steps() == []
        # After the last row: its columns by name
        status, done = await post(view, "/paste", {**change, "place": "rows", "header": True})
        assert (status, done) == (200, {"ok": True, "said": "Pasted 2 rows at the end"})
        await settle(pilot)
        assert app.view.row_count() == 32
        assert [cell(app, r, "units") for r in (30, 31)] == [50, 60]
        assert cell(app, 30, "region") is None and cell(app, 30, "price") == 9.5
        await page.until(lambda p: basis(p) != change["basis"])
        change["basis"] = basis(page)
        # What can't go: wider than the columns from the cursor on, or more than MAX_ROWS
        rep = await select(view, page, (0, "rep"), (0, "rep"))
        wide = {**change, "selection": rep, "text": "a\tb\nc\td\n"}
        status, done = await post(view, "/paste", wide)
        cells = done["ask"]["choices"][0]["places"][0]
        assert (cells["note"], cells["problem"]) == ("2 columns, but only 1 from rep on", True)
        assert done["ask"]["choices"][0]["default"] == "rows"  # (The first place it fits)
        for bad, said in (({"place": "top"}, "place must be one of cells, rows, sheet"),
                          ({"place": 1}, "place must be cells, rows, or sheet"),
                          ({"place": "rows", "header": "yes"}, "header must be true or false")):  # fmt: skip
            status, text = await post(view, "/paste", {**wide, **bad})
            assert status == 400 and text == said, text
        monkeypatch.setattr(ViewerApp, "MAX_ROWS", 2)
        status, done = await post(view, "/paste", {**wide, "text": "1\n2\n3\n"})
        places = done["ask"]["choices"][0]["places"]
        assert [p["note"] for p in places[:2]] == ["more than 2 rows"] * 2
        assert done["ask"]["choices"][0]["default"] == "sheet"
        status, text = await post(view, "/paste", {**wide, "text": "1\n2\n3\n", "place": "rows"})
        assert status == 400 and text == "Not after the last row: more than 2 rows"
        monkeypatch.undo()
        # A wide table, and long cells: the dialog's shown the first of them
        long = "\t".join(f"c{j}" for j in range(10)) + "\n" + "\t".join(["y" * 300] * 10)
        status, done = await post(view, "/paste", {**wide, "text": long + "\n"})
        ask = done["ask"]
        assert ask["wide"] and len(ask["choices"][1]["names"]) == 8
        assert ask["choices"][1]["rows"] == [["y" * 100] * 8]
        # Not while another viewer has control
        app.session.attach("ann")
        app.session.give_control("ann")
        await page.until(lambda p: (p.locked or "").startswith("ann has control"))
        status, text = await post(view, "/paste", wide)
        assert status == 409 and text.startswith("ann has control")
        app.session.ask_control(None)
        await page.until(lambda p: p.locked == "")
        # A new sheet: the viewer shows it, and the page follows
        sheet = {**wide, "text": change["text"], "place": "sheet", "header": True}
        status, done = await post(view, "/paste", sheet)
        assert (status, done) == (200, {"ok": True, "made": "pasted",
                                        "said": "Pasted 4 cells (2 rows × 2 columns) as the "
                                                "sheet pasted"})  # fmt: skip
        await settle(pilot)
        assert app.sheet == "pasted" and app.view.row_count() == 2
        assert app.workspace.df.columns == ["units", "price"]
        await page.until(lambda p: 'data-sheet="pasted"' in p.parts.get("grid", ""))
        page.close()


async def test_copying_from_the_page(sales, opened, monkeypatch):
    """⌘C (Ctrl+C) on the page copies the cells selected, as y does in the viewer: as
    tab-separated text, and as an HTML table that spreadsheets paste as cells (one cell is
    its value). It changes nothing, so it needs no control; but it's refused (409) if the
    selection isn't the one the page was shown. Each update says the view's `version`,
    which a copy made ahead of ⌘C is kept for."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))
        first = page.version
        assert isinstance(first, int)
        chosen = await select(view, page, (0, "units"), (1, "rep"))
        status, done = await post(view, "/copy", {"sheet": "sales", "selection": chosen})
        assert (status, done) == (200, {
            "ok": True,
            "text": "10\t1.5\t<script>alert(1)</script>\n11\t2.25\tBo",
            "html": "<table><tr><td>10</td><td>1.5</td>"
                    "<td>&lt;script&gt;alert(1)&lt;/script&gt;</td></tr>"
                    "<tr><td>11</td><td>2.25</td><td>Bo</td></tr></table>",
            "said": "Copied 6 cells (2 rows × 3 columns)",
        })  # fmt: skip
        # One cell; and while another viewer has control
        app.session.attach("ann")
        app.session.give_control("ann")
        await page.until(lambda p: (p.locked or "").startswith("ann has control"))
        one = await select(view, page, (1, "rep"), (1, "rep"))
        status, done = await post(view, "/copy", {"sheet": "sales", "selection": one})
        assert (status, done) == (200, {"ok": True, "text": "Bo", "said": "Copied 1 cell"})
        app.session.ask_control(None)
        await page.until(lambda p: p.locked == "")
        # Not the selection the page was shown
        status, text = await post(view, "/copy", {"sheet": "sales", "selection": chosen})
        assert status == 409 and text.startswith("The selection has changed since")
        for bad in ({"sheet": "sales"}, {"sheet": "sales", "selection": [0, 1]},
                    {"sheet": "nowhere", "selection": one}):  # fmt: skip
            assert (await post(view, "/copy", bad))[0] == 400
        copy = {"sheet": "sales", "selection": one}
        assert (await post(view, "/copy", copy, token="x"))[0] == 403
        # Too many rows to copy from the page
        monkeypatch.setattr(ViewerApp, "MAX_ROWS", 2)
        many = await select(view, page, (0, "rep"), (2, "rep"))
        status, text = await post(view, "/copy", {"sheet": "sales", "selection": many})
        assert (status, text) == (
            400, "That's 3 rows; to copy more than 2, save the data (w in the viewer)"
        )
        # A change to the data is a new version (so a copy made ahead is made again)
        app.workspace.apply_step(parse_step("filter units > 12"))
        await settle(pilot)
        await page.until(lambda p: p.version != first)
        page.close()


async def test_undo_and_redo_from_the_page(sales, opened):
    """The page's Undo and Redo (Ctrl+Z, Ctrl+Y; ⌘Z, ⇧⌘Z on a Mac) undo the sheet's last
    change and redo it, as u and U do in the viewer: the page is told what they'd undo
    (redo), and they're sent with the grid's basis, so it's the change the page said."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "data-basis" in p.parts.get("grid", ""))
        assert (page.undo, page.redo) == ("", "")
        edit = {"sheet": "sales", "id": 2, "column": "price", "basis": basis(page)}
        assert (await post(view, "/edit", {**edit, "text": "3.25"}))[0] == 200
        label = "Edit cell: price[2] = 3.25"
        await page.until(lambda p: p.undo == label)
        undo = {"sheet": "sales", "basis": basis(page)}
        status, done = await post(view, "/undo", undo)
        assert (status, done) == (200, {"ok": True, "said": f"Undid: {label}"})
        await settle(pilot)
        assert cell(app, 2, "price") == 3.0 and app.view.fetch(2, 1)["price"][0] == 3.0
        await page.until(lambda p: (p.undo, p.redo) == ("", label))
        assert ">3.25</td>" not in page.parts["grid"]
        # (Sent with the steps as they were: it's out of step)
        status, text = await post(view, "/undo", {**undo, "redo": True})
        assert status == 409 and text == server.CHANGED
        undo["basis"] = basis(page)
        status, text = await post(view, "/undo", undo)
        assert status == 400 and cell(app, 2, "price") == 3.0  # (Nothing to undo)
        status, done = await post(view, "/undo", {**undo, "redo": True})
        assert (status, done["said"]) == (200, f"Redid: {label}")
        await settle(pilot)
        assert cell(app, 2, "price") == 3.25
        await page.until(lambda p: (p.undo, p.redo) == (label, ""))
        undo["basis"] = basis(page)
        assert (await post(view, "/undo", {**undo, "redo": "yes"}))[0] == 400
        # Not while another viewer has control
        app.session.attach("ann")
        app.session.give_control("ann")
        await page.until(lambda p: p.locked.startswith("ann has control"))
        status, text = await post(view, "/undo", undo)
        assert status == 409 and text.startswith("ann has control")
        assert cell(app, 2, "price") == 3.25
        page.close()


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


def test_the_grid_may_be_edited_with_its_basis():
    """With the sheet's basis (the page may change it), the grid is editable: the table has
    the basis, each row its place in the data. Without it, neither."""
    rows = pl.DataFrame({"x": [1, 2], "__sweet_row": [7, 3]})
    data = parts.GridData(sheet="s", columns=["x"], schema=dict(rows.schema), rows=rows,
                          first=0, total=2, known=True, onscreen=(0, 2), cursor=(1, "x"),
                          basis="ab12")  # fmt: skip
    grid = parts.grid(data)
    assert '<table class="grid editable" data-basis="ab12" data-sheet="s">' in grid
    assert '<tr data-r="0" data-id="7" class="onscreen">' in grid
    assert '<tr data-r="1" data-id="3" class="cursor-row onscreen">' in grid
    assert "Double-click a cell to edit it." in grid
    grid = parts.grid(parts.GridData(**{**data.__dict__, "basis": ""}))
    assert '<table class="grid" data-sheet="s">' in grid and "data-id" not in grid
    assert "Double-click" not in grid
    page = html_page.page("t")
    assert '<form id="line" class="line" autocomplete="off">' in page
    assert '<button type="button" id="undo" disabled>Undo</button>' in page
    assert '<button type="button" id="redo" disabled>Redo</button>' in page
    assert '<dialog id="paste" aria-labelledby="paste-title">' in page
    assert '<span id="copy-target" aria-hidden="true">' in page
    script = html_page.JS
    posts = ("goto", "cell", "edit", "cells", "paste", "copy", "undo", "step", "decide")
    assert all(f"'/{path}'" in script for path in posts)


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
