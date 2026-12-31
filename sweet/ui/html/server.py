"""The HTML view's server: a small HTTP server in the viewer's process.

It serves the page (`page.py`) and a stream of server-sent events that sends the page its
parts (`parts.py`) as they change. It takes the page's clicks, which move the viewer's
cursor (`Session.goto`), and its changes: a cell's new value (or the selected cells'), a
paste, an undo, a line of steps, and a decision on a proposal (and its copies of the
selected cells). It's the standard library's asyncio, on the viewer's event loop:

- `GET /?token=...`: the page.
- `GET /sweet.js`: its script.
- `GET /events?token=...`: the stream. A newer page's stream ends an older one's (the older
  page is told it stopped following).
- `POST /goto`: `{"sheet", "row", "column", "extend", "anchor"}`, to move the cursor (and
  select, from where it was with `extend`, or from `anchor`, a row and a column). It
  answers with the selection then (`{"selection"}`).
- `POST /cell`: `{"sheet", "row", "id", "column", "basis"}`, a cell's value to edit, as
  it's typed (`{"text", "type", "id", "column", "basis"}`).
- `POST /edit`: `{"sheet", "id", "column", "basis", "text"}`, to set the cell.
- `POST /cells`: `{"sheet", "basis", "selection", "text"}`, to set the selected cells.
- `POST /paste`: `{"sheet", "basis", "selection", "text", "place", "header"}`, to paste
  (up to `PASTE_LIMIT` bytes): a value into them, or a table from a spreadsheet where
  `place` says, as the viewer's paste puts it (into the cells, after the last row, or as a
  new sheet; without one, the answer asks where, `{"ask"}`).
- `POST /copy`: `{"sheet", "selection"}`, the selected cells, as the viewer's y copies
  them (`{"text", "html", "said"}`). It changes nothing, so it doesn't need control.
- `POST /undo`: `{"sheet", "basis", "redo"}`, to undo the last change (or redo).
- `POST /step`: `{"sheet", "text"}`, a line of steps, as the viewer's command line runs it.
- `POST /decide`: `{"sheet", "proposal", "accept", "confirmed"}`, to accept or reject one.

It listens on 127.0.0.1 only, on a free port (or `SWEET_HTML_PORT`). Requests need the
token (the page's link carries it; a post has it in `X-Sweet-Token`), a `Host` that's this
machine (`127.0.0.1` or `localhost`, at any port, so that a forwarded port works), and,
from a page, its own `Origin`.

A change from the page is its viewer's, as if it were made there (`Session.page_edit`
and the rest): so it needs that viewer in control, with the sheet's live data in view,
and it's the person's in the audit log. The page sends what it was shown with it: the
sheet's steps as they were (its `basis`), the row's place in the data (its `id`), and
the selection (its rows, columns, and the sort). If they've changed, or the viewer can't
take the change now, the answer is 409 (Conflict), saying why; if it needs confirming (it
breaks error rules), the 409's JSON asks. A change made answers 200 with what the viewer
says of it.

The parts follow the page's viewer (the host's, or a guest's: each opens its own, with B),
whoever has control: the session's events wake the server, which also looks every `TICK`
seconds (scrolling and sorting send no event), and sends what changed.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import polars as pl

from ...core import rule_report
from ...core.diff import is_internal
from ...core.display import short_type, typed_text
from ...core.panels import PANELS
from ...core.plots import svg
from ...core.policy import EVERY_AGENT, PolicyError
from ...core.session import Conflict, Session, SessionError, Unconfirmed
from ...core.table_steps import TableStep, build_table
from ...core.view import ROW_ID
from ...core.workspace import op_label
from . import page as pages
from . import parts

HOST = "127.0.0.1"
#: The port to listen on, if it's set (else a free one)
PORT_ENV = "SWEET_HTML_PORT"
#: Seconds between looks at the viewer, while a page follows it
TICK = 0.2
#: Seconds between keep-alive comments on an idle stream
KEEPALIVE = 15.0
#: Rows the grid shows (from the first on the viewer's screen), at least
ROWS = 50
#: Columns the grid shows, at most (around the cursor's)
COLUMNS = 60
#: Data proposals shown with their diffs, and rows of each diff shown
DIFFS = 5
DIFF_ROWS = 5
#: Rows the table's made from (as the table panel's)
TABLE_ROWS = 20
#: Bytes in a request's headers, and in its body, at most
HEAD_LIMIT = 16384
BODY_LIMIT = 4096
#: Bytes in a paste's body, at most (a table from a spreadsheet)
PASTE_LIMIT = 1 << 20
#: Seconds a request has to arrive
READ_TIMEOUT = 10.0
#: Headers a request may have once
SINGLE = ("host", "origin", "content-length", "content-type", "x-sweet-token")
#: Headers on every response
SECURITY = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; img-src data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}
STALE = "This link isn't the viewer's (or the viewer has restarted): press B in it for a new one."
CHANGED = "The data has changed since the page showed it: try again"
MOVED = "The rows have moved since the page showed them: try again"
#: Why the page can't change anything, with nothing open
NOTHING = "Nothing is open in the viewer yet"


class _Refused(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class _Request:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes


@dataclass(eq=False)
class _Client:
    """A page following the viewer: its stream, and what it's been sent."""

    writer: asyncio.StreamWriter
    sent: dict[str, Any] = field(default_factory=dict)
    last: float = field(default_factory=time.monotonic)


def port_from_env() -> int:
    """`SWEET_HTML_PORT`, or 0 (a free port)."""
    text = os.environ.get(PORT_ENV, "").strip()
    if not text:
        return 0
    if not text.isdigit() or not 0 <= int(text) <= 65535:
        raise ValueError(f"{PORT_ENV} must be a port number (0 to 65535), not '{text}'")
    return int(text)


def _response(
    status: int,
    body: bytes | str = b"",
    content_type: str = "text/plain; charset=utf-8",
    headers: dict[str, str] | None = None,
) -> bytes:
    data = body.encode() if isinstance(body, str) else body
    lines = [f"HTTP/1.1 {status} {HTTPStatus(status).phrase}"]
    if status != 204:  # (No content, and so no word of it)
        lines += [f"Content-Type: {content_type}", f"Content-Length: {len(data)}"]
    lines += [
        "Connection: close",
        *(f"{k}: {v}" for k, v in {**SECURITY, **(headers or {})}.items()),
    ]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + data


def _kind(change: Any) -> str:
    """How a `RuleChange` shows: "bad" if it breaks an error rule (or makes one fail more),
    "warn" if it harms another, "good" if it's for the better."""
    return "bad" if change.blocks else "warn" if change.harms else "good"


def _json(status: int, data: Any) -> bytes:
    return _response(status, json.dumps(data, ensure_ascii=False), "application/json")


def _basis(ws: Any, sheet: str) -> str:
    """The sheet's steps, in short: a change from the page is refused if they've changed
    since it was shown the rows (a row's `id`, its place in the data, may mean another)."""
    steps = json.dumps([s.to_dict() for s in ws.steps(sheet)], default=str, sort_keys=True)
    return hashlib.sha1(steps.encode()).hexdigest()[:12]


def _sheet(given: dict[str, Any]) -> str:
    sheet = given.get("sheet")
    if not isinstance(sheet, str) or sheet == "":
        raise _Refused(400, "Give the sheet")
    return sheet


def _count(given: dict[str, Any], name: str, what: str, *, optional: bool = False) -> Any:
    """`given[name]`, a whole number, 0 or more (`what` it is says, if it isn't one)."""
    value = given.get(name)
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _Refused(400, f"{name} must be {what} (0 or more)")
    return value


def _string(given: dict[str, Any], name: str, what: str, *, optional: bool = False) -> Any:
    """`given[name]`, a string (`what` it is says, if it isn't one)."""
    value = given.get(name)
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise _Refused(400, f"{name} must be {what}")
    return value


def _selection(given: dict[str, Any]) -> dict[str, Any]:
    selection = given.get("selection")
    if not isinstance(selection, dict):
        raise _Refused(400, "selection must be the selection the page was shown")
    return selection


def _flag(given: dict[str, Any], name: str, *, default: bool | None = None) -> bool:
    value = given.get(name, default)
    if not isinstance(value, bool):
        raise _Refused(400, f"{name} must be true or false")
    return value


def _event(name: str, data: Any) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


async def _read(reader: asyncio.StreamReader) -> _Request:
    """A request: its line, its headers, and its body (refusing what's malformed)."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError as e:
        raise _Refused(431, "The request's headers are too long") from e
    lines = head.decode("latin-1").split("\r\n")
    try:
        method, target, version = lines[0].split(" ")
    except ValueError as e:
        raise _Refused(400, "That isn't an HTTP request") from e
    if not version.startswith("HTTP/1."):
        raise _Refused(400, "That isn't an HTTP/1 request")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        name, colon, value = line.partition(":")
        name = name.strip().lower()
        if not colon or not name:
            raise _Refused(400, "A header is malformed")
        if name in headers and name in SINGLE:
            raise _Refused(400, f"The request has {name} twice")
        headers[name] = value.strip()
    if "transfer-encoding" in headers:
        raise _Refused(400, "Send the body with a Content-Length")
    length = headers.get("content-length", "0")
    if not length.isdigit():
        raise _Refused(400, "Content-Length isn't a number")
    url = urlsplit(target)
    if int(length) > (PASTE_LIMIT if url.path == "/paste" else BODY_LIMIT):
        raise _Refused(413, "The request's body is too long")
    body = await reader.readexactly(int(length)) if int(length) else b""
    return _Request(method, url.path, parse_qs(url.query), headers, body)


class HtmlView:
    """The HTML view of a session: its server, and the pages following the viewer.

    Args:
        session: The viewer's session.
        port: The port to listen on (default `SWEET_HTML_PORT`, or else a free one).
        viewer: The viewer it follows, a guest's (see `ViewerApp.run_guest`); by default,
            the host's.
    """

    def __init__(self, session: Session, *, port: int | None = None, viewer: Any = None) -> None:
        self.session = session
        self.viewer = viewer
        self.token = secrets.token_urlsafe(24)
        self.port = port_from_env() if port is None else port
        self._server: asyncio.Server | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._unsubscribe: Any = None
        self._clients: list[_Client] = []
        self._launcher: Path | None = None
        # What the pages are sent, and what it was made from
        self._parts: dict[str, str] = {}
        self._extra: dict[str, Any] = {}
        self._signature: str | None = None
        self._keys: dict[str, str] = {}

    @property
    def url(self) -> str:
        """The page's link (with the token)."""
        return f"http://{HOST}:{self.port}/?token={self.token}"

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def following(self) -> int:
        """Pages following the viewer (one, or none)."""
        return len(self._clients)

    def launcher(self) -> str:
        """A file's URL that sends the browser to the page: the viewer opens this, so the
        token isn't in the browser's command line (where other users can read it)."""
        if self._launcher is None:
            fd, name = tempfile.mkstemp(prefix="sweet-", suffix=".html")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(pages.launcher(self.url))
            self._launcher = Path(name)
        return self._launcher.as_uri()

    async def start(self) -> None:
        """Listen (on `port`, or a free port, which `port` is then)."""
        self._loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(self._handle, HOST, self.port, limit=HEAD_LIMIT)
        self.port = self._server.sockets[0].getsockname()[1]
        self._unsubscribe = self.session.subscribe(self._on_event)

    async def stop(self) -> None:
        """Tell the pages the viewer has closed, and stop listening."""
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        clients, self._clients = self._clients, []
        for client in clients:
            with contextlib.suppress(Exception):
                client.writer.write(_event("closed", {}))
                await asyncio.wait_for(client.writer.drain(), 1)
            client.writer.close()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        server, self._server = self._server, None
        if server is not None:
            server.close()
            close_clients = getattr(server, "close_clients", None)  # (Python 3.13)
            if close_clients is not None:
                close_clients()
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(server.wait_closed(), 1)
        if self._launcher is not None:
            self._launcher.unlink(missing_ok=True)
            self._launcher = None

    def _on_event(self, event: str, data: dict[str, Any]) -> None:
        """Any change in the session: look now, not at the next tick. (From any thread.)"""
        if self._loop is None or not self._clients:
            return
        with contextlib.suppress(RuntimeError):  # (The loop has closed)
            self._loop.call_soon_threadsafe(self._wake.set)

    # -- requests -----------------------------------------------------------------------

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                request = await asyncio.wait_for(_read(reader), READ_TIMEOUT)
                self._check(request)
            except _Refused as e:
                writer.write(_response(e.status, str(e)))
                await writer.drain()
                return
            except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                return
            if request.path == "/events" and request.method == "GET":
                if self._token((request.query.get("token") or [None])[0]):
                    await self._stream(reader, writer)
                    return
                writer.write(_response(403, STALE))
                await writer.drain()
            else:
                writer.write(self._answer(request))
                await writer.drain()
        except ConnectionError:  # (The page went first)
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), 1)

    def _check(self, request: _Request) -> None:
        """Refuse a request for another host (a web page's, through DNS rebinding), and a
        post from another page."""
        host = request.headers.get("host", "")
        try:
            hostname = urlsplit(f"//{host}").hostname
        except ValueError:
            hostname = None
        if hostname not in (HOST, "localhost"):
            raise _Refused(403, "The HTML view answers requests for this machine only")
        origin = request.headers.get("origin")
        if origin is not None and origin != f"http://{host}":
            raise _Refused(403, "The HTML view answers its own page only")
        if request.method == "POST" and origin is None:
            raise _Refused(403, "The HTML view answers its own page only")

    def _token(self, given: str | None) -> bool:
        return given is not None and hmac.compare_digest(given.encode(), self.token.encode())

    def _view(self, sheet: str) -> Any:
        """The view of `sheet` the page shows: its viewer's (a guest has views of its own)."""
        views = getattr(self.viewer, "views", None) or {}
        return views[sheet] if sheet in views else self.session.view_for(sheet)

    def _answer(self, request: _Request) -> bytes:
        token = (request.query.get("token") or [None])[0]
        if request.path == "/":
            if request.method != "GET":
                return _response(405, "Use GET", headers={"Allow": "GET"})
            if not self._token(token):
                return _response(403, pages.refused(STALE), "text/html; charset=utf-8")
            return _response(200, pages.page(self.token), "text/html; charset=utf-8")
        if request.path == "/sweet.js":
            if request.method != "GET":
                return _response(405, "Use GET", headers={"Allow": "GET"})
            return _response(200, pages.JS, "text/javascript; charset=utf-8")
        posts = {
            "/goto": self._goto,
            "/cell": lambda r: self._change(r, "sheet, row, id, column, and basis", self._cell),
            "/edit": lambda r: self._change(r, "sheet, id, column, basis, and text", self._edit),
            "/cells": lambda r: self._change(r, "sheet, basis, selection, and text", self._cells),
            "/paste": lambda r: self._change(r, "sheet, basis, selection, and text", self._paste),
            "/copy": lambda r: self._change(r, "sheet and selection", self._copy, wake=False),
            "/undo": lambda r: self._change(r, "sheet, basis, and redo", self._undo),
            "/step": lambda r: self._change(r, "sheet and text", self._step),
            "/decide": lambda r: self._change(r, "sheet, proposal, and accept", self._decide),
        }
        if request.path in posts:
            if request.method != "POST":
                return _response(405, "Use POST", headers={"Allow": "POST"})
            return posts[request.path](request)
        return _response(404, "There's nothing here")

    def _post(self, request: _Request, fields: str) -> dict[str, Any]:
        """A post's object (raising `_Refused` if the token is stale, or the body isn't an
        object, of `fields`)."""
        if not self._token(request.headers.get("x-sweet-token")):
            raise _Refused(403, STALE)
        kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind != "application/json":
            raise _Refused(415, "Send JSON")
        try:
            given = json.loads(request.body)
        except (ValueError, UnicodeDecodeError) as e:
            raise _Refused(400, "That isn't JSON") from e
        if not isinstance(given, dict):
            raise _Refused(400, f"Send an object: {fields}")
        return given

    def _goto(self, request: _Request) -> bytes:
        """Move the viewer's cursor where the page was clicked (selecting, from where it was
        or from the `anchor` a drag started at), answering with the selection then."""
        try:
            where = self._post(request, "sheet, row, and column")
            sheet = _sheet(where)
            row = _count(where, "row", "a row's position", optional=True)
            column = _string(where, "column", "a column's name", optional=True)
            extend = _flag(where, "extend", default=False)
            anchor = where.get("anchor")
            if anchor is not None:
                if not isinstance(anchor, list) or len(anchor) != 2:
                    raise _Refused(400, "anchor must be a row's position and a column's name")
                anchor = (
                    _count({"anchor": anchor[0]}, "anchor", "a row's position"),
                    _string({"anchor": anchor[1]}, "anchor", "a column's name"),
                )
        except _Refused as e:
            return _response(e.status, str(e))
        try:
            moved = self.session.goto(
                sheet, row=row, column=column, extend=extend, anchor=anchor, viewer=self.viewer
            )
        except PolicyError as e:
            return _response(403, str(e))
        except SessionError as e:
            return _response(400, str(e))
        except Exception as e:  # (The viewer's own trouble)
            return _response(500, f"The viewer couldn't move there: {e}")
        self._wake.set()  # (The page sees where at once)
        return _json(200, {"selection": moved.get("selection")})

    # -- changes from the page ----------------------------------------------------------

    def _change(
        self,
        request: _Request,
        fields: str,
        change: Callable[[dict[str, Any]], Any],
        *,
        wake: bool = True,
    ) -> bytes:
        """Answer a post asking for a change (`change(its object)`): with what's said of it,
        as JSON, or why it can't be made. 409 is for a change out of step with the viewer
        (with JSON asking, for one to confirm), 403 one not allowed, 400 one that's wrong.
        (Without `wake`, it's a request that changes nothing: the page isn't sent anything
        for it.)"""
        try:
            answer = change(self._post(request, fields))
        except _Refused as e:
            return _response(e.status, str(e))
        except Unconfirmed as e:
            return _json(409, {"confirm": str(e)})
        except Conflict as e:
            return _response(409, str(e))
        except PolicyError as e:
            return _response(403, str(e))
        except SessionError as e:
            return _response(400, str(e))
        except Exception as e:  # (The viewer's own trouble)
            return _response(500, f"The viewer couldn't do that: {e}")
        if wake:
            self._wake.set()  # (The page sees the change at once)
        return _json(200, answer)

    def _same_rows(self, sheet: str, given: dict[str, Any]) -> str:
        """The sheet's basis, if it's the one the page was shown (else `Conflict`)."""
        basis = _string(given, "basis", "the grid's (its data-basis)")
        ws = self.session.workspace
        if sheet not in ws._workbook.sheets or basis != _basis(ws, sheet):
            raise Conflict(CHANGED)
        return basis

    def _cell(self, given: dict[str, Any]) -> dict[str, Any]:
        """A cell's value, to edit: the one in row `row` (its position in the view) and
        `column`, if it's still the row with `id` (its place in the data)."""
        sheet = _sheet(given)
        row = _count(given, "row", "a row's position")
        row_id = _count(given, "id", "a row's place in the data")
        column = _string(given, "column", "a column's name")
        why = self.session.page_change(sheet, viewer=self.viewer)
        if why:
            raise Conflict(why)
        view = self._view(sheet)
        if is_internal(column) or column not in view.columns:
            raise SessionError(f"Unknown column '{column}'")
        basis = self._same_rows(sheet, given)
        found = view.fetch(row, 1)
        if found.height == 0 or ROW_ID not in found.columns or found[ROW_ID][0] != row_id:
            raise Conflict(MOVED)
        value = found[column][0]
        kind = short_type(view.schema[column])
        return {"text": typed_text(value), "type": kind, "id": row_id, "column": column,
                "basis": basis}  # fmt: skip

    def _edit(self, given: dict[str, Any]) -> dict[str, Any]:
        """Set a cell (as `_cell` gave it) to `text`, read as its column's type."""
        sheet = _sheet(given)
        row_id = _count(given, "id", "a row's place in the data")
        column = _string(given, "column", "a column's name")
        text = _string(given, "text", "the cell's value, as text")
        self._same_rows(sheet, given)
        return self.session.page_edit(sheet, row_id, column, text, viewer=self.viewer)

    def _selected(self, given: dict[str, Any], what: str) -> tuple[str, dict[str, Any], str]:
        """The sheet, the selection, and the text of a change to the selected cells (if the
        sheet's steps are the ones the page was shown: the viewer checks the selection)."""
        sheet, selection = _sheet(given), _selection(given)
        text = _string(given, "text", what)
        self._same_rows(sheet, given)
        return sheet, selection, text

    def _cells(self, given: dict[str, Any]) -> dict[str, Any]:
        """Set the selected cells to `text`, read as their columns' types."""
        sheet, selection, text = self._selected(given, "the cells' value, as text")
        return self.session.page_cells(sheet, selection, text, viewer=self.viewer)

    def _paste(self, given: dict[str, Any]) -> dict[str, Any]:
        """Paste `text`: a value into the selected cells, or a table (from a spreadsheet)
        where `place` says (asking where, without it), its first row as names with
        `header`."""
        sheet, selection, text = self._selected(given, "what was pasted, as text")
        place = _string(given, "place", "cells, rows, or sheet", optional=True)
        header = _flag(given, "header") if given.get("header") is not None else None
        return self.session.page_paste(
            sheet, selection, text, place=place, header=header, viewer=self.viewer
        )

    def _copy(self, given: dict[str, Any]) -> dict[str, Any]:
        """The selected cells, as text and as an HTML table, if they're still the selection
        the page was shown (whatever the viewer's in control of: it changes nothing)."""
        sheet, selection = _sheet(given), _selection(given)
        return self.session.page_copy(sheet, selection, viewer=self.viewer)

    def _undo(self, given: dict[str, Any]) -> dict[str, Any]:
        """Undo the last change to the sheet (or redo the last undone), if the sheet's steps
        are the ones the page was shown (so it's the change the page said it would undo)."""
        sheet = _sheet(given)
        redo = _flag(given, "redo", default=False)
        self._same_rows(sheet, given)
        return self.session.page_undo(sheet, redo=redo, viewer=self.viewer)

    def _step(self, given: dict[str, Any]) -> dict[str, Any]:
        """Run a line of steps, as the viewer's command line (:) does."""
        sheet = _sheet(given)
        text = _string(given, "text", "a line of steps")
        return self.session.page_line(sheet, text, viewer=self.viewer)

    def _decide(self, given: dict[str, Any]) -> dict[str, Any]:
        """Accept or reject a proposal (one that breaks error rules, once it's confirmed)."""
        sheet = _sheet(given)
        proposal = _string(given, "proposal", "a proposal's id")
        accept, confirmed = _flag(given, "accept"), _flag(given, "confirmed", default=False)
        return self.session.page_decide(
            sheet, proposal, accept, confirmed=confirmed, viewer=self.viewer
        )

    async def _stream(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Send the page its parts as they change, until it goes (or a newer page comes)."""
        headers = {**SECURITY, "Content-Type": "text/event-stream; charset=utf-8"}
        head = ["HTTP/1.1 200 OK", *(f"{k}: {v}" for k, v in headers.items())]
        writer.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + b"retry: 2000\n\n")
        await writer.drain()
        older, self._clients = self._clients, []
        for client in older:  # (One page follows the viewer: the newest)
            with contextlib.suppress(Exception):
                client.writer.write(_event("moved", {}))
                await asyncio.wait_for(client.writer.drain(), 1)
            client.writer.close()
        client = _Client(writer)
        self._clients.append(client)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._follow())
        self._wake.set()
        try:
            await reader.read()  # (Until the page goes)
        finally:
            if client in self._clients:
                self._clients.remove(client)

    # -- following the viewer -----------------------------------------------------------

    async def _follow(self) -> None:
        while self._clients:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), TICK)
            self._wake.clear()
            try:
                await self._render()
            except Exception as e:  # (The page shows why, till something changes)
                self._parts["grid"] = parts.problem(f"The HTML view can't show this: {e}")
            await self._send()

    async def _send(self) -> None:
        now = time.monotonic()
        for client in list(self._clients):
            changed = {k: v for k, v in self._parts.items() if client.sent.get(k) != v}
            extra = {k: v for k, v in self._extra.items() if client.sent.get(k) != v}
            try:
                if changed or extra:
                    update = {"parts": changed, **self._extra}
                    client.writer.write(_event("update", update))
                    client.sent.update(changed)
                    client.sent.update(self._extra)
                elif now - client.last > KEEPALIVE:
                    client.writer.write(b": ping\n\n")
                else:
                    continue
                client.last = now
                await asyncio.wait_for(client.writer.drain(), 5)
            except Exception:  # (The page has gone, or stopped reading)
                if client in self._clients:
                    self._clients.remove(client)
                client.writer.close()

    async def _render(self) -> None:
        """Make the parts again, those whose sources changed since they were made."""
        session = self.session
        state = session.screen(images=True, host=True, viewer=self.viewer)
        sheet = state.get("sheet")
        ws = session.workspace
        if not sheet or sheet not in ws._workbook.sheets:
            signature = json.dumps(state, default=str, sort_keys=True)
            if signature != self._signature:
                self._signature, self._keys = signature, {}
                self._parts = {"bar": parts.bar(state), "grid": parts.nothing(), "steps": "",
                               "rules": "", "table": "", "plot": "", "panel": ""}  # fmt: skip
                self._extra = {"title": "sweet", "cursor": None, "locked": NOTHING,
                               "selection": None, "undo": "", "redo": "",
                               "version": None}  # fmt: skip
            return
        view = self._view(sheet)
        steps, table, pending = ws.steps(sheet), ws.table_steps(sheet), ws.pending(sheet)
        basis = json.dumps(
            [
                [s.to_dict() for s in steps],
                [s.to_dict() for s in table],
                [[p.id, p.author, p.step.to_dict()] for p in pending],
            ],
            default=str,
            sort_keys=True,
        )
        rules = [[r.name, r.column, r.check, r.severity] for r in ws.rules(sheet)]
        rules.append(ws.rules_source(sheet))  # (Rules set change nothing else here)
        plot = ws.plot(sheet)
        plot = plot.to_dict() if plot is not None else None
        columns = state.get("columns") or []
        stats = sum(view.cached_stats(c) is not None for c in columns)
        try:
            # (Why the page can't change it, if it can't)
            locked = session.page_change(sheet, viewer=self.viewer)
        except SessionError as e:
            locked = str(e)
        history = [ws.undoable(sheet), ws.undoable(sheet, redo=True)]
        undo, redo = (op_label(op) if op is not None else "" for op in history)
        signature = json.dumps(
            [state, view.version, stats, basis, rules, plot, locked, undo, redo],
            default=str,
            sort_keys=True,
        )
        if signature == self._signature:
            return
        self._signature = signature  # (Set first: what fails waits for the next change)
        at_step = view.at_step if state.get("mode") == "history" else None
        made = {"bar": parts.bar(state, at_step=at_step)}
        editable = "" if locked else _basis(ws, sheet)
        made["grid"] = await asyncio.to_thread(self._grid, state, view, editable)
        key = json.dumps([sheet, basis, rules, at_step, state.get("proposal")], default=str)
        if self._keys.get("steps") != key:
            made["steps"] = await asyncio.to_thread(
                self._steps, steps, table, pending, at_step, state.get("proposal")
            )
            self._keys["steps"] = key
        mode, rows = state.get("mode"), state.get("total_rows")
        key = json.dumps([sheet, basis, rules, mode, at_step, id(view.diff), rows], default=str)
        if self._keys.get("rules") != key:
            made["rules"] = await asyncio.to_thread(self._rules, sheet, view, state)
            self._keys["rules"] = key
        key = json.dumps([sheet, basis, state.get("table_panel")], default=str)
        if self._keys.get("table") != key:
            made["table"] = await asyncio.to_thread(
                self._table, sheet, state.get("table_panel") or "", table, pending
            )
            self._keys["table"] = key
        key = json.dumps([sheet, plot, basis, view.version], default=str)
        if self._keys.get("plot") != key:
            made["plot"] = await asyncio.to_thread(self._plot, sheet)
            self._keys["plot"] = key
        made["panel"] = self._panel(state)
        self._parts.update(made)
        cursor, chosen = state.get("cursor") or {}, state.get("selection")
        self._extra = {
            "title": f"{sheet} · sweet",
            "cursor": [sheet, cursor.get("row"), cursor.get("column")],
            "locked": locked,
            # (Sent back with a change to the selected cells: what they are, as shown)
            "selection": {**chosen, "sort": state.get("sort") or []} if chosen else None,
            "undo": undo,
            "redo": redo,
            # (The data's version: a copy the page made of the selected cells is stale once
            # it changes)
            "version": view.version,
        }

    def _grid(self, state: dict[str, Any], view: Any, basis: str = "") -> str:
        """The grid part (in a thread: it reads rows, which may not be loaded yet), with the
        sheet's `basis` if the page may edit its cells ("" if it can't now)."""
        sheet, columns = state["sheet"], state.get("columns") or []
        if not columns:
            return parts.nothing("This sheet has no columns yet.")
        first, last = state.get("visible_rows") or [0, 0]
        rows = view.fetch(first, max(last - first, ROWS))
        cursor = state.get("cursor") or {}
        selection = None
        chosen = state.get("selection") or {}
        if chosen and (chosen["rows"][1] - chosen["rows"][0] > 1 or len(chosen["columns"]) > 1):
            selection = (chosen["rows"][0], chosen["rows"][1] - 1, list(chosen["columns"]))
        badges: dict[str, str] = {}
        if not view.read_only:
            pii, masked = self.session.pii(sheet), self.session.masked_columns(sheet, EVERY_AGENT)
            badges = {c: "PII?" for c in columns if c in pii}
            badges |= {c: "🔒" for c in columns if c in masked}
        diff = view.diff if view.diff_rows else None
        return parts.grid(
            parts.GridData(
                sheet=sheet,
                columns=columns,
                schema=dict(view.schema),
                rows=rows,
                first=first,
                total=state.get("total_rows", 0),
                known=bool(state.get("row_count_known")),
                onscreen=(first, last),
                cursor=(cursor.get("row", 0), cursor.get("column")),
                selection=selection,
                sort=[(s["column"], s["descending"]) for s in state.get("sort") or []],
                highlights=[h for h in state.get("highlights") or [] if h.get("sheet") == sheet],
                badges=badges,
                stats={c: view.cached_stats(c) for c in columns},
                added=list(diff.added_columns) if diff is not None else [],
                removed=list(diff.removed_columns) if diff is not None else [],
                shown=parts.column_window(columns, cursor.get("column"), COLUMNS),
                basis=basis,
            )
        )

    def _steps(
        self,
        steps: list[Any],
        table: list[TableStep],
        pending: list[Any],
        at_step: int | None,
        previewing: str | None,
    ) -> str:
        """The steps part, with the first `DIFFS` data proposals' diffs (in a thread)."""
        ws, shown, diffs = self.session.workspace, [], 0
        for proposal in pending:
            tabled = isinstance(proposal.step, TableStep)
            item = parts.Shown(proposal.id, proposal.step.label, proposal.author, tabled)
            item.note = str(getattr(proposal.step, "note", "") or "")
            item.rules = [(c.text(), _kind(c)) for c in proposal.guard or []]
            if not tabled and diffs < DIFFS:
                diffs += 1
                try:
                    item.diff = ws.preview_proposal(proposal.id)
                    item.sample = parts.sample_rows(item.diff, DIFF_ROWS)
                except Exception as e:  # (It doesn't apply: a column it needs has gone, say)
                    item.error = f"It can't be applied: {e}"
            shown.append(item)
        return parts.steps(steps, table, shown, at_step=at_step, previewing=previewing)

    def _rules(self, sheet: str, view: Any, state: dict[str, Any]) -> str:
        """The rules part, as the rules panel shows them: checked on the data in view (as a
        preview leaves it, with what it does to them, or as of a step), or "" for a sheet
        without rules (in a thread)."""
        ws = self.session.workspace
        rules = ws.rules(sheet)
        if not rules:
            return ""
        frame, notes = None, []
        preview = state.get("mode") == "preview" and view.diff is not None
        if preview:
            frame = view.base
            notes.append("As the change previewed leaves the data")
        elif state.get("mode") == "history" and view.at_step is not None:
            frame = view.base
            notes.append(f"As of step {view.at_step}")
        source = ws.rules_source(sheet)
        if source:
            notes.append(f"From {Path(source).name}")
        if ws._sheet(sheet).is_lazy:
            notes.append(f"Checked on the first {ws.RULE_ROWS:,} rows")
        title, changes, note = "Rules", None, " · ".join(notes)
        try:
            if preview:  # (A proposal's says; the person's is worked out, as the viewer does)
                at = state.get("proposal")
                proposal = next((p for p in ws.pending(sheet) if p.id == at), None)
                found = ws.rule_changes(frame, sheet_name=sheet) if at is None else (
                    proposal.guard or [] if proposal is not None else []
                )  # fmt: skip
                changes = [(c.text(), _kind(c)) for c in found]
            title = rule_report.title(rules, ws.check_rules(sheet, frame=frame))
            report = ws.rule_report(sheet, frame=frame)
            return parts.rules(title, parts.gt_html(report), changes=changes, note=note)
        except Exception as e:  # (The data's error: a step's, say)
            error = f"The rules can't be checked: {e}"
            return parts.rules(title, changes=changes, error=error, note=note)

    def _table(self, sheet: str, panel: str, table: list[TableStep], pending: list[Any]) -> str:
        """The table part, as the table panel shows the table (in a thread)."""
        ws = self.session.workspace
        if not table and not panel:
            return ""
        note = f"Made from the first {TABLE_ROWS} rows, as the table panel's table is"
        title = f"Table · {len(table)} table step{'s' * (len(table) != 1)}" if table else "Table"
        try:
            if panel.startswith("proposal "):
                at = panel.removeprefix("proposal ")
                proposal = next(p for p in pending if p.id == at)
                stack = [p.id for p in pending]
                where = f"{stack.index(at) + 1} of {len(stack)}: " if len(stack) > 1 else ""
                title = f"Proposed: {where}{proposal.step.label} ({proposal.author})"
                made = ws.preview_table_proposal(at, rows=TABLE_ROWS)
            elif panel.startswith("as of T"):
                n = int(panel.removeprefix("as of T"))
                title = f"Table as of T{n} (of {len(table)} table steps)"
                head = ws._sheet(sheet).frame.head(TABLE_ROWS)
                head = head.collect() if isinstance(head, pl.LazyFrame) else head
                made = build_table(head, table[:n])
            else:
                made = ws.build_table(sheet, rows=TABLE_ROWS)
            return parts.table(title, parts.gt_html(made), note=note)
        except Exception as e:  # (A step's error, or the data's)
            return parts.table(title, error=f"The table can't be made: {e}")

    def _panel(self, state: dict[str, Any]) -> str:
        """The panel part: the plugin's panel the viewer shows, as it last drew it, or "" if
        it shows none."""
        name = state.get("plugin_panel")
        if not name:
            return ""
        title, note = name, ""
        if name in PANELS:
            title, owner = PANELS.get(name).title, PANELS.owner(name)
            note = f"From the plugin {owner}" if owner else ""
        text = state.get("panel_text") or ""
        if state.get("panel_failed"):
            return parts.panel(title, error=f"The panel can't be drawn: {text}", note=note)
        return parts.panel(title, text, image=state.get("panel_image"), note=note)

    def _plot(self, sheet: str) -> str:
        """The plot part, the sheet's plot as its SVG (in a thread)."""
        ws = self.session.workspace
        if ws.plot(sheet) is None:
            return ""
        try:
            return parts.plot(svg(ws.build_plot(sheet)))
        except Exception as e:  # (Its column has gone, say, or no row has a value of it)
            return parts.plot(error=f"The plot can't be drawn: {e}")
