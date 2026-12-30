"""`sweet web`: the viewer in a browser, through textual-serve's page.

Each browser tab is another viewer of a session, as `sweet attach` is: the page's terminal
sends its keys over a WebSocket, this server relays them to the session's process, which
runs the viewer (a guest: see `sweet.ui.viewer.guest`), and the screen comes back the same
way. The page and its terminal are textual-serve's; it runs no process of its own here.

The link printed carries a token, made for this server, and the page keeps it as a cookie
(HttpOnly, SameSite=Strict) once it's opened: requests without it get a 403, as do
WebSockets from another site's page.

A link the viewer opens (`"open_url"`) opens in the browser. Its HTML view's (B: a link to
the session's machine, `"local"`) opens only if this server is on that machine too, and
not on a network (where the browser's another machine's), and the viewer's told if it did
(`"opened"`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import secrets
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .attach import open_viewer
from .client import RemoteError
from .registry import SessionInfo, find_session

if TYPE_CHECKING:
    from aiohttp import web

#: The cookie the page keeps the token in
COOKIE = "sweet-web"
#: Where `sweet web` listens unless told otherwise
HOST, PORT = "localhost", 8000
#: The hosts that are this machine (anywhere else, the link crosses a network)
LOCAL = frozenset({"localhost", "127.0.0.1", "::1"})


class NoWeb(ImportError):
    """textual-serve (with aiohttp) isn't installed."""


def _assets() -> tuple[Path, Path]:
    """textual-serve's static files and templates."""
    try:
        import aiohttp  # noqa: F401
        import aiohttp_jinja2  # noqa: F401
        import textual_serve
    except ImportError as e:
        raise NoWeb(
            f"sweet web needs textual-serve ({e}). Install it with: pip install 'sweet-data[web]'"
        ) from e
    base = Path(textual_serve.__file__).parent
    return base / "static", base / "templates"


def _int(text: str | None, default: int) -> int:
    try:
        return max(int(text or ""), 1)
    except ValueError:
        return default


class WebServer:
    """Serves the viewer of the session `info` to browsers, at `host` and `port` (0 picks a
    free one), each as a viewer called `name` ("web", "web-2", ...)."""

    def __init__(
        self,
        info: SessionInfo,
        *,
        host: str = HOST,
        port: int = PORT,
        name: str = "web",
        title: str = "Sweet",
    ) -> None:
        self.info = info
        self.host, self.port = host, port
        self.name, self.title = name, title
        self.token = secrets.token_urlsafe(24)
        self.static, self.templates = _assets()
        self._runner: web.AppRunner | None = None
        self._sockets: set[web.WebSocketResponse] = set()

    @property
    def url(self) -> str:
        """The link to open (with the token)."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}/?token={self.token}"

    def application(self) -> web.Application:
        import aiohttp_jinja2
        import jinja2
        from aiohttp import web

        app = web.Application()
        aiohttp_jinja2.setup(app, loader=jinja2.FileSystemLoader(self.templates))
        app.add_routes(
            [
                web.get("/", self.index),
                web.get("/ws", self.websocket),
                web.static("/static", self.static),
            ]
        )
        return app

    async def start(self) -> None:
        from aiohttp import web

        self._runner = web.AppRunner(self.application(), access_log=None, shutdown_timeout=3)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        if self.port == 0:
            self.port = self._runner.addresses[0][1]

    async def stop(self) -> None:
        for socket in list(self._sockets):
            with contextlib.suppress(Exception):
                await socket.close()
        if self._runner is not None:
            await self._runner.cleanup()

    def _allowed(self, request: web.Request) -> bool:
        return hmac.compare_digest(request.cookies.get(COOKIE, ""), self.token)

    async def index(self, request: web.Request) -> web.StreamResponse:
        import aiohttp_jinja2
        from aiohttp import web

        font = request.query.get("fontsize")
        if "token" in request.query:  # (Kept as a cookie, and out of the address bar)
            if not hmac.compare_digest(request.query["token"], self.token):
                raise web.HTTPForbidden(text="That link's token is wrong (sweet web printed it)")
            found = web.HTTPSeeOther(f"/?fontsize={_int(font, 16)}" if font else "/")
            found.set_cookie(COOKIE, self.token, httponly=True, samesite="Strict")
            raise found
        if not self._allowed(request):
            raise web.HTTPForbidden(text="Open the link sweet web printed (it has a token)")
        scheme = "wss" if request.secure else "ws"
        context = {
            "font_size": _int(font, 16),
            "app_websocket_url": f"{scheme}://{request.host}/ws",
            "config": {"static": {"url": "/static/"}},
            "application": {"name": self.title},
        }
        response = aiohttp_jinja2.render_template("app_index.html", request, context)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    async def websocket(self, request: web.Request) -> web.StreamResponse:
        from aiohttp import WSMsgType, web

        from ..ui.viewer.guest import meta, packet

        origin = request.headers.get("Origin")
        if not self._allowed(request) or (
            origin is not None and origin.split("://", 1)[-1] != request.host
        ):
            raise web.HTTPForbidden()
        socket = web.WebSocketResponse(heartbeat=15)
        await socket.prepare(request)
        self._sockets.add(socket)
        viewer = {
            "name": self.name,
            "width": _int(request.query.get("width"), 80),
            "height": _int(request.query.get("height"), 24),
            "colors": "truecolor",
            "web": True,
            "term_program": "textual",
        }
        try:
            reader, writer, _ = await open_viewer(self.info, viewer)
        except (OSError, RemoteError) as e:
            await socket.send_bytes(f"\r\n  {e}\r\n".encode())
            await socket.close()
            return socket
        screen = asyncio.create_task(self._screen(reader, writer, socket))
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    kind, *data = json.loads(message.data)
                except (ValueError, TypeError):
                    continue
                said = data[0] if data else None
                if kind == "stdin" and isinstance(said, str):
                    writer.write(packet(b"D", said.encode("utf-8")))
                elif kind == "resize" and isinstance(said, dict):
                    width, height = (_int(str(said.get(k)), 24) for k in ("width", "height"))
                    writer.write(meta({"type": "resize", "width": width, "height": height}))
                elif kind == "ping":
                    await socket.send_json(["pong", said])
                elif kind in ("focus", "blur"):
                    writer.write(meta({"type": kind}))
        finally:
            with contextlib.suppress(Exception):
                writer.write(meta({"type": "quit"}))
                writer.close()
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(screen, 3)
            self._sockets.discard(socket)
        return socket

    async def _screen(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        socket: web.WebSocketResponse,
    ) -> None:
        """The viewer's screen, to the browser, until it stops; then close the page's socket.
        A link the viewer opens goes to the browser; its HTML view's only if the browser's on
        the session's machine (see the module docstring), and the viewer's told if it did."""
        from ..ui.viewer.guest import Packets, meta

        packets = Packets()
        here = self.host in LOCAL and not self.info.forwarded
        try:
            while data := await reader.read(65536):
                for kind, payload in packets.feed(data):
                    if kind == b"D":
                        await socket.send_bytes(payload)
                    elif kind == b"M":
                        with contextlib.suppress(ValueError):
                            said = json.loads(payload)
                            if said.get("type") == "open_url":
                                local = bool(said.get("local"))
                                if here or not local:
                                    where = {"url": said.get("url"), "new_tab": said.get("new_tab")}
                                    await socket.send_str(json.dumps(["open_url", where]))
                                if local:
                                    writer.write(meta({"type": "opened", "ok": here}))
        except (ConnectionError, RuntimeError):  # (The page closed as it went)
            pass
        finally:
            await socket.close()


async def serve(
    *,
    targets: list[str] | None = None,
    session: str | None = None,
    host: str = HOST,
    port: int = PORT,
    name: str = "web",
    say: Callable[[str], None] | None = None,
    started: asyncio.Event | None = None,
    stop: asyncio.Event | None = None,
) -> None:
    """Serve a session's viewer to browsers until `stop` is set (or the session ends).

    With `targets`, the session is a new one, of a viewer with no one at it (headless, in
    this process), which opens them; whoever's first at a browser has control. Otherwise
    it's the running session `session` (or the most recent). `say` is told the link once
    it's served, and `started` is set then.

    Raises:
        ConnectionError: No such session runs (or the new one couldn't start).
        NoWeb: textual-serve isn't installed.
    """
    _assets()
    stop = stop or asyncio.Event()
    viewer = task = None
    if targets:
        from ..ui.viewer import ViewerApp

        viewer = ViewerApp(targets, session=session or "")
        viewer.session.unattended = True
        task = asyncio.create_task(viewer.run_async(headless=True, size=(120, 40)))
        for _ in range(300):  # (Until its session's socket is up)
            if (viewer.server is not None and viewer.server.info is not None) or task.done():
                break
            await asyncio.sleep(0.05)
        if viewer.server is None or viewer.server.info is None:
            if not task.done():
                viewer.exit()
                await task
            raise ConnectionError("The session couldn't start its socket")
        info = viewer.server.info
    else:
        info = find_session(session)
        if info is None:
            raise ConnectionError(
                "No running Sweet session found"
                + (f" named '{session}'" if session else "")
                + " (give files to open instead, or sweet sessions lists them)"
            )
    server = WebServer(info, host=host, port=port, name=name, title=f"Sweet: {info.name}")
    try:
        await server.start()
        (say or _print)(server.url)
        if started is not None:
            started.set()
        while not stop.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), 1)
            if (task is not None and task.done()) or (task is None and not info.alive):
                break
    finally:
        if viewer is not None and task is not None:  # (Its guests first, saying goodbye)
            if not task.done():
                viewer.exit()
            with contextlib.suppress(Exception):
                await task
        await server.stop()


def _print(text: str) -> None:
    # (Not to `sys.stdout`: a viewer running here, headless, redirects it as it runs)
    sys.__stdout__.write(text + "\n")
    sys.__stdout__.flush()


def run(**kwargs: Any) -> None:
    """`serve`, until Ctrl+C (or SIGTERM)."""
    import signal

    async def main() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for number in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(number, stop.set)
        await serve(stop=stop, **kwargs)

    asyncio.run(main())
