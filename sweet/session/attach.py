"""`sweet attach`: another viewer of a running session, in this terminal.

The session's process runs the viewer (a guest of its own: see `sweet.ui.viewer.guest`),
with its own cursor and panels, and this one relays: keys from the terminal to it, and its
screen back. Over SSH, the same runs on the session's machine (`ssh -t HOST sweet attach`),
so only the screen travels.

The viewer's HTML view (B) opens in this machine's browser, when the viewer asks (an
`"open_url"` that's `"local"`, a link to the session's machine) and the page is here to
open: not over SSH, nor through a forwarded session (the page is on the session's machine
then). The relay tells the viewer if it opened it (`"opened"`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .client import RemoteError
from .registry import SessionInfo, find_session


@dataclass
class Attached:
    """How a viewer's visit went: the session's and the viewer's names, and what the
    session said as it ended (a goodbye, or the viewer's error)."""

    session: str
    viewer: str
    said: list[dict[str, Any]] = field(default_factory=list)


def viewer_hello(name: str | None = None) -> dict[str, Any]:
    """What a viewer in this terminal says of itself: who's at it (`name`, else $USER), the
    terminal's size and colors, and how it shows images."""
    from rich.console import Console

    from ..ui.viewer.images import probe

    size = shutil.get_terminal_size()
    return {
        "name": name or os.environ.get("USER") or "",
        "width": size.columns,
        "height": size.lines,
        "colors": Console(file=sys.stdout).color_system,
        "images": probe(),
        "term_program": os.environ.get("TERM_PROGRAM", ""),
    }


async def open_viewer(
    info: SessionInfo, viewer: dict[str, Any]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, dict[str, Any]]:
    """Connect to the session as a viewer: the connection, once the session says yes, and
    what it said (the viewer's name, the session's, and who has control).

    Raises:
        RemoteError: The session said no (a wrong token, or no viewer to attach to).
    """
    reader, writer = await asyncio.open_unix_connection(info.socket)
    params = {"token": info.token, "viewer": viewer}
    hello = {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": params}
    writer.write((json.dumps(hello) + "\n").encode())
    await writer.drain()
    line = await reader.readline()
    try:
        reply = json.loads(line)
    except ValueError:
        reply = {"error": {"code": -32000, "message": "The session closed the connection"}}
    if "error" in reply:
        writer.close()
        raise RemoteError(reply["error"].get("code", -32000), reply["error"].get("message", ""))
    return reader, writer, reply.get("result") or {}


class Opener:
    """Opens the viewer's HTML view in this machine's browser, if it can: through a page of
    its own (a file only this user can read), so the link's token isn't on the browser's
    command line. `close` deletes the pages it made."""

    def __init__(self, info: SessionInfo) -> None:
        self.info = info
        self._pages: list[Path] = []

    def __call__(self, url: str) -> bool:
        from ..ui.html import can_open_browser, open_browser
        from ..ui.html.page import launcher

        if self.info.forwarded or not can_open_browser() or not url.startswith("http://"):
            return False  # (The page is on the session's machine, or there's no browser here)
        fd, name = tempfile.mkstemp(prefix="sweet-", suffix=".html")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(launcher(url))
        self._pages.append(Path(name))
        return open_browser(Path(name).as_uri())

    def close(self) -> None:
        for page in self._pages:
            page.unlink(missing_ok=True)
        self._pages.clear()


async def relay(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    keys: int = 0,
    screen: int = 1,
    opener: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Relay the terminal (`keys` its input, `screen` its output) until the viewer stops,
    and return what the session said as it ended. The terminal should be in raw mode.
    `opener(url)` opens the link to the viewer's HTML view, when it asks, saying if it did."""
    from ..ui.viewer.guest import Packets, meta, packet

    loop = asyncio.get_running_loop()
    said: list[dict[str, Any]] = []
    opening: set[asyncio.Task] = set()

    async def open_url(url: Any) -> None:
        ok = False
        if opener is not None and isinstance(url, str):
            with contextlib.suppress(Exception):
                ok = bool(await asyncio.to_thread(opener, url))
        if not writer.is_closing():
            writer.write(meta({"type": "opened", "ok": ok}))

    def typed() -> None:
        try:
            data = os.read(keys, 65536)
        except OSError:
            data = b""
        if not data:  # (The terminal's gone)
            loop.remove_reader(keys)
            writer.close()
            return
        writer.write(packet(b"D", data))

    def resized() -> None:
        with contextlib.suppress(OSError):
            size = os.get_terminal_size(screen)
            writer.write(meta({"type": "resize", "width": size.columns, "height": size.lines}))

    loop.add_reader(keys, typed)
    handled = []
    for number, handler in ((signal.SIGWINCH, resized), (signal.SIGTERM, writer.close),
                            (signal.SIGHUP, writer.close)):  # fmt: skip
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(number, handler)
            handled.append(number)
    packets = Packets()
    try:
        while data := await reader.read(65536):
            for kind, payload in packets.feed(data):
                if kind == b"D":
                    _write(screen, payload)
                elif kind == b"M":
                    with contextlib.suppress(ValueError):
                        message = json.loads(payload)
                        if message.get("type") in ("goodbye", "error"):
                            said.append(message)
                        elif message.get("type") == "open_url" and message.get("local"):
                            task = asyncio.create_task(open_url(message.get("url")))
                            opening.add(task)
                            task.add_done_callback(opening.discard)
    except ConnectionError:
        pass
    finally:
        for task in list(opening):
            task.cancel()
        loop.remove_reader(keys)
        for number in handled:
            loop.remove_signal_handler(number)
        writer.close()
    return said


def _write(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            view = view[os.write(fd, view) :]
        except BlockingIOError:
            continue


def attach(name: str | None = None, *, as_name: str | None = None) -> Attached:
    """Attach this terminal to the session `name` (or the most recent) as another viewer,
    as `as_name` (or $USER), until its viewer stops.

    Raises:
        ConnectionError: No such session runs.
        RemoteError: The session said no.
    """
    import termios
    import tty

    from ..ui.viewer.guest import RESTORE

    info = find_session(name)
    if info is None:
        raise ConnectionError(
            "No running Sweet session found"
            + (f" named '{name}'" if name else "")
            + " (sweet sessions lists them)"
        )

    async def visit() -> Attached:
        reader, writer, said = await open_viewer(info, viewer_hello(as_name))
        visited = Attached(said.get("session", info.name), said.get("viewer", ""))
        saved = termios.tcgetattr(0)
        opener = Opener(info)
        try:
            tty.setraw(0)
            visited.said = await relay(reader, writer, opener=opener)
        finally:
            termios.tcsetattr(0, termios.TCSADRAIN, saved)
            _write(1, RESTORE.encode())  # (As the viewer would have, had it said goodbye)
            opener.close()
        return visited

    return asyncio.run(visit())


def over_ssh(host: str, name: str | None, as_name: str | None, sweet: str = "sweet") -> list[str]:
    """The command that attaches on `host`, over SSH: there, `sweet` (the command that runs
    Sweet on that machine, like "uvx --from sweet-data sweet") attaches to its session, so
    only the screen travels."""
    import shlex

    command = [*shlex.split(sweet), "attach", *([name] if name else [])]
    command += ["--as", as_name] if as_name else []
    return ["ssh", "-t", "--", host, shlex.join(command)]
