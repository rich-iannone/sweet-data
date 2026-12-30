"""Guest viewers: another person's viewer of a running session (`sweet attach`).

A guest is a `ViewerApp` in the host's process, sharing its workspace and session, with
its own views, cursor and panels. Its screen goes to the attaching client over the
session's socket, and the client's keys come back, as packets: a type byte (``D`` for
terminal data, ``M`` for JSON metadata), the payload's length (4 bytes, big-endian), and
the payload. (It's the framing of Textual's web driver, so a browser's textual-serve
client relays as it is.)

Metadata from the client: ``{"type": "resize", "width": ..., "height": ...}``,
``"focus"``, ``"blur"``, ``"quit"``, and ``"opened"`` (with ``"ok"``: whether it opened the
link to the viewer's HTML view). To it: ``"exit"`` (the viewer stopped), ``"goodbye"`` and
``"error"`` (with a ``"text"`` to show once the screen is restored), and ``"open_url"``
(with ``"url"`` and ``"new_tab"``, for a browser; ``"local"`` for the HTML view's, a link
to this machine, which the client says if it opened).
"""

from __future__ import annotations

import asyncio
import json
from codecs import getincrementaldecoder
from typing import TYPE_CHECKING, Any

from textual import events, messages
from textual._xterm_parser import XTermParser
from textual.driver import Driver
from textual.geometry import Size

if TYPE_CHECKING:
    from textual.app import App

#: Turned on as a viewer starts, and off as it stops (in reverse): mouse reports, bracketed
#: paste, and, in a terminal, focus reports
MOUSE = ("\x1b[?1000h", "\x1b[?1003h", "\x1b[?1015h", "\x1b[?1006h")
PASTE, FOCUS = "\x1b[?2004h", "\x1b[?1004h"
#: What a client writes to its terminal if the viewer stops without saying (the connection
#: drops): the main screen and the cursor back, and every report off
RESTORE = (
    "\x1b[?2004l\x1b[?1000l\x1b[?1003l\x1b[?1015l\x1b[?1006l\x1b[?1004l\x1b[?1049l\x1b[?25h"
)


def packet(kind: bytes, payload: bytes) -> bytes:
    return kind + len(payload).to_bytes(4, "big") + payload


def meta(data: dict[str, Any]) -> bytes:
    return packet(b"M", json.dumps(data).encode("utf-8"))


class Packets:
    """The packets in a stream, from its bytes as they come."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[tuple[bytes, bytes]]:
        """The packets `data` completes, as (type, payload)."""
        self._buffer += data
        found = []
        while len(self._buffer) >= 5:
            end = 5 + int.from_bytes(self._buffer[1:5], "big")
            if len(self._buffer) < end:
                break
            found.append((bytes(self._buffer[:1]), bytes(self._buffer[5:end])))
            del self._buffer[:end]
        return found


class SocketDriver(Driver):
    """Drives a guest viewer over a stream (see the module docstring). The app gives the
    stream as `guest_streams` (a reader and a writer), and what the client said of itself
    as `guest_info` ("web": a browser; "term_program": the terminal's $TERM_PROGRAM)."""

    def __init__(
        self,
        app: App,
        *,
        debug: bool = False,
        mouse: bool = True,
        size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(app, debug=debug, mouse=mouse, size=size)
        self._reader, self._writer = app.guest_streams  # type: ignore[attr-defined]
        self._info: dict[str, Any] = dict(app.guest_info)  # type: ignore[attr-defined]
        self._task: asyncio.Task | None = None

    @property
    def is_web(self) -> bool:
        return bool(self._info.get("web"))

    def _send(self, data: bytes) -> None:
        if not self._writer.is_closing():
            self._writer.write(data)

    def write(self, data: str) -> None:
        self._send(packet(b"D", data.encode("utf-8")))

    def write_meta(self, data: dict[str, Any]) -> None:
        self._send(meta(data))

    def flush(self) -> None:
        pass

    def open_url(self, url: str, new_tab: bool = True) -> None:
        self.write_meta({"type": "open_url", "url": url, "new_tab": new_tab})

    def start_application_mode(self) -> None:
        self.write("\x1b[?1049h")  # (The alternate screen)
        if self._mouse:
            self.write("".join(MOUSE))
        self.write("\x1b[?25l")  # (No cursor)
        if not self.is_web:
            self.write(FOCUS)
        if self._info.get("term_program") != "Apple_Terminal":  # (Which prints a "p")
            self.write("\x1b[?2026$p")  # (Does it draw in sync?)
        self.write(PASTE)
        size = Size(*self._size) if self._size is not None else Size(80, 24)
        self._app.post_message(events.Resize(size, size))
        if self.is_web:  # (Until the browser says it has focus, as Textual's web driver)
            self._app.call_later(self._app.post_message, events.AppBlur())
        self._task = asyncio.create_task(self._read())

    async def _read(self) -> None:
        parser = XTermParser(debug=self._debug)
        decode = getincrementaldecoder("utf-8")().decode
        stream = Packets()
        try:
            while True:
                try:  # (A while without input lets the parser settle a lone Esc)
                    data = await asyncio.wait_for(self._reader.read(65536), 0.1)
                except asyncio.TimeoutError:
                    data = None
                if data == b"":
                    break
                for kind, payload in stream.feed(data or b""):
                    if kind == b"D":
                        for event in parser.feed(decode(payload)):
                            self.process_message(event)
                    elif kind == b"M":
                        self._on_meta(json.loads(payload))
                for event in parser.tick():
                    self.process_message(event)
        except (ConnectionError, ValueError):
            pass
        self._app.post_message(messages.ExitApp())  # (The client's gone)

    def _on_meta(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "resize":
            self._size = (max(int(data["width"]), 1), max(int(data["height"]), 1))
            size = Size(*self._size)
            self._app.post_message(events.Resize(size, size))
        elif kind == "focus":
            self._app.post_message(events.AppFocus())
        elif kind == "blur":
            self._app.post_message(events.AppBlur())
        elif kind == "quit":
            self._app.post_message(messages.ExitApp())
        elif kind == "opened":  # (At once: the viewer's waiting, in the action that asked)
            opened = getattr(self._app, "guest_opened", None)
            if opened is not None:
                opened(bool(data.get("ok")))

    def disable_input(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def stop_application_mode(self) -> None:
        self.disable_input()
        self.write("\x1b[?2004l")
        if self._mouse:
            self.write("".join(m.replace("h", "l") for m in reversed(MOUSE)))
        self.write("\x1b[?1049l\x1b[?25h")
        if not self.is_web:
            self.write("\x1b[?1004l")
        self.write_meta({"type": "exit"})
