"""Several viewers of a session: `sweet attach` (a guest viewer, one in control at a time),
sessions on another machine (`--ssh`, `sweet sessions forward`), and `sweet web`."""

import asyncio
import dataclasses
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner
from textual.worker import WorkerCancelled

from sweet.cli import main
from sweet.core.session import Session, SessionError
from sweet.session import RemoteError, SessionClient, SessionServer, find_session
from sweet.session.attach import attach, open_viewer, over_ssh, relay
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.commands import SweetCommands
from sweet.ui.viewer.guest import Packets, meta, packet

from .test_html_view import Page, basis, goto, open_view, post

SIZE = (110, 30)


@pytest.fixture(autouse=True)
def sessions_dir(monkeypatch):
    # (Unix socket paths must be short: not pytest's tmp paths)
    directory = Path(tempfile.mkdtemp(dir="/tmp", prefix="sw"))
    monkeypatch.setenv("SWEET_SESSIONS_DIR", str(directory))
    monkeypatch.setenv("USER", "host")
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.csv"
    pl.DataFrame({"id": [1, 2, 3, 4], "name": ["Ann", "Bo", "Cy", "Di"]}).write_csv(path)
    return path


@pytest.fixture
def orders(tmp_path):
    path = tmp_path / "orders.csv"
    pl.DataFrame({"order": [1, 2], "id": [1, 3]}).write_csv(path)
    return path


async def settle(pilot, seconds=0.3):
    await pilot.pause(seconds)
    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass
    await pilot.pause(0.05)


class Guest:
    """A client attached as a viewer: what it's sent, and what it sends."""

    def __init__(self, app, reader, writer, said):
        self.app, self.reader, self.writer, self.said = app, reader, writer, said
        self.packets, self.metas, self.screen = Packets(), [], bytearray()
        self.task = asyncio.create_task(self._read())

    async def _read(self):
        while data := await self.reader.read(65536):
            for kind, payload in self.packets.feed(data):
                if kind == b"M":
                    self.metas.append(json.loads(payload))
                else:
                    self.screen += payload

    @property
    def viewer(self) -> ViewerApp:
        return self.app.guests[self.said["viewer"]]

    async def keys(self, data: bytes, wait=0.4, until=None):
        """Send keys, then wait `wait` seconds, or until `until()` is true (up to 5 seconds:
        a busy runner's guest can take longer than a fixed wait)."""
        self.writer.write(packet(b"D", data))
        await self.writer.drain()
        if until is None:
            await asyncio.sleep(wait)
            return
        for _ in range(100):
            if until():
                return
            await asyncio.sleep(0.05)

    async def leave(self):
        self.writer.write(meta({"type": "quit"}))
        await self.writer.drain()
        await asyncio.wait_for(self.task, 5)


async def join(app, pilot, name="ann", **info) -> Guest:
    await settle(pilot)
    viewer = {"name": name, "width": 90, "height": 25, **info}
    reader, writer, said = await open_viewer(find_session("live"), viewer)
    guest = Guest(app, reader, writer, said)
    for _ in range(50):
        if said["viewer"] in app.guests and app.guests[said["viewer"]].is_running:
            break
        await asyncio.sleep(0.05)
    await settle(pilot)
    return guest


def notes(app) -> list[str]:
    return [n.message for n in app._notifications]


def strip(app) -> str:
    return str(app.query_one("#agent-strip").render())


def palette(app) -> list[str]:
    return [title for title, _, _ in SweetCommands(app.screen)._entries()]


# -----------------------------------------------------------------------------
# The session's viewers, and control
# -----------------------------------------------------------------------------


class TestSessionViewers:
    @pytest.fixture
    def session(self):
        session = Session()
        session.host_name = "host"
        return session

    def test_names(self, session):
        assert session.attach("ann") == "ann"
        assert session.attach("ann") == "ann-2"
        assert session.attach("host") == "host-2"  # (Never the host's)
        assert session.attach("b o/b!") == "b-o-b"
        assert session.attach("") == "guest" and session.attach("...") == "guest-2"
        assert list(session.viewers) == ["ann", "ann-2", "host-2", "b-o-b", "guest", "guest-2"]

    def test_control(self, session):
        events = []
        session.subscribe(lambda event, data: events.append((event, data)))
        assert session.holder == "host"
        session.attach("ann", {"web": False})
        assert session.holder == "host" and session.in_control(None)
        assert session.ask_control(None) == "has"
        assert session.ask_control("ann") == "asked" and session.requests == ["ann"]
        assert session.ask_control("ann") == "asked" and session.requests == ["ann"]
        session.give_control("ann")
        assert session.holder == "ann" and session.requests == [] and session.in_control("ann")
        assert session.ask_control(None) == "taken" and session.holder == "host"
        session.give_control("ann")
        session.detach("ann")  # (Control goes back to the host)
        assert session.holder == "host" and session.viewers == {}
        with pytest.raises(SessionError, match="No viewer 'bo'"):
            session.give_control("bo")
        with pytest.raises(SessionError, match="No viewer 'bo'"):
            session.ask_control("bo")
        assert [e for e, _ in events].count("viewers") == 6
        assert events[-1][1] == {"viewers": [], "in_control": "host", "requests": []}

    def test_unattended(self, session):
        session.unattended = True
        assert session.holder is None
        session.attach("ann")
        session.attach("bo")
        assert session.holder == "ann"  # (The first to come)
        assert session.ask_control("bo") == "asked"
        session.detach("ann")
        assert session.holder == "bo"
        session.detach("bo")
        assert session.holder is None
        session.attach("cy")
        assert session.holder == "cy"

    def test_audited(self, session):
        session.attach("ann", {"web": True})
        session.give_control("ann")
        session.detach("ann")
        entries = [(e.action, e.author, e.payload) for e in session.workspace.audit.entries]
        assert entries == [
            ("attach", "human:ann", {"web": True}),
            ("control", "human", {"to": "ann"}),
            ("detach", "human:ann", {}),
            ("control", "system", {"to": "host"}),
        ]

    def test_status(self, session):
        assert "viewers" not in session.status()
        session.attach("ann")
        status = session.status()
        assert status["viewers"] == ["host", "ann"] and status["in_control"] == "host"
        session.unattended = True
        assert session.status()["viewers"] == ["ann"]


# -----------------------------------------------------------------------------
# A guest viewer, over the session's socket
# -----------------------------------------------------------------------------


class TestGuest:
    async def test_attach_and_look_around(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            assert guest.said == {"viewer": "ann", "session": "live", "in_control": "host"}
            assert guest.viewer.size == (90, 25) and guest.viewer.view.row_count() == 4
            assert "ann is viewing the session too" in " ".join(notes(app))
            assert "control: you · viewing: ann" in strip(app)
            assert "control: host · viewing: you ^ asks for control" in strip(guest.viewer)
            assert app.session.status()["viewers"] == ["host", "ann"]
            assert "Ask for control" in palette(app) and "Ask for control" in palette(guest.viewer)
            await guest.keys(b"jj", until=lambda: guest.viewer.grid.cursor_row == 2)
            assert (guest.viewer.grid.cursor_row, app.grid.cursor_row) == (2, 0)  # (Its own)
            told = "host has control · ^ asks for it"
            await guest.keys(b"x", until=lambda: told in notes(guest.viewer))
            assert app.view.row_count() == 4  # (A change: the host has control)
            assert told in notes(guest.viewer)
            assert len(guest.screen) > 1000  # (Its screen, drawn)
            await guest.leave()
            assert guest.metas[-1] == {"type": "exit"}
            await settle(pilot)
            assert app.session.viewers == {} and "ann left the session" in " ".join(notes(app))
            assert "Ask for control" not in palette(app)  # (No one to ask, alone)

    async def test_hand_over_control(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            asks = "ann asks for control · ^ hands it over"
            await guest.keys(b"^", until=lambda: asks in notes(app))
            assert app.session.requests == ["ann"]
            assert asks in notes(app)
            await pilot.press("circumflex_accent")
            await settle(pilot)
            assert app.session.holder == "ann"
            # (Its row, deleted, by ann)
            await guest.keys(b"jx", until=lambda: app.view.row_count() == 3)
            await settle(pilot)
            assert app.view.row_count() == 3
            assert app.workspace.audit.entries[-1].author == "human:ann"
            await pilot.press("x")  # (The host doesn't have control now)
            await settle(pilot)
            assert app.view.row_count() == 3
            assert "ann has control · ^ takes it back" in notes(app)
            await pilot.press("circumflex_accent")  # (The host takes it back)
            await settle(pilot)
            assert app.session.holder == "host"
            await guest.leave()

    async def test_leaving_hands_control_back(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            app.session.give_control("ann")
            await settle(pilot)
            guest.writer.close()  # (Its connection drops)
            await asyncio.wait_for(guest.task, 5)
            await settle(pilot, 0.5)
            assert app.session.viewers == {} and app.session.holder == "host"
            assert [e.action for e in app.workspace.audit.entries][-2:] == ["detach", "control"]

    async def test_own_sheet(self, people, orders):
        app = ViewerApp([str(people), str(orders)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            current = app.sheet
            guest = await join(app, pilot)
            assert guest.viewer.sheet == current  # (It starts where the host is)
            await guest.keys(b"]", until=lambda: guest.viewer.sheet != current)  # (The next)
            assert guest.viewer.sheet != current and app.sheet == current
            with app._context():
                assert app.workspace.current_sheet_name == current
            await guest.leave()

    async def test_agents_see_the_viewer_in_control(self, people, orders):
        app = ViewerApp([str(people), str(orders)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            guest = await join(app, pilot)
            client = await SessionClient.connect("live", client="claude")
            screen = await client.call("screen")
            assert screen["viewer"] == "host" and screen["sheet"] == app.sheet
            await guest.keys(b"]")
            app.session.give_control("ann")
            await settle(pilot)
            screen = await client.call("screen")
            assert screen["viewer"] == "ann" and screen["sheet"] == guest.viewer.sheet
            hosts, guests = app.sheet, guest.viewer.sheet
            await client.call("command", command_id="sheet.previous")
            await settle(pilot)
            assert (app.sheet, guest.viewer.sheet) == (hosts, hosts)  # (The guest's sheet)
            await client.close()
            await guest.leave()

    async def test_the_html_view_is_the_hosts(self, people, monkeypatch):
        """The host's HTML view follows the host's viewer, whoever has control, and changes
        nothing while a guest has it (and then, what it changes is the host's)."""
        monkeypatch.setattr(ViewerApp, "open_browser", lambda self, url: True)
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            view = await open_view(pilot)
            page = await Page.open(view)
            await page.until(lambda p: p.locked == "")
            await guest.keys(b"jj")
            app.session.give_control("ann")
            await settle(pilot)
            await page.until(lambda p: (p.locked or "").startswith("ann has control"))
            assert page.cursor == [app.sheet, 0, "id"]  # (The host's: ann's is on row 2)
            assert "data-basis" not in page.parts["grid"]
            line = {"sheet": app.sheet, "text": "filter id > 1"}
            status, text = await post(view, "/step", line)
            assert (status, text) == (409, "ann has control: ^ in the viewer takes it back")
            assert app.view.row_count() == 4
            app.session.ask_control(None)
            await page.until(lambda p: p.locked == "")
            status, _ = await post(view, "/step", line)
            await settle(pilot)
            assert status == 200 and app.view.row_count() == 3
            assert app.workspace.audit.entries[-1].author == "human"  # (Not human:ann)
            assert guest.viewer.view.row_count() == 3
            page.close()
            await guest.leave()

    async def test_a_guests_html_view_is_its_own(self, people):
        """B at a guest's viewer opens an HTML view of its own, following that viewer: its
        client is asked to open it (if it's on the session's machine), and says if it did;
        if not, the guest's told where it is. What's done there is the guest's, while the
        guest has control."""
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            ann = guest.viewer
            def asked():
                return [m for m in guest.metas if m.get("type") == "open_url"]

            await guest.keys(b"jjB", until=asked)
            view = ann.html_view
            assert view is not None and view.viewer is ann and app.html_view is None
            assert asked() == [{"type": "open_url", "url": view.url, "new_tab": True,
                              "local": True}]  # fmt: skip
            guest.writer.write(meta({"type": "opened", "ok": True}))
            await guest.writer.drain()
            await settle(pilot)
            assert notes(ann)[-1].startswith("Opened the HTML view in the browser")
            page = await Page.open(view)
            await page.until(lambda p: p.cursor == [ann.sheet, 2, "id"])  # (The guest's)
            assert page.locked == "host has control: ^ in the viewer asks for it"
            assert "data-basis" not in page.parts["grid"]
            status, _, body = await goto(view, {"sheet": ann.sheet, "row": 3, "column": "name"})
            assert status == 200 and json.loads(body)["selection"]["rows"] == [3, 4]
            assert (ann.grid.cursor_row, ann.grid.current_column) == (3, "name")
            assert app.grid.cursor_row == 0  # (Not the host's)
            line = {"sheet": ann.sheet, "text": "filter id > 1"}
            status, text = await post(view, "/step", line)
            assert (status, text) == (409, "host has control: ^ in the viewer asks for it")
            app.session.give_control("ann")
            await page.until(lambda p: p.locked == "")
            status, _ = await post(view, "/step", line)
            await settle(pilot)
            assert status == 200 and app.view.row_count() == 3 == ann.view.row_count()
            assert app.workspace.audit.entries[-1].author == "human:ann"
            await page.until(lambda p: bool(p.undo))
            status, done = await post(view, "/undo", {"sheet": ann.sheet, "basis": basis(page)})
            await settle(pilot)
            assert status == 200 and done["said"].startswith("Undid: ")
            assert app.view.row_count() == 4 == ann.view.row_count()
            # Its client didn't say (an older Sweet's): the guest's told where the page is
            ann.OPEN_WAIT = 0.2
            where = f"The HTML view is at {view.url}\n"
            await guest.keys(b"B", until=lambda: notes(ann)[-1].startswith(where))
            assert ann.html_view is view
            assert notes(ann)[-1].startswith(where)
            page.close()
            await guest.leave()
            await settle(pilot)
            assert not view.running

    async def test_host_quits(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            app.exit()
            await asyncio.wait_for(guest.task, 5)
        assert {"type": "goodbye", "text": "The host ended the session."} in guest.metas

    async def test_resize(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            guest = await join(app, pilot)
            guest.writer.write(meta({"type": "resize", "width": 70, "height": 20}))
            await asyncio.sleep(0.4)
            assert guest.viewer.size == (70, 20)
            await guest.leave()


class TestRefused:
    async def test_no_viewer(self):
        server = SessionServer(Session(), name="t")
        info = await server.start()
        try:
            with pytest.raises(RemoteError, match="no viewer to attach to"):
                await open_viewer(info, {"name": "ann"})
        finally:
            await server.stop()

    async def test_wrong_token(self, people):
        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            info = dataclasses.replace(find_session("live"), token="wrong")
            with pytest.raises(RemoteError):
                await open_viewer(info, {"name": "ann"})
            assert app.session.viewers == {}

    def test_no_session(self):
        with pytest.raises(ConnectionError, match="No running Sweet session found named 'x'"):
            attach("x")


# -----------------------------------------------------------------------------
# `sweet attach`'s terminal, and SSH
# -----------------------------------------------------------------------------


async def test_relay():
    keys, typing = os.pipe()
    shown, screen = os.pipe()
    ours, theirs = socket.socketpair()
    reader, writer = await asyncio.open_unix_connection(sock=ours)
    session_reader, session_writer = await asyncio.open_unix_connection(sock=theirs)
    task = asyncio.create_task(relay(reader, writer, keys=keys, screen=screen))
    os.write(typing, b"jx")
    assert Packets().feed(await session_reader.read(100)) == [(b"D", b"jx")]
    session_writer.write(packet(b"D", b"hello") + meta({"type": "goodbye", "text": "Bye"}))
    await session_writer.drain()
    session_writer.close()
    assert await asyncio.wait_for(task, 5) == [{"type": "goodbye", "text": "Bye"}]
    assert os.read(shown, 100) == b"hello"
    for fd in (keys, typing, shown, screen):
        os.close(fd)


async def test_relay_ends_with_the_terminal():
    keys, typing = os.pipe()
    ours, theirs = socket.socketpair()
    reader, writer = await asyncio.open_unix_connection(sock=ours)
    session_reader, _ = await asyncio.open_unix_connection(sock=theirs)
    screen = os.open(os.devnull, os.O_WRONLY)
    task = asyncio.create_task(relay(reader, writer, keys=keys, screen=screen))
    os.close(typing)  # (The terminal's gone)
    assert await asyncio.wait_for(session_reader.read(100), 5) == b""
    assert await asyncio.wait_for(task, 5) == []
    os.close(keys)
    os.close(screen)


async def test_relay_opens_the_html_view():
    """Asked to open its viewer's HTML view (a link to the session's machine), `sweet attach`
    opens it (`opener`), and says if it did. Other links aren't its to open."""
    keys, typing = os.pipe()
    ours, theirs = socket.socketpair()
    reader, writer = await asyncio.open_unix_connection(sock=ours)
    session_reader, session_writer = await asyncio.open_unix_connection(sock=theirs)
    screen = os.open(os.devnull, os.O_WRONLY)
    urls = []

    def opener(url):
        urls.append(url)
        if url.endswith("boom"):
            raise OSError("No browser")
        return url.endswith("ok")

    task = asyncio.create_task(relay(reader, writer, keys=keys, screen=screen, opener=opener))
    packets = Packets()

    async def answer():
        while True:
            data = await asyncio.wait_for(session_reader.read(100), 5)
            for kind, payload in packets.feed(data):
                assert kind == b"M"
                return json.loads(payload)

    links = ["http://127.0.0.1:1/?token=ok", "http://127.0.0.1:1/?token=no",
             "http://127.0.0.1:1/?token=boom"]  # fmt: skip
    session_writer.write(meta({"type": "open_url", "url": "https://x.example", "new_tab": True}))
    for url, ok in zip(links, (True, False, False)):
        session_writer.write(meta({"type": "open_url", "url": url, "new_tab": True, "local": True}))
        await session_writer.drain()
        assert await answer() == {"type": "opened", "ok": ok}
    assert urls == links
    session_writer.close()
    assert await asyncio.wait_for(task, 5) == []
    for fd in (keys, typing, screen):
        os.close(fd)


def test_the_opener(monkeypatch):
    """`sweet attach` opens the HTML view through a page of its own (so the token isn't on
    the browser's command line), deleted as it ends; not for a forwarded session's viewer
    (the page is on another machine), nor without a browser here."""
    import sweet.ui.html as html
    from sweet.session.attach import Opener
    from sweet.session.registry import SessionInfo

    opened = []
    monkeypatch.setattr(html, "can_open_browser", lambda: True)
    monkeypatch.setattr(html, "open_browser", lambda url: opened.append(url) or True)
    info = SessionInfo("live", "/tmp/x.sock", "t", 1, "now", "/tmp")
    opener = Opener(info)
    url = "http://127.0.0.1:5/?token=abc"
    assert opener(url) is True
    page = Path(opened[0].removeprefix("file://"))
    assert page.exists() and url in page.read_text() and "abc" not in opened[0]
    assert opener("javascript:alert(1)") is False and len(opened) == 1
    opener.close()
    assert not page.exists()
    assert Opener(dataclasses.replace(info, name="live@box"))(url) is False
    monkeypatch.setattr(html, "can_open_browser", lambda: False)
    assert opener(url) is False and len(opened) == 1


def test_over_ssh():
    assert over_ssh("box", None, None) == ["ssh", "-t", "--", "box", "sweet attach"]
    assert over_ssh("me@box", "demo", "sam s", "uvx --from sweet-data sweet") == [
        "ssh", "-t", "--", "me@box", "uvx --from sweet-data sweet attach demo --as 'sam s'"
    ]  # fmt: skip


class TestAttachCommand:
    def test_needs_a_terminal(self):
        result = CliRunner().invoke(main, ["attach"])
        assert result.exit_code == 2 and "needs a terminal" in result.output

    def test_over_ssh(self, monkeypatch):
        ran = []
        monkeypatch.setattr(os, "execvp", lambda file, args: ran.append((file, args)))
        result = CliRunner().invoke(main, ["attach", "demo", "--ssh", "box", "--as", "sam"])
        assert ran == [("ssh", ["ssh", "-t", "--", "box", "sweet attach demo --as sam"])]
        assert result.exit_code == 2  # (Here, execvp returned: it wouldn't have)


# -----------------------------------------------------------------------------
# A session on another machine: `sweet sessions forward` (with a stand-in for ssh)
# -----------------------------------------------------------------------------

FAKE_SSH = """#!{python}
import os, signal, subprocess, sys, time

args = sys.argv[1:]
if "-N" in args:  # (Forward: link the socket here to the one "there")
    local, remote = args[args.index("-L") + 1].split(":", 1)
    if os.environ.get("FAKE_SSH_FAIL"):
        sys.exit(255)
    os.symlink(remote, local)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    time.sleep(float(os.environ.get("FAKE_SSH_SECONDS", "60")))
    sys.exit(0)
env = dict(os.environ, SWEET_SESSIONS_DIR=os.environ["FAKE_REMOTE"])
sys.exit(subprocess.run(args[args.index("--") + 2], shell=True, env=env).returncode)
"""


@pytest.fixture
def remote(monkeypatch):
    """Another machine's sessions folder, and an `ssh` that reaches it."""
    there = Path(tempfile.mkdtemp(dir="/tmp", prefix="swr"))
    bin_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="swb"))
    ssh = bin_dir / "ssh"
    ssh.write_text(FAKE_SSH.replace("{python}", sys.executable))
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_REMOTE", str(there))
    yield there
    shutil.rmtree(there, ignore_errors=True)
    shutil.rmtree(bin_dir, ignore_errors=True)


SWEET = f"{sys.executable} -m sweet"


class TestForward:
    async def test_forward(self, people, remote, sessions_dir):
        from sweet.session.forward import Forward, remote_sessions

        session = Session()
        session.open(str(people))
        server = SessionServer(session, name="demo", directory=remote, title="people")
        await server.start()
        forward = Forward("me@box", sweet=SWEET)
        try:
            listed = await asyncio.to_thread(remote_sessions, "me@box", SWEET)
            assert [s["name"] for s in listed] == ["demo"] and listed[0]["token"]
            info = await asyncio.to_thread(forward.start)
            assert info.name == "demo@me-box" and info.title == "people (on me@box)"
            assert find_session("demo@me-box") == info
            client = await SessionClient.connect("demo@me-box", client="claude")
            assert (await client.call("sheets"))[0]["sheet"] == "people"
            await client.close()
        finally:
            forward.stop()
            await server.stop()
        assert find_session("demo@me-box") is None and not Path(info.socket).exists()

    async def test_no_such_session(self, remote):
        from sweet.session.forward import Forward

        with pytest.raises(ConnectionError, match="No running Sweet session named 'x' on box"):
            await asyncio.to_thread(Forward("box", "x", sweet=SWEET).start)

    async def test_forward_fails(self, people, remote, monkeypatch):
        from sweet.session.forward import Forward

        server = SessionServer(Session(), name="demo", directory=remote)
        await server.start()
        monkeypatch.setenv("FAKE_SSH_FAIL", "1")
        try:
            with pytest.raises(ConnectionError, match="ssh couldn't forward demo from box"):
                await asyncio.to_thread(Forward("box", sweet=SWEET).start)
        finally:
            await server.stop()

    def test_not_sweet_there(self, remote):
        from sweet.session.forward import remote_sessions

        with pytest.raises(ConnectionError, match="failed"):
            remote_sessions("box", "false")
        with pytest.raises(ConnectionError, match="didn't list sessions"):
            remote_sessions("box", "echo")

    async def test_command(self, people, remote, monkeypatch):
        server = SessionServer(Session(), name="demo", directory=remote)
        await server.start()
        monkeypatch.setenv("FAKE_SSH_SECONDS", "1")  # (Then the "connection" drops)
        try:
            process = await asyncio.create_subprocess_exec(
                *SWEET.split(), "sessions", "forward", "box", "--remote-sweet", SWEET,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )  # fmt: skip
            output = (await asyncio.wait_for(process.communicate(), 60))[0].decode()
        finally:
            await server.stop()
        assert process.returncode == 0, output
        assert "sweet mcp --attach demo@box" in output and "sweet attach demo@box" in output
        assert "Stopped forwarding demo@box" in output

    async def test_sessions_with_token(self):
        server = SessionServer(Session(), name="t")
        info = await server.start()
        try:
            listed = json.loads(CliRunner().invoke(main, ["sessions", "--json"]).output)
            assert "token" not in listed[0] and "socket" not in listed[0]
            args = ["sessions", "--json", "--with-token"]
            listed = json.loads(CliRunner().invoke(main, args).output)
            assert (listed[0]["token"], listed[0]["socket"]) == (info.token, info.socket)
        finally:
            await server.stop()


# -----------------------------------------------------------------------------
# `sweet web`
# -----------------------------------------------------------------------------


class TestWeb:
    @pytest.fixture(autouse=True)
    def web(self):
        pytest.importorskip("aiohttp")
        pytest.importorskip("textual_serve")

    async def test_tokens_and_origins(self, people):
        import aiohttp

        from sweet.session.web import WebServer

        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            server = WebServer(find_session("live"), port=0)
            await server.start()
            base = f"http://localhost:{server.port}"
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.get(f"{base}/") as response:
                        assert response.status == 403
                    async with http.get(f"{base}/?token=wrong") as response:
                        assert response.status == 403
                    async with http.get(server.url) as response:  # (Kept as a cookie)
                        assert response.status == 200 and str(response.url) == f"{base}/"
                        page = await response.text()
                        assert f"ws://localhost:{server.port}/ws" in page
                        assert response.headers["Referrer-Policy"] == "no-referrer"
                    with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                        await http.ws_connect(f"{base}/ws", origin="http://evil.example")
                    assert refused.value.status == 403
                async with aiohttp.ClientSession() as http:  # (No cookie)
                    with pytest.raises(aiohttp.WSServerHandshakeError):
                        await http.ws_connect(f"{base}/ws")
            finally:
                await server.stop()

    async def test_a_browser_is_a_viewer(self, people):
        import aiohttp

        from sweet.session.web import WebServer

        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            server = WebServer(find_session("live"), port=0)
            await server.start()
            base = f"http://localhost:{server.port}"
            try:
                async with aiohttp.ClientSession() as http:
                    await (await http.get(server.url)).release()
                    ws = await http.ws_connect(f"{base}/ws?width=90&height=25", origin=base)
                    got, texts = bytearray(), []

                    async def receive():
                        async for message in ws:
                            if message.type == aiohttp.WSMsgType.BINARY:
                                got.extend(message.data)
                            else:
                                texts.append(json.loads(message.data))

                    task = asyncio.create_task(receive())
                    await settle(pilot, 0.8)
                    assert list(app.session.viewers) == ["web"]
                    assert app.session.viewers["web"] == {"web": True} and len(got) > 1000
                    await ws.send_str(json.dumps(["ping", "1"]))
                    await ws.send_str(json.dumps(["stdin", "j"]))
                    await ws.send_str(json.dumps(["resize", {"width": 70, "height": 20}]))
                    await settle(pilot, 0.5)
                    assert ["pong", "1"] in texts
                    guest = app.guests["web"]
                    assert guest.size == (70, 20) and guest.grid.cursor_row == 1
                    await ws.close()
                    await asyncio.wait_for(task, 5)
                await settle(pilot, 0.5)
                assert app.session.viewers == {}
            finally:
                await server.stop()

    async def test_a_browsers_html_view(self, people):
        """B at a browser's viewer opens its HTML view in that browser, if `sweet web` is on
        the session's machine and not on a network (else the browser's another machine's:
        the viewer says where the page is). Either way, the viewer's told at once."""
        import aiohttp

        from sweet.session.web import WebServer

        app = ViewerApp([str(people)], session="live")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            server = WebServer(find_session("live"), port=0)
            await server.start()
            base = f"http://localhost:{server.port}"
            try:
                async with aiohttp.ClientSession() as http:
                    await (await http.get(server.url)).release()
                    for here in (True, False):
                        if not here:
                            server.host = "box.example"  # (As if it listened on a network)
                        ws = await http.ws_connect(f"{base}/ws?width=90&height=25", origin=base)
                        texts = []

                        async def receive(ws=ws, texts=texts):
                            async for message in ws:
                                if message.type == aiohttp.WSMsgType.TEXT:
                                    texts.append(json.loads(message.data))

                        task = asyncio.create_task(receive())
                        await settle(pilot, 0.8)
                        guest = app.guests["web"]
                        guest.OPEN_WAIT = 30.0  # (It's told at once)
                        await ws.send_str(json.dumps(["stdin", "B"]))
                        await settle(pilot, 0.6)
                        view = guest.html_view
                        assert view is not None and view.viewer is guest
                        shown = ["open_url", {"url": view.url, "new_tab": True}]
                        assert (shown in texts) is here
                        said = "Opened the HTML view" if here else "The HTML view is at"
                        assert notes(guest)[-1].startswith(said)
                        await ws.close()
                        await asyncio.wait_for(task, 5)
                        await settle(pilot, 0.5)
                        assert not view.running and app.session.viewers == {}
            finally:
                await server.stop()

    async def test_serve_files(self, people):
        import aiohttp

        from sweet.session.web import serve

        stop, started, said = asyncio.Event(), asyncio.Event(), []
        task = asyncio.create_task(
            serve(targets=[str(people)], port=0, say=said.append, started=started, stop=stop)
        )
        await asyncio.wait_for(started.wait(), 20)
        port = int(said[0].split(":")[2].split("/")[0])
        async with aiohttp.ClientSession() as http:
            await (await http.get(said[0])).release()
            ws = await http.ws_connect(f"http://localhost:{port}/ws?width=90&height=25")
            await asyncio.sleep(0.8)
            client = await SessionClient.connect(client="claude")
            status = await client.call("status")
            await client.close()
            assert status["viewers"] == ["web"] and status["in_control"] == "web"
            stop.set()
            await asyncio.wait_for(task, 10)
            ended = (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
            while (await asyncio.wait_for(ws.receive(), 5)).type not in ended:
                pass  # (The rest of its screen)
            assert ws.closed
        assert find_session() is None



class TestWebCommand:
    def test_without_textual_serve(self, monkeypatch):
        import sweet.session.web as web

        def missing():
            raise web.NoWeb("sweet web needs textual-serve")

        monkeypatch.setattr(web, "_assets", missing)
        result = CliRunner().invoke(main, ["web", "x.csv"])
        assert result.exit_code == 2 and "needs textual-serve" in result.output

    def test_targets_or_a_session(self):
        result = CliRunner().invoke(main, ["web", "x.csv", "--attach", "demo"])
        assert result.exit_code == 2 and "not both" in result.output

    def test_no_session(self, monkeypatch):
        import sweet.session.web as web

        monkeypatch.setattr(web, "_assets", lambda: (Path(), Path()))
        result = CliRunner().invoke(main, ["web", "--attach", "nope", "--host", "0.0.0.0"])
        assert result.exit_code == 2
        assert "No running Sweet session found named 'nope'" in result.output
        assert "travel unencrypted" in result.stderr
