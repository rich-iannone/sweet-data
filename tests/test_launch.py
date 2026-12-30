"""Tests for opening a viewer beside the agent (`sweet.session.launch`) and attaching to it."""

import asyncio
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl
import pytest

from sweet.core.session import Session
from sweet.session import SessionServer
from sweet.session.launch import LaunchError, detect, open_pane, viewer_command

from .extras import needs_mcp

try:
    from sweet.session.mcp import LocalBackend, SweetMCP
except ModuleNotFoundError:  # (Without the mcp extra: the tests that need it skip)
    pass

AGENT = "agent:test"
COMMAND = ["/venv/bin/sweet", "--session", "agent-1", "my data.csv"]


@pytest.fixture
def sessions_dir(monkeypatch):
    # Unix socket paths must be short, so avoid pytest's long tmp paths
    directory = Path(tempfile.mkdtemp(dir="/tmp", prefix="sw"))
    monkeypatch.setenv("SWEET_SESSIONS_DIR", str(directory))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.csv"
    pl.DataFrame({"id": [1, 2], "name": ["Ann", "Bo"]}).write_csv(path)
    return path


@pytest.fixture
def ran(monkeypatch):
    """The commands the launchers run, which succeed without running."""
    commands = []

    def run(argv, **kwargs):
        commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("sweet.session.launch.subprocess.run", run)
    return commands


# -----------------------------------------------------------------------------
# Knowing the terminal
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env,name",
    [
        ({"TMUX": "/tmp/tmux-501/default,1,0", "TMUX_PANE": "%3"}, "tmux"),
        ({"ZELLIJ": "0", "ZELLIJ_SESSION_NAME": "work"}, "Zellij"),
        ({"REX_BLOCK": "block:01a2"}, "Rex"),
        ({"WEZTERM_PANE": "4"}, "WezTerm"),
        ({"KITTY_WINDOW_ID": "2"}, "kitty"),
        ({"TERM_PROGRAM": "iTerm.app", "ITERM_SESSION_ID": "w0t0p0:ABC"}, "iTerm2"),
        ({"TERM_PROGRAM": "Apple_Terminal"}, None),
        ({}, None),
    ],
)
def test_detects_the_terminal(env, name):
    launcher = detect(env)
    assert (launcher and launcher.name) == name


def test_the_innermost_terminal_wins():
    """A multiplexer runs inside a terminal, and inherits the terminal's variables."""
    assert detect({"REX_BLOCK": "block:1", "TMUX": "/tmp/t"}).name == "tmux"
    assert detect({"KITTY_WINDOW_ID": "1", "ZELLIJ": "0"}).name == "Zellij"
    assert detect({"TERM_PROGRAM": "iTerm.app", "REX_BLOCK": "block:1"}).name == "Rex"


# -----------------------------------------------------------------------------
# Each terminal's commands
# -----------------------------------------------------------------------------


def test_rex_splits_the_agents_block_and_keeps_the_focus(ran):
    launcher = open_pane(COMMAND, env={"REX_BLOCK": "block:01a2"}, cwd="/work")
    assert launcher.name == "Rex"
    assert ran == [
        [
            "rex", "split", "-s", "block:01a2", "-b", "block:01a2", "--cwd", "/work",
            "--focus=false", "--label", "sweet", "--shell=none", "--", *COMMAND,
        ]
    ]  # fmt: skip


def test_tmux_splits_the_agents_pane(ran):
    open_pane(COMMAND, env={"TMUX": "/tmp/t", "TMUX_PANE": "%3"}, cwd="/work")
    ((*options, line),) = ran
    assert options == ["tmux", "split-window", "-h", "-d", "-c", "/work", "-t", "%3"]
    assert shlex.split(line) == COMMAND  # (Quoted for its shell)


def test_zellij_runs_a_pane_to_the_right(ran):
    open_pane(COMMAND, env={"ZELLIJ": "0"}, cwd="/work")
    assert ran == [
        [
            "zellij", "run", "--direction", "right", "--cwd", "/work", "--close-on-exit",
            "--name", "sweet", "--", *COMMAND,
        ]
    ]  # fmt: skip


def test_wezterm_splits_then_gives_the_focus_back(ran):
    open_pane(COMMAND, env={"WEZTERM_PANE": "4"}, cwd="/work")
    assert ran == [
        ["wezterm", "cli", "split-pane", "--pane-id", "4", "--right", "--cwd", "/work", "--", *COMMAND],
        ["wezterm", "cli", "activate-pane", "--pane-id", "4"],
    ]  # fmt: skip


def test_kitty_launches_beside_the_agent_through_remote_control(ran, monkeypatch):
    monkeypatch.setattr("sweet.session.launch.shutil.which", lambda name: f"/bin/{name}")
    open_pane(COMMAND, env={"KITTY_WINDOW_ID": "2"}, cwd="/work")
    assert ran == [
        [
            "kitten", "@", "launch", "--type=window", "--self", "--location=vsplit",
            "--keep-focus", "--cwd=/work", *COMMAND,
        ]
    ]  # fmt: skip


def test_iterm_splits_the_agents_session(ran):
    open_pane(COMMAND, env={"ITERM_SESSION_ID": "w0t1p0:6B3E-11"}, cwd="/my work")
    ((program, flag, script, session, line),) = ran
    assert (program, flag, session) == ("osascript", "-e", "6B3E-11")
    assert "split vertically" in script and "write text" in script
    assert line == "cd '/my work' && exec /venv/bin/sweet --session agent-1 'my data.csv'"


def test_viewer_command_uses_this_installation(monkeypatch, tmp_path):
    monkeypatch.delenv("SWEET_SESSIONS_DIR", raising=False)
    command = viewer_command("agent-1", ["a.csv"])
    assert command[-3:] == ["--session", "agent-1", "a.csv"]
    program = command[:-3]
    assert program in (
        [str(Path(sys.executable).with_name("sweet"))],
        [sys.executable, "-m", "sweet"],
    )
    monkeypatch.setenv("SWEET_SESSIONS_DIR", str(tmp_path))
    assert viewer_command("agent-1", [])[:2] == ["env", f"SWEET_SESSIONS_DIR={tmp_path}"]


# -----------------------------------------------------------------------------
# When it can't
# -----------------------------------------------------------------------------


def test_an_unknown_terminal_says_which_ones_work():
    with pytest.raises(LaunchError, match=r"\(tmux, Zellij, Rex, WezTerm, kitty, iTerm2\)"):
        open_pane(COMMAND, env={})


def test_a_missing_program_is_named(monkeypatch):
    def run(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr("sweet.session.launch.subprocess.run", run)
    with pytest.raises(LaunchError, match="WezTerm's `wezterm` command isn't on the PATH"):
        open_pane(COMMAND, env={"WEZTERM_PANE": "1"})


def test_a_refusal_says_why_and_what_to_change(monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.CalledProcessError(1, argv, "", "Error: Remote control is disabled\n")

    monkeypatch.setattr("sweet.session.launch.subprocess.run", run)
    with pytest.raises(LaunchError) as raised:
        open_pane(COMMAND, env={"KITTY_WINDOW_ID": "2"})
    assert "kitty couldn't open a pane (Error: Remote control is disabled)" in str(raised.value)
    assert "allow_remote_control yes" in str(raised.value)


def test_tidying_up_may_fail(monkeypatch):
    """WezTerm's pane opens even if the focus can't be given back."""
    calls = []

    def run(argv, **kwargs):
        calls.append(argv[2])
        if argv[2] == "activate-pane":
            raise OSError("gone")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("sweet.session.launch.subprocess.run", run)
    assert open_pane(COMMAND, env={"WEZTERM_PANE": "1"}).name == "WezTerm"
    assert calls == ["split-pane", "activate-pane"]


# -----------------------------------------------------------------------------
# launch_session and attach
# -----------------------------------------------------------------------------


def _viewer_starts(monkeypatch, servers):
    """Each launch starts a session (as the viewer in the new pane would) on the loop."""
    loop = asyncio.get_running_loop()
    commands = []

    def run(argv, **kwargs):
        commands.append(argv)
        name = argv[argv.index("--session") + 1]
        server = SessionServer(Session(), name=name)
        servers.append(server)
        loop.call_soon_threadsafe(lambda: loop.create_task(server.start()))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("sweet.session.launch.subprocess.run", run)
    return commands


async def _stop(mcp, servers):
    if mcp.backend.attached:
        await mcp.backend.client.close()
    for server in servers:
        await server.stop()


@needs_mcp
async def test_launch_session_opens_a_pane_and_attaches(sessions_dir, monkeypatch):
    monkeypatch.setenv("REX_BLOCK", "block:01a2")
    servers = []
    commands = _viewer_starts(monkeypatch, servers)
    mcp = SweetMCP(LocalBackend(Session(), AGENT), author=AGENT)
    try:
        text = (await mcp.call_tool("launch_session", {"targets": ["a.csv"]}))[0].text
        assert text.startswith("Opened a viewer in a Rex pane beside you and attached")
        assert commands[0][:2] == ["rex", "split"] and commands[0][-1] == "a.csv"
        assert mcp.backend.attached
        assert servers[0].session.agents == {AGENT: {"connected": True, "client": "test"}}
    finally:
        await _stop(mcp, servers)


@needs_mcp
async def test_launch_session_elsewhere_says_what_to_ask(sessions_dir):
    mcp = SweetMCP(LocalBackend(Session(), AGENT), author=AGENT)
    with pytest.raises(RuntimeError) as raised:
        await mcp.call_tool("launch_session", {"targets": ["my data.csv"]})
    message = str(raised.value)
    assert message.startswith("Can't open a pane here: this terminal isn't one")
    assert "run `sweet 'my data.csv'` in a terminal beside you, then call attach" in message


@needs_mcp
async def test_attach_reaches_a_viewer_opened_later(sessions_dir, people):
    server = SessionServer(Session(), name="sales")
    mcp = SweetMCP(LocalBackend(Session(), AGENT), author=AGENT)
    with pytest.raises(RuntimeError, match="No viewer is running. Ask the person"):
        await mcp.call_tool("attach", {})
    await server.start()
    try:
        server.session.open(str(people))
        with pytest.raises(RuntimeError, match=r"session 'nope' \(running: sales\)"):
            await mcp.call_tool("attach", {"name": "nope"})
        text = (await mcp.call_tool("attach", {}))[0].text
        assert text.startswith("Attached to session 'sales'.") and '"sheets":["people"]' in text
        assert "people: rows 0–2 of 2" in (await mcp.call_tool("view", {}))[0].text
    finally:
        await _stop(mcp, [server])


@needs_mcp
async def test_a_viewer_opened_after_the_agent_is_found(sessions_dir, people):
    """Started with no viewer, `sweet mcp` attaches to the first one the person opens."""
    headless = Session()
    mcp = SweetMCP(LocalBackend(headless, AGENT), author=AGENT, find_viewer=True)
    assert '"ui":false' in (await mcp.call_tool("status", {}))[0].text
    server = SessionServer(Session(), name="sales")
    await server.start()
    try:
        server.session.open(str(people))
        text = (await mcp.call_tool("sheets", {}))[0].text
        assert text.startswith("(Attached to the viewer the person opened: session 'sales'.)")
        assert "people" in text and mcp.backend.attached
        # (The session it left behind, and its audit log, say it left)
        assert headless.agents == {}
        assert headless.workspace.audit.entries[-1].action == "disconnect"
        assert not (await mcp.call_tool("status", {}))[0].text.startswith("(Attached")
    finally:
        await _stop(mcp, [server])


@needs_mcp
async def test_data_opened_headless_keeps_the_agent_there(sessions_dir, people):
    mcp = SweetMCP(LocalBackend(Session(), AGENT), author=AGENT, find_viewer=True)
    await mcp.call_tool("open", {"target": str(people)})
    server = SessionServer(Session(), name="sales")
    await server.start()
    try:
        await mcp.call_tool("status", {})
        assert not mcp.backend.attached and not mcp.find_viewer
    finally:
        await server.stop()


@needs_mcp
async def test_sweet_mcp_launch_elsewhere_still_serves(sessions_dir):
    """`sweet mcp --launch` in a terminal with no launcher warns, then serves headless."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sweet", "mcp", "--launch", "data.csv"],
        env={"SWEET_SESSIONS_DIR": str(sessions_dir), "PATH": "/usr/bin:/bin"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            status = await client.call_tool("status", {})
            assert '"ui":false' in status.content[0].text
