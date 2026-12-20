"""Shared test setup."""

import webbrowser

import pytest

from sweet.core import clipboard
from sweet.ui.viewer import ViewerApp

#: What tells `sweet.session.launch` which terminal it's in
TERMINAL_ENV = [
    "TMUX", "TMUX_PANE", "ZELLIJ", "ZELLIJ_SESSION_NAME", "REX_BLOCK", "REX_SESSION",
    "WEZTERM_PANE", "KITTY_WINDOW_ID", "KITTY_LISTEN_ON", "TERM_PROGRAM", "ITERM_SESSION_ID",
]  # fmt: skip


@pytest.fixture(autouse=True)
def no_system_clipboard(monkeypatch):
    """Keep tests off the system clipboard: the viewer copies and pastes through the
    terminal's alone, and the clipboard tools are never found."""
    monkeypatch.setattr(ViewerApp, "system_clipboard", False)
    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: [])


@pytest.fixture(autouse=True)
def no_terminal(monkeypatch):
    """Keep tests from opening panes in the terminal they run in."""
    for name in TERMINAL_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """Keep tests from opening the person's browser (the HTML view's `B`)."""
    monkeypatch.setattr(webbrowser, "open", lambda *args, **kwargs: False)
