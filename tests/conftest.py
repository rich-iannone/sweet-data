"""Shared test setup."""

import pytest

from sweet.core import clipboard
from sweet.ui.viewer import ViewerApp


@pytest.fixture(autouse=True)
def no_system_clipboard(monkeypatch):
    """Keep tests off the system clipboard: the viewer copies and pastes through the
    terminal's alone, and the clipboard tools are never found."""
    monkeypatch.setattr(ViewerApp, "system_clipboard", False)
    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: [])
