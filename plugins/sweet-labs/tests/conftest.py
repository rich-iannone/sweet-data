"""Shared test setup."""

import webbrowser

import pytest

from sweet.core import clipboard
from sweet_labs import memory, patterns


@pytest.fixture(autouse=True)
def memory_dir(tmp_path, monkeypatch):
    """Keep what the agents and the pattern store remember out of `~/.sweet/memory`: it's
    the test's own folder."""
    folder = tmp_path / "memory"
    monkeypatch.setattr(memory, "DEFAULT_MEMORY_DIR", folder)
    monkeypatch.setattr(patterns.PatternStore, "DEFAULT_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def no_system_clipboard(monkeypatch):
    """Keep tests off the system clipboard: the clipboard tools are never found."""
    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: [])


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """Keep tests from opening the person's browser."""
    monkeypatch.setattr(webbrowser, "open", lambda *args, **kwargs: False)
