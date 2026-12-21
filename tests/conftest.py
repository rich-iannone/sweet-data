"""Shared test setup."""

import importlib
import webbrowser

import pytest

from sweet.core import clipboard, plugins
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


@pytest.fixture
def install_plugin(tmp_path, monkeypatch):
    """Install a plugin for the test as pip would: its files, and its package's dist-info
    (its version, what it needs, its entry points), in a folder on sys.path. Sweet finds it
    at the next registry read, and it's gone after the test.

        install_plugin("sweet-geo", {"sweet_geo/__init__.py": CODE})
    """
    site = tmp_path / "site-packages"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    plugins.reset()

    def install(dist, files, *, entry_points=None, requires=(), version="0.1.0"):
        for relative, text in files.items():
            path = site / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        module = dist.replace("-", "_").lower()
        info = site / f"{module}-{version}.dist-info"
        info.mkdir()
        needs = "".join(f"Requires-Dist: {r}\n" for r in requires)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n{needs}"
        )
        points = entry_points or {module.removeprefix("sweet_"): module}
        lines = "".join(f"{name} = {target}\n" for name, target in points.items())
        (info / "entry_points.txt").write_text(f"[sweet.plugins]\n{lines}")
        importlib.invalidate_caches()
        plugins.reset()
        return site

    yield install
    plugins.reset()
    importlib.invalidate_caches()
