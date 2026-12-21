"""Plugins' panels in the viewer (key I): beside the grid, drawn away from the screen as the
cursor moves, saying why one failed, its image where the terminal shows images, and kept
from agents on a sheet with masked columns."""

import io

import polars as pl
import pytest
from PIL import Image

from sweet.core import renderers
from sweet.ui.viewer import ViewerApp

SIZE = (140, 36)

PANELS = '''
from sweet import plugin


@plugin.panel("spread", title="Spread")
def spread(data):
    """The column's range."""
    values = data.collect()[data.column]
    return f"{data.column}: {values.min()} to {values.max()}"


@plugin.panel("cell", title="The cell", follows="cell")
def cell(data):
    return f"{data.value!r} of {data.row}"


@plugin.panel("boom", title="Boom", follows="sheet")
def boom(data):
    raise RuntimeError("no luck")


@plugin.panel("box", title="Box")
def box(data):
    return plugin.PanelView(
        text="\\x1b[31mred\\x1b[0m box",
        svg='<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"></svg>',
    )
'''


def png(width=400, height=200) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "a.csv"
    pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).write_csv(path)
    return path


@pytest.fixture
def panels(install_plugin):
    return install_plugin("sweet-panels", {"sweet_panels/__init__.py": PANELS})


async def settle(pilot):
    await pilot.pause(0.2)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause(0.05)


def shown(app) -> tuple[str, str, str]:
    """The plugin panel's title, hints, and text."""
    panel = app.plugin_panel
    return tuple(
        str(panel.query_one(f"#panel-{part}").render()) for part in ("title", "note", "text")
    )


async def choose(pilot, key: str) -> None:
    await pilot.press("I")
    await pilot.pause(0.1)
    await pilot.press(key)
    await settle(pilot)


async def test_i_shows_a_plugins_panel_that_follows_the_cursor(data, panels):
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("I")
        await pilot.pause(0.1)
        menu = str(app.screen.query_one("#menu-keys").render())
        assert "1  Spread" in menu and "4  Box" in menu
        await pilot.press("1")
        await settle(pilot)
        assert shown(app) == ("Spread", "from the plugin panels · I chooses another", "a: 1 to 3")
        state = app.screen_state()
        assert state["plugin_panel_open"] and state["plugin_panel"] == "spread"
        assert state["panel_text"] == "a: 1 to 3" and not state["panel_failed"]
        await pilot.press("right")
        await settle(pilot)
        assert shown(app)[2] == "b: x to z"
        # (The menu says which is shown, and I hides it)
        await pilot.press("I")
        await pilot.pause(0.1)
        assert "1  Spread (shown)" in str(app.screen.query_one("#menu-keys").render())
        await pilot.press("I")
        await settle(pilot)
        assert app.plugin_panel.has_class("hidden")
        assert not app.screen_state()["plugin_panel_open"]
        assert "panel_text" not in app.screen_state()


async def test_a_panel_that_follows_the_cell(data, panels):
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await choose(pilot, "2")
        assert shown(app)[2] == "1 of {'a': 1, 'b': 'x'}"
        await pilot.press("down", "right")
        await settle(pilot)
        assert shown(app)[2] == "'y' of {'a': 2, 'b': 'y'}"


async def test_a_panel_that_fails_says_why(data, panels):
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await choose(pilot, "3")
        assert shown(app)[2] == "RuntimeError: no luck"
        assert app.plugin_panel.query_one("#panel-text").has_class("-error")
        state = app.screen_state()
        assert state["panel_failed"] and state["panel_text"] == "RuntimeError: no luck"


async def test_a_panels_image_where_the_terminal_shows_images(data, panels, monkeypatch):
    monkeypatch.setattr(renderers, "svg_png", lambda svg: png())
    app = ViewerApp([str(data)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await choose(pilot, "4")
        panel = app.plugin_panel
        assert panel.shows_image and panel.query_one("#panel-image").png == png()
        assert shown(app)[2] == "red box"  # (Its colors are the terminal's)
        assert app.screen_state()["panel_image"].startswith("data:image/svg+xml;base64,")


async def test_without_chrome_a_panel_is_text(data, panels, monkeypatch):
    def no_chrome(svg):
        raise renderers.RenderError("Chrome isn't here")

    monkeypatch.setattr(renderers, "svg_png", no_chrome)
    app = ViewerApp([str(data)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await choose(pilot, "4")
        assert not app.plugin_panel.shows_image and shown(app)[2] == "red box"
        assert any("The panel's image isn't shown" in str(n.message) for n in app._notifications)


async def test_agents_dont_see_a_panel_of_masked_data(data, panels):
    app = ViewerApp([str(data)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await choose(pilot, "1")
        session = app.session
        assert session.screen(author="agent:claude")["panel_text"] == "a: 1 to 3"
        assert "panel_image" not in session.screen(author="agent:claude", images=True)
        app.grid.move_cursor(column="b")
        await pilot.press("m")
        await settle(pilot)
        assert session.screen(author="agent:claude")["panel_text"] == (
            "(The panel is of a sheet with columns masked from agents)"
        )
        assert session.screen()["panel_text"] == "b: x to z"  # (The person's)


async def test_one_panel_toggles_and_none_says_so(data, install_plugin):
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("I")
        await settle(pilot)
        assert any("No plugin adds a panel" in str(n.message) for n in app._notifications)
    code = "from sweet import plugin\n\n@plugin.panel('only')\ndef only(data):\n    return 'hi'\n"
    install_plugin("sweet-only", {"sweet_only/__init__.py": code})
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("I")
        await settle(pilot)
        assert shown(app) == ("Only", "from the plugin only · I hides it", "hi")
        await pilot.press("I")
        await settle(pilot)
        assert app.plugin_panel.has_class("hidden")


async def test_the_command_palette_has_each_panel(data, panels):
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.show_plugin_panel("cell")
        await settle(pilot)
        assert shown(app)[0] == "The cell"
        from sweet.ui.viewer.commands import SweetCommands

        provider = SweetCommands(app.screen)
        labels = [entry[0] for entry in provider._entries()]
        assert "Plugin panel: Spread" in labels and "Plugin panel: Box" in labels


async def test_a_plugin_that_didnt_load_is_said(data, install_plugin):
    install_plugin("sweet-broken", {"sweet_broken/__init__.py": "raise ValueError('no')\n"})
    app = ViewerApp([str(data)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        said = [str(n.message) for n in app._notifications]
        assert any(
            "The plugin broken didn't load: `sweet plugins doctor` says why" in s for s in said
        )


async def test_the_viewer_follows_a_plugins_stream(install_plugin):
    code = (
        "from sweet import plugin\n\n\n"
        "class Ticks(plugin.StreamSource):\n"
        "    kind = 'tick'\n\n"
        "    async def batches(self):\n"
        "        yield [{'n': 0}, {'n': 1}]\n\n\n"
        "@plugin.stream_source('tick')\n"
        "def ticks(url, format='auto'):\n"
        "    return Ticks(format)\n"
    )
    install_plugin("sweet-ticks", {"sweet_ticks/__init__.py": code})
    app = ViewerApp(["tick://here"])
    async with app.run_test(size=SIZE) as pilot:
        for _ in range(30):  # (The rows arrive as the stream's read)
            await pilot.pause(0.1)
            if "n" in app.workspace.df.columns:
                break
        assert app.workspace.df["n"].to_list() == [0, 1]
