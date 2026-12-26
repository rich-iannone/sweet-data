"""Tests for the table panel's table as an image (sweet.ui.viewer.images): a PNG of it, in a
terminal that shows images. Headless, the viewer shows it in half cells (`images="halfcell"`),
and the PNG is made here (a test's own, or Chrome's, where there's one)."""

import io
from dataclasses import replace

import polars as pl
import pytest
from PIL import Image

from sweet.core import renderers
from sweet.ui.viewer import ViewerApp, images
from sweet.ui.viewer.images import fit, probe

SIZE = (140, 36)


def png(width=600, height=200) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def sales(tmp_path):
    path = tmp_path / "sales.csv"
    pl.DataFrame({"region": ["East", "West"], "revenue": [1200.5, 980.0]}).write_csv(path)
    return path


@pytest.fixture
def drawn(monkeypatch):
    """Each table drawn as a PNG (a white one, 600 × 200 px), not in Chrome."""
    tables = []

    def render(table, form, **options):
        tables.append(table)
        return png()

    monkeypatch.setattr(renderers, "render", render)
    return tables


async def settle(pilot):
    await pilot.pause(0.3)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause(0.05)


def test_probe_says_text_without_a_terminal(monkeypatch):
    monkeypatch.setenv("SWEET_IMAGES", "sixel")
    monkeypatch.setattr(images, "_terminal", lambda: False)
    assert probe() is None
    monkeypatch.setenv("SWEET_IMAGES", "off")
    monkeypatch.setattr(images, "_terminal", lambda: True)
    assert probe() is None


def test_a_terminal_that_doesnt_answer_the_probe_prints_nothing(monkeypatch, caplog):
    import logging

    from textual_image import _terminal

    def unanswered():  # (As textual-image does, when the terminal doesn't answer)
        logging.getLogger(_terminal.__name__).warning(
            "Failed to probe terminal capabilities", exc_info=TimeoutError()
        )
        return _terminal.TerminalCapabilities(_terminal.CellSize(10, 20), False, False)

    monkeypatch.delenv("SWEET_IMAGES", raising=False)
    monkeypatch.setattr(images, "_terminal", lambda: True)
    monkeypatch.setattr(_terminal, "probe_terminal", unanswered)
    assert probe() is None
    assert not caplog.records  # (Python prints a warning with no logging set up)
    assert not logging.getLogger(_terminal.__name__).disabled


def test_an_image_fits_its_text_to_the_terminals(monkeypatch):
    monkeypatch.setattr(images, "cell_size", lambda: (10, 20))
    # (A PNG's text is 32 px high; a cell's, about 17: so the PNG shows at about half size)
    assert fit(1200, 400, 100) == (62, 10)
    assert fit(1200, 400, 31) == (31, 5)  # (Narrower, to fit)


async def test_the_table_panel_shows_the_table_as_an_image(sales, drawn):
    app = ViewerApp([str(sales)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales'")
        app.run_command("panel.table")
        await settle(pilot)
        panel = app.table_panel
        image = panel.query_one("#table-image")
        assert panel.shows_image and image.display and image.png == png()
        assert not panel.query_one("#table-text").display
        assert app.screen_state()["table_panel_shows"] == "image"
        assert image.styles.width.value == fit(600, 200, 95)[0]
        assert panel.WIDTH == max(fit(600, 200, 95)[0] + panel.CHROME, panel.MIN_WIDTH)
        # T i shows it in text, and again as an image
        await pilot.press("T")
        await pilot.press("i")
        await settle(pilot)
        assert not panel.shows_image and not image.display
        assert "Sales" in str(panel.query_one("#table-text").render())
        assert app.screen_state()["table_panel_shows"] == "text"
        app.run_command("table.image")
        await settle(pilot)
        assert panel.shows_image and image.display
        # A change to the table draws it again
        drawn.clear()
        app.workspace.do("label revenue 'Revenue'")
        app._update_table_panel()
        await settle(pilot)
        assert len(drawn) == 1 and panel.shows_image


async def test_a_terminal_without_images_shows_text(sales, drawn):
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales'")
        app.run_command("panel.table")
        await settle(pilot)
        assert not app.table_panel.shows_image and drawn == []
        app.run_command("table.image")
        await settle(pilot)
        assert "doesn't show images" in str(list(app._notifications)[-1].message)


async def test_the_designer_shows_the_table_as_an_image(sales, drawn):
    """The designer's table is a PNG of it too, as the table panel's is (fills, a theme,
    and all, which the text can't show): drawn again as a field changes it, and in text
    and an image again with Ctrl+T."""
    from sweet.ui.viewer.designer import Field, TableDesigner

    app = ViewerApp([str(sales)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales'")
        app.run_command("table.design")
        await pilot.pause(0.6)
        await settle(pilot)
        designer = app.screen
        assert isinstance(designer, TableDesigner)
        image = designer.query_one("#designer-image")
        assert designer.image and image.display and image.png == png()
        assert not designer.query_one("#designer-table").display
        room = designer.query_one("#designer-preview").scrollable_content_region.width
        assert image.styles.width.value == fit(600, 200, room)[0]
        await designer.show_part("options")
        await settle(pilot)
        drawn.clear()
        theme = next(f for f in designer.query(Field) if f.kind == "theme")
        theme.query_one("Input").value = "background 'ivory'"
        await settle(pilot)
        assert len(drawn) == 1 and repr(drawn[0]._theme) == "Theme(background='ivory')"
        await pilot.press("ctrl+t")
        await settle(pilot)
        assert not designer.image and not image.display
        assert "Sales" in str(designer.query_one("#designer-table").render())
        await pilot.press("ctrl+t")
        await settle(pilot)
        assert designer.image and image.display


async def test_without_chrome_the_table_is_in_text(sales, monkeypatch):
    def render(table, form, **options):
        raise renderers.RenderError(renderers.NO_CHROME)

    monkeypatch.setattr(renderers, "render", render)
    app = ViewerApp([str(sales)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales'")
        app.run_command("panel.table")
        await settle(pilot)
        panel = app.table_panel
        assert not panel.shows_image and "Sales" in str(panel.query_one("#table-text").render())
        said = [str(n.message) for n in app._notifications]
        assert said == ["The table is in text: " + renderers.NO_CHROME]
        app.workspace.do("label revenue 'Revenue'")
        app._update_table_panel()
        await settle(pilot)
        assert len(list(app._notifications)) == 1  # (Said once)


async def test_saving_the_table_as_a_png_in_the_viewer(sales, tmp_path, monkeypatch):
    """A PNG is drawn in Chrome, which takes a moment: in a thread, so the viewer doesn't
    wait."""
    saved = []
    drawn = replace(renderers.RENDERERS.get("png"), save=lambda t, path: saved.append(path))
    monkeypatch.setitem(renderers.RENDERERS._items, "png", drawn)
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales'")
        app._save_data_to(str(tmp_path / "t.png"))
        await settle(pilot)
        assert [p.name for p in saved] == ["t.png"]
        said = [str(n.message) for n in app._notifications]
        path = tmp_path / "t.png"
        assert said[-2:] == [f"Saving the table as {path}…", f"Saved the table as {path}"]


def chrome() -> bool:
    return renderers.missing("png") is None


@pytest.mark.skipif(not chrome(), reason="There's no Chrome or Chromium")
async def test_the_table_drawn_in_chrome(sales):
    app = ViewerApp([str(sales)], images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Sales' | stripe")
        app.run_command("panel.table")
        await settle(pilot)
        panel = app.table_panel
        assert panel.shows_image and panel.query_one("#table-image").png.startswith(b"\x89PNG")
        width, height = renderers.png_size(panel.query_one("#table-image").png)
        assert panel.query_one("#table-image").styles.width.value == fit(width, height, 95)[0]
