"""Tests for renderers (sweet.core.renderers): what a table is made into, on a screen or in
a file. A PNG or PDF is drawn in Chrome (with nokap): those tests are skipped where there's
no Chrome or Chromium."""

import io
import os

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core import renderers
from sweet.core.renderers import (
    NO_CHROME,
    RENDERERS,
    RenderError,
    missing,
    png_size,
    render,
    renderer_for,
    save_table,
    table_suffixes,
)
from sweet.core.table_steps import build_table
from sweet.core.text_form import parse_step

from .extras import needs_mcp

DATA = pl.DataFrame({"region": ["East", "West"], "revenue": [1200.5, 980.0]})


def chrome() -> bool:
    import nokap

    try:
        nokap.find_chrome()
    except nokap.ChromeNotFoundError:
        return False
    return True


needs_chrome = pytest.mark.skipif(not chrome(), reason="There's no Chrome or Chromium")


def table():
    steps = [parse_step("title 'Sales'", DATA.schema), parse_step("stripe", DATA.schema)]
    return build_table(DATA, steps)


@pytest.fixture
def no_chrome(monkeypatch):
    import nokap

    def find_chrome():
        raise nokap.ChromeNotFoundError("none")

    monkeypatch.setattr(nokap, "find_chrome", find_chrome)


def test_each_suffix_has_one_renderer():
    suffixes = table_suffixes()
    assert len(suffixes) == len(set(suffixes))
    assert suffixes[:4] == [".html", ".htm", ".png", ".pdf"]
    assert renderer_for("t.PNG").name == "png" and renderer_for("a/t.docx").name == "word"
    assert renderer_for("t.csv") is None and renderer_for("t") is None
    assert set(RENDERERS.names()) >= {"html", "png", "pdf", "word", "typst", "text"}


def test_how_a_python_script_saves_each_form():
    assert renderer_for("t.png").python.format(path="'t.png'") == "table.gtsave('t.png')"
    assert renderer_for("t.docx").imports == ("import gridwell",)
    assert renderer_for("t.html").imports == ()


def test_text_and_html_in_memory():
    assert "Sales" in render(table(), "text") and "\x1b[" in render(table(), "text", color=True)
    assert render(table(), "html").startswith("<!DOCTYPE html>")
    with pytest.raises(RenderError, match="saved as word, not made into it in memory"):
        render(table(), "word")


@needs_chrome
def test_the_table_as_a_png(tmp_path):
    data = render(table(), "png")
    assert data.startswith(b"\x89PNG")
    width, height = png_size(data)
    assert 100 < width < 2_000 and 50 < height < 1_000
    path = save_table(table(), tmp_path / "t.png")
    assert png_size(path.read_bytes()) == (width, height)
    assert missing("png") is None


@needs_chrome
def test_the_table_as_a_pdf(tmp_path):
    assert render(table(), "pdf").startswith(b"%PDF")
    assert save_table(table(), tmp_path / "out" / "t.pdf").read_bytes().startswith(b"%PDF")


def test_with_no_chrome_it_says_how_to_get_one(tmp_path, no_chrome):
    assert missing("png") == NO_CHROME and missing("html") is None
    with pytest.raises(RenderError, match="sweet install-chrome"):
        render(table(), "png")
    with pytest.raises(RenderError, match="needs Chrome or Chromium"):
        save_table(table(), tmp_path / "t.pdf")
    assert not (tmp_path / "t.pdf").exists()


def test_a_browser_problem_is_a_render_error(tmp_path, monkeypatch):
    import nokap

    monkeypatch.setattr(renderers, "_no_chrome", lambda: None)

    def gtsave(*args, **kwargs):
        raise nokap.ChromeStartError("it didn't start")

    t = table()
    monkeypatch.setattr(t, "gtsave", gtsave)
    with pytest.raises(RenderError, match="The browser couldn't draw the table: it didn't"):
        save_table(t, tmp_path / "t.png")


def test_the_browser_draws_text_in_gray(monkeypatch):
    """Its switch is added to any you give nokap, once, and the browser starts again with it."""
    import nokap

    closed = []
    monkeypatch.setattr(nokap, "close", lambda: closed.append(True))
    monkeypatch.setenv("NOKAP_CHROME_ARGS", "--lang=fr")
    for _ in range(2):
        monkeypatch.setattr(renderers, "_gray", False)
        with renderers._browser():
            pass
    assert os.environ["NOKAP_CHROME_ARGS"] == "--lang=fr --disable-lcd-text" and closed == [True]


@needs_chrome
def test_a_pngs_text_is_gray():
    """Chrome on Linux drew text's edges in red and blue (CI found them in a plot's PNG), for
    an LCD's pixels, and they show when the image is scaled or seen on another screen."""
    from PIL import Image

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="60">'
        '<text x="10" y="40" font-size="28" fill="#000000">Sweet Data 1.0</text></svg>'
    )
    rgb = Image.open(io.BytesIO(renderers.svg_png(svg))).convert("RGB").tobytes()
    pixels = [tuple(rgb[i : i + 3]) for i in range(0, len(rgb), 3)]
    assert any(max(p) < 100 for p in pixels)  # (The text is there)
    tinted = [p for p in pixels if max(p) - min(p) > 24]
    assert tinted == [], f"{len(tinted)} of the text's pixels are in color: {tinted[:5]}"


def test_png_size_needs_a_png():
    with pytest.raises(ValueError, match="isn't a PNG"):
        png_size(b"%PDF-1.4")


# -----------------------------------------------------------------------------
# The command line
# -----------------------------------------------------------------------------


@pytest.fixture
def cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    DATA.write_csv(tmp_path / "sales.csv")
    return tmp_path


def sweet(*args):
    return CliRunner().invoke(cli.main, [str(a) for a in args])


@needs_chrome
def test_do_and_compile_save_a_png(cwd):
    result = sweet("do", "sales.csv", "title 'Sales'", "-o", "t.png")
    assert result.exit_code == 0, result.output
    assert "→ t.png (the table)" in result.output
    assert (cwd / "t.png").read_bytes().startswith(b"\x89PNG")
    sweet("do", "sales.csv", "title 'Sales'", "--save", "p.sweet.yaml")
    result = sweet("run", "p.sweet.yaml", "-o", "t.pdf")
    assert result.exit_code == 0 and (cwd / "t.pdf").read_bytes().startswith(b"%PDF")
    result = sweet("compile", "p.sweet.yaml", "--to", "python", "--save-as", "t.png")
    assert result.exit_code == 0 and "table.gtsave(" in result.stdout


def test_do_without_chrome_says_how_to_get_it(cwd, no_chrome):
    result = sweet("do", "sales.csv", "title 'Sales'", "-o", "t.png")
    assert result.exit_code != 0 and "sweet install-chrome" in result.output


def test_install_chrome(monkeypatch):
    import nokap

    asked = []

    def install(version="stable", *, force=False):
        asked.append((version, force))
        return "/cache/chrome-headless-shell"

    monkeypatch.setattr(nokap, "install_chrome", install)
    result = sweet("install-chrome")
    assert result.exit_code == 0 and "at /cache/chrome-headless-shell" in result.output
    result = sweet("install-chrome", "--version", "156", "--force", "--json")
    assert result.exit_code == 0 and '"path": "/cache/chrome-headless-shell"' in result.output
    assert asked == [("stable", False), ("156", True)]

    def fails(version="stable", *, force=False):
        raise nokap.NokapError("no build for this platform")

    monkeypatch.setattr(nokap, "install_chrome", fails)
    result = sweet("install-chrome")
    assert result.exit_code == 2 and "Couldn't download Chrome: no build" in result.output


# -----------------------------------------------------------------------------
# The `table` tool, as an image
# -----------------------------------------------------------------------------

AGENT = "agent:test"
SSNS = ["123-45-6789", "987-65-4321"]


@pytest.fixture
def mcp(tmp_path):
    from sweet.core.session import Session
    from sweet.session.mcp import LocalBackend, SweetMCP

    path = tmp_path / "people.csv"
    pl.DataFrame({"name": ["Ann", "Bo"], "ssn": SSNS, "amount": [10.0, -5.0]}).write_csv(path)
    session = Session()
    session.open(str(path))
    session.propose_step("title 'People'")
    session.set_policy(mask="ssn")
    return SweetMCP(LocalBackend(session, AGENT))


@needs_mcp
@needs_chrome
async def test_the_table_tool_as_a_png(mcp):
    import base64

    text, image = await mcp.call_tool("table", {"image": True, "rows": 1})
    assert text.text.startswith("people: the table (1 table step), rows 0–1, as a PNG of ")
    assert "\nMasked: ssn" in text.text and "People" not in text.text  # (It's in the PNG)
    assert image.type == "image" and image.mime_type == "image/png"
    png = base64.b64decode(image.data)
    assert png.startswith(b"\x89PNG") and f"{png_size(png)[0]} × " in text.text
    # (Without image, it's drawn in text, as before)
    (drawn,) = await mcp.call_tool("table", {})
    assert "People" in drawn.text and not any(v in drawn.text for v in SSNS)


@needs_mcp
async def test_the_table_tool_without_chrome_says_how_to_get_it(mcp, no_chrome):
    with pytest.raises(RuntimeError, match="sweet install-chrome"):
        await mcp.call_tool("table", {"image": True})
