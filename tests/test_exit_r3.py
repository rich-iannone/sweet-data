"""R3 exit criterion: one pipeline file (a demographics table of a mock study's ADSL, made
in the viewer) makes the same table as text, PNG, HTML, Python, R, Word, RTF, and Typst;
and flipping between the viewer and the HTML view keeps the place.

The golden files are in tests/golden/demographics: `SWEET_UPDATE_GOLDEN=1 pytest
tests/test_exit_r3.py` writes them again (look at the diff before keeping it). The
pipeline file there is the one the viewer test makes."""

import hashlib
import html
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core.pipeline import Pipeline
from sweet.core.renderers import png_size
from sweet.ui.viewer import ViewerApp

from .test_html_view import Page, goto, open_view, opened  # noqa: F401 (a fixture)
from .test_renderers import needs_chrome
from .test_viewer import SIZE, answer_prompt, settle

pytest.importorskip("trialforge")

GOLDEN = Path(__file__).parent / "golden" / "demographics"
UPDATE = bool(os.environ.get("SWEET_UPDATE_GOLDEN"))
PIPELINE = GOLDEN / "demographics.sweet.yaml"

STUDY = "trialforge://parallel_continuous?seed=1"
#: The steps, as they're written on the viewer's command line
DATA = (
    "filter SAFFL = 'Y' | tabulate AGE 'Age (years)', SEX 'Sex', RACE 'Race', "
    "ETHNIC 'Ethnicity', HEIGHTBL 'Height (cm)', WEIGHTBL 'Weight (kg)' by TRT01P total"
)
TABLE = (
    "title 'Table 14.1.1 Demographics' subtitle 'Safety population' | stub statistic | "
    "group by variable | align center | source 'Mock data from trialforge (seed 1)'"
)
R_PACKAGES = ("DBI", "duckdb", "gt", "trialforge")


def golden(name: str, text: str) -> None:
    """`text` is what golden file `name` holds (or, updating, becomes it)."""
    path = GOLDEN / name
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.exists(), f"No golden file {name}: run with SWEET_UPDATE_GOLDEN=1"
    assert text == path.read_text(encoding="utf-8")


def made(pipeline: Pipeline) -> dict:
    """The pipeline, without its steps' ids."""
    d = pipeline.to_dict()
    for step in [*d["steps"], *d.get("table", [])]:
        step.pop("id", None)
    return d


def sweet(*args) -> str:
    """Run `sweet` (in the test's directory)."""
    result = CliRunner().invoke(cli.main, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def cells(page: str) -> list[str]:
    """The text of an HTML table's cells (and its title's), in order."""
    found = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", page, re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in found]


def word_text(path: Path) -> str:
    """A .docx's text, a paragraph a line."""
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode()
    paragraphs = re.findall(r"<w:p\b.*?</w:p>", xml, re.S)
    texts = ("".join(re.findall(r"<w:t\b[^>]*>([^<]*)</w:t>", p)) for p in paragraphs)
    return "\n".join(html.unescape(t) for t in texts) + "\n"


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(PIPELINE, tmp_path / PIPELINE.name)
    return tmp_path


async def test_the_table_is_made_in_the_viewer(tmp_path, opened):  # noqa: F811
    """The steps are written on the command line, and the table panel shows the table; the
    HTML view shows it too, and where the cursor is, either way."""
    app = ViewerApp([STUDY])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.sheet == "ADSL"
        for line in (DATA, TABLE):
            await pilot.press("colon")
            app.command_line.input.value = line
            await pilot.press("enter")
            await settle(pilot)
            assert app.command_line.has_class("hidden"), app.command_line.input.value
        assert app.grid.columns == [
            "variable", "statistic", "Drug A 10 mg (N=150)", "Placebo (N=150)", "Total (N=300)",
        ]  # fmt: skip
        assert not app.table_panel.has_class("hidden")
        assert "Table 14.1.1 Demographics" in str(app.table_panel.query_one("#table-text").render())

        # Flipping to the HTML view and back keeps the place
        app.grid.move_cursor(row=4, column="Placebo (N=150)")
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "Table 14.1.1 Demographics" in p.parts.get("table", ""))
        assert page.cursor == ["ADSL", 4, "Placebo (N=150)"]
        assert "66 (44.0%)" in page.parts["table"] and "66 (44.0%)" in page.parts["grid"]
        assert (await goto(view, {"sheet": "ADSL", "row": 10, "column": "Total (N=300)"}))[0] == 204
        await settle(pilot)
        assert (app.grid.cursor_row, app.grid.current_column) == (10, "Total (N=300)")
        assert app.grid.current_value() == "200 (66.7%)"
        await page.until(lambda p: p.cursor == ["ADSL", 10, "Total (N=300)"])
        await pilot.press("up")
        await page.until(lambda p: p.cursor == ["ADSL", 9, "Total (N=300)"])
        page.close()
        # (A page opened again starts where the viewer is)
        await pilot.press("B")
        await settle(pilot)
        page = await Page.open(view)
        await page.until(lambda p: p.cursor is not None)
        assert page.cursor == ["ADSL", 9, "Total (N=300)"]
        assert "Row <b>10</b> of 21 · <b>Total (N=300)</b>" in page.parts["bar"]
        page.close()

        await pilot.press("p")
        await settle(pilot, 0.1)
        await answer_prompt(pilot, str(tmp_path / "demographics.sweet.yaml"))

    saved = Pipeline.load(tmp_path / "demographics.sweet.yaml")
    assert saved.source == {"uri": STUDY, "format": "trialforge", "table": "ADSL"}
    if UPDATE:
        PIPELINE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp_path / "demographics.sweet.yaml", PIPELINE)
    assert made(saved) == made(Pipeline.load(PIPELINE))


def test_as_text_rtf_and_typst(cwd):
    for suffix in (".txt", ".rtf", ".typ"):
        sweet("run", PIPELINE.name, "-o", f"demographics{suffix}")
        golden(f"demographics{suffix}", (cwd / f"demographics{suffix}").read_text("utf-8"))
    text = (cwd / "demographics.txt").read_text("utf-8")
    assert "│ F " in text and "73 (48.7%)" in text and "Total (N=300)" in text


def test_as_word(cwd):
    sweet("run", PIPELINE.name, "-o", "demographics.docx")
    golden("demographics.docx.txt", word_text(cwd / "demographics.docx"))


def test_as_html_and_from_python(cwd):
    sweet("run", PIPELINE.name, "-o", "demographics.html")
    page = (cwd / "demographics.html").read_text("utf-8")
    golden("demographics.html.sha256", hashlib.sha256(page.encode()).hexdigest() + "\n")
    golden("demographics.cells.txt", "\n".join(cells(page)) + "\n")
    # The Python script makes the same page
    sweet("compile", PIPELINE.name, "--to", "python", "--save-as", "py.html", "-o", "t.py")
    script = (cwd / "t.py").read_text()
    assert "import trialforge as tf" in script and "import duckdb" in script
    subprocess.run([sys.executable, "t.py"], check=True, cwd=cwd, timeout=120)
    assert (cwd / "py.html").read_text("utf-8") == page


def r_has_packages() -> bool:
    if shutil.which("Rscript") is None:
        return False
    check = " && ".join(f"requireNamespace('{p}', quietly = TRUE)" for p in R_PACKAGES)
    run = subprocess.run(
        ["Rscript", "-e", f"quit(status = if ({check}) 0 else 1)"], capture_output=True
    )
    return run.returncode == 0


@pytest.mark.skipif(not r_has_packages(), reason=f"R needs {', '.join(R_PACKAGES)}")
def test_from_r(cwd):
    """The R script makes the study in R, the data with the pipeline's SQL (in DuckDB), and
    the table with gt: its HTML is gt's, so its cells are compared."""
    sweet("compile", PIPELINE.name, "--to", "r", "--save-as", "r.html", "-o", "t.R")
    script = (cwd / "t.R").read_text()
    assert 'study <- trialforge::study("parallel_continuous", seed = 1)' in script
    run = subprocess.run(["Rscript", "t.R"], cwd=cwd, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    expected = (GOLDEN / "demographics.cells.txt").read_text("utf-8").splitlines()
    assert cells((cwd / "r.html").read_text("utf-8")) == expected


@needs_chrome
def test_as_a_png(cwd):
    sweet("run", PIPELINE.name, "-o", "demographics.png")
    data = (cwd / "demographics.png").read_bytes()
    width, height = png_size(data)
    assert 400 < width < 2_000 and 500 < height < 3_000
    # (The Python script's is drawn from the same page, the same size)
    sweet("compile", PIPELINE.name, "--to", "python", "--save-as", "py.png", "-o", "t.py")
    subprocess.run([sys.executable, "t.py"], check=True, cwd=cwd, timeout=180)
    assert png_size((cwd / "py.png").read_bytes()) == (width, height)

