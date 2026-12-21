"""Tests for plots (sweet.core.plots): what's plotted, its figure, the figure in braille, in
SVG, and as a PNG (each against a golden file), in a pipeline, in `sweet run`, in a
workspace, in the viewer's plot panel (`P`), and in the HTML view.

Run with SWEET_UPDATE_GOLDEN=1 to write the golden files again (tests/golden/plots).
"""

import io
import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core import plots
from sweet.core.bundle import save_bundle
from sweet.core.pipeline import Pipeline
from sweet.core.plots import MAX_POINTS, Plot, braille, check_plot, figure, plottable, svg
from sweet.core.policy import PolicyError
from sweet.core.renderers import (
    RenderError,
    is_plot_path,
    plot_suffixes,
    png_size,
    render,
    save_plot,
)
from sweet.core.steps import StepError
from sweet.core.text_form import parse_step
from sweet.core.workspace import OperationKind, Workspace
from sweet.ui.html import parts
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.panels import ColumnPicker, KeyMenu, PromptScreen

from .test_html_view import Page, open_view, opened  # noqa: F401  (`opened` is a fixture)
from .test_renderers import needs_chrome, no_chrome  # noqa: F401  (`no_chrome` too)
from .test_viewer import SIZE, settle, toasts

GOLDEN = Path(__file__).parent / "golden" / "plots"
UPDATE = bool(os.environ.get("SWEET_UPDATE_GOLDEN"))
AGENT = "agent:test"


def weather() -> pl.DataFrame:
    """Sixty days of weather, the same every time (there's nothing random in it): the day,
    its temperature, its ozone (missing on six days), its hours of sun, and the station."""
    rows = range(60)
    temp = [round(18 + 7 * math.sin(i / 5) + (i * 7 % 5) * 0.8, 1) for i in rows]
    return pl.DataFrame(
        {
            "day": [date(2026, 5, 1) + timedelta(days=i) for i in rows],
            "temp": temp,
            "ozone": [
                None if i % 11 == 4 else round(2.5 * t - 20 + (i * 13 % 9), 1)
                for i, t in zip(rows, temp, strict=True)
            ],
            "sun": [(i * 5 + 3) % 13 for i in rows],
            "station": ["north", "south", "east"] * 20,
        }
    )


#: The golden plots, by name
PLOTS = {
    "histogram": Plot("histogram", "ozone"),
    "scatter": Plot("scatter", "temp", "ozone"),
    "line": Plot("line", "day", "temp"),
}


def golden(name: str, text: str) -> None:
    path = GOLDEN / name
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    assert path.exists(), f"No golden file {name}: run with SWEET_UPDATE_GOLDEN=1"
    assert text == path.read_text(encoding="utf-8"), f"{name} isn't as it was"


@pytest.fixture
def parquet(tmp_path):
    path = tmp_path / "weather.parquet"
    weather().write_parquet(path)
    return path


# -----------------------------------------------------------------------------
# What's plotted
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,x,y,bins,message",
    [
        ("pie", "a", None, None, "A plot is a histogram, a scatter, or a line, not 'pie'"),
        ("histogram", None, None, None, "A histogram is of one column, x"),
        ("histogram", "a", "b", None, "A histogram is of one column, x"),
        ("scatter", "a", None, None, "A scatter plot is of two columns, x and y"),
        ("line", "a", None, None, "A line chart is of a column, y"),
        ("scatter", "a", "b", 5, "Only a histogram has bins, not a scatter plot"),
        ("histogram", "a", None, "ten", "A histogram's bins are a whole number, not 'ten'"),
        ("histogram", "a", None, True, "A histogram's bins are a whole number, not True"),
        ("histogram", "a", None, 0, "A histogram has from 1 to 100 bins, not 0"),
        ("histogram", "a", None, 101, "A histogram has from 1 to 100 bins, not 101"),
    ],
)
def test_a_plot_that_isnt_one_says_why(kind, x, y, bins, message):
    with pytest.raises(StepError, match=message.replace("(", r"\(")):
        Plot(kind, x, y, bins)


def test_a_plot_says_what_it_is_and_round_trips():
    cases = {
        Plot("histogram", "hours"): "a histogram of hours",
        Plot("histogram", "hours", bins=12): "a histogram of hours in 12 bins",
        Plot("scatter", "Temp", "Ozone"): "a scatter plot of Ozone against Temp",
        Plot("line", "day", "temp"): "a line chart of temp over day",
        Plot("line", None, "temp"): "a line chart of temp over the rows",
    }
    for plot, described in cases.items():
        assert plot.describe() == described
        assert Plot.from_dict(plot.to_dict()) == plot
    assert Plot("line", None, "temp").to_dict() == {"kind": "line", "y": "temp"}
    assert Plot("line", None, "temp").columns == ["temp"]


@pytest.mark.parametrize(
    "d,message",
    [
        (["histogram"], "A plot is a mapping"),
        ({"kind": "histogram", "x": "a", "colour": "red"}, "not colour"),
        ({"x": "a"}, "A plot says its kind"),
        ({"kind": "histogram", "x": 3}, "A plot's x is a column's name, not 3"),
    ],
)
def test_a_plot_read_from_a_file_says_whats_wrong(d, message):
    with pytest.raises(StepError, match=message):
        Plot.from_dict(d)


def test_a_plot_is_of_numbers_or_dates():
    schema = weather().with_columns(
        when=pl.lit(datetime(2026, 5, 1, 9)),
        late=pl.lit(True),
        kind=pl.lit("a").cast(pl.Categorical),
        took=pl.lit(timedelta(hours=1)),
    ).schema
    assert plottable(schema) == {"day": "date", "temp": "number", "ozone": "number",
                                 "sun": "number", "when": "datetime"}  # fmt: skip
    for column, what in [("station", "text"), ("late", "true or false"),
                         ("kind", "categories"), ("took", "durations")]:  # fmt: skip
        with pytest.raises(StepError, match=f"and {column} is {what}"):
            check_plot(Plot("histogram", column), schema)
    with pytest.raises(StepError, match="There's no column rain to plot"):
        check_plot(Plot("scatter", "temp", "rain"), schema)


# -----------------------------------------------------------------------------
# The figure
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lo,hi,labels",
    [
        (0, 100, ["0", "20", "40", "60", "80", "100"]),
        (0, 0.3, ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30"]),
        (-7, 23, ["-5", "0", "5", "10", "15", "20"]),
        (0, 3e6, ["0.0M", "0.5M", "1.0M", "1.5M", "2.0M", "2.5M", "3.0M"]),
        (10_000, 60_000, ["10,000", "20,000", "30,000", "40,000", "50,000", "60,000"]),
    ],
)
def test_number_ticks_are_round(lo, hi, labels):
    assert [label for _, label in plots._ticks(lo, hi, "number", 6)] == labels


def days(d: date) -> float:
    return float((d - date(1970, 1, 1)).days)


def microseconds(t: datetime) -> float:
    return (t - datetime(1970, 1, 1)) / timedelta(microseconds=1)


def test_time_ticks_are_round_times():
    year = plots._ticks(days(date(2026, 1, 1)), days(date(2026, 12, 31)), "date", 6)
    assert [label for _, label in year] == ["Jan 2026", "Mar", "May", "Jul", "Sep", "Nov"]
    # (A new year says so)
    winter = plots._ticks(days(date(2026, 11, 20)), days(date(2027, 2, 10)), "date", 3)
    assert [label for _, label in winter] == ["Dec 2026", "Jan 2027", "Feb"]
    # (Weeks, from a Monday)
    weeks = plots._ticks(days(date(2026, 5, 1)), days(date(2026, 6, 30)), "date", 9)
    assert [label for _, label in weeks][:3] == ["May 4, 2026", "May 11", "May 18"]
    assert {(date(1970, 1, 1) + timedelta(days=v)).weekday() for v, _ in weeks} == {0}
    decades = plots._ticks(days(date(1990, 1, 1)), days(date(2031, 1, 1)), "date", 4)
    assert [label for _, label in decades] == ["1990", "2000", "2010", "2020", "2030"]
    day = plots._ticks(
        microseconds(datetime(2026, 6, 1)), microseconds(datetime(2026, 6, 2)), "datetime", 6
    )
    assert [label for _, label in day][:3] == ["Jun 1 00:00", "03:00", "06:00"]
    assert [label for _, label in day][-1] == "Jun 2 00:00"


def test_a_histogram_counts_in_bins():
    df = weather()
    fig = figure(Plot("histogram", "ozone", bins=4), df)
    assert len(fig.bars) == 4 and sum(count for _, _, count in fig.bars) == 54
    assert fig.notes == ("6 rows missing a value are left out",)
    assert fig.title == "Histogram of ozone" and fig.y.label == "rows"
    # Whole numbers: a whole number of them to a bin, each in the middle of one
    fig = figure(Plot("histogram", "sun"), df)
    assert fig.bars[0][:2] == (-0.5, 1.5) and fig.notes == ()
    assert [count for _, _, count in fig.bars] == [9, 10, 9, 9, 9, 9, 5]
    # One value, in a bin around it
    fig = figure(Plot("histogram", "x"), pl.DataFrame({"x": [2.5, 2.5]}))
    assert (fig.bars[0][0], fig.bars[-1][1]) == (2.0, 3.0)
    assert sum(count for _, _, count in fig.bars) == 2


def test_a_line_goes_through_the_mean_of_rows_that_share_an_x():
    df = pl.DataFrame({"x": [1, 1, 2, 3, 3], "y": [2.0, 4.0, 5.0, None, 7.0]})
    fig = figure(Plot("line", "x", "y"), df)
    assert fig.points == ((1.0, 3.0), (2.0, 5.0), (3.0, 7.0))
    assert fig.title == "Line chart of mean y over x" and fig.y.label == "mean y"
    assert fig.notes == ("1 row missing a value is left out",)
    over_rows = figure(Plot("line", None, "y"), df)
    assert [x for x, _ in over_rows.points] == [1.0, 2.0, 3.0, 5.0]
    assert over_rows.x.label == "row" and over_rows.title == "Line chart of y over the rows"


def test_a_plot_of_many_points_draws_one_in_so_many():
    n = MAX_POINTS * 3 + 7
    df = pl.DataFrame({"x": range(n), "y": [i % 97 for i in range(n)]})
    scatter = figure(Plot("scatter", "x", "y"), df)
    assert len(scatter.points) <= MAX_POINTS
    assert scatter.notes == (f"{len(scatter.points):,} of the {n:,} points are drawn (one in 4)",)
    line = figure(Plot("line", "x", "y"), df)
    assert line.points[-1] == (float(n - 1), float((n - 1) % 97))  # (It goes all the way)


def test_dates_and_datetimes_are_plotted_by_their_clock():
    df = pl.DataFrame(
        {
            "at": [datetime(2026, 6, 1, h) for h in (0, 6, 12, 18)],
            "v": [1, 3, 2, 4],
        }
    ).with_columns(pl.col("at").dt.replace_time_zone("America/New_York"))
    fig = figure(Plot("line", "at", "v"), df)
    assert fig.points[0][0] == microseconds(datetime(2026, 6, 1))  # (At midnight there)
    assert fig.x.ticks[0][1] == "Jun 1 00:00"


@pytest.mark.parametrize(
    "frame,message",
    [
        (pl.DataFrame({"x": []}, schema={"x": pl.Float64}), "the sheet has no rows"),
        (pl.DataFrame({"x": [None, float("nan")]}), "no row has a value of x"),
    ],
)
def test_a_plot_of_nothing_says_so(frame, message):
    with pytest.raises(StepError, match=f"There's nothing to plot: {message}"):
        figure(Plot("histogram", "x"), frame)


# -----------------------------------------------------------------------------
# The same in braille, in SVG, and as a PNG
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(PLOTS))
def test_braille_golden(name):
    drawn = braille(figure(PLOTS[name], weather()))
    lines = drawn.splitlines()
    assert lines[0] == figure(PLOTS[name], weather()).title
    assert all(len(line) <= 72 for line in lines)
    assert any("⠁" <= char <= "⣿" for char in drawn)  # Some dots, in braille
    golden(f"{name}.txt", drawn + "\n")


@pytest.mark.parametrize("name", list(PLOTS))
def test_svg_golden(name):
    drawn = svg(figure(PLOTS[name], weather()))
    assert drawn.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400"')
    golden(f"{name}.svg", drawn + "\n")


def marks(png: bytes, frame: tuple[int, int, int, int], cell: int = 20) -> list[str]:
    """Where a PNG's marks are (its bars, its points, or its line: what's blue in it, in the
    `frame` of its axes, scaled to it), in cells `cell` pixels square: "#" for one with some
    of them, "." for one without. Outside the frame is text, whose edges a browser can draw
    in color (as Chrome does on Linux, a pixel's red, green, and blue a little apart), so
    some of it would be blue enough to count."""
    from PIL import Image, ImageChops

    red, _, blue = Image.open(io.BytesIO(png)).convert("RGB").split()
    blue = ImageChops.subtract(blue, red).point(lambda v: 255 if v > 40 else 0)
    width, height = blue.size
    scale = width / plots.SVG_WIDTH
    left, top, right, bottom = (round(v * scale) for v in frame)
    inside = Image.new("L", blue.size, 0)
    inside.paste(255, (left - 2, top - 2, right + 2, bottom + 2))  # (And a line's width)
    blue = ImageChops.multiply(blue, inside)
    cells = blue.resize((width // cell, height // cell), Image.Resampling.BOX)
    # (A cell's mean is 255 times the share of it that's blue: 1%, here)
    rows = [
        "".join("#" if cells.getpixel((x, y)) >= 3 else "." for x in range(cells.width))
        for y in range(cells.height)
    ]
    return rows


def _near(rows: list[str], y: int, x: int) -> bool:
    return any(
        0 <= y + dy < len(rows) and 0 <= x + dx < len(rows[0]) and rows[y + dy][x + dx] == "#"
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    )


@needs_chrome
@pytest.mark.parametrize("name", list(PLOTS))
def test_png_golden(name):
    """The PNG (the SVG drawn in Chrome, at twice its size) is golden where its marks are:
    a browser draws text in its own fonts, and its own way, so the test is of where the
    bars, the points, or the line are, between the axes, to within a cell of 20 pixels."""
    fig = figure(PLOTS[name], weather())
    png = render(fig, "png")
    assert png.startswith(b"\x89PNG") and png_size(png) == (1280, 800)
    found = marks(png, plots._frame(fig))
    path = GOLDEN / f"{name}.png.txt"
    if UPDATE:
        golden(path.name, "\n".join(found) + "\n")
        return
    assert path.exists(), f"No golden file {path.name}: run with SWEET_UPDATE_GOLDEN=1"
    expected = path.read_text().splitlines()
    assert len(found) == len(expected) and len(found[0]) == len(expected[0])
    cells = [(y, x) for y in range(len(found)) for x in range(len(found[0]))]
    missing = [(y, x) for y, x in cells if expected[y][x] == "#" and not _near(found, y, x)]
    extra = [(y, x) for y, x in cells if found[y][x] == "#" and not _near(expected, y, x)]
    assert missing == [] and extra == [], f"{name}'s marks moved: {missing[:5]} {extra[:5]}"
    count = sum(row.count("#") for row in expected)
    assert abs(sum(row.count("#") for row in found) - count) <= max(count // 10, 3)


@needs_chrome
def test_a_plot_saves_as_a_pdf(tmp_path):
    path = save_plot(figure(PLOTS["scatter"], weather()), tmp_path / "out" / "p.pdf")
    assert path.read_bytes().startswith(b"%PDF")


def test_a_plot_is_drawn_by_the_renderers(tmp_path):
    fig = figure(PLOTS["histogram"], weather())
    assert render(fig, "text") == braille(fig) and render(fig, "svg") == svg(fig)
    assert render(fig, "text", width=40, height=12) == braille(fig, 40, 12)
    assert render(fig, "html").startswith("<!doctype html>") and svg(fig) in render(fig, "html")
    assert plot_suffixes() == [".html", ".htm", ".png", ".pdf", ".svg", ".txt"]
    assert is_plot_path("a/b.SVG") and not is_plot_path("b.docx") and not is_plot_path("b")
    assert save_plot(fig, tmp_path / "p.txt").read_text() == braille(fig) + "\n"
    assert save_plot(fig, tmp_path / "p.svg").read_text() == svg(fig) + "\n"
    with pytest.raises(StepError, match=r"A plot is saved as .html, .htm, .png, .pdf, .svg, "
                       r"\.txt, not .docx"):  # fmt: skip
        save_plot(fig, tmp_path / "p.docx")
    with pytest.raises(RenderError, match="A plot isn't drawn as word"):
        render(fig, "word")


def test_with_no_chrome_a_png_of_a_plot_says_how_to_get_one(tmp_path, no_chrome):  # noqa: F811
    with pytest.raises(RenderError, match="sweet install-chrome") as e:
        save_plot(figure(PLOTS["line"], weather()), tmp_path / "p.png")
    assert "the table" not in str(e.value) and not (tmp_path / "p.png").exists()


# -----------------------------------------------------------------------------
# In a pipeline, and in `sweet run`
# -----------------------------------------------------------------------------


@pytest.fixture
def ws(parquet, monkeypatch):
    monkeypatch.chdir(parquet.parent)
    ws = Workspace()
    ws.load(parquet.name)
    return ws


def test_a_pipeline_keeps_the_plot_and_replays_it(ws, tmp_path):
    ws.apply_step(parse_step("filter temp > 15"))
    ws.set_plot(PLOTS["scatter"])
    path = ws.save_pipeline(tmp_path / "ozone.sweet.yaml")
    text = path.read_text()
    assert "version: 4" in text and "plot:\n  kind: scatter\n  x: temp\n  y: ozone" in text
    again = Pipeline.load(path)
    assert again.plot == PLOTS["scatter"]
    assert again.build_plot() == ws.build_plot()
    assert Pipeline.from_yaml(again.to_yaml()).to_dict() == again.to_dict()
    # (On other data, too)
    other = weather().head(20)
    assert again.build_plot(other) == figure(PLOTS["scatter"], again.run(other))
    with pytest.raises(StepError, match="A plot is a histogram, a scatter, or a line"):
        Pipeline.from_yaml("version: 4\nsteps: []\nplot:\n  kind: pie\n  x: temp\n")
    with pytest.raises(StepError, match="The pipeline has no plot"):
        Pipeline.from_yaml("version: 1\nsteps: []\n").build_plot()
    ws.set_plot(None)
    assert "version: 2" in ws.pipeline().to_yaml()  # (Without one, it's as it was)


def run(*args: str):
    return CliRunner().invoke(cli.main, ["run", *args])


@pytest.fixture
def saved(ws, tmp_path):
    """A pipeline with a histogram, and one with a table as well."""
    ws.set_plot(PLOTS["histogram"])
    plotted = ws.save_pipeline(tmp_path / "plot.sweet.yaml")
    ws.apply_step(parse_step("title 'Weather'"))
    both = ws.save_pipeline(tmp_path / "both.sweet.yaml")
    return plotted, both


def test_sweet_run_draws_the_plot_or_saves_it(saved, tmp_path):
    plotted, both = saved
    fig = figure(PLOTS["histogram"], weather())
    result = run(str(plotted))
    assert result.exit_code == 0, result.output
    assert "Histogram of ozone" in result.output and "6 rows missing a value" in result.output
    assert "⣿" in result.output and "day" in result.output  # (And the rows, before it)
    result = run(str(plotted), "-o", str(tmp_path / "ozone.svg"))
    assert result.exit_code == 0 and "ozone.svg (the plot)" in result.output
    assert (tmp_path / "ozone.svg").read_text() == svg(fig) + "\n"
    result = run(str(plotted), "-o", str(tmp_path / "ozone.txt"))
    assert (tmp_path / "ozone.txt").read_text() == braille(fig) + "\n"
    # (A data file is the data, and --to says a .txt is too)
    assert run(str(plotted), "-o", str(tmp_path / "out.csv")).exit_code == 0
    assert pl.read_csv(tmp_path / "out.csv").height == 60
    # With table steps too, -o .txt is the table's, unless --plot says it's the plot's
    run(str(both), "-o", str(tmp_path / "table.txt"))
    assert "Weather" in (tmp_path / "table.txt").read_text()
    result = run(str(both), "--plot", "-o", str(tmp_path / "plot.txt"))
    assert result.exit_code == 0, result.output
    assert (tmp_path / "plot.txt").read_text() == braille(fig) + "\n"
    result = run(str(both), "--plot")
    assert "Histogram of ozone" in result.output and "Weather" not in result.output


def test_sweet_run_says_what_a_plot_cant_be(saved, tmp_path):
    plotted, _ = saved
    result = run(str(plotted), "--plot", "-o", str(tmp_path / "plot.docx"))
    assert result.exit_code != 0 and "A plot is saved as .html, .htm, .png" in result.output
    bare = tmp_path / "bare.sweet.yaml"
    bare.write_text(plotted.read_text().split("plot:")[0])
    result = run(str(bare), "--plot")
    assert result.exit_code != 0 and "The pipeline has no plot" in result.output
    # (A plot of a column the data hasn't is the step's error)
    other = tmp_path / "other.csv"
    pl.DataFrame({"temp": [1.0]}).write_csv(other)
    result = run(str(plotted), "-i", str(other))
    assert result.exit_code != 0 and "There's no column ozone to plot" in result.output


def test_sweet_run_json_says_the_plot(saved, tmp_path):
    plotted, _ = saved
    out = json.loads(run(str(plotted), "--json").output)
    assert out["plot"] == {"kind": "histogram", "x": "ozone"}
    assert out["plot_text"].startswith("Histogram of ozone\nrows\n")
    out = json.loads(run(str(plotted), "--json", "-o", str(tmp_path / "p.svg")).output)
    assert out["output_kind"] == "plot" and out["plot_text"] is None


# -----------------------------------------------------------------------------
# In a workspace
# -----------------------------------------------------------------------------


def test_a_plot_is_undone_as_a_step_is(ws):
    events = []
    ws.subscribe(lambda event, payload: events.append(event))
    ws.set_plot({"kind": "histogram", "x": "temp"})
    ws.set_plot(PLOTS["scatter"])
    ws.set_plot(PLOTS["scatter"])  # (The same again changes nothing)
    assert ws.plot() == PLOTS["scatter"] and events.count("plot") == 2
    assert [op.kind for op in ws.history()][-2:] == [OperationKind.PLOT, OperationKind.PLOT]
    assert ws.history()[-1].metadata["description"] == "a scatter plot of ozone against temp"
    ws.undo()
    assert ws.plot() == Plot("histogram", "temp")
    ws.undo()
    assert ws.plot() is None and not ws.can_undo
    ws.redo()
    ws.redo()
    assert ws.plot() == PLOTS["scatter"]
    ws.set_plot(None)
    assert ws.history()[-1].metadata["description"].startswith("no plot (was a scatter plot")
    ws.undo()
    assert ws.plot() == PLOTS["scatter"]
    with pytest.raises(StepError, match="station is text"):
        ws.set_plot(Plot("histogram", "station"))
    with pytest.raises(StepError, match="A plot says its kind"):
        ws.set_plot({"x": "temp"})


def test_a_plot_follows_its_sheet(ws, tmp_path):
    ws.set_plot(PLOTS["line"])
    ws.branch_at("early", 0)
    assert ws.plot("early") == PLOTS["line"]
    # (A sheet derived from it is of other columns: it doesn't have it)
    assert ws.plot(ws.derive_sheet("count station", sheet_name="weather")) is None
    # A bundle keeps it
    path = save_bundle(ws, tmp_path / "b")
    again = Workspace.open(path)
    assert again.plot("weather") == PLOTS["line"] and again.plot("early") == PLOTS["line"]
    # A plot whose column has gone says so
    ws.switch("weather")
    ws.apply_step(parse_step("drop temp"))
    with pytest.raises(StepError, match="There's no column temp to plot"):
        ws.build_plot()


# -----------------------------------------------------------------------------
# In the viewer: P, and the plot panel
# -----------------------------------------------------------------------------


def plot_panel(app) -> tuple[str, str, str]:
    """The plot panel's title, hints, and plot (or error), as text."""
    panel = app.plot_panel
    return tuple(
        str(panel.query_one(f"#plot-{part}").render()) for part in ("title", "note", "text")
    )


async def at(pilot, column: str) -> None:
    pilot.app.goto_column(column)
    await settle(pilot, 0.1)


async def test_p_on_a_column_draws_a_histogram_and_u_undoes_it(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "ozone")
        await pilot.press("P")
        await settle(pilot, 0.2)
        menu = app.screen
        assert isinstance(menu, KeyMenu) and menu._title == "Plot ozone"
        assert [key for key, _ in menu._keys] == ["h", "b", "s", "l", "P"]
        await pilot.press("h")
        await settle(pilot)
        assert toasts(app, "A histogram of ozone · u undoes it")
        assert app.workspace.plot() == Plot("histogram", "ozone")
        title, hints, text = plot_panel(app)
        assert title == "Plot" and "P on a column changes it" in hints
        assert text.startswith("Histogram of ozone\nrows\n") and "6 rows missing a value" in text
        state = app.screen_state()
        assert state["plot_panel_open"] and state["plot_panel"] == "a histogram of ozone"
        assert state["plot_panel_shows"] == "text"
        assert state["plot_text"] == braille(figure(PLOTS["histogram"], weather()), 60, 16)
        # The plot follows the data
        app.apply_step(parse_step("filter ozone > 30"))
        await settle(pilot)
        assert "6 rows missing" not in plot_panel(app)[2]
        await pilot.press("u")
        await settle(pilot)
        await pilot.press("u")
        await settle(pilot)
        assert app.workspace.plot() is None
        assert plot_panel(app)[:2] == ("No plot yet", "P on a column (or two) plots it")
        assert app.screen_state()["plot_panel"] == "no plot"
        await pilot.press("U")
        await settle(pilot)
        assert plot_panel(app)[2].startswith("Histogram of ozone")
        # P, then P hides it (and shows it again)
        await pilot.press("P", "P")
        await settle(pilot)
        assert app.plot_panel.has_class("hidden") and "plot_panel" not in app.screen_state()


async def test_a_histogram_in_so_many_bins(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "temp")
        await pilot.press("P", "b")
        await settle(pilot, 0.2)
        assert isinstance(app.screen, PromptScreen)
        await pilot.press(*"ten", "enter")
        await settle(pilot)
        assert toasts(app, "A histogram's bins are a whole number, not 'ten'")
        assert app.workspace.plot() is None
        await pilot.press("P", "b")
        await settle(pilot, 0.2)
        await pilot.press(*"500", "enter")
        await settle(pilot)
        assert toasts(app, "A histogram has from 1 to 100 bins, not 500")
        await pilot.press("P", "b")
        await settle(pilot, 0.2)
        await pilot.press("8", "enter")
        await settle(pilot)
        assert app.workspace.plot() == Plot("histogram", "temp", bins=8)
        assert toasts(app, "A histogram of temp in 8 bins · u undoes it")
        await pilot.press("P", "b")  # (It asks again with how many it has)
        await settle(pilot, 0.2)
        assert app.screen._value == "8"


async def test_a_scatter_plot_or_a_line_chart_of_a_column_against_another(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "ozone")
        await pilot.press("P", "s")
        await settle(pilot, 0.2)
        picker = app.screen
        assert isinstance(picker, ColumnPicker)
        assert picker._title == "A scatter plot of ozone against…"
        assert [(value, what) for value, _, what in picker._choices] == [
            ("day", "date"),
            ("temp", "f64"),
            ("sun", "i64"),
        ]
        await pilot.press("down", "enter")
        await settle(pilot)
        assert app.workspace.plot() == Plot("scatter", "temp", "ozone")
        assert plot_panel(app)[2].startswith("Scatter plot of ozone against temp")
        # A line chart is over a date first, or the rows, then a number
        await pilot.press("P", "l")
        await settle(pilot, 0.2)
        assert [value for value, _, _ in app.screen._choices] == ["day", "", "temp", "sun"]
        await pilot.press("down", "enter")
        await settle(pilot)
        assert app.workspace.plot() == Plot("line", None, "ozone")
        assert toasts(app, "A line chart of ozone over the rows · u undoes it")
        await pilot.press("P", "l")
        await settle(pilot, 0.2)
        await pilot.press("escape")  # (No choice, no plot)
        await settle(pilot)
        assert app.workspace.plot() == Plot("line", None, "ozone")


async def test_two_selected_columns_are_plotted_against_each_other(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "day")
        await pilot.press("shift+right", "P")
        await settle(pilot, 0.2)
        assert app.screen._title == "Plot day and temp"
        assert app.screen._keys[:2] == [
            ("s", "scatter plot of temp against day"),
            ("l", "line chart of temp over day"),
        ]
        await pilot.press("l")
        await settle(pilot)
        assert app.workspace.plot() == PLOTS["line"]
        assert plot_panel(app)[2].startswith("Line chart of temp over day")
        await at(pilot, "temp")
        await pilot.press("shift+right", "P", "s")
        await settle(pilot)
        assert app.workspace.plot() == Plot("scatter", "temp", "ozone")
        await at(pilot, "temp")
        await pilot.press("shift+right", "shift+right", "P")  # (Three columns are too many)
        await settle(pilot, 0.2)
        assert app.screen._title.startswith("Plot · A plot is of one column or two, not 3")
        assert [key for key, _ in app.screen._keys] == ["P", "x"]
        await pilot.press("x")
        await settle(pilot)
        assert app.workspace.plot() is None and toasts(app, "Removed the plot · u undoes it")


async def test_a_column_of_text_isnt_plotted(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "station")
        await pilot.press("P")
        await settle(pilot, 0.2)
        assert not isinstance(app.screen, KeyMenu)
        assert toasts(app, "A plot is of numbers or dates, and station is text (# counts its "
                      "values, and C changes its type)")  # fmt: skip
        app.run_command("plot.histogram")
        await settle(pilot)
        assert app.workspace.plot() is None


async def test_the_plot_is_saved_with_the_pipeline(parquet, tmp_path):
    app = ViewerApp([str(parquet)])
    app.system_clipboard = False
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        assert app._unsaved() == []
        await at(pilot, "temp")
        await pilot.press("P", "h")
        await settle(pilot)
        assert app._unsaved() == ["[b]weather[/b] · the plot not saved"]
        path = tmp_path / "weather.sweet.yaml"
        app._save_pipeline_to(str(path))
        await settle(pilot)
        assert toasts(app, f"Saved 0 step(s) and the plot to {path}")
        assert app._unsaved() == [] and Pipeline.load(path).plot == Plot("histogram", "temp")
        await pilot.press("P", "s", "enter")
        await settle(pilot)
        assert app._unsaved() == ["[b]weather[/b] · the plot not saved"]


async def test_an_agent_plots_in_auto_mode_and_sees_the_plot_unless_its_masked(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "ozone")
        session = app.session
        with pytest.raises(PolicyError, match="Only the person can run 'plot.menu'"):
            session.command("plot.menu", author=AGENT)
        with pytest.raises(PolicyError):
            session.command("plot.histogram", author=AGENT)  # (Not in ask mode)
        session.set_policy(mode="auto")
        session.command("plot.histogram", author=AGENT)
        await settle(pilot)
        assert app.workspace.plot() == PLOTS["histogram"]
        seen = session.screen(author=AGENT)
        assert seen["plot_panel"] == "a histogram of ozone"
        assert seen["plot_text"].startswith("Histogram of ozone")
        session.set_policy(mask="ozone")
        seen = session.screen(author=AGENT)
        assert seen["plot_text"] == "(The plot is of a column masked from agents)"
        assert session.screen()["plot_text"].startswith("Histogram of ozone")  # (The person's)


async def test_a_plot_of_a_column_thats_gone_says_so(parquet):
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        await at(pilot, "sun")
        await pilot.press("P", "h")
        await settle(pilot)
        app.apply_step(parse_step("drop sun"))
        await settle(pilot)
        assert plot_panel(app)[2] == "There's no column sun to plot"
        assert app.screen_state()["plot_text"] == "There's no column sun to plot"


# -----------------------------------------------------------------------------
# In the HTML view
# -----------------------------------------------------------------------------


def test_the_plot_part():
    drawn = svg(figure(PLOTS["scatter"], weather()))
    part = parts.plot(drawn)
    assert part == f'<div class="panel"><h2>Plot</h2><div class="plot-card">{drawn}</div></div>'
    assert "&lt;b&gt;" in parts.plot(error="There's no column <b> to plot")


async def test_the_html_view_shows_the_plot_as_svg(parquet, opened):  # noqa: F811
    app = ViewerApp([str(parquet)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        assert page.parts.get("plot", "") == ""
        app.workspace.set_plot(PLOTS["scatter"])
        await settle(pilot)
        await page.until(lambda p: "<svg" in p.parts.get("plot", ""))
        assert svg(app.workspace.build_plot()) in page.parts["plot"]
        app.apply_step(parse_step("drop ozone"))
        await settle(pilot)
        await page.until(lambda p: "class=\"problem\"" in p.parts["plot"])
        assert "The plot can&#x27;t be drawn: There&#x27;s no column ozone to plot" in (
            page.parts["plot"]
        )
        app.workspace.undo()
        app.workspace.set_plot(None)
        await settle(pilot)
        await page.until(lambda p: p.parts["plot"] == "")
        page.close()
