"""Snapshot tests of the viewer's main screens at four terminal sizes.

These are the baseline for layout work: side panels, borders, and text in tight spaces.
After an intended change to the look, review the new screens and accept them with

    uv run pytest tests/test_snapshots.py --snapshot-update
"""

from datetime import date

import polars as pl
import pytest
from textual import events
from textual.worker import WorkerCancelled

from sweet.ui.viewer import ViewerApp

SIZES = [(60, 20), (80, 24), (120, 40), (200, 60)]
SIZE_IDS = [f"{w}x{h}" for w, h in SIZES]
N = 200


@pytest.fixture
def orders(tmp_path, monkeypatch):
    """A small, fixed table with mixed types, nulls, and long text, opened by a relative path
    (the top bar shows the path relative to the working directory)."""
    i = pl.int_range(0, N, eager=True)
    df = pl.DataFrame({"order_id": i}).with_columns(
        customer=pl.format("Customer {}", i % 37),
        region=pl.when(i % 4 == 0)
        .then(pl.lit("North"))
        .when(i % 4 == 1)
        .then(pl.lit("South"))
        .when(i % 4 == 2)
        .then(pl.lit("East"))
        .otherwise(None),
        amount=(i * 7919 % 10_000) / 7.0,
        quantity=(i * 31 % 12) + 1,
        shipped=i % 3 != 0,
        ordered=pl.lit(date(2026, 1, 1)) + pl.duration(days=i % 90),
        note=pl.when(i % 5 == 0)
        .then(pl.lit("Left at the side door; customer asked us to call ahead next time"))
        .otherwise(None),
    )
    df.write_parquet(tmp_path / "orders.parquet")
    monkeypatch.chdir(tmp_path)
    return "orders.parquet"


@pytest.fixture
def prices(tmp_path, monkeypatch):
    """Prices kept as text ("$1,234.50"), for the change-type form."""
    pl.DataFrame(
        {
            "name": ["Ann", "Bo", "Cy", "Di"],
            "price": ["$1,234.50", "$12", "(7)", "$3,000"],
            "joined": ["2026-01-02", "2026-02-03", "2026-03-04", "2026-04-05"],
        }
    ).write_csv(tmp_path / "prices.csv")
    monkeypatch.chdir(tmp_path)
    return "prices.csv"


async def settle(pilot, seconds: float = 0.3):
    """Let background work (row counts, column stats) finish before the screenshot."""
    await pilot.pause(seconds)
    # (A DirectoryTree's "_loader" worker waits for folders to open until it's unmounted;
    # and given no workers, wait_for_complete waits for all of them)
    workers = [w for w in pilot.app.workers if w.group != "_loader"]
    try:
        if workers:
            await pilot.app.workers.wait_for_complete(workers)
    except WorkerCancelled:
        pass
    # A text cursor blinks off half a second after its input is focused, so on a slow run
    # the screenshot could catch it either way; hold it on
    for box in pilot.app.screen.query("Input, TextArea"):
        box.cursor_blink = False
    # And a toast goes after a few seconds (so it could be caught either way): clear them
    pilot.app.clear_notifications()
    await pilot.pause(0.05)


def keys(*presses: str):
    async def run_before(pilot) -> None:
        await settle(pilot)
        for key in presses:
            await pilot.press(key)
            await settle(pilot, 0.1)

    return run_before


def typed(text: str) -> list[str]:
    """The key presses that type `text`."""
    return ["space" if ch == " " else ch for ch in text]


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_empty(snap_compare, size):
    assert snap_compare(ViewerApp([]), terminal_size=size, run_before=keys())


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_grid(snap_compare, orders, size):
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys())


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_inspector(snap_compare, orders, size):
    """The column inspector on a numeric column (amount)."""
    app = ViewerApp([orders])
    assert snap_compare(app, terminal_size=size, run_before=keys("right", "right", "right", "i"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_steps_panel(snap_compare, orders, size):
    """The steps panel after a filter step, with the view sorted by amount."""
    app = ViewerApp([orders])
    run_before = keys("right", "right", "f", "right", "S", "t")
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_overview(snap_compare, orders, size):
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys("o"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_composer(snap_compare, orders, size):
    """The new-step composer."""
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys("n"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_find(snap_compare, orders, size):
    """The find bar, with matches (its options go on a line of their own when narrow)."""
    app = ViewerApp([orders])
    run_before = keys("right", "slash", *typed("Cust"))
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_command_line(snap_compare, orders, size):
    """The command line, partway through a column: its rest dimmed, and the sort's form
    and the columns that fit below."""
    app = ViewerApp([orders])
    run_before = keys("colon", *typed("filter quantity > 3 | sort o"))
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_prompt(snap_compare, orders, size):
    """A one-line prompt (renaming a column)."""
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys("right", "R"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_cast_form(snap_compare, prices, size):
    """The change-type form after a failed preview: its tallest state, with the error."""
    app = ViewerApp([prices])
    run_before = keys("right", "C", "down", "enter")
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_fill_form(snap_compare, orders, size):
    """The fill-nulls form, on region."""
    app = ViewerApp([orders])
    assert snap_compare(app, terminal_size=size, run_before=keys("right", "right", "F"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_dedupe_form(snap_compare, orders, size):
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys("D"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_paste_dialog(snap_compare, orders, size):
    """Pasting a table: where it can go, with a note on each place."""

    async def run_before(pilot) -> None:
        await settle(pilot)
        pilot.app.post_message(events.Paste("order_id\tcustomer\n901\tNew one\n902\tNew two\n"))
        await settle(pilot)

    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_preview(snap_compare, orders, size):
    """A step's preview (filling region down), with its keys in the top bar."""
    app = ViewerApp([orders])
    run_before = keys("right", "right", "F", "tab", "enter")
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_time_travel(snap_compare, orders, size):
    """The sheet as of an earlier step, from the steps panel."""
    app = ViewerApp([orders])
    run_before = keys("right", "right", "f", "D", "enter", "a", "t", "up", "enter")
    assert snap_compare(app, terminal_size=size, run_before=run_before)


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_quit_confirm(snap_compare, orders, size):
    """Quitting with a step not saved."""
    assert snap_compare(ViewerApp([orders]), terminal_size=size, run_before=keys("x", "q"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_file_browser(snap_compare, tmp_path, monkeypatch, size):
    """The file browser, with a file picked (from a folder with a fixed name)."""
    folder = tmp_path / "data"
    folder.mkdir()
    pl.DataFrame({"a": [1]}).write_csv(folder / "orders.csv")
    pl.DataFrame({"a": [1]}).write_parquet(folder / "prices.parquet")
    monkeypatch.chdir(folder)
    app = ViewerApp([])
    assert snap_compare(app, terminal_size=size, run_before=keys("ctrl+o", "down", "enter"))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_sheet_tabs(snap_compare, orders, prices, size):
    """Two sheets open, with their tabs."""
    assert snap_compare(ViewerApp([orders, prices]), terminal_size=size, run_before=keys())


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_palette(snap_compare, orders, size):
    """The command palette, searching for sort."""
    app = ViewerApp([orders])
    assert snap_compare(app, terminal_size=size, run_before=keys("ctrl+p", *typed("sort")))


@pytest.mark.parametrize("size", SIZES, ids=SIZE_IDS)
def test_keys_list(snap_compare, orders, size):
    """The list of keys (?), in columns: scrolling, where it doesn't fit."""
    app = ViewerApp([orders])
    assert snap_compare(app, terminal_size=size, run_before=keys("question_mark"))
