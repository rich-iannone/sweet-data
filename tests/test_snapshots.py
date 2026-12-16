"""Snapshot tests of the viewer's main screens at four terminal sizes.

These are the baseline for layout work: side panels, borders, and text in tight spaces.
After an intended change to the look, review the new screens and accept them with

    uv run pytest tests/test_snapshots.py --snapshot-update
"""

from datetime import date

import polars as pl
import pytest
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


async def settle(pilot, seconds: float = 0.3):
    """Let background work (row counts, column stats) finish before the screenshot."""
    await pilot.pause(seconds)
    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass
    await pilot.pause(0.05)


def keys(*presses: str):
    async def run_before(pilot) -> None:
        await settle(pilot)
        for key in presses:
            await pilot.press(key)
            await settle(pilot, 0.1)

    return run_before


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
