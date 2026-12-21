"""Pilot tests for frequency and pivot sheets in the viewer (sweet.ui.viewer)."""

import polars as pl
import pytest
from textual.widgets import Input, OptionList

from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.forms import PivotForm

from .test_viewer import SIZE, settle, toasts


@pytest.fixture
def orders(tmp_path):
    path = tmp_path / "orders.csv"
    pl.DataFrame(
        {
            "region": ["West", "East", "West", None, "West", "East"],
            "month": [1, 2, 1, 3, 2, 2],
            "units": [5, 3, 2, 1, 4, 6],
        }
    ).write_csv(path)
    return path


def topbar(app) -> str:
    return str(app.query_one("#topbar").render())


def steps(app, sheet: str) -> list[str]:
    return [s.label for s in app.workspace.steps(sheet)]


@pytest.mark.parametrize("lazy", [False, True])
async def test_a_frequency_sheet_filters_its_sheet(orders, lazy):
    app = ViewerApp([str(orders)], lazy=lazy)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="region")
        await pilot.press("number_sign")
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["orders", "orders_region_count"]
        assert app.sheet == "orders_region_count"
        assert app.grid.columns == ["region", "count", "percent"]
        counts = app.workspace.df.select("region", "count").rows()
        assert counts == [("West", 3), ("East", 2), (None, 1)]
        assert "from orders · f or ! filters orders" in topbar(app)
        assert toasts(app, "the values of region, counted")
        assert steps(app, "orders") == []
        # f on a row: the sheet, filtered to the rows with its value
        await pilot.press("down", "f")
        await settle(pilot)
        assert app.sheet == "orders" and steps(app, "orders") == ["filter region = 'East'"]
        assert app.workspace.df["units"].to_list() == [3, 6]
        assert toasts(app, "filter region = 'East' · u undoes it")
        # ! on the rows selected: all the others (and the filter replaces the last)
        app.show_sheet("orders_region_count")
        await settle(pilot)
        app.grid.move_cursor(row=0)
        await pilot.press("shift+down", "exclamation_mark")
        await settle(pilot)
        assert steps(app, "orders") == ["filter region not in ('West', 'East') or region is null"]
        assert app.workspace.df["units"].to_list() == [1]
        await pilot.press("u")
        await settle(pilot)
        assert steps(app, "orders") == ["filter region = 'East'"]


async def test_counting_the_selected_columns(orders):
    app = ViewerApp([str(orders)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="region")
        await pilot.press("shift+right", "number_sign")
        await settle(pilot)
        assert app.sheet == "orders_region_month_count"
        assert steps(app, app.sheet) == ["count region, month"]
        assert app.grid.columns == ["region", "month", "count", "percent"]
        assert app.workspace.df.row(0)[:3] == ("East", 2, 2)  # (Ties in the values' order)
        await pilot.press("f")
        await settle(pilot)
        assert steps(app, "orders") == ["filter region = 'East' and month = 2"]
        # f on the sheet itself, where the count is off: a filter of it
        app.show_sheet("orders_region_month_count")
        await settle(pilot)
        sheet = app.sheet
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.highlighted = 1  # The count
        await pilot.press("space")
        await settle(pilot)
        assert app.grid.columns == ["region", "month", "units"]
        assert "from orders" not in topbar(app)
        app.grid.focus()
        app.grid.move_cursor(row=0, column="units")
        await pilot.press("f")
        await settle(pilot)
        assert app.sheet == sheet and steps(app, sheet)[-1] == "filter units = 5"


async def test_the_pivot_builder_makes_a_pivot_sheet(orders):
    app = ViewerApp([str(orders)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="month")
        await pilot.press("W")
        await settle(pilot)
        form = app.screen
        assert isinstance(form, PivotForm)
        line = form.query_one("#pivot-line")
        assert str(line.render()) == "pivot by month: count()"
        assert form.query_one("#pivot-agg", OptionList).disabled  # (Rows are counted)
        # The units summed, by region
        form.query_one("#pivot-values", OptionList).highlighted = 3
        form.query_one("#pivot-rows", Input).value = "region"
        await settle(pilot, 0.1)
        assert str(line.render()) == "pivot region by month: sum(units)"
        assert not form.query_one("#pivot-agg", OptionList).disabled
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.sheet == "orders_month_pivot" and steps(app, "orders") == []
        assert app.grid.columns == ["region", "1", "2", "3"]
        assert app.workspace.df.rows() == [("East", 0, 9, 0), ("West", 7, 4, 0), (None, 0, 0, 1)]
        assert "from orders · f or ! filters orders" in topbar(app)
        assert toasts(app, "f or ! on a cell filters orders by its row (and column)")
        # f on a cell: its row's region, and its column's month
        app.grid.move_cursor(row=0, column="2")
        await pilot.press("f")
        await settle(pilot)
        assert app.sheet == "orders"
        assert steps(app, "orders") == ["filter region = 'East' and month = 2"]
        assert app.workspace.df["units"].to_list() == [3, 6]


async def test_a_pivot_that_cant_be_made_says_why(orders):
    app = ViewerApp([str(orders)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="month")
        await pilot.press("W")
        await settle(pilot)
        form = app.screen
        form.query_one("#pivot-rows", Input).value = "region, month"
        await settle(pilot, 0.1)
        error = "'month' is pivoted, so it can't be in 'index' too"
        assert str(form.query_one("#pivot-line").render()) == error
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.screen is form
        assert error in str(form.query_one("#form-error").render())
        await pilot.press("escape")
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["orders"]
