"""Pilot tests for editing rows and columns in the viewer (sweet.ui.viewer)."""

import datetime as dt

import polars as pl
import pytest

from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.data_view import DataView
from sweet.ui.viewer.forms import (
    CastForm,
    DedupeForm,
    FillForm,
    read_as,
    suggest_cast,
    suggest_numbers,
    suggest_type,
)
from sweet.ui.viewer.panels import ConfirmScreen, PromptScreen

from .test_viewer import N, SIZE, answer_prompt, settle, trips  # noqa: F401


@pytest.fixture
def messy(tmp_path):
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "amount": ["10", "20", None, "40", "abc", "60"],
            "day": ["2026-01-01", None, "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"],
            "city": ["A", None, None, "B", None, "C"],
            "score": [1.0, None, 3.0, None, None, 6.0],
            "when": [dt.date(2026, 1, d) for d in range(1, 7)],
        }
    )
    path = tmp_path / "messy.parquet"
    df.write_parquet(path)
    return path


def steps(app) -> list[str]:
    return app.screen_state()["steps"]


async def test_insert_and_delete_rows(trips):  # noqa: F811
    app = ViewerApp([str(trips)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=2, column="fare")
        await pilot.press("plus")  # Below the cursor
        await settle(pilot)
        df = app.workspace.df
        assert df.height == N + 1 and df["trip_id"][3] is None
        assert app.grid.cursor_row == 3
        await pilot.press("O")  # Above the cursor (the new row)
        await settle(pilot)
        assert app.workspace.df.height == N + 2 and app.grid.cursor_row == 3
        assert steps(app) == ["Insert row at index 3", "Insert row at index 3"]
        await pilot.press("x", "x")
        await settle(pilot)
        assert app.workspace.df.height == N
        assert app.workspace.df["trip_id"][3] == 3
        # The selected rows
        await pilot.press("shift+down", "shift+down", "x")
        await settle(pilot)
        df = app.workspace.df
        assert df.height == N - 3 and df["trip_id"][3] == 6
        assert steps(app)[-1] == "Delete 3 rows at index 3, 4, 5"
        await pilot.press("u")
        await settle(pilot)
        assert app.workspace.df.height == N


async def test_insert_row_in_a_sorted_view(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="trip_id")
        await pilot.press("S")  # Descending: the first row is the last trip
        await settle(pilot)
        await pilot.press("plus")
        await settle(pilot)
        assert app.workspace.df["trip_id"][N] is None  # After the last trip
        # Its empty values sort last, so the cursor is at the bottom of the view
        assert app.grid.cursor_row == N
        assert app.view.sort == [("trip_id", True)]


async def test_add_columns(trips):  # noqa: F811
    app = ViewerApp([str(trips)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="trip_id")
        await pilot.press("equals_sign")
        await answer_prompt(pilot, "fare2 = fare * 2")
        assert app.grid.columns == ["trip_id", "fare2", "vendor", "fare"]
        assert app.grid.current_column == "fare2"
        assert app.workspace.df["fare2"][1] == app.workspace.df["fare"][1] * 2
        # Just a name: an empty column, which takes the type of its first value
        await pilot.press("equals_sign")
        await answer_prompt(pilot, "note")
        assert app.grid.columns[2] == "note" and app.grid.current_column == "note"
        assert steps(app)[-1] == "Add column: note"
        await pilot.press("enter")
        await answer_prompt(pilot, "5")
        assert app.workspace.df["note"].dtype == pl.Int64
        assert app.workspace.df["note"][0] == 5
        # A formula for a column that exists is previewed
        await pilot.press("equals_sign")
        await answer_prompt(pilot, "fare = fare + 1")
        assert app.screen_state()["mode"] == "preview"
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["fare"][0] == 1.0


async def test_rename_column(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="fare")
        await pilot.press("R")
        await settle(pilot)
        assert app.screen.query_one("Input").value == "fare"
        await answer_prompt(pilot, "price")
        assert app.grid.columns == ["trip_id", "vendor", "price"]
        # Double-clicking a header renames it too
        app.grid.post_message(DataView.HeaderActivated(app.grid, "vendor"))
        await settle(pilot)
        assert isinstance(app.screen, PromptScreen)
        await answer_prompt(pilot, "price")  # Taken
        assert app.grid.columns == ["trip_id", "vendor", "price"]


async def test_cast_with_preview(messy):
    app = ViewerApp([str(messy)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="day")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        assert isinstance(form, CastForm)
        # The column's text looks like dates, so Date is offered first
        assert form.query_one("#cast-types").highlighted_option.id == "Date"
        await pilot.press("enter")
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        assert app.view.diff.type_changes == {"day": ("String", "Date")}
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["day"][0] == dt.date(2026, 1, 1)
        assert steps(app) == ["cast day: Date"]


async def test_strict_cast_errors_in_the_form(messy):
    app = ViewerApp([str(messy)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="amount")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        types = form.query_one("#cast-types")
        types.highlighted = [o.id for o in types.options].index("Int64")
        await pilot.press("enter")
        await settle(pilot)
        assert app.screen is form  # "abc" isn't a number
        error = form.query_one("#form-error")
        assert error.display and "'abc' in amount doesn't fit Int64" in str(error.render())
        assert "Numbers in text" not in str(error.render())  # (No number in "abc" to read)
        assert "Untick “Strict” to make the values that don't fit null" in str(error.render())
        form.query_one("#cast-strict").value = False
        await settle(pilot)
        assert not error.display  # The error may not apply now
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.view.diff is not None
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["amount"].to_list() == [10, 20, None, 40, None, 60]


async def test_fill_with_a_value_and_down_in_view_order(messy):
    app = ViewerApp([str(messy)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="city")
        await pilot.press("F")
        await settle(pilot)
        form = app.screen
        assert isinstance(form, FillForm)
        form.query_one("#fill-value").value = "?"
        await pilot.press("enter")
        await settle(pilot)
        assert app.view.diff.rows_changed == 3
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["city"].to_list() == ["A", "?", "?", "B", "?", "C"]
        # Down, as the view is sorted (id descending)
        app.grid.move_cursor(column="id")
        await pilot.press("S")
        await settle(pilot)
        app.grid.move_cursor(column="score")
        await pilot.press("F")
        await settle(pilot)
        await pilot.press("tab")  # To the down/up choices
        await pilot.press("enter")  # Down
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["score"].to_list() == [1.0, 3.0, 3.0, 6.0, 6.0, 6.0]
        assert steps(app)[-1] == "fill score down in order of -id"
        assert app.view.sort == [("id", True)]  # The sort is back after the preview


async def test_fill_value_must_fit(messy):
    app = ViewerApp([str(messy)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="score")
        await pilot.press("F")
        await settle(pilot)
        app.screen.query_one("#fill-value").value = "lots"
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(app.screen, FillForm)
        assert "isn't a valid Float64" in str(app.screen.query_one("#form-error").render())
        await pilot.press("escape")
        await settle(pilot)
        assert steps(app) == []


async def test_dedupe_on_the_selected_column(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="vendor")
        await pilot.press("D")
        await settle(pilot)
        assert isinstance(app.screen, DedupeForm)
        await pilot.press("down", "enter")  # Just vendor
        await settle(pilot)
        assert app.view.diff.rows_removed == N - 3
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["vendor"].to_list() == ["CMT", "VTS", None]
        assert steps(app) == ["dedupe on vendor"]


async def test_move_columns_coalesces(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="trip_id")
        await pilot.press("greater_than_sign", "greater_than_sign")
        await settle(pilot)
        assert app.grid.columns == ["vendor", "fare", "trip_id"]
        assert app.grid.current_column == "trip_id"
        assert steps(app) == ["move trip_id after fare"]  # One step for both presses
        await pilot.press("greater_than_sign")  # Already last
        await pilot.press("less_than_sign")
        await settle(pilot)
        assert steps(app) == ["move trip_id before fare"]
        await pilot.press("less_than_sign")  # Back where it started: no step
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "vendor", "fare"]
        assert steps(app) == []
        # One undo takes back a run of moves
        await pilot.press("greater_than_sign", "greater_than_sign", "u")
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "vendor", "fare"]
        assert steps(app) == []


async def test_move_selected_columns(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="trip_id")
        await pilot.press("shift+right", "greater_than_sign")
        await settle(pilot)
        assert app.grid.columns == ["fare", "trip_id", "vendor"]
        assert app.grid.selection[2:] == (1, 2)  # The selection moved with them
        await app.run_action("move_column_to('first')")
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "vendor", "fare"]
        assert steps(app) == ["move trip_id, vendor after fare", "move trip_id, vendor to first"]
        await pilot.press("d")  # Drop works on the selection too
        await settle(pilot)
        assert app.grid.columns == ["fare"]


async def test_editing_a_cell_can_change_the_column_type(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="fare")
        await pilot.press("enter")
        await answer_prompt(pilot, "n/a")
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("enter")  # Change type
        await settle(pilot)
        df = app.workspace.df
        assert df["fare"].dtype == pl.String and df["fare"][0] == "n/a"
        assert steps(app) == ["cast fare: String", "Edit cell: fare[0] = 'n/a'"]
        app.grid.move_cursor(row=0, column="trip_id")
        await pilot.press("enter")
        await answer_prompt(pilot, "2.5")  # Not a whole number: offer Float64
        await pilot.press("enter")
        await settle(pilot)
        assert app.workspace.df["trip_id"].dtype == pl.Float64
        assert app.workspace.df["trip_id"][0] == 2.5


async def test_edit_date_cells(messy):
    app = ViewerApp([str(messy)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=1, column="when")
        await pilot.press("enter")
        await answer_prompt(pilot, "2027-03-04")
        assert app.workspace.df["when"][1] == dt.date(2027, 3, 4)


def test_suggest_type():
    assert suggest_type(pl.Series(["1", None, "2"])) == "Int64"
    assert suggest_type(pl.Series(["1.5", "2"])) == "Float64"
    assert suggest_type(pl.Series(["yes", "No"])) == "Boolean"
    assert suggest_type(pl.Series(["2026-01-01"])) == "Date"
    assert suggest_type(pl.Series(["2026-01-01 10:00"])) == "Datetime"
    assert suggest_type(pl.Series(["x", "1"])) is None
    assert suggest_type(pl.Series([1, 2])) is None


def test_suggest_numbers():
    assert suggest_numbers(pl.Series(["$1,234.50", None, "$3"])) == "Float64"
    assert suggest_numbers(pl.Series(["$1,234", "12%", "(7)"])) == "Int64"
    assert suggest_numbers(pl.Series(["12 kg", "€5"])) == "Int64"
    assert suggest_numbers(pl.Series(["about 20 dollars"])) is None  # Too much else
    assert suggest_numbers(pl.Series(["abc", "$1"])) is None
    assert suggest_numbers(pl.Series([None], dtype=pl.String)) is None
    assert suggest_numbers(pl.Series([1, 2])) is None


def test_suggest_cast():
    """For several columns, the guess for one, if they agree."""
    money, count = pl.Series(["$1,234.50", "$3"]), pl.Series(["1", "2"])
    assert suggest_cast([money]) == ("Float64", True)
    assert suggest_cast([money, pl.Series(["$5", None])]) == ("Float64", True)
    assert suggest_cast([count, pl.Series(["1.5"])]) == ("Float64", False)
    assert suggest_cast([count, pl.Series(["$7"])]) == ("Int64", True)
    assert suggest_cast([pl.Series(["2026-01-01"])] * 2) == ("Date", False)
    assert suggest_cast([count, pl.Series(["2026-01-01"])]) == (None, False)
    assert suggest_cast([money, pl.Series(["x"])]) == (None, False)


async def test_casting_several_columns_reads_numbers_in_text(tmp_path):
    """Two columns of money started at Float64 with "Numbers in text" unticked."""
    path = tmp_path / "invoice.csv"
    pl.DataFrame({"amount": ["$1,234.50", "$12"], "discount": ["$5", None]}).write_csv(path)
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="amount")
        await pilot.press("shift+right", "C")
        await settle(pilot)
        form = app.screen
        assert "their values look like numbers in text (Float64)" in str(
            form.query_one(".hint").render()
        )
        assert form.query_one("#cast-numbers").value
        await pilot.press("ctrl+s")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df.rows() == [(1234.5, 5.0), (12.0, None)]


async def test_cast_reads_numbers_in_text(tmp_path):
    path = tmp_path / "prices.csv"
    pl.DataFrame(
        {
            "price": ["$1,234.50", "$12", None, "$7.25"],
            "note": ["$10", "about 20 dollars", None, "3"],
        }
    ).write_csv(path)
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="price")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        # Money looks like numbers in text: Float64, with "Numbers in text" ticked
        assert "numbers in text (Float64)" in str(form.query_one(".hint").render())
        assert form.query_one("#cast-types").highlighted_option.id == "Float64"
        numbers = form.query_one("#cast-numbers")
        assert numbers.display and numbers.value
        types = form.query_one("#cast-types")
        types.highlighted = [o.id for o in types.options].index("Date")
        await settle(pilot)
        assert not numbers.display  # Only for numbers
        types.highlighted = [o.id for o in types.options].index("Float64")
        await settle(pilot)
        await pilot.press("ctrl+s")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["price"].to_list() == [1234.5, 12.0, None, 7.25]
        assert steps(app) == ["cast price: Float64 numbers in text"]

        # Not offered ticked, a failed cast suggests it if a misfit has a number in it
        app.grid.move_cursor(column="note")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        numbers = form.query_one("#cast-numbers")
        assert numbers.display and not numbers.value
        await pilot.press("ctrl+s")
        await settle(pilot)
        error = str(form.query_one("#form-error").render())
        assert "'$10' in note doesn't fit Float64" in error and "Numbers in text" in error
        numbers.value = True
        await pilot.press("ctrl+s")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["note"].to_list() == [10.0, 20.0, None, 3.0]


def test_read_as_says_how_each_format_reads_a_value():
    """The first value the formats read apart, as each reads it."""
    dates = [pl.Series(["01/13/2024", "01/02/2024", None])]
    assert read_as(dates, "Date") == [("%m/%d/%Y", "01/13/2024 is 13 Jan 2024")]
    dates = [pl.Series(["12/12/2024", "01/02/2024"])]
    assert read_as(dates, "Date") == [
        ("%m/%d/%Y", "01/02/2024 is 2 Jan 2024"), ("%d/%m/%Y", "01/02/2024 is 1 Feb 2024")
    ]  # fmt: skip
    assert read_as([pl.Series(["9:05 PM"])], "Time") == [("%I:%M %p", "9:05 PM is 21:05")]
    assert read_as([pl.Series(["2024-01-02"])], "Date") == []  # (As a cast reads it)


async def test_change_type_asks_which_way_dates_read(tmp_path):
    """Dates that read month first and day first are a Date for each way, and the hint asks
    which; dates that read one way only are a Date in that format."""
    path = tmp_path / "opened.csv"
    pl.DataFrame(
        {
            "opened": ["01/02/2024", "03/04/2024", "12/05/2024"],
            "us": ["01/02/2024", "01/13/2024", None],
        }
    ).write_csv(path)
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="opened")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        hint = str(form.query_one(".hint").render())
        assert "its values look like Date, read two ways: pick one" in hint
        types = form.query_one("#cast-types")
        ids = [o.id for o in types.options]
        assert ids[ids.index("Date") :][:2] == ["Date", "Date %d/%m/%Y"]
        assert "01/02/2024 is 2 Jan 2024" in str(types.get_option("Date").prompt)
        assert "01/02/2024 is 1 Feb 2024" in str(types.get_option("Date %d/%m/%Y").prompt)
        assert types.highlighted_option.id == "Date"
        types.highlighted = ids.index("Date %d/%m/%Y")
        await pilot.press("enter")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["opened"].to_list() == [
            dt.date(2024, 2, 1), dt.date(2024, 4, 3), dt.date(2024, 5, 12)
        ]  # fmt: skip
        assert steps(app) == ["cast opened: Date as '%d/%m/%Y'"]

        app.grid.move_cursor(column="us")
        await pilot.press("C")
        await settle(pilot)
        form = app.screen
        assert "read two ways" not in str(form.query_one(".hint").render())
        types = form.query_one("#cast-types")
        assert "Date %d/%m/%Y" not in [o.id for o in types.options]
        assert types.highlighted_option.id == "Date"
        await pilot.press("enter")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["us"].to_list() == [dt.date(2024, 1, 2), dt.date(2024, 1, 13), None]
        assert steps(app)[-1] == "cast us: Date as '%m/%d/%Y'"


async def test_a_failed_cast_says_what_fits_and_not_to_untick_strict_for_nothing(tmp_path):
    """Money as whole numbers: no value fits, so unticking Strict would make each null, but
    they fit Float64."""
    path = tmp_path / "amounts.csv"
    pl.DataFrame(
        {"amount": ["$1,234.50", "$59.00", "$12.25"], "mixed": ["10", "abc", "40"]}
    ).write_csv(path)
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        for column, hint, strict in [("amount", "They fit Float64", False), ("mixed", None, True)]:
            app.grid.move_cursor(column=column)
            await pilot.press("C")
            await settle(pilot)
            form = app.screen
            types = form.query_one("#cast-types")
            types.highlighted = [o.id for o in types.options].index("Int64")
            await pilot.press("ctrl+s")
            await settle(pilot)
            error = str(form.query_one("#form-error").render())
            assert f"in {column} doesn't fit Int64" in error
            assert hint is None or hint in error
            assert ("Untick “Strict”" in error) == strict
            await pilot.press("escape")
            await settle(pilot)
