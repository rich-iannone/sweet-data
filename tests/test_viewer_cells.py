"""Pilot tests for working with cells in the viewer: find and replace, editing a block of
cells, copying, and pasting values and tables."""

import datetime as dt

import polars as pl
import pytest
from rich.console import Console
from textual import events
from textual.widgets import Checkbox, Input, OptionList

from sweet.core.clipboard import parse_table
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.panels import ConfirmScreen, PromptScreen
from sweet.ui.viewer.paste import PasteScreen, default_place, matched_columns, place_notes

from .test_viewer import N, SIZE, answer_prompt, settle, trips  # noqa: F401


@pytest.fixture
def people(tmp_path):
    df = pl.DataFrame(
        {
            "name": ["Ada", "Alan", "Grace", "Edsger", "Barbara", "alan"],
            "city": ["London", "London", "New York", None, "Boston", "Paris"],
            "age": [36, 41, 85, 72, 50, None],
            "joined": [dt.date(2026, 1, d) for d in range(1, 7)],
        }
    )
    path = tmp_path / "people.parquet"
    df.write_parquet(path)
    return path


def steps(app) -> list[str]:
    return app.screen_state()["steps"]


def count(app) -> str:
    return str(app.find_bar.query_one("#find-count").render())


def place(places: OptionList, option: str) -> str:
    """A paste place's prompt (its title and note) as text."""
    console = Console(width=200)
    with console.capture() as capture:
        console.print(places.get_option(option).prompt)
    return capture.get()


async def type_text(pilot, text: str):
    for character in text:
        await pilot.press(character)
    await settle(pilot, 0.1)


async def select(pilot, start, end):
    """Select from `start` to `end` (row, column name)."""
    grid = pilot.app.grid
    grid.move_cursor(row=start[0], column=start[1])
    grid.move_cursor(row=end[0], column=end[1], extend=True)
    await settle(pilot, 0.05)


# -----------------------------------------------------------------------------
# Find and replace
# -----------------------------------------------------------------------------


async def test_find_goes_from_match_to_match(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        assert not app.find_bar.has_class("hidden")
        await type_text(pilot, "lon")  # Letters are typed, not commands (o, n)
        await settle(pilot)
        assert app.screen_state()["mode"] == "live" and len(app.screen_stack) == 1
        assert (app.grid.cursor_row, app.grid.current_column) == (0, "city")
        assert count(app) == "1 of 2"
        assert app.grid._matches(0) == {"city"} and app.grid._matches(2) == set()
        await pilot.press("enter")
        await settle(pilot)
        assert (app.grid.cursor_row, count(app)) == (1, "2 of 2")
        await pilot.press("down")  # Wraps to the top
        await settle(pilot)
        assert (app.grid.cursor_row, count(app)) == (0, "1 of 2")
        await pilot.press("up")
        await settle(pilot)
        assert app.grid.cursor_row == 1
        state = app.screen_state()["find"]
        assert state["query"] == "lon" and state["matches"] == 2
        # Off a match, the count is of them all
        app.grid.move_cursor(row=3, column="age")
        await settle(pilot, 0.05)
        assert count(app) == "2 matches"
        await pilot.press("escape")
        await settle(pilot)
        assert app.find_bar.has_class("hidden") and "find" not in app.screen_state()
        assert app.focused is app.grid and app.grid._matches(0) == set()


async def test_find_in_the_selected_columns_with_options(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (0, "name"), (1, "name"))
        await pilot.press("slash")
        query = app.find_bar.query_one("#find-query", Input)
        assert query.placeholder == "text to find in name"
        await type_text(pilot, "al")
        assert count(app) == "2 matches" or count(app).endswith("of 2")  # Alan, alan
        assert app.grid.cursor_row == 1
        app.find_bar.query_one("#find-case", Checkbox).value = True
        await settle(pilot)
        assert (app.grid.cursor_row, count(app)) == (5, "1 of 1")  # alan only
        # Whole cell and regex take turns
        app.find_bar.query_one("#find-case", Checkbox).value = False
        app.find_bar.query_one("#find-cell", Checkbox).value = True
        await settle(pilot)
        assert app.find_bar.match == "cell" and count(app) == "no matches"
        query.value = "ALAN"
        await settle(pilot)
        assert count(app).endswith("of 2")
        app.find_bar.query_one("#find-regex", Checkbox).value = True
        await settle(pilot)
        assert app.find_bar.match == "regex"
        assert not app.find_bar.query_one("#find-cell", Checkbox).value
        query.value = "(a"
        await settle(pilot)
        note = app.find_bar.query_one("#find-note")
        assert note.has_class("-error") and "unclosed group" in str(note.render())
        query.value = "^a"
        await settle(pilot)
        assert not note.has_class("-error") and count(app).endswith("of 3")  # Ada, Alan, alan


async def test_find_nothing(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        await type_text(pilot, "zzz")
        assert count(app) == "no matches"
        assert app.find_bar.query_one("#find-count").has_class("-none")
        assert (app.grid.cursor_row, app.grid.cursor_column) == (0, 0)


async def test_find_wraps_through_a_lazy_sheet(trips):  # noqa: F811
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        await type_text(pilot, "CMT")  # Every third trip
        await settle(pilot)
        total = (N + 2) // 3
        assert (app.grid.cursor_row, app.grid.current_column) == (0, "vendor")
        assert count(app) == f"1 of {total:,}"
        await pilot.press("up")  # Back past the top, to the last one
        await settle(pilot)
        assert app.grid.cursor_row == N - 2 and count(app) == f"{total:,} of {total:,}"


async def test_replace_previews_then_applies(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        await type_text(pilot, "London")
        replace = app.find_bar.query_one("#find-replace", Input)
        replace.focus()
        replace.value = "Londres"
        await pilot.press("enter")
        await settle(pilot)
        assert app.find_bar.has_class("hidden")
        assert app.screen_state()["mode"] == "preview"
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["city"].to_list()[:2] == ["Londres", "Londres"]
        assert steps(app)[-1] == "replace 'London' with 'Londres' in name, city ignoring case"
        # Whole cells, as each column's type: 41 → null in age (a blank is null)
        await pilot.press("slash")
        app.find_bar.query_one("#find-query", Input).value = "41"
        app.find_bar.query_one("#find-cell", Checkbox).value = True
        await settle(pilot)
        replace.focus()
        await settle(pilot, 0.1)
        assert "blank for null" in str(app.find_bar.query_one("#find-note").render())
        replace.value = ""
        await pilot.press("enter")
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        await pilot.press("a")
        await settle(pilot)
        assert steps(app)[-1] == "replace cells '41' with null in name, city, age ignoring case"
        assert app.workspace.df["age"].to_list()[:3] == [36, None, 85]


async def test_a_blank_text_replacement_removes_what_matched(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        await type_text(pilot, "New ")
        replace = app.find_bar.query_one("#find-replace", Input)
        replace.focus()
        await settle(pilot, 0.1)
        assert "for null" not in str(app.find_bar.query_one("#find-note").render())
        replace.value = ""
        await pilot.press("enter")
        await settle(pilot)
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.df["city"][2] == "York"


async def test_a_blank_cell_is_null_in_a_text_column(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="city")
        await pilot.press("enter")
        await settle(pilot)
        assert "blank for null" in app.screen._prompt
        await answer_prompt(pilot, "")
        assert app.workspace.df["city"][0] is None
        # (And ∅, as a null is shown, is one too; so is a blank set across columns)
        app.grid.move_cursor(row=1, column="city")
        await pilot.press("enter")
        await answer_prompt(pilot, "∅")
        assert app.workspace.df["city"][1] is None
        await select(pilot, (2, "name"), (2, "age"))
        await pilot.press("enter")
        await answer_prompt(pilot, " ")
        assert app.workspace.df.row(2)[:3] == (None, None, None)


async def test_replace_needs_a_text_column(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (0, "age"), (2, "age"))
        await pilot.press("slash")
        await type_text(pilot, "4")
        replace = app.find_bar.query_one("#find-replace", Input)
        replace.focus()
        replace.value = "5"
        await pilot.press("enter")
        await settle(pilot)
        note = app.find_bar.query_one("#find-note")
        assert note.has_class("-error") and "text columns" in str(note.render())
        assert app.screen_state()["mode"] == "live"


async def test_find_closes_with_another_sheet(people, trips):  # noqa: F811
    app = ViewerApp([str(people), str(trips)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("slash")
        await type_text(pilot, "a")
        app.grid.focus()
        await pilot.press("right_square_bracket")
        await settle(pilot)
        assert app.find_bar.has_class("hidden") and app.grid._find is None


# -----------------------------------------------------------------------------
# Editing, clearing, and copying a block of cells
# -----------------------------------------------------------------------------


async def test_set_and_clear_selected_cells(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (0, "age"), (2, "age"))
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(app.screen, PromptScreen)
        assert "Set 3 cells (3 rows × 1 column)" in app.screen._prompt
        await answer_prompt(pilot, "40")
        assert app.workspace.df["age"].to_list()[:4] == [40, 40, 40, 72]
        assert steps(app)[-1] == "Set 3 cells in age to '40'"
        await select(pilot, (1, "name"), (2, "city"))
        await pilot.press("e")
        await answer_prompt(pilot, "x")
        df = app.workspace.df
        assert df.row(1)[:2] == ("x", "x") and df.row(2)[:2] == ("x", "x")
        await select(pilot, (3, "age"), (4, "joined"))
        await pilot.press("delete")
        await settle(pilot)
        df = app.workspace.df
        assert df["age"][3] is None and df["joined"][4] is None
        assert steps(app)[-1] == "Clear 4 cells in age, joined"
        app.grid.move_cursor(row=0, column="name")
        await pilot.press("backspace")
        await settle(pilot)
        assert app.workspace.df["name"][0] is None
        await pilot.press("u", "u")
        await settle(pilot)
        assert app.workspace.df["age"][3] == 72 and app.workspace.df["name"][0] == "Ada"


async def test_a_value_that_doesnt_fit_offers_a_new_type(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (0, "age"), (1, "age"))
        await pilot.press("enter")
        await answer_prompt(pilot, "unknown")
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        await settle(pilot)
        df = app.workspace.df
        assert df["age"].dtype == pl.String and df["age"].to_list()[:3] == [
            "unknown",
            "unknown",
            "85",
        ]
        # Across columns, it's an error
        await select(pilot, (0, "city"), (0, "joined"))
        await pilot.press("enter")
        await answer_prompt(pilot, "soon")
        assert app.workspace.df["city"][0] == "London"


async def test_copy_cells_as_tab_separated_text(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (2, "name"), (3, "joined"))
        await pilot.press("y")
        await settle(pilot)
        assert app.clipboard == "Grace\tNew York\t85\t2026-01-03\nEdsger\t\t72\t2026-01-04"
        app.grid.move_cursor(row=0, column="age")
        await pilot.press("y")
        assert app.clipboard == "36"


# -----------------------------------------------------------------------------
# Pasting
# -----------------------------------------------------------------------------


async def test_paste_a_value_into_the_selected_cells(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await select(pilot, (0, "city"), (2, "city"))
        app.post_message(events.Paste("Rome\n"))  # Cmd+V, in a terminal
        await settle(pilot)
        assert app.workspace.df["city"].to_list()[:4] == ["Rome", "Rome", "Rome", None]
        # Ctrl+V pastes what was copied last
        app.grid.move_cursor(row=0, column="age")
        await pilot.press("y")
        app.grid.move_cursor(row=4, column="age")
        await pilot.press("ctrl+v")
        await settle(pilot)
        assert app.workspace.df["age"][4] == 36


async def test_paste_a_table_into_the_cells(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=4, column="city")
        app.paste("Oslo\t1,234\nLima\t−7\nKyiv\t")
        await settle(pilot)
        screen = app.screen
        assert isinstance(screen, PasteScreen)
        places = screen.query_one("#paste-place", OptionList)
        assert places.highlighted == 0  # No names: the cells at the cursor
        assert "rows 5–7, city to age" in place(places, "cells")
        await pilot.press("enter")
        await settle(pilot)
        df = app.workspace.df
        assert df.height == 7  # The third row is new
        assert df["city"].to_list()[4:] == ["Oslo", "Lima", "Kyiv"]
        assert df["age"].to_list()[4:] == [1234, -7, None]
        assert steps(app)[-1] == "Paste 6 cells (3 rows × 2 columns) at row 5"
        r0, r1, c0, c1 = app.grid.selection  # What was pasted is selected
        assert (r0, r1, c0, c1) == (4, 6, 1, 2)
        await pilot.press("u")
        await settle(pilot)
        assert app.workspace.df.height == 6


async def test_paste_rows_by_column_name(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.paste("Age\tName\n29\tLin\n33\tMo")
        await settle(pilot)
        places = app.screen.query_one("#paste-place", OptionList)
        assert places.highlighted == 1  # Names that match: new rows
        assert "2 rows, 2 of 2 columns by name" in place(places, "rows")
        await pilot.press("enter")
        await settle(pilot)
        df = app.workspace.df
        assert df.height == 8 and df.row(7) == ("Mo", None, 33, None)
        assert app.grid.selection == (6, 7, 0, 2)


async def test_paste_a_web_table_as_a_new_sheet(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        text = (
            "Tallest buildings\n"
            "Rank\tBuilding\tHeight (m)\tOpened\n"
            "1\tBurj Khalifa[a]\t828\t2010\n"
            "2\tMerdeka 118\t678.9\t2023\n"
        )
        await select(pilot, (0, "name"), (2, "city"))  # Not carried to the new sheet
        app.paste(text)
        await settle(pilot)
        screen = app.screen
        assert "2 rows × 4 columns, from a web page" in str(
            screen.query_one("#paste-about").render()
        )
        places = screen.query_one("#paste-place", OptionList)
        assert places.highlighted == 2  # No names match the sheet's
        await pilot.press("enter")
        await settle(pilot)
        assert app.sheet == "pasted" and app.grid.anchor is None
        df = app.workspace.df
        assert df.columns == ["Rank", "Building", "Height (m)", "Opened"]
        assert df["Building"][0] == "Burj Khalifa" and df["Height (m)"].dtype == pl.Float64
        # The first row as values instead
        app.grid.focus()
        app.paste(text)
        await settle(pilot)
        box = app.screen.query_one("#paste-header", Checkbox)
        x = box._button.spans[1].style  # (Its X: green when ticked, unseen when not)
        assert x.foreground != x.background
        box.value = False
        await settle(pilot)
        x = box._button.spans[1].style
        assert x.foreground == x.background
        app.screen.query_one("#paste-place", OptionList).highlighted = 2
        await pilot.press("enter")
        await settle(pilot)
        assert app.sheet == "pasted_2"
        assert app.workspace.df.columns == [f"column_{i}" for i in range(1, 5)]


async def test_a_table_that_doesnt_fit(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="joined")
        app.paste("a\tb\n1\t2")
        await settle(pilot)
        places = app.screen.query_one("#paste-place", OptionList)
        assert places.get_option("cells").disabled
        assert "2 columns, but only 1 from joined on" in place(places, "cells")
        # A value that doesn't fit its column shows in the dialog
        await pilot.press("escape")
        app.grid.move_cursor(row=0, column="city")
        app.paste("x\tnot a number\ny\t3")
        await settle(pilot)
        app.screen.query_one("#paste-header", Checkbox).value = False
        app.screen.query_one("#paste-place", OptionList).highlighted = 0
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(app.screen, PasteScreen)
        error = app.screen.query_one("#form-error")
        assert error.display and "isn't a valid Int64" in str(error.render())
        assert app.workspace.df["city"][0] == "London"


async def test_paste_a_table_with_no_sheet_open():
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.post_message(events.Paste("x,y\n1,2\n3,4\n"))
        await settle(pilot)
        places = app.screen.query_one("#paste-place", OptionList)
        assert places.get_option("cells").disabled and places.get_option("rows").disabled
        assert "no sheet is open" in place(places, "cells")
        await pilot.press("enter")
        await settle(pilot)
        assert app.sheet == "pasted" and app.workspace.df.shape == (2, 2)


async def test_pastes_into_dialogs_stay_there(people):
    app = ViewerApp([str(people)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("e")
        await settle(pilot)
        app.screen.query_one(Input).post_message(events.Paste("Bea"))
        await settle(pilot)
        assert app.screen.query_one(Input).value.endswith("Bea")
        assert app.workspace.df["name"][0] == "Ada"


def test_matched_columns():
    assert matched_columns([" AGE", "name", "Name", "x"], ["name", "age"]) == {
        0: "age",
        1: "name",
    }


def test_place_notes_say_where_a_table_goes():
    """What the paste dialogs (the viewer's and the HTML view's) say of each place."""
    table = parse_table("name\tage\nAda\t36\nAlan\t41\n")
    notes = place_notes(table, True, ["id", "name", "age"], (4, 1))
    assert notes == {
        "cells": ("rows 5–6, name to age", False),
        "rows": ("2 rows, 2 of 2 columns by name", False),
        "sheet": ("2 rows × 2 columns, each column with its own type", False),
    }
    assert default_place(table, True, ["id", "name", "age"]) == "rows"
    assert default_place(table, False, ["id", "name", "age"]) == "cells"
    assert default_place(table, True, None) == "sheet"
    notes = place_notes(table, False, ["x"], max_rows=1)
    assert notes["cells"] == notes["rows"] == ("more than 1 row", True)
    notes = place_notes(table, False, None, why_not="no sheet is open")
    assert notes["rows"] == ("no sheet is open", True) and not notes["sheet"][1]
