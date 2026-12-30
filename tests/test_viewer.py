"""Pilot tests for the new viewer (sweet.ui.viewer)."""

import asyncio
import datetime as dt

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from textual.widgets import Tabs
from textual.widgets._toast import Toast
from textual.worker import WorkerCancelled

from sweet.core.pipeline import Pipeline
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.commands import COMMANDS
from sweet.ui.viewer.data_view import (
    HEADER_LINES,
    _fit_cut,
    float_decimals,
    format_cell,
    format_value,
    share,
    short_type,
)
from sweet.ui.viewer.footer import Footer
from sweet.ui.viewer.panels import ConfirmScreen, KeyMenu, KeysMenu, OverviewScreen, PromptScreen
from sweet.ui.viewer.panels import hints_delay

SIZE = (120, 32)
N = 5_000


@pytest.fixture
def trips(tmp_path):
    df = pl.DataFrame({"trip_id": pl.int_range(0, N, eager=True)}).with_columns(
        vendor=pl.when(pl.col("trip_id") % 3 == 0)
        .then(pl.lit("CMT"))
        .when(pl.col("trip_id") % 3 == 1)
        .then(pl.lit("VTS"))
        .otherwise(None),
        fare=(pl.col("trip_id") * 7919 % 1000) / 20.0,
    )
    path = tmp_path / "trips.parquet"
    df.write_parquet(path)
    return path


async def settle(pilot, seconds: float = 0.4):
    await pilot.pause(seconds)
    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass  # Superseded background work (e.g. stats for a previous sheet)
    await pilot.pause(0.05)


async def wait_for(pilot, predicate, timeout: float = 5.0):
    """Wait until `predicate()` is true (rows load asynchronously after cursor moves)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    await settle(pilot, 0.05)  # Always let pending messages run first
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await settle(pilot, 0.05)


async def answer_prompt(pilot, text: str):
    assert isinstance(pilot.app.screen, PromptScreen)
    pilot.app.screen.query_one("Input").value = text
    await pilot.press("enter")
    await settle(pilot)


async def test_opens_lazily_with_counts_and_stats(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.view.is_lazy
        state = app.screen_state()
        assert state["total_rows"] == N and state["row_count_known"]
        assert state["columns"] == ["trip_id", "vendor", "fare"]
        assert app.view.cached_stats("fare") is not None
        header = app.grid.render_line(0).text
        assert "trip_id" in header and "fare" in header
        assert "5,000 rows × 3 cols" in str(app.query_one("#topbar").render())


async def test_scrolls_to_the_bottom(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("G")
        await settle(pilot)
        assert app.grid.cursor_row == N - 1
        assert app.grid.current_row()["trip_id"] == N - 1
        last_line = app.grid.render_line(app.grid.size.height - 1).text
        assert f"{N:,}" in last_line
        await pilot.press("g")
        await settle(pilot)
        assert app.grid.current_row()["trip_id"] == 0


async def test_loads_rows_a_page_beyond_the_screen(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=2000)
        await settle(pilot)
        app.grid.move_cursor(row=1030)  # The top row, in chunk 4 (rows 1,024 to 1,279)
        await settle(pilot)
        top, page = int(app.grid.scroll_y), app.grid._viewport.height - HEADER_LINES
        above, below = top - page, top + 3 * page - 1
        assert top == 1030 and above // app.view.chunk_size == 3
        # A page above and two below are loaded before they're on screen
        assert app.view.row(above) is not None and app.view.row(below) is not None


async def test_sort_is_a_view(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="fare")
        await pilot.press("S")
        await settle(pilot)
        assert app.grid.current_row()["fare"] == 49.95
        assert app.view.sort == [("fare", True)]
        assert app.screen_state()["steps"] == []
        await pilot.press("c")
        await settle(pilot)
        assert app.grid.current_row()["trip_id"] == 0


async def test_clearing_a_sort_updates_the_status_bar(tmp_path):
    # (The unsorted rows are cached from before the sort, so no rows load to update it)
    path = tmp_path / "hours.csv"
    pl.DataFrame({"hours": [7.7, 159.8, 3.0]}).write_csv(path)
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("S")
        await settle(pilot)
        assert "hours f64 = 159.8" in str(app.query_one("#status").render())
        await pilot.press("c")
        await settle(pilot)
        assert "hours f64 = 7.7" in str(app.query_one("#status").render())


async def test_filter_and_exclude_value(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="vendor")  # CMT
        await settle(pilot)
        await pilot.press("f")
        await settle(pilot)
        assert app.view.known_row_count == 1667
        assert app.screen_state()["steps"] == ["filter vendor = 'CMT'"]
        assert toasts(app, "filter vendor = 'CMT' · u undoes it")
        await pilot.press("u")
        await settle(pilot)
        assert app.view.known_row_count == N
        await pilot.press("exclamation_mark")
        await settle(pilot)
        assert app.view.known_row_count == N - 1667  # Nulls are kept


async def test_the_footer_shows_undo(trips):
    """In a terminal 100 columns wide (it was cut off below 190)."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=(100, 32)) as pilot:
        await settle(pilot)
        shown = [key.key for key in app.query_one(Footer).children if key.display]
        assert shown[:5] == ["enter", "slash", "s", "f", "u"]


async def test_edit_cell_in_sorted_view(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="trip_id")
        await pilot.press("S")  # trip_id descending: the first row is the last trip
        await settle(pilot)
        app.grid.move_cursor(column="fare")
        await pilot.press("enter")
        await answer_prompt(pilot, "123.5")
        df = app.workspace.df
        assert df["fare"][N - 1] == 123.5
        assert app.grid.current_row()["fare"] == 123.5
        step = app.workspace.pipeline().steps[-1]
        assert step.params["row"] == N - 1


async def test_edit_to_null_and_bad_value(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="fare")
        await pilot.press("enter")
        await answer_prompt(pilot, "")
        assert app.workspace.df["fare"][0] is None
        await pilot.press("enter")
        await answer_prompt(pilot, "not a number")
        assert isinstance(app.screen, ConfirmScreen)  # Change fare to String?
        message = app.screen.query_one("#confirm-message")
        assert message.size.height > 1  # The question wraps, rather than being cut off
        await pilot.press("n")
        await settle(pilot)
        assert len(app.workspace.pipeline().steps) == 1  # Declined, data unchanged
        assert app.workspace.df["fare"].dtype == pl.Float64


async def test_drop_undo_redo(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="vendor")
        await pilot.press("d")
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "fare"]
        await pilot.press("u")
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "vendor", "fare"]
        await pilot.press("U")
        await settle(pilot)
        assert app.grid.columns == ["trip_id", "fare"]


async def test_undo_is_the_sheets(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pl.DataFrame({"x": [1, 2], "y": [3, 4]}).write_csv(a)
    pl.DataFrame({"p": [1, 2], "q": [3, 4]}).write_csv(b)
    app = ViewerApp([str(a), str(b)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("d")  # Drops x, on a
        await settle(pilot)
        app.show_sheet("b")
        await settle(pilot)
        await pilot.press("d")  # Drops p, on b (the later step)
        await settle(pilot)
        app.show_sheet("a")
        await settle(pilot)
        await pilot.press("u")
        await settle(pilot)
        assert app.sheet == "a" and app.grid.columns == ["x", "y"]
        assert app.workspace._workbook.sheets["b"].df.columns == ["q"]
        await pilot.press("u")
        await settle(pilot)
        assert toasts(app, "Nothing to undo in 'a'")
        await pilot.press("U")
        await settle(pilot)
        assert app.sheet == "a" and app.grid.columns == ["y"]


async def test_inspector_filters_on_top_value(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="vendor")
        await pilot.press("i")
        await settle(pilot)
        assert app.screen_state()["inspector_open"]
        options = app.inspector.query_one("#inspector-top")
        assert options.option_count == 3
        options.focus()
        options.highlighted = 0
        await pilot.press("enter")
        await settle(pilot)
        assert app.view.known_row_count in (1666, 1667)
        assert app.workspace.pipeline().steps[0].kind == "filter"


async def test_overview_jumps_to_column(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("o")
        await settle(pilot)
        assert isinstance(app.screen, OverviewScreen)
        await pilot.press("down", "down", "enter")
        await settle(pilot)
        assert app.grid.current_column == "fare"


async def test_save_data_and_pipeline(trips, tmp_path):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(row=0, column="vendor")
        await settle(pilot)
        await pilot.press("f")
        await settle(pilot)
        app.grid.move_cursor(column="fare")
        await pilot.press("S")
        await settle(pilot)

        out = tmp_path / "out.csv"
        await pilot.press("w")
        await answer_prompt(pilot, str(out))
        saved = pl.read_csv(out)
        assert saved.height == 1667
        assert saved["fare"].is_sorted(descending=True)
        assert [s.kind for s in app.workspace.pipeline().steps] == ["filter", "sort"]

        target = tmp_path / "trips.sweet.yaml"
        await pilot.press("p")
        await answer_prompt(pilot, str(target))
        assert_frame_equal(Pipeline.load(target).run(), saved, check_dtypes=False)


async def test_multiple_sheets(trips, tmp_path):
    other = tmp_path / "other.csv"
    pl.DataFrame({"a": [1, 2]}).write_csv(other)
    app = ViewerApp([str(trips), str(other)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["trips", "other"]
        # (The first named shows, as a database's first table does: it was the last)
        assert app.sheet == "trips"
        assert app.grid.columns == ["trip_id", "vendor", "fare"]
        await pilot.press("right_square_bracket")
        await settle(pilot)
        assert app.sheet == "other"
        assert app.grid.columns == ["a"]
        # Its tab is selected with it, not a paint later (with the other sheet's tab over it)
        app.show_sheet("trips")
        tabs = app.query_one("#sheets", Tabs)
        assert app._tab_sheets[tabs.active] == "trips"


async def test_stdin_and_bad_target(tmp_path):
    app = ViewerApp(["-", str(tmp_path / "missing.csv")], stdin_data=b"x,y\n1,2\n3,4\n")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["stdin"]
        assert app.screen_state()["total_rows"] == 2


async def test_a_folder_whose_columns_differ_asks_to_open_them_by_name(tmp_path):
    """It used to say so and leave the empty start screen."""
    logs = tmp_path / "logs"
    logs.mkdir()
    pl.DataFrame({"day": [1, 2], "hits": [5, 6]}).write_csv(logs / "jan.csv")
    pl.DataFrame({"day": [3], "hits": [7], "status": ["ok"]}).write_csv(logs / "feb.csv")
    for answer, sheets in [("escape", []), ("enter", ["logs"])]:
        app = ViewerApp([str(logs)])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot)
            assert isinstance(app.screen, ConfirmScreen)
            message = str(app.screen.query_one("#confirm-message").render())
            assert "status" in message and "matching their columns by name" in message
            await pilot.press(answer)
            await settle(pilot)
            assert app.screen_state()["sheets"] == sheets
            assert app.screen_state().get("total_rows") == (3 if sheets else None)
    assert app.workspace._sources["logs"]["union_by_name"] is True


async def test_empty_state():
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.query_one("#empty").display
        assert not app.grid.display
        await pilot.press("s", "f", "d", "u")  # No data: nothing breaks


async def test_run_command_by_id(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="fare")
        app.run_command("view.sort_descending")
        await settle(pilot)
        assert app.view.sort == [("fare", True)]


async def test_the_palette_has_one_quit(trips):
    """Textual's Quit (which doesn't ask about unsaved steps) ranked above Sweet's, and its
    Keys showed Textual's panel."""
    app = ViewerApp([str(trips)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        titles = [c.title for c in app.get_system_commands(app.screen)]
        assert "Quit" not in titles and "Keys" not in titles and "Theme" in titles


async def test_the_palette_shows_each_key(trips):
    """The palette's help reads as markup, where Textual took a key like "[T]" for a tag."""
    from textual.markup import to_content

    from sweet.ui.viewer.commands import SweetCommands

    app = ViewerApp([str(trips)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        helps = {title: to_content(h).plain for title, h, _ in SweetCommands(app.screen)._entries()}
        assert helps["Table step…"].endswith("[T]")
        assert helps["Sort descending"].endswith("[S]")
        assert helps["Find…"].endswith("[/]")


def test_every_command_has_an_action():
    for command in COMMANDS:
        name = command.action.split("(")[0]
        assert hasattr(ViewerApp, f"action_{name}"), command.id


def test_formatting_helpers():
    assert format_value(None) == "∅"
    assert format_value(1.0) == "1"
    assert format_value(0.1 + 0.2) == "0.3"
    assert format_value(float("nan")) == "NaN"
    assert format_value("a\nb") == "a↵b"
    assert short_type(pl.Int64) == "i64" and short_type(pl.Int128) == "i128"
    assert short_type(pl.Datetime("us")) == "datetime"
    assert HEADER_LINES == 4
    # A null in 200 rows isn't 0%, nor are 199 nulls 100%
    shares = [share(f) for f in (0, 1 / 200, 0.25, 199 / 200, 1)]
    assert shares == ["0%", "1%", "25%", "99%", "100%"]


def test_float_columns_line_up():
    assert float_decimals([1.0, 2.5, None, 3.125]) == 3
    assert float_decimals([1.0, 2.0]) == 1
    assert float_decimals([1 / 3]) == 6  # Capped
    assert float_decimals([1.5, 1e20]) is None  # Fixed places would hide values
    assert float_decimals([1.5, 1e-9]) is None
    assert float_decimals([float("nan"), None]) is None
    assert [format_cell(v, 3) for v in (1.0, 2.5, None, float("inf"))] == [
        "1.000",
        "2.500",
        "∅",
        "∞",
    ]
    assert format_cell(1.0) == "1"


def test_cut_cells_show_an_ellipsis():
    assert _fit_cut("1131.285714", 12, True) == " 1131.285714"
    # Cut on the right: fitted to what's on screen, so values aren't misread
    assert _fit_cut("1131.285714", 12, True, (0, 4)) == "1131.28…    "
    assert _fit_cut("9", 12, True, (0, 9)) == "  9" + " " * 9
    # Cut on the left: the end stays
    assert _fit_cut("Customer 12", 12, False, (5, 0)) == " " * 5 + "…mer 12"
    assert _fit_cut("North", 12, False, (5, 0)) == " " * 5 + "North  "


async def test_side_panels_share_the_width(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("i", "t")
        await settle(pilot)
        panels = [app.inspector, app.steps_panel]
        assert not any(p.has_class("hidden") or p.has_class("-drawer") for p in panels)
        widths = [p.outer_size.width for p in panels]
        assert all(p.MIN_WIDTH <= w <= p.WIDTH for p, w in zip(panels, widths))
        assert app.grid.outer_size.width >= app.GRID_MIN_WIDTH


async def test_side_panels_in_narrow_windows(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=(90, 24)) as pilot:
        await settle(pilot)
        # Two panels don't fit beside the grid: the one opened last stays
        await pilot.press("i", "t")
        await settle(pilot)
        assert app.inspector.has_class("hidden")
        assert not app.steps_panel.has_class("hidden")
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=(60, 20)) as pilot:
        await settle(pilot)
        # One doesn't fit: it covers the grid, and Esc closes it
        await pilot.press("i")
        await settle(pilot)
        assert app.inspector.has_class("-drawer")
        assert app.inspector.outer_size.width == 60
        await pilot.press("escape")
        await settle(pilot)
        assert app.inspector.has_class("hidden")
        assert app.grid.has_focus


async def test_empty_screen_hides_data_commands():
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert not app.check_action("sort", (False,))
        assert app.check_action("open_file", ()) and app.check_action("quit", ())
        assert app.check_action("new_sheet", ()) and app.check_action("open_database", ())
        assert not app.check_action("goto_row", ())
        shown = {b.binding.action for b in app.active_bindings.values()}
        assert "sort(False)" not in shown and "quit" in shown


# -----------------------------------------------------------------------------
# M2: steps panel, previews, composer, time travel
# -----------------------------------------------------------------------------

from sweet.core.steps import Step  # noqa: E402
from sweet.ui.viewer.steps_panel import ComposerScreen  # noqa: E402


async def with_steps(pilot):
    app = pilot.app
    await settle(pilot)
    app.workspace.apply_step(Step("filter", {"sql": "fare > 10"}, id="f1"))
    app.workspace.apply_step(Step("mutate", {"column": "fare2", "sql": "fare * 2"}, id="m1"))
    app.view.invalidate()
    app._data_changed()
    await settle(pilot)
    return app


async def test_new_step_preview_then_accept(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("n")
        await settle(pilot)
        assert isinstance(app.screen, ComposerScreen)
        app.screen.query_one("#composer-code").text = "vendor = 'CMT'"
        await pilot.press("ctrl+s")
        await settle(pilot)
        state = app.screen_state()
        assert state["mode"] == "preview"
        assert state["preview"]["rows"]["removed"] == N - 1667
        assert state["steps"] == []  # Not applied yet
        await pilot.press("N")  # Next change: the first removed row
        await wait_for(pilot, lambda: app.grid.cell_change() is not None)
        assert app.grid.cell_change() == ("removed", None)
        await pilot.press("e")  # Editing is blocked during a preview
        assert not isinstance(app.screen, PromptScreen)
        await pilot.press("a")
        await settle(pilot)
        assert app.screen_state()["mode"] == "live"
        assert app.view.known_row_count == 1667
        assert app.screen_state()["steps"] == ["filter vendor = 'CMT'"]


async def test_command_line_runs_steps(trips):
    """`:` takes steps as lines: Tab finishes a word (again, the next that fits), ⏎ runs
    them (one undo each), and ↑ brings back the lines run before."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("colon")
        bar = app.command_line
        assert not bar.has_class("hidden") and app.focused is bar.input
        assert "Write a step" in str(bar.query_one("#line-hint").render())
        await pilot.press(*"fil")
        await settle(pilot, 0.1)
        assert "filter  fill" in str(bar.query_one("#line-hint").render())
        await pilot.press("tab")
        assert bar.input.value == "filter"
        await pilot.press("tab")
        assert bar.input.value == "fill"
        await pilot.press("tab")
        assert bar.input.value == "filter"
        await pilot.press(*" ven", "tab", *" = 'CMT' | sort -fa", "tab")
        assert bar.input.value == "filter vendor = 'CMT' | sort -fare"
        assert app.screen_state()["command_line"] == bar.input.value
        await pilot.press("enter")
        await settle(pilot)
        assert bar.has_class("hidden") and app.focused is app.grid
        assert "command_line" not in app.screen_state()
        assert app.screen_state()["steps"] == ["filter vendor = 'CMT'", "sort -fare"]
        assert app.view.known_row_count == 1667
        await pilot.press("u")  # One step at a time
        await settle(pilot)
        assert app.screen_state()["steps"] == ["filter vendor = 'CMT'"]
        await pilot.press("colon", "up")
        assert bar.input.value == "filter vendor = 'CMT' | sort -fare"
        await pilot.press("down")
        assert bar.input.value == ""
        await pilot.press("escape")
        assert bar.has_class("hidden") and app.focused is app.grid


async def test_command_line_errors_and_rows(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("colon", *"sort fair", "enter")
        await settle(pilot)
        bar, hint = app.command_line, app.command_line.query_one("#line-hint")
        # The line stays to fix, with why it can't run
        assert not bar.has_class("hidden") and bar.input.value == "sort fair"
        assert hint.has_class("-error")
        assert "not found: fair (did you mean fare?)" in str(hint.render())
        await pilot.press("backspace", "backspace", *"re")
        assert not hint.has_class("-error")
        await pilot.press("escape")
        assert app.workspace.steps() == [] and bar.history == []
        # A number goes to that row (counting from 1)
        await pilot.press("colon", *"1,200", "enter")
        await settle(pilot)
        assert app.grid.cursor_row == 1199 and bar.has_class("hidden")
        # Find (from the palette, say) takes the bar's place
        await pilot.press("colon", "slash")
        assert bar.input.value == "/"  # (Typed)
        await app.run_action("find")
        assert bar.has_class("hidden") and not app.find_bar.has_class("hidden")


async def test_preview_reject_and_changed_cells(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app._preview_new_step(Step("mutate", {"column": "fare", "sql": "fare + 1"}))
        await settle(pilot)
        app.grid.move_cursor(row=0, column="fare")
        await wait_for(pilot, lambda: app.grid.cell_change() is not None)
        assert app.grid.cell_change() == ("changed", 0.0)
        assert "was" in str(app.query_one("#status").render())
        await pilot.press("r")
        await settle(pilot)
        assert app.screen_state()["mode"] == "live"
        assert app.workspace.steps() == []
        assert app.grid.current_value() == 0.0


async def test_composer_polars_column(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("n")
        await settle(pilot)
        screen = app.screen
        screen.query_one("#composer-kind").query("RadioButton")[1].value = True  # column
        screen.query_one("#composer-language").query("RadioButton")[1].value = True  # Polars
        await settle(pilot, 0.1)
        screen.query_one("#composer-column").value = "fare_x10"
        screen.query_one("#composer-code").text = "pl.col('fare') * 10"
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.view.diff.added_columns == ["fare_x10"]
        await pilot.press("a")
        await settle(pilot)
        step = app.workspace.steps()[0]
        assert step.params == {"column": "fare_x10", "expr": "pl.col('fare') * 10"}


async def test_composer_validation_error(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("n")
        await settle(pilot)
        await pilot.press("ctrl+s")  # Empty code
        await settle(pilot)
        assert isinstance(app.screen, ComposerScreen)
        assert "Write some code" in str(app.screen.query_one("#composer-error").render())


async def test_steps_panel_time_travel(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        await pilot.press("t")
        await settle(pilot)
        assert app.screen_state()["steps_panel_open"]
        options = app.steps_panel.option_list
        assert options.option_count == 3  # source + 2 steps
        assert options.highlighted == 2  # The latest step
        await pilot.press("up", "up", "enter")  # The source: before any steps
        await settle(pilot)
        assert app.screen_state()["mode"] == "history"
        assert app.view.known_row_count == N
        assert "fare2" not in app.grid.columns
        await pilot.press("s")  # Read-only: sorting is refused
        assert app.view.sort == []
        await pilot.press("escape")
        await settle(pilot)
        assert app.screen_state()["mode"] == "live"
        assert "fare2" in app.grid.columns


async def test_steps_panel_toggle_remove_move(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        live_rows = app.view.known_row_count
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.highlighted = 1  # f1
        await pilot.press("space")
        await settle(pilot)
        assert app.workspace.steps()[0].enabled is False
        assert app.view.known_row_count == N
        await pilot.press("space")
        await settle(pilot)
        assert app.view.known_row_count == live_rows
        app.steps_panel.option_list.highlighted = 2  # m1
        await pilot.press("K")
        await settle(pilot)
        assert [s.id for s in app.workspace.steps()] == ["m1", "f1"]
        app.steps_panel.option_list.highlighted = 1  # m1 again (now first)
        await pilot.press("x")
        await settle(pilot)
        assert [s.id for s in app.workspace.steps()] == ["f1"]
        assert "fare2" not in app.grid.columns


async def test_steps_panel_goes_to_a_new_step(trips):
    """The highlight stayed on step 1 as steps came, where a toggle keeps it."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        options.highlighted = 1  # f1
        await pilot.press("space")
        await settle(pilot)
        assert options.highlighted == 1  # (The same steps)
        await pilot.press("space")
        await settle(pilot)
        for n, step_id in enumerate(["s1", "s2"], 3):
            app.workspace.apply_step(Step("sort", {"columns": ["fare"]}, id=step_id))
            app._data_changed()
            await settle(pilot)
            assert options.highlighted == n  # (The step just made)


async def test_steps_panel_edit_with_preview(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.highlighted = 1  # f1
        await pilot.press("e")
        await settle(pilot)
        assert isinstance(app.screen, ComposerScreen)
        assert app.screen.query_one("#composer-code").text == "fare > 10"
        app.screen.query_one("#composer-code").text = "fare > 40"
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        assert app.view.diff.rows_removed > 0
        await pilot.press("a")
        await settle(pilot)
        steps = app.workspace.steps()
        assert steps[0].id == "f1" and steps[0].params == {"sql": "fare > 40"}
        assert app.workspace.df["fare"].min() > 40


async def test_steps_panel_branch(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.highlighted = 1  # After f1
        await pilot.press("b")
        await answer_prompt(pilot, "filtered_only")
        assert app.screen_state()["sheets"] == ["trips", "filtered_only"]
        assert app.sheet == "filtered_only"
        assert [s.id for s in app.workspace.steps("filtered_only")] == ["f1"]
        assert "fare2" not in app.grid.columns


from textual.widgets import Input  # noqa: E402

from sweet.core.text_form import parse_step  # noqa: E402


def option_text(options, index: int) -> str:
    return str(options.get_option_at_index(index).prompt)


def table_panel(app) -> tuple[str, str, str]:
    """The table panel's title, hints, and table (or error), as text."""
    panel = app.table_panel
    return tuple(
        str(panel.query_one(f"#table-{part}").render()) for part in ("title", "note", "text")
    )


async def test_a_table_wider_than_its_panel_scrolls(tmp_path):
    """Its text isn't cut short to fit ("Lisbo…" for each store in Lisbon, alike)."""
    path = tmp_path / "stores.csv"
    stores = ["Lisbon / Baixa", "Lisbon / Belém", "Porto / Ribeira"]
    pl.DataFrame({"store": stores, **{f"q{i}": [18400, 9250, 21800] for i in range(1, 9)}}).write_csv(
        path
    )
    app = ViewerApp([str(path)])
    async with app.run_test(size=(104, 30)) as pilot:
        await settle(pilot)
        app.workspace.do("title 'Revenue by store, each quarter of 2025 and 2026'")
        app._open_table_panel()
        await settle(pilot)
        panel = app.table_panel
        text = table_panel(app)[2]
        assert all(store in text for store in stores)
        assert panel.virtual_size.width > panel.scrollable_content_region.width


async def test_steps_panel_table_steps(trips):
    """Table steps are the panel's second section: ⏎ on one shows the table as of it, and
    they toggle, move, and edit as steps do (leaving the data as it is)."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("colon")
        app.command_line.input.value = (
            "filter vendor = 'CMT' | title 'Trips' | format fare currency USD | stripe"
        )
        await pilot.press("enter")
        await settle(pilot)
        assert [s.kind for s in app.workspace.steps()] == ["filter"]
        assert [s.kind for s in app.workspace.table_steps()] == ["title", "format", "stripe"]
        assert app.screen_state()["table_panel"] == "every table step"
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        assert options.get_option_at_index(2).disabled and "Table" in option_text(options, 2)
        assert option_text(options, 3).startswith("● T1. title 'Trips'")
        assert '.tab_header(title="Trips")' in option_text(options, 3)
        options.highlighted = 4  # T2
        await pilot.press("enter")
        await settle(pilot)
        title, hints, text = table_panel(app)
        assert title == "Table as of T2 (of 3 table steps)"
        assert "Trips" in text and "$" in text
        assert "the first 20 rows" in hints and "Esc: with all of them" in hints
        assert app.screen_state()["table_panel"] == "as of T2"
        assert app.focused is options  # (To go on to the next table step)
        await pilot.press("escape")
        await settle(pilot)
        assert table_panel(app)[0] == "Table · 3 table steps"
        options.focus()
        rows = app.view.known_row_count
        options.highlighted = 5  # T3
        await pilot.press("space")
        await settle(pilot)
        assert [s.enabled for s in app.workspace.table_steps()] == [True, True, False]
        assert app.view.known_row_count == rows
        await pilot.press("K")
        await settle(pilot)
        assert [s.kind for s in app.workspace.table_steps()] == ["title", "stripe", "format"]
        assert [s.kind for s in app.workspace.steps()] == ["filter"]
        options.highlighted = 3  # T1
        await pilot.press("e")
        await settle(pilot)
        assert app.screen.query_one(Input).value == "title 'Trips'"
        await answer_prompt(pilot, "title 'CMT trips'")
        assert app.workspace.table_steps()[0].params["title"] == "CMT trips"


async def test_saving_as_a_tables_file_saves_the_table(trips, tmp_path):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("filter vendor = 'CMT' | slice first 10 | title 'Trips'")
        app._data_changed()
        await settle(pilot)
        await pilot.press("w")
        await settle(pilot)
        assert "or the table, as .html" in str(app.screen.query_one("Label").render())
        await answer_prompt(pilot, str(tmp_path / "trips.html"))
        assert "Trips" in (tmp_path / "trips.html").read_text()
        await pilot.press("w")
        await settle(pilot)
        await answer_prompt(pilot, str(tmp_path / "trips.csv"))
        assert pl.read_csv(tmp_path / "trips.csv").height == 10  # (The data)


async def test_a_table_proposal_previews_as_the_table(trips):
    """⏎ on a table step proposed shows the table with it in the table panel, as a preview:
    a accepts it, r rejects it, and Esc goes back to the table without it."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.propose(parse_step("label fare 'Fare'"), author="agent:test")
        app.workspace.propose(parse_step("title 'Trips'"), author="agent:test")
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        index = options.option_count - 2
        assert option_text(options, index).startswith("◐ T1. label fare 'Fare'")
        options.highlighted = index
        await pilot.press("enter")
        await settle(pilot)
        title, hints, text = table_panel(app)
        assert title == "Proposed: 1 of 2: label fare 'Fare' (agent:test)"
        assert "a accept · r reject · Esc back" in hints and "Fare" in text
        state = app.screen_state()
        assert state["mode"] == "preview" and state["table_panel"].startswith("proposal ")
        topbar = str(app.query_one("#topbar").render())
        assert "PREVIEW" in topbar and "the table panel shows it" in topbar
        columns = list(app.grid.columns)
        app.grid.focus()
        await pilot.press("d")  # (A preview holds off other changes, as a diff's does)
        await settle(pilot)
        assert app.grid.columns == columns and app.workspace.steps() == []
        await pilot.press("escape")
        await settle(pilot)
        assert app.screen_state()["mode"] == "live"
        assert table_panel(app)[0] == "Table" and len(app.workspace.proposals) == 2
        options.highlighted = index
        options.focus()
        await pilot.press("enter")
        await settle(pilot)
        await pilot.press("a")  # (Then the next one shows)
        await settle(pilot)
        assert [s.label for s in app.workspace.table_steps()] == ["label fare 'Fare'"]
        title, _, text = table_panel(app)
        assert title == "Proposed: title 'Trips' (agent:test)"
        assert "Trips" in text and "Fare" in text
        await pilot.press("r")
        await settle(pilot)
        assert app.workspace.proposals == [] and app.screen_state()["mode"] == "live"
        assert table_panel(app)[0] == "Table · 1 table step"


async def test_T_writes_a_table_step_for_the_column(trips):
    """T shows the table steps for the column under the cursor; one opens the command line
    with its line written, the cursor where the rest goes. Running it opens the table."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.goto_column("fare")
        await pilot.press("T")
        await settle(pilot)
        assert isinstance(app.screen, KeyMenu)
        assert str(app.screen.query_one("#menu-title").render()) == "Table step for fare"
        keys = str(app.screen.query_one("#menu-keys").render())
        assert "l  label" in keys and "T  show or hide the table" in keys
        await pilot.press("l")
        await settle(pilot)
        field = app.command_line.input
        assert field.value == "label fare ''" and field.cursor_position == len("label fare '")
        assert "label col 'text'" in str(app.command_line.query_one("#line-hint").render())
        await pilot.press(*"Fare")
        await pilot.press("enter")
        await settle(pilot)
        assert [s.label for s in app.workspace.table_steps()] == ["label fare 'Fare'"]
        assert app.screen_state()["table_panel_open"]
        title, hints, text = table_panel(app)
        assert title == "Table · 1 table step" and "Fare" in text
        assert "the first 20 rows" in hints
        # A key that isn't one of T's closes it, doing nothing else
        await pilot.press("T")
        await pilot.press("x")
        await settle(pilot)
        assert not isinstance(app.screen, KeyMenu) and app.grid.total_rows == N
        # (The hint shows a form's brackets, though Textual would read "[CODE]" as a tag)
        await pilot.press("T")
        await pilot.press("f")
        await settle(pilot)
        hint = str(app.command_line.query_one("#line-hint").render())
        assert "currency [CODE]|percent" in hint and "[decimals n] [compact]" in hint
        await pilot.press("escape")
        # The selected columns (with a name in quotes), for the steps of columns
        app.grid.move_cursor(column=app.grid.columns.index("vendor"))
        await pilot.press("shift+right")
        await pilot.press("T")
        await pilot.press("n")
        await settle(pilot)
        assert app.command_line.input.value == "footnote '' on vendor, fare"
        await pilot.press("escape")
        await pilot.press("T")
        await pilot.press("T")  # (Hides the table)
        await settle(pilot)
        assert not app.screen_state()["table_panel_open"]


def menu_title(app) -> str:
    return str(app.screen.query_one("#menu-title").render())


def menu_keys(app) -> str:
    return str(app.screen.query_one("#menu-keys").render())


def test_how_long_a_menu_of_keys_waits(monkeypatch):
    for text, delay in [("", 0.3), ("0", 0.0), ("1.5", 1.5), ("-2", 0.0), ("nan", 0.3),
                        ("soon", 0.3), ("off", None), (" Never ", None)]:  # fmt: skip
        monkeypatch.setenv("SWEET_KEY_HINTS", text)
        assert hints_delay() == delay, text


async def test_a_menu_of_keys_lists_them_after_a_moment(trips, monkeypatch):
    """T's keys show after a moment (its title at once), so that one pressed in time goes on
    without them flashing by. SWEET_KEY_HINTS sets the wait: 0 lists them at once, and off
    never does (? in the menu does then)."""
    # A second's wait rather than the default's 0.3 (test_how_long_a_menu_of_keys_waits has
    # it), so that a busy runner's press and pause don't take longer than the wait
    monkeypatch.setenv("SWEET_KEY_HINTS", "1")
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.goto_column("fare")
        await pilot.press("T")
        await pilot.pause(0.05)
        menu = app.screen
        assert isinstance(menu, KeyMenu) and not menu.listed
        assert menu_title(app) == "Table step for fare"
        assert not menu.query_one("#menu-scroll").display
        await wait_for(pilot, lambda: menu.listed)
        assert menu.query_one("#menu-scroll").display
        await pilot.press("escape")
        await pilot.press("T")
        await pilot.press("l")  # (In time: the line, as ever)
        await settle(pilot)
        assert app.command_line.input.value == "label fare ''"
        await pilot.press("escape")
        monkeypatch.setenv("SWEET_KEY_HINTS", "0")
        await pilot.press("T")
        await pilot.pause(0.05)
        assert app.screen.listed
        await pilot.press("escape")
        monkeypatch.setenv("SWEET_KEY_HINTS", "off")
        await pilot.press("T")
        await settle(pilot, 0.6)
        menu = app.screen
        assert not menu.listed and menu_title(app) == "Table step for fare  ·  ? lists the keys"
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        assert app.screen is menu and menu.listed and menu_title(app) == "Table step for fare"
        await pilot.press("l")
        await settle(pilot)
        assert app.command_line.input.value == "label fare ''"


async def test_question_mark_lists_the_keys(trips):
    """? lists every key that does something here, and what, at once: pressing one does it
    (T, P, and I then list theirs). A key needing control another viewer has is dim."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        menu = app.screen
        assert isinstance(menu, KeysMenu) and menu.listed
        assert menu_title(app) == "Keys: press one to do it (Ctrl+P has every command)"
        keys = menu_keys(app)
        assert "s  Sort ascending" in keys and "Ctrl+G  Go to row…" in keys
        assert "/  Find…" in keys and "Esc  close" in keys  # (Last: down, then across)
        assert "Keys" not in keys and "Ask for control" not in keys  # (^: no one to ask)
        shown = [key for _, key, _ in menu._commands]
        assert shown[:5] == ["a", "A", "B", "c", "C"] and shown[-1] == "Ctrl+X"
        assert shown.index("y") < shown.index("!") < shown.index("⏎") < shown.index("del")
        await pilot.press("S")  # (Sorts, as S does)
        await settle(pilot)
        assert not isinstance(app.screen, KeyMenu)
        assert app.screen_state()["sort"] == [{"column": "trip_id", "descending": True}]
        await pilot.press("question_mark")
        await pilot.press("T")
        await settle(pilot)
        assert isinstance(app.screen, KeyMenu) and menu_title(app) == "Table step for trip_id"
        await pilot.press("escape")
        await pilot.press("question_mark")
        await pilot.press("question_mark")  # (Closes it: so does a key that isn't one)
        await settle(pilot)
        assert not isinstance(app.screen, KeyMenu)
        app.session.attach("ann")
        app.session.give_control("ann")
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        dim = {c.id: dim for c, _, dim in app.screen._commands}
        assert dim["row.delete"] and dim["column.drop"] and not dim["panel.inspector"]
        assert not dim["control.ask"] and not dim["app.quit"]
        await pilot.press("x")
        await settle(pilot)
        assert app.grid.total_rows == N  # (ann has control)


async def test_the_list_of_keys_scrolls(trips):
    """Too many keys for the screen, the list scrolls (the arrows, Page Up and Down, Home,
    and End): before any data's open, it's those that work then."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(pilot)
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        menu = app.screen
        scroll = menu.query_one("#menu-scroll")
        assert scroll.max_scroll_y > 0 and scroll.scroll_y == 0
        await pilot.press("down")
        assert app.screen is menu and scroll.scroll_y == 1
        await pilot.press("end")
        assert scroll.scroll_y == scroll.max_scroll_y
        await pilot.press("escape")
        await settle(pilot)
        assert not isinstance(app.screen, KeyMenu)
    app = ViewerApp([])
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(pilot)
        await pilot.press("question_mark")
        await pilot.pause(0.05)
        assert [key for _, key, _ in app.screen._commands] == [
            "M", "q", "Ctrl+N", "Ctrl+O", "Ctrl+R", "Ctrl+V", "Ctrl+X"
        ]  # fmt: skip
        assert app.screen.query_one("#menu-scroll").max_scroll_y == 0


from textual.widgets import Checkbox, Select, Tree  # noqa: E402

from sweet.ui.viewer.designer import Field, TableDesigner  # noqa: E402


def designer_note(field) -> str:
    return str(field.query_one(".field-note").render())


async def designer_part(pilot, part):
    """The designer's fields for `part`, once it shows them (and the table's redrawn)."""
    await pilot.app.screen.show_part(part)
    await settle(pilot, 0.3)
    return list(pilot.app.screen.query(Field))


async def test_the_table_designer_designs_the_table_part_by_part(trips):
    """T, then d, opens the table designer on the column's cells: its fields change the
    steps in place (a column's own, apart from a step it shares), with the table drawn as
    they do. Ctrl+S applies the steps, as one change: one undo takes it back."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        app.workspace.do("format fare, trip_id number decimals 1")
        app.goto_column("fare")
        await pilot.press("T")
        await settle(pilot)
        assert "d  design the table (every part)" in str(
            app.screen.query_one("#menu-keys").render()
        )
        await pilot.press("d")
        await settle(pilot, 0.6)
        designer = app.screen
        assert isinstance(designer, TableDesigner) and designer.part == ("body", "fare")
        form, *_ = fields = list(designer.query(Field))
        assert [f.field_name for f in fields] == [
            "Format", "Align", "Color", "Missing values", "Substitute", "Style", "Highlight"
        ]
        assert designer_note(form).startswith("(With trip_id: a change is fare's alone)")
        form.query_one(Select).value = "currency"
        form.query_one(Input).value = "USD"
        await settle(pilot, 0.4)
        assert [s.label for s in designer.steps] == [
            "format trip_id number decimals 1", "format fare currency USD"
        ]
        assert designer_note(form) == '.fmt_currency(columns=["fare"], currency="USD")'
        assert "$45.95" in str(designer.query_one("#designer-table").render())
        # A title (a subtitle wants one), and the parts' counts of steps
        title, *_ = await designer_part(pilot, "header")
        title.query_one(".subtitle", Input).value = "By vendor"
        await settle(pilot)
        assert title.problem == "A subtitle goes under a title: write the title too"
        await pilot.press("ctrl+s")  # (Not while a field's wrong)
        await settle(pilot)
        assert app.screen is designer and toasts(app, "Title: A subtitle goes under")
        title.query_one(".title", Input).value = "Trips"
        await settle(pilot, 0.4)
        assert designer_note(title) == '.tab_header(title="Trips", subtitle="By vendor")'
        parts = [str(n.label) for n in designer.query_one(Tree).root.children]
        assert parts[0] == "Header 1" and parts[5] == "Body 2" and parts[1] == "Stubhead"
        assert "Trips" in str(designer.query_one("#designer-table").render())
        # A column's label and whether it's hidden; and the code
        assert [s.kind for s in app.workspace.table_steps()] == ["format"]
        label, width, hidden, *_ = await designer_part(pilot, ("labels", "fare"))
        label.query_one(Input).value = "Fare"
        hidden.query_one(Checkbox).value = True
        await settle(pilot, 0.4)
        assert designer.steps[-2:][0].label == "label fare 'Fare'"
        assert designer.steps[-1].label == "hide fare"
        hidden.query_one(Checkbox).value = False
        await settle(pilot, 0.4)
        await designer_part(pilot, "code")
        code = str(designer.query_one("#designer-code").render())
        assert '.cols_label(fare="Fare")' in code and "# In R" in code
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert not isinstance(app.screen, TableDesigner)
        assert [s.label for s in app.workspace.table_steps()] == [
            "format trip_id number decimals 1",
            "format fare currency USD",
            "title 'Trips' subtitle 'By vendor'",
            "label fare 'Fare'",
        ]
        assert toasts(app, "the table, designed (4 table steps, from 1)")
        assert app.screen_state()["table_panel_open"] and "Trips" in table_panel(app)[2]
        await pilot.press("u")
        await settle(pilot)
        assert [s.label for s in app.workspace.table_steps()] == [
            "format fare, trip_id number decimals 1"
        ]


async def test_the_table_designer_adds_another_and_asks_before_leaving(trips):
    """A field for another step of its kind (a source note, say), once written, has ⏎ add
    another. Esc goes from a form back to the parts, and from the parts asks before it
    leaves the steps as they were (and doesn't, unchanged)."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("label fare 'Fare', vendor 'Vendor'")
        app.run_command("table.design")
        await settle(pilot, 0.6)
        designer = app.screen
        assert isinstance(designer, TableDesigner)
        await pilot.press("escape")  # (Nothing changed: it leaves)
        await settle(pilot)
        assert not isinstance(app.screen, TableDesigner)
        app.run_command("table.design")
        await settle(pilot, 0.6)
        designer = app.screen
        label, *_ = await designer_part(pilot, ("labels", "fare"))
        assert label.query_one(Input).value == "Fare"
        label.query_one(Input).value = "Fare (USD)"
        await settle(pilot)
        assert [s.label for s in designer.steps] == ["label fare 'Fare (USD)', vendor 'Vendor'"]
        label.query_one(Input).value = ""
        await settle(pilot)
        assert [s.label for s in designer.steps] == ["label vendor 'Vendor'"]
        tree = designer.query_one(Tree)
        tree.focus()
        tree.move_cursor(next(n for n in tree.root.children if n.data == "footer"))
        await settle(pilot)
        await pilot.press("enter")  # (Its form)
        await settle(pilot)
        source, *_ = designer.query(Field)
        assert app.focused is source.query_one(Input)
        await pilot.press(*"NYC TLC", "enter")
        await settle(pilot)
        sources = [f for f in designer.query(Field) if f.kind == "source"]
        assert len(sources) == 2 and app.focused is sources[1].query_one(Input)
        await pilot.press(*"Trips of 2025", "enter")
        await settle(pilot)
        assert [s.label for s in designer.steps if s.kind == "source"] == [
            "source 'NYC TLC'", "source 'Trips of 2025'"
        ]
        await pilot.press("escape")
        await settle(pilot)
        assert app.screen is designer and app.focused is designer.query_one(Tree)
        await pilot.press("escape")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("escape")  # (Back to the designer)
        await settle(pilot)
        assert app.screen is designer
        await pilot.press("escape")
        await settle(pilot)
        await pilot.press("enter")
        await settle(pilot)
        assert not isinstance(app.screen, (TableDesigner, ConfirmScreen))
        assert [s.label for s in app.workspace.table_steps()] == [
            "label fare 'Fare', vendor 'Vendor'"
        ]


async def test_the_table_designer_shows_the_column_it_is_on(tmp_path):
    """On a column's part, the designer's table scrolls sideways to the column (by its
    label), and back to its left edge for the table's other parts, whose fields all show.
    The code takes the table's room too."""
    wide = tmp_path / "wide.csv"
    pl.DataFrame({f"quarter_{n}_revenue": [1_000 * n] for n in range(1, 9)}).write_csv(wide)
    app = ViewerApp([str(wide)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("label quarter_8_revenue 'Q8'")
        app.goto_column("quarter_8_revenue")
        app.action_table_designer()
        await settle(pilot, 0.6)
        designer = app.screen
        preview = designer.query_one("#designer-preview")
        assert preview.max_scroll_x > 0 and preview.scroll_x == preview.max_scroll_x
        await designer_part(pilot, ("body", "quarter_1_revenue"))
        assert preview.scroll_x == 0
        await designer_part(pilot, ("labels", "quarter_8_revenue"))
        assert preview.scroll_x > 0
        form = designer.query_one("#designer-form")
        fields = await designer_part(pilot, "header")
        assert preview.scroll_x == 0
        assert [f.field_name for f in fields] == [
            "Title", "Title's style", "Subtitle's style", "Header's style"
        ]
        assert all(f.region.bottom <= form.region.bottom for f in fields)
        assert designer.query_one("#designer-preview-title").region.y < preview.region.y
        await designer_part(pilot, "code")  # (The code, as wide as the form and the table)
        assert not designer.query_one("#designer-right").display
        assert form.region.width > 80
        await designer_part(pilot, "footer")
        assert designer.query_one("#designer-right").display and form.region.width == 46


async def test_the_table_designer_rotates_highlights_and_themes(trips):
    """The fields of Great Tables 1.3's steps: a switch for a step that's whole as its
    verb (a label's rotation, spanners from the names, an interactive table), with the
    rest of its line after it; a highlight of a column's cells by their values; and a
    theme, under Options."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.do("rotate vendor, fare down")
        app.run_command("table.design")
        await settle(pilot, 0.6)
        designer = app.screen
        fields = await designer_part(pilot, ("labels", "fare"))
        rotate = next(f for f in fields if f.field_name == "Rotate")
        assert rotate.query_one(Checkbox).value and rotate.query_one(Input).value == "down"
        assert designer_note(rotate).startswith("(With vendor: a change is fare's alone)")
        rotate.query_one(Input).value = "up align center"
        await settle(pilot)
        assert [s.label for s in designer.steps] == [
            "rotate vendor down", "rotate fare align center"
        ]
        rotate.query_one(Checkbox).value = False
        await settle(pilot)
        assert [s.label for s in designer.steps] == ["rotate vendor down"]
        every = next(f for f in await designer_part(pilot, "labels") if f.kind == "rotate")
        assert not every.query_one(Checkbox).value
        every.query_one(Checkbox).value = True  # (The verb alone: every label, up)
        await settle(pilot)
        assert designer.steps[-1].label == "rotate"
        assert "cols_label_rotate" in designer_note(every)
        fields = await designer_part(pilot, ("body", "fare"))
        highlight = next(f for f in fields if f.kind == "highlight")
        highlight.query_one(Input).value = "fill 'mistyrose' when <"
        await settle(pilot)
        assert highlight.problem and designer.steps[-1].kind == "rotate"
        highlight.query_one(Input).value = "fill 'mistyrose' when < 10"
        await settle(pilot, 0.4)
        assert designer.steps[-1].label == "highlight fare fill 'mistyrose' when < 10"
        assert "tab_style_body" in designer_note(highlight)
        assert [f.kind for f in await designer_part(pilot, ("body", "fare"))].count(
            "highlight"
        ) == 2  # (And a blank one, for another)
        spanners = next(f for f in await designer_part(pilot, "spanners")
                        if f.kind == "spanners")
        spanners.query_one(Checkbox).value = True
        spanners.query_one(Input).value = "by '_'"
        await settle(pilot)
        assert designer.steps[-1].label == "spanners by '_'"
        options = await designer_part(pilot, "options")
        assert [f.field_name for f in options] == [
            "Options", "Stripes", "Theme", "Preset style", "Interactive", "Locale",
            "Great Tables",
        ]
        theme, interactive = options[2], options[4]
        theme.query_one(Input).value = "border '#9aa5b1', mode dark"
        interactive.query_one(Checkbox).value = True
        await settle(pilot, 0.4)
        assert [s.label for s in designer.steps[-2:]] == [
            "theme border '#9aa5b1', mode dark", "interactive"
        ]
        assert "opt_theme" in designer_note(theme)
        assert "opt_interactive" in designer_note(interactive)
        assert "-error" not in designer.query_one("#designer-table").classes
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert [s.kind for s in app.workspace.table_steps()] == [
            "rotate", "rotate", "highlight", "spanners", "theme", "interactive"
        ]


async def test_the_table_designer_suggests_formats(tmp_path):
    """Ctrl+G suggests formats for the columns without one (money for revenue, a
    percentage for a share of fractions, a date style for dates), each in its column's
    Format field, said to be suggested till it's changed. Ctrl+S applies them."""
    path = tmp_path / "stores.parquet"
    pl.DataFrame({
        "store_id": [101, 102, 103],
        "region": ["East", "West", "North"],
        "revenue": [1200.5, 980.0, 15000.25],
        "share": [0.2, 0.35, 0.45],
        "opened": [dt.date(2021, 3, 1), dt.date(2022, 6, 15), dt.date(2024, 1, 9)],
    }).write_parquet(path)
    app = ViewerApp([str(path)], lazy=True)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        app.workspace.do("format share number")
        app.goto_column("revenue")
        app.run_command("table.design")
        await settle(pilot, 0.6)
        designer = app.screen
        assert "Ctrl+G formats" in str(designer.query_one("#designer-keys").render())
        await pilot.press("ctrl+g")
        await settle(pilot, 0.4)
        assert [s.label for s in designer.steps] == [
            "format share number", "format revenue currency", "format opened date yMMMd"
        ]
        assert toasts(app, "Suggested formats: revenue (currency), opened (date)")
        form = next(f for f in designer.query(Field) if f.kind == "format")
        assert designer_note(form) == (
            '(Suggested: money, by its name) .fmt_currency(columns=["revenue"])'
        )
        assert "$15,000.25" in str(designer.query_one("#designer-table").render())
        parts = [str(n.label) for n in designer.query_one(Tree).root.children]
        assert parts[5] == "Body 3"
        form.query_one(Input).value = "EUR"  # (The person's, now)
        await settle(pilot, 0.4)
        assert designer.steps[1].label == "format revenue currency EUR"
        assert designer_note(form) == '.fmt_currency(columns=["revenue"], currency="EUR")'
        opened = next(f for f in await designer_part(pilot, ("body", "opened"))
                      if f.kind == "format")
        assert designer_note(opened).startswith("(Suggested: dates) .fmt_date(")
        await pilot.press("ctrl+g")  # (Each column has one, or is best as it is)
        await settle(pilot)
        assert toasts(app, "No formats to suggest") and len(designer.steps) == 3
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert [s.label for s in app.workspace.table_steps()] == [
            "format share number", "format revenue currency EUR", "format opened date yMMMd"
        ]


async def test_the_table_panel_follows_the_table_steps(trips):
    """The table panel draws the table as the table steps change (as an agent's do), as
    wide as the table is (if there's room), and as a drawer in a narrow window."""
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.run_command("panel.table")
        await settle(pilot)
        title, hints, text = table_panel(app)
        assert title == "Table" and hints.startswith("T on a column adds a table step")
        assert "trip_id" in text
        app.workspace.do("slice first 3 | hide trip_id, vendor", author="agent:test")
        await settle(pilot)
        title, hints, text = table_panel(app)
        assert title == "Table · 1 table step" and "trip_id" not in text
        assert "every row (3)" in hints
        panel = app.table_panel
        assert panel.WIDTH < 48 and panel.styles.width.value == panel.WIDTH
        # The table step fails once its column has gone: the panel says so
        app.workspace.do("drop vendor")
        app._data_changed()
        await settle(pilot)
        title, _, text = table_panel(app)
        assert "vendor" in text and "hide" in text and panel.query_one("#table-text").has_class(
            "-error"
        )
        app.workspace.undo()
        app._data_changed()
        await settle(pilot)
        await pilot.resize_terminal(70, 32)
        await settle(pilot)
        assert panel.has_class("-drawer")
        await pilot.press("escape")
        await settle(pilot)
        assert not app.screen_state()["table_panel_open"]


async def test_panels_that_dont_fit_close_the_first_opened(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("i")
        await pilot.press("t")
        await settle(pilot)
        app.grid.focus()
        app.run_command("panel.table")  # (Three don't fit in 120 columns: the inspector goes)
        await settle(pilot)
        state = app.screen_state()
        assert state["steps_panel_open"] and state["table_panel_open"]
        assert not state["inspector_open"]
        widths = [p.styles.width.value for p in (app.steps_panel, app.table_panel)]
        assert sum(widths) <= SIZE[0] - app.GRID_MIN_WIDTH


async def test_proposal_in_panel(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.propose(
            Step("filter", {"sql": "vendor IS NOT NULL AND fare < 5"}), author="agent:test"
        )
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        assert options.option_count == 2  # source + proposal
        options.highlighted = 1
        await pilot.press("enter")
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        await pilot.press("a")
        await settle(pilot)
        assert app.workspace.proposals == []
        assert app.workspace.steps()[0].author == "agent:test"


@pytest.fixture
def prices(tmp_path):
    path = tmp_path / "prices.csv"
    pl.DataFrame({"id": [1, 2, 3], "price": ["$1,234.50", "$12", "$7"]}).write_csv(path)
    return path


def propose_stack(app, author="agent:claude"):
    """Propose reading the text prices as numbers, then a column that needs it."""
    steps = [
        Step("cast", {"columns": {"price": "Float64"}, "numbers": True}),
        Step("mutate", {"column": "with_tax", "sql": "price * 1.08"}),
    ]
    return [app.session.propose_step(step, author=author)["proposal"] for step in steps]


def toasts(app, text):
    return [n for n in app._notifications if text in n.title or text in n.message]


async def test_proposals_decided_from_the_grid(prices):
    app = ViewerApp([str(prices)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        propose_stack(app)
        await settle(pilot)
        [toast] = toasts(app, "proposes")  # One per agent, listing what it proposes
        assert toast.title == "agent:claude proposes 2 steps"
        assert "1. cast price" in toast.message and "2. mutate with_tax" in toast.message
        await pilot.press("a")  # No preview: the oldest proposal
        await settle(pilot)
        [toast] = toasts(app, "proposes")
        assert toast.title == "agent:claude proposes" and "cast" not in toast.message
        await pilot.press("a")
        await settle(pilot)
        assert toasts(app, "proposes") == [] and app.workspace.proposals == []
        assert app.view.frame().collect()["with_tax"].to_list() == pytest.approx(
            [1333.26, 12.96, 7.56]
        )
        actions = [e.action for e in app.workspace.audit.entries]
        assert actions[-4:] == ["accept", "step", "accept", "step"]
        await pilot.press("a")
        await settle(pilot)
        assert toasts(app, "Nothing to accept")


async def test_proposal_toasts_cut_labels_to_their_line(prices):
    app = ViewerApp([str(prices)])
    async with app.run_test(size=(92, 32), notifications=True) as pilot:
        await settle(pilot)
        sql = "id * 1000 + id * 100 + id * 10 + id + 0"
        app.session.propose_step(Step("mutate", {"column": "n", "sql": sql}), author="agent:x")
        await settle(pilot)
        [toast] = toasts(app, "proposes")
        # (On a 92-cell screen, a toast has 42 cells for its text)
        assert toast.message.splitlines()[0] == "mutate n = id * 1000 + id * 100 + id * 10…"
        [shown] = app.screen.query(Toast)  # Its title, then a line each, with none wrapped
        assert shown.outer_size.height == 2 + 1 + len(toast.message.splitlines())


async def test_rejecting_drops_the_proposals_that_needed_it(prices):
    app = ViewerApp([str(prices)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        propose_stack(app)
        await settle(pilot)
        await pilot.press("r")
        await settle(pilot)
        assert app.workspace.proposals == [] and toasts(app, "proposes") == []
        assert [p.status for p in app.workspace.decided] == ["rejected", "dropped"]
        [drop] = toasts(app, "no longer applies")
        assert drop.severity == "warning"
        assert drop.message.startswith("agent:claude's proposal mutate with_tax")


async def test_reviewing_a_stack_in_the_panel(prices):
    app = ViewerApp([str(prices)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        cast, tax = propose_stack(app)
        await settle(pilot)
        await pilot.press("t")  # Opens on the first proposal
        await settle(pilot)
        panel, options = app.steps_panel, app.steps_panel.option_list
        assert panel._entries[options.highlighted] == ("proposal", cast)
        assert "◐ 2. mutate" in options.get_option_at_index(2).prompt.plain
        options.highlighted = 2
        await pilot.press("a")  # They apply in order
        await settle(pilot)
        assert len(app.workspace.proposals) == 2
        options.highlighted = 1
        await pilot.press("enter")
        await settle(pilot)
        assert app._pending[1] == cast and app._pending[2].startswith("1 of 2: cast price")
        await pilot.press("escape")  # Leaves the preview; the proposal stays
        await settle(pilot)
        assert app._pending is None and len(app.workspace.proposals) == 2
        options.focus()
        options.highlighted = 1
        await pilot.press("enter")
        await settle(pilot)
        await pilot.press("a")  # Accepted, and on to the next one
        await settle(pilot)
        assert app._pending[1] == tax and app.screen_state()["mode"] == "preview"
        assert "with_tax" in app.grid.columns
        await pilot.press("r")
        await settle(pilot)
        assert app._pending is None and app.workspace.proposals == []
        assert [p.status for p in app.workspace.decided] == ["accepted", "rejected"]


async def test_panel_rejects_the_highlighted_proposal(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        first = app.workspace.propose(Step("filter", {"sql": "fare > 1"}), author="agent:a")
        app.workspace.propose(Step("filter", {"sql": "fare > 2"}), author="agent:b")
        await pilot.press("t")
        await settle(pilot)
        app.steps_panel.option_list.highlighted = 2
        await pilot.press("r")
        await settle(pilot)
        assert app.workspace.proposals == [first]


async def test_panel_keeps_the_author_in_view(prices):
    app = ViewerApp([str(prices)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        sql = "CASE WHEN id > 1 THEN 'more than one of them' ELSE 'just the one' END"
        step = Step("mutate", {"column": "how_many", "sql": sql})
        app.session.propose_step(step, author="agent:x")
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        lines = [options.render_line(y).text for y in range(options.size.height)]
        [line] = [line for line in lines if "◐" in line]
        assert line.rstrip().endswith("…  agent:x")


async def test_panel_shows_fills_and_dedupes_as_sql(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await with_steps(pilot)
        app.workspace.apply_step(Step("fill", {"columns": ["vendor"], "strategy": "down"}))
        app.workspace.apply_step(Step("dedupe", {}))  # Whole rows: the SQL names the columns
        app.view.invalidate()
        app._data_changed()
        await pilot.press("t")
        await settle(pilot)
        hints = app.steps_panel.query_one("#steps-help")
        assert str(hints.render()).endswith("L as SQL")  # (What L shows, not what's shown)
        await pilot.press("L")
        await settle(pilot)
        assert str(hints.render()).endswith("L as Polars")
        options = app.steps_panel.option_list
        code = [options.get_option_at_index(i).prompt.plain for i in (3, 4)]
        assert 'last_value("vendor" IGNORE NULLS)' in code[0]
        assert 'PARTITION BY "trip_id", "vendor", "fare", "fare2"' in code[1]
        assert "no SQL form" not in " ".join(code)


# -----------------------------------------------------------------------------
# Going to a row, new sheets, and quitting with changes that aren't saved
# -----------------------------------------------------------------------------

from sweet.core.clipboard import parse_table  # noqa: E402
from sweet.ui.viewer.panels import QuitScreen  # noqa: E402


async def test_go_to_row(trips, monkeypatch):
    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("ctrl+g")
        await settle(pilot)
        label = str(app.screen.query_one("Label").render())
        assert "Go to row (1 to 5,000; -1 is the last)" in label
        await answer_prompt(pilot, "1,000")
        assert app.grid.cursor_row == 999 and app.grid.has_focus
        await wait_for(pilot, lambda: app.grid.current_row() is not None)
        assert app.grid.current_row()["trip_id"] == 999
        app.goto_row("-2")
        assert app.grid.cursor_row == N - 2
        app.goto_row("ten")
        assert notes[-1] == "ten isn't a row number" and app.grid.cursor_row == N - 2
        for text, row in (("99999", N - 1), ("0", 0), ("-99999", 0)):
            app.goto_row(text)
            assert app.grid.cursor_row == row
            assert notes[-1].startswith(f"There's no row {int(text):,} (the sheet has 5,000 rows)")


async def test_go_to_row_before_the_rows_are_counted(trips, monkeypatch):
    # (Without the background count, a lazy view's size is unknown until it's needed)
    monkeypatch.setattr(ViewerApp, "_count_rows", lambda self, view: None)
    monkeypatch.setattr(ViewerApp, "_compute_stats", lambda self, view: None)
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.view.known_row_count is None
        await pilot.press("ctrl+g")
        await settle(pilot)
        label = str(app.screen.query_one("Label").render())
        assert "Go to row (from 1; -1 is the last)" in label
        await answer_prompt(pilot, "-1")
        assert app.grid.cursor_row == N - 1


async def test_new_sheet_to_type_into(tmp_path):
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("ctrl+n")
        await settle(pilot)
        assert app.sheet == "untitled" and app.grid.display and app.grid.has_focus
        assert app.grid.columns == [f"column_{i}" for i in range(1, 6)]
        assert app.view.known_row_count == 10
        assert app._unsaved() == []  # Nothing in it to lose yet
        await pilot.press("enter")
        await answer_prompt(pilot, "12.5")
        # The first value in a column sets its type
        assert app.workspace.df["column_1"].to_list()[:2] == [12.5, None]
        assert app._unsaved() == ["[b]untitled[/b] · 2 steps not saved"]
        # Its pipeline holds the sheet it started as, so saving it keeps what was typed
        await pilot.press("p")
        path = tmp_path / "untitled.sweet.yaml"
        await answer_prompt(pilot, str(path))
        assert app._unsaved() == []
        assert Pipeline.load(path).run()["column_1"].to_list()[:2] == [12.5, None]
        await pilot.press("ctrl+n")
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["untitled", "untitled_2"]


async def test_start_on_a_made_sheet():
    """`sweet new`: the viewer starts on the sheet it makes."""
    frame = pl.DataFrame({"region": ["East", "West"], "revenue": [120, 95]})
    app = ViewerApp([], new_sheet=("plan", frame), session=None)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        assert app.sheet == "plan" and app.grid.has_focus
        assert_frame_equal(app.workspace.df, frame)
        assert app._unsaved() == ["[b]plan[/b] · never saved"]  # (It's nowhere else)
        [toast] = toasts(app, "New sheet [b]plan[/b] (2 rows × 2 columns)")
        assert "first value" not in toast.message  # (Its columns have their types)
        await pilot.press("t")
        await settle(pilot)
        source = app.steps_panel.option_list.get_option_at_index(0).prompt
        assert str(source) == "◆ source made in Sweet"
    # Just columns: rows to type into, of their types
    app = ViewerApp([], new_sheet=("plan", pl.DataFrame(schema={"day": pl.Date})), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.view.known_row_count == 10 and app.workspace.df.schema == {"day": pl.Date}
        assert app._unsaved() == []


async def test_an_agent_makes_a_sheet(trips):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        result = app.session.create_sheet(
            rows=[{"region": "East", "revenue": 120}], name="trips", author="agent:claude"
        )
        await settle(pilot)
        assert result["sheet"] == "trips_2" and result["note"].startswith(
            "(There's already a sheet 'trips'.) 'trips_2' is now the current sheet"
        )
        assert app.sheet == "trips_2" and app.screen_state()["sheets"] == ["trips", "trips_2"]
        [toast] = toasts(app, "Made the sheet")
        assert toast.title == "agent:claude"
        assert toast.message == "Made the sheet [b]trips_2[/b]: 1 row × 2 columns"
        assert app._unsaved() == ["[b]trips_2[/b] · never saved"]


async def test_quit_asks_first_about_changes_not_saved(trips, tmp_path):
    app = ViewerApp([str(trips)], lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.grid.move_cursor(column="vendor")
        await pilot.press("d")
        await settle(pilot)
        await pilot.press("q")
        await settle(pilot)
        assert isinstance(app.screen, QuitScreen)
        message = str(app.screen.query_one("#confirm-message").render())
        assert "Quit without saving?" in message and "trips · 1 step not saved" in message
        await pilot.press("escape")
        await settle(pilot)
        assert app.is_running and not app.screen.is_modal
        # Undone back to what was opened, there's nothing to lose
        await pilot.press("u")
        await settle(pilot)
        assert app._unsaved() == []
        await pilot.press("U")
        await settle(pilot)
        assert app._unsaved() == ["[b]trips[/b] · 1 step not saved"]
        # Steps saved as a pipeline replay on the file, so they're kept
        await pilot.press("p")
        await answer_prompt(pilot, str(tmp_path / "trips.sweet.yaml"))
        assert app._unsaved() == []
        await pilot.press("u")
        await settle(pilot)
        assert app._unsaved() == ["[b]trips[/b] · changed since it was saved"]
        # As is what an agent exports (elsewhere: never over the file it was read from)
        app.session.export(str(tmp_path / "trips-kept.parquet"), author="agent:test")
        await settle(pilot)
        assert app._unsaved() == []
        await pilot.press("q")
        await pilot.pause()
        assert not app.is_running  # Without asking


async def test_quit_twice_to_lose_a_pasted_sheet():
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app._paste_table(parse_table("a\tb\n1\t2\n"), "sheet", True)
        await settle(pilot)
        assert app._unsaved() == ["[b]pasted[/b] · never saved"]  # (Even unchanged)
        await pilot.press("q")
        await settle(pilot)
        assert isinstance(app.screen, QuitScreen)
        await pilot.press("q")
        await pilot.pause()
        assert not app.is_running


async def test_a_bundle_opens_and_saves_with_its_steps(trips, tmp_path):
    """A .sweet bundle opens its sheets with their steps, on the sheet it was saved on, and
    `w` with a .sweet path saves every sheet, so there's nothing to lose on quitting."""
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.read(str(trips))
    ws.do("filter vendor = 'CMT' | title 'CMT trips'")
    ws.load_df(pl.DataFrame({"vendor": ["CMT", "VTS"]}), name="vendors")
    ws._workbook.set_current_sheet("trips")
    bundle = ws.save(tmp_path / "trips")

    app = ViewerApp([str(bundle)])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        assert list(app.views) == ["trips", "vendors"] and app.sheet == "trips"
        assert [s.kind for s in app.workspace.steps("trips")] == ["filter"]
        assert app.workspace.table_steps("trips")[0].params["title"] == "CMT trips"
        assert toasts(app, "Opened 2 sheets and 1 step from trips.sweet")
        assert app._unsaved() == []
        app.workspace.edit_steps([])  # (Its steps can be edited: the base came along)
        assert app.workspace.shape[0] == N
        assert app._unsaved() == ["[b]trips[/b] · changed since it was saved"]
        await pilot.press("w")
        await settle(pilot)
        assert "A .sweet file keeps every sheet" in str(app.screen.query_one("Label").render())
        await answer_prompt(pilot, str(tmp_path / "again.sweet"))
        assert toasts(app, "Saved 2 sheets to")
        assert app._unsaved() == []
    again = Workspace.open(tmp_path / "again.sweet")
    assert again.sheet_names == ["trips", "vendors"] and again.df.height == N
