"""Pilot tests for the SQL editor (`Q`) in the viewer (sweet.ui.viewer.sql_editor)."""

import polars as pl
import pytest
from textual.widgets import TextArea

from sweet.core.pipeline import Pipeline
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.sql_editor import SqlEditor

from .test_viewer import SIZE, settle, toasts


@pytest.fixture
def shop(tmp_path):
    orders = tmp_path / "orders.csv"
    pl.DataFrame(
        {
            "order": [1, 2, 3, 4, 5],
            "customer": ["ann", "bo", "ann", "cy", "bo"],
            "units": [5, 3, 2, 1, 4],
        }
    ).write_csv(orders)
    customers = tmp_path / "customers.csv"
    pl.DataFrame({"customer": ["ann", "bo", "cy"], "segment": ["retail", "trade", "retail"]}).write_csv(
        customers
    )
    return orders, customers


def text(app, selector: str) -> str:
    return str(app.screen.query_one(selector).render())


async def open_editor(app, pilot, query: str | None = None) -> SqlEditor:
    await pilot.press("Q")
    await settle(pilot, 0.2)
    editor = app.screen
    assert isinstance(editor, SqlEditor)
    if query is not None:
        area = editor.query_one("#sql-code", TextArea)
        area.load_text(query)
        area.move_cursor(area.document.end)
        await settle(pilot, 0.1)
    return editor


async def test_a_query_of_its_own_sheet_is_a_step(shop):
    app = ViewerApp([str(p) for p in shop])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        app.show_sheet("orders")
        await settle(pilot)
        editor = await open_editor(app, pilot)
        assert editor.query_one("#sql-code", TextArea).text == "select * from orders"
        assert text(app, "#sql-sheets") == "The sheets are tables: orders, customers"
        assert text(app, "#sql-makes") == "Reads orders: runs as a sql step of orders"
        await open_editor(app, pilot, "select customer, sum(units) as units from orders\n")
        app.screen.query_one("#sql-code", TextArea).insert("group by all order by customer")
        await settle(pilot, 0.1)
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.sheet == "orders" and app.screen_state()["sheets"] == ["orders", "customers"]
        [step] = app.workspace.steps("orders")
        assert step.kind == "sql" and step.params["table"] == "orders"
        assert app.workspace.df.rows() == [("ann", 7), ("bo", 7), ("cy", 1)]
        assert toasts(app, "the query, as a sql step · u undoes it")
        await pilot.press("u")
        await settle(pilot)
        assert app.workspace.steps("orders") == [] and app.workspace.df.height == 5


async def test_a_join_of_two_sheets_makes_a_sheet_that_replays(shop, tmp_path):
    app = ViewerApp([str(p) for p in shop])
    async with app.run_test(size=SIZE, notifications=True) as pilot:
        await settle(pilot)
        app.show_sheet("orders")
        await settle(pilot)
        sql = "select o.*, c.segment from orders o join customers c using (customer) order by 1"
        await open_editor(app, pilot, sql)
        assert text(app, "#sql-makes") == "Reads orders and customers: makes a new sheet"
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.sheet == "query" and app.workspace.steps("orders") == []
        assert app.grid.columns == ["order", "customer", "units", "segment"]
        assert app.workspace.df["segment"].to_list() == ["retail", "trade", "retail", "retail", "trade"]
        assert "SQL on orders, customers" in str(app.query_one("#topbar").render())
        assert toasts(app, "the rows of the query, as a new sheet · SQL on orders, customers")
        pipeline = Pipeline.from_yaml(app.workspace.pipeline("query").to_yaml())
        assert pipeline.run().equals(app.workspace.df)


async def test_tab_completes_sheets_and_columns(shop):
    app = ViewerApp([str(p) for p in shop])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.show_sheet("orders")
        await settle(pilot)
        editor = await open_editor(app, pilot, "select * from orders o join cu")
        area = editor.query_one("#sql-code", TextArea)
        assert text(app, "#sql-choices") == "Tab: customers"
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text == "select * from orders o join customers"
        area.insert(" c using (")
        await settle(pilot, 0.1)
        # (Both sheets' columns, and then the sheets; a keyword for a name is quoted)
        assert text(app, "#sql-choices") == 'Tab: "order"  customer  units  segment  orders  customers'
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text.endswith('using ("order"')
        assert '[b reverse]"order"[/]' in str(app.screen.query_one("#sql-choices").content)
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text.endswith("using (customer")
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text.endswith("using (units")
        area.insert(") where c.")
        await settle(pilot, 0.1)
        assert text(app, "#sql-choices") == "Tab: customer  segment"
        area.insert("se")
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text.endswith("where c.segment")
        area.insert(" = 'retail' gr")
        await settle(pilot, 0.1)
        assert text(app, "#sql-choices") == "Tab: group by  greatest"
        await pilot.press("tab")
        await settle(pilot, 0.1)
        assert area.text.endswith("'retail' group by")


async def test_a_query_that_fails_says_why_in_the_editor(shop):
    app = ViewerApp([str(p) for p in shop])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        editor = await open_editor(app, pilot, "select * from nowhere")
        assert text(app, "#sql-makes") == "Reads no sheet: makes a new sheet"
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert app.screen is editor
        error = text(app, "#sql-error")
        assert error == "There's no sheet nowhere (the sheets are orders, customers)"
        await pilot.press("escape")
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["orders", "customers"]
