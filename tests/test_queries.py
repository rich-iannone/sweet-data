"""Tests for SQL over the sheets (sweet.core.queries, and Workspace.query)."""

import re

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from sweet import cli
from sweet.core.lesson import where
from sweet.core.pipeline import Pipeline
from sweet.core.policy import PolicyError
from sweet.core.queries import (
    complete,
    keeps_data,
    run,
    sheets_read,
    tables_read,
    with_tables,
)
from sweet.core.session import Session
from sweet.core.steps import NotExportable, Step, StepError
from sweet.core.table_steps import any_step
from sweet.core.workspace import OperationKind, Workspace

AGENT = "agent:test"
JOIN = "select o.*, c.segment from orders o join customers c using (customer) order by id"
SHEETS = ["orders", "customers", "my sheet"]


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """A workspace with orders (filtered to the positive amounts) and customers, read from
    files in the working directory by relative paths."""
    monkeypatch.chdir(tmp_path)
    orders = {"id": [1, 2, 3, 4], "customer": ["a", "b", "a", "c"], "amount": [10, -1, 5, 7]}
    pl.DataFrame(orders).write_csv("orders.csv")
    pl.DataFrame({"customer": ["a", "b", "c"], "segment": ["x", "y", "x"]}).write_csv(
        "customers.csv"
    )
    ws = Workspace()
    ws.load("orders.csv")
    ws.load("customers.csv")
    ws.switch("orders")
    ws.apply_step(any_step("filter amount > 0"))
    return ws


# -- what a query reads ---------------------------------------------------------------


@pytest.mark.parametrize(
    "sql,tables",
    [
        ("select * from Orders o join customers c using (customer)", ["Orders", "customers"]),
        ("with t as (select * from orders) select * from t, customers", ["orders", "customers"]),
        ("select * from orders where customer in (select customer from customers)",
         ["orders", "customers"]),  # fmt: skip
        ("select * from read_csv('a.csv') join orders using (x)", ["orders"]),
        ('select * from "my sheet"', ["my sheet"]),
        ("select 1", []),
        ("pivot orders on region using sum(units)", None),  # (It doesn't serialize)
        ("selec * from orders", None),
    ],
)
def test_the_tables_a_query_reads(sql, tables):
    assert tables_read(sql) == tables


@pytest.mark.parametrize(
    "sql,read",
    [
        ("SELECT * FROM ORDERS JOIN Customers USING (customer)", ["orders", "customers"]),
        ("select * from 'orders.csv'", []),  # (A file, not the sheet)
        ("with orders as (select 1) select * from orders", []),  # (Its own CTE)
        ("pivot orders on region using sum(units)", ["orders"]),  # (Each sheet it names)
        ("create table t as select * from customers; select * from t", ["customers"]),
    ],
)
def test_the_sheets_a_query_reads(sql, read):
    assert sheets_read(sql, SHEETS) == read


def test_a_query_runs_over_the_frames_without_sweets_columns():
    frames = {
        "a": pl.DataFrame({"k": [1, 2], "__sweet_row": [0, 1]}),
        "b": pl.LazyFrame({"k": [2, 3], "v": ["x", "y"]}),
    }
    out = run("select * from a join b using (k);", frames)
    assert out.columns == ["k", "v"] and out.rows() == [(2, "x")]
    assert run("create table t as select 5 as n; select n + 1 as n from t", {})["n"][0] == 6


@pytest.mark.parametrize(
    "sql,message",
    [
        ("select * from nowhere", "There's no sheet nowhere (the sheets are a, b)"),
        ("select nothing from a", 'Referenced column "nothing" not found'),
        ("create table t as select 1", "The query makes no rows: its last statement is"),
        ("select 1; set threads = 2", "The query makes no rows: its last statement is"),
        ("selec 1", "syntax error"),
    ],
)
def test_a_query_that_fails_says_why(sql, message):
    with pytest.raises(StepError, match=re.escape(message)):
        run(sql, {"a": pl.DataFrame({"k": [1]})}, sheets=["a", "b"])


def test_tables_go_into_a_querys_own_with():
    assert with_tables([("t", "SELECT 1")], "select * from t;") == (
        'WITH "t" AS (SELECT 1) select * from t'
    )
    assert with_tables([("t", "SELECT 1")], "with u as (select 2) select * from t, u") == (
        'WITH "t" AS (SELECT 1), u as (select 2) select * from t, u'
    )
    recursive = "-- Counting\nWITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n " \
        "WHERE i < 3) SELECT * FROM n, t"  # fmt: skip
    sql = with_tables([("t", "SELECT 10 AS ten")], recursive)
    assert sql.startswith('-- Counting\nWITH RECURSIVE "t" AS (SELECT 10 AS ten), n(i) AS')
    assert duckdb.sql(sql).fetchall() == [(1, 10), (2, 10), (3, 10)]
    assert with_tables([("w", "SELECT 1")], "without_x as y").startswith('WITH "w" AS')


def test_a_sql_steps_sql_keeps_its_querys_with():
    step = Step("sql", {"query": "with big as (select * from df where n > 1) select * from big",
                        "table": "df"})  # fmt: skip
    pipeline = Pipeline(source=None, schema={"n": "Int64"}, steps=[step])
    sql = pipeline.to_sql(source_ref="(SELECT * FROM range(4) t(n))")
    assert duckdb.sql(sql).fetchall() == [(2,), (3,)]


# -- in a workspace ---------------------------------------------------------------------


def test_a_query_of_the_active_sheet_is_a_step(shop):
    shop.query("select customer, sum(amount) as amount from orders group by all order by 1;")
    assert shop.current_sheet_name == "orders" and shop.sheet_names == ["orders", "customers"]
    step = shop.steps()[-1]
    assert step.kind == "sql" and step.params["table"] == "orders"
    assert step.params["query"].endswith("order by 1")  # (Without the semicolon)
    assert shop.df.rows() == [("a", 15), ("c", 7)]


def test_a_query_of_other_sheets_makes_a_sheet(shop):
    shop.query(JOIN)
    assert shop.current_sheet_name == "query" and len(shop.steps("orders")) == 1
    assert shop.df.rows() == [(1, "a", 10, "x"), (3, "a", 5, "x"), (4, "c", 7, "x")]
    load = shop.history()[-1]
    assert load.kind == OperationKind.LOAD and load.sheet == "query"
    assert load.metadata == {"query": JOIN, "sheets": ["orders", "customers"]}
    # (A query of the query's sheet is a step of it, and one that reads none a sheet too)
    shop.query("select segment, count(*) as n from query group by all")
    assert shop.current_sheet_name == "query" and shop.steps()[-1].kind == "sql"
    assert shop.query_sheets("select 1 as one") == "query_2" and shop.df.rows() == [(1,)]
    with pytest.raises(StepError, match="There's no sheet nowhere"):
        shop.query("select * from nowhere")
    assert shop.sheet_names == ["orders", "customers", "query", "query_2"]


def test_a_query_sheets_pipeline_replays_and_exports(shop, tmp_path):
    shop.query(JOIN)
    made = shop.df
    pipeline = Pipeline.from_yaml(shop.pipeline().to_yaml())
    sheets = pipeline.source["sheets"]
    assert pipeline.source["sql"] == JOIN and list(sheets) == ["orders", "customers"]
    assert sheets["orders"]["source"] == {"path": "orders.csv", "format": "csv"}
    assert [s["do"] for s in sheets["orders"]["steps"]] == ["filter amount > 0"]
    assert "name" not in sheets["orders"] and not keeps_data(pipeline.source)
    assert_frame_equal(pipeline.run(), made)
    # The SQL, each sheet a CTE of the query
    sql = pipeline.to_sql()
    assert '"orders" AS (WITH' in sql and "read_csv_auto('customers.csv')" in sql
    assert_frame_equal(duckdb.sql(sql).pl(), made)
    # The Polars script, each sheet made and registered in DuckDB
    script = pipeline.to_polars_script()
    assert "# The sheet orders" in script and "# orders, step 1: filter amount > 0" in script
    assert 'con.register("customers", df)' in script and "import duckdb" in script
    namespace = {}
    exec(script, namespace)
    assert_frame_equal(namespace["df"], made)
    # The marimo notebook and the R script
    notebook = pipeline.to_marimo()
    assert "df_0 = con.sql(" in notebook and "import duckdb" in notebook
    compile(notebook, "notebook.py", "exec")
    r = pipeline.to_r_script()
    assert "read_csv_auto('orders.csv')" in r and "dbGetQuery(con," in r


def test_sweet_run_reads_the_sheets_beside_the_pipeline(shop, tmp_path, monkeypatch):
    shop.query(JOIN)
    made = shop.df
    shop.save_pipeline(tmp_path / "joined.sweet.yaml")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # (Where orders.csv isn't)
    result = CliRunner().invoke(cli.main, ["run", "../joined.sweet.yaml", "-o", "out.csv"])
    assert result.exit_code == 0, result.output
    assert_frame_equal(pl.read_csv(elsewhere / "out.csv"), made)
    # A sheet that can't be made again says which
    (tmp_path / "customers.csv").unlink()
    result = CliRunner().invoke(cli.main, ["run", "../joined.sweet.yaml", "-o", "out.csv"])
    assert result.exit_code != 0 and "The sheet customers couldn't be made again" in result.output


def test_a_query_of_a_made_sheet_keeps_its_data(shop):
    shop.make_sheet(pl.DataFrame({"customer": ["a", "c"], "tier": [1, 2]}), "tiers")
    shop.query("select * from orders join tiers using (customer) order by id")
    pipeline = shop.pipeline()
    assert keeps_data(pipeline.source) and where(pipeline) == "SQL on orders, tiers"
    assert_frame_equal(Pipeline.from_yaml(pipeline.to_yaml()).run(), shop.df)
    assert duckdb.sql(pipeline.to_sql()).pl()["tier"].to_list() == [1, 1, 2]


def test_a_sheet_duckdb_cant_read_isnt_exported_to_sql(shop, tmp_path):
    pl.DataFrame({"customer": ["a"], "score": [9]}).write_ipc(tmp_path / "scores.arrow")
    shop.load(str(tmp_path / "scores.arrow"))
    shop.query("select * from orders join scores using (customer)")
    with pytest.raises(NotExportable, match=r"scores reads a file DuckDB doesn't \(ipc\)"):
        shop.pipeline().to_sql()
    assert "df = pl.read_ipc(" in shop.pipeline().to_polars_script()  # (Polars does)


# -- masks ----------------------------------------------------------------------------


@pytest.fixture
def masked(tmp_path):
    people = tmp_path / "people.csv"
    pl.DataFrame({"id": [1, 2], "ssn": ["123-45-6789", "987-65-4321"]}).write_csv(people)
    accounts = tmp_path / "accounts.csv"
    pl.DataFrame({"id": [1, 2], "balance": [10, 20]}).write_csv(accounts)
    session = Session()
    session.open(str(people))
    session.open(str(accounts))
    session.set_policy(mask="ssn", mode="auto")
    return session


def test_a_query_sheet_of_a_masked_column_is_masked(masked):
    masked.workspace.switch("people")
    # (One that doesn't mention it isn't)
    masked.workspace.query("select balance * 2 as twice from accounts")
    assert masked.frame_for("query", AGENT).collect()["twice"].to_list() == [20, 40]
    # One that does is, all of it (anything it makes could carry its values)
    masked.workspace.query("select a.balance, p.ssn as tax_id from people p join accounts a "
                           "using (id) order by 1")  # fmt: skip
    seen = masked.frame_for("query_2", AGENT).collect()
    assert seen["tax_id"].to_list() == ["•••", "•••"]
    assert {c: m.reason for c, m in masked.policy.masks.items() if c != "ssn"} == {
        "balance": "derived from a masked column",
        "tax_id": "derived from a masked column",
    }


def test_an_agent_cant_export_a_query_of_a_made_sheet_while_masked(masked, tmp_path):
    masked.create_sheet(rows=[{"id": 1, "ssn": "555-12-3456"}], name="made")
    masked.workspace.query("select * from made join accounts using (id)")
    with pytest.raises(PolicyError, match="query read sheets made in Sweet"):
        masked.export(str(tmp_path / "q.sweet.yaml"), what="pipeline", author=AGENT)
    masked.export(str(tmp_path / "q.sql"), what="dbt", author=AGENT)
    masked.export(str(tmp_path / "q.sweet.yaml"), what="pipeline")  # (The person may)
    # (A query of files keeps no data, so its pipeline may go)
    masked.workspace.query("select * from people join accounts using (id)")
    masked.export(str(tmp_path / "f.sweet.yaml"), what="pipeline", author=AGENT)
    assert "555-12-3456" not in (tmp_path / "f.sweet.yaml").read_text()


# -- completion -------------------------------------------------------------------------

TABLES = {
    "orders": ["id", "customer", "order"],
    "customers": ["customer", "segment"],
    "my sheet": ["a b"],
}


def choices(text: str, cursor: int | None = None) -> list[str]:
    cursor = len(text) if cursor is None else cursor
    return complete(text, cursor, TABLES, sheet="orders").choices


@pytest.mark.parametrize(
    "text,expected",
    [
        # The sheets after FROM, JOIN, or a comma between tables (quoted where they need it)
        ("select * from ", ["orders", "customers", '"my sheet"']),
        ("select * from orders o, cu", ["customers"]),
        ('select * from "my', ['"my sheet"']),
        # Keywords further along FROM, in the case they're typed in
        ("select * from orders wh", ["where", "when"]),
        ("SELECT * FR", ["FROM"]),
        # The columns of the sheet it's run on, before the query names one
        ("select cu", ["customer", "customers", "current_date"]),
        # Those of the sheets it names, then the sheets
        ("select x from customers where ", ["customer", "segment", "orders", "customers",
                                            '"my sheet"']),  # fmt: skip
        # A sheet's (or its alias's) columns, after a dot
        ("select * from orders as o join customers c on o.customer = c.", ["customer", "segment"]),
        ("select * from orders o where o.", ["id", "customer", '"order"']),
        # Nothing in a string or a comment, or after a name with nothing typed
        ("select * from orders where customer = 'cu", []),
        ("-- sel", []),
        ("/* x */ sel", ["select"]),
        ("select customer ", []),
    ],
)
def test_completion(text, expected):
    assert choices(text) == expected


def test_completion_is_of_the_word_before_the_cursor():
    text = "select  from orders"
    found = complete(text, 7, TABLES)
    assert (found.start, found.end) == (7, 7) and found.choices[:3] == ["id", "customer", '"order"']
    found = complete('select "cu', 10, TABLES, sheet="customers")
    assert (found.start, found.choices) == (7, ["customer", "customers"])
    assert complete("", 0, TABLES).choices == ["orders", "customers", '"my sheet"']
