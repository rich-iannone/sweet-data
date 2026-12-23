"""Tests for databases: DuckDB and SQLite files (and connection strings) opened as sheets."""

import datetime as dt
import sqlite3
import threading

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from sweet import cli
from sweet.core import databases
from sweet.core.databases import SELECT_ONLY, connect, database_format, redact
from sweet.core.pipeline import Pipeline
from sweet.core.session import Session
from sweet.core.sources import is_database, open_source, open_sources
from sweet.core.steps import Step
from sweet.core.workspace import Workspace


@pytest.fixture
def shop_duckdb(tmp_path):
    """customers and orders, a view over orders, and a table in another schema."""
    path = tmp_path / "shop.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE customers AS SELECT range AS id, 'c' || range AS name FROM range(5)")
    con.execute(
        "CREATE TABLE orders AS SELECT range AS id, range % 5 AS customer_id, "
        "range * 1.5 AS amount, DATE '2026-01-01' + range::INT AS day FROM range(1000)"
    )
    con.execute("CREATE VIEW big_orders AS SELECT * FROM orders WHERE amount >= 1000")
    con.execute("CREATE SCHEMA staging")
    con.execute("CREATE TABLE staging.events AS SELECT range AS seq FROM range(3)")
    con.close()
    return path


@pytest.fixture
def shop_sqlite(tmp_path):
    """A table of every kind of column, and a view."""
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL, made DATE, "
        "sold DATETIME, active BOOLEAN, misc, data BLOB, empty INTEGER)"
    )
    con.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        [
            (1, "pen", 1.5, "2026-01-02", "2026-01-02 10:30:00", 1, 7, b"\x00"),
            (2, "ink", 3, "2026-02-03", "2026-02-03T11:00:00", 0, "seven", None),
            (3, None, None, None, None, None, None, b"\x01"),
        ],
    )
    con.execute("CREATE VIEW cheap AS SELECT id, name FROM items WHERE price < 2")
    con.commit()
    con.close()
    return path


def failing(monkeypatch, broken: str) -> None:
    """Make reading DuckDB table `broken` fail."""
    read = databases.DuckDB.read

    def read_or_fail(self, table=None, **kw):
        if table == broken:
            raise ValueError("broken")
        return read(self, table, **kw)

    monkeypatch.setattr(databases.DuckDB, "read", read_or_fail)


# -- connecting -------------------------------------------------------------------------


class TestDatabaseFormat:
    def test_extensions_and_schemes(self, tmp_path):
        assert database_format("a.duckdb") == database_format("a.DDB") == "duckdb"
        assert database_format("a.sqlite") == database_format("a.sqlite3") == "sqlite"
        assert database_format("postgresql://u@h/db") == database_format("postgres://h/db")
        assert database_format("postgres://h/db") == "postgres"
        assert database_format("mysql://h/db") == "mysql"
        assert database_format("sqlite:///a.db") == "sqlite"
        assert database_format("a.csv") is None and database_format("s3://b/a.parquet") is None

    def test_a_db_file_says_which_kind_it_is(self, tmp_path, shop_duckdb, shop_sqlite):
        duck, lite = tmp_path / "duck.db", tmp_path / "lite.db"
        duck.write_bytes(shop_duckdb.read_bytes())
        lite.write_bytes(shop_sqlite.read_bytes())
        assert database_format(str(duck)) == "duckdb"
        assert database_format(str(lite)) == "sqlite"
        assert connect(str(duck)).tables()[0] == "customers"
        assert connect(str(lite)).tables() == ["items", "cheap"]

    def test_views_are_known_from_tables(self, shop_duckdb, shop_sqlite):
        assert connect(str(shop_duckdb)).views() == {"big_orders"}
        assert connect(str(shop_sqlite)).views() == {"cheap"}
        ws = Workspace()
        ws.read_sheets(str(shop_sqlite))
        assert not ws.is_view("items") and ws.is_view("cheap")
        ws = Workspace()
        ws.read_sheets(str(shop_sqlite), table="cheap")
        assert ws.is_view()

    def test_is_database(self, shop_duckdb):
        assert is_database(str(shop_duckdb)) and is_database("postgres://h/db")
        assert not is_database("-") and not is_database("data/*.duckdb")
        assert not is_database("a.parquet")

    def test_missing_and_bad_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            connect(str(tmp_path / "nope.duckdb"))
        bad = tmp_path / "bad.sqlite"
        bad.write_text("not a database at all, just text that goes on for a while")
        with pytest.raises(ValueError, match="isn't a SQLite or DuckDB database"):
            connect(str(bad))
        with pytest.raises(ValueError, match="isn't a database"):
            connect("a.csv")

    def test_url_paths(self, shop_sqlite, shop_duckdb, monkeypatch):
        db = connect(f"sqlite:///{shop_sqlite}")  # (Four slashes: an absolute path)
        assert db.path == shop_sqlite and db.tables() == ["items", "cheap"]
        monkeypatch.chdir(shop_duckdb.parent)
        db = connect("duckdb:///shop.duckdb")  # (Three: relative)
        assert db.name == "shop" and db.source("orders")["path"] == "shop.duckdb"

    def test_passwords_are_redacted(self):
        assert redact("postgres://ann:s3cr@t@host/db") == "postgres://ann:***@host/db"
        assert redact("host=h password=hunter2 user=u") == "host=h password=*** user=u"
        assert redact("postgres://host/db") == "postgres://host/db"

    def test_a_server_that_isnt_there(self, monkeypatch):
        statements = []

        class Refusing:
            def execute(self, sql):
                statements.append(sql)
                if sql.startswith("ATTACH"):
                    raise duckdb.IOException(f"Unable to connect: {sql}")

        # (Without the postgres extension, or a server: errors mustn't quote the password)
        monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: Refusing())
        with pytest.raises(ValueError) as error:
            connect("postgresql://ann:hunter2@127.0.0.1:1/db")
        assert "hunter2" not in str(error.value) and "ann:***@" in str(error.value)
        assert statements[:2] == ["INSTALL postgres", "LOAD postgres"]
        assert "(TYPE postgres, READ_ONLY)" in statements[2]


# -- DuckDB -----------------------------------------------------------------------------


class TestDuckDB:
    def test_tables_then_other_schemas_then_views(self, shop_duckdb):
        assert connect(str(shop_duckdb)).tables() == [
            "customers",
            "orders",
            "staging.events",
            "big_orders",
        ]

    def test_read_eager_and_lazy(self, shop_duckdb):
        db = connect(str(shop_duckdb))
        eager = db.read("orders")
        assert eager.shape == (1000, 4) and eager.schema["day"] == pl.Date
        lazy = db.read("orders", lazy=True)
        assert isinstance(lazy, pl.LazyFrame) and lazy.collect_schema() == eager.schema
        assert_frame_equal(lazy.collect(), eager)
        window = lazy.with_row_index("i").slice(990, 20).collect(engine="streaming")
        assert window["id"].to_list() == list(range(990, 1000))
        picked = lazy.filter(pl.col("customer_id") == 3).select("amount").collect()
        assert picked.height == 200 and picked.columns == ["amount"]
        assert db.read("staging.events")["seq"].to_list() == [0, 1, 2]

    def test_lazy_scans_run_at_once(self, shop_duckdb):
        lazy = connect(str(shop_duckdb)).read("orders", lazy=True)
        errors = []

        def scan(i):
            try:
                for _ in range(5):
                    rows = lazy.slice(i * 100, 10).collect(engine="streaming")
                    assert rows["id"][0] == i * 100
                    assert lazy.select(pl.len()).collect().item() == 1000
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=scan, args=(i,)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []

    def test_queries(self, shop_duckdb):
        db = connect(str(shop_duckdb))
        sql = (
            "SELECT o.id, c.id, c.name FROM orders o JOIN customers c ON c.id = o.customer_id "
            "WHERE o.id < 3 ORDER BY o.id;  -- the first three"
        )
        df = db.read(query=sql)
        assert df.columns == ["id", "id_1", "name"]  # (Duplicate names are told apart)
        assert df["name"].to_list() == ["c0", "c1", "c2"]
        assert db.read(query="FROM orders LIMIT 2", lazy=True).collect().height == 2

    def test_sums_are_whole_numbers(self, shop_duckdb):
        # (DuckDB sums BIGINTs as HUGEINTs, which Arrow carries as a decimal with no places)
        sql = "SELECT sum(id) AS total, 1.5::DECIMAL(4, 1) AS d FROM orders"
        db = connect(str(shop_duckdb))
        expected = pl.Schema({"total": pl.Int128, "d": pl.Decimal(4, 1)})
        assert db.read(query=sql).schema == expected
        lazy = db.read(query=sql, lazy=True)
        assert lazy.collect_schema() == expected and lazy.collect()["total"][0] == 499_500
        ws = Workspace()
        ws.read(str(shop_duckdb), query=sql)
        scope = {}
        exec(compile(ws.pipeline().to_polars_script(), "pipeline.py", "exec"), scope)
        assert scope["df"].schema == expected

    @pytest.mark.parametrize(
        "sql",
        [
            "DELETE FROM orders",
            "CREATE TABLE x AS SELECT 1",
            "SELECT 1; SELECT 2",
            "PRAGMA database_size",
            "ATTACH 'other.duckdb'",
            "COPY orders TO 'out.csv'",
        ],
    )
    def test_only_a_select(self, shop_duckdb, sql):
        with pytest.raises(ValueError, match=SELECT_ONLY):
            connect(str(shop_duckdb)).read(query=sql)

    def test_errors(self, shop_duckdb):
        db = connect(str(shop_duckdb))
        with pytest.raises(ValueError, match="has no table 'nope'.*customers, orders"):
            db.read("nope")
        with pytest.raises(ValueError, match="nope"):
            db.read(query="SELECT * FROM nope")

    def test_files_open_read_only(self, shop_duckdb):
        db = connect(str(shop_duckdb))
        db.read("orders")
        db.close()
        assert db.read("customers").height == 5  # (It reconnects)
        with duckdb.connect(str(shop_duckdb), read_only=True) as other:
            assert other.execute("SELECT count(*) FROM orders").fetchone() == (1000,)


# -- SQLite -----------------------------------------------------------------------------


class TestSQLite:
    def test_types_come_from_declared_types_and_values(self, shop_sqlite):
        df = connect(str(shop_sqlite)).read("items")
        assert dict(df.schema) == {
            "id": pl.Int64,
            "name": pl.String,
            "price": pl.Float64,
            "made": pl.Date,
            "sold": pl.Datetime("us"),
            "active": pl.Boolean,
            "misc": pl.String,  # (A number and a word)
            "data": pl.Binary,
            "empty": pl.Int64,  # (No values: its declared type)
        }
        assert df["price"].to_list() == [1.5, 3.0, None]
        assert df["made"][0] == dt.date(2026, 1, 2)
        assert df["sold"].to_list()[:2] == [
            dt.datetime(2026, 1, 2, 10, 30),
            dt.datetime(2026, 2, 3, 11, 0),
        ]
        assert df["active"].to_list() == [True, False, None]
        assert df["misc"].to_list() == ["7", "seven", None]

    def test_tables_and_views(self, shop_sqlite):
        db = connect(str(shop_sqlite))
        assert db.tables() == ["items", "cheap"]
        assert db.read("cheap")["name"].to_list() == ["pen"]

    def test_lazy_reads_what_it_needs(self, tmp_path):
        path = tmp_path / "big.sqlite"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE t (n INTEGER, s TEXT)")
        con.executemany("INSERT INTO t VALUES (?, ?)", ((i, f"s{i % 7}") for i in range(20_000)))
        con.commit()
        con.close()
        db = connect(str(path))
        lazy = db.read("t", lazy=True)
        assert lazy.collect_schema() == pl.Schema({"n": pl.Int64, "s": pl.String})
        window = lazy.slice(15_000, 5).collect(engine="streaming")
        assert window["n"].to_list() == list(range(15_000, 15_005))
        assert lazy.filter(pl.col("s") == "s3").select(pl.len()).collect().item() == 2857
        assert_frame_equal(lazy.collect(), db.read("t"))

    def test_lazy_types_past_the_sample(self, tmp_path, monkeypatch):
        monkeypatch.setattr(databases, "SAMPLE_ROWS", 3)
        path = tmp_path / "mixed.sqlite"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE t (v)")
        con.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,), ("four",)])
        con.commit()
        con.close()
        db = connect(str(path))
        with pytest.raises(Exception, match="--eager"):
            db.read("t", lazy=True).collect()
        assert db.read("t")["v"].to_list() == ["1", "2", "3", "four"]

    def test_queries(self, shop_sqlite):
        db = connect(str(shop_sqlite))
        df = db.read(query="-- priced\nSELECT a.id, b.id FROM items a JOIN items b USING (id);")
        assert df.height == 3 and len(set(df.columns)) == 2
        lazy = db.read(query="WITH x AS (SELECT price FROM items) SELECT * FROM x", lazy=True)
        assert lazy.collect()["price"].to_list() == [1.5, 3.0, None]

    @pytest.mark.parametrize(
        "sql",
        [
            "DELETE FROM items",
            "UPDATE items SET name = 'x'",
            "DROP TABLE items",
            "PRAGMA table_info(items)",
            "ATTACH 'other.db' AS other",
            "SELECT 1; DROP TABLE items",
        ],
    )
    def test_only_a_select(self, shop_sqlite, sql):
        db = connect(str(shop_sqlite))
        with pytest.raises(ValueError):
            db.read(query=sql)
        assert db.read("items").height == 3

    def test_queries_run_where_only_reads_are_allowed(self, shop_sqlite):
        db = connect(str(shop_sqlite))
        with pytest.raises(ValueError):
            db.read(query="WITH d AS (SELECT 1) DELETE FROM items")
        con = db._connect(guard=True)
        for sql in ("DELETE FROM items", "CREATE TEMP TABLE t (a)", "PRAGMA journal_mode"):
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                con.execute(sql)
        con.close()


# -- opening as sheets ------------------------------------------------------------------


class TestOpening:
    def test_a_sheet_per_table(self, shop_duckdb):
        opened = open_sources(str(shop_duckdb))
        assert [o.name for o in opened] == ["customers", "orders", "staging.events", "big_orders"]
        assert opened[1].source == {"path": str(shop_duckdb), "format": "duckdb", "table": "orders"}
        assert not opened[0].lazy  # (A small file is read into memory)
        assert all(o.lazy for o in open_sources(str(shop_duckdb), lazy=True))
        assert open_sources(str(shop_duckdb), eager_threshold=0)[0].lazy

    def test_one_table(self, shop_duckdb, shop_sqlite):
        (opened,) = open_sources(str(shop_duckdb), table="orders")
        assert opened.frame.height == 1000
        assert open_source(str(shop_sqlite), table="cheap").frame.height == 1
        with pytest.raises(ValueError, match="has 4 tables .*pick one"):
            open_source(str(shop_duckdb))

    def test_unreadable_tables_are_skipped(self, shop_duckdb, monkeypatch):
        failing(monkeypatch, "orders")
        skipped = {}
        opened = open_sources(str(shop_duckdb), on_skip=lambda t, e: skipped.update({t: str(e)}))
        assert "orders" not in [o.name for o in opened] and skipped == {"orders": "broken"}
        with pytest.raises(ValueError, match="broken"):
            open_sources(str(shop_duckdb))

    def test_no_tables(self, tmp_path):
        path = tmp_path / "empty.duckdb"
        duckdb.connect(str(path)).close()
        with pytest.raises(ValueError, match="has no tables"):
            open_sources(str(path))


class TestWorkspace:
    def test_read_sheets(self, shop_duckdb):
        ws = Workspace()
        names = ws.read_sheets(str(shop_duckdb))
        assert names == ["customers", "orders", "staging.events", "big_orders"]
        assert ws.current_sheet_name == "customers"
        assert ws._sources["orders"]["table"] == "orders"
        # A second copy gets new names
        assert ws.read_sheets(str(shop_duckdb), table="orders", name="o") == ["o"]

    def test_query_database(self, shop_duckdb, tmp_path):
        ws = Workspace()
        ws.read(str(shop_duckdb))
        name = ws.query_database("SELECT customer_id, sum(amount) AS total FROM orders GROUP BY 1")
        assert name == "query" and ws.current_sheet_name == "query"
        assert ws.df.height == 5
        assert ws._sources["query"]["query"].startswith("SELECT customer_id")
        csv = tmp_path / "a.csv"
        csv.write_text("a\n1\n")
        ws.read(str(csv))
        with pytest.raises(ValueError, match="isn't from a database"):
            ws.query_database("SELECT 1")


    def test_load_takes_what_the_cli_does(self, shop_duckdb, tmp_path):
        """A bare database path, and a glob, were "Cannot detect format" and "File not
        found", and a database with no table= DuckDB's own error."""
        ws = Workspace().load(str(shop_duckdb), table="orders")
        assert ws.current_sheet_name == "orders" and ws.shape == (1000, 4)
        assert not ws._workbook.sheets["orders"].is_lazy  # (In memory, as load reads)
        assert ws._sources["orders"]["table"] == "orders"
        ws.load(f"duckdb:///{shop_duckdb}", query="SELECT count(*) AS n FROM orders")
        assert ws.current_sheet_name == "orders"  # (The first one loaded stays current)
        assert ws._workbook.sheets["query"].df.item() == 1000
        for target in (str(shop_duckdb), f"duckdb:///{shop_duckdb}"):
            with pytest.raises(ValueError, match=r"has 4 tables \(customers, .*pass table="):
                Workspace().load(target)
        for i in range(2):
            pl.DataFrame({"x": [i, i]}).write_csv(tmp_path / f"part{i}.csv")
        ws = Workspace().load(str(tmp_path / "part*.csv"))
        assert ws.df["x"].to_list() == [0, 0, 1, 1]
        with pytest.raises(FileNotFoundError, match="No files match"):
            Workspace().load(str(tmp_path / "none*.csv"))


class TestPipelines:
    def test_save_and_replay(self, shop_duckdb, tmp_path):
        ws = Workspace()
        ws.read(str(shop_duckdb), table="orders")
        ws.apply_step(Step("filter", {"sql": "customer_id = 2"}))
        pipeline = ws.pipeline()
        assert pipeline.source == {"path": str(shop_duckdb), "format": "duckdb", "table": "orders"}
        path = pipeline.save(tmp_path / "orders.sweet.yaml")
        again = Pipeline.load(path)
        assert again.run().height == 200
        result = CliRunner().invoke(cli.main, ["run", str(path)], catch_exceptions=False)
        assert result.exit_code == 0 and "200 rows" in result.output

    def test_exports(self, shop_duckdb, shop_sqlite):
        for path, table in ((shop_duckdb, "orders"), (shop_sqlite, "items")):
            ws = Workspace()
            ws.read(str(path), table=table)
            ws.apply_step(Step("filter", {"sql": "id > 1"}))
            pipeline = ws.pipeline()
            script = pipeline.to_polars_script()
            scope = {}
            exec(compile(script, "pipeline.py", "exec"), scope)
            assert scope["df"].height == ws.df.height
            assert "sweet_table" in pipeline.to_dbt_sources()
            assert "df_0 = " in pipeline.to_marimo()
        sql = pipeline.to_sql()
        assert f"sqlite_scan('{shop_sqlite}', 'items')" in sql
        duck = Workspace()
        duck.read(str(shop_duckdb), table="orders")
        duck.apply_step(Step("filter", {"sql": "id < 10"}))
        with duckdb.connect(str(shop_duckdb), read_only=True) as con:
            assert con.sql(duck.pipeline().to_sql()).fetchall() == duck.df.rows()

    def test_query_pipelines(self, shop_sqlite):
        ws = Workspace()
        ws.read(str(shop_sqlite), query="SELECT id, price FROM items")
        pipeline = ws.pipeline()
        assert pipeline.source["query"] == "SELECT id, price FROM items"
        assert pipeline.run().columns == ["id", "price"]
        assert pipeline._sql_source_ref() == '"input"'  # (SQLite's SQL isn't DuckDB's)

    def test_a_redacted_source_needs_the_connection_string(self, tmp_path):
        pipeline = Pipeline(source={"uri": "postgres://ann:***@h/db", "format": "postgres"})
        path = pipeline.save(tmp_path / "p.sweet.yaml")
        result = CliRunner().invoke(cli.main, ["run", str(path)])
        assert result.exit_code != 0 and "--input" in result.output


def test_session_open(shop_duckdb, monkeypatch):
    session = Session(Workspace())
    result = session.open(str(shop_duckdb))
    assert result["opened"] == ["customers", "orders", "staging.events", "big_orders"]
    assert "skipped" not in result
    assert "opened" not in session.open(str(shop_duckdb), table="orders")
    failing(monkeypatch, "customers")
    assert session.open(str(shop_duckdb))["skipped"] == {"customers": "broken"}


# -- the viewer -------------------------------------------------------------------------


async def test_viewer_opens_tables_as_sheets_and_queries(shop_duckdb, monkeypatch):
    from textual.command import CommandPalette

    from sweet.ui.viewer import ViewerApp
    from sweet.ui.viewer.panels import PromptScreen

    from .test_viewer import SIZE, answer_prompt, settle

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    app = ViewerApp([str(shop_duckdb)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["sheets"] == [
            "customers",
            "orders",
            "staging.events",
            "big_orders",
        ]
        assert app.sheet == "customers" and not app.query_one("#sheets").has_class("hidden")
        assert "Opened 4 tables from shop.duckdb" in notes[0]
        assert "shop.duckdb" in str(app.query_one("#topbar").render())
        labels = [tab.label_text for tab in app.query_one("#sheets").query("Tab")]
        assert labels == ["customers", "orders", "staging.events", "big_orders (view)"]
        app.show_sheet("big_orders")
        await settle(pilot)
        assert "a view in " in str(app.query_one("#topbar").render())

        app.show_sheet("orders")
        await settle(pilot)
        app.run_command("file.query")
        await settle(pilot)
        assert isinstance(app.screen, PromptScreen)
        assert app.screen.query_one("Input").value == 'SELECT * FROM "orders"'
        await answer_prompt(pilot, "SELECT customer_id, count(*) AS n FROM orders GROUP BY 1")
        assert app.sheet == "query" and app.view.known_row_count == 5
        assert "SQL on" in str(app.query_one("#topbar").render())

        # The command is in the palette (whose help text once broke it: "Find… [/]")
        await pilot.press("ctrl+p")
        await pilot.press(*"query")
        await settle(pilot)
        assert isinstance(app.screen, CommandPalette)
        options = app.screen.query_one("CommandList")
        prompts = [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]
        assert any("Query database…" in p for p in prompts)
        await pilot.press("escape", "escape")
        await settle(pilot)

        # A bad query: an error, and no new sheet
        app.run_command("file.query")
        await settle(pilot)
        await answer_prompt(pilot, "DROP TABLE orders")
        assert "Query failed: Only a single SELECT" in notes[-1]
        assert len(app.views) == 5


async def test_viewer_query_needs_a_database(tmp_path, monkeypatch):
    from sweet.ui.viewer import ViewerApp

    from .test_viewer import SIZE, settle

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    path = tmp_path / "a.csv"
    path.write_text("a\n1\n")
    app = ViewerApp([str(path)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.run_command("file.query")
        await settle(pilot)
        assert "isn't from a database" in notes[-1]


async def test_viewer_opens_a_database_from_the_palette(shop_duckdb, tmp_path, monkeypatch):
    from sweet.ui.viewer import ViewerApp
    from sweet.ui.viewer import app as viewer_app
    from sweet.ui.viewer.panels import PromptScreen

    from .test_viewer import SIZE, answer_prompt, settle

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    # A server (here, the DuckDB file standing in for one) is opened off the UI thread
    asked = []

    def server(target, **kw):
        asked.append(target)
        if "down" in target:
            raise ValueError(f"Can't reach {target}")
        return open_sources(str(shop_duckdb), **kw)

    monkeypatch.setattr(viewer_app, "open_sources", server)
    app = ViewerApp([])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.run_command("file.database")  # (With no data open, too)
        await settle(pilot)
        assert isinstance(app.screen, PromptScreen)
        await answer_prompt(pilot, "postgres://ana:s3cret@db.example.com/shop")
        await settle(pilot)
        assert asked == ["postgres://ana:s3cret@db.example.com/shop"]
        assert app.screen_state()["sheets"] == [
            "customers",
            "orders",
            "staging.events",
            "big_orders",
        ]
        assert notes[0] == "Connecting to postgres://ana:***@db.example.com/shop…"
        assert "Opened 4 tables from shop.duckdb" in notes[-1]

        # A server that can't be reached: an error, without the password
        app.run_command("file.database")
        await settle(pilot)
        await answer_prompt(pilot, "mysql://ana:s3cret@down.example.com/shop")
        await settle(pilot)
        assert notes[-1].startswith("Couldn't connect to mysql://ana:***@down.example.com/shop")
        assert all("s3cret" not in note for note in notes)
        assert len(app.views) == 4

        # A file opens as `sweet` opens it; anything else isn't a database
        app.run_command("file.database")
        await settle(pilot)
        await answer_prompt(pilot, str(tmp_path / "notes.txt"))
        assert "notes.txt isn't a database" in notes[-1]
        sqlite = tmp_path / "small.sqlite"
        con = sqlite3.connect(sqlite)
        con.execute("CREATE TABLE things (id INTEGER)")
        con.execute("INSERT INTO things VALUES (1), (2)")
        con.commit()
        con.close()
        app.run_command("file.database")
        await settle(pilot)
        await answer_prompt(pilot, str(sqlite))
        assert app.sheet == "things" and app.view.known_row_count == 2
        assert len(asked) == 2  # (Not opened as a server)


async def test_viewer_hides_passwords_when_a_server_fails(monkeypatch):
    from sweet.core import sources
    from sweet.ui.viewer import ViewerApp

    from .test_viewer import SIZE, settle

    def refuse(target, **kw):
        raise ValueError(f"Connection to {target} refused")

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    monkeypatch.setattr(sources, "open_sources", refuse)  # (What `read_sheets` calls)
    app = ViewerApp(["postgres://ana:s3cret@db.example.com/shop"])  # As `sweet --db` opens it
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert not app.views
        assert notes[-1].startswith("Couldn't open postgres://ana:***@db.example.com/shop")
        assert all("s3cret" not in note for note in notes)
