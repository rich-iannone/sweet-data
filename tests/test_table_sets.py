"""Sets of tables a plugin reads (sweet.core.table_sets): a file a reader of tables reads
(`@plugin.reader(..., tables=True)`), or a URL a source reads (`@plugin.source`), opens as
a database does: a sheet per table, Query database over all of them in DuckDB, and
pipelines that read their table again."""

import json

import pytest

from sweet import Workspace
from sweet.core import plugins
from sweet.core.databases import database_format
from sweet.core.io import READERS
from sweet.core.pipeline import Pipeline
from sweet.core.sources import open_source, open_sources
from sweet.core.steps import NotExportable, Step, StepError
from sweet.core.table_sets import SOURCES, TableSet, _read_by, format_of

PAIRS = '''
"""A graph's nodes and edges, as JSON."""

import json

import polars as pl

from sweet import plugin


@plugin.reader("pairs", extensions=".pairs", tables=True)
def read_pairs(path):
    data = json.loads(open(path).read())
    return {name: pl.DataFrame(rows) for name, rows in data.items()}


@plugin.source("count")
def count(url):
    n = int(url.split("://")[1])
    return {"numbers": pl.LazyFrame({"n": list(range(n))}), "letters": pl.DataFrame({"s": ["a", "b"]})}


@plugin.source("picky", match=lambda url: url.endswith("/ok"))
def picky(url):
    return {"t": pl.DataFrame({"x": [1]})}


@plugin.source("odd")
def odd(url):
    kind = url.split("://")[1]
    return {"frame": pl.DataFrame({"x": [1]}), "empty": {}, "list": {"t": [1, 2]}}[kind]
'''


@pytest.fixture
def pairs(install_plugin):
    return install_plugin("sweet-pairs", {"sweet_pairs/__init__.py": PAIRS})


@pytest.fixture
def graph(tmp_path, pairs):
    path = tmp_path / "graph.pairs"
    path.write_text(json.dumps({
        "nodes": [{"id": i, "label": c} for i, c in enumerate("abc")],
        "edges": [{"source": 0, "target": 1}, {"source": 1, "target": 2}],
    }))  # fmt: skip
    return path


# -----------------------------------------------------------------------------
# Finding them
# -----------------------------------------------------------------------------


def test_the_formats_of_tables(graph, tmp_path):
    assert database_format(str(graph)) == format_of(str(graph)) == "pairs"
    assert database_format("count://3") == "count"
    assert database_format("picky://here/ok") == "picky"
    assert database_format("picky://here/no") is None  # (Not the source's: read as a file)
    assert database_format(str(tmp_path / "a.csv")) is None
    assert plugins.get("pairs").adds() == {
        "readers": ["pairs"], "sources": ["count", "picky", "odd"]
    }  # fmt: skip


def test_a_reader_of_tables_doesnt_read_one(graph):
    with pytest.raises(ValueError, match="is a pairs file, which holds several tables"):
        READERS.get("pairs").read(graph)


def test_a_sources_scheme_is_a_word():
    from sweet import plugin

    with pytest.raises(ValueError, match="lowercase word"):
        plugin.source("Not A Scheme")


# -----------------------------------------------------------------------------
# Opening them
# -----------------------------------------------------------------------------


def test_a_file_of_tables_opens_as_a_sheet_per_table(graph):
    nodes, edges = open_sources(str(graph))
    assert (nodes.name, edges.name) == ("nodes", "edges")
    assert edges.source == {"path": str(graph), "format": "pairs", "table": "edges"}
    assert nodes.frame["label"].to_list() == ["a", "b", "c"] and not nodes.lazy
    assert open_source(str(graph), table="edges").frame.height == 2
    with pytest.raises(ValueError, match=r"has 2 tables \(nodes, edges\): pick one"):
        open_source(str(graph))
    with pytest.raises(ValueError, match="has no table 'nope'"):
        open_source(str(graph), table="nope")


def test_a_sheets_edits_dont_reach_the_others(graph):
    db = TableSet(str(graph), "pairs")
    db.read("nodes")[0, "label"] = "z"
    assert db.read("nodes")["label"][0] == "a"


def test_a_url_opens_as_a_sheet_per_table(pairs):
    ws = Workspace()
    assert ws.read_sheets("count://3") == ["numbers", "letters"]
    assert ws._sources["numbers"]["uri"] == "count://3"
    assert ws._workbook.sheets["numbers"].is_lazy  # (A LazyFrame stays one)
    assert ws._workbook.sheets["numbers"].df["n"].to_list() == [0, 1, 2]
    assert TableSet("count://3", "count").name == "3"


def test_what_a_plugin_gives_is_checked(pairs):
    with pytest.raises(TypeError, match="The odd source gave a DataFrame, not a dict"):
        open_sources("odd://frame")
    with pytest.raises(ValueError, match="The odd source found no tables"):
        open_sources("odd://empty")
    with pytest.raises(TypeError, match="its table 't' as a list, not a Polars DataFrame"):
        open_sources("odd://list")


def test_query_database_runs_duckdb_over_the_tables(graph):
    ws = Workspace()
    ws.read(str(graph))
    sql = "SELECT e.*, n.label FROM edges e JOIN nodes n ON n.id = e.target"
    assert ws.query_database(sql) == "query"
    assert ws.df.rows() == [(0, 1, "b"), (1, 2, "c")]
    assert ws.pipeline().source == {"path": str(graph), "format": "pairs", "query": sql}
    with pytest.raises(ValueError, match="Only a single SELECT"):
        ws.query_database("DROP TABLE nodes")
    with pytest.raises(ValueError, match="nope"):
        ws.query_database("SELECT * FROM nope")


# -----------------------------------------------------------------------------
# Pipelines
# -----------------------------------------------------------------------------


def test_a_pipeline_reads_its_table_again(graph, tmp_path):
    ws = Workspace()
    ws.read(str(graph), table="edges")
    ws.apply_step(Step("filter", {"sql": "source > 0"}))
    pipeline = ws.pipeline()
    assert pipeline.to_dict()["requires"] == {"sweet-pairs": ">=0.1.0"}
    assert Pipeline.load(pipeline.save(tmp_path / "e.sweet.yaml")).run().rows() == [(1, 2)]
    script = pipeline.to_polars_script()
    assert 'sweet_pairs.read_pairs("' in script and '["edges"].lazy().collect()' in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].rows() == [(1, 2)]
    with pytest.raises(NotExportable, match="can't read a pairs source"):
        pipeline.to_r_script()


def test_a_query_pipeline_reads_the_tables_it_queries(graph):
    ws = Workspace()
    ws.read(str(graph), query="WITH n AS (SELECT * FROM nodes) SELECT * FROM n WHERE id > 0")
    script = ws.pipeline().to_polars_script()
    assert "con.register('nodes', " in script and "edges" not in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"]["label"].to_list() == ["b", "c"]


def test_the_tables_a_query_reads():
    assert _read_by("SELECT * FROM a JOIN b USING (k) JOIN a AS a2 USING (k)") == ["a", "b"]
    assert _read_by("WITH c AS (SELECT * FROM a) SELECT * FROM c, main.x") == ["a"]
    assert _read_by("SELECT * FROM (SELECT * FROM inner_one) WHERE k IN (SELECT k FROM b)") == [
        "inner_one", "b"
    ]  # fmt: skip


def test_a_url_pipelines_script_calls_the_source(pairs):
    ws = Workspace()
    ws.read("count://4", table="numbers")
    script = ws.pipeline().to_polars_script()
    assert 'df = sweet_pairs.count("count://4")["numbers"].lazy().collect()' in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"]["n"].to_list() == [0, 1, 2, 3]


def test_without_the_plugin_a_pipeline_says_what_to_install(graph, monkeypatch, tmp_path):
    ws = Workspace()
    ws.read(str(graph), table="nodes")
    saved = ws.pipeline().save(tmp_path / "n.sweet.yaml")
    monkeypatch.setenv("SWEET_PLUGINS", "0")
    plugins.reset()
    assert "pairs" not in READERS and "count" not in SOURCES
    with pytest.raises(StepError, match=r"needs the plugin pairs \(sweet-pairs\)"):
        Pipeline.load(saved)


# -----------------------------------------------------------------------------
# Workbooks
# -----------------------------------------------------------------------------


@pytest.fixture
def workbook(tmp_path):
    """q4.xlsx: two worksheets, and an empty one."""
    import polars as pl
    import xlsxwriter

    path = tmp_path / "q4.xlsx"
    with xlsxwriter.Workbook(path) as book:
        pl.DataFrame({"id": [1, 2], "total": [3.5, 4.0]}).write_excel(book, worksheet="Orders")
        pl.DataFrame({"id": [2], "reason": ["broken"]}).write_excel(book, worksheet="Returns")
        book.add_worksheet("Notes")
    return path


def test_a_workbook_opens_as_a_sheet_per_worksheet(workbook, tmp_path):
    import polars as pl

    orders, returns = open_sources(str(workbook))  # (Not the empty one)
    assert (orders.name, returns.name) == ("Orders", "Returns")
    assert returns.source == {"path": str(workbook), "format": "excel", "table": "Returns"}
    assert returns.frame.rows() == [(2, "broken")]
    # Read as one table, it's the first worksheet, unless another is named
    assert open_source(str(workbook)).source["table"] == "Orders"
    assert open_source(str(workbook), table="Returns").frame.height == 1
    ws = Workspace()
    ws.load(str(workbook))
    assert ws.current_sheet_name == "Orders"
    # (As a pipeline saved before, without its worksheet, reads it)
    assert Pipeline(source={"path": str(workbook), "format": "excel"}).run().height == 2
    # A workbook of one worksheet is named for the file, and its pipeline reads the first
    one = tmp_path / "jan.xlsx"
    pl.DataFrame({"x": [1]}).write_excel(one)
    (only,) = open_sources(str(one))
    assert only.name == "jan" and only.source == {"path": str(one), "format": "excel"}


def test_a_workbooks_pipeline_and_its_script_read_its_worksheet(workbook, tmp_path):
    ws = Workspace()
    ws.read(str(workbook), table="Returns")
    ws.apply_step(Step("filter", {"sql": "id = 2"}))
    pipeline = ws.pipeline()
    assert Pipeline.load(pipeline.save(tmp_path / "r.sweet.yaml")).run().rows() == [(2, "broken")]
    script = pipeline.to_polars_script()
    assert f'pl.read_excel("{workbook}", sheet_name="Returns")' in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].rows() == [(2, "broken")]


def test_query_runs_duckdb_over_a_workbooks_worksheets(workbook):
    ws = Workspace()
    ws.read(str(workbook))
    ws.query_database("SELECT r.reason, o.total FROM Returns r JOIN Orders o USING (id)")
    assert ws.df.rows() == [("broken", 4.0)]


async def test_the_viewer_opens_each_worksheet(workbook, monkeypatch):
    from sweet.ui.viewer import ViewerApp

    from .test_viewer import SIZE, settle

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    app = ViewerApp([str(workbook)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["sheets"] == ["Orders", "Returns"]
        assert "Opened 2 worksheets from q4.xlsx" in notes[0]


def test_a_command_reading_one_table_reads_the_first_worksheet(workbook):
    from click.testing import CliRunner

    from sweet import cli

    def sweet(*args):
        return CliRunner().invoke(cli.main, [str(a) for a in args])

    peeked = sweet("peek", workbook)
    assert peeked.exit_code == 0, peeked.output
    # (As the terminal's width, and the temporary folder's, wrap it)
    said = " ".join(peeked.output.split())
    assert "Orders in " in said
    assert "(the first of 2 worksheets: --table reads another)" in said
    assert "broken" in sweet("peek", workbook, "--table", "Returns").output
    assert "Dataset 'Orders'" in sweet("describe", workbook).output
    done = sweet("do", workbook, "filter id = 2", "--json")
    assert done.exit_code == 0, done.output
    assert json.loads(done.stdout)["rows"] == 1
