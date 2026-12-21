"""Tests of sweet-edgecase's readers of graphs' files, its source of EdgeCase's datasets, and
its panel (Graph)."""

import polars as pl
import pytest

ec = pytest.importorskip("edgecase")
pytest.importorskip("vl_convert")

import sweet_edgecase  # noqa: E402
from sweet import Workspace, plugin  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def families(tmp_path_factory):
    """The Florentine families' marriages, as a file of each format."""
    graph = ec.florentine_families()
    where = tmp_path_factory.mktemp("graphs")
    paths = {}
    for fmt, ext in (("graphml", "graphml"), ("gexf", "gexf"), ("gml", "gml"), ("dot", "gv")):
        paths[fmt] = where / f"families.{ext}"
        getattr(ec.io, f"to_{fmt}")(graph, paths[fmt])
    return paths


def sheets(target):
    ws = Workspace()
    names = ws.read_sheets(str(target))
    return ws, {name: ws._workbook.sheets[name].df for name in names}


def panel(ws, name, *, column=None, row=0, frame=None):
    """The panel drawn on the sheet `name`, the cursor on `column` of its `row`."""
    frame = ws._workbook.sheets[name].df if frame is None else frame
    linked = {t: ws._workbook.sheets[s].df for t, s in ws.linked_sheets(name).items()}
    return sweet_edgecase.graph(plugin.PanelData(
        frame, sheet=name, column=column, row=frame.row(row, named=True) if row is not None
        else None, source=ws._sources[name], linked=linked,
    ))  # fmt: skip


# -- Reading --------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["graphml", "gexf", "gml", "dot"])
def test_a_graphs_file_opens_as_its_nodes_and_edges(families, fmt):
    ws, tables = sheets(families[fmt])
    assert list(tables) == ["nodes", "edges"]
    nodes, edges = tables["nodes"], tables["edges"]
    assert nodes.columns == ["id", "label", "degree"]  # (Not "type": no node has one)
    assert edges.columns == ["id", "source", "target", "rel"]
    assert nodes.height == 15 and edges.height == 20
    assert nodes.filter(pl.col("label") == "Medici")["degree"].item() == 6
    assert ws.linked_sheets("nodes") == {"edges": "edges"}
    assert ws._sources["edges"]["format"] == fmt


def test_a_script_reads_the_graphs_table_again(families):
    ws = Workspace()
    ws.read(str(families["graphml"]), table="edges")
    ws.do("filter rel == 'marriage'")
    script = ws.pipeline().to_polars_script()
    assert "import sweet_edgecase" in script
    assert f'sweet_edgecase.read("{families["graphml"]}")["edges"]' in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].equals(ws.df)


def test_edgecases_datasets_open_by_url():
    ws, tables = sheets("edgecase://karate_club")
    assert list(tables) == ["nodes", "edges"]
    assert {"faction", "role"} <= set(tables["nodes"].columns) and tables["edges"].height == 78
    script = Workspace()
    script.read("edgecase://les_miserables", table="nodes")
    assert 'sweet_edgecase.dataset("edgecase://les_miserables")["nodes"]' in (
        script.pipeline().to_polars_script()
    )
    with pytest.raises(ValueError, match="EdgeCase has no dataset 'nope': it has .*karate_club"):
        sweet_edgecase.dataset("edgecase://nope")


# -- The panel ------------------------------------------------------------------------------


def test_the_panel_picks_out_the_cursors_node(families):
    ws, tables = sheets(families["graphml"])
    medici = tables["nodes"]["label"].to_list().index("Medici")
    view = panel(ws, "nodes", column="label", row=medici)
    assert view.png.startswith(PNG)
    first, _, about = view.text.split("\n")
    assert first == "families: 15 nodes and 20 edges (undirected)"
    assert about.startswith("Medici: 6 neighbors: Acciaiuoli, ")


def test_the_panel_picks_out_the_cursors_edge(families):
    ws, tables = sheets(families["gexf"])
    view = panel(ws, "edges", column="source", row=0)
    assert view.png.startswith(PNG)
    assert view.text.split("\n")[2:] == ["Acciaiuoli — Medici", "rel marriage"]


def test_on_a_column_of_values_the_panel_colors_by_it():
    ws, _ = sheets("edgecase://karate_club")
    view = panel(ws, "nodes", column="faction")
    assert view.text.endswith("The nodes colored by faction (the cursor's column)")
    assert view.png.startswith(PNG)


def test_whole_numbers_of_many_values_are_colored_on_a_scale():
    ws, tables = sheets("edgecase://les_miserables")
    drawn = sweet_edgecase._graph_of(tables["nodes"], tables["edges"], False)
    data = plugin.PanelData(tables["nodes"], sheet="nodes", column="degree")
    assert sweet_edgecase._options(drawn, data, "nodes")[0] == {
        "color_by": "degree", "color_scale": "sequential"
    }  # fmt: skip
    few = tables["nodes"].with_columns(pl.col("degree").clip(upper_bound=3))
    drawn = sweet_edgecase._graph_of(few, tables["edges"], False)
    assert sweet_edgecase._options(drawn, data, "nodes")[0]["color_scale"] == "categorical"


def test_a_directed_graphs_edges_go_one_way():
    ws, _ = sheets("edgecase://org_chart")
    view = panel(ws, "nodes", column="label", row=0)
    assert "(directed)" in view.text
    assert "Mira → 4 nodes: Jonas, Leila, Sam, Uma" in view.text
    assert "Mira ←" not in view.text  # (No one's above her)


PIPELINE = """digraph pipeline {
  "orders.csv" [type="source"]; "customers.csv" [type="source"];
  join [type="step"]; filter [type="step"]; summarize [type="step"];
  rules [type="check"]; "report.parquet" [type="output"]; dashboard [type="output"];
  "orders.csv" -> join; "customers.csv" -> join; join -> filter; filter -> summarize;
  summarize -> rules; summarize -> "report.parquet"; summarize -> dashboard;
}"""


def test_a_directed_graph_without_cycles_is_drawn_as_a_flow(tmp_path):
    path = tmp_path / "pipeline.dot"
    path.write_text(PIPELINE)
    ws, tables = sheets(path)
    drawn = sweet_edgecase._graph_of(tables["nodes"], tables["edges"], True)
    assert drawn.flow
    at = {drawn.label(n): xy for n, xy in drawn.graph.get_node_attrs("__flow").items()}
    xs = sorted({round(x, 6) for x, _ in at.values()})
    layers = [sorted((-y, label) for label, (x, y) in at.items() if round(x, 6) == layer)
              for layer in xs]  # fmt: skip
    assert [[label for _, label in layer] for layer in layers] == [
        ["orders.csv", "customers.csv"], ["join"], ["filter"], ["summarize"],
        ["rules", "report.parquet", "dashboard"],
    ]  # (Left to right, and each layer from the top down)
    view = panel(ws, "nodes", column="label", row=4)
    assert view.png.startswith(PNG)
    assert view.text.split("\n")[2:] == ["summarize → 3 nodes: rules, report.parquet, dashboard",
                                         "summarize ← 1 node: filter"]  # fmt: skip


def test_a_graph_with_a_cycle_or_without_direction_is_laid_out_by_force():
    links = pl.DataFrame({"from": ["ann", "bob", "cy"], "to": ["bob", "cy", "ann"]})
    assert not sweet_edgecase._graph_of(None, links, True).flow  # (A cycle)
    assert sweet_edgecase._graph_of(None, links.head(2), True).flow
    assert not sweet_edgecase._graph_of(None, links.head(2), False).flow


def test_a_flow_of_too_many_layers_is_laid_out_by_force(monkeypatch):
    monkeypatch.setattr(sweet_edgecase, "FLOW_LAYERS", 2)
    chain = pl.DataFrame({"from": [1, 2], "to": [2, 3]})
    assert not sweet_edgecase._graph_of(None, chain, True).flow


def test_a_sheet_of_edges_alone_is_drawn():
    links = pl.DataFrame({"from": ["ann", "bob", "cy"], "to": ["bob", "cy", "ann"]})
    view = sweet_edgecase.graph(plugin.PanelData(links, sheet="links", column="from",
                                                 row=links.row(1, named=True)))  # fmt: skip
    assert view.text.split("\n") == ["links: 3 nodes and 3 edges (undirected)", "", "bob — cy"]


def test_edges_to_nodes_not_in_the_sheet_are_left_out():
    ws, tables = sheets("edgecase://karate_club")
    some = tables["nodes"].filter(pl.col("faction") == 1).lazy()
    view = panel(ws, "nodes", column="id", frame=some.collect())
    assert "16 nodes and 33 edges" in view.text
    assert "(Leaving out 45 edges to nodes not in the sheet)" in view.text


def test_the_cursors_edge_left_out_says_so():
    ws, tables = sheets("edgecase://karate_club")
    some, edges = tables["nodes"].filter(pl.col("faction") == 1), tables["edges"]
    ids = set(some["id"].to_list())
    out = next(i for i, (a, b) in enumerate(edges.select("source", "target").iter_rows())
               if not {a, b} <= ids)  # fmt: skip
    view = sweet_edgecase.graph(plugin.PanelData(
        edges, sheet="edges", column="source", row=edges.row(out, named=True),
        source=ws._sources["edges"], linked={"nodes": some},
    ))  # fmt: skip
    assert view.text.split("\n")[-1] == "The cursor's edge is one of those left out"


def test_a_graph_too_big_to_draw_says_so(monkeypatch):
    monkeypatch.setattr(sweet_edgecase, "LIMIT", 10)
    ws, _ = sheets("edgecase://karate_club")
    view = panel(ws, "nodes", row=None)
    assert view.png is None and "the panel draws up to 10" in view.text


def test_the_graph_is_made_once_as_the_cursor_moves(monkeypatch):
    ws, _ = sheets("edgecase://karate_club")
    made = []
    build = sweet_edgecase._build
    monkeypatch.setattr(sweet_edgecase, "_build", lambda *a: made.append(1) or build(*a))
    sweet_edgecase._CACHE.clear()
    panel(ws, "nodes", column="label", row=0)
    panel(ws, "nodes", column="label", row=5)
    assert len(made) == 1


def test_the_panel_of_other_data_says_how_to_open_a_graph():
    text = sweet_edgecase.graph(plugin.PanelData(pl.DataFrame({"x": [1]})))
    assert "edgecase://karate_club" in text
