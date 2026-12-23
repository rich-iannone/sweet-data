"""sweet-edgecase: graphs from EdgeCase, in Sweet Data.

Readers of graphs' files (GraphML, GEXF, GML, and DOT) read each as two tables, its nodes
and its edges: Sweet opens the file as it does a database, a sheet of each, and Query
database runs SQL over both. A source opens EdgeCase's datasets the same way:
`edgecase://karate_club`.

The panel *Graph* (`I` in the viewer) draws the graph of a sheet of its nodes or its edges
(with the other sheet open, linked to it), picking out the cursor's node and its edges, or
its edge; on a column of the nodes' or the edges' values, it colors them by it. A sheet of
edges alone, with source and target (or from and to) columns, is drawn as well. A directed
graph without cycles (a pipeline, say) is drawn as a flow, in layers from left to right.

EdgeCase is imported when a graph is read or drawn (not as Sweet loads the plugin), as it
takes a while.
"""

from __future__ import annotations

import inspect
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from sweet import plugin

#: The graphs' files read, as Sweet's formats: {format: its extensions}
FORMATS = {"graphml": (".graphml",), "gexf": (".gexf",), "gml": (".gml",), "dot": (".dot", ".gv")}
_FORMAT_OF = {ext: fmt for fmt, exts in FORMATS.items() for ext in exts}

#: The most nodes the panel draws (laying out more takes too long for a panel)
LIMIT = 20_000

#: The layout's seed, so a graph's drawn the same way each time
SEED = 7

#: The most nodes, and layers, of a directed graph without cycles drawn as a flow (in
#: layers, from left to right); one with more is laid out by force, as other graphs are
FLOW_NODES, FLOW_LAYERS = 200, 20

# The node attribute a flow's positions are kept in
_FLOW = "__flow"

# Whether each graph read is directed, by its file or URL (as its sheets' source says)
_DIRECTED: dict[str, bool] = {}


def _ec():
    import edgecase

    return edgecase


# -- Reading --------------------------------------------------------------------------------


def tables(graph: Any) -> dict[str, pl.DataFrame]:
    """An EdgeCase graph's tables: {"nodes": its nodes, "edges": its edges}, as EdgeCase
    gives them (without the columns no node or edge has a value in)."""
    return {
        "nodes": _filled(graph.get_node_df(), "id"),
        "edges": _filled(graph.get_edge_df(), "id", "source", "target"),
    }


def _filled(frame: pl.DataFrame, *keep: str) -> pl.DataFrame:
    return frame.select(
        [c for c in frame.columns if c in keep or frame[c].null_count() < frame.height]
    )


def read(path: str | Path) -> dict[str, pl.DataFrame]:
    """A graph's file (GraphML, GEXF, GML, or DOT), read by EdgeCase, as its tables:
    {"nodes": ..., "edges": ...}. (What the plugin's readers read, and scripts call.)

    Raises:
        ValueError: If the file isn't one of the formats, or holds no graph.
    """
    path = Path(path).expanduser()
    fmt = _FORMAT_OF.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(
            f"{path.name} isn't a graph's file EdgeCase reads: it reads "
            + ", ".join(e for exts in FORMATS.values() for e in exts)
        )
    graph = getattr(_ec().io, f"from_{fmt}")(path)
    if isinstance(graph, list):  # (A DOT file of several graphs: its first)
        if not graph:
            raise ValueError(f"{path.name} holds no graph")
        graph = graph[0]
    _DIRECTED[str(path)] = graph.is_directed()
    return tables(graph)


for _name, _extensions in FORMATS.items():
    plugin.reader(_name, extensions=_extensions, tables=True)(read)


def _datasets() -> dict[str, Callable[[], Any]]:
    """EdgeCase's datasets and example networks: {name: the function giving its graph}."""
    ec = _ec()
    out = {}
    for module in (ec.datasets, ec.example_networks):
        for name, fn in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(fn):
                continue
            if fn.__module__ != module.__name__:
                continue
            signature = inspect.signature(fn)
            if signature.return_annotation not in (ec.Graph, "Graph"):
                continue  # (Not a graph: a list of them, or a dict of tables)
            if any(p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                   for p in signature.parameters.values()):  # fmt: skip
                continue
            out[name] = fn
    return out


@plugin.source("edgecase")
def dataset(url: str) -> dict[str, pl.DataFrame]:
    """One of EdgeCase's datasets (`edgecase://karate_club`, `edgecase://les_miserables`,
    ...) as its tables: {"nodes": ..., "edges": ...}.

    Raises:
        ValueError: If EdgeCase has no dataset of the name.
    """
    name = url.split("://", 1)[-1].strip("/").replace("-", "_").lower()
    found = _datasets()
    if name not in found:
        raise ValueError(
            f"EdgeCase has no dataset '{name}': it has " + ", ".join(sorted(found))
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = found[name]()
    _DIRECTED[url] = graph.is_directed()
    return tables(graph)


def _directed(source: dict[str, Any] | None) -> bool:
    """Whether the graph a sheet's from is directed (False for a sheet of edges alone)."""
    source = source or {}
    where = source.get("path") or source.get("uri")
    if where is None:
        return False
    if where not in _DIRECTED:  # (Read again: it was read in another process)
        try:
            if source.get("format") in FORMATS:
                read(where)
            elif source.get("format") == "edgecase":
                dataset(where)
        except Exception:
            pass
    return _DIRECTED.get(where, False)


# -- The panel ------------------------------------------------------------------------------

HOW = (
    "This panel draws a graph. Open a graph's file (GraphML, GEXF, GML, or DOT) or one of "
    "EdgeCase's datasets (edgecase://karate_club): a sheet of its nodes and one of its edges "
    "open, and this panel draws either. (A sheet of edges alone, with source and target "
    "columns, is drawn too.)"
)


def _names(frame: pl.DataFrame | pl.LazyFrame) -> list[str]:
    return frame.collect_schema().names()


def _ends(frame: pl.DataFrame | pl.LazyFrame) -> tuple[str, str] | None:
    """The columns of a sheet of edges that say their ends, or None for another sheet."""
    names = set(_names(frame))
    for ends in (("source", "target"), ("from", "to")):
        if set(ends) <= names:
            return ends
    return None


def _parts(data: plugin.PanelData) -> tuple[Any, Any, str | None]:
    """The graph's (nodes, edges) a sheet is of, and which it is ("nodes" or "edges"): from
    the sheet and its linked ones. The nodes are None for a sheet of edges alone."""
    linked = sorted(data.linked.items(), key=lambda kv: kv[0] not in ("nodes", "edges"))
    if _ends(data.frame) is not None:
        nodes = [f for _, f in linked if "id" in _names(f) and _ends(f) is None]
        return (nodes[0] if nodes else None), data.frame, "edges"
    if "id" in _names(data.frame):
        edges = [f for _, f in linked if _ends(f) is not None]
        if edges:
            return data.frame, edges[0], "nodes"
    return None, None, None


@dataclass
class _Graph:
    """An EdgeCase graph made of a sheet's nodes and edges, and how they map onto it."""

    graph: Any
    nodes: pl.DataFrame  # (The nodes, with their ID in the graph, "__node")
    edges: pl.DataFrame  # (The edges between them, with their ends' and their own IDs)
    ends: tuple[str, str]
    directed: bool
    node_attrs: list[str]
    edge_attrs: list[str]
    as_text: bool  # (Whether the nodes' IDs were made text, to match the edges' ends)
    left_out: int  # (Edges to nodes not in the sheet)
    of_edges: bool  # (Whether the nodes are the edges' ends, for a sheet of edges alone)
    flow: bool  # (Whether it's laid out as a flow, in layers)

    def node(self, value: Any) -> int | None:
        """The graph's ID of the node with this `id` (the sheet's), or None."""
        if value is None:
            return None
        found = self.nodes.filter(pl.col("id") == (str(value) if self.as_text else value))
        return found["__node"][0] if found.height else None

    def label(self, node: int) -> str:
        return self.nodes["__label"][node - 1]


_CACHE: dict[Any, _Graph] = {}
_LOCK = threading.Lock()


def _key(frame: pl.DataFrame) -> Any:
    try:
        return (frame.height, str(frame.schema), hash(frame.hash_rows().to_numpy().tobytes()))
    except Exception:
        return None


def _graph_of(nodes: pl.DataFrame | None, edges: pl.DataFrame, directed: bool) -> _Graph:
    """The graph of the nodes and edges, made again only when they change (so its layout's
    kept as the cursor moves)."""
    key = (directed, _key(nodes) if nodes is not None else None, _key(edges))
    cacheable = None not in key[1:] or (nodes is None and key[2] is not None)
    if cacheable and key in _CACHE:
        return _CACHE[key]
    made = _build(nodes, edges, directed)
    if cacheable:
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = made
    return made


def _attr(name: str, dtype: pl.DataType) -> pl.Expr | None:
    """A column as an attribute EdgeCase takes (text, for one it doesn't take as it is),
    or None for one it can't (lists, structs)."""
    if isinstance(dtype, pl.Decimal):
        return pl.col(name).cast(pl.Float64)
    if dtype.is_numeric() or dtype in (pl.String, pl.Boolean):
        return pl.col(name)
    if isinstance(dtype, (pl.Categorical, pl.Enum)) or dtype.is_temporal():
        return pl.col(name).cast(pl.String)
    return None


def _attrs(frame: pl.DataFrame, skip: set[str]) -> list[pl.Expr]:
    exprs = [_attr(name, dtype) for name, dtype in frame.schema.items()
             if name not in skip and not name.startswith("__")]  # fmt: skip
    return [e for e in exprs if e is not None]


def _build(nodes: pl.DataFrame | None, edges: pl.DataFrame, directed: bool) -> _Graph:
    ec = _ec()
    source, target = _ends(edges)  # type: ignore[misc]
    of_edges = nodes is None
    if nodes is None:  # (The nodes are the edges' ends)
        ends = edges.select(pl.col(source).alias("id")), edges.select(pl.col(target).alias("id"))
        if ends[0].schema != ends[1].schema:
            ends = tuple(e.cast(pl.String) for e in ends)
        nodes = pl.concat(ends).drop_nulls().unique(maintain_order=True)
    nodes = nodes.drop_nulls("id").unique("id", keep="first", maintain_order=True)
    kinds = {nodes.schema["id"], edges.schema[source], edges.schema[target]}
    as_text = len(kinds) > 1
    if as_text:
        nodes = nodes.with_columns(pl.col("id").cast(pl.String))
        edges = edges.with_columns(pl.col(source, target).cast(pl.String))
    label = pl.col("label") if "label" in nodes.columns else pl.col("id")
    nodes = nodes.with_row_index("__node", offset=1).with_columns(
        label.cast(pl.String).fill_null(pl.col("id").cast(pl.String)).alias("__label")
    )
    index = nodes.select("id", "__node")
    mapped = (
        edges.join(index.rename({"id": source, "__node": "__from"}), on=source,
                   maintain_order="left")
        .join(index.rename({"id": target, "__node": "__to"}), on=target, maintain_order="left")
        .with_row_index("__edge", offset=1)
    )  # fmt: skip
    node_attrs = _attrs(nodes, {"id", "label"})
    edge_attrs = _attrs(mapped, {"id", source, target})
    weighted = "weight" in mapped.columns and mapped.schema["weight"].is_numeric()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = ec.Graph(
            directed=directed,
            weighted=weighted,
            nodes_df=nodes.select(pl.col("__node").alias("id"), pl.col("__label").alias("label"),
                                  *node_attrs),
            edges_df=mapped.select(pl.col("__from").alias("source"),
                                   pl.col("__to").alias("target"), *edge_attrs),
        )  # fmt: skip
    flow = directed and _layered(graph, mapped)
    return _Graph(
        graph=graph,
        nodes=nodes,
        edges=mapped,
        ends=(source, target),
        directed=directed,
        node_attrs=[e.meta.output_name() for e in node_attrs],
        edge_attrs=[e.meta.output_name() for e in edge_attrs],
        as_text=as_text,
        left_out=edges.height - mapped.height,
        of_edges=of_edges,
        flow=flow,
    )


def _layered(graph: Any, edges: pl.DataFrame) -> bool:
    """Lays out a directed graph without cycles (a pipeline, say) as a flow, if it isn't too
    big: in layers from left to right, each node a layer past the nodes its edges come from
    (as many as its longest path from a node no edge goes to). Says whether it did."""
    if edges.is_empty() or graph.count_nodes() > FLOW_NODES or not graph.is_dag():
        return False
    layers = graph.topological_generations()
    if not 1 < len(layers) <= FLOW_LAYERS:
        return False
    before: dict[int, list[int]] = {}
    for start, end in edges.select("__from", "__to").iter_rows():
        before.setdefault(end, []).append(start)
    # (Each layer's nodes in the order of the places of the nodes their edges come from, so
    # fewer edges cross: the first of a layer at the top)
    place: dict[int, float] = {}
    ordered = []
    for layer in layers:
        if place:
            def at(node: int) -> float:
                ups = [place[n] for n in before.get(node, ()) if n in place]
                return sum(ups) / len(ups) if ups else 0.0

            layer = sorted(layer, key=lambda node: (at(node), node))
        else:
            layer = sorted(layer)
        place.update((node, i - (len(layer) - 1) / 2) for i, node in enumerate(layer))
        ordered.append(layer)
    # (Each layer's laid out from the bottom up)
    graph.layout_multipartite(
        subset_key={i: layer[::-1] for i, layer in enumerate(ordered)}, attr_name=_FLOW
    )
    return True


@plugin.panel("graph", title="Graph", follows="cell")
def graph(data: plugin.PanelData):
    """A sheet of a graph's nodes or edges, drawn as the graph: the cursor's node and its
    edges picked out, or its edge, or (on a column of their values) colored by it."""
    nodes, edges, on = _parts(data)
    if edges is None:
        return HOW
    nodes = nodes.lazy().collect() if nodes is not None else None
    edges = edges.lazy().collect()
    name = _title(data)
    if edges.is_empty() and nodes is None:
        return plugin.PanelView(text=f"{name}: no edges to draw")
    with _LOCK:
        drawn = _graph_of(nodes, edges, _directed(data.source))
        n, m = drawn.nodes.height, drawn.edges.height
        kind = "directed" if drawn.directed else "undirected"
        lines = [f"{name}: {_count(n, 'node')} and {_count(m, 'edge')} ({kind})"]
        if drawn.left_out:
            lines.append(
                f"(Leaving out {_count(drawn.left_out, 'edge')} to nodes not in the sheet)"
            )
        if n > LIMIT:
            lines.append(f"Too many nodes to draw here: the panel draws up to {LIMIT:,}")
            return plugin.PanelView(text="\n".join(lines))
        options, said = _options(drawn, data, on)
        lines += [""] + said if said else []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            svg = drawn.graph.plot(
                layout=_FLOW if drawn.flow else "force", seed=SEED, theme="light", width=640,
                height=460, label_by="label", **options,
            ).svg  # fmt: skip
    return plugin.PanelView(text="\n".join(lines), **_image(svg))


#: What the panel says of the cursor's edge when it's to a node not in the sheet of nodes
LEFT_OUT = "The cursor's edge is one of those left out"


def _options(drawn: _Graph, data: plugin.PanelData, on: str | None):
    """What the plot picks out or colors, for where the cursor is, and what the text says
    of it: (plot()'s options, lines)."""
    column, row = data.column, data.row or {}
    attrs = drawn.node_attrs if on == "nodes" else drawn.edge_attrs
    if column in attrs:  # (Colored by the cursor's column)
        said = [f"The {on} colored by {column} (the cursor's column)"]
        if on == "edges":  # (A color for each value, or a scale for fractions)
            return {"edge_color_by": column}, said
        values = drawn.nodes[column]
        if values.dtype.is_float():
            scale = {}  # (A scale, from light to dark)
        elif values.dtype.is_numeric() and values.n_unique() > 12:
            scale = {"color_scale": "sequential"}  # (Whole numbers of many values: a degree)
        elif values.n_unique() <= 12:
            scale = {"color_scale": "categorical"}  # (A color for each value)
        else:
            scale = {}  # (Groups: the largest get colors of their own)
        return {"color_by": column, **scale}, said
    if on == "nodes":
        node = drawn.node(row.get("id"))
        if node is None:
            return {}, []
        incident = drawn.edges.filter((pl.col("__from") == node) | (pl.col("__to") == node))
        options = {"highlight": [node]}
        if incident.height:
            options["highlight_edges"] = {"soft": incident["__edge"].to_list()}
        return options, _about_node(drawn, node, incident, data.width)
    edge = _edge(drawn, row)
    if edge is None:
        return {}, [LEFT_OUT] if row and drawn.left_out else []
    return {"highlight_edges": [edge["__edge"]]}, _about_edge(drawn, edge, data.width)


def _edge(drawn: _Graph, row: dict[str, Any]) -> dict[str, Any] | None:
    """The cursor's edge (its row of the graph's edges), or None."""
    source, target = drawn.ends
    edges = drawn.edges
    if "id" in edges.columns and row.get("id") is not None:
        found = edges.filter(pl.col("id") == row["id"])
    else:
        ends = [(str(row.get(c)) if drawn.as_text else row.get(c)) for c in (source, target)]
        if None in ends:
            return None
        found = edges.filter((pl.col(source) == ends[0]) & (pl.col(target) == ends[1]))
    return found.row(0, named=True) if found.height else None


def _about_node(drawn: _Graph, node: int, incident: pl.DataFrame, width: int) -> list[str]:
    label = drawn.label(node)
    if incident.is_empty():
        return [f"{label} has no edges"]
    if not drawn.directed:
        others = [e["__to"] if e["__from"] == node else e["__from"]
                  for e in incident.iter_rows(named=True)]  # fmt: skip
        return [f"{label}: {_count(len(set(others)), 'neighbor')}" + _list(drawn, others, width)]
    lines = []
    for arrow, end, other in (("→", "__from", "__to"), ("←", "__to", "__from")):
        nodes = incident.filter(pl.col(end) == node)[other].to_list()
        if nodes:
            lines.append(f"{label} {arrow} {_count(len(set(nodes)), 'node')}"
                         + _list(drawn, nodes, width))  # fmt: skip
    return lines


def _about_edge(drawn: _Graph, edge: dict[str, Any], width: int) -> list[str]:
    arrow = "→" if drawn.directed else "—"
    lines = [f"{drawn.label(edge['__from'])} {arrow} {drawn.label(edge['__to'])}"]
    values = [f"{c} {_num(edge[c])}" for c in drawn.edge_attrs if edge.get(c) is not None]
    if values:
        lines.append(", ".join(values))
    return lines


def _num(value: Any) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _list(drawn: _Graph, nodes: list[int], width: int) -> str:
    """Nodes' labels, as many as fit in about two lines of the panel."""
    labels = [drawn.label(n) for n in dict.fromkeys(nodes)]
    if not labels:
        return ""
    shown: list[str] = []
    for label in labels:
        if shown and len(", ".join([*shown, label])) > 2 * width - 20:
            break
        shown.append(label)
    more = len(labels) - len(shown)
    return ": " + ", ".join(shown) + (f", and {more:,} more" if more else "")


def _title(data: plugin.PanelData) -> str:
    source = data.source or {}
    if source.get("path"):
        return Path(source["path"]).stem
    if source.get("uri"):
        return source["uri"].split("://", 1)[-1].strip("/") or data.sheet
    return data.sheet or "The graph"


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}" + ("" if n == 1 else "s")


def _image(svg: str) -> dict[str, Any]:
    """The drawing as a PNG (by vl-convert, without a browser), or as the SVG if it isn't
    installed (for Sweet to draw)."""
    try:
        import vl_convert
    except ImportError:
        return {"svg": svg}
    return {"png": vl_convert.svg_to_png(svg, scale=2)}
