# sweet-edgecase

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data) that opens graphs with
[EdgeCase](https://github.com/rich-iannone/edgecase): a graph's nodes and edges as linked
sheets, and a drawing of the graph in the viewer.

```bash
pip install sweet-edgecase
```

## Opening a graph

A graph's file opens as two sheets, `nodes` and `edges`, as a database's tables do (and Query
database runs SQL over both):

```bash
sweet lesmis.graphml
sweet edgecase://karate_club
```

| Opens | As |
|-------|----|
| `.graphml`, `.gexf`, `.gml`, `.dot` and `.gv` files | The graph's nodes and edges (a DOT file of several graphs: its first) |
| `edgecase://karate_club`, `edgecase://les_miserables`, ... | One of EdgeCase's datasets and example networks |

The tables are EdgeCase's: the nodes have an `id`, a `label`, their attributes and their
`degree`, and the edges a `source` and a `target` (the nodes' `id`s) and their attributes.
A pipeline's script reads its table the same way:

```python
df = sweet_edgecase.read("lesmis.graphml")["edges"].lazy().collect()
```

## The panel

**Graph** (press `I` in the viewer) draws the graph of the sheet of its nodes or its edges
(with the other one open):

- on a node's `id` or `label`, it picks out the node and its edges, and lists its neighbors
- on an edge, it picks out the edge and its ends
- on another column (`faction`, `weight`), it colors the nodes or the edges by it: numbers
  (`degree`, `weight`) on a scale from light to dark, and a column of a few values (whole
  numbers too) a color for each

A directed graph without cycles (a pipeline, say) is drawn as a flow, in layers from left to
right, each node a layer past the furthest of the nodes its edges come from; other graphs (and
ones of more than 200 nodes, or 20 layers) are laid out by force. A DOT file is the plainest way
to write one:

```dot
digraph pipeline {
  "orders.csv" [type="source"]; "customers.csv" [type="source"];
  join [type="step"]; filter [type="step"]; summarize [type="step"];
  "orders.csv" -> join; "customers.csv" -> join; join -> filter; filter -> summarize;
}
```

A sheet of edges alone, with `source` and `target` (or `from` and `to`) columns, is drawn as
well, from any file. A sheet of nodes filtered to some of them is drawn without the edges to
the others (and on the sheet of edges, the panel says when the cursor's edge is one of those).
(The drawings are made by EdgeCase and turned into PNGs by vl-convert, with no
browser, in terminals that show images; elsewhere the panel shows the text.)
