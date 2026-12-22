# sweet-labs

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data) with its older,
experimental features: semantic types, synthetic data, imputation, team conventions, anomaly
explanations, relationships and joins across files, natural-language transforms, recipes,
agent memory and learning from use, multi-agent pipelines, and the older MCP tools and HTTP
API. They were in Sweet until they moved here, so its core stays lean; installed, they're
back.

```bash
pip install sweet-labs
```

The plugin uses Sweet's insides, not only `sweet.plugin`, so it goes with the Sweet it was
released with.

## The commands

They're `sweet`'s commands again, as they were, and `sweet --help` lists them:

| Command | Does |
|---------|------|
| `sweet scan data.csv` | Each column's statistics, from Pointblank (for a text column, of its values' lengths) |
| `sweet semantic-types data.csv` | Each column's semantic type (email, currency, date...), with a confidence and a reason |
| `sweet anomalies data.csv` | Outliers and other anomalies, each explained |
| `sweet impute data.csv revenue -m mean` | A column's missing values filled (mean, median, mode, forward, backward, zero, interpolate) |
| `sweet augment data.csv row_hash` | A derived column added (`fill_rate`, `row_hash`, `row_number`) |
| `sweet synthesize data.csv -n 5000` | Synthetic rows like the file's |
| `sweet discover-joins a.csv b.csv` | The columns two files or more could be joined on |
| `sweet relationships a.csv b.csv` | Keys shared between files, with their match rates |
| `sweet auto-join a.csv b.csv` | Two files joined on the best key found |
| `sweet nl data.csv "sort by name descending"` | A transform from a sentence (`--dry-run` shows the Polars) |
| `sweet nl-pipeline data.csv "... then ..."` | Several of them |
| `sweet conventions init\|check\|show` | Team conventions (`.sweet/conventions.yaml`): naming, nulls, banned values |
| `sweet recipe list\|run` | Reusable recipes of steps, built in or from YAML |
| `sweet memory show\|set\|rules\|history\|patterns\|forget\|clear` | What the agents remember (`~/.sweet/memory`) |
| `sweet pipeline data.csv` | The multi-agent pipeline: ingestion, quality, transform, export |
| `sweet serve` | The older MCP server (stdio), or `--http` for the HTTP API |

Each but `serve` takes `--json`. Without the plugin, Sweet says where one went:

```
$ sweet scan data.csv
Error: `sweet scan` is in the sweet-labs plugin now, with Sweet's other older, experimental features: pip install sweet-labs
```

## The older tools

`sweet mcp --headless --labs` gives an agent the older, larger tool set (70 tools) beside
Sweet's own. They share the session's data, and learn from its steps (what `sweet memory
patterns` shows).

## In Python

What were a `Workspace`'s methods are functions of one:

```python
from sweet import Workspace
import sweet_labs as labs

ws = Workspace().load("orders.csv")
labs.semantic_types(ws)
labs.impute(ws, "price", method="median")
labs.explain_anomalies(ws)
```

The rest are `scan`, `detect_relationships`, `discover_relationships`, `discover_joins`,
`suggest_joins`, `auto_join`, `synthesize`, `augment`, `load_conventions`,
`check_conventions`, `nl_translate`, `nl_transform`, `nl_pipeline`, `run_recipe`, and
`list_recipes`. A workspace learns from its steps once it's watched, `labs.watch(ws)`, and
`labs.learned_suggestions(ws)` says what it learned. An agent remembers with
`sweet_labs.memory`, and the pipeline's agents are in `sweet_labs.pipeline`:

```python
from sweet.agents import DataAgent
from sweet_labs.memory import AgentMemory
from sweet_labs.pipeline import Pipeline

agent = DataAgent(ws, memory=AgentMemory.load())
result = Pipeline.standard(ws).run()
```

The steps that `impute`, `augment`, and `run_recipe` make are manual edits, so a sheet's
earlier steps can't be edited after one (undo it first).
