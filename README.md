<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/hero.light.svg" width="100%" alt="The Sweet Data logo: pink icing slides onto a square and pours down it in drips that make a bar chart, a drop falls from the last one, and the letters of 'sweet data' drop in beside it, over a grid of cells lighting up. Below: 'Fast, friendly data viewing and editing, right in your terminal', then 'Ten million rows in under a second, every change previewed, agents that show their work', what it opens (Parquet, CSV, Excel, JSON, Arrow, S3, GCS and Azure, Hugging Face, and live streams), and pip install sweet-data.">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/sweet-data/"><img
    src="https://img.shields.io/pypi/v/sweet-data?logo=python&logoColor=white&color=orange"
    alt="PyPI version"></a>
  <a href="https://pypi.org/project/sweet-data/"><img
    src="https://img.shields.io/pypi/pyversions/sweet-data?logo=python&logoColor=white"
    alt="Supported Python versions"></a>
  <a href="https://pypistats.org/packages/sweet-data"><img
    src="https://img.shields.io/pypi/dm/sweet-data" alt="PyPI downloads per month"></a>
  <a href="https://pypi.org/project/sweet-data/#files"><img
    src="https://img.shields.io/pypi/wheel/sweet-data" alt="Wheel available"></a>
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/rich-iannone/sweet-data/actions/workflows/ci.yaml"><img
    src="https://github.com/rich-iannone/sweet-data/actions/workflows/ci.yaml/badge.svg?branch=main"
    alt="CI Tests"></a>
  <a href="https://github.com/rich-iannone/sweet-data/actions/workflows/docs.yml"><img
    src="https://github.com/rich-iannone/sweet-data/actions/workflows/docs.yml/badge.svg?branch=main"
    alt="CI Docs"></a>
  <a href="https://www.repostatus.org/#active"><img
    src="https://www.repostatus.org/badges/latest/active.svg" alt="Project status: Active"></a>
  <a href="https://github.com/rich-iannone/sweet-data/tree/main/tests"><img
    src="https://img.shields.io/badge/tests-2%2C900%2B-7c3aed?logo=pytest&logoColor=white"
    alt="Over 2,900 tests"></a>
  <a href="https://github.com/astral-sh/ruff"><img
    src="https://img.shields.io/badge/linter-Ruff-d7ff64?logo=ruff&logoColor=black"
    alt="Linted with Ruff"></a>
</p>

<p align="center">
  <a href="https://textual.textualize.io"><img
    src="https://img.shields.io/badge/TUI-Textual-5a4fcf" alt="Textual TUI"></a>
  <a href="https://pola.rs"><img
    src="https://img.shields.io/badge/engine-Polars-0075ff?logo=polars&logoColor=white"
    alt="Polars engine"></a>
  <a href="https://duckdb.org"><img
    src="https://img.shields.io/badge/SQL-DuckDB-fff000?logo=duckdb&logoColor=black"
    alt="DuckDB SQL"></a>
  <a href="https://posit-dev.github.io/great-tables/"><img
    src="https://img.shields.io/badge/tables-Great_Tables-e6007e" alt="Great Tables tables"></a>
  <a href="https://posit-dev.github.io/pointblank/"><img
    src="https://img.shields.io/badge/rules-Pointblank-2b6cb0" alt="Pointblank rules"></a>
</p>

<p align="center">
  <a href="#open-anything-fast"><img
    src="https://img.shields.io/badge/10M_rows-on_screen_in_0.5_s-db2777"
    alt="Ten million rows on screen in half a second"></a>
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/benchmarks/README.md#the-race"><img
    src="https://img.shields.io/badge/benchmarks-soonest_to_the_last_row_and_sort-db2777"
    alt="Raced against VisiData, tabiew and csvlens, soonest to the last row and to a sort"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/opening-data.html"><img
    src="https://img.shields.io/badge/remote-S3_%7C_GCS_%7C_Azure_%7C_Hugging_Face_%7C_HTTP-db2777"
    alt="S3, GCS, Azure, Hugging Face and HTTP"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/opening-data.html"><img
    src="https://img.shields.io/badge/formats-Parquet_%7C_CSV_%7C_JSON_%7C_Arrow_%7C_Avro_%7C_Excel-db2777"
    alt="Parquet, CSV, JSON, Arrow, Avro and Excel files"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/databases.html"><img
    src="https://img.shields.io/badge/databases-DuckDB_%7C_SQLite_%7C_Postgres_%7C_MySQL-db2777"
    alt="DuckDB, SQLite, Postgres and MySQL databases"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/live-data.html"><img
    src="https://img.shields.io/badge/live-files_%7C_stdin_%7C_WebSockets-db2777"
    alt="Live data from growing files, stdin and WebSockets"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/reference/mcp/"><img
    src="https://img.shields.io/badge/MCP-25_tools-111827?logo=modelcontextprotocol&logoColor=white"
    alt="An MCP server with 25 tools"></a>
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/integrations/README.md"><img
    src="https://img.shields.io/badge/works_with-Claude_Code_%7C_Claude_Desktop_%7C_Cursor_%7C_VS_Code-111827"
    alt="Works with Claude Code, Claude Desktop, Cursor and VS Code"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/agents-in-your-view.html"><img
    src="https://img.shields.io/badge/panes-tmux_%7C_Zellij_%7C_Rex_%7C_WezTerm_%7C_kitty_%7C_iTerm2-111827"
    alt="Opens beside your agent in tmux, Zellij, Rex, WezTerm, kitty and iTerm2"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/skills.html"><img
    src="https://img.shields.io/badge/Agent_Skill-inspect%2C_propose%2C_verify-111827"
    alt="An Agent Skill: inspect, propose, verify"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/proposals.html"><img
    src="https://img.shields.io/badge/agent_modes-read--only_%7C_propose_%7C_auto-111827"
    alt="Agent modes: read-only, propose and auto"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/privacy-and-masks.html"><img
    src="https://img.shields.io/badge/personal_data-masked_from_agents-111827"
    alt="Personal data masked from agents"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/steps-as-lines.html"><img
    src="https://img.shields.io/badge/steps-26_data_%2B_19_table-0f766e"
    alt="26 data steps and 19 table steps"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/pipelines-as-code.html"><img
    src="https://img.shields.io/badge/compiles_to-Polars_%7C_SQL_%7C_dbt_%7C_marimo-0f766e"
    alt="Compiles to Polars, SQL, dbt and marimo"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/tables.html"><img
    src="https://img.shields.io/badge/tables_as-Word_%7C_RTF_%7C_HTML_%7C_PNG_%7C_PDF_%7C_Typst_%7C_LaTeX-0f766e"
    alt="Tables as Word, RTF, HTML, PNG, PDF, Typst and LaTeX"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/reference/cli/"><img
    src="https://img.shields.io/badge/CLI-32_commands-0f766e" alt="32 commands"></a>
  <a href="https://rich-iannone.github.io/sweet-data/reference/Workspace.html"><img
    src="https://img.shields.io/badge/Python_API-Workspace-0f766e" alt="Python API"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/first-party-plugins.html"><img
    src="https://img.shields.io/badge/plugins-5_first--party-0f766e" alt="Five first-party plugins"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/sweet-data/"><img
    src="https://img.shields.io/badge/docs-project_website-blue.svg" alt="Documentation"></a>
  <a href="https://rich-iannone.github.io/sweet-data/user-guide/introduction.html"><img
    src="https://img.shields.io/badge/User_Guide-35_chapters-blue" alt="User Guide"></a>
  <a href="https://rich-iannone.github.io/sweet-data/demos/"><img
    src="https://img.shields.io/badge/demos-21_recordings-blue" alt="21 recorded demos"></a>
  <a href="https://github.com/rich-iannone/sweet-data/releases"><img
    src="https://img.shields.io/github/release-date/rich-iannone/sweet-data" alt="Release date"></a>
  <a href="https://github.com/rich-iannone/sweet-data/commits/main"><img
    src="https://img.shields.io/github/last-commit/rich-iannone/sweet-data" alt="Last commit"></a>
  <a href="https://github.com/rich-iannone/sweet-data/graphs/contributors"><img
    src="https://img.shields.io/github/contributors/rich-iannone/sweet-data" alt="Contributors"></a>
</p>

<p align="center">
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/.github/CODE_OF_CONDUCT.md"><img
    src="https://img.shields.io/badge/Contributor%20Covenant-v3.0%20adopted-ff69b4.svg"
    alt="Contributor Covenant 3.0"></a>
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/CITATION.cff"><img
    src="https://img.shields.io/badge/cite-CITATION.cff-8a2be2" alt="Cite Sweet Data"></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a> ·
  <a href="https://rich-iannone.github.io/sweet-data/"><strong>Docs</strong></a> ·
  <a href="#open-anything-fast">Open</a> ·
  <a href="#edit-in-steps-you-can-see">Edit</a> ·
  <a href="#your-agent-in-your-view">Agents</a> ·
  <a href="#live-data">Live data</a> ·
  <a href="#pipelines-and-the-command-line">Pipelines</a> ·
  <a href="#tables-rules-and-plugins">Tables</a> ·
  <a href="https://github.com/rich-iannone/sweet-data/blob/main/integrations/README.md">Agent setup</a>
</p>

**Sweet Data** puts your data on screen the moment you ask for it. Point the `sweet` command at a Parquet file with ten million rows, a folder of CSVs, a bucket in S3, or a live feed, and the first rows are up in under a second, each column headed by its type, its share of nulls, and a sparkline of its values.

Then work with it, right there. Sort, filter, fix types, fill gaps, and drop duplicates with single keys, and see each change as a preview before it happens. Every change is a step: undo it, switch it off, reorder it, replay it on next month's file, or export the lot as Polars, SQL, or a dbt model. And when you'd like a hand, your agent (Claude Code, Cursor, or any MCP client) works in the same view you're looking at. You see what it reads and what it points at, and nothing it suggests touches your data until you accept it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/open.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/open.light.svg" width="100%" alt="A terminal where 'sweet trips.parquet' is typed, and Sweet shows the first of ten million taxi trips in under a second, each column headed by its type and a sparkline. The inspector opens on the fare column with its distribution over every row; then the trips are filtered to Brooklyn (1,800,536 rows), sorted by fare, and the filter is undone, leaving all ten million sorted.">
  </picture>
</p>

## Installation

```bash
pip install sweet-data
```

Sweet Data needs Python 3.12 or newer. It's `sweet-data` on PyPI, it installs the `sweet` command, and in Python it's `import sweet`. To keep the command in an environment of its own, use `uv tool install sweet-data` or `pipx install sweet-data`.

A few extras add what not everyone needs:

| Extra | Adds |
|-------|------|
| `sweet-data[mcp]` | `sweet mcp`, the server agents connect through |
| `sweet-data[stream]` | WebSocket feeds (`sweet wss://...`) |
| `sweet-data[trialforge]` | Mock clinical studies (`sweet trialforge://...`) |
| `sweet-data[kaggle]` | Kaggle datasets (`sweet kaggle://owner/dataset`) |

Plugins add more, as packages of their own: see [Tables, rules, and plugins](#tables-rules-and-plugins).

## Quick Start

```bash
sweet trips.parquet
```

That's it: you're in. These are the keys to know, and <kbd>Ctrl</kbd>+<kbd>P</kbd> finds every command by name.

| Key | Does |
|-----|------|
| <kbd>←</kbd> <kbd>↓</kbd> <kbd>↑</kbd> <kbd>→</kbd> | Move around (or <kbd>h</kbd> <kbd>j</kbd> <kbd>k</kbd> <kbd>l</kbd>); <kbd>Shift</kbd> with an arrow selects |
| <kbd>i</kbd> / <kbd>o</kbd> | The column inspector (statistics over every row) / an overview of every column |
| <kbd>s</kbd> / <kbd>S</kbd> | Sort ascending / descending |
| <kbd>f</kbd> / <kbd>!</kbd> | Keep / drop the rows with the value under the cursor |
| <kbd>/</kbd> | Find (and replace) |
| <kbd>Enter</kbd> | Edit the cell |
| <kbd>n</kbd> | Write a step in SQL or Polars, previewed first |
| <kbd>:</kbd> | Write steps as lines, like `filter revenue > 0 \| sort -revenue` (or a row number to go to) |
| <kbd>t</kbd> | The steps panel: every change, as code |
| <kbd>u</kbd> / <kbd>U</kbd> | Undo / redo |
| <kbd>w</kbd> / <kbd>p</kbd> | Save the data / save the steps as a pipeline |
| <kbd>Ctrl</kbd>+<kbd>G</kbd> | Go to a row by its number |
| <kbd>q</kbd> | Quit (asking first if there are changes you haven't saved) |

## Open anything, fast

```bash
sweet sales.csv
sweet 'logs/2026-*.parquet' customers.xlsx   # a glob and a workbook, as two sheets
sweet exports/                               # a directory (hive-partitioned Parquet, say)
sweet s3://bucket/events/*.parquet           # or gs://, or az://
sweet hf://datasets/org/name                 # a Hugging Face dataset
sweet https://example.com/data.csv
sweet shop.duckdb app.sqlite                 # databases: a sheet for each table and view
sweet postgres://user@host:5432/analytics    # or mysql://
sweet 'trialforge://parallel_continuous?seed=1'  # a mock clinical study (an extra)
cat data.csv | sweet
```

Sweet reads Parquet, CSV, TSV, JSON, NDJSON, Arrow (Feather), Avro, and Excel. Large, remote, and multi-file data is scanned lazily with [Polars](https://pola.rs), so Sweet reads what the screen needs rather than the whole thing, and the statistics over every row fill in behind you. The ten million trips above are on screen half a second after the command (on an M3 Pro laptop), and sorted by a column, any row of them, even the five-millionth, is a tenth of a second away. Raced against VisiData, tabiew, and csvlens on the same ten million rows, Sweet got to the last row and sorted soonest, from Parquet and from CSV alike: the last row of the Parquet file in 0.4 s and the sort in 70 ms, where tabiew took 0.7 s and 0.5 s, and VisiData 2.5 s and 37 s. csvlens showed a CSV's first rows a tenth of a second sooner, in a sixth of the memory. The [benchmarks](https://github.com/rich-iannone/sweet-data/blob/main/benchmarks/README.md) have every number and how they were measured.

Databases open the same way. A DuckDB or SQLite file, or a Postgres or MySQL server, opens with a sheet for each of its tables and views, and big databases (and servers) are scanned lazily, like big files. Sweet only ever reads a database: files open read-only and servers attach read-only. **Open database…** in the palette (<kbd>Ctrl</kbd>+<kbd>P</kbd>) connects from inside Sweet, and **Query database…** runs a SELECT in the sheet's database, in its own SQL and over all its tables, and opens the rows as a new sheet.

## Edit in steps you can see

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/edit.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/edit.light.svg" width="100%" alt="Sweet with a spreadsheet export of sign-ups open. Team names are filled down into the empty cells below them, dates stored as text become dates, and two rows pasted twice are dropped. Each change shows as a preview (filled cells marked, removed rows struck through) before it's accepted, and the steps panel then lists all three, each with its Polars code.">
  </picture>
</p>

Each edit is one key. <kbd>Enter</kbd> edits a cell, <kbd>+</kbd> and <kbd>O</kbd> insert a row below or above, <kbd>x</kbd> deletes rows, <kbd>=</kbd> adds a column (a name, or `name = SQL`), <kbd>R</kbd> renames one, <kbd>&lt;</kbd> and <kbd>&gt;</kbd> move columns, and <kbd>d</kbd> drops them. <kbd>C</kbd> changes a column's type (reading text like "$1,234.50" as the number in it, if you like), <kbd>F</kbd> fills its nulls (with a value, or down or up), and <kbd>D</kbd> removes duplicate rows. Those three show you exactly what they'd change before you press <kbd>a</kbd> to accept: changed cells are marked and removed rows are struck through. So does <kbd>n</kbd>, where you write a step of your own in SQL or Polars.

Or press <kbd>:</kbd> and write steps as lines, the way you'd say them: `filter region = 'West' | sort -revenue`, `cast joined: Date`, or `aggregate by region: total = sum(revenue)`. As you type, the line below shows how the step is written and the column names that fit, and <kbd>Tab</kbd> finishes the word. <kbd>Enter</kbd> applies the steps (<kbd>u</kbd> undoes them), and <kbd>↑</kbd> brings back earlier lines.

Every change lands in the steps panel (<kbd>t</kbd>). View the data as of any step, switch a step off, edit it, reorder it, remove it, or branch a new sheet from that point, and press <kbd>L</kbd> to read the steps as SQL instead of Polars.

Working with cells is quick too. Select a block with <kbd>Shift</kbd> and the arrows: <kbd>Enter</kbd> sets every cell in it, <kbd>Del</kbd> clears them, and <kbd>y</kbd> copies them as tab-separated text that spreadsheets paste as cells. Paste (<kbd>Cmd</kbd>+<kbd>V</kbd> or <kbd>Ctrl</kbd>+<kbd>V</kbd>) puts a value into the selected cells, or a table copied from a spreadsheet or a web page into the cells at the cursor, as new rows matched by column name, or as a new sheet. <kbd>/</kbd> finds text, whole cells, or a regular expression, and replacing shows you the change first. And <kbd>Ctrl</kbd>+<kbd>N</kbd> starts an empty sheet to type into: a column's first value sets its type.

`sweet new` starts one from the command line, with the columns you name (and their types), with rows, or from CSV text, and `-o` writes it to a file instead:

```bash
sweet new region "revenue: Int64" "closed: Date"   # columns to type into
sweet new region revenue -r East,120 -r West,95    # or rows
pbpaste | sweet new --csv -                        # or CSV text (the first line names the columns)
```

## Your agent, in your view

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/agent.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/sweet-data/main/assets/readme/agent.light.svg" width="100%" alt="Claude Code beside Sweet, which has 5,000 taxi fares open. Asked whether anything's odd, Claude connects to the open session, profiles the fare column, and highlights the six negative fares in Sweet with a note. It proposes a step that drops them; nothing changes until the person opens the steps panel, previews the proposal (the six rows struck through), and accepts it.">
  </picture>
</p>

Open your data in one pane and your agent in another. `sweet mcp` attaches the agent to the viewer you have open, so you see the rows and cells it points at, each with its note. Its changes arrive as proposals, and a toast lists them as they come. Press <kbd>a</kbd> to accept the oldest one or <kbd>r</kbd> to reject it, or <kbd>t</kbd> to open the steps panel and preview each one (<kbd>Enter</kbd>) first. Proposals stack: each is shown on top of the ones before it, so an agent can propose reading a text column as numbers and then a column computed from it. If you reject one, any proposal after it that depended on it is dropped, and the agent is told why.

```bash
sweet fares.parquet   # pane 1: you
claude                # pane 2: your agent, with Sweet's plugin
```

Or ask the agent to open the data in Sweet. In tmux, Zellij, Rex, WezTerm, kitty, or iTerm2, it opens the viewer in a pane beside itself and attaches to it. [Watch it from start to finish](https://rich-iannone.github.io/sweet-data/user-guide/agents-in-your-view.html#start-to-finish), in one take with no cuts: an agent demonstrates five steps on a table it makes, then proposes five more for a real dataset, which the person previews and accepts one by one.

To set up Claude Code, install Sweet with its MCP server and add the plugin, which brings the server and a skill that teaches the inspect, propose, verify way of working:

```bash
pip install 'sweet-data[mcp]'
claude plugin marketplace add rich-iannone/sweet-data
claude plugin install sweet@sweet-data
```

Configs for Claude Desktop, Cursor, and VS Code are in [integrations/](https://github.com/rich-iannone/sweet-data/blob/main/integrations/README.md). You stay in charge the whole time:

- <kbd>M</kbd> cycles the agent's mode: read-only, propose (the viewer's default), or auto. <kbd>Ctrl</kbd>+<kbd>X</kbd> stops it.
- <kbd>m</kbd> masks the column under the cursor: agents see `•••` and you see the data. `sweet --mask-pii` masks everything that looks like personal data. Agents can tighten masks but never loosen them, and masks follow renamed and derived columns.
- <kbd>H</kbd> clears the agent's highlights.

Agents get about two dozen tools (`status`, `view`, `profile`, `query`, `table`, `create_sheet`, `propose_step`, `wait`, `diff`, `highlight`, `screen`, `command`, and more), small enough to leave room in the context for your actual question. An agent writes its steps as the same lines you'd write at <kbd>:</kbd> (`filter fare >= 0`), so each proposal reads the way it's shown in the steps panel. `create_sheet` makes a small table (from rows, CSV text, or column names and types) as a new sheet in your view, and shows the agent all of it.

An agent can demonstrate, too. While a demo is on, each step it proposes shows as its diff in the grid under a one-line caption saying what it did ("dedupe on email keep last: removes 14 of 2,310 rows"), with the agent's note on why, and <kbd>Space</kbd> accepts it and lets the agent go on. Saved as a pipeline, a demonstration keeps its notes, and `sweet demo` plays it back at your own pace, with or without an agent:

```bash
sweet demo tidy.sweet.yaml           # Space shows each step's diff, Backspace goes back, Esc leaves
sweet demo tidy.sweet.yaml --print   # or read each step's caption, run on the data
```

With no viewer open, the agent works in a headless session of its own. Nobody is there to accept proposals, so its steps apply directly (each one still undoable, and nothing reaches a file unless it exports), and a `.sweet/policy.yaml` or `sweet mcp --mode` can set another mode. The policy file's masks apply there just as they do in the viewer.

## Live data

Follow a growing file, piped stdin, or a WebSocket feed. The grid tails new rows, the headers update as they arrive, and your steps apply to the new rows as well.

```bash
sweet --follow events.ndjson                 # like tail -f, with columns
tail -f app.log | sweet --follow             # NDJSON, CSV, or plain lines
sweet wss://feed.example.com/ticks           # needs sweet-data[stream]
```

<kbd>Space</kbd> freezes the view (a counter shows how many rows have arrived since) and catches up again. <kbd>A</kbd> adds an alert, a SQL condition every new row should meet, and the rows that break it flash. Agents can add drift alerts (a null rate or a mean against a baseline) and `watch` a feed for them. [`examples/sensor_feed.py`](https://github.com/rich-iannone/sweet-data/blob/main/examples/sensor_feed.py) writes a demo feed whose readings start drifting partway through.

## Pipelines and the command line

Press <kbd>p</kbd> and the steps become a `.sweet.yaml` file, each one the line you'd write at <kbd>:</kbd>. Here are the three from the spreadsheet above (the file also records the source's schema and an id for each step):

```yaml
version: 2
name: signups
source:
  path: signups.parquet
  format: parquet
steps:
  - do: fill team down
  - do: "cast joined: Date"
  - do: dedupe
```

A step with no line of its own (editing a cell, say) is kept as its kind and parameters, like `kind: filter` and `params: {sql: revenue > 0}`, and Sweet reads both. A step can also have a `note:`, a line on why it's there, which `sweet demo` shows under the step's caption.

A sheet made in Sweet (with `sweet new`, <kbd>Ctrl</kbd>+<kbd>N</kbd>, a pasted table, or an agent's `create_sheet`) has no file behind it, so its pipeline keeps its rows as the source, as CSV text. Saving it with <kbd>p</kbd> keeps the whole sheet, and `sweet run` replays it on its own.

Run it again on new data, turn it into code for production, or check what it changed, with no TUI at all:

```bash
sweet run signups.sweet.yaml -i signups_2027.parquet -o clean.parquet   # replay it
sweet compile signups.sweet.yaml --to polars -o clean.py                # or sql, dbt, marimo
sweet diff before.parquet after.parquet --key id                        # what changed?
sweet run clean.sweet.yaml --follow -i events.ndjson -o clean.ndjson    # on a live stream
```

Or skip the pipeline file and write the steps in the command, as you would at <kbd>:</kbd>. `sweet do` prints the first rows of the result, `-o` writes all of them to a file, and `--save` keeps the steps as a pipeline:

```bash
sweet do sales.csv "filter revenue > 0" "sort -revenue"                  # the first rows
sweet do sales.csv "filter region = 'West' | select region, revenue" -o west.csv
sweet do sales.csv "dedupe on order_id" --save clean.sweet.yaml          # replay it with sweet run
```

To look at data without opening the viewer, `sweet peek` prints each column's name, type, share of nulls, and a sparkline of its values (over all the rows), with the first rows below, as plain text fitted to the terminal. It stays under a budget of tokens, showing fewer rows (then fewer columns) to fit, so an agent in a chat can look at your data and show you what it saw:

```bash
sweet peek sales.csv                       # the first 10 rows, under each column's header
sweet peek sales.csv -n 5 -c region,revenue
sweet peek shop.duckdb --table orders --budget 500
```

`sweet do`, `sweet run`, and `sweet query` print their results the same way. Every command takes `--json` and prints what it did as JSON, and every command has the same exit codes: 0 when it did its job, 1 when it ran and found something (a rule that failed in `sweet validate`, changes in `sweet diff`, personal data in `sweet detect-pii`, a step that failed), and 2 when it couldn't run (a missing file or a bad option, say). An error is one line; set `SWEET_DEBUG=1` to see its traceback.

There's more for scripts and CI: `sweet profile`, `sweet validate` (exiting 1 when a rule with the severity `error` fails), `sweet detect-pii`, `sweet gt` for a [Great Tables](https://posit-dev.github.io/great-tables/) HTML table, and others in `sweet --help`.

Steps can summarize and reshape, too: `aggregate`, `count`, `pivot` and `unpivot`, `split` and `combine` columns, `bin` numbers into ranges, `slice` and `sample` rows, and `concat` another file's rows below. Like the others, they compile to Polars and to SQL, and agents can use them. These two make a table of revenue with a row for each region and a column for each month:

```yaml
steps:
  - do: "aggregate by region, month: total = sum(revenue)"
  - do: "pivot region by month: total"
```

## Tables, rules, and plugins

Steps get the data into shape, and table steps then make it a presentation table for a report, with [Great Tables](https://posit-dev.github.io/great-tables/): a title, column labels, numbers formatted as money or percentages, colors, and notes. The table panel shows it beside the grid (as it's published, in a terminal that shows images), and `sweet do` or `sweet run` saves it for Word or RTF, as a web page, a PNG or PDF, or a Typst or LaTeX document. The `tabulate` step makes a clinical study's tables, a column for each arm and a row for each statistic, as Table 14.1.1 is.

```bash
sweet do sales.csv "aggregate by region: revenue = sum(revenue)" "title 'Revenue by region'" "format revenue currency USD" -o revenue.docx
```

`sweet sales.csv --rules checks.yaml` checks each sheet against data quality rules as you work (<kbd>V</kbd> shows them), and each preview says what its change would do to them: which rule it fixes, and which it breaks, before you accept it. <kbd>B</kbd> opens the sheet in your browser, as a page that follows the viewer: the grid, the steps and proposals, the rules, the table, and the plot. You can edit, copy, and paste cells there too.

A plugin is a package that adds steps, file formats, sources, panels, or commands, and Sweet finds it once it's installed. Four come from the same place as Sweet: `sweet-greenwood` (survival models), `sweet-whittaker` (GAMs), `sweet-edgecase` (graphs), and `sweet-glassdelta` (meta-analyses), each with its results as sheets and a panel that draws them. `sweet-labs` has Sweet's experimental commands (`sweet scan`, `sweet synthesize`, `sweet nl`, and the rest). `sweet plugins list` shows what's installed, and the [docs](https://rich-iannone.github.io/sweet-data/user-guide/plugins.html) show how to write one.

## From Python

The same workspace, steps, and pipelines are a Python API:

```python
from sweet import Workspace

ws = Workspace()
ws.load("sales.csv")
ws.do("filter revenue > 0 | sort -revenue")  # Steps as lines, as at `:`
ws.select("region", "revenue")               # or as methods

ws.export("clean.parquet")
ws.save_pipeline("sales.sweet.yaml")  # Replay it with `sweet run`
print(ws.pipeline().to_sql())         # One DuckDB query, step by step
```

## Why Sweet Data?

| You want to | Usually | With Sweet Data |
|---|---|---|
| Look at a 10-million-row Parquet file | Start Python, read it, and print `.head()` | `sweet trips.parquet`, and it's on screen in under a second |
| See what's in a bucket | Download the files first | `sweet s3://bucket/events/*.parquet` scans them where they are |
| Look around a database | Open a SQL client and query table by table | `sweet shop.duckdb`, with every table and view a sheet |
| Tidy up a spreadsheet export | Fix it by hand, with no record of what you did | Previewed steps, saved as a pipeline you can rerun next month |
| Put the cleanup into production | Rewrite it as code | `sweet compile` writes it as Polars, SQL, a dbt model, or a marimo notebook |
| Get an agent's help | Paste rows into a chat, or let it change files you can't see | It works in your view, and nothing changes until you accept |
| Keep an eye on a feed | `tail -f` and squint | `sweet --follow`, with columns, live headers, and alerts |

## Features

| Feature | Details |
|---------|---------|
| **Formats** | Parquet, CSV, TSV, JSON, NDJSON, Arrow (Feather), Avro, and Excel |
| **Sources** | Files, globs, directories, S3, GCS, Azure, Hugging Face, HTTP(S), stdin, growing files, and WebSockets |
| **Databases** | DuckDB and SQLite files, and Postgres and MySQL servers, read-only: each table and view a sheet, and SELECTs in the database's own SQL |
| **Big data** | Lazy scans with Polars, so huge and remote data opens at once; statistics over every row fill in the background |
| **Column headers** | Each column's type, share of nulls, and a sparkline of its values |
| **Inspector and overview** | <kbd>i</kbd> for one column's distribution and statistics, <kbd>o</kbd> for every column at once |
| **Frequency and pivot sheets** | <kbd>#</kbd> for a sheet of a column's values and their counts, <kbd>W</kbd> to build a pivot sheet; <kbd>f</kbd> on either filters the sheet it came from |
| **SQL over the sheets** | <kbd>Q</kbd> for a DuckDB query over all the open sheets, with completion of the sheets, their columns, and SQL's keywords: a step of the sheet, or a join of sheets as a new one that replays |
| **Plots** | <kbd>P</kbd> for a histogram, a scatter plot, or a line chart: in braille, as an image in terminals that show them, and as SVG in the HTML view; kept in the pipeline, for `sweet run -o plot.png` |
| **Editing** | Cells, blocks of cells, rows, and columns, each a step you can undo; new sheets from scratch (`sweet new`) |
| **Previews** | Casts, fills, dedupes, replacements, and SQL or Polars steps show what they'd change first |
| **Find and replace** | Text, whole cells, or a regular expression, in the sheet or the selected columns |
| **Clipboard** | Copy cells as tab-separated text; paste values, or tables from a spreadsheet or a web page |
| **Steps** | Undo and redo, switch off, reorder, edit, view the data as of any step, or branch a new sheet |
| **Command line** | <kbd>:</kbd> to write steps as lines (`filter revenue > 0 \| sort -revenue`), with completion; the same lines in pipelines, `sweet do`, agents' proposals, and Python |
| **Reshaping** | Aggregate, pivot and unpivot, split and combine columns, bin, slice, sample, and stack files, as steps |
| **Code** | Any pipeline as a Polars script, DuckDB SQL, a dbt model, or a marimo notebook |
| **Tables** | Presentation tables made with Great Tables, saved as Word, RTF, HTML, PNG, PDF, Typst, or LaTeX; clinical tables with `tabulate` |
| **Rules** | Data quality checks in the viewer and in `sweet validate`; previews say what each change does to them |
| **HTML view** | <kbd>B</kbd> for the sheet in your browser, following the viewer |
| **Live data** | Follow files, stdin, and WebSockets; freeze and catch up; alerts on new rows, and drift alerts |
| **Agents** | An MCP server that attaches to your viewer, in read-only, propose, or auto mode |
| **Privacy** | Mask columns from agents by hand, or everything that looks like personal data |
| **Headless** | `sweet run`, `do`, `compile`, `diff`, `profile`, `validate`, and more, for scripts and CI |
| **Python API** | `Workspace`, with the same steps, previews, and pipelines |
| **Plugins** | Steps, formats, sources, panels, and commands, as packages: survival models, GAMs, graphs, and meta-analyses from the first-party ones |

Sweet Data is built on [Polars](https://pola.rs), [DuckDB](https://duckdb.org), and [Textual](https://textual.textualize.io).

## Contributing

There are many ways to contribute, from fixing typos and filing issues to sending pull requests with code. All of them are appreciated. This project is released with a [Contributor Code of Conduct](https://github.com/rich-iannone/sweet-data/blob/main/.github/CODE_OF_CONDUCT.md), and by taking part you agree to abide by its terms.

## License

MIT
