"""`sweet mcp`: a small MCP tool surface for working in a Sweet session.

The server either attaches to a running viewer (the person sees everything the
agent does, and agent changes arrive as proposals) or runs a headless session
of its own. Tools return compact text to keep agent context small.

    sweet mcp                 # attach to the most recent session, else headless
    sweet mcp --attach demo   # attach to the session named "demo"
    sweet mcp --headless      # never attach
    sweet mcp --launch data.csv   # open a viewer in a pane beside the agent, then attach
    sweet mcp --labs          # also expose sweet-labs' larger tool set (headless only)
    sweet mcp --mode propose  # the agent mode while headless (default: auto)

Started with no viewer running, the server attaches to the first one the person opens, as
long as the agent hasn't opened data of its own yet; `attach` reaches one later.

A headless session reads `.sweet/policy.yaml` as the viewer does (its masks, and its mode).
With nobody there to accept proposals, it starts in auto mode, so the agent's steps apply
(each still journaled and undoable) unless the file or `--mode` says otherwise. Attached to
a viewer, the agent works in the viewer's mode, which the person sets.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, ImageContent, ListToolsResult, TextContent, Tool

#: What a tool returns: text, or text and an image (`table`'s PNG)
Content = list[TextContent | ImageContent]

from .. import __version__
from ..core.policy import Policy, PolicyError
from ..core.session import ControlError, Session, SessionError
from ..core.text_form import FORMS, TABLE_FORMS
from .client import RemoteError, SessionClient
from .launch import NAMES, LaunchError, open_pane, viewer_command
from .registry import find_session, list_sessions

STEP_INTRO = (
    "A step is a line, like \"filter revenue > 0\": its kind, then its parts. "
    "Columns are bare names, or in double quotes (\"unit price\"), and a..b is the "
    "columns from a to b; text is in single quotes ('East'). Conditions, new values, and "
    "aggregates are DuckDB SQL; types are Polars names (Int64, Float64, String, Boolean, "
    "Date, Datetime, ...). In each form, [x] is optional, a|b is either, and ... is more of "
    "the same:"
)
STEP_EXAMPLES = ("cast", "aggregate", "pivot")
#: What follows the forms and examples, paragraph by paragraph
STEP_NOTES = (
    "sort's -col (or col desc) is descending. cast's numbers in text reads text like "
    '"$1,234.50" as a number; or null makes what doesn\'t fit null (else it\'s an error). '
    "fill down|up fills a null from above|below; in order of uses that row order, not moving "
    "rows. replace cells matches whole "
    "values (read as each column's type); in regex, $1 in the new text is group 1. dedupe "
    "compares all columns (or those given) and keeps the first. A pivot's row cols identify a row "
    "(default: all the others), its agg is first, last, sum, mean, min, max, median, or "
    "count (count() counts rows), and a bare col is its first value. unpivot makes columns "
    "variable and value (by default), keeping the others. split's last name "
    "gets the rest; keep keeps the column too. bin at puts numbers in ranges between "
    "edges (labels: one more than the edges; closed left for [a, b)); every gives each "
    "range's lower edge; into is {col}_bin by default. slice's i is 0-based (from -5 counts "
    "from the end). sample's seed is 0 by default. join reads a lookup file (left by "
    "default); concat puts a file's rows below. window_agg intervals: 30s, 1m, 1h, "
    "1d, 1w, ... tabulate summarizes by group, like a study's demographics table (numbers: n, "
    "mean (SD), median, min, max; others: count (%)). One step per call: propose them in turn.",
    "Cell edits are objects, {kind, params}: "
    "edit_cell {row, column, value}; "
    "edit_cells {columns, rows (null: a new row), values (a list per row) | value}; "
    "insert_row {values: {col: value}, index? (default: the end)}; delete_rows {rows}. "
    "Rows are 0-based positions (view's # column). Any step can be an object, which can "
    "also say what no line does: mutate {column, sql | expr, position? (0-based, for a new "
    "column)}; filter {sql | expr}; sql {query, table? (the input's name, default df)}; expr "
    "is a Polars expression, like pl.col(\"revenue\") > 0.",
    "Every step exports to Polars, and to SQL (and dbt) but cell edits, polars and expr "
    "steps, joins and concats of a file not CSV, Parquet, or JSON, and steps that need a "
    "pivot's columns.",
)
#: Table steps, introduced (their forms follow) and then explained
TABLE_INTRO = (
    "Table steps say how the data is shown as a table (with Great Tables), leaving the data "
    "as it is: each previews as the table, in text. Their forms:"
)
TABLE_EXAMPLES = ("format", "color", "style", "highlight")
TABLE_NOTES = (
    "Table steps apply in order, after the data steps. stub, stubhead, group, options, "
    "theme, interactive, and locale apply to the whole table. A group's labels are text: a "
    "where compares its column to text, in quotes. format's unscaled is for percentages "
    "already out of 100; a palette is a list of colors (or one named palette, like "
    "'viridis'), over the domain (default: the data's range). merge's pattern names its "
    "columns by place ({0} is the first); summary rows take their format from as, not the "
    "column's. highlight styles the cells whose values pass its when (with row or column, "
    "the rows or columns they're in). spanners splits the columns' names by delim (default "
    "'.') into spanners. theme's dark colors are for dark mode; theme brand reads _brand.yml "
    "(it needs brand_yml). interactive is the HTML's alone: a PNG shows its first page. gt "
    "is Great Tables methods on gt, for what no line says (gt.tab_options(...), say).",
)
#: Table steps, as propose_step's help names them: the table tool gives their forms
TABLE_POINTER = (
    "Table steps say how the data is shown as a table (with Great Tables): "
    + ", ".join(TABLE_FORMS)
    + ". The table tool, with forms, gives their forms."
)
STEP_HELP = " ".join(
    (
        STEP_INTRO,
        "; ".join(form for form, _ in FORMS.values())
        + ". Examples: "
        + "; ".join(FORMS[kind][1] for kind in STEP_EXAMPLES)
        + ".",
        *STEP_NOTES,
        TABLE_POINTER,
    )
)
#: The table steps' forms, examples, and notes: what the table tool gives with forms
TABLE_HELP = " ".join(
    (
        TABLE_INTRO,
        "; ".join(form for form, _ in TABLE_FORMS.values())
        + ". Examples: "
        + "; ".join(TABLE_FORMS[kind][1] for kind in TABLE_EXAMPLES)
        + ".",
        *TABLE_NOTES,
    )
)
#: STEP_HELP as the docs site's reference shows it: its forms and examples listed, as code
STEP_HELP_FOR_READERS = "\n\n".join(
    (
        STEP_INTRO,
        "\n".join(f"- `{form}`" for form, _ in FORMS.values()),
        "Examples:",
        "\n".join(f"- `{FORMS[kind][1]}`" for kind in STEP_EXAMPLES),
        *STEP_NOTES,
        TABLE_INTRO,
        "\n".join(f"- `{form}`" for form, _ in TABLE_FORMS.values()),
        "Examples:",
        "\n".join(f"- `{TABLE_FORMS[kind][1]}`" for kind in TABLE_EXAMPLES),
        *TABLE_NOTES,
    )
)


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    # (No "required" when nothing is: every character here is in each agent's context)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    return schema | {"required": required} if required else schema


S, INT, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
SHEET = {"type": "string", "description": "Sheet name (default: the current sheet)"}
STEP = {"type": ["string", "object"], "description": "The step's line, or {kind, params}"}

TOOLS: list[Tool] = [
    Tool(
        name="status",
        description="Session status: agent mode (read-only/propose/auto), who has control, demo state, open sheets, and masks. grant (if there is one) says what you may reach: the sheets, the columns you may read, operations, kinds of steps, and exports. viewers and in_control (with more than one viewer) say who's viewing and whose viewer screen and command use. Check this first.",
        inputSchema=_obj({}),
    ),
    Tool(
        name="open",
        description="Open a file, glob, directory, or URL as a new sheet (Parquet, CSV, JSON, Excel, s3://, hf://, ...). follow=true (or a ws:// URL) opens it live: new rows keep arriving. A database (.duckdb, .sqlite, a postgres:// or mysql:// URL, or a trialforge:// mock clinical study) opens a sheet per table and view, read-only; pass table to open one. union_by_name=true reads a glob's or folder's files whose columns differ, matching them by name. The result says which sheet is now current: the one calls without sheet use.",
        inputSchema=_obj(
            {"target": S, "name": S, "follow": B, "table": S, "union_by_name": B}, ["target"]
        ),
    ),
    Tool(
        name="create_sheet",
        description='Make a new sheet, which becomes the current one: from rows (objects, like [{"region": "East", "revenue": 120}], or lists named by columns), a csv snippet (its first line the names, unless header=false), or just columns for an empty one. columns are names with optional types ("revenue: Int64"; String, Int64, Float64, Boolean, Date, Datetime, Time): they name list rows in order, and type the columns of objects and CSV. Untyped values keep their JSON kind (ISO dates like 2026-01-31 become dates); CSV columns are read as numbers, true/false, or dates where every value is one. Up to 10,000 cells: for more, write a file and open it. Allowed in every mode. The result shows the whole table; change it with propose_step.',
        inputSchema=_obj(
            {
                "rows": {"type": "array", "items": {"type": ["object", "array"]}},
                "csv": S,
                "columns": {"type": "array", "items": S},
                "header": B,
                "name": {"type": "string", "description": "Sheet name (default: untitled)"},
            }
        ),
    ),
    Tool(
        name="sheets",
        description="List open sheets with row counts, column types, masked columns, detected PII, and step counts.",
        inputSchema=_obj({}),
    ),
    Tool(
        name="view",
        description="Read a window of rows as a Markdown table. Use where (SQL) and sort (column names, '-col' for descending) to look around without changing data.",
        inputSchema=_obj(
            {
                "sheet": SHEET,
                "offset": INT,
                "limit": INT,
                "columns": {"type": "array", "items": S},
                "where": S,
                "sort": {"type": "array", "items": S},
            }
        ),
    ),
    Tool(
        name="profile",
        description="Column statistics: type, nulls, distinct values, min/max/mean/quantiles, top values. Masked columns show counts only.",
        inputSchema=_obj({"sheet": SHEET, "columns": {"type": "array", "items": S}}),
    ),
    Tool(
        name="query",
        description="Read-only SQL over open sheets (each table is named after its sheet). Results are capped.",
        inputSchema=_obj({"sql": S, "limit": INT}, ["sql"]),
    ),
    Tool(
        name="propose_step",
        description="Change the data, or its table, by adding a step. In 'propose' mode the person sees its preview and accepts or rejects it (wait returns the decision). Proposals stack: each builds on those pending. In 'auto' mode (where a headless session starts) it applies, unless it breaks one of the data's error rules: then it waits for the person. Returns a preview of its effect, on the rules too. note is a line for the person on why, shown with the step and saved in the pipeline file. "
        + STEP_HELP,
        inputSchema=_obj({"step": STEP, "sheet": SHEET, "note": S}, ["step"]),
    ),
    Tool(
        name="wait",
        description="Wait until the person has accepted or rejected your pending proposals (or the one with id proposal), up to timeout seconds (default 60, at most 300). Returns each decision (accepted, rejected, or dropped: a change before it made it fail) and what's still pending.",
        inputSchema=_obj({"proposal": S, "timeout": {"type": "number"}}),
    ),
    Tool(
        name="table",
        description="The sheet's table as its table steps make it (propose_step's result shows a proposal's), on its first rows (default 20), in text: cheap to call after each step. image: a PNG, as it's published. Masked columns stay masked. forms: the table steps' forms and examples, instead of the table.",
        inputSchema=_obj({"sheet": SHEET, "rows": INT, "image": B, "forms": B}),
    ),
    Tool(
        name="steps",
        description="List a sheet's steps, its table steps, and pending proposals. With action (toggle/remove/move/replace) and step_id, change an existing step or table step ('auto' mode only); move's index counts within its own list.",
        inputSchema=_obj(
            {"sheet": SHEET, "action": S, "step_id": S, "index": INT, "step": STEP}
        ),
    ),
    Tool(name="undo", description="Undo the last change ('auto' mode only).", inputSchema=_obj({})),
    Tool(
        name="redo",
        description="Redo the last undone change ('auto' mode only).",
        inputSchema=_obj({}),
    ),
    Tool(
        name="diff",
        description="Compare two sheets: schema changes, added/removed/changed rows (by key columns), changed cells per column.",
        inputSchema=_obj(
            {"before": S, "after": S, "key": {"type": "array", "items": S}}, ["before", "after"]
        ),
    ),
    Tool(
        name="get_selection",
        description="What the person has selected in the viewer (rows and columns, with values).",
        inputSchema=_obj({}),
    ),
    Tool(
        name="highlight",
        description="Point at a row (row id from view's # column), a column, or a cell in the viewer, with an optional note. clear=true removes your highlights.",
        inputSchema=_obj(
            {"sheet": SHEET, "row": INT, "column": S, "note": S, "color": S, "clear": B}
        ),
    ),
    Tool(
        name="export",
        description="Write the pipeline (what: pipeline, polars, python, r, sql, dbt, marimo; python and r make the table too), the data (what: data), or the table (what: table, as .html, .png, .pdf, .docx, .typ, .rtf, .tex, .svg, .pptx, .xlsx, or .txt). data and table are blocked while masks are active. Your grant may limit what and where (export_to); never into .sweet/, nor over a file a sheet was read from.",
        inputSchema=_obj({"path": S, "what": S, "sheet": SHEET}, ["path"]),
    ),
    Tool(
        name="screen",
        description="What's on the person's screen: sheet, visible rows, cursor, sort, open panels, preview, steps. With several viewers, it's the screen of the one in control (viewer says whose).",
        inputSchema=_obj({}),
    ),
    Tool(
        name="command",
        description="Run a viewer command by id (e.g. view.sort_ascending, panel.inspector, panel.steps, panel.overview, filter.equal). screen shows the cursor it acts on (with several viewers, the one in control's).",
        inputSchema=_obj({"id": S}, ["id"]),
    ),
    Tool(
        name="set_policy",
        description="Tighten governance: mask a column (method: redact/hash/partial/null), turn on mask_pii, or lower the agent mode. Agents can't loosen policy.",
        inputSchema=_obj({"mask": S, "method": S, "mask_pii": B, "mode": S}),
    ),
    Tool(
        name="demo",
        description="Demonstrate in the viewer: action start (mode continuous|step, speed 0.25-4), narrate (text shown to the person), or end. While a demo is on, each step you propose shows its diff in the grid with a caption (its label, what it did, and its note) and space accepts it. export what=pipeline saves the steps, notes and all, as a lesson; action play (path: a pipeline file, absolute or from the viewer's folder) opens one in the viewer for the person to step through, or returns it as text without a viewer.",
        inputSchema=_obj(
            {"action": S, "mode": S, "speed": {"type": "number"}, "text": S, "path": S},
            ["action"],
        ),
    ),
    Tool(
        name="watch",
        description="Wait for the next alert on live (streaming) data, up to timeout seconds (default 30). Returns the alert with sample rows, or a status update if nothing fired. Call it in a loop to monitor a feed.",
        inputSchema=_obj({"sheet": SHEET, "timeout": {"type": "number"}}),
    ),
    Tool(
        name="alerts",
        description='List live checks and recent alerts, or add one with rule: {"sql": "temp_c < 60"} (a condition every row should meet) or {"column": "temp_c", "stat": "null_rate"|"mean", "threshold": 0.1, "window": 1000} (drift from the first window).',
        inputSchema=_obj({"sheet": SHEET, "rule": {"type": "object"}}),
    ),
    Tool(
        name="launch_session",
        description=f"Open a viewer on the given targets in a new pane beside yours ({NAMES}) and attach to it, so the person can watch and approve changes. Elsewhere, it says what to ask the person to run.",
        inputSchema=_obj({"targets": {"type": "array", "items": S}}),
    ),
    Tool(
        name="attach",
        description='Attach to a viewer the person has open (a session name, or the most recent), so they see your work there. Use it when status shows "ui": false and the person has opened Sweet since.',
        inputSchema=_obj({"name": S}),
    ),
]


#: Each parameter without a description of its own, described for the docs site's reference,
#: with its default (an agent reads them in the tool's description)
PARAM_HELP: dict[str, dict[str, tuple[str, Any]]] = {
    "open": {
        "target": ("A file, glob, directory, or URL, or a database's file or URL", None),
        "name": ("The sheet's name (default: from the file's name)", None),
        "follow": ("Open it live, so that new rows keep arriving", False),
        "table": ("A database's one table or view to open (default: all of them)", None),
        "union_by_name": (
            "Read a glob's or folder's files whose columns differ, matching them by name",
            False,
        ),
    },
    "create_sheet": {
        "rows": ("The rows: objects, or lists in the order of columns", None),
        "csv": ("A CSV snippet, its first line the column names (unless header is false)", None),
        "columns": ('Column names, with optional types ("revenue: Int64")', None),
        "header": ("Whether the CSV's first line is the column names", True),
    },
    "view": {
        "offset": ("The first row to show", 0),
        "limit": ("How many rows to show", 20),
        "columns": ("The columns to show (default: all of them)", None),
        "where": ("A SQL condition for the rows to show (in this view only: not a step)", None),
        "sort": ("Columns to sort this view by, '-col' for descending (not a step)", None),
    },
    "profile": {"columns": ("The columns to describe (default: all of them)", None)},
    "query": {
        "sql": ("A query over the open sheets, each a table named after its sheet", None),
        "limit": ("The most rows to return", 50),
    },
    "propose_step": {
        "note": ("One line for the person about why, kept with the step", None),
    },
    "wait": {
        "proposal": ("One proposal's id, to wait for it alone (default: all of yours)", None),
        "timeout": ("The most seconds to wait, up to 300", 60),
    },
    "table": {
        "rows": ("How many of the data's first rows the table shows", 20),
        "image": ("The table as a PNG, as it's published, rather than in text", False),
        "forms": ("The table steps' forms and examples, rather than the table", False),
    },
    "steps": {
        "action": ("toggle, remove, move, or replace (default: list the steps)", None),
        "step_id": ("The id of the step to change", None),
        "index": ("Where move puts the step (0-based)", None),
    },
    "diff": {
        "before": ("The sheet before", None),
        "after": ("The sheet after", None),
        "key": ("Columns naming each row (without them, rows are matched whole)", None),
    },
    "highlight": {
        "row": ("A row, by its id in view's # column", None),
        "column": ("A column, by its name", None),
        "note": ("A note to show with it", None),
        "color": ("yellow, red, green, blue, magenta, or cyan", "yellow"),
        "clear": ("Remove your highlights instead", False),
    },
    "export": {
        "path": ("The file to write", None),
        "what": (
            "data, table, or the pipeline as pipeline, polars, python, r, sql, dbt, or marimo "
            "(by default, the table for a table's file, like .png or .pdf, else the data)",
            None,
        ),
    },
    "command": {"id": ("The command's id, like view.sort_ascending", None)},
    "set_policy": {
        "mask": ("A column to mask from agents", None),
        "method": ("How to mask it: redact, hash, partial, or null", "redact"),
        "mask_pii": ("Mask each column that looks like personal data", None),
        "mode": ("The agents' mode, no higher than it is: read-only, propose, or auto", None),
    },
    "demo": {
        "action": ("start, narrate, end, or play", None),
        "mode": ("start's mode: continuous, or step (each action waits for Space)", "continuous"),
        "speed": ("start's speed, from 0.25 to 4", 1.0),
        "text": ("narrate's text, shown to the person", None),
        "path": ("play's lesson: a pipeline file, absolute or from the viewer's folder", None),
    },
    "watch": {"timeout": ("The most seconds to wait", 30)},
    "alerts": {"rule": ("A check to add, of either kind (default: list them)", None)},
    "launch_session": {"targets": ("What the viewer opens, as `sweet` takes them", None)},
    "attach": {"name": ("The viewer's session name (default: the most recent)", None)},
}


def _for_readers(tool: Tool) -> Tool:
    """A tool as the docs site's reference shows it: each parameter described, its list of
    types written out ("string or object", as Great Docs reads a type as one name), the step
    forms listed, its first sentence kept whole, its JSON shown as code, and any other
    `<placeholder>` written so it doesn't read as an HTML tag."""
    described = PARAM_HELP.get(tool.name, {})
    properties = {}
    for name, p in tool.input_schema.get("properties", {}).items():
        if isinstance(p.get("type"), list):
            p = p | {"type": " or ".join(p["type"])}
        if name in described:
            description, default = described[name]
            p = p | {"description": description}
            if default is not None:
                p = p | {"default": default}
        properties[name] = p
    schema = tool.input_schema | {"properties": properties}
    description = (tool.description or "").replace(STEP_HELP, STEP_HELP_FOR_READERS)
    # Great Docs ends a tool's summary at its first ". ", so "e.g. " would end it too
    description = description.replace("(e.g. ", "(such as ")
    # JSON as code, so its quotes aren't made curly
    description = re.sub(r'\[?\{"[^{}]*\}\]?', lambda m: f"`{m.group(0)}`", description)
    description = re.sub(r"`[^`]*`|<(?=[A-Za-z])", _escape_tag, description)
    return tool.model_copy(update={"input_schema": schema, "description": description})


def _escape_tag(match: re.Match[str]) -> str:
    """A code span as it is, and a `<` that would open a tag as `&lt;`."""
    return "&lt;" if match.group(0) == "<" else match.group(0)


async def _list_tools(ctx: Any, params: Any) -> ListToolsResult:
    return ListToolsResult(tools=[_for_readers(t) for t in TOOLS])


#: The tools, listed by a server that runs none: the docs site's MCP reference reads it
#: (`serve` runs a `SweetMCP`'s own server)
catalog = Server("sweet", version=__version__, on_list_tools=_list_tools)

TOOL_METHODS = {
    "status": "status",
    "open": "open",
    "create_sheet": "create_sheet",
    "sheets": "sheets",
    "view": "view",
    "profile": "profile",
    "query": "query",
    "propose_step": "propose_step",
    "undo": "undo",
    "redo": "redo",
    "diff": "diff",
    "get_selection": "get_selection",
    "export": "export",
    "table": "table",
    "screen": "screen",
    "command": "command",
    "set_policy": "set_policy",
}


def _with_plugin_steps(tool: Tool) -> Tool:
    """propose_step with the steps the installed plugins add (each one's form and example)."""
    from ..core.text_form import plugin_forms

    forms = plugin_forms()
    if not forms:
        return tool
    steps = "; ".join(form for form, _ in forms.values())
    examples = "; ".join(example for _, example in forms.values())
    description = f"{tool.description} Plugins' steps: {steps}. Examples: {examples}."
    return tool.model_copy(update={"description": description})


#: What `--labs` needs, if it isn't installed
NO_LABS = (
    "--labs is the larger tool set of the sweet-labs plugin, which isn't installed: "
    "pip install sweet-labs"
)


def legacy_tools() -> Any:
    """The larger tool set (`--labs`): sweet-labs' MCP server module.

    Raises:
        RuntimeError: If sweet-labs isn't installed.
    """
    try:
        from sweet_labs import mcp as legacy
    except ImportError as e:
        if (e.name or "").partition(".")[0] != "sweet_labs":
            raise
        raise RuntimeError(NO_LABS) from None
    return legacy


class LocalBackend:
    """A headless session in this process."""

    def __init__(self, session: Session, author: str) -> None:
        self.session = session
        self.author = author
        self.attached = False
        session.connect(author, {"client": author.removeprefix("agent:"), "headless": True})

    async def call(self, method: str, /, **params: Any) -> Any:
        if method in (
            "open",
            "create_sheet",
            "propose_step",
            "highlight",
            "narrate",
            "command",
            "undo",
            "redo",
            "step_action",
            "play",
        ):
            await self.session.gate(self.author)
        try:
            result = getattr(self.session, method)(**params, author=self.author)
            if inspect.isawaitable(result):
                result = await result
        except PolicyError as e:
            self.session.refused(self.author, method, str(e), params.get("sheet"))
            raise
        return result


class RemoteBackend:
    """A running viewer's session, over its socket."""

    def __init__(self, client: SessionClient) -> None:
        self.client = client
        self.attached = True

    async def call(self, method: str, /, **params: Any) -> Any:
        return await self.client.call(method, **params)


class SweetMCP:
    def __init__(
        self,
        backend: Any,
        *,
        labs: bool = False,
        author: str = "agent:mcp",
        find_viewer: bool = False,
    ) -> None:
        self.backend = backend
        self.labs = labs and isinstance(backend, LocalBackend)
        self.author = author
        #: Attach to the first viewer that starts, until the headless session has data
        self.find_viewer = find_viewer and not self.labs
        self.server = Server(
            "sweet",
            version=__version__,  # (Clients show it, and it's empty without one)
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )
        if self.labs:
            self._legacy = legacy_tools()
            self._legacy.use_workspace(backend.session.workspace)

    async def list_tools(self) -> list[Tool]:
        tools = [_with_plugin_steps(t) if t.name == "propose_step" else t for t in TOOLS]
        if self.labs:
            tools += await self._legacy.list_tools()
        return tools

    async def _on_list_tools(self, ctx: Any, params: Any) -> ListToolsResult:
        return ListToolsResult(tools=await self.list_tools())

    async def _on_call_tool(self, ctx: Any, params: Any) -> CallToolResult:
        """Tool failures go back to the agent as error results, not protocol errors."""
        try:
            content = await self.call_tool(params.name, params.arguments)
        except Exception as e:
            return CallToolResult(content=[TextContent(type="text", text=str(e))], is_error=True)
        return CallToolResult(content=content)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None) -> Content:
        args = dict(arguments or {})
        if self.labs and name.startswith("sweet_"):
            return await self._legacy.call_tool(name, args)
        try:
            text = await self._run(name, args)
        except (
            PolicyError,
            ControlError,
            SessionError,
            RemoteError,
            ConnectionError,
            ValueError,
        ) as e:
            raise RuntimeError(str(e)) from e
        return [TextContent(type="text", text=text)] if isinstance(text, str) else text

    async def _run(self, name: str, args: dict[str, Any]) -> str | Content:
        if name == "launch_session":
            return await self._launch(args.get("targets") or [])
        if name == "attach":
            status = await self._attach(args.get("name"))
            return f"Attached to session '{status['session']}'.\n" + _json(status)
        found = await self._find_viewer() if self.find_viewer else None
        result = await self._call(name, args)
        if found:
            said = f"(Attached to the viewer the person opened: session '{found}'.)\n"
            if isinstance(result, str):
                return said + result
            result[0].text = said + result[0].text
        return result

    async def _call(self, name: str, args: dict[str, Any]) -> str | Content:
        call = self.backend.call
        if name == "steps":
            action = args.pop("action", None)
            if action:
                result = await call("step_action", action=action, **args)
            else:
                result = await call("steps", sheet=args.get("sheet"))
            return _format_steps(result)
        if name == "highlight":
            if args.pop("clear", False):
                return _json(await call("clear_highlights"))
            return _json(await call("highlight", **args))
        if name == "demo":
            action = args.get("action")
            if action == "start":
                return _json(
                    await call(
                        "start_demo",
                        mode=args.get("mode", "continuous"),
                        speed=args.get("speed", 1.0),
                    )
                )
            if action == "narrate":
                return _json(await call("narrate", text=args.get("text", "")))
            if action == "end":
                return _json(await call("end_demo"))
            if action == "play":
                if not args.get("path"):
                    raise ValueError("demo action play needs path: the lesson's pipeline file")
                return _format_play(await call("play", path=args["path"]))
            raise ValueError("demo action must be start, narrate, end, or play")
        if name == "command":
            return _json(await call("command", command_id=args["id"]))
        if name == "watch":
            return _json(
                await call("watch", sheet=args.get("sheet"), timeout=args.get("timeout", 30))
            )
        if name == "wait":
            result = await call(
                "wait", proposal=args.get("proposal"), timeout=args.get("timeout", 60)
            )
            return _format_wait(result)
        if name == "alerts":
            if args.get("rule"):
                return _json(await call("add_alert", rule=args["rule"], sheet=args.get("sheet")))
            return _json(await call("alerts", sheet=args.get("sheet")))
        if name == "table" and args.pop("forms", False):
            return TABLE_HELP
        if name == "table" and args.pop("image", False):
            result = await call("table_image", **args)
            return [
                TextContent(type="text", text=_format_table(result)),
                ImageContent(type="image", data=result["png"], mime_type="image/png"),
            ]
        if name not in TOOL_METHODS:
            raise ValueError(f"Unknown tool '{name}'")
        result = await call(TOOL_METHODS[name], **args)
        if name == "view":
            return _format_view(result)
        if name == "create_sheet":
            return _format_created(result)
        if name == "query":
            return result["markdown"]
        if name == "profile":
            return _format_profile(result)
        if name == "propose_step":
            return _format_proposal(result)
        if name == "table":
            return _format_table(result)
        if name == "get_selection":
            return result.get("markdown") or "Nothing is selected."
        if name == "screen":
            markdown = result.pop("visible_markdown", None)
            return _json(result) + (f"\n\nVisible rows:\n{markdown}" if markdown else "")
        return _json(result)

    async def _launch(self, targets: list[str]) -> str:
        name = f"agent-{int(time.time()) % 100000}"
        ask = (
            f"Ask the person to run `{shlex.join(['sweet', *targets])}` in a terminal beside "
            "you, then call attach."
        )
        try:
            launcher = await asyncio.to_thread(open_pane, viewer_command(name, targets))
        except LaunchError as e:
            raise ValueError(f"Can't open a pane here: {e}. {ask}") from e
        for _ in range(300):
            if find_session(name) is not None:
                await self._attach(name)
                return (
                    f"Opened a viewer in a {launcher.name} pane beside you and attached to "
                    f"session '{name}'. The person can watch and approve changes there."
                )
            await asyncio.sleep(0.1)
        raise ValueError(f"The viewer didn't start within 30 seconds. {ask}")

    async def _attach(self, name: str | None) -> dict[str, Any]:
        """Work in a running viewer's session from now on."""
        if find_session(name) is None:
            running = [info.name for info in list_sessions()]
            raise ValueError(
                (f"No viewer is running as session '{name}'" if name else "No viewer is running")
                + (f" (running: {', '.join(running)})" if running else "")
                + ". Ask the person to run `sweet <data>` beside you, or call launch_session."
            )
        client = await SessionClient.connect(name, client=self.author.removeprefix("agent:"))
        previous, self.backend = self.backend, RemoteBackend(client)
        self.find_viewer = False
        if isinstance(previous, RemoteBackend):
            await previous.client.close()
        else:  # (Its audit log, if it keeps one, says the agent left it)
            previous.session.disconnect(self.author)
        return client.status

    async def _find_viewer(self) -> str | None:
        """Attach to a viewer the person opened after the agent started, unless the agent
        has opened data here (which attaching would leave behind). Returns its name."""
        backend = self.backend
        if not isinstance(backend, LocalBackend) or backend.session.workspace.sheet_names:
            self.find_viewer = False
            return None
        if find_session() is None:
            return None
        try:
            status = await self._attach(None)
        except (ConnectionError, OSError, RemoteError, ValueError):
            return None  # (It may have just quit; stay headless and look again next time)
        return status.get("session")


def _json(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":"))


def _format_view(r: dict[str, Any]) -> str:
    end = r["offset"] + r["returned"]
    masked = f" · masked: {', '.join(r['masked'])}" if r.get("masked") else ""
    return f"{r['sheet']}: rows {r['offset']}–{end} of {r['total_rows']:,}{masked}\n{r['markdown']}"


def _format_created(r: dict[str, Any]) -> str:
    rows, columns = r["rows"], r["columns"]
    shape = f"{rows:,} row{'s' if rows != 1 else ''} × {len(columns)} column"
    shape += "s" if len(columns) != 1 else ""
    types = ", ".join(f"{name} {dtype}" for name, dtype in columns.items())
    head = f"Made the sheet '{r['sheet']}': {shape} ({types}). {r['note']}"
    if r.get("masked"):
        head += f"\nMasked: {', '.join(r['masked'])}"
    return f"{head}\n{r['markdown']}" if rows else head


def _format_profile(r: dict[str, Any]) -> str:
    lines = [f"{r['sheet']}:"]
    for name, st in r["columns"].items():
        parts = [f"{st['dtype']}", f"nulls {st['null_fraction']:.1%}"]
        if st.get("n_unique") is not None:
            parts.append(f"{'' if st.get('distinct_exact') else '~'}{st['n_unique']:,} distinct")
        if st.get("masked"):
            parts.append(f"MASKED ({st['masked']})")
        else:
            if st.get("min") is not None:
                parts.append(f"range {st['min']} … {st['max']}")
            if st.get("mean") is not None:
                parts.append(f"mean {st['mean']:.6g}")
            if st.get("quantiles"):
                parts.append("q25/50/75 " + "/".join(str(v) for v in st["quantiles"].values()))
            if st.get("top_values"):
                parts.append("top " + ", ".join(f"{v}({c})" for v, c in st["top_values"][:5]))
        lines.append(f"- {name}: " + "; ".join(parts))
    return "\n".join(lines)


def _format_steps(r: dict[str, Any]) -> str:
    lines = [f"{r['sheet']} steps:"]
    numbered = [(str(n), s) for n, s in enumerate(r["steps"], 1)]
    numbered += [(f"T{n}", s) for n, s in enumerate(r.get("table", []), 1)]
    for n, s in numbered:
        mark = "" if s.get("enabled", True) else " (disabled)"
        lines.append(f"{n}. [{s['id']}] {s['label']}{mark} — {s['author']}")
    for p in r.get("proposals", []):
        stage = "table step " if p.get("stage") == "table" else ""
        lines.append(
            f"proposed {stage}[{p['id']}] {p['label']} — {p['author']} (waiting for the person)"
        )
    return "\n".join(lines) if len(lines) > 1 else f"{r['sheet']}: no steps yet"


def _said(r: dict[str, Any]) -> str:
    """A proposal's or step's label, as the person sees it, if the result has it."""
    return f": {r['label']}" if r.get("label") else ""


def _format_proposal(r: dict[str, Any]) -> str:
    preview = r.get("preview", {})
    if r["status"] == "proposed":
        under = r.get("stacked_on", 0)
        stack = f", on top of {under} pending proposal{'s' if under != 1 else ''}" if under else ""
        decides = f". {r['held']}" if r.get("held") else "; the person will accept or reject it."
        head = (
            f"Proposed{_said(r)} (id {r['proposal']}{stack}){decides} Propose more, or call "
            "wait for the decision."
        )
    else:
        head = f"Applied{_said(r)} (step {r['step']})."
    text = f"{head}\nEffect: {preview.get('effect') or preview.get('summary', '')}"
    if r.get("rules"):
        text += "\nRules: " + "; ".join(r["rules"])
    if preview.get("samples"):
        text += "\nExamples: " + _json(preview["samples"])
    if preview.get("table"):
        text += "\n" + _drawn(preview)
    if r.get("note"):
        text += f"\n{r['note']}"
    return text


def _format_table(r: dict[str, Any]) -> str:
    n = r["steps"]
    steps = f"{n} table step{'s' if n != 1 else ''}" if n else "no table steps yet"
    what = f"{r['sheet']}: the table ({steps}), rows 0–{r['rows_shown']}"
    if r.get("size"):
        what += ", as a PNG of {} × {} px (as it's published, in light colors)".format(*r["size"])
    return "\n".join(line for line in (what, _drawn(r)) if line)


def _drawn(r: dict[str, Any]) -> str:
    """A table drawn in text (if it is: not as a PNG), after what of it is masked (and the
    table steps it's drawn without, for that)."""
    lines = [f"Masked: {', '.join(r['masked'])}"] if r.get("masked") else []
    if r.get("left_out"):
        lines.append("Drawn without (they don't fit masked values): " + "; ".join(r["left_out"]))
    return "\n".join([*lines, *([r["table"]] if r.get("table") else [])])


def _format_play(r: dict[str, Any]) -> str:
    steps = f"{r['steps']} step{'s' if r['steps'] != 1 else ''}"
    if r["status"] == "playing":
        return f"Playing the lesson {r['lesson']} ({steps}). {r['note']}\n{r['outline']}"
    return f"{r['note']}\n{r['text']}"


def _format_wait(r: dict[str, Any]) -> str:
    lines = []
    for d in r["decided"]:
        line = f"{d['status'].capitalize()} [{d['id']}] {d['label']}"
        lines.append(line + (f": {d['reason']}" if d.get("reason") else ""))
    if r["pending"]:
        pending = ", ".join(f"[{p['id']}] {p['label']}" for p in r["pending"])
        lines.append(f"Still pending: {pending}")
    if r.get("note"):
        lines.append(r["note"])
    return "\n".join(lines)


def headless_policy(mode: str | None = None, start: str | Path | None = None) -> Policy:
    """A headless session's policy: `.sweet/policy.yaml` as the viewer reads it (from `start`,
    default the working directory, or a parent), with `mode` (`--mode`) over the file's.

    With nobody to accept proposals, the mode is auto unless the file or `mode` sets one.
    `SWEET_MASK_PII` turns on PII masking, as it does for the viewer. A policy file that
    can't be read stops the server rather than leaving its masks off.
    """
    path = Policy.find(start)
    try:
        policy = Policy.load(path, mode="auto") if path else Policy(mode="auto")
    except (OSError, ValueError) as e:
        raise SystemExit(f"sweet mcp: {path}: {e}") from e
    if mode is not None:
        policy.set_mode(mode)
    if os.environ.get("SWEET_MASK_PII", "") not in ("", "0"):
        policy.mask_pii = True
    return policy


async def serve(
    *,
    attach: str | None = None,
    headless: bool = False,
    launch: list[str] | None = None,
    labs: bool = False,
    client_name: str = "mcp",
    mode: str | None = None,
) -> None:
    """Run the MCP server over stdio.

    `mode` is the agent mode of a headless session; attached to a viewer, the viewer's applies.
    """
    author = f"agent:{client_name}"
    backend: Any
    info = None if headless else find_session(attach)
    if attach and info is None:
        raise SystemExit(f"No running Sweet session named '{attach}'")
    if info is not None:
        backend = RemoteBackend(await SessionClient.connect(info=info, client=client_name))
    else:
        backend = LocalBackend(Session(policy=headless_policy(mode)), author)
    app = SweetMCP(backend, labs=labs, author=author, find_viewer=info is None and not headless)
    if launch is not None:
        try:
            await app._launch(launch)
        except ValueError as e:  # The agent can still launch_session or attach
            print(f"sweet mcp: {e}", file=sys.stderr)
    async with stdio_server() as (read_stream, write_stream):
        await app.server.run(read_stream, write_stream, app.server.create_initialization_options())


if __name__ == "__main__":  # `sweet mcp`, as the docs site's `.well-known/mcp.json` runs it
    asyncio.run(serve())
