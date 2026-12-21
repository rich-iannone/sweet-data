# Connecting agents to Sweet

`sweet mcp` is Sweet's MCP server. By default it attaches to the most recently started
viewer (`sweet <data>`), so the person sees everything the agent does and approves its
changes. With no viewer running, it works in a private, headless session, and attaches to
the first viewer the person opens (as long as the agent hasn't opened data of its own).

```bash
sweet mcp                    # attach to the latest viewer, else headless
sweet mcp --attach sales     # a specific session (see `sweet sessions`)
sweet mcp --launch data.csv  # open a viewer in a pane beside the agent, then attach
sweet mcp --headless         # never attach
sweet mcp --mode propose     # the agent's mode while headless (default: auto)
sweet mcp --labs             # add sweet-labs' older, larger tool set (headless only)
```

A headless session has nobody to accept proposals, so it starts in `auto` mode: the agent's
steps apply directly, and it can undo, redo, and change its steps. Each change is still
recorded and undoable, and none reaches a file unless the agent exports it. The session
reads `.sweet/policy.yaml` as the viewer does (see below): the file's masks apply, and its
mode replaces auto. `--mode` (read-only, propose, or auto) overrides both. Once the agent
attaches to a viewer, it works in the viewer's mode, which you set.

The agent can open the viewer itself, too: its `launch_session` tool splits the agent's
pane in tmux, Zellij, Rex, WezTerm, kitty, or iTerm2, starts Sweet there, and attaches,
leaving the focus in the chat. kitty needs `allow_remote_control yes` in `kitty.conf`, and
iTerm2 asks once, through macOS, to let the agent's terminal control it. In any other
terminal the agent asks you to run `sweet <data>` beside it, then calls `attach`.

## Claude Code

Install the plugin from this repository (it adds the MCP server and a `sweet` skill that
teaches the inspect → propose → verify workflow):

```bash
claude plugin marketplace add rich-iannone/sweet-data
claude plugin install sweet@sweet-data
```

Or add only the MCP server to a project with a `.mcp.json`:

```json
{
  "mcpServers": {
    "sweet": { "type": "stdio", "command": "sweet", "args": ["mcp", "--client", "claude"] }
  }
}
```

## Claude Desktop

In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "sweet": { "command": "sweet", "args": ["mcp", "--client", "claude-desktop"] }
  }
}
```

## Cursor

In `~/.cursor/mcp.json` (or `.cursor/mcp.json` in a project):

```json
{
  "mcpServers": {
    "sweet": { "command": "sweet", "args": ["mcp", "--client", "cursor"] }
  }
}
```

## VS Code

In `.vscode/mcp.json`:

```json
{
  "servers": {
    "sweet": { "type": "stdio", "command": "sweet", "args": ["mcp", "--client", "vscode"] }
  }
}
```

## Proposals

An agent writes a step as a line, the same one a person writes at `:` in the viewer and
reads in the steps panel: `propose_step` with `{"step": "filter amount > 0"}`, or
`"cast price: Float64 numbers in text"`. The tool's description lists every form, and a line
that can't be read comes back saying what was expected. Cell edits, which have no line, are
objects (`{"kind": "edit_cell", "params": {...}}`), and any step can still be one.

In `propose` mode, `propose_step` doesn't change the data: the step waits for the person.
Proposals stack, so each one is checked and previewed on top of the ones still pending, and
an agent can propose a cast and then a column that needs it. `wait` returns once the person
has decided on them. Each one comes back accepted, rejected, or dropped, with the reason
for a drop: a change before the proposal (rejecting that cast, say) made it fail.

A step can carry a `note`, one line for the person about why it's there (`propose_step`
with `"note": "Refunds are negative."`). The viewer shows it with the proposal's diff, and
it's saved with the step in the pipeline file.

## Making a sheet

`create_sheet` makes a small table as a new sheet, from rows (`[{"region": "East",
"revenue": 120}]`, or lists named by `columns`), from CSV text, or from just `columns` with
types (`"revenue: Int64"`). It's allowed in every mode, since it changes no existing data,
and the result shows the whole table, up to 10,000 cells. The sheet's pipeline keeps the
rows, so it replays; while masks are active, an agent can export it only as dbt, which
doesn't hold the rows. Changes to it are proposals like any other.

## Live data

Agents can open a feed with `open` (`follow: true`, or a `ws://` URL), add checks with
`alerts` (`{"sql": "temp_c < 60"}`, or `{"column": "temp_c", "stat": "null_rate",
"threshold": 0.1}`), and call `watch` in a loop to be woken when one fires. Each call
returns alerts the agent hasn't seen yet, then waits.

## Demonstrations

`demo` with action `start` (mode `step`, where the person presses space for each action,
or `continuous`, at a speed of 0.25 to 4) begins a demonstration. While it's on, each step
the agent proposes shows in the grid as its diff, under a caption with its label, what it
did ("removes 14 of 2,310 rows"), and its note; space accepts it and lets the agent go on.
In `auto` mode, each step applied shows the same way. `narrate` puts a line in the agent
strip, and `end` finishes.

`export` with `what: pipeline` saves the steps, notes and all, as a lesson. `demo` with
action `play` and a `path` opens one in the viewer, before its first step, for the person
to step through; without a viewer, it returns the lesson as text, each step's caption run on
the data. The person can play one too, with `sweet demo lesson.sweet.yaml` (or `--print`).

## In the chat

An agent with a shell can show its work in the chat with Sweet's command line, which prints
tables as text. `sweet peek` prints each column's type, share of nulls, and a sparkline, and
the first rows, under a budget of tokens (`--budget`, 2,000 by default), showing fewer rows,
then fewer columns, to fit. `sweet do` runs steps written as lines and prints the result
the same way.

```bash
sweet peek orders.csv -n 5
sweet do orders.csv "filter amount < 0" --json
```

Every command takes `--json`, and every command exits 0 when it did its job, 1 when it ran
and found something (a rule that failed in `sweet validate`, changes in `sweet diff`, a step
that failed), and 2 when it couldn't run (with the error on one line, or its traceback with
`SWEET_DEBUG=1`). The command line reads files directly, so the viewer's masks don't apply
to it: the `sweet` skill tells the agent to use only the MCP tools when columns are masked.

## What the person controls

- **Agent mode** (`M` in the viewer): read-only → propose → auto. The viewer's default is
  propose (a headless session's is auto).
- **Review**: `a` accepts the oldest proposal and `r` rejects it, right from the grid. `t`
  opens the steps panel, where `Enter` previews a proposal and `a` and `r` decide the one
  highlighted. They apply in order, each on top of the ones before it.
- **Masking**: `m` masks the column under the cursor from agents, and the palette's "Mask
  detected PII" masks every column that looks like personal data. Start with
  `sweet --mask-pii`, set `SWEET_MASK_PII=1`, or commit a `.sweet/policy.yaml` (read from
  the working directory or a parent, by the viewer and by headless sessions alike):

  ```yaml
  mode: propose
  mask_pii: true
  masks:
    salary: hash      # redact | hash | partial | null
  ```

- **Stop** (`ctrl+x`): agents drop to read-only and any demo ends.
- **Take over**: during a demo, any key but space, `+` and `-` (the demo's pace), and `a`
  and `r` (which decide proposals) gives you control. `ctrl+r` resumes the agent.

Every action is recorded in the session's audit log, with who took it: an agent by its name.
With a policy file, the log is written beside it, to `.sweet/audit.jsonl`, as the session goes.
Each line carries the hash of the one before, so a line that's changed, or taken out of the
middle, shows. Without one, the log is kept in memory, for the session.
