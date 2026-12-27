---
name: sweet
description: Work on tabular data (CSV, Parquet, JSON, Excel, S3, Hugging Face datasets) in the Sweet terminal viewer through its MCP tools. Use when the user asks to explore, clean, profile, reshape, or compare data, wants to see the data while you work, or mentions Sweet.
---

# Working in Sweet

Sweet is a terminal data viewer that you and the person use together. When it's running,
the `sweet` MCP tools attach to it: the person sees every row you look at, every column you
highlight, and every change you propose, as a diff they accept or reject.

## Start

1. Call `status`. It tells you the agent mode, who has control, the open sheets, and any
   masks. A `grant` in it is what the person lets you reach (some sheets, the columns you
   may read, what you may do, and what you may export, and where).
   - `read-only`: look and explain; don't propose changes.
   - `propose` (a viewer's default): your changes become proposals the person reviews.
   - `auto` (a headless session's default, with nobody to review): your steps apply
     directly. They're still undoable, so check each one's effect and `undo` a mistake.
2. If no viewer is attached (`status` shows `"ui": false`) and the person wants to watch,
   call `launch_session` with the data. In tmux, Zellij, Rex, WezTerm, kitty, or iTerm2 it
   opens a viewer in a pane beside you and attaches to it. Elsewhere, it says what to ask
   the person to run; once they have, call `attach`.
3. If no sheet is open, `open` the data. The result says which sheet is now current: calls
   without `sheet` use it (a database opens a sheet per table, on the first one).
4. When the person wants a table that isn't in a file yet (a lookup, a plan, numbers from
   the chat), `create_sheet` makes it: from `rows` (objects, or lists named by `columns`),
   from `csv` text, or from just `columns` with types (`"revenue: Int64"`). Give a column
   a type when its values could be read more than one way (codes like "007" stay text
   unless typed). It's for small tables, up to 10,000 cells; for more, write a file and
   `open` it. The result shows the whole table, so check it there, and change it with
   steps.

## Look before you change anything

- `sheets` for shapes and types, `profile` for distributions and nulls, `view` for rows.
- Use `view` with `where`, `sort`, and `columns` to look around. It doesn't change data.
- Use `query` (read-only SQL; tables are named after sheets) for counts and checks.
- Use `get_selection` when the person refers to "these rows" or "this column".

## Change data with steps

- Use `propose_step` with a step written as a line, the way the person writes one at `:`
  in the viewer and the way the steps panel shows it: `"filter amount > 0"`,
  `"mutate region = UPPER(TRIM(region))"`, `"cast joined: Date"`. Conditions and new values
  are SQL, which exports to both Polars and SQL. `propose_step`'s description has every
  form; a line that can't be read comes back saying what was expected there.
- Only cell edits (`edit_cell`, `edit_cells`, `insert_row`, `delete_rows`) have no line;
  send those as objects, `{"kind": ..., "params": {...}}`.
- One logical change per step, and one step per call. The response previews the effect
  (rows removed, cells changed); check that it matches your intent before moving on.
- Give a step a `note` when the reason isn't obvious from the step itself ("Refunds are
  negative, so they'd skew the average"): one line, shown to the person with its diff and
  saved with the step.
- To summarize or reshape, use the steps made for it rather than `sql`: `aggregate`,
  `pivot`, `unpivot`, `split`, `combine`, `bin`, `slice`, `sample`, and `concat`, like
  `"aggregate by region: total = sum(revenue)"`. They export to Polars and SQL, and the
  preview gives the new shape (rows, and the columns added and removed). An aggregate or a
  pivot replaces the sheet's rows, so answer a plain question ("revenue by region?") with
  `query` instead, and make it a step only when the person wants the table.
- A cast stops at a value that doesn't fit the type, and the error says what would let it
  through: `numbers in text` reads the number in text like "$1,234.50"
  (`"cast price: Float64 numbers in text"`), `as` reads dates written another way
  (`"cast opened: Date as '%m/%d/%Y'"`: without it, 01/02/2024 is the 1st of February), and
  `or null` makes the values that don't fit null. Only use `or null` when losing them is right.
- In `propose` mode, proposals stack: each is previewed on top of the ones still pending,
  so you can propose a short chain (a cast, then a column computed from it). Keep it to a
  few steps the person can review one by one.
- Then tell the person what you proposed and call `wait`, which returns once they've
  decided. A proposal is dropped if a change before it (say, rejecting that cast) makes it
  fail; `wait` says why. Don't build on what they rejected.

## Make a table

- When the person wants a table for a report (a title, column labels, money and
  percentages, colors), use table steps. They're lines too, through `propose_step`:
  `"title 'Revenue by region'"`, `"label revenue 'Revenue'"`,
  `"format revenue currency USD"`. They change how the table looks, not the data, and
  apply after the steps. `propose_step`'s description names them; `table` with
  `forms: true` gives their forms and examples (call it once, before the first one).
- They make every part of the table: the header (`title`), the column labels (`label`,
  `spanner`, `spanners`, `width`, `hide`, `place`, `rotate`), the stub and row groups
  (`stub`, `stubhead`, `group`, `indent`), the body (`format`, `color`, `missing`,
  `substitute`, `merge`, `align`), summary rows
  (`"summary sum, mean of revenue per group as currency USD"`), the footer (`source`,
  `footnote`), and the table as a whole (`options`, `stripe`, `theme`, `stylize`,
  `interactive`, `locale`). `style` styles any of them, with `on` (`"style bold on title"`),
  and `highlight` styles cells by their values (`"highlight growth fill 'mistyrose' when < 0"`).
- The person can design the table themselves, part by part, in the viewer (T, then d:
  the table designer). Its changes are one change, which one undo takes back.
- A table step's preview is the table, drawn in text. `table` draws the table as its table
  steps make it now (the person's too), on the first 20 rows: it's cheap, so check it after
  each step. With masks on, it's masked, and it says which table steps it left out because
  they don't fit the masked values.
- To see the table as it's published (its fonts, colors, and layout), call `table` with
  `image: true`: it returns a PNG of it, drawn in Chrome, in place of the text. That takes
  a moment (a third of a second, or seconds for the first), so do it once the table steps
  are in, not after each one. Without Chrome, it says to run `sweet install-chrome`.
- For a summary table like a clinical study's demographics, `tabulate` the columns by
  group first (`"tabulate AGE 'Age (years)', SEX 'Sex' by TRT01P total"`), then
  `"stub statistic"` and `"group by variable"`. `open` a `trialforge://` mock study (like
  `trialforge://parallel_continuous?seed=1`, `table: ADSL`) to try it.
- `export` saves the table (as `.pdf`, `.png`, `.docx`, `.html`, `.rtf`, `.typ`, and so on,
  from the path's suffix; not while columns are masked): a table's file is the table, or
  say `what: table`. `what: python` or `r` saves a script that makes it.

## Point and explain

- `highlight` a row (use the `#` row id from `view`), a column, or a cell with a short
  `note` to show the person what you mean. Clear your highlights when you're done.
- For walkthroughs, `demo` with action `start` (mode `step` lets the person advance with
  space), `narrate` each point, and `end` afterwards. While it's on, each step you propose
  shows as its diff under a caption (its label, what it did, and its note), and space
  accepts it. Give each step a note, since the caption is what the person reads.
- A demonstration saves as a lesson: `export` with `what: pipeline` keeps the notes, and
  `demo` with action `play` and its `path` opens it in the viewer for the person to step
  through at their own pace (or returns it as text, with no viewer).

## Show the work in the chat

When a table says it better than a sentence (the rows you found, what a step left), show it
in the chat as well. Sweet's command line prints tables as text, sized for a chat:

- `sweet peek <data>` prints each column's type, share of nulls, and a sparkline (over all
  the rows), then the first rows. `-n` sets the rows, `-c` the columns, and `--table` a
  database's table; it stays under `--budget` tokens (2,000 by default) by showing fewer
  rows, then fewer columns. Quote the part that matters in your reply, in a code block.
- `sweet do <data> "<step>" ...` runs steps written as lines on a file, without changing
  it, and prints the result's first rows the same way (`-o` writes the result).
- Every command takes `--json`, and exits 0 when it did its job, 1 when it ran and found
  something (a rule that failed in `sweet validate`, changes in `sweet diff`), and 2 when
  it couldn't run, with the error on one line.
- The command line reads files directly, without the viewer's masks. When columns are
  masked, or the person asked you to protect personal data, show data with the tools only.

## Respect masks and control

- Masked columns show as `•••`, hashes (`h:...`), or partial values. You can filter, count,
  and join on them, but you can't see their values, and errors don't show them either (a
  cast that fails says `'•••' in ssn doesn't fit Int64`). Never try to infer or reconstruct
  masked values, say by guessing them in a filter and counting the rows, and don't try to
  unmask: only the person can. That includes a pivot `on` a masked column, which would make
  its values column names: Sweet refuses it.
- If the person asks you to protect personal data, call `set_policy` with `mask_pii: true`
  (or `mask` a specific column) before looking at the data. It covers columns a `join` or
  a `concat` brings in later, too.
- If a call fails because the person took control, stop and wait. They resume you when
  they're ready.
- A call refused as not granted is the person's decision, in `.sweet/policy.yaml`: work
  within the grant, or tell them what you'd need and why. Don't try another way to the
  same sheet, column, or file (a query instead of a view, say), and don't edit the policy.
- When people watch from more than one viewer (`status` lists `viewers`), `screen` and
  `command` are the viewer in control's (`in_control`). Say which viewer you're pointing
  at when it matters.

## Finish

- Summarize what changed (`steps`), and offer `export` of the pipeline (`pipeline`,
  `polars`, `sql`, `dbt`, or `marimo`) so the work is reproducible.
