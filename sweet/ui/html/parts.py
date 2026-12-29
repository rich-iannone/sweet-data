"""The HTML view's parts: the bar, the grid, the steps, the rules, the table, the plot, and
a plugin's panel, as HTML fragments.

Each is made from what the session says (its `screen`, the sheet's view and steps) and
sent to the page whole, in place of the one before. Every value is escaped here: the page
puts a part in its place as it comes.

- **bar**: the sheets (a click shows one in the viewer), where the cursor is, the sort, the
  mode (a preview, an earlier step, a lesson), and an agent's narration.
- **grid**: the rows on the viewer's screen and the ones after, with the cursor, the
  selection, agents' highlights, and a preview's changes, as the viewer shows them. When
  the page may edit them, each row has its `id` (its place in the data), and the table the
  sheet's `basis` (its steps, in short), which the page sends with an edit.
- **steps**: the sheet's steps, its table steps, and the proposals waiting, each data
  proposal with its diff, what it does to the sheet's rules, and buttons to accept or
  reject it.
- **rules**: the data quality rules the sheet is checked against, as their Pointblank
  report, as the rules panel shows them (as a preview leaves the data, with what its change
  does to them).
- **table**: the table the table steps make, as Great Tables' HTML, as the table panel
  shows it (as of a table step, or with one proposed).
- **plot**: the sheet's plot, as its SVG (`sweet.core.plots`), as it's saved.
- **panel**: the panel a plugin adds that the viewer shows (`sweet.core.panels`), its text
  and its image, as the viewer last drew it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html import escape
from typing import Any

import polars as pl

from ...core.diff import STATUS, TableDiff, changed_column, is_internal, old_column
from ...core.display import float_decimals, format_cell, share, short_type
from ...core.policy import author_label
from ...core.stats import ColumnStats, column_kind
from ...core.view import ROW_ID

#: A value's text in a cell, at most (the cell shows less, and its title more)
CUT = 300
#: A value's text in its cell's title, at most
TITLE = 2000
#: The highlight colors the page has (others are shown as yellow)
COLORS = ("yellow", "red", "green", "blue", "magenta", "cyan")
#: The modes the bar names (live data needs no name)
MODES = {
    "preview": "Preview",
    "history": "An earlier step",
    "lesson": "Lesson",
    "applied": "A step's changes",
}


def _attr(value: Any) -> str:
    return escape(str(value), quote=True)


# -----------------------------------------------------------------------------
# The bar
# -----------------------------------------------------------------------------


def bar(state: dict[str, Any], *, at_step: int | None = None) -> str:
    """The sheets, where the cursor is, and the mode, from the session's `screen`."""
    out = ['<span class="brand">sweet</span>']
    sheets, current = state.get("sheets") or [], state.get("sheet")
    if sheets:
        here = ' aria-current="page"'
        tabs = "".join(
            f'<button type="button" data-sheet="{_attr(name)}"{here * (name == current)}>'
            f"{escape(name)}</button>"
            for name in sheets
        )
        out.append(f'<nav class="sheets" aria-label="Sheets">{tabs}</nav>')
    cursor = state.get("cursor")
    if cursor is not None and state.get("columns"):
        total = state.get("total_rows", 0)
        of = f"{total:,}" + ("" if state.get("row_count_known") else "+")
        where = f"Row <b>{cursor['row'] + 1:,}</b> of {of}"
        if cursor.get("column") is not None:
            where += f" · <b>{escape(cursor['column'])}</b>"
        sort = state.get("sort") or []
        if sort:
            by = ", ".join(
                f"{escape(s['column'])} {'▼' if s['descending'] else '▲'}" for s in sort
            )
            where += f" · sorted by {by}"
        out.append(f'<span class="where">{where}</span>')
    elif not sheets:
        out.append('<span class="where">Nothing is open in the viewer yet</span>')
    mode = state.get("mode")
    if mode in MODES:
        text = MODES[mode]
        preview = state.get("preview") or {}
        if mode in ("preview", "applied") and preview.get("summary"):
            text += f": {preview['summary']}"
        elif mode == "preview" and str(state.get("table_panel", "")).startswith("proposal "):
            text += ": a table step"
        elif mode == "history" and at_step is not None:
            text = f"As of step {at_step} of {len(state.get('steps') or [])}"
        elif mode == "lesson" and state.get("lesson"):
            lesson = state["lesson"]
            text = f"Lesson {lesson['name']}: step {lesson['step']} of {lesson['of']}"
        out.append(f'<span class="chip {mode}">{escape(text)}</span>')
    lines = []
    if state.get("narration"):
        lines.append(f'<p class="narration">{escape(state["narration"])}</p>')
    if state.get("caption"):
        lines.append(f'<p class="caption">{escape(state["caption"])}</p>')
    return "".join(out) + (f'<div class="said">{"".join(lines)}</div>' if lines else "")


# -----------------------------------------------------------------------------
# Cells
# -----------------------------------------------------------------------------


def _text(value: Any, decimals: int | None) -> tuple[str, str]:
    """A value's text, as the viewer shows it, cut to `CUT`, and its title (or "")."""
    text = format_cell(value, decimals)
    title = text[:TITLE] if len(text) > 24 else ""
    if len(text) > CUT:
        text = text[: CUT - 1] + "…"
    return escape(text), _attr(title) if title else ""


def _decimals(rows: pl.DataFrame, columns: list[str]) -> dict[str, int | None]:
    """Decimal places that line up each float column's values (as the viewer's)."""
    return {
        c: float_decimals(rows[c].to_list())
        for c in columns
        if c in rows.columns and rows.schema[c].is_float()
    }


def _cell(
    row: dict[str, Any],
    name: str,
    *,
    index: int | None,
    numeric: bool,
    decimals: int | None,
    classes: list[str],
    added: list[str],
    removed: list[str],
    note: str = "",
) -> str:
    """A `<td>` for `row`'s value in column `name`, with a diff's change if it has one (and
    `note`, a highlight's, as its title)."""
    value = row.get(name)
    classes = [*classes, *(["num"] if numeric else []), *(["null"] if value is None else [])]
    status = row.get(STATUS)
    text, title = _text(value, decimals)
    if note:
        title = _attr(note[:TITLE])
    if status is not None:
        if name in removed:
            classes.append("removed")
        elif name in added and status != "+":
            classes.append("added")
        elif status == "~" and row.get(changed_column(name)):
            old, _ = _text(row.get(old_column(name)), decimals)
            classes.append("changed")
            text = f"<del>{old}</del><ins>{text}</ins>"
    attrs = f' data-c="{index}" data-name="{_attr(name)}"' if index is not None else ""
    if classes:
        attrs += f' class="{" ".join(classes)}"'
    if title:
        attrs += f' title="{title}"'
    return f"<td{attrs}>{text}</td>"


def _row_class(row: dict[str, Any]) -> list[str]:
    status = row.get(STATUS)
    return ["removed"] if status == "-" else ["added"] if status == "+" else []


# -----------------------------------------------------------------------------
# The grid
# -----------------------------------------------------------------------------


@dataclass
class GridData:
    """What the grid shows: the view's rows from `first`, and what the viewer marks.

    Attributes:
        rows: The view's rows from `first` (with `ROW_ID`, and a diff's columns).
        onscreen: The rows on the viewer's screen: [first, last).
        cursor: The cursor's row and column.
        selection: The selected rows (first, last, inclusive) and columns, if more than
            the cursor's cell is.
        highlights: The session's highlights (as dicts) on this sheet.
        badges: Columns' badges ("🔒" for masked from agents, "PII?").
        stats: Columns' statistics, where they've been worked out.
        added, removed: A diff preview's added and removed columns.
        shown: The columns shown, when there are too many to show them all: (first, last).
        basis: The sheet's steps, in short, if the page may edit the cells ("" if it can't
            now: another viewer has control, say, or the viewer shows a preview).
    """

    sheet: str
    columns: list[str]
    schema: dict[str, pl.DataType]
    rows: pl.DataFrame
    first: int
    total: int
    known: bool
    onscreen: tuple[int, int]
    cursor: tuple[int, str | None]
    selection: tuple[int, int, list[str]] | None = None
    sort: list[tuple[str, bool]] = field(default_factory=list)
    highlights: list[dict[str, Any]] = field(default_factory=list)
    badges: dict[str, str] = field(default_factory=dict)
    stats: dict[str, ColumnStats | None] = field(default_factory=dict)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    shown: tuple[int, int] | None = None
    basis: str = ""


def _highlight_classes(
    highlights: list[dict[str, Any]], row_id: Any, name: str
) -> tuple[list[str], str]:
    for h in highlights:
        kind = h.get("kind")
        if (
            (kind == "cell" and h.get("row") == row_id and h.get("column") == name)
            or (kind == "row" and h.get("row") == row_id)
            or (kind == "column" and h.get("column") == name)
        ):
            color = h.get("color") if h.get("color") in COLORS else "yellow"
            return [f"hl-{color}"], str(h.get("note") or "")
    return [], ""


def _header(data: GridData, index: int, name: str) -> str:
    dtype = data.schema.get(name)
    ranks = {c: (n + 1, d) for n, (c, d) in enumerate(data.sort)}
    sort = ""
    if name in ranks:
        rank, desc = ranks[name]
        sort = ("▼" if desc else "▲") + (str(rank) if len(ranks) > 1 else "")
        sort = f'<span class="sort">{sort}</span>'
    label = escape(short_type(dtype)) if dtype is not None else ""
    badge = data.badges.get(name)
    if badge:
        label = f'<span class="badge">{escape(badge)}</span> {label}'
    stats = data.stats.get(name)
    if stats is not None and stats.null_count:
        label += f" · {share(stats.null_fraction)} ∅"
    spark = escape(stats.sparkline(12)) if stats is not None else "…"
    classes = []
    if name == data.cursor[1]:
        classes.append("cursor-col")
    if name in data.added:
        classes.append("added")
    elif name in data.removed:
        classes.append("removed")
    if dtype is not None and column_kind(dtype) == "numeric":
        classes.append("num")
    attrs = f' data-c="{index}" data-name="{_attr(name)}" title="{_attr(name)}"'
    if classes:
        attrs += f' class="{" ".join(classes)}"'
    return (
        f'<th{attrs}><div class="h-name">{escape(name)}{sort}</div>'
        f'<div class="h-type">{label}</div><div class="h-spark">{spark}</div></th>'
    )


def column_window(columns: list[str], at: str | None, limit: int) -> tuple[int, int] | None:
    """The columns the grid shows, of more than `limit`: `limit` of them, with the cursor's
    a quarter of the way in (None if it shows them all)."""
    if len(columns) <= limit:
        return None
    index = columns.index(at) if at in columns else 0
    start = max(0, min(index - limit // 4, len(columns) - limit))
    return start, start + limit


def grid(data: GridData) -> str:
    """The view's rows as a table: the sheet as the viewer shows it, from `first`."""
    first_col, last_col = data.shown or (0, len(data.columns))
    columns = data.columns[first_col:last_col]
    numeric = {
        c: data.schema.get(c) is not None and column_kind(data.schema[c]) == "numeric"
        for c in columns
    }
    decimals = _decimals(data.rows, columns)
    row_at, col_at = data.cursor
    head = "".join(_header(data, first_col + i, c) for i, c in enumerate(columns))
    body = []
    for offset, row in enumerate(data.rows.iter_rows(named=True)):
        index = data.first + offset
        row_classes = _row_class(row)
        if index == row_at:
            row_classes.append("cursor-row")
        if data.onscreen[0] <= index < data.onscreen[1]:
            row_classes.append("onscreen")
        cells = [f'<td class="n">{index + 1:,}</td>']
        for i, name in enumerate(columns):
            classes, note = _highlight_classes(data.highlights, row.get(ROW_ID), name)
            sel = data.selection
            if sel is not None and sel[0] <= index <= sel[1] and name in sel[2]:
                classes.append("sel")
            if index == row_at and name == col_at:
                classes.append("cursor")
            cell = _cell(
                row,
                name,
                index=first_col + i,
                numeric=numeric[name],
                decimals=decimals.get(name),
                classes=classes,
                added=data.added,
                removed=data.removed,
                note=note,
            )
            cells.append(cell)
        attrs = f' data-r="{index}"'
        if data.basis and row.get(ROW_ID) is not None:
            attrs += f' data-id="{int(row[ROW_ID])}"'
        if row_classes:
            attrs += f' class="{" ".join(row_classes)}"'
        body.append(f"<tr{attrs}>{''.join(cells)}</tr>")
    shown = len(data.rows)
    of = f"{data.total:,}" + ("" if data.known else "+")
    if shown:
        note = f"Rows {data.first + 1:,} to {data.first + shown:,} of {of}"
    else:
        note = f"No rows to show ({of} in the view)"
    if data.shown is not None:
        note += (
            f", and columns {first_col + 1:,} to {last_col:,} of {len(data.columns):,} "
            "(the cursor's among them)"
        )
    note += ". A bar beside a row's number marks the rows on the viewer's screen."
    if data.basis:
        note += " Double-click a cell to edit it."
    table = 'class="grid"'
    if data.basis:
        table = f'class="grid editable" data-basis="{_attr(data.basis)}"'
    return (
        f'<div class="scroll"><table {table} data-sheet="{_attr(data.sheet)}">'
        f'<thead><tr><th class="n"></th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
        f'<p class="grid-note">{note}</p>'
    )


def nothing(message: str = "Nothing is open in the viewer yet.") -> str:
    return f'<p class="empty">{escape(message)}</p>'


def problem(message: str) -> str:
    return f'<p class="problem">{escape(message)}</p>'


# -----------------------------------------------------------------------------
# Steps and proposals
# -----------------------------------------------------------------------------


@dataclass
class Shown:
    """A proposal, as the steps part shows it: its diff, or why there's none."""

    id: str
    label: str
    author: str
    table: bool  # A table step
    diff: TableDiff | None = None
    sample: pl.DataFrame | None = None  # Rows the diff changes (a few)
    error: str = ""
    note: str = ""  # The proposer's
    #: What it does to the sheet's rules: a line for each it changes, and how ("bad",
    #: "warn", or "good")
    rules: list[tuple[str, str]] = field(default_factory=list)


def sample_rows(diff: TableDiff, rows: int) -> pl.DataFrame | None:
    """A few of the rows a diff changes, with its status columns (None if rows aren't
    matched)."""
    if diff.frame is None:
        return None
    return diff.frame.filter(pl.col(STATUS) != "=").head(rows).collect()


def _sample_columns(diff: TableDiff, sample: pl.DataFrame, limit: int = 6) -> list[str]:
    """The columns a diff's sample shows: the ones it changes, after the first column."""
    names = [c for c in sample.columns if not is_internal(c)]
    changed = [
        c
        for c in names
        if diff.changed_by_column.get(c)
        or c in diff.added_columns
        or c in diff.removed_columns
        or c in diff.type_changes
    ]
    if not changed:
        return names[:limit]
    return ([names[0]] if names[0] not in changed else []) + changed[: limit - 1]


def _diff_table(diff: TableDiff, sample: pl.DataFrame) -> str:
    columns = _sample_columns(diff, sample)
    decimals = _decimals(sample, columns)
    kinds = {c: "added" for c in diff.added_columns} | {c: "removed" for c in diff.removed_columns}
    head = "".join(
        f'<th class="{kinds.get(c, "")}"><div class="h-name">{escape(c)}</div></th>'
        for c in columns
    )
    body = []
    marks = {"-": "−", "+": "+", "~": "~"}
    for row in sample.iter_rows(named=True):
        number = row.get(ROW_ID)
        gutter = marks.get(row.get(STATUS), "")
        if number is not None:
            gutter += f" {number + 1:,}"
        cells = [f'<td class="n">{escape(gutter.strip())}</td>']
        for name in columns:
            dtype = sample.schema.get(name)
            cells.append(
                _cell(
                    row,
                    name,
                    index=None,
                    numeric=dtype is not None and column_kind(dtype) == "numeric",
                    decimals=decimals.get(name),
                    classes=[],
                    added=diff.added_columns,
                    removed=diff.removed_columns,
                )
            )
        row_classes = _row_class(row)
        attrs = f' class="{" ".join(row_classes)}"' if row_classes else ""
        body.append(f"<tr{attrs}>{''.join(cells)}</tr>")
    return (
        '<div class="scroll"><table class="grid">'
        f'<thead><tr><th class="n"></th>{head}</tr></thead><tbody>{"".join(body)}</tbody>'
        "</table></div>"
    )


def _step_item(number: str, step: Any, *, later: bool = False) -> str:
    classes = [*(["off"] if not step.enabled else []), *(["later"] if later else [])]
    attrs = f' class="{" ".join(classes)}"' if classes else ""
    by = author_label(step.author)
    by = f'<span class="by">{escape(by)}</span>' if by else ""
    off = ' <span class="count">(off)</span>' if not step.enabled else ""
    note = " ".join(str(getattr(step, "note", "") or "").split())
    note = f'<div class="hint">{escape(note)}</div>' if note else ""
    return (
        f'<li{attrs}><span class="num">{escape(number)}.</span>'
        f'<span class="label">{escape(step.label)}</span>{off}{by}{note}</li>'
    )


def _proposal(number: str, shown: Shown, previewing: bool, first: bool) -> str:
    """A proposal waiting, with buttons to decide on it (accepting it if it's the `first` of
    the sheet's: they apply in order)."""
    by = f'<span class="by">{escape(shown.author)}</span>'
    chip = ' <span class="chip preview">In the viewer\'s preview</span>' if previewing else ""
    parts = [
        f'<div class="proposal{" previewing" if previewing else ""}">'
        f'<p><span class="num">{escape(number)}.</span>'
        f'<span class="label">{escape(shown.label)}</span>{by}{chip}</p>'
    ]
    note = " ".join(shown.note.split())
    if note:
        parts.append(f'<p class="hint">{escape(note)}</p>')
    if shown.table:
        parts.append('<p class="summary">Changes how the table looks, not the data</p>')
    elif shown.error:
        parts.append(f'<p class="problem">{escape(shown.error)}</p>')
    elif shown.diff is not None:
        effect = shown.diff.effect()
        parts.append(f'<p class="effect">{escape(effect[:1].upper() + effect[1:])}</p>')
        if shown.sample is not None and shown.sample.height:
            parts.append(_diff_table(shown.diff, shown.sample))
    parts.append(_rule_changes(shown.rules))
    accept = "" if first else ' disabled title="Proposals apply in order: the ones before it first"'
    parts.append(
        f'<p class="decide" data-proposal="{_attr(shown.id)}">'
        f'<button type="button" data-decide="accept"{accept}>Accept</button>'
        '<button type="button" data-decide="reject">Reject</button></p></div>'
    )
    return "".join(parts)


def _rule_changes(changes: list[tuple[str, str]]) -> str:
    """What a change does to the sheet's rules, a line for each it changes ("" for none)."""
    if not changes:
        return ""
    lines = "".join(f'<li class="rule {_attr(kind)}">{escape(text)}</li>' for text, kind in changes)
    return f'<ul class="rules">{lines}</ul>'


def steps(
    steps: list[Any],
    table: list[Any],
    proposals: list[Shown],
    *,
    at_step: int | None = None,
    previewing: str | None = None,
) -> str:
    """The sheet's steps, then the proposals waiting, then its table steps ("" if it has
    none of them: the grid has the page)."""
    if not steps and not table and not proposals:
        return ""
    out = [
        '<div class="panel"><h2>Steps',
        f' <span class="count">· {len(steps)}</span>' if steps else "",
        "</h2>",
    ]
    if steps:
        out.append('<ol class="steps">')
        out += [
            _step_item(str(n), s, later=at_step is not None and n > at_step)
            for n, s in enumerate(steps, 1)
        ]
        out.append("</ol>")
        if at_step is not None:
            out.append(f'<p class="hint">The viewer shows the data as of step {at_step}.</p>')
    else:
        out.append('<p class="hint">None yet. Each change made in the viewer is a step.</p>')
    # (Numbered as the steps they'd be, as the steps panel numbers them)
    counts = {"data": len(steps), "table": len(table)}
    numbers = {}
    for p in proposals:
        stage = "table" if p.table else "data"
        counts[stage] += 1
        numbers[p.id] = f"T{counts[stage]}" if p.table else str(counts[stage])
    first = proposals[0].id if proposals else None
    data = [p for p in proposals if not p.table]
    if data:
        out.append(f'<h3>Proposed <span class="count">· {len(data)}</span></h3>')
        out += [_proposal(numbers[p.id], p, p.id == previewing, p.id == first) for p in data]
    tabled = [p for p in proposals if p.table]
    if table or tabled:
        out.append('<h3>Table steps</h3><ol class="steps">')
        out += [_step_item(f"T{n}", s) for n, s in enumerate(table, 1)]
        out.append("</ol>")
        out += [_proposal(numbers[p.id], p, p.id == previewing, p.id == first) for p in tabled]
    out.append("</div>")
    return "".join(out)


# -----------------------------------------------------------------------------
# The table
# -----------------------------------------------------------------------------

#: Great Tables' web fonts, which the page doesn't load (it loads nothing from elsewhere)
_IMPORT = re.compile(r"@import\s+url\([^)]*\)\s*;?")


def gt_html(table: Any) -> str:
    """A GT table's HTML, to put in the page (its styles scoped to it)."""
    return _IMPORT.sub("", table.as_raw_html())


def table(title: str, html: str = "", *, error: str = "", note: str = "") -> str:
    """The table part: `html` (a GT table's), or why there's no table."""
    body = f'<div class="gt-card">{html}</div>' if html else problem(error)
    hint = f'<p class="hint">{escape(note)}</p>' if note else ""
    return f'<div class="panel"><h2>{escape(title)}</h2>{body}{hint}</div>'


def plot(svg: str = "", *, error: str = "") -> str:
    """The plot part: `svg` (the plot's, escaped as it's drawn), or why it can't be drawn."""
    body = f'<div class="plot-card">{svg}</div>' if svg else problem(error)
    return f'<div class="panel"><h2>Plot</h2>{body}</div>'


def panel(
    title: str, text: str = "", *, image: str | None = None, error: str = "", note: str = ""
) -> str:
    """The panel part: a plugin's panel, its text and its image (a data: URI, shown as an
    image, so nothing in it runs), or why it can't be drawn."""
    if error:
        body = problem(error)
    else:
        body = f'<pre class="panel-text">{escape(text)}</pre>' if text else ""
        if image and image.startswith(("data:image/png;", "data:image/svg+xml;")):
            body += f'<div class="plot-card"><img alt="{_attr(title)}" src="{_attr(image)}"></div>'
    hint = f'<p class="hint">{escape(note)}</p>' if note else ""
    return f'<div class="panel"><h2>{escape(title)}</h2>{body}{hint}</div>'


# -----------------------------------------------------------------------------
# The rules
# -----------------------------------------------------------------------------


def rules(
    title: str,
    html: str = "",
    *,
    changes: list[tuple[str, str]] | None = None,
    error: str = "",
    note: str = "",
) -> str:
    """The rules part: what the change previewed does to the rules (`changes`, as in
    `Shown.rules`; None with no change previewed), over `html` (their Pointblank report's,
    a GT table's), or why there's no report."""
    out = [f'<div class="panel"><h2>{escape(title)}</h2>']
    if changes is not None:
        out.append('<p class="effect">The change previewed</p>')
        out.append(_rule_changes(changes) or '<p class="hint">changes none of them</p>')
    out.append(f'<div class="gt-card">{html}</div>' if html else problem(error))
    out.append(f'<p class="hint">{escape(note)}</p>' if note else "")
    return "".join(out) + "</div>"
