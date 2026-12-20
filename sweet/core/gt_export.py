"""Great Tables integration — produce publication-quality tables from Sweet data.

A thin layer over table steps (`sweet.core.table_steps`): the keyword arguments here
(`title`, `fmt_currency`, `striping`, ...) are each a table step, and the table is built
from them as a sheet's table steps are.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from .table_steps import TableStep, build_table


def great_table_steps(
    columns: list[str],
    *,
    title: str | None = None,
    subtitle: str | None = None,
    rowname_col: str | None = None,
    groupname_col: str | None = None,
    fmt_number: list[str] | None = None,
    fmt_currency: list[str] | None = None,
    fmt_percent: list[str] | None = None,
    fmt_integer: list[str] | None = None,
    locale: str | None = None,
    source_note: str | None = None,
    striping: bool = False,
    stylize: int | None = None,
) -> list[TableStep]:
    """The table steps the arguments say (see `to_great_table`), for data with `columns`.

    Raises:
        ValueError: If the arguments name columns that aren't in `columns`.
    """
    all_cols = set(columns)
    formats = [
        (fmt_number, "fmt_number", "number"),
        (fmt_currency, "fmt_currency", "currency"),
        (fmt_percent, "fmt_percent", "percent"),
        (fmt_integer, "fmt_integer", "integer"),
    ]
    for col_list, label, _ in formats:
        if col_list:
            missing = set(col_list) - all_cols
            if missing:
                raise ValueError(f"{label} references non-existent columns: {sorted(missing)}")
    if rowname_col and rowname_col not in all_cols:
        raise ValueError(f"rowname_col '{rowname_col}' not found in DataFrame")
    if groupname_col and groupname_col not in all_cols:
        raise ValueError(f"groupname_col '{groupname_col}' not found in DataFrame")

    steps: list[TableStep] = []
    if rowname_col:
        steps.append(TableStep("stub", {"column": rowname_col}))
    if groupname_col:
        steps.append(TableStep("group", {"column": groupname_col}))
    if locale:
        steps.append(TableStep("locale", {"locale": locale}))
    if title or subtitle:
        header = {"title": title or ""}
        if subtitle:
            header["subtitle"] = subtitle
        steps.append(TableStep("title", header))
    for col_list, _, kind in formats:
        if col_list:
            steps.append(TableStep("format", {"columns": list(col_list), "as": kind}))
    if source_note:
        steps.append(TableStep("source", {"text": source_note}))
    if striping:
        steps.append(TableStep("stripe"))
    if stylize is not None:
        steps.append(TableStep("stylize", {"style": stylize}))
    return steps


def to_great_table(
    df: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    rowname_col: str | None = None,
    groupname_col: str | None = None,
    fmt_number: list[str] | None = None,
    fmt_currency: list[str] | None = None,
    fmt_percent: list[str] | None = None,
    fmt_integer: list[str] | None = None,
    locale: str | None = None,
    source_note: str | None = None,
    striping: bool = False,
    stylize: int | None = None,
    steps: list[TableStep] | None = None,
) -> Any:
    """Create a great_tables GT object from a Polars DataFrame.

    Args:
        df: Polars DataFrame to render as a table.
        title: Table title (header).
        subtitle: Table subtitle.
        rowname_col: Column to use as row names (stub).
        groupname_col: Column to use for row grouping.
        fmt_number: Columns to format as numbers (with separators).
        fmt_currency: Columns to format as currency.
        fmt_percent: Columns to format as percentages.
        fmt_integer: Columns to format as integers.
        locale: Locale for formatting (e.g., 'en', 'de').
        source_note: Source note displayed at table footer.
        striping: Enable row striping.
        stylize: Apply a built-in style preset (1-6).
        steps: Table steps to build the table from first (a sheet's, say); the
            arguments' steps come after them.

    Returns:
        A great_tables GT object (can be saved, shown, or further customized).

    Raises:
        ValueError: If referenced columns don't exist in the DataFrame, or a step fails
            (a `StepError`, which is a ValueError).
    """
    extra = great_table_steps(
        df.columns,
        title=title,
        subtitle=subtitle,
        rowname_col=rowname_col,
        groupname_col=groupname_col,
        fmt_number=fmt_number,
        fmt_currency=fmt_currency,
        fmt_percent=fmt_percent,
        fmt_integer=fmt_integer,
        locale=locale,
        source_note=source_note,
        striping=striping,
        stylize=stylize,
    )
    return build_table(df, [*(steps or []), *extra])


def save_great_table(
    df: pl.DataFrame,
    dest: str,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    rowname_col: str | None = None,
    groupname_col: str | None = None,
    fmt_number: list[str] | None = None,
    fmt_currency: list[str] | None = None,
    fmt_percent: list[str] | None = None,
    fmt_integer: list[str] | None = None,
    locale: str | None = None,
    source_note: str | None = None,
    striping: bool = False,
    stylize: int | None = None,
    steps: list[TableStep] | None = None,
) -> str:
    """Create and save a great_tables table to a file, as HTML (whatever the file's
    extension: `sweet.core.table_steps.save_table` saves by extension).

    Args:
        df: Polars DataFrame to render.
        dest: Output file path (.html).
        All other args: Same as to_great_table().

    Returns:
        The output file path.
    """
    gt = to_great_table(
        df,
        title=title,
        subtitle=subtitle,
        rowname_col=rowname_col,
        groupname_col=groupname_col,
        fmt_number=fmt_number,
        fmt_currency=fmt_currency,
        fmt_percent=fmt_percent,
        fmt_integer=fmt_integer,
        locale=locale,
        source_note=source_note,
        striping=striping,
        stylize=stylize,
        steps=steps,
    )

    from pathlib import Path

    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Use as_raw_html() to avoid selenium dependency
    html = gt.as_raw_html()
    path.write_text(html, encoding="utf-8")

    return str(path)
