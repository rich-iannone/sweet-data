"""Finding values in a sheet: which cells match a search, how many do, and the next one.

A search looks for text within cells (numbers and dates as Polars writes them as text),
for a whole cell's value (read as the column's type, as it's typed into a cell), or for
a regular expression within cells. The matching runs in Polars over a view's frame, so
a search of a big file stays lazy.

`replace` steps (in `steps.py`) match the same way, so what a search finds is what
replacing it changes.
"""

from __future__ import annotations

import polars as pl

from .steps import MATCH_MODES, StepError, find_pattern, literal, regex_problem, typed_value

#: Each row's position in the frame searched
POS = "__sweet_pos"


def _nested(dtype: pl.DataType) -> bool:
    return dtype.is_nested() or dtype in (pl.Binary, pl.Object)


def match_expr(
    column: str,
    dtype: pl.DataType,
    query: str,
    *,
    match: str = "text",
    ignore_case: bool = True,
) -> pl.Expr | None:
    """Whether each cell of `column` (of type `dtype`) matches `query`; null is no
    match. None if no cell of the column can match (a whole value that isn't of its
    type, say, or a list column).

    Raises:
        StepError: If `query` is an invalid regular expression.
    """
    if match not in MATCH_MODES:
        raise StepError("match must be 'text', 'cell', or 'regex'")
    if _nested(dtype):
        return None
    col = pl.col(column)
    if match == "cell":
        if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
            text = col if dtype == pl.String else col.cast(pl.String)
            return text.str.to_lowercase() == query.lower() if ignore_case else text == query
        try:
            typed_value(query, dtype)
        except StepError:
            return None
        return col == literal(query, dtype)
    if not query:
        return None
    if match == "regex" and (problem := regex_problem(query)):
        raise StepError(f"Invalid regular expression: {problem}")
    text = col if dtype == pl.String else col.cast(pl.String)
    pattern = find_pattern(query, match, ignore_case)
    return text.str.contains(query, literal=True) if pattern is None else text.str.contains(pattern)


def _hits(exprs: dict[str, pl.Expr]) -> list[pl.Expr]:
    """A flag per searched column (named by its index in `exprs`)."""
    return [e.fill_null(False).alias(str(i)) for i, e in enumerate(exprs.values())]


def matches_in(chunk: pl.DataFrame, exprs: dict[str, pl.Expr]) -> dict[str, set[int]]:
    """The rows (indexes into `chunk`) where each searched column matches."""
    flags = chunk.select(_hits(exprs))
    return {c: set(flags[str(i)].arg_true().to_list()) for i, c in enumerate(exprs)}


def count_matches(
    frame: pl.LazyFrame,
    exprs: dict[str, pl.Expr],
    columns: list[str],
    at: tuple[int, int] | None = None,
) -> tuple[int, int | None]:
    """How many cells match, and which match (1-based, in reading order) the cell at
    `at` (row, index into `columns`) is, if it is one.

    `exprs` maps searched columns to `match_expr`s; `columns` is every column, in the
    order the view shows them.
    """
    if not exprs:
        return 0, None
    flags = [e.cast(pl.UInt32) for e in _hits(exprs)]
    row = at[0] if at is not None else -1
    here = pl.col(POS) == row
    frame = frame.with_row_index(POS)
    counts = frame.select(
        pl.sum_horizontal(flags).sum().alias("total"),
        pl.sum_horizontal(flags).filter(pl.col(POS) < row).sum().alias("before"),
        *[f.filter(here).first().alias(f"here{i}") for i, f in enumerate(flags)],
    ).collect()
    total, before, *hits = counts.row(0)
    if at is None:
        return total, None
    places = [columns.index(c) for c in exprs]
    if not any(hit and place == at[1] for hit, place in zip(hits, places)):
        return total, None
    return total, before + sum(1 for hit, place in zip(hits, places) if hit and place <= at[1])


def next_match(
    frame: pl.LazyFrame,
    exprs: dict[str, pl.Expr],
    columns: list[str],
    at: tuple[int, int],
    *,
    backwards: bool = False,
    inclusive: bool = False,
) -> tuple[int, int] | None:
    """The cell (row, index into `columns`) of the next match after the cell at `at` in
    reading order (or the one before it), wrapping around; None if nothing matches.
    With `inclusive`, the cell at `at` is a candidate too.
    """
    if not exprs:
        return None
    row, col = at
    places = [columns.index(c) for c in exprs]
    flagged = (
        frame.with_row_index(POS)
        .select(POS, *_hits(exprs))
        .filter(pl.any_horizontal(pl.exclude(POS)))
    )

    def hits(found: pl.DataFrame) -> list[tuple[int, list[int]]]:
        return [(r[0], [p for p, hit in zip(places, r[1:]) if hit]) for r in found.iter_rows()]

    pick = max if backwards else min
    if backwards:
        nearby = pl.concat(
            [flagged.filter(pl.col(POS) == row), flagged.filter(pl.col(POS) < row).tail(1)]
        )
    else:
        nearby = pl.concat(
            [flagged.filter(pl.col(POS) == row), flagged.filter(pl.col(POS) > row).head(1)]
        )
    for pos, cells in hits(nearby.collect()):
        if pos == row:
            if backwards:
                cells = [c for c in cells if c < col or (inclusive and c == col)]
            else:
                cells = [c for c in cells if c > col or (inclusive and c == col)]
        if cells:
            return pos, pick(cells)
    wrapped = hits((flagged.tail(1) if backwards else flagged.head(1)).collect())
    if wrapped:
        pos, cells = wrapped[0]
        return pos, pick(cells)
    return None
