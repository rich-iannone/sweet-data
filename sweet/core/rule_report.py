"""Sweet's rules as a Pointblank validation, for the report the viewer and the HTML view show.

Each rule becomes the Pointblank step that checks it as `rules.check` does, so that the
report's counts are the rules' own: a comparison is `col_vals_gt` (or `_ge`, `_lt`, ...), a
set of values `col_vals_in_set`, a pattern `col_vals_regex`, and a length `col_vals_str_len`.
Where Pointblank's step would count otherwise (a NaN, which Polars orders after every number,
or the values of a column that isn't text, which a rule compares as text), the step is a
`col_vals_expr` of the rows that pass the rule. A rule that holds or fails for the table as a
whole (a column's type, or a rule that can't be checked) is a `specially`, with one test
unit, and a column that isn't there is a `col_exists`.

Each step is at its rule's severity: an error rule's step reaches Pointblank's error
threshold at its first failing row, a warning rule's its warning threshold, and an info
rule's none. (`max_null_pct` reaches it at the first null too many.)
"""

from __future__ import annotations

import math
import re
from typing import Any

import polars as pl

from .rules import (
    Rule,
    Violation,
    _allowed,
    _bounds,
    _comparison,
    _length,
    _max_pct,
    _pattern,
    between_fails,
    check,
    comparison_fails,
    kind_of,
    too_many_nulls,
    COMPARISONS,
)

_NUMBERS = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64,
)  # fmt: skip


def validation(
    df: pl.DataFrame,
    rules: list[Rule],
    *,
    name: str | None = None,
    label: str | None = None,
    violations: list[Violation | None] | None = None,
) -> Any:
    """The rules, checked on `df` as an interrogated Pointblank `Validate`.

    Args:
        name: The table's name, in the report's header.
        label: What the validation is, in the report's header (where the rules are from, say).
        violations: The rules' `check` on `df`, if it's been run.
    """
    import pointblank as pb

    violations = check(df, rules) if violations is None else violations
    validate = pb.Validate(df, tbl_name=name, label=label)
    for rule, violation in zip(rules, violations):
        _step(validate, df, rule, violation)
    return validate.interrogate(collect_extracts=False, collect_tbl_checked=False)


def report(
    df: pl.DataFrame,
    rules: list[Rule],
    *,
    title: str = "Rules",
    name: str | None = None,
    label: str | None = None,
    violations: list[Violation | None] | None = None,
) -> Any:
    """The rules' Pointblank report on `df`: a Great Tables table, a row for each rule.
    (Without Pointblank's footer, whose notes say each step's threshold: its W, E, and C
    columns show them.)"""
    checked = validation(df, rules, name=name, label=label, violations=violations)
    return checked.get_tabular_report(
        title=_markdown(title), incl_footer=False, incl_extracts=False
    )


def title(rules: list[Rule], violations: list[Violation | None]) -> str:
    """The rules' title, in the rules panel and the HTML view: how many of them fail."""
    if not rules:
        return "Rules"
    failing = sum(v is not None for v in violations)
    if not failing:
        return "Rules · it holds" if len(rules) == 1 else f"Rules · all {len(rules)} hold"
    return f"Rules · {failing} of {len(rules)} fail"


def _thresholds(severity: str, at: int = 1) -> Any:
    from pointblank import Thresholds

    if severity == "error":
        return Thresholds(error=at)
    if severity == "warning":
        return Thresholds(warning=at)
    return None


def _step(validate: Any, df: pl.DataFrame, rule: Rule, violation: Violation | None) -> None:
    """Add the step that checks `rule` (whose `check` on `df` is `violation`)."""
    if violation is not None and not violation.checked:
        validate.specially(
            _always(False), thresholds=_thresholds("error"), brief=_brief(rule, violation)
        )
        return
    column = rule.column
    common = {"thresholds": _thresholds(rule.severity), "brief": _brief(rule)}
    if column and column not in df.columns:
        validate.col_exists(column, **common)
        return
    kind = kind_of(rule.check)
    if kind == "type":
        common["brief"] = _brief(rule, violation)
        validate.specially(_always(violation is None), **common)
    elif kind == "expression":
        from .steps import sql_holds

        holds = sql_holds(df, rule.check.strip())  # (A date in quotes is one, as in `check`)
        validate.col_vals_expr(pl.lit(holds).fill_null(True), **common)
    elif kind == "not_null":
        validate.col_vals_not_null(column, **common)
    elif kind == "max_null_pct":
        common["thresholds"] = _thresholds(rule.severity, _most_nulls(rule, df.height))
        validate.col_vals_not_null(column, **common)
    elif kind == "unique":
        first = pl.col(column).is_first_distinct() | pl.col(column).is_null()
        validate.col_vals_expr(first, **common)
    elif kind == "regex":
        validate.col_vals_regex(column, _pattern(rule), na_pass=True, **common)
    elif kind == "length":
        _, shortest, limit = _length(rule)
        bound = {"min_val": limit} if shortest else {"max_val": limit}
        validate.col_vals_str_len(column, **bound, na_pass=True, **common)
    elif kind == "in" and df[column].dtype == pl.Utf8:
        validate.col_vals_in_set(column, [*sorted(_allowed(rule)), None], **common)
    elif kind == "in":
        allowed = sorted(_allowed(rule))
        held = pl.col(column).cast(pl.Utf8).is_in(allowed).fill_null(True)
        validate.col_vals_expr(held, **common)
    elif kind == "comparison":
        op, _, value = _comparison(rule)
        if _plain(df[column], value):
            method = getattr(validate, f"col_vals_{COMPARISONS[op][1]}")
            method(column, value, na_pass=True, **common)
        else:
            fails = comparison_fails(rule, df[column].dtype)
            validate.col_vals_expr((~fails).fill_null(True), **common)
    else:  # between
        low, high = _bounds(rule)
        if _plain(df[column], low, high) and low <= high:
            validate.col_vals_between(column, low, high, na_pass=True, **common)
        else:
            fails = between_fails(rule, df[column].dtype)
            validate.col_vals_expr((~fails).fill_null(True), **common)


def _always(holds: bool) -> Any:
    """A `specially` check that holds, or fails, for the whole table (Pointblank calls it
    with nothing)."""
    return lambda: holds


def _plain(values: pl.Series, *bounds: Any) -> bool:
    """Whether Pointblank compares `values` with `bounds` as Polars does: numbers, with no
    NaN (which Polars orders after every number, and Pointblank passes)."""
    if values.dtype not in _NUMBERS:
        return False
    if not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds):
        return False
    return not (values.dtype.is_float() and values.is_nan().any())


def _most_nulls(rule: Rule, rows: int) -> int:
    """The fewest nulls that fail a `max_null_pct` rule on `rows` rows (one more than the
    rows, where none can)."""
    most = _max_pct(rule)
    at = max(math.floor(most * rows / 100) + 1, 1) if rows else 1
    while at > 1 and too_many_nulls(at - 1, rows, most):
        at -= 1
    while at <= rows and not too_many_nulls(at, rows, most):
        at += 1
    return at


#: Markdown's punctuation, which a brief or a title escapes (with HTML's)
_MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>&])")


def _markdown(text: str) -> str:
    """`text` as Markdown, word for word."""
    return _MARKDOWN.sub(r"\\\1", text)


def _brief(rule: Rule, violation: Violation | None = None) -> str:
    """A step's brief: the rule's name and check (unless the name says it, as a rule's
    name does by default), and why, for a rule that fails for the whole table."""
    brief = f"**{_markdown(rule.name)}**"
    if rule.check.strip() not in rule.name:
        brief += f" · {_markdown(rule.check.strip())}"
    if violation is not None and not violation.failing_rows:
        brief += f" · {_markdown(violation.message)}"
    return brief
