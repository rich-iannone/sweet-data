"""Formats suggested for a table's columns, from their types, their names, and their values:
money for `revenue`, a percentage for `share` (of fractions), a date style for dates, and
so on. The table designer proposes them (Ctrl+G: see `sweet.ui.viewer.designer`), for the
person to keep, change, or clear."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import polars as pl

from .steps import StepError
from .table_steps import TableStep, check_table, gt_args

#: Words of a column's name that say it's money
MONEY = frozenset({
    "revenue", "revenues", "sales", "price", "prices", "cost", "costs", "amount", "amounts",
    "income", "profit", "profits", "spend", "spending", "budget", "fee", "fees", "fare",
    "fares", "salary", "salaries", "wage", "wages", "payment", "payments", "earnings",
    "expense", "expenses", "tax", "taxes", "balance", "dollars", "euros", "pounds", "yen",
})  # fmt: skip
#: Currencies' codes, which say which money a name's is
CURRENCIES = frozenset({
    "usd", "eur", "gbp", "jpy", "chf", "cad", "aud", "nzd", "cny", "inr", "sek", "nok",
    "dkk", "krw", "brl", "mxn", "zar", "sgd", "hkd",
})  # fmt: skip
#: Words that say a column is a percentage (of fractions, or out of 100)
PERCENTS = frozenset({"pct", "percent", "percentage", "perc"})
#: Words that say it's a share of something: a percentage, if its values are fractions
SHARES = frozenset({
    "share", "rate", "ratio", "growth", "margin", "proportion", "prop", "change", "yield",
})  # fmt: skip
#: Words that say a number is a name (an id, a year, a code): it's best as it is
NAMES = frozenset({
    "id", "ids", "year", "years", "yr", "fy", "zip", "zipcode", "postcode", "code", "phone",
    "isbn", "key", "no",
})  # fmt: skip
#: Words that say a number is a duration, and its unit
DURATIONS = {
    "seconds": "seconds", "secs": "seconds", "sec": "seconds", "minutes": "minutes",
    "mins": "minutes", "hours": "hours", "hrs": "hours",
}  # fmt: skip
#: Words that say a number is a size in bytes
BYTES = frozenset({"bytes", "filesize"})
URL = re.compile(r"https?://\S+")
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


@dataclass(frozen=True)
class SuggestedFormat:
    """A column's format, suggested (a `format` step), and why (as in "money, by its
    name")."""

    column: str
    step: TableStep
    why: str


def words(name: str) -> list[str]:
    """A column's name in words, in lowercase: `revenueUSD` and `revenue_usd` are revenue
    and usd."""
    return re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())


def _decimals(values: pl.Series, places: int) -> bool:
    """Whether a value has more than `places` decimal places."""
    scaled = values.cast(pl.Float64) * 10**places
    return bool(((scaled - scaled.round()).abs() > 1e-9).any())


def _number(name: str, values: pl.Series) -> tuple[str, dict[str, Any], str] | None:
    said = words(name)
    named = set(said)
    if named & NAMES:
        return None
    top = float(values.abs().max())  # type: ignore[arg-type]
    whole = values.dtype.is_integer()
    if named & (MONEY | CURRENCIES):
        code = next((w.upper() for w in said if w in CURRENCIES), None)
        return "currency", {"currency": code} if code else {}, "money, by its name"
    if named & PERCENTS and top <= 100:
        decimals = {"decimals": 0 if whole else 1}
        if top <= 1 and not whole:
            return "percent", decimals, "a percentage, by its name"
        return "percent", {**decimals, "scaled": False}, "a percentage out of 100, by its name"
    if named & SHARES and top <= 1 and not whole:
        return "percent", {"decimals": 1}, "a share, by its name and its fractions"
    unit = next((DURATIONS[w] for w in said if w in DURATIONS), None)
    if unit is not None:
        return "duration", {"input": unit}, f"a duration in {unit}, by its name"
    if named & BYTES:
        return "bytes", {}, "a size in bytes, by its name"
    if whole or not _decimals(values, 0):
        if values.min() >= 1800 and top <= 2100:  # type: ignore[operator]
            return None  # (Years, most likely: 2,024 isn't one)
        return ("integer", {}, "whole numbers in the thousands") if top >= 1000 else None
    if top >= 1000:
        return "number", {}, "numbers in the thousands"
    if top >= 1 and _decimals(values, 2):
        return "number", {}, "numbers to more than two decimal places"
    return None


def _format(name: str, values: pl.Series) -> tuple[str, dict[str, Any], str] | None:
    """A column's format (its kind, options, and why), from its values (not null)."""
    dtype = values.dtype
    base = dtype.base_type()
    if base == pl.Date:
        return "date", {"style": "yMMMd"}, "dates"
    if base == pl.Datetime:
        return "datetime", {"style": "yMMMd", "time_style": "Hm"}, "dates and times"
    if base == pl.Time:
        return "time", {"style": "Hm"}, "times of day"
    if base == pl.Duration:
        return "duration", {}, "durations"
    if dtype == pl.Boolean:
        return "boolean", {"style": "check-mark"}, "true or false"
    if base in (pl.List, pl.Array) and dtype.inner.is_numeric():  # type: ignore[attr-defined]
        return "nanoplot", {}, "lists of numbers"
    if dtype == pl.String:
        text = values.cast(pl.String)
        if text.str.contains(rf"^{URL.pattern}$").all():
            return "url", {}, "links"
        if text.str.contains(rf"^{EMAIL.pattern}$").all():
            return "email", {}, "email addresses"
        return None
    if dtype.is_numeric():
        return _number(name, values)
    return None


def suggest_formats(frame: pl.DataFrame, steps: list[TableStep]) -> list[SuggestedFormat]:
    """A format for each column of `frame` that `steps` (the table's) don't format, hide,
    or name the rows or groups by, where its type, its name, or its values suggest one (and
    the table still renders with it)."""
    active = [s for s in steps if s.enabled]
    args = gt_args(active)
    taken = {args.get("rowname_col"), args.get("groupname_col")}
    for step in active:
        if step.kind in ("format", "hide"):
            taken |= set(step.params.get("columns") or [])
    found = []
    for name in frame.columns:
        values = frame[name].drop_nulls()
        if name in taken or values.len() == 0:
            continue
        made = _format(name, values)
        if made is None:
            continue
        kind, options, why = made
        step = TableStep("format", {"columns": [name], "as": kind, **options})
        found.append(SuggestedFormat(name, step, why))
    if not found:
        return found
    try:
        check_table(frame, active)
    except StepError:  # (The table's steps don't render yet: the formats with GT()'s alone)
        active = [s for s in active if s.gt_args()]
    try:
        check_table(frame, [*active, *(f.step for f in found)])
        return found
    except StepError:  # (One doesn't fit the table: the ones that do)
        kept: list[SuggestedFormat] = []
        for suggested in found:
            try:
                check_table(frame, [*active, *(f.step for f in kept), suggested.step])
            except StepError:
                continue
            kept.append(suggested)
        return kept


__all__ = ["SuggestedFormat", "suggest_formats", "words"]
