"""How values and types read on screen: the viewer's grid and the text tables share these."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import polars as pl

_SHORT_TYPES = {
    "Int8": "i8", "Int16": "i16", "Int32": "i32", "Int64": "i64", "Int128": "i128",
    "UInt8": "u8", "UInt16": "u16", "UInt32": "u32", "UInt64": "u64", "UInt128": "u128",
    "Float32": "f32", "Float64": "f64", "String": "str", "Boolean": "bool",
    "Date": "date", "Time": "time", "Categorical": "cat", "Null": "null",
}  # fmt: skip


def short_type(dtype: pl.DataType) -> str:
    """Compact dtype label, e.g. Int64 -> i64, Datetime(us) -> datetime."""
    name = dtype.base_type().__name__ if hasattr(dtype, "base_type") else str(dtype)
    return _SHORT_TYPES.get(name, name.lower())


def counted(count: int, word: str, words: str | None = None) -> str:
    """A count and its noun: "1 row", "2,400 rows" (`words` when the plural isn't `word`
    and an s)."""
    return f"{count:,} {word if count == 1 else words or word + 's'}"


def shape_text(rows: int, columns: int) -> str:
    """A table's size: "240 rows × 5 columns", or "1 row × 1 column"."""
    return f"{counted(rows, 'row')} × {counted(columns, 'column')}"


def share(fraction: float) -> str:
    """A fraction as a whole percentage, which reads 0% or 100% only if it is."""
    percent = round(fraction * 100)
    if 0 < fraction < 1:
        percent = min(max(percent, 1), 99)
    return f"{percent}%"


#: How a null is shown (and, typed, is read: see `is_null_text`)
NULL_TEXT = "∅"


def is_null_text(text: str) -> bool:
    """Whether text typed for a cell means null: it's blank, or how a null is shown."""
    return not text.strip() or text.strip() == NULL_TEXT


def typed_text(value: Any) -> str:
    """A cell's value as it's typed into a cell, and copied (null is empty)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    return str(value)


def format_value(value: Any) -> str:
    """Render a cell value as display text."""
    if value is None:
        return NULL_TEXT
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "∞" if value > 0 else "-∞"
        return format(value, ".10g")
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, str):
        return value.replace("\r\n", "↵").replace("\n", "↵").replace("\t", "→")
    return str(value)


def float_decimals(values: list[Any], cap: int = 6) -> int | None:
    """Decimal places that line up a float column's values on the point (1 to `cap`).

    None when fixed places would hide values (very large or very small numbers),
    which then keep `format_value`'s shortest form.
    """
    decimals = None
    for value in values:
        if not isinstance(value, float) or not math.isfinite(value):
            continue
        size = abs(value)
        if size >= 1e15 or 0 < size < 10**-cap:
            return None
        text = f"{value:.{cap}f}".rstrip("0")
        decimals = max(decimals or 1, len(text) - text.index(".") - 1)
    return decimals


def format_cell(value: Any, decimals: int | None = None) -> str:
    """A cell's display text: floats get `decimals` places (if given) so a column aligns."""
    if decimals is not None and isinstance(value, float) and math.isfinite(value):
        return f"{value:.{decimals}f}"
    return format_value(value)


__all__ = ["float_decimals", "format_cell", "format_value", "share", "short_type"]
