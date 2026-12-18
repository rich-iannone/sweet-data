"""The text form: a step as a line that says what it does.

    filter revenue > 0 and region != 'Test'
    sort -order_date, region
    aggregate by region: total = sum(revenue), orders = count()

`parse_step` reads a line as a `Step`, and `step_line` writes a step as one (or gives
None, for the steps no line says: cell edits, steps written as Polars expressions, and code
on more than one line). A step's line reads back as the same step, so it's what the steps
panel, the audit log, and the pipeline file show, and what the `:` command line,
`propose_step`, `sweet do`, and `Workspace.do` take.

How a line is written (`FORMS` has every verb's form):

- The verb (the step's kind), then its parts. The words of a form ignore case.
- A column is a bare word (`order_date`) or in double quotes (`"unit price"`, with `""` for
  a quote inside), and `jan..dec` is the columns from jan to dec. A bare name that isn't a
  column, but matches one when case is ignored, is that column.
- Text is in single quotes (`'East'`, with `''` for a quote inside).
- Expressions (a filter's condition, a new column's value, aggregates) are DuckDB SQL, and
  types are Polars' (Int64, Float64, String, Date, ...).

`split_steps` splits text into steps: they're separated by `|` (outside quotes and
brackets, and not `||`, SQL's concatenation) or by new lines, and an indented line
continues the one above.
"""

from __future__ import annotations

import difflib
import math
import re
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from .steps import PIVOT_AGGS, Step, StepError, columns_not_found, parse_dtype

#: Each verb's form ([optional] parts, a|b for one or the other, ... for more), and an
#: example of it
FORMS: dict[str, tuple[str, str]] = {
    "filter": ("filter <condition>", "filter revenue > 0 and region != 'Test'"),
    "sort": ("sort [-]col [desc], ... [nulls last]", "sort -revenue, region"),
    "select": ("select cols", "select order_id, region..revenue"),
    "drop": ("drop cols", "drop notes, internal_id"),
    "rename": ("rename col -> new, ...", "rename amt -> amount, cust -> customer"),
    "move": ("move cols to first|last | move cols before|after col", "move total after revenue"),
    "cast": (
        "cast cols: Type, ... [numbers in text] [or null]",
        "cast order_date: Date, qty: Int64",
    ),
    "fill": (
        "fill cols with <value> | fill cols down|up [in order of [-]col, ...]",
        "fill region with 'Unknown'",
    ),
    "replace": (
        "replace [cells|regex] 'find' with 'new'|null in cols [ignoring case]",
        "replace 'N/A' with null in region",
    ),
    "mutate": ("mutate name = <expression>", "mutate margin = revenue - cost"),
    "dedupe": ("dedupe [on cols] [keep last]", "dedupe on email keep last"),
    "aggregate": (
        "aggregate [by cols:] name = <aggregate>, ...",
        "aggregate by region: total = sum(revenue), orders = count()",
    ),
    "pivot": ("pivot [row cols] by col: agg(col)", "pivot region by month: sum(revenue)"),
    "unpivot": (
        "unpivot cols [into name, value] [keeping cols]",
        "unpivot jan..dec into month, sales",
    ),
    "split": ("split col by 'sep' into names [keep]", "split name by ' ' into first, last"),
    "combine": ("combine cols into name [with 'sep'] [keep]", "combine first, last into name"),
    "bin": (
        "bin col at n, ... [labels 'a', ...] [closed left] [into name] | bin col every n",
        "bin age at 18, 65 labels 'young', 'adult', 'senior'",
    ),
    "slice": ("slice first n | last n | from i | n from i", "slice first 100"),
    "sample": ("sample n | p% [seed s]", "sample 10% seed 1"),
    "join": ("join path [as format] on cols [inner]", "join customers.csv on customer_id"),
    "concat": ("concat path [as format]", "concat orders_2024.csv"),
    "window_agg": (
        "window_agg every interval of col [by cols]: name = <aggregate>, ...",
        "window_agg every 1h of ts: requests = count()",
    ),
    "sql": ("sql <query on df>", "sql select region, count(*) as n from df group by region"),
    "polars": ("polars <Polars code on df>", "polars df.with_columns(pl.col('qty') * 2)"),
}

#: Type names, offered as a cast's type is typed
TYPES = (
    "String", "Int64", "Float64", "Boolean", "Date", "Datetime", "Time", "Duration",
    "Categorical", "Decimal", "Int32", "Int16", "Int8", "UInt64", "UInt32", "UInt16",
    "UInt8", "Float32",
)  # fmt: skip

#: The words of each verb's form, offered (with the columns) as a line is typed
KEYWORDS: dict[str, tuple[str, ...]] = {
    "sort": ("desc", "asc", "nulls", "last", "first"),
    "move": ("to", "first", "last", "before", "after"),
    "cast": ("numbers", "in", "text", "or", "null", *TYPES),
    "fill": ("with", "down", "up", "in", "order", "of", "null", "true", "false"),
    "replace": ("cells", "regex", "with", "null", "in", "ignoring", "case"),
    "dedupe": ("on", "keep", "first", "last"),
    "aggregate": ("by",),
    "pivot": ("by", *PIVOT_AGGS),
    "unpivot": ("into", "keeping"),
    "split": ("by", "into", "keep"),
    "combine": ("into", "with", "keep"),
    "bin": ("at", "every", "labels", "closed", "left", "right", "into"),
    "slice": ("first", "last", "from"),
    "sample": ("seed",),
    "join": ("as", "on", "inner", "left"),
    "concat": ("as",),
    "window_agg": ("every", "of", "by"),
}

#: Params a step's line doesn't say: the types the forms record for exact code (a fill's,
#: a replace's), and options with no words (where a new column goes, a SQL step's table).
#: The pipeline file keeps them beside the line.
EXTRAS: dict[str, tuple[str, ...]] = {
    "fill": ("dtype",),
    "replace": ("dtypes",),
    "mutate": ("position",),
    "sql": ("table",),
    "polars": ("extra_cells",),
}

#: Each step's params that are the same left out, for comparing steps
_DEFAULTS: dict[str, dict[str, Any]] = {
    "sort": {"descending": False, "nulls_last": False},
    "move": {"to": None, "before": None, "after": None},
    "cast": {"strict": True, "numbers": False},
    "fill": {"strategy": "value", "descending": False, "order_by": None},
    "replace": {"match": "text", "ignore_case": False},
    "dedupe": {"keep": "first", "columns": None},
    "aggregate": {"by": None},
    "pivot": {"agg": "first", "index": None, "values": None},
    "unpivot": {"into": ["variable", "value"], "index": None},
    "split": {"keep": False},
    "combine": {"separator": " ", "keep": False},
    "bin": {"closed": "right", "labels": None, "into": None, "breaks": None, "width": None},
    "slice": {"offset": 0, "length": None},
    "sample": {"seed": 0, "n": None, "fraction": None},
    "join": {"how": "left", "format": None},
    "concat": {"format": None},
    "window_agg": {"by": None},
}

#: Params that name columns (or new columns), where one name is the same as a list of it
_LISTS: dict[str, tuple[str, ...]] = {
    "sort": ("columns",), "select": ("columns",), "drop": ("columns",), "move": ("columns",),
    "fill": ("columns", "order_by"), "replace": ("columns",), "dedupe": ("columns",),
    "aggregate": ("by",), "window_agg": ("by",), "pivot": ("index",),
    "unpivot": ("columns", "index"), "combine": ("columns",), "split": ("into",),
    "join": ("on",),
}  # fmt: skip

_PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_TYPE = re.compile(r"(?:pl\.)?[A-Za-z_][A-Za-z0-9_]*")
#: A path that needs quotes in a line
_ODD_PATH = re.compile(r"""[\s'"|,]|^(?:as|on)$""", re.IGNORECASE)


# -----------------------------------------------------------------------------
# Splitting text into steps
# -----------------------------------------------------------------------------


def _top_level(text: str, start: int = 0, end: int | None = None) -> Iterator[tuple[int, str]]:
    """Each character of `text[start:end]` outside quotes and brackets, with its index."""
    end = len(text) if end is None else end
    quote, depth = None, 0
    for i in range(start, end):
        ch = text[i]
        if quote:
            if ch == quote:  # (A doubled quote inside closes and opens again)
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        elif depth == 0:
            yield i, ch


def _is_bar(text: str, i: int) -> bool:
    """Whether the `|` at `i` separates steps (rather than being half of SQL's `||`)."""
    return text[i - 1 : i] != "|" and text[i + 1 : i + 2] != "|"


def _split_top(text: str, sep: str, start: int, end: int) -> list[tuple[int, int]]:
    """The spans of `text[start:end]` between `sep`s outside quotes and brackets."""
    spans, at = [], start
    for i, ch in _top_level(text, start, end):
        if ch == sep:
            spans.append((at, i))
            at = i + 1
    spans.append((at, end))
    return spans


def split_steps(text: str) -> list[str]:
    """The steps in `text`, a line each: separated by `|` (outside quotes and brackets,
    and not `||`) or new lines. An indented line continues the one above, and blank lines
    and lines starting with `#` are skipped."""
    text = textwrap.dedent(text)
    steps: list[str] = []
    piece: list[str] = []
    at = 0

    def cut(i: int) -> None:
        piece.append(text[at:i])
        steps.append("".join(piece).strip())
        piece.clear()

    for i, ch in _top_level(text):
        if ch == "|" and _is_bar(text, i):
            cut(i)
            at = i + 1
        elif ch == "\n":
            if text[i + 1 : i + 2] in (" ", "\t"):
                piece.append(text[at:i] + " ")  # (A continued line is joined with a space)
                at = i + 1
                while at < len(text) and text[at] in " \t":
                    at += 1
            else:
                cut(i)
                at = i + 1
    cut(len(text))
    return [step for step in steps if step and not step.startswith("#")]


# -----------------------------------------------------------------------------
# Reading a line
# -----------------------------------------------------------------------------


def _either(words: Sequence[str]) -> str:
    quoted = [f'"{w}"' for w in words]
    if len(quoted) < 3:
        return " or ".join(quoted)
    return ", ".join(quoted[:-1]) + ", or " + quoted[-1]


def _range(first: str, last: str, columns: list[str] | None) -> list[str]:
    if columns is None:
        raise StepError(f"{first}..{last} needs the sheet's columns: name each column instead")
    missing = [c for c in (first, last) if c not in columns]
    if missing:
        raise StepError(columns_not_found(missing, columns))
    i, j = columns.index(first), columns.index(last)
    if i > j:
        raise StepError(f"In {first}..{last}, {first} comes after {last}")
    return columns[i : j + 1]


class _Reader:
    """Reads a line's parts in turn, saying what it expected where it went wrong."""

    def __init__(
        self, line: str, verb: str, columns: list[str] | None, start: int, end: int | None = None
    ) -> None:
        self.line, self.verb, self.columns = line, verb, columns
        self.pos, self.end = start, len(line) if end is None else end

    # -- errors ------------------------------------------------------------------

    def example(self) -> str:
        return f"Write it like: {FORMS[self.verb][1]}"

    def _context(self) -> tuple[str, str]:
        self._skip()
        before = self.line[: self.pos].rstrip()
        if len(before) > 40:
            before = "…" + before[-39:]
        rest = self.line[self.pos : self.end].strip()
        if len(rest) > 24:
            rest = rest[:23] + "…"
        return before, rest

    def error(self, what: str) -> StepError:
        before, rest = self._context()
        found = f', not "{rest}"' if rest else ""
        return StepError(f'After "{before}": expected {what}{found}. {self.example()}')

    def done(self) -> None:
        if not self.at_end():
            before, rest = self._context()
            raise StepError(f'After "{before}": didn\'t expect "{rest}". {self.example()}')

    # -- punctuation and words ----------------------------------------------------

    def _skip(self) -> None:
        while self.pos < self.end and self.line[self.pos].isspace():
            self.pos += 1

    def at_end(self) -> bool:
        self._skip()
        return self.pos >= self.end

    def peek(self, text: str) -> bool:
        self._skip()
        return self.line.startswith(text, self.pos, self.end)

    def punct(self, text: str) -> bool:
        if self.peek(text):
            self.pos += len(text)
            return True
        return False

    def expect_punct(self, text: str) -> None:
        if not self.punct(text):
            raise self.error(f'"{text}"')

    def keyword(self, *words: str) -> str | None:
        """One of `words` (ignoring case), if it's next."""
        self._skip()
        m = _PLAIN.match(self.line, self.pos, self.end)
        if m is not None and m.group().lower() in words:
            self.pos = m.end()
            return m.group().lower()
        return None

    def expect(self, *words: str) -> str:
        word = self.keyword(*words)
        if word is None:
            raise self.error(_either(words))
        return word

    # -- names --------------------------------------------------------------------

    def _quoted(self, quote: str, what: str) -> str:
        parts, i = [], self.pos + 1
        while True:
            j = self.line.find(quote, i, self.end)
            if j < 0:
                raise StepError(
                    f"The quotes at {self.line[self.pos : self.end].strip()[:24]} aren't "
                    f"closed. {self.example()}"
                )
            parts.append(self.line[i:j])
            if self.line.startswith(quote, j + 1, self.end):
                parts.append(quote)
                i = j + 2
            else:
                self.pos = j + 1
                return "".join(parts)

    def name(self, what: str = "a name") -> str:
        """A name as written: a bare word, or in double quotes."""
        self._skip()
        if self.peek('"'):
            return self._quoted('"', what)
        m = _PLAIN.match(self.line, self.pos, self.end)
        if m is None:
            if self.peek("'"):
                raise StepError(
                    "Names go in double quotes, like \"unit price\" (single quotes are for "
                    f"text). {self.example()}"
                )
            raise self.error(what)
        self.pos = m.end()
        return m.group()

    def names(self, what: str = "a name") -> list[str]:
        out = [self.name(what)]
        while self.punct(","):
            out.append(self.name(what))
        return out

    def column(self, what: str = "a column") -> str:
        """A column's name: a bare one that isn't a column is the column it matches when
        case is ignored (if just one does)."""
        quoted = self.peek('"')
        name = self.name(what)
        if quoted or self.columns is None or name in self.columns:
            return name
        matches = [c for c in self.columns if c.lower() == name.lower()]
        return matches[0] if len(matches) == 1 else name

    def column_range(self, what: str = "a column") -> list[str]:
        """A column, or the columns from one to another (`a..b`)."""
        first = self.column(what)
        if not self.punct(".."):
            return [first]
        return _range(first, self.column("the last column of the range"), self.columns)

    def columns_list(self, what: str = "a column") -> list[str]:
        """Columns (and ranges of them), separated by commas."""
        out = self.column_range(what)
        while self.punct(","):
            out += self.column_range(what)
        return out

    def sort_keys(self) -> tuple[list[str], list[bool]]:
        """Columns to sort by, each with `-` before it (or `desc` after) for descending."""
        columns: list[str] = []
        flags: list[bool] = []
        while True:
            descending = self.punct("-")
            keys = self.column_range()
            word = self.keyword("desc", "asc")
            if word is not None:
                descending = word == "desc"
            columns += keys
            flags += [descending] * len(keys)
            if not self.punct(","):
                return columns, flags

    # -- values -------------------------------------------------------------------

    def string(self, what: str) -> str:
        """Text in single quotes."""
        self._skip()
        if self.peek('"'):
            raise StepError(
                f"Text goes in single quotes, like 'East' (double quotes are for names). "
                f"{self.example()}"
            )
        if not self.peek("'"):
            raise self.error(what)
        return self._quoted("'", what)

    def strings(self, what: str) -> list[str]:
        out = [self.string(what)]
        while self.punct(","):
            out.append(self.string(what))
        return out

    def number_text(self, what: str) -> str:
        self._skip()
        m = _NUMBER.match(self.line, self.pos, self.end)
        if m is None:
            raise self.error(what)
        self.pos = m.end()
        return m.group()

    def number(self, what: str) -> int | float:
        text = self.number_text(what)
        return float(text) if any(c in text for c in ".eE") else int(text)

    def numbers(self, what: str) -> list[int | float]:
        out = [self.number(what)]
        while self.punct(","):
            out.append(self.number(what))
        return out

    def whole(self, what: str, *, least: int | None = 0) -> int:
        start = self.pos
        value = self.number(what)
        if not isinstance(value, int) or (least is not None and value < least):
            self.pos = start
            raise self.error(what)
        return value

    def value(self, what: str) -> Any:
        """Text, a number, true or false, or null."""
        self._skip()
        if self.peek("'") or self.peek('"'):
            return self.string(what)
        word = self.keyword("null", "true", "false")
        if word is not None:
            return {"null": None, "true": True, "false": False}[word]
        return self.number(what)

    def chunk(self, what: str) -> str:
        """Everything up to the next space."""
        self._skip()
        start = self.pos
        while self.pos < self.end and not self.line[self.pos].isspace():
            self.pos += 1
        if self.pos == start:
            raise self.error(what)
        return self.line[start : self.pos]

    def path(self, what: str = "a file's path") -> str:
        """A path: bare, or in quotes (if it has spaces, say)."""
        self._skip()
        for quote in "'\"":
            if self.peek(quote):
                return self._quoted(quote, what)
        return self.chunk(what)

    def dtype(self) -> str:
        """A type's name, as written (`Int64`, `pl.Date`, `Datetime(time_unit='ms')`)."""
        self._skip()
        m = _TYPE.match(self.line, self.pos, self.end)
        if m is None:
            raise self.error("a type, like Int64, Float64, String, or Date")
        end = m.end()
        if self.line.startswith("(", end, self.end):
            depth, close = 0, None
            for i in range(end, self.end):  # (The type's own brackets)
                if self.line[i] == "(":
                    depth += 1
                elif self.line[i] == ")":
                    depth -= 1
                    if depth == 0:
                        close = i
                        break
            if close is None:
                raise StepError(f"{self.line[self.pos : self.end].strip()} has no closing )")
            end = close + 1
        text = self.line[self.pos : end]
        try:
            parse_dtype(text)
        except StepError:
            close_names = difflib.get_close_matches(m.group().removeprefix("pl."), TYPES, n=1)
            hint = f" (did you mean {close_names[0]}?)" if close_names else ""
            raise StepError(f"Unknown type '{text}'{hint}. {self.example()}") from None
        self.pos = end
        return text

    def rest(self, what: str) -> str:
        """The rest of the line (an expression, say)."""
        self._skip()
        text = self.line[self.pos : self.end].strip()
        if not text:
            raise self.error(what)
        self.pos = self.end
        return text

    def aggregates(self) -> dict[str, str]:
        """`name = <aggregate>`, separated by commas."""
        self._skip()
        aggs: dict[str, str] = {}
        for start, end in _split_top(self.line, ",", self.pos, self.end):
            part = _Reader(self.line, self.verb, self.columns, start, end)
            name = part.name("a name for the result, like total")
            part.expect_punct("=")
            if name in aggs:
                raise StepError(f"'{name}' is named twice. {self.example()}")
            aggs[name] = part.rest("a SQL aggregate, like sum(revenue)")
        self.pos = self.end
        return aggs


# -- each verb's parts ------------------------------------------------------------


def _descending(flags: list[bool]) -> dict[str, Any]:
    if not any(flags):
        return {}
    return {"descending": True if all(flags) else flags}


def _read_filter(r: _Reader) -> dict[str, Any]:
    return {"sql": r.rest("a condition, like revenue > 0")}


def _read_sort(r: _Reader) -> dict[str, Any]:
    columns, flags = r.sort_keys()
    params: dict[str, Any] = {"columns": columns, **_descending(flags)}
    if r.keyword("nulls"):
        params["nulls_last"] = r.expect("last", "first") == "last"
    return params


def _read_columns(r: _Reader) -> dict[str, Any]:
    return {"columns": r.columns_list()}


def _read_rename(r: _Reader) -> dict[str, Any]:
    mapping: dict[str, str] = {}
    while True:
        old = r.column()
        if not (r.punct("->") or r.punct("→") or r.keyword("to")):
            raise r.error('"->" and the new name')
        mapping[old] = r.name("the new name")
        if not r.punct(","):
            return {"mapping": mapping}


def _read_move(r: _Reader) -> dict[str, Any]:
    columns = r.columns_list()
    r.keyword("to")
    where = r.expect("first", "last", "before", "after")
    if where in ("first", "last"):
        return {"columns": columns, "to": where}
    return {"columns": columns, where: r.column()}


def _read_cast(r: _Reader) -> dict[str, Any]:
    mapping: dict[str, str] = {}
    while True:
        columns = r.columns_list()
        r.expect_punct(":")
        dtype = r.dtype()
        mapping.update(dict.fromkeys(columns, dtype))
        if not r.punct(","):
            break
    params: dict[str, Any] = {"columns": mapping}
    while True:
        if r.keyword("numbers"):
            r.expect("in")
            r.expect("text")
            params["numbers"] = True
        elif r.keyword("or"):
            r.expect("null")
            params["strict"] = False
        else:
            return params


def _read_fill(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"columns": r.columns_list()}
    how = r.expect("with", "down", "up")
    if how == "with":
        params["value"] = r.value("a value, like 0 or 'Unknown'")
        return params
    params["strategy"] = how
    if r.keyword("in"):
        r.expect("order")
        r.expect("of")
        order_by, flags = r.sort_keys()
        params.update({"order_by": order_by, **_descending(flags)})
    return params


def _read_replace(r: _Reader) -> dict[str, Any]:
    mode = r.keyword("text", "cells", "cell", "regex")
    if mode in ("cells", "cell") and not r.peek("'") and not r.peek('"'):
        find = r.number_text("the value to find, like 'N/A' or 0")  # (Read as the cells are)
    else:
        find = r.string("the text to find, in single quotes")
    r.expect("with")
    replace = r.value("the new text in single quotes, or null")
    r.expect("in")
    params: dict[str, Any] = {"columns": r.columns_list(), "find": find, "replace": replace}
    if mode is not None:
        params["match"] = "cell" if mode == "cells" else mode
    if r.keyword("ignoring"):
        r.expect("case")
        params["ignore_case"] = True
    return params


def _read_mutate(r: _Reader) -> dict[str, Any]:
    column = r.name("the new column's name")
    r.expect_punct("=")
    return {"column": column, "sql": r.rest("a SQL expression, like revenue - cost")}


def _read_dedupe(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if r.keyword("on"):
        params["columns"] = r.columns_list()
    if r.keyword("keep"):
        params["keep"] = r.expect("first", "last")
    return params


def _read_aggregate(r: _Reader) -> dict[str, Any]:
    by: list[str] = []
    start = r.pos
    if r.keyword("by"):
        if r.peek("="):  # (An aggregate named "by")
            r.pos = start
        else:
            by = r.columns_list()
            r.expect_punct(":")
    aggs = r.aggregates()
    return {"aggs": aggs, "by": by} if by else {"aggs": aggs}


def _read_pivot(r: _Reader) -> dict[str, Any]:
    index = [] if r.keyword("by") else r.columns_list()
    if index:
        r.expect("by")
    params: dict[str, Any] = {"on": r.column()}
    r.expect_punct(":")
    r._skip()
    m = _PLAIN.match(r.line, r.pos, r.end)
    after = m.end() if m else r.pos
    while after < r.end and r.line[after].isspace():
        after += 1
    if m is not None and r.line.startswith("(", after, r.end):
        agg = m.group().lower()
        if agg not in PIVOT_AGGS:
            raise StepError(
                f"A pivot combines values with {', '.join(PIVOT_AGGS)}, not {m.group()}. "
                f"{r.example()}"
            )
        r.pos = after + 1
        if not r.punct(")"):
            params["values"] = r.column("the column of values, or )")
            r.expect_punct(")")
        params["agg"] = agg
    else:
        params["values"] = r.column("the column of values, or an aggregate like sum(revenue)")
    if index:
        params["index"] = index
    return params


def _read_unpivot(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"columns": r.columns_list()}
    if r.keyword("into"):
        name = r.name("the name for the column of names")
        r.expect_punct(",")
        params["into"] = [name, r.name("the name for the column of values")]
    if r.keyword("keeping"):
        params["index"] = r.columns_list()
    return params


def _read_split(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"column": r.column()}
    r.expect("by")
    params["by"] = r.string("the separator, in single quotes, like ', '")
    r.expect("into")
    params["into"] = r.names("a new column's name")
    if r.keyword("keep"):
        params["keep"] = True
    return params


def _read_combine(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"columns": r.columns_list()}
    r.expect("into")
    params["into"] = r.name("the new column's name")
    if r.keyword("with"):
        params["separator"] = r.string("the separator, in single quotes, like ', '")
    if r.keyword("keep"):
        params["keep"] = True
    return params


def _read_bin(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"column": r.column()}
    if r.expect("at", "every") == "every":
        params["width"] = r.number("a range's size, like 10")
    else:
        params["breaks"] = r.numbers("the ranges' edges, like 18, 65")
    while True:
        if r.keyword("labels"):
            params["labels"] = r.strings("the ranges' labels, in single quotes")
        elif r.keyword("closed"):
            params["closed"] = r.expect("left", "right")
        elif r.keyword("into"):
            params["into"] = r.name("the new column's name")
        else:
            return params


def _read_slice(r: _Reader) -> dict[str, Any]:
    rows = "how many rows"
    if r.keyword("first"):
        return {"length": r.whole(rows)}
    if r.keyword("last"):
        return {"offset": -r.whole(rows, least=1)}
    if r.keyword("from"):
        return {"offset": r.whole("the first row's position (0 for the first)", least=None)}
    length = r.whole('"first", "last", "from", or how many rows')
    r.expect("from")
    return {"offset": r.whole("the first row's position (0 for the first)", least=None),
            "length": length}  # fmt: skip


def _read_sample(r: _Reader) -> dict[str, Any]:
    start = r.pos
    text = r.number_text("how many rows, or a percent like 10%")
    if r.punct("%"):
        params: dict[str, Any] = {"fraction": float(Decimal(text) / 100)}
    elif text.startswith("-"):
        r.pos = start
        raise r.error("how many rows, or a percent like 10%")
    elif any(c in text for c in ".eE"):
        r.pos = start
        percent = format((Decimal(text) * 100).normalize(), "f")
        raise StepError(f"Write a share of the rows as a percent, like: sample {percent}%")
    else:
        params = {"n": int(text)}
    if r.keyword("seed"):
        params["seed"] = r.whole("a whole number")
    return params


def _read_join(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"path": r.path()}
    if r.keyword("as"):
        params["format"] = r.name("a format, like csv")
    r.expect("on")
    params["on"] = r.columns_list()
    how = r.keyword("inner", "left")
    if how is not None:
        params["how"] = how
    return params


def _read_concat(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"path": r.path()}
    if r.keyword("as"):
        params["format"] = r.name("a format, like csv")
    return params


def _read_window_agg(r: _Reader) -> dict[str, Any]:
    r.expect("every")
    every = r.chunk("an interval, like 1h or 1d")
    r.expect("of")
    params: dict[str, Any] = {"time": r.column("the time column"), "every": every}
    by = r.columns_list() if r.keyword("by") else []
    r.expect_punct(":")
    params["aggs"] = r.aggregates()
    if by:
        params["by"] = by
    return params


def _read_sql(r: _Reader) -> dict[str, Any]:
    return {"query": r.rest("a query on df, like select * from df")}


def _read_polars(r: _Reader) -> dict[str, Any]:
    return {"code": r.rest("Polars code on df, like df.head(5)")}


_READERS: dict[str, Callable[[_Reader], dict[str, Any]]] = {
    "filter": _read_filter, "sort": _read_sort, "select": _read_columns,
    "drop": _read_columns, "rename": _read_rename, "move": _read_move, "cast": _read_cast,
    "fill": _read_fill, "replace": _read_replace, "mutate": _read_mutate,
    "dedupe": _read_dedupe, "aggregate": _read_aggregate, "pivot": _read_pivot,
    "unpivot": _read_unpivot, "split": _read_split, "combine": _read_combine,
    "bin": _read_bin, "slice": _read_slice, "sample": _read_sample, "join": _read_join,
    "concat": _read_concat, "window_agg": _read_window_agg, "sql": _read_sql,
    "polars": _read_polars,
}  # fmt: skip


def _schema_parts(schema: Any) -> tuple[list[str] | None, dict[str, str]]:
    """A schema's column names, and their types (as text) if it has them."""
    if schema is None:
        return None, {}
    if hasattr(schema, "items"):
        dtypes = {str(name): str(dtype) for name, dtype in schema.items()}
        return list(dtypes), dtypes
    return [str(name) for name in schema], {}


def _record_types(kind: str, params: dict[str, Any], dtypes: dict[str, str]) -> None:
    """Record the columns' types as the forms do, for exact code: a whole-cell replace's
    `dtypes`, and a fill's `dtype` (when its columns are of one type)."""
    columns = params.get("columns")
    if not dtypes or not isinstance(columns, list) or not all(c in dtypes for c in columns):
        return
    if kind == "replace" and params.get("match") == "cell":
        params["dtypes"] = {c: dtypes[c] for c in columns}
    elif kind == "fill" and "value" in params:
        types = {dtypes[c] for c in columns}
        if len(types) == 1:
            params["dtype"] = types.pop()


def _unknown_verb(word: str) -> str:
    close = difflib.get_close_matches(word.lower(), FORMS, n=1)
    hint = f"Did you mean {close[0]}? " if close else ""
    return f"Unknown step '{word}'. {hint}Steps are: {', '.join(FORMS)}"


def parse_step(line: str, schema: Any = None) -> Step:
    """The step `line` says (see `FORMS`).

    With the sheet's `schema` ({column: dtype}, or the column names), a bare name matches a
    column ignoring case, `a..b` ranges work, and the step records the columns' types as
    the forms do (a fill's `dtype`, a whole-cell replace's `dtypes`).

    Raises:
        StepError: Saying what was expected where, with an example of the verb's form.
    """
    text = line.strip()
    if not text:
        raise StepError(f"Write a step, like {FORMS['filter'][1]}")
    m = _PLAIN.match(text)
    verb = m.group().lower() if m else ""
    if verb not in _READERS:
        raise StepError(_unknown_verb(m.group() if m else text.split()[0]))
    columns, dtypes = _schema_parts(schema)
    reader = _Reader(text, verb, columns, m.end())
    params = _READERS[verb](reader)
    reader.done()
    _record_types(verb, params, dtypes)
    return Step(verb, params)


# -----------------------------------------------------------------------------
# Writing a step as a line
# -----------------------------------------------------------------------------


class _NoLine(Exception):
    """A step's params that no line says."""


def _name(name: Any, keywords: tuple[str, ...] = ()) -> str:
    if not isinstance(name, str) or not name:
        raise _NoLine
    if _PLAIN.fullmatch(name) and name.lower() not in keywords:
        return name
    return '"' + name.replace('"', '""') + '"'


def _names(names: Any, keywords: tuple[str, ...] = ()) -> str:
    if not isinstance(names, list) or not names:
        raise _NoLine
    return ", ".join(_name(n, keywords) for n in names)


def _text(text: Any) -> str:
    if not isinstance(text, str):
        raise _NoLine
    return "'" + text.replace("'", "''") + "'"


def _number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _NoLine
    if isinstance(value, float) and not math.isfinite(value):
        raise _NoLine
    return repr(value)


def _whole(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _NoLine
    return value


def _value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _number(value)
    if isinstance(value, (date, datetime, time)):
        return _text(value.isoformat())
    return _text(value)


def _code(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise _NoLine
    return text.strip()


def _word(value: Any, words: tuple[str, ...]) -> str:
    if value not in words:
        raise _NoLine
    return value


def _sort_keys(columns: Any, descending: Any) -> str:
    if not isinstance(columns, list) or not columns:
        raise _NoLine
    flags = descending if isinstance(descending, list) else [bool(descending)] * len(columns)
    if len(flags) != len(columns):
        raise _NoLine
    return ", ".join(("-" if d else "") + _name(c) for c, d in zip(columns, flags, strict=True))


def _aggs(aggs: Any) -> str:
    if not isinstance(aggs, dict) or not aggs:
        raise _NoLine
    return ", ".join(f"{_name(name)} = {_code(sql)}" for name, sql in aggs.items())


def _path(path: Any) -> str:
    if not isinstance(path, str) or not path:
        raise _NoLine
    return _text(path) if _ODD_PATH.search(path) else path


def _percent(fraction: Any) -> str:
    _number(fraction)
    return format((Decimal(repr(float(fraction))) * 100).normalize(), "f")


def _write_filter(p: dict[str, Any]) -> str:
    if "expr" in p:
        raise _NoLine
    return f"filter {_code(p['sql'])}"


def _write_sort(p: dict[str, Any]) -> str:
    line = f"sort {_sort_keys(p['columns'], p.get('descending', False))}"
    return line + (" nulls last" if p.get("nulls_last") else "")


def _write_select(p: dict[str, Any]) -> str:
    return f"select {_names(p['columns'])}"


def _write_drop(p: dict[str, Any]) -> str:
    return f"drop {_names(p['columns'])}"


def _write_rename(p: dict[str, Any]) -> str:
    mapping = p["mapping"]
    if not isinstance(mapping, dict) or not mapping:
        raise _NoLine
    return "rename " + ", ".join(f"{_name(a)} -> {_name(b)}" for a, b in mapping.items())


def _write_move(p: dict[str, Any]) -> str:
    if p.get("to") is not None:
        where = f"to {_word(p['to'], ('first', 'last'))}"
    elif p.get("before") is not None:
        where = f"before {_name(p['before'])}"
    elif p.get("after") is not None:
        where = f"after {_name(p['after'])}"
    else:
        raise _NoLine
    return f"move {_names(p['columns'])} {where}"


def _write_cast(p: dict[str, Any]) -> str:
    columns = p["columns"]
    if not isinstance(columns, dict) or not columns:
        raise _NoLine
    groups: list[tuple[list[str], str]] = []  # (Neighbors cast to one type go together)
    for column, dtype in columns.items():
        if not isinstance(dtype, str):
            raise _NoLine
        if groups and groups[-1][1] == dtype:
            groups[-1][0].append(column)
        else:
            groups.append(([column], dtype))
    line = "cast " + ", ".join(f"{_names(names)}: {dtype}" for names, dtype in groups)
    if p.get("numbers"):
        line += " numbers in text"
    return line + ("" if p.get("strict", True) else " or null")


def _write_fill(p: dict[str, Any]) -> str:
    columns = _names(p["columns"])
    strategy = p.get("strategy", "value")
    if strategy == "value":
        return f"fill {columns} with {_value(p['value'])}"
    line = f"fill {columns} {_word(strategy, ('down', 'up'))}"
    if p.get("order_by"):
        line += f" in order of {_sort_keys(p['order_by'], p.get('descending', False))}"
    return line


def _write_replace(p: dict[str, Any]) -> str:
    mode = {"text": "", "cell": "cells ", "regex": "regex "}[p.get("match", "text")]
    line = f"replace {mode}{_text(p['find'])} with {_value(p['replace'])} in "
    line += _names(p["columns"])
    return line + (" ignoring case" if p.get("ignore_case") else "")


def _write_mutate(p: dict[str, Any]) -> str:
    if "expr" in p:
        raise _NoLine
    return f"mutate {_name(p['column'])} = {_code(p['sql'])}"


def _write_dedupe(p: dict[str, Any]) -> str:
    line = "dedupe"
    if p.get("columns"):
        line += f" on {_names(p['columns'])}"
    if p.get("keep", "first") != "first":
        line += f" keep {_word(p['keep'], ('last',))}"
    return line


def _write_aggregate(p: dict[str, Any]) -> str:
    by = f"by {_names(p['by'])}: " if p.get("by") else ""
    return f"aggregate {by}{_aggs(p['aggs'])}"


def _write_pivot(p: dict[str, Any]) -> str:
    rows = f"{_names(p['index'], ('by',))} " if p.get("index") else ""
    values, agg = p.get("values"), p.get("agg", "first")
    if agg == "first" and values is not None:
        what = _name(values)
    else:
        what = f"{_word(agg, PIVOT_AGGS)}({'' if values is None else _name(values)})"
    return f"pivot {rows}by {_name(p['on'])}: {what}"


def _write_unpivot(p: dict[str, Any]) -> str:
    line = f"unpivot {_names(p['columns'])}"
    into = p.get("into")
    if into is not None:
        if not isinstance(into, list) or len(into) != 2:
            raise _NoLine
        line += f" into {_name(into[0])}, {_name(into[1])}"
    if p.get("index"):
        line += f" keeping {_names(p['index'])}"
    return line


def _write_split(p: dict[str, Any]) -> str:
    line = f"split {_name(p['column'])} by {_text(p['by'])} into {_names(p['into'])}"
    return line + (" keep" if p.get("keep") else "")


def _write_combine(p: dict[str, Any]) -> str:
    line = f"combine {_names(p['columns'])} into {_name(p['into'])}"
    if "separator" in p:
        line += f" with {_text(p['separator'])}"
    return line + (" keep" if p.get("keep") else "")


def _write_bin(p: dict[str, Any]) -> str:
    line = f"bin {_name(p['column'])}"
    if p.get("width") is not None:
        if p.get("breaks") is not None:
            raise _NoLine
        line += f" every {_number(p['width'])}"
    else:
        breaks = p["breaks"]
        if not isinstance(breaks, list) or not breaks:
            raise _NoLine
        line += " at " + ", ".join(_number(b) for b in breaks)
    if p.get("labels") is not None:
        if not isinstance(p["labels"], list) or not p["labels"]:
            raise _NoLine
        line += " labels " + ", ".join(_text(label) for label in p["labels"])
    if "closed" in p:
        line += f" closed {_word(p['closed'], ('left', 'right'))}"
    if p.get("into") is not None:
        line += f" into {_name(p['into'])}"
    return line


def _write_slice(p: dict[str, Any]) -> str:
    offset, length = _whole(p.get("offset", 0)), p.get("length")
    if length is None:
        return f"slice last {-offset}" if offset < 0 else f"slice from {offset}"
    if _whole(length) < 0:
        raise _NoLine
    return f"slice first {length}" if offset == 0 else f"slice {length} from {offset}"


def _write_sample(p: dict[str, Any]) -> str:
    if p.get("n") is not None:
        if p.get("fraction") is not None or _whole(p["n"]) < 0:
            raise _NoLine
        line = f"sample {p['n']}"
    else:
        line = f"sample {_percent(p['fraction'])}%"
    if p.get("seed") is not None:
        line += f" seed {_whole(p['seed'])}"
    return line


def _write_join(p: dict[str, Any]) -> str:
    line = f"join {_path(p['path'])}"
    if p.get("format"):
        line += f" as {_name(p['format'])}"
    line += f" on {_names(p['on'])}"
    return line + (f" {_word(p['how'], ('inner',))}" if "how" in p else "")


def _write_concat(p: dict[str, Any]) -> str:
    line = f"concat {_path(p['path'])}"
    return line + (f" as {_name(p['format'])}" if p.get("format") else "")


def _write_window_agg(p: dict[str, Any]) -> str:
    every = p["every"]
    if not isinstance(every, str) or not every or any(c.isspace() for c in every):
        raise _NoLine
    by = f" by {_names(p['by'])}" if p.get("by") else ""
    return f"window_agg every {every} of {_name(p['time'])}{by}: {_aggs(p['aggs'])}"


def _write_sql(p: dict[str, Any]) -> str:
    return f"sql {_code(p['query'])}"


def _write_polars(p: dict[str, Any]) -> str:
    return f"polars {_code(p['code'])}"


_WRITERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "filter": _write_filter, "sort": _write_sort, "select": _write_select,
    "drop": _write_drop, "rename": _write_rename, "move": _write_move, "cast": _write_cast,
    "fill": _write_fill, "replace": _write_replace, "mutate": _write_mutate,
    "dedupe": _write_dedupe, "aggregate": _write_aggregate, "pivot": _write_pivot,
    "unpivot": _write_unpivot, "split": _write_split, "combine": _write_combine,
    "bin": _write_bin, "slice": _write_slice, "sample": _write_sample, "join": _write_join,
    "concat": _write_concat, "window_agg": _write_window_agg, "sql": _write_sql,
    "polars": _write_polars,
}  # fmt: skip


def _canonical(kind: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """`params` as a line says them, for comparing steps: one name as a list of it, a list
    of flags all the same as that flag, and without the defaults (and the `EXTRAS`)."""
    defaults, lists = _DEFAULTS.get(kind, {}), _LISTS.get(kind, ())
    out: dict[str, Any] = {}
    for key, value in params.items():
        if key in EXTRAS.get(kind, ()):
            continue
        if key in lists:
            value = [value] if isinstance(value, str) else value or None
        if key == "descending" and isinstance(value, list) and len(set(map(bool, value))) < 2:
            value = bool(value and value[0])
        if key in defaults and value == defaults[key] and type(value) is type(defaults[key]):
            continue
        out[key] = value
    return out


def step_line(step: Step) -> str | None:
    """The line that says `step` (see `FORMS`), or None if no line does."""
    writer = _WRITERS.get(step.kind)
    if writer is None:
        return None
    try:
        line = writer(_canonical(step.kind, step.params))
    except (_NoLine, KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None
    return None if "\n" in line or "\r" in line else line


def exact_line(step: Step) -> tuple[str, dict[str, Any]] | None:
    """The step's line and the params it doesn't say (its `EXTRAS`), if the line reads
    back as this very step without the sheet's columns (else None)."""
    line = step_line(step)
    if line is None:
        return None
    try:
        parsed = parse_step(line)
    except StepError:
        return None
    if parsed.kind != step.kind or _canonical(step.kind, parsed.params) != _canonical(
        step.kind, step.params
    ):
        return None
    extras = {k: v for k, v in step.params.items() if k in EXTRAS.get(step.kind, ())}
    return line, extras


# -----------------------------------------------------------------------------
# Completing a line as it's typed
# -----------------------------------------------------------------------------


@dataclass
class Completion:
    """What fits a line as it's typed.

    Attributes:
        text: The line with its last word finished (the first choice), or None.
        choices: The words that fit where the line ends (verbs, columns, or words of the
            verb's form), as they'd be written.
        form: The verb's form, once there's a verb.
        start: Where the word the choices finish starts in the line (a choice replaces
            the line from there).
    """

    text: str | None = None
    choices: list[str] = field(default_factory=list)
    form: str | None = None
    start: int = 0


def complete(text: str, columns: Sequence[str] = ()) -> Completion:
    """What fits `text` (the last of its steps) where it ends, given the sheet's
    `columns`."""
    start = 0
    for i, ch in _top_level(text):
        if ch == "|" and _is_bar(text, i):
            start = i + 1
    segment = text[start:]
    body = segment.lstrip()
    verb_match = _PLAIN.match(body)
    if not body or (verb_match is not None and verb_match.end() == len(body)):
        typed = body.lower()
        verbs = [v for v in FORMS if v.startswith(typed)]
        completed = next((v for v in verbs if v.startswith(body) and v != body), None)
        form = FORMS[typed][0] if typed in FORMS else None
        if form is None and len(verbs) == 1:
            form = FORMS[verbs[0]][0]
        return Completion(
            text + completed[len(body) :] if body and completed else None,
            verbs,
            form,
            len(text) - len(body),
        )
    verb = verb_match.group().lower() if verb_match else ""
    if verb not in FORMS:
        return Completion()
    form = FORMS[verb][0]
    quote = None
    for ch in segment:  # (Is the line in the middle of quotes?)
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
    if quote == "'":
        return Completion(form=form)
    if quote == '"':
        opened = start + segment.rindex('"')
        partial = text[opened + 1 :]
        names = ['"' + c.replace('"', '""') + '"' for c in columns if c.startswith(partial)]
        return Completion(text[:opened] + names[0] if names else None, names, form, opened)
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", segment)
    if m is None or m.start() < len(segment) - len(body) + verb_match.end():
        return Completion(form=form)
    if m.start() and (segment[m.start() - 1].isalnum() or segment[m.start() - 1] in "._"):
        return Completion(form=form)  # (The end of a number, say)
    partial = m.group()
    words = [*columns, *(w for w in KEYWORDS.get(verb, ()) if w not in columns)]
    matches = [w for w in words if w.lower().startswith(partial.lower()) and w != partial]
    first = next((w for w in matches if w.startswith(partial)), matches[0] if matches else None)
    at = len(text) - len(partial)
    completed = text[:at] + _quoted_name(first) if first else None
    return Completion(completed, [_quoted_name(w) for w in matches], form, at)


def _quoted_name(name: str) -> str:
    return name if _PLAIN.fullmatch(name) else '"' + name.replace('"', '""') + '"'


__all__ = [
    "EXTRAS",
    "FORMS",
    "KEYWORDS",
    "TYPES",
    "Completion",
    "complete",
    "exact_line",
    "parse_step",
    "split_steps",
    "step_line",
]
