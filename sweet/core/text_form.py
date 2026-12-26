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

Table steps have lines too (`TABLE_FORMS`): they say how the data is shown as a table
(`title 'Sales' subtitle 'Q1'`, `format revenue currency USD`), and `parse_step` reads them
as `TableStep`s (see `sweet.core.table_steps`).

`split_steps` splits text into steps: they're separated by `|` (outside quotes and
brackets, and not `||`, SQL's concatenation) or by new lines, and an indented line
continues the one above.
"""

from __future__ import annotations

import difflib
import functools
import math
import re
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from .steps import PIVOT_AGGS, Step, StepError, columns_not_found, parse_dtype
from .table_steps import (
    DATE_STYLES,
    DURATION_STYLES,
    DURATION_UNITS,
    FONT_STACKS,
    FORMAT_FLAGS,
    FORMAT_OPTIONS,
    FORMAT_SPECS,
    FORMATS,
    PIXELS,
    STYLE_PARTS,
    STYLIZE_COLORS,
    SUMMARY_AGGS,
    SUMMARY_FORMATS,
    TF_STYLES,
    TIME_STYLES,
    WIDTH,
    HighlightStep,
    InteractiveStep,
    OptionsStep,
    RotateStep,
    StyleStep,
    TableStep,
    ThemeStep,
)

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
        "cast cols: Type [as 'format'], ... [numbers in text] [or null]",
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
    "count": ("count cols", "count region, month"),
    "pivot": ("pivot [row cols] by col: agg(col)", "pivot region by month: sum(revenue)"),
    "tabulate": (
        "tabulate col ['label'], ... [by col] [total] [decimals n]",
        "tabulate AGE 'Age (years)', SEX 'Sex' by TRT01P total",
    ),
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

#: Each table step's form, and an example of it (see `sweet.core.table_steps`)
TABLE_FORMS: dict[str, tuple[str, str]] = {
    "title": ("title 'text' [subtitle 'text']", "title 'Sales by region' subtitle 'First quarter'"),
    "label": ("label col 'text', ...", "label revenue 'Revenue (USD)', units 'Units'"),
    "rotate": ("rotate [cols] [up|down|upright] [align left|center|right]", "rotate units, growth"),
    "format": (
        "format cols number|integer|currency [CODE]|percent|scientific|engineering"
        "|si ['unit']|bytes|roman|fraction [low|med|high] [decimals n] [compact] [sign] "
        "[accounting] [scale n] [unscaled] [binary] [lower] [pattern '{x}'] "
        "| duration [units] [style] | date|time|datetime|boolean [style] "
        "| markdown|units|flag | url|email [label 'text'] [button] | nanoplot [line|bar]",
        "format revenue currency USD",
    ),
    "substitute": (
        "substitute [cols] zero|small [n]|large [n]|values value, ... [as 'text']",
        "substitute growth small 0.001",
    ),
    "missing": ("missing [cols] [as 'text']", "missing as '—'"),
    "color": (
        "color cols [palette 'name'|'color', ...] [domain low, high] [midpoint n] [reverse] "
        "[na 'color']",
        "color growth palette 'red', 'white', 'green' domain -1, 1",
    ),
    "style": (
        "style [cols] bold|italic|underline|strike|color 'color'|fill 'color'|size npx"
        "|font 'name'|transform uppercase|lowercase|capitalize|align left|center|right|justify"
        "|border [all|top|bottom|left|right ...] ['color'] [npx], ... "
        "[on body|title|subtitle|header|labels|spanners 'label', ...|stubhead|stub|groups"
        "|summary|total|footer|source|footnotes] [where <condition>]",
        "style revenue bold, fill 'lightyellow' where revenue > 1000",
    ),
    "highlight": (
        "highlight [cols] <style> when < n|<= n|> n|>= n|!= value|= value, ...|between a and b"
        "|missing|matches 'regex' [row|column] [stub] [where <condition>]",
        "highlight growth fill 'mistyrose' when < 0",
    ),
    "spanner": ("spanner 'label' over cols", "spanner 'Money' over revenue, cost"),
    "spanners": ("spanners [cols] [by 'delim'] [limit n] [first] [reverse]", "spanners by '_'"),
    "merge": (
        "merge cols [as range|uncertainty|n_pct|'pattern']",
        "merge first, last as '{1}, {0}'",
    ),
    "stub": ("stub col", "stub region"),
    "stubhead": ("stubhead 'label'", "stubhead 'Region'"),
    "indent": (
        "indent [0-5] 'row', ... | indent [0-5] where <condition>",
        "indent 'East', 'West'",
    ),
    "group": ("group [by] col [order 'group', ...] [as column]", "group by quarter"),
    "summary": (
        "summary ['label'] sum|mean|median|min|max|count|sd, ... [of cols] [per group] [top] "
        "[as <format>]",
        "summary sum, mean of revenue as currency USD",
    ),
    "place": ("place cols [to] first|last | place cols after col", "place units after revenue"),
    "hide": ("hide cols", "hide internal_id"),
    "align": ("align [cols] left|center|right|decimal", "align region left"),
    "width": ("width col npx|n%, ...", "width region 120px, notes 30%"),
    "footnote": (
        "footnote 'text' [on title|subtitle|cols [where <condition>]]",
        "footnote 'Before tax' on revenue",
    ),
    "source": ("source 'text'", "source 'Source: the sales team'"),
    "stylize": ("stylize 1-6 [blue|cyan|pink|green|red|gray]", "stylize 3 gray"),
    "theme": (
        "theme background|foreground|border [strong]|stripe|accent 'color', font 'name', "
        "size npx, dark background|foreground|border [strong]|stripe 'color', ..., "
        "mode auto|light|dark | theme brand ['file'] [dark 'file'] [, mode auto|light|dark]",
        "theme border '#9aa5b1', font 'Georgia', dark background '#101418', mode auto",
    ),
    "stripe": ("stripe ['color']", "stripe"),
    "options": (
        "options font [google] 'name', stack name, size npx, width npx|n%, "
        "background 'color', header left|center|right, padding n, hpadding n, caps, "
        "outline ['color'] [npx], marks numbers|letters|standard|extended",
        "options font google 'Inter', size 14px, caps",
    ),
    "interactive": (
        "interactive [search] [filters] [resize] [highlight] [compact] [page n|all]",
        "interactive search, page 25",
    ),
    "locale": ("locale code", "locale de-CH"),
    "gt": ("gt <GT methods on gt>", "gt gt.tab_options(table_font_size='12px')"),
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
    "cast": ("as", "numbers", "in", "text", "or", "null", *TYPES),
    "fill": ("with", "down", "up", "in", "order", "of", "null", "true", "false"),
    "replace": ("cells", "regex", "with", "null", "in", "ignoring", "case"),
    "dedupe": ("on", "keep", "first", "last"),
    "aggregate": ("by",),
    "pivot": ("by", *PIVOT_AGGS),
    "tabulate": ("by", "total", "decimals"),
    "unpivot": ("into", "keeping"),
    "split": ("by", "into", "keep"),
    "combine": ("into", "with", "keep"),
    "bin": ("at", "every", "labels", "closed", "left", "right", "into"),
    "slice": ("first", "last", "from"),
    "sample": ("seed",),
    "join": ("as", "on", "inner", "left"),
    "concat": ("as",),
    "window_agg": ("every", "of", "by"),
    # (Table steps)
    "title": ("subtitle",),
    "format": (
        *FORMATS, "decimals", "compact", "sign", "accounting", "scale", "pattern", "unscaled",
        "binary", "lower", "label", "button", "low", "med", "high", "line", "bar",
        *DURATION_UNITS,
    ),
    "substitute": ("zero", "small", "large", "values", "as"),
    "missing": ("as",),
    "color": ("palette", "domain", "midpoint", "reverse", "na"),
    "style": (
        "bold", "italic", "underline", "strike", "color", "fill", "size", "font", "transform",
        "align", "border", "on", "where",
    ),
    "highlight": (
        "bold", "italic", "underline", "strike", "color", "fill", "size", "font", "transform",
        "align", "border", "when", "between", "and", "missing", "matches", "null", "true",
        "false", "row", "column", "stub", "where",
    ),
    "spanner": ("over",),
    "spanners": ("by", "limit", "first", "reverse"),
    "rotate": ("up", "down", "upright", "align", "left", "center", "right"),
    "merge": ("as", "range", "uncertainty", "n_pct"),
    "indent": ("where",),
    "group": ("by", "order", "as", "column"),
    "summary": (*SUMMARY_AGGS, "of", "per", "group", "top", "as", *SUMMARY_FORMATS),
    "place": ("to", "first", "last", "after"),
    "align": ("left", "center", "right", "decimal"),
    "footnote": ("on", "title", "subtitle", "where"),
    "stylize": STYLIZE_COLORS,
    "theme": (
        "background", "foreground", "border", "strong", "stripe", "accent", "font", "size",
        "dark", "mode", "auto", "light", "brand",
    ),
    "options": (
        "font", "google", "stack", "size", "width", "background", "header", "padding",
        "hpadding", "caps", "outline", "marks",
    ),
    "interactive": ("search", "filters", "resize", "highlight", "compact", "page", "all"),
}

#: Params a step's line doesn't say: the types the forms record for exact code (a fill's,
#: a replace's, a tabulate's), and options with no words (where a new column goes, a SQL
#: step's table). The pipeline file keeps them beside the line.
EXTRAS: dict[str, tuple[str, ...]] = {
    "fill": ("dtype",),
    "replace": ("dtypes",),
    "tabulate": ("dtypes",),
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
    "tabulate": {"labels": None, "by": None, "total": False, "decimals": 1},
    "unpivot": {"into": ["variable", "value"], "index": None},
    "split": {"keep": False},
    "combine": {"separator": " ", "keep": False},
    "bin": {"closed": "right", "labels": None, "into": None, "breaks": None, "width": None},
    "slice": {"offset": 0, "length": None},
    "sample": {"seed": 0, "n": None, "fraction": None},
    "join": {"how": "left", "format": None},
    "concat": {"format": None},
    "window_agg": {"by": None},
    "format": dict(FORMAT_FLAGS),
    "style": {"bold": False, "italic": False, "underline": False, "strike": False, "on": "body"},
    "highlight": {
        "bold": False, "italic": False, "underline": False, "strike": False, "target": "cell",
        "stub": False,
    },  # fmt: skip
    "spanners": {"split": "last", "reverse": False},
    "rotate": {"direction": "up"},
    "theme": {"brand": False},
    "interactive": {
        "search": False, "filters": False, "resize": False, "highlight": False,
        "compact": False, "paginate": True,
    },  # fmt: skip
    "summary": {**FORMAT_FLAGS, "per_group": False, "side": "bottom"},
    "group": {"as_column": False},
    "color": {"reverse": False},
    "options": {"google": False, "caps": False, "outline": False},
}

#: Params that name columns (or new columns), where one name is the same as a list of it
_LISTS: dict[str, tuple[str, ...]] = {
    "sort": ("columns",), "select": ("columns",), "drop": ("columns",), "move": ("columns",),
    "fill": ("columns", "order_by"), "replace": ("columns",), "dedupe": ("columns",),
    "aggregate": ("by",), "window_agg": ("by",), "pivot": ("index",), "tabulate": ("columns",),
    "count": ("columns",),
    "unpivot": ("columns", "index"), "combine": ("columns",), "split": ("into",),
    "join": ("on",),
    # (Table steps)
    "spanner": ("columns",), "place": ("columns",), "hide": ("columns",),
    "align": ("columns",), "format": ("columns",), "missing": ("columns",),
    "color": ("columns",), "style": ("columns",), "footnote": ("columns",),
    "substitute": ("columns",), "merge": ("columns",), "summary": ("columns",),
    "highlight": ("columns",), "spanners": ("columns",), "rotate": ("columns",),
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
        form = FORMS.get(self.verb) or TABLE_FORMS.get(self.verb)
        form = form or plugin_forms().get(self.verb)
        return f"Write it like: {form[1]}" if form else ""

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

    def peek_word(self) -> str | None:
        """The next bare word (in lower case), without reading it."""
        self._skip()
        m = _PLAIN.match(self.line, self.pos, self.end)
        return m.group().lower() if m is not None else None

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
    formats: dict[str, str] = {}
    while True:
        columns = r.columns_list()
        r.expect_punct(":")
        dtype = r.dtype()
        mapping.update(dict.fromkeys(columns, dtype))
        if r.keyword("as"):  # (A date's or a time's format, as '%m/%d/%Y')
            formats.update(dict.fromkeys(columns, r.string("a format, like '%m/%d/%Y'")))
        if not r.punct(","):
            break
    params: dict[str, Any] = {"columns": mapping}
    if formats:
        params["formats"] = formats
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


def _read_tabulate(r: _Reader) -> dict[str, Any]:
    columns: list[str] = []
    labels: dict[str, str] = {}
    while True:
        names = r.column_range()
        if r.peek("'"):
            if len(names) > 1:
                raise StepError(f"A label goes after one column, not a range. {r.example()}")
            labels[names[0]] = r.string("the column's label")
        columns += names
        if not r.punct(","):
            break
    params: dict[str, Any] = {"columns": columns, **({"labels": labels} if labels else {})}
    while True:
        if r.keyword("by"):
            params["by"] = r.column("the column of groups")
        elif r.keyword("total"):
            params["total"] = True
        elif r.keyword("decimals"):
            params["decimals"] = r.whole("how many decimals, like 1")
        else:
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


# -- each table step's parts -------------------------------------------------------

#: A locale's code (`de`, `de-CH`, `zh_Hant_TW`)
_LOCALE = re.compile(r"[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]+)*")
#: A style's name: a date's (`iso`, `yMMMd`, `year.mn.day`), a time's (`iso-short`), a
#: duration's (`colon-sep`), a true/false one's (`yes-no`), a font stack's (`old-style`)
_STYLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")
#: The words that start a style's parts
_STYLE_WORDS = (
    "bold", "italic", "underline", "strike", "color", "fill", "size", "font", "transform",
    "align", "border",
)  # fmt: skip
#: The words of a theme's colors (`border strong` is its border_strong)
_THEME_COLORS = ("background", "foreground", "border", "stripe", "accent")
#: The words of a format's options (after its kind and its style), in the order a line
#: writes them, and the option each one is
_FORMAT_WORDS = {
    "decimals": "decimals", "compact": "compact", "unscaled": "scaled", "binary": "binary",
    "lower": "lower", "sign": "sign", "accounting": "accounting", "scale": "scale",
    "pattern": "pattern", "label": "label", "button": "button",
}  # fmt: skip
#: The formats with a style, what it's called, and its styles
_STYLES = {
    "date": ("date style", DATE_STYLES), "datetime": ("date style", DATE_STYLES),
    "time": ("time style", TIME_STYLES), "duration": ("duration style", DURATION_STYLES),
    "boolean": ("true/false style", TF_STYLES),
}  # fmt: skip


def _read_named(r: _Reader, what: str, names: tuple[str, ...]) -> str:
    """One of `names` (a date style, say), or an error with the closest one."""
    r.at_end()
    start = r.pos
    m = _STYLE_NAME.match(r.line, r.pos, r.end)
    name = m.group() if m else ""
    if m is None or name not in names:
        close = difflib.get_close_matches(name, names, n=1)
        hint = f" (did you mean {close[0]}?)" if close else ""
        raise StepError(
            f"Unknown {what} '{name or r.line[start:r.end].strip()}'{hint}. "
            f"{what[0].upper()}{what[1:]}s are: {', '.join(names)}"
        )
    r.pos = m.end()
    return name


def _read_pixels(r: _Reader, what: str) -> str:
    """A size in pixels (`14px`)."""
    start = r.pos
    number = r.number_text(what)
    if r.keyword("px") is None or number.startswith("-"):
        r.pos = start
        raise r.error(what)
    return number + "px"


def _pixels_next(r: _Reader) -> bool:
    return not r.at_end() and _NUMBER.match(r.line, r.pos, r.end) is not None


def _read_format_rest(r: _Reader, kind: str, params: dict[str, Any]) -> None:
    """A format's options, after its kind (in `format`, or a summary's `as`), into `params`:
    its currency, unit, units, style, accuracy, or plot first, then the options' words."""

    def styled() -> bool:  # (Is something other than an option's word next?)
        return not r.at_end() and r.peek_word() not in _FORMAT_WORDS

    if kind == "currency" and styled() and r.peek_word() is not None:
        params["currency"] = r.name("a currency's code, like USD")
    elif kind == "si" and r.peek("'"):
        params["unit"] = r.string("a unit, in single quotes, like 'g'")
    elif kind == "duration":
        units = r.keyword(*DURATION_UNITS)
        if units is not None:
            params["input"] = units
        if styled():
            params["style"] = _read_named(r, *_STYLES[kind])
    elif kind == "datetime" and styled():
        m = _STYLE_NAME.match(r.line, r.pos, r.end)
        if m is not None and m.group() not in DATE_STYLES and m.group() in TIME_STYLES:
            params["time_style"] = m.group()  # (Just the time's style)
            r.pos = m.end()
        else:
            params["style"] = _read_named(r, *_STYLES[kind])
            if styled():
                params["time_style"] = _read_named(r, "time style", TIME_STYLES)
    elif kind in _STYLES and styled():
        params["style"] = _read_named(r, *_STYLES[kind])
    elif kind == "fraction":
        accuracy = r.keyword("low", "med", "high")
        if accuracy is not None:
            params["accuracy"] = accuracy
    elif kind == "nanoplot":
        plot = r.keyword("line", "bar")
        if plot is not None:
            params["plot"] = plot
    options = FORMAT_SPECS[kind].options
    words = tuple(word for word, option in _FORMAT_WORDS.items() if option in options)
    seen: set[str] = set()
    while words and not r.at_end():
        start = r.pos
        word = r.expect(*words)
        if word in seen:
            r.pos = start
            raise StepError(f"'{word}' is given twice. {r.example()}")
        seen.add(word)
        option = _FORMAT_WORDS[word]
        if option == "decimals":
            params[option] = r.whole("a number of decimal places, like 2")
        elif option == "scale":
            params[option] = r.number("a number to multiply the values by, like 100")
        elif option == "pattern":
            params[option] = r.string("a pattern with {x} for the value, like '{x} kg'")
        elif option == "label":
            params[option] = r.string("the text to show, in single quotes")
        else:
            params[option] = option != "scaled"  # (unscaled)


def _read_stub(r: _Reader) -> dict[str, Any]:
    return {"column": r.column("the column of row labels")}


def _read_group(r: _Reader) -> dict[str, Any]:
    start = r.pos
    if r.keyword("by") and r.at_end():
        r.pos = start  # (A column called by)
    params: dict[str, Any] = {"column": r.column("the column to group the rows by")}
    if r.keyword("order"):
        params["order"] = r.strings("the groups' names, in order, in single quotes")
    if r.keyword("as"):
        r.expect("column")
        params["as_column"] = True
    return params


def _read_locale(r: _Reader) -> dict[str, Any]:
    start = r.pos
    code = r.chunk("a locale, like de-CH or fr")
    if not _LOCALE.fullmatch(code):
        r.pos = start
        raise r.error("a locale, like de-CH or fr")
    return {"locale": code}


def _read_title(r: _Reader) -> dict[str, Any]:
    params = {"title": r.string("the title, in single quotes")}
    if r.keyword("subtitle"):
        params["subtitle"] = r.string("the subtitle, in single quotes")
    return params


def _read_spanner(r: _Reader) -> dict[str, Any]:
    label = r.string("the spanner's label, in single quotes")
    r.expect("over")
    return {"label": label, "columns": r.columns_list()}


def _read_spanners(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if not r.at_end() and r.peek_word() not in KEYWORDS["spanners"]:
        params["columns"] = r.columns_list()
    if r.keyword("by"):
        params["delim"] = r.string("a delimiter, in single quotes, like '_'")
    if r.keyword("limit"):
        params["limit"] = r.whole("a number of splits, like 1", least=1)
    if r.keyword("first"):
        params["split"] = "first"
    if r.keyword("reverse"):
        params["reverse"] = True
    return params


def _read_label(r: _Reader) -> dict[str, Any]:
    labels: dict[str, str] = {}
    while True:
        column = r.column()
        labels[column] = r.string(f"{column}'s label, in single quotes")
        if not r.punct(","):
            return {"labels": labels}


def _read_place(r: _Reader) -> dict[str, Any]:
    columns = r.columns_list()
    r.keyword("to")
    where = r.expect("first", "last", "after")
    if where == "after":
        return {"columns": columns, "after": r.column()}
    return {"columns": columns, "to": where}


def _read_hide(r: _Reader) -> dict[str, Any]:
    return {"columns": r.columns_list()}


def _read_align(r: _Reader) -> dict[str, Any]:
    start = r.pos
    words = ("left", "center", "right", "decimal")
    word = r.keyword(*words)
    if word is not None and r.at_end():
        return {"align": word}
    r.pos = start
    columns = r.columns_list()
    return {"columns": columns, "align": r.expect(*words)}


def _read_width(r: _Reader) -> dict[str, Any]:
    widths: dict[str, str] = {}
    while True:
        column = r.column()
        start = r.pos
        number = r.number_text("a width, like 120px or 30%")
        unit = "%" if r.punct("%") else r.keyword("px")
        if unit is None or float(number) <= 0:
            r.pos = start
            raise r.error("a width, like 120px or 30%")
        widths[column] = number + unit
        if not r.punct(","):
            return {"widths": widths}


def _read_rotate(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if not r.at_end() and r.peek_word() not in (*RotateStep.DIRECTIONS, "align"):
        params["columns"] = r.columns_list()
    direction = r.keyword(*RotateStep.DIRECTIONS)
    if direction is not None:
        params["direction"] = direction
    if r.keyword("align"):
        params["align"] = r.expect(*RotateStep.ALIGNS)
    return params


def _read_format(r: _Reader) -> dict[str, Any]:
    columns = r.columns_list()
    kind = r.expect(*FORMATS)
    params: dict[str, Any] = {"columns": columns, "as": kind}
    _read_format_rest(r, kind, params)
    return params


def _read_substitute(r: _Reader) -> dict[str, Any]:
    words = ("zero", "small", "large", "values")
    params: dict[str, Any] = {}
    if r.peek_word() not in words:
        params["columns"] = r.columns_list()
    what = params["what"] = r.expect(*words)
    if what in ("small", "large") and not r.at_end() and r.peek_word() != "as":
        params["threshold"] = r.number("a threshold, like 0.01")
    if what == "values":
        values: list[Any] = []
        prompt = "a value: text in single quotes, or a number"
        while True:
            values.append(r.string(prompt) if r.peek("'") else r.number(prompt))
            if not r.punct(","):
                break
        params["values"] = values
    if r.keyword("as"):
        params["text"] = r.string("the text to show, in single quotes")
    return params


def _read_missing(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if not r.at_end() and r.peek_word() != "as":
        params["columns"] = r.columns_list()
    if r.keyword("as"):
        params["text"] = r.string("the text to show, in single quotes")
    return params


def _read_color(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"columns": r.columns_list()}
    while not r.at_end():
        word = r.expect("palette", "domain", "midpoint", "reverse", "na")
        if word == "palette":
            palette = r.strings("a palette's name, or colors, in single quotes")
            params["palette"] = palette[0] if len(palette) == 1 else palette
        elif word == "domain":
            start = r.pos
            domain = r.numbers("the lowest and highest values, like 0, 100")
            if len(domain) != 2 or domain[0] >= domain[1]:
                r.pos = start
                raise r.error("the lowest and highest values, like 0, 100")
            params["domain"] = domain
        elif word == "midpoint":
            params["midpoint"] = r.number("the value in the palette's middle, like 0")
        elif word == "reverse":
            params["reverse"] = True
        else:
            params["na"] = r.string("a color for missing values, like 'gray'")
    return params


def _read_style_parts(r: _Reader, params: dict[str, Any], stops: tuple[str, ...]) -> None:
    """A style's parts (bold, fill 'color', ...), separated by commas, into `params`, up to
    the end of the line or one of the words in `stops`."""
    while True:
        word = r.expect(*_STYLE_WORDS)
        if word in ("bold", "italic", "underline", "strike"):
            params[word] = True
        elif word in ("color", "fill"):
            params[word] = r.string("a color, like 'red' or '#ffd700'")
        elif word == "size":
            params["size"] = _read_pixels(r, "a size in pixels, like 14px")
        elif word == "font":
            params["font"] = r.string("a font's name, in single quotes")
        elif word == "transform":
            params["transform"] = r.expect(*StyleStep.TRANSFORMS)
        elif word == "align":
            params["align"] = r.expect(*StyleStep.ALIGNS)
        else:
            sides: list[str] = []
            while (side := r.keyword(*StyleStep.SIDES)) is not None:
                sides.append(side)
            params["border"] = sides or ["all"]
            if r.peek("'"):
                params["border_color"] = r.string("the border's color, like 'gray'")
            if _pixels_next(r):
                params["border_weight"] = _read_pixels(r, "the border's weight, like 2px")
        r.punct(",")
        if r.at_end() or r.peek_word() in stops:
            return


def _read_style(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if r.peek_word() not in _STYLE_WORDS:
        params["columns"] = r.columns_list()
    _read_style_parts(r, params, ("on", "where"))
    if r.keyword("on"):
        on = params["on"] = r.expect(*STYLE_PARTS)
        if on == "spanners":
            params["spanners"] = r.strings("the spanners' labels, in single quotes")
    if r.keyword("where"):
        params["where"] = r.rest("a condition, like revenue > 1000")
    return params


def _read_compared(r: _Reader) -> str | int | float:
    """A value to compare a cell's with: text, or a number."""
    what = "a value: text in single quotes, or a number"
    return r.string(what) if r.peek("'") else r.number(what)


def _read_highlight(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if r.peek_word() not in _STYLE_WORDS:
        params["columns"] = r.columns_list()
    _read_style_parts(r, params, ("when", "where"))
    r.expect("when")
    if r.keyword("missing"):
        params["values"] = [None]
    elif r.keyword("matches"):
        params["pattern"] = r.string("a regular expression, in single quotes, like '^East'")
    elif r.keyword("between"):
        low = _read_compared(r)
        r.expect("and")
        params["between"] = [low, _read_compared(r)]
    else:
        test = next((t for t in ("<=", ">=", "!=", "==", "<", ">", "=") if r.punct(t)), None)
        if test is None:
            raise r.error("<, <=, >, >=, !=, =, between, missing, or matches")
        if test in ("=", "=="):
            what = "a value: text in single quotes, a number, true, false, or null"
            values = [r.value(what)]
            while r.punct(","):
                values.append(r.value(what))
            params["values"] = values
        else:
            params["test"], params["value"] = test, _read_compared(r)
    target = r.keyword("row", "column")
    if target is not None:
        params["target"] = target
    if r.keyword("stub"):
        params["stub"] = True
    if r.keyword("where"):
        params["where"] = r.rest("a condition, like region = 'East'")
    return params


def _read_footnote(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"text": r.string("the footnote, in single quotes")}
    if r.keyword("on"):
        start = r.pos
        word = r.keyword("title", "subtitle")
        if word is not None and r.at_end():
            params["on"] = word
        else:
            r.pos = start
            params["columns"] = r.columns_list("title, subtitle, or a column")
            if r.keyword("where"):
                params["where"] = r.rest("a condition, like revenue > 1000")
    return params


def _read_source(r: _Reader) -> dict[str, Any]:
    return {"text": r.string("the source note, in single quotes")}


def _read_stylize(r: _Reader) -> dict[str, Any]:
    start = r.pos
    style = r.whole("a look, 1 to 6", least=1)
    if style > 6:
        r.pos = start
        raise r.error("a look, 1 to 6")
    params: dict[str, Any] = {"style": style}
    color = r.keyword(*STYLIZE_COLORS)
    if color is not None:
        params["color"] = color
    return params


def _read_theme(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    dark: dict[str, str] = {}
    while True:
        start = r.pos
        word = r.expect("brand", *_THEME_COLORS, "font", "size", "dark", "mode")
        on_dark = word == "dark"
        if on_dark:
            word = r.expect(*(color for color in _THEME_COLORS if color != "accent"))
        if word == "border" and r.keyword("strong"):
            word = "border_strong"
        if word in (dark if on_dark else params):
            r.pos = start
            what = ("dark " if on_dark else "") + word.replace("_", " ")
            raise StepError(f"'{what}' is given twice. {r.example()}")
        if on_dark:
            dark[word] = r.string("a color, like '#101418'")
        elif word == "brand":
            params["brand"] = r.string("a brand's file") if r.peek("'") else True
            at = r.pos
            if r.keyword("dark"):
                if r.peek("'"):
                    params["brand_dark"] = r.string("a brand's file for a dark page")
                else:
                    r.pos = at  # (The dark colors, which a brand's theme doesn't take)
        elif word == "font":
            params["font"] = r.string("a font's name, in single quotes")
        elif word == "size":
            params["size"] = _read_pixels(r, "a size in pixels, like 14px")
        elif word == "mode":
            params["mode"] = r.expect(*ThemeStep.MODES)
        else:
            params[word] = r.string("a color, like '#9aa5b1'")
        r.punct(",")
        if r.at_end():
            if dark:
                params["dark"] = dark
            return params


def _read_stripe(r: _Reader) -> dict[str, Any]:
    if r.at_end():
        return {}
    return {"color": r.string("the stripes' color, like '#f4f4f4'")}


def _read_merge(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {"columns": r.columns_list()}
    if r.keyword("as"):
        if r.peek("'"):
            params["pattern"] = r.string("a pattern of the columns, like '{0}–{1}'")
        else:
            params["as"] = r.expect("range", "uncertainty", "n_pct")
    return params


def _read_stubhead(r: _Reader) -> dict[str, Any]:
    return {"label": r.string("the stubhead's label, in single quotes")}


def _read_indent(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if _pixels_next(r):
        start = r.pos
        level = r.whole("a level, 0 to 5")
        if level > 5:
            r.pos = start
            raise r.error("a level, 0 to 5")
        params["level"] = level
    if r.keyword("where"):
        params["where"] = r.rest("a condition, like region = 'East'")
    else:
        params["rows"] = r.strings("the rows' labels in single quotes, or where and a condition")
    return params


def _read_summary(r: _Reader) -> dict[str, Any]:
    aggs: dict[str, str] = {}
    while True:
        start = r.pos
        label = r.string("a row's label, in single quotes") if r.peek("'") else None
        agg = r.expect(*SUMMARY_AGGS)
        label = SUMMARY_AGGS[agg] if label is None else label
        if label in aggs:
            r.pos = start
            raise StepError(
                f"Two summary rows are labeled '{label}': give one of them its own label, "
                f"like 'Grand total' {agg}. {r.example()}"
            )
        aggs[label] = agg
        if not r.punct(","):
            break
    params: dict[str, Any] = {"aggs": aggs}
    if r.keyword("of"):
        params["columns"] = r.columns_list()
    if r.keyword("per"):
        r.expect("group")
        params["per_group"] = True
    if r.keyword("top"):
        params["side"] = "top"
    if r.keyword("as"):
        kind = params["as"] = r.expect(*SUMMARY_FORMATS)
        _read_format_rest(r, kind, params)
    return params


def _read_options(r: _Reader) -> dict[str, Any]:
    words = tuple(
        key for key in OptionsStep.KEYS if key not in ("google", "outline_color", "outline_weight")
    )
    params: dict[str, Any] = {}
    while True:
        start = r.pos
        word = r.expect(*words)
        if word in params:
            r.pos = start
            raise StepError(f"'{word}' is given twice. {r.example()}")
        if word == "font":
            if r.keyword("google"):
                params["google"] = True
            params["font"] = r.string("a font's name, in single quotes")
        elif word == "stack":
            params["stack"] = _read_named(r, "font stack", FONT_STACKS)
        elif word == "size":
            params["size"] = _read_pixels(r, "a size in pixels, like 14px")
        elif word == "width":
            at = r.pos
            number = r.number_text("a width, like 800px or 100%")
            unit = "%" if r.punct("%") else r.keyword("px")
            if unit is None or float(number) <= 0:
                r.pos = at
                raise r.error("a width, like 800px or 100%")
            params["width"] = number + unit
        elif word == "background":
            params["background"] = r.string("a color, like 'white'")
        elif word == "header":
            params["header"] = r.expect("left", "center", "right")
        elif word in ("padding", "hpadding"):
            params[word] = r.number("a scale from 0 to 3 (1 is as it is), like 0.5")
        elif word in ("caps", "outline"):
            params[word] = True
            if word == "outline" and r.peek("'"):
                params["outline_color"] = r.string("the outline's color, like 'gray'")
            if word == "outline" and _pixels_next(r):
                params["outline_weight"] = _read_pixels(r, "the outline's weight, like 2px")
        else:
            params["marks"] = r.expect(*OptionsStep.MARKS)
        r.punct(",")
        if r.at_end():
            return params


def _read_interactive(r: _Reader) -> dict[str, Any]:
    params: dict[str, Any] = {}
    while not r.at_end():
        start = r.pos
        word = r.expect(*InteractiveStep.FLAGS, "page")
        if word in params or (word == "page" and "paginate" in params):
            r.pos = start
            raise StepError(f"'{word}' is given twice. {r.example()}")
        if word != "page":
            params[word] = True
        elif r.keyword("all"):
            params["paginate"] = False
        else:
            params["page"] = r.whole("a number of rows on a page, like 25, or all", least=1)
        r.punct(",")
    return params


def _read_gt(r: _Reader) -> dict[str, Any]:
    return {"code": r.rest("GT methods on gt, like gt.tab_options(table_font_size='12px')")}


_TABLE_READERS: dict[str, Callable[[_Reader], dict[str, Any]]] = {
    "stub": _read_stub, "group": _read_group, "locale": _read_locale, "title": _read_title,
    "spanner": _read_spanner, "label": _read_label, "place": _read_place, "hide": _read_hide,
    "align": _read_align, "width": _read_width, "format": _read_format,
    "missing": _read_missing, "color": _read_color, "style": _read_style,
    "footnote": _read_footnote, "source": _read_source, "stylize": _read_stylize,
    "stripe": _read_stripe, "substitute": _read_substitute, "merge": _read_merge,
    "stubhead": _read_stubhead, "indent": _read_indent, "summary": _read_summary,
    "options": _read_options, "gt": _read_gt, "highlight": _read_highlight,
    "spanners": _read_spanners, "rotate": _read_rotate, "theme": _read_theme,
    "interactive": _read_interactive,
}  # fmt: skip


_READERS: dict[str, Callable[[_Reader], dict[str, Any]]] = {
    "filter": _read_filter, "sort": _read_sort, "select": _read_columns,
    "drop": _read_columns, "rename": _read_rename, "move": _read_move, "cast": _read_cast,
    "fill": _read_fill, "replace": _read_replace, "mutate": _read_mutate,
    "dedupe": _read_dedupe, "aggregate": _read_aggregate, "count": _read_columns,
    "pivot": _read_pivot, "tabulate": _read_tabulate, "unpivot": _read_unpivot,
    "split": _read_split, "combine": _read_combine,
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
    `dtypes`, a tabulate's, and a fill's `dtype` (when its columns are of one type)."""
    columns = params.get("columns")
    if not dtypes or not isinstance(columns, list) or not all(c in dtypes for c in columns):
        return
    if kind == "tabulate" or (kind == "replace" and params.get("match") == "cell"):
        params["dtypes"] = {c: dtypes[c] for c in columns}
    elif kind == "fill" and "value" in params:
        types = {dtypes[c] for c in columns}
        if len(types) == 1:
            params["dtype"] = types.pop()


def _unknown_verb(word: str) -> str:
    plugins = plugin_forms()
    close = difflib.get_close_matches(word.lower(), [*FORMS, *plugins, *TABLE_FORMS], n=1)
    hint = f"Did you mean {close[0]}? " if close else ""
    added = f"; from plugins: {', '.join(plugins)}" if plugins else ""
    return (
        f"Unknown step '{word}'. {hint}Steps are: {', '.join(FORMS)}{added}; and for the "
        f"table: {', '.join(TABLE_FORMS)}. (A plugin's steps need the plugin: "
        "`sweet plugins list` shows what's installed.)"
    )


# -----------------------------------------------------------------------------
# Plugins' steps
# -----------------------------------------------------------------------------
#
# A plugin's step type says its params (see `sweet.plugin.step_type`), and its line is its
# verb, then its `required` params' values in order, then any of its `options`, each as its
# name and value: `zscore fare into fare_z`. A column is a name (bare or in double quotes);
# a list of columns is names and ranges; other values are bare words or 'text', numbers,
# true, false, null, or lists of them in brackets.


def _plugin_type(kind: str) -> Any:
    """The step type a plugin added as `kind` (None for Sweet's own, or a kind no one
    added)."""
    from .steps import STEP_TYPES

    if kind in _READERS or kind in _TABLE_READERS or kind not in STEP_TYPES:
        return None
    return STEP_TYPES.get(kind) if STEP_TYPES.owner(kind) else None


def plugin_forms() -> dict[str, tuple[str, str]]:
    """Each plugin's step's form and example, as `FORMS` has Sweet's."""
    from .steps import STEP_TYPES

    out = {}
    for kind in STEP_TYPES.owned():
        step_type = _plugin_type(kind)
        if step_type is not None:
            form = _plugin_form(step_type)
            out[kind] = (form, step_type.example or form)
    return out


def _plugin_form(step_type: Any) -> str:
    def what(name: str) -> str:
        if name in step_type.column_params:
            return "col"
        return "cols" if name in step_type.column_list_params else "value"

    parts = [step_type.kind, *step_type.required]
    parts += [f"[{name} {what(name)}]" for name in step_type.options]
    return " ".join(parts)


def _read_plugin(r: _Reader, step_type: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name in step_type.required:
        params[name] = _plugin_value(r, step_type, name)
    options = {name.lower(): name for name in step_type.options}
    while not r.at_end():
        word = r.keyword(*options)
        if word is None:
            raise r.error(_either(list(options)) if options else "the end of the line")
        if options[word] in params:
            raise StepError(f"'{word}' is given twice. {r.example()}")
        params[options[word]] = _plugin_value(r, step_type, options[word])
    return params


def _plugin_value(r: _Reader, step_type: Any, name: str) -> Any:
    if name in step_type.column_params:
        return r.column(f"a column, for {name}")
    if name in step_type.column_list_params:
        return r.columns_list(f"a column, for {name}")
    if not r.punct("["):
        return _plugin_scalar(r, name)
    values = []
    if not r.punct("]"):
        values.append(_plugin_scalar(r, name))
        while r.punct(","):
            values.append(_plugin_scalar(r, name))
        r.expect_punct("]")
    return values


def _plugin_scalar(r: _Reader, name: str) -> Any:
    r._skip()
    if r.peek("'"):
        return r.string(f"a value, for {name}")
    if r.peek('"'):
        return r.name(f"a value, for {name}")
    word = r.keyword("true", "false", "null")
    if word is not None:
        return {"null": None, "true": True, "false": False}[word]
    if r.peek_word() is not None:
        return r.name(f"a value, for {name}")
    return r.number(f"a value, for {name}")


def _write_plugin(step_type: Any, params: Mapping[str, Any]) -> str:
    if any(key not in (*step_type.required, *step_type.options) for key in params):
        raise _NoLine  # (A param the line can't say)
    parts = [step_type.kind]
    for name in step_type.required:
        parts.append(_plugin_text(step_type, name, params[name]))
    for name in step_type.options:
        if name in params:
            parts += [name, _plugin_text(step_type, name, params[name])]
    return " ".join(parts)


def _plugin_text(step_type: Any, name: str, value: Any) -> str:
    if name in step_type.column_params:
        return _name(value)
    if name in step_type.column_list_params:
        return _names(value)
    if isinstance(value, list):
        return "[" + ", ".join(_plugin_scalar_text(v) for v in value) + "]"
    return _plugin_scalar_text(value)


def _plugin_scalar_text(value: Any) -> str:
    if isinstance(value, str) and _PLAIN.fullmatch(value):
        return _text(value) if value.lower() in ("true", "false", "null") else value
    if isinstance(value, (date, datetime, time)):
        raise _NoLine  # (It'd read back as text)
    return _value(value)


def parse_step(line: str, schema: Any = None) -> Step | TableStep:
    """The step `line` says (see `FORMS`), or the table step (see `TABLE_FORMS`).

    With the sheet's `schema` ({column: dtype}, or the column names), a bare name matches a
    column ignoring case, `a..b` ranges work, and the step records the columns' types as
    the forms do (a fill's `dtype`, a whole-cell replace's or a tabulate's `dtypes`).

    Raises:
        StepError: Saying what was expected where, with an example of the verb's form.
    """
    text = line.strip()
    if not text:
        raise StepError(f"Write a step, like {FORMS['filter'][1]}")
    m = _PLAIN.match(text)
    verb = m.group().lower() if m else ""
    plugin_type = None
    if verb not in _READERS and verb not in _TABLE_READERS:
        plugin_type = _plugin_type(verb)
        if plugin_type is None:
            raise StepError(_unknown_verb(m.group() if m else text.split()[0]))
    columns, dtypes = _schema_parts(schema)
    reader = _Reader(text, verb, columns, m.end())
    if plugin_type is not None:
        params = _read_plugin(reader, plugin_type)
        reader.done()
        return Step(verb, params)
    if verb in _TABLE_READERS:
        params = _TABLE_READERS[verb](reader)
        reader.done()
        return TableStep(verb, params)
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


def _write_count(p: dict[str, Any]) -> str:
    return f"count {_names(p['columns'])}"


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
    formats = p.get("formats") or {}
    # (Neighbors cast to one type, in one format, go together)
    groups: list[tuple[list[str], str, str | None]] = []
    for column, dtype in columns.items():
        if not isinstance(dtype, str):
            raise _NoLine
        if groups and groups[-1][1:] == (dtype, formats.get(column)):
            groups[-1][0].append(column)
        else:
            groups.append(([column], dtype, formats.get(column)))
    line = "cast " + ", ".join(
        f"{_names(names)}: {dtype}" + (f" as {_text(fmt)}" if fmt is not None else "")
        for names, dtype, fmt in groups
    )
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


def _write_tabulate(p: dict[str, Any]) -> str:
    labels = p.get("labels") or {}
    if not isinstance(labels, dict) or any(c not in p["columns"] for c in labels):
        raise _NoLine
    words = KEYWORDS["tabulate"]
    line = "tabulate " + ", ".join(
        _name(c, words) + (f" {_text(labels[c])}" if c in labels else "") for c in p["columns"]
    )
    if p.get("by") is not None:
        line += f" by {_name(p['by'], words)}"
    if p.get("total"):
        line += " total"
    if p.get("decimals", 1) != 1:
        line += f" decimals {_whole(p['decimals'])}"
    return line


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


# -- table steps --------------------------------------------------------------------


def _flag(p: Mapping[str, Any], key: str) -> bool:
    """Whether a flag is on (a line writes it when it is)."""
    value = p.get(key)
    if value is None or value is False:
        return False
    if value is not True:
        raise _NoLine
    return True


def _pixels(value: Any) -> str:
    if not isinstance(value, str) or not PIXELS.fullmatch(value):
        raise _NoLine
    return value


def _format_rest(kind: str, p: Mapping[str, Any]) -> list[str]:
    """A format's options as a line says them, after its kind (see `_read_format_rest`)."""
    options = FORMAT_SPECS[kind].options
    given = [
        o
        for o in FORMAT_OPTIONS
        if p.get(o) is not None and not (o in FORMAT_FLAGS and p[o] is FORMAT_FLAGS[o])
    ]
    if any(o not in options for o in given):
        raise _NoLine
    parts: list[str] = []
    if "currency" in given:
        code = p["currency"]
        if not isinstance(code, str) or not _PLAIN.fullmatch(code) or code.lower() in _FORMAT_WORDS:
            raise _NoLine
        parts.append(code)
    if "unit" in given:
        parts.append(_text(p["unit"]))
    if "input" in given:
        parts.append(_word(p["input"], DURATION_UNITS))
    if "style" in given:
        parts.append(_word(p["style"], _STYLES[kind][1]))
    if "time_style" in given:
        style = _word(p["time_style"], TIME_STYLES)
        if "style" not in given and style in DATE_STYLES:
            parts.append("iso")  # (`datetime iso` would be the date's style)
        parts.append(style)
    if "accuracy" in given:
        parts.append(_word(p["accuracy"], ("low", "med", "high")))
    if "plot" in given:
        parts.append(_word(p["plot"], ("line", "bar")))
    for word, option in _FORMAT_WORDS.items():
        if option not in given:
            continue
        value = p[option]
        if option in FORMAT_FLAGS:
            if value is not (not FORMAT_FLAGS[option]):
                raise _NoLine
            parts.append(word)
        elif option == "decimals":
            parts.append(f"decimals {_whole(value)}")
        elif option == "scale":
            parts.append(f"scale {_number(value)}")
        else:
            parts.append(f"{word} {_text(value)}")
    return parts


def _write_stub(p: dict[str, Any]) -> str:
    return f"stub {_name(p['column'])}"


def _write_group(p: dict[str, Any]) -> str:
    line = f"group by {_name(p['column'])}"
    if p.get("order") is not None:
        if not isinstance(p["order"], list) or not p["order"]:
            raise _NoLine
        line += " order " + ", ".join(_text(g) for g in p["order"])
    return line + (" as column" if _flag(p, "as_column") else "")


def _write_locale(p: dict[str, Any]) -> str:
    if not isinstance(p["locale"], str) or not _LOCALE.fullmatch(p["locale"]):
        raise _NoLine
    return f"locale {p['locale']}"


def _write_title(p: dict[str, Any]) -> str:
    line = f"title {_text(p['title'])}"
    return line + (f" subtitle {_text(p['subtitle'])}" if p.get("subtitle") is not None else "")


def _write_spanner(p: dict[str, Any]) -> str:
    return f"spanner {_text(p['label'])} over {_names(p['columns'])}"


def _write_spanners(p: dict[str, Any]) -> str:
    line = "spanners"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], KEYWORDS['spanners'])}"
    if p.get("delim") is not None:
        line += f" by {_text(p['delim'])}"
    if p.get("limit") is not None:
        line += f" limit {_whole(p['limit'])}"
    if p.get("split") is not None:
        line += f" {_word(p['split'], ('first',))}"
    return line + (" reverse" if _flag(p, "reverse") else "")


def _write_label(p: dict[str, Any]) -> str:
    labels = p["labels"]
    if not isinstance(labels, dict) or not labels:
        raise _NoLine
    return "label " + ", ".join(f"{_name(c)} {_text(t)}" for c, t in labels.items())


def _write_place(p: dict[str, Any]) -> str:
    if p.get("after") is not None:
        return f"place {_names(p['columns'])} after {_name(p['after'])}"
    return f"place {_names(p['columns'])} to {_word(p.get('to'), ('first', 'last'))}"


def _write_hide(p: dict[str, Any]) -> str:
    return f"hide {_names(p['columns'])}"


def _write_align(p: dict[str, Any]) -> str:
    align = _word(p["align"], ("left", "center", "right", "decimal"))
    if p.get("columns") is None:
        return f"align {align}"
    return f"align {_names(p['columns'], KEYWORDS['align'])} {align}"


def _write_width(p: dict[str, Any]) -> str:
    widths = p["widths"]
    if not isinstance(widths, dict) or not widths:
        raise _NoLine
    for width in widths.values():
        if not isinstance(width, str) or not WIDTH.fullmatch(width):
            raise _NoLine
    return "width " + ", ".join(f"{_name(c)} {w}" for c, w in widths.items())


def _write_rotate(p: dict[str, Any]) -> str:
    line = "rotate"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], KEYWORDS['rotate'])}"
    if p.get("direction") is not None:
        line += f" {_word(p['direction'], tuple(RotateStep.DIRECTIONS))}"
    if p.get("align") is not None:
        line += f" align {_word(p['align'], RotateStep.ALIGNS)}"
    return line


def _write_format(p: dict[str, Any]) -> str:
    kind = _word(p["as"], FORMATS)
    if any(key not in ("columns", "as", *FORMAT_OPTIONS) for key in p):
        raise _NoLine
    return " ".join([f"format {_names(p['columns'])} {kind}", *_format_rest(kind, p)])


def _write_substitute(p: dict[str, Any]) -> str:
    line = "substitute"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], KEYWORDS['substitute'])}"
    line += f" {_word(p['what'], ('zero', 'small', 'large', 'values'))}"
    if p.get("threshold") is not None:
        line += f" {_number(p['threshold'])}"
    values = p.get("values")
    if values is not None:
        if not isinstance(values, list) or not values:
            raise _NoLine
        line += " " + ", ".join(_text(v) if isinstance(v, str) else _number(v) for v in values)
    if p.get("text") is not None:
        line += f" as {_text(p['text'])}"
    return line


def _write_missing(p: dict[str, Any]) -> str:
    line = "missing"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], ('as',))}"
    if p.get("text") is not None:
        line += f" as {_text(p['text'])}"
    return line


def _write_color(p: dict[str, Any]) -> str:
    line = f"color {_names(p['columns'], KEYWORDS['color'])}"
    palette = p.get("palette")
    if palette is not None:
        colors = [palette] if isinstance(palette, str) else palette
        if not isinstance(colors, list) or not colors:
            raise _NoLine
        line += " palette " + ", ".join(_text(c) for c in colors)
    domain = p.get("domain")
    if domain is not None:
        if not isinstance(domain, list) or len(domain) != 2:
            raise _NoLine
        line += " domain " + ", ".join(_number(d) for d in domain)
    if p.get("midpoint") is not None:
        line += f" midpoint {_number(p['midpoint'])}"
    if _flag(p, "reverse"):
        line += " reverse"
    if p.get("na") is not None:
        line += f" na {_text(p['na'])}"
    return line


def _style_parts(p: dict[str, Any]) -> list[str]:
    """A style's parts as a line says them (see `_read_style_parts`)."""
    parts = [word for word in ("bold", "italic") if _flag(p, word)]
    parts += [f"{word} {_text(p[word])}" for word in ("color", "fill") if p.get(word)]
    parts += [word for word in ("underline", "strike") if _flag(p, word)]
    if p.get("size") is not None:
        parts.append(f"size {_pixels(p['size'])}")
    if p.get("font") is not None:
        parts.append(f"font {_text(p['font'])}")
    if p.get("transform") is not None:
        parts.append(f"transform {_word(p['transform'], StyleStep.TRANSFORMS)}")
    if p.get("align") is not None:
        parts.append(f"align {_word(p['align'], StyleStep.ALIGNS)}")
    border = p.get("border")
    if border is not None:
        if not isinstance(border, list) or not border:
            raise _NoLine
        sides = [] if border == ["all"] else [_word(s, StyleStep.SIDES) for s in border]
        part = " ".join(["border", *sides])
        if p.get("border_color") is not None:
            part += f" {_text(p['border_color'])}"
        if p.get("border_weight") is not None:
            part += f" {_pixels(p['border_weight'])}"
        parts.append(part)
    elif p.get("border_color") is not None or p.get("border_weight") is not None:
        raise _NoLine
    if not parts:
        raise _NoLine
    return parts


def _write_style(p: dict[str, Any]) -> str:
    line = "style"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], KEYWORDS['style'])}"
    line += " " + ", ".join(_style_parts(p))
    if p.get("on") is not None:
        line += f" on {_word(p['on'], STYLE_PARTS)}"
        if p["on"] == "spanners":
            if not isinstance(p.get("spanners"), list) or not p["spanners"]:
                raise _NoLine
            line += " " + ", ".join(_text(s) for s in p["spanners"])
    if p.get("spanners") is not None and p.get("on") != "spanners":
        raise _NoLine
    if p.get("where") is not None:
        line += f" where {_code(p['where'])}"
    return line


def _compared(value: Any) -> str:
    return _text(value) if isinstance(value, str) else _number(value)


def _write_highlight(p: dict[str, Any]) -> str:
    if p.get("on") is not None or p.get("spanners") is not None:
        raise _NoLine
    line = "highlight"
    if p.get("columns") is not None:
        line += f" {_names(p['columns'], KEYWORDS['highlight'])}"
    line += " " + ", ".join(_style_parts(p)) + " when "
    values, between = p.get("values"), p.get("between")
    if values == [None]:
        line += "missing"
    elif values is not None:
        if not isinstance(values, list) or not values:
            raise _NoLine
        line += "= " + ", ".join(_value(v) for v in values)
    elif p.get("pattern") is not None:
        line += f"matches {_text(p['pattern'])}"
    elif p.get("test") is not None:
        line += f"{_word(p['test'], HighlightStep.TESTS)} {_compared(p['value'])}"
    elif isinstance(between, list) and len(between) == 2:
        line += f"between {_compared(between[0])} and {_compared(between[1])}"
    else:
        raise _NoLine
    if p.get("target") is not None:
        line += f" {_word(p['target'], ('row', 'column'))}"
    if _flag(p, "stub"):
        line += " stub"
    if p.get("where") is not None:
        line += f" where {_code(p['where'])}"
    return line


def _write_footnote(p: dict[str, Any]) -> str:
    line = f"footnote {_text(p['text'])}"
    if p.get("on") is not None:
        return line + f" on {_word(p['on'], ('title', 'subtitle'))}"
    if p.get("columns") is not None:
        line += f" on {_names(p['columns'], KEYWORDS['footnote'])}"
        if p.get("where") is not None:
            line += f" where {_code(p['where'])}"
    elif p.get("where") is not None:
        raise _NoLine
    return line


def _write_source(p: dict[str, Any]) -> str:
    return f"source {_text(p['text'])}"


def _write_stylize(p: dict[str, Any]) -> str:
    line = f"stylize {_whole(p['style'])}"
    return line + (f" {_word(p['color'], STYLIZE_COLORS)}" if p.get("color") is not None else "")


def _write_theme(p: dict[str, Any]) -> str:
    keys = (*ThemeStep.COLORS, "font", "size", "dark", "brand", "brand_dark", "mode")
    if any(key not in keys for key in p):
        raise _NoLine
    parts = []
    brand = p.get("brand")
    if brand is not None:
        part = "brand" if brand is True else f"brand {_text(brand)}"
        if p.get("brand_dark") is not None:
            part += f" dark {_text(p['brand_dark'])}"
        parts.append(part)
    elif p.get("brand_dark") is not None:
        raise _NoLine
    colors = [key for key in ThemeStep.COLORS if p.get(key) is not None]
    parts += [f"{key.replace('_', ' ')} {_text(p[key])}" for key in colors]
    if p.get("font") is not None:
        parts.append(f"font {_text(p['font'])}")
    if p.get("size") is not None:
        parts.append(f"size {_pixels(p['size'])}")
    dark = p.get("dark")
    if dark is not None:
        if not isinstance(dark, dict) or not dark:
            raise _NoLine
        for key, color in dark.items():
            parts.append(f"dark {_word(key, ThemeStep.DARK).replace('_', ' ')} {_text(color)}")
    if p.get("mode") is not None:
        parts.append(f"mode {_word(p['mode'], ThemeStep.MODES)}")
    if not parts:
        raise _NoLine
    return "theme " + ", ".join(parts)


def _write_stripe(p: dict[str, Any]) -> str:
    if any(key != "color" for key in p):
        raise _NoLine
    return "stripe" + (f" {_text(p['color'])}" if p.get("color") is not None else "")


def _write_merge(p: dict[str, Any]) -> str:
    line = f"merge {_names(p['columns'], KEYWORDS['merge'])}"
    if p.get("pattern") is not None:
        if p.get("as") is not None:
            raise _NoLine
        return line + f" as {_text(p['pattern'])}"
    if p.get("as") is not None:
        return line + f" as {_word(p['as'], ('range', 'uncertainty', 'n_pct'))}"
    return line


def _write_stubhead(p: dict[str, Any]) -> str:
    return f"stubhead {_text(p['label'])}"


def _write_indent(p: dict[str, Any]) -> str:
    line = "indent"
    if p.get("level") is not None:
        line += f" {_whole(p['level'])}"
    if p.get("where") is not None:
        if p.get("rows") is not None:
            raise _NoLine
        return line + f" where {_code(p['where'])}"
    rows = p["rows"]
    if not isinstance(rows, list) or not rows:
        raise _NoLine
    return line + " " + ", ".join(_text(row) for row in rows)


def _write_summary(p: dict[str, Any]) -> str:
    aggs = p["aggs"]
    if not isinstance(aggs, dict) or not aggs:
        raise _NoLine
    keys = ("aggs", "columns", "per_group", "side", "as", *FORMAT_OPTIONS)
    if any(key not in keys for key in p):
        raise _NoLine
    parts = []
    for label, agg in aggs.items():
        agg = _word(agg, tuple(SUMMARY_AGGS))
        parts.append(agg if label == SUMMARY_AGGS[agg] else f"{_text(label)} {agg}")
    line = "summary " + ", ".join(parts)
    if p.get("columns") is not None:
        line += f" of {_names(p['columns'], KEYWORDS['summary'])}"
    if _flag(p, "per_group"):
        line += " per group"
    if p.get("side") is not None:
        line += f" {_word(p['side'], ('top',))}"
    options = {key: value for key, value in p.items() if key in FORMAT_OPTIONS}
    if p.get("as") is None:
        if options:
            raise _NoLine
        return line
    kind = _word(p["as"], SUMMARY_FORMATS)
    return " ".join([f"{line} as {kind}", *_format_rest(kind, options)])


def _write_options(p: dict[str, Any]) -> str:
    if any(key not in OptionsStep.KEYS for key in p):
        raise _NoLine
    parts = []
    if p.get("font") is not None:
        parts.append(f"font {'google ' if _flag(p, 'google') else ''}{_text(p['font'])}")
    elif _flag(p, "google"):
        raise _NoLine
    if p.get("stack") is not None:
        parts.append(f"stack {_word(p['stack'], FONT_STACKS)}")
    if p.get("size") is not None:
        parts.append(f"size {_pixels(p['size'])}")
    if p.get("width") is not None:
        if not isinstance(p["width"], str) or not WIDTH.fullmatch(p["width"]):
            raise _NoLine
        parts.append(f"width {p['width']}")
    if p.get("background") is not None:
        parts.append(f"background {_text(p['background'])}")
    if p.get("header") is not None:
        parts.append(f"header {_word(p['header'], ('left', 'center', 'right'))}")
    for key in ("padding", "hpadding"):
        if p.get(key) is not None:
            parts.append(f"{key} {_number(p[key])}")
    if _flag(p, "caps"):
        parts.append("caps")
    if _flag(p, "outline"):
        part = "outline"
        if p.get("outline_color") is not None:
            part += f" {_text(p['outline_color'])}"
        if p.get("outline_weight") is not None:
            part += f" {_pixels(p['outline_weight'])}"
        parts.append(part)
    elif p.get("outline_color") is not None or p.get("outline_weight") is not None:
        raise _NoLine
    if p.get("marks") is not None:
        parts.append(f"marks {_word(p['marks'], OptionsStep.MARKS)}")
    if not parts:
        raise _NoLine
    return "options " + ", ".join(parts)


def _write_interactive(p: dict[str, Any]) -> str:
    if any(key not in (*InteractiveStep.FLAGS, "page", "paginate") for key in p):
        raise _NoLine
    parts = [word for word in InteractiveStep.FLAGS if _flag(p, word)]
    if p.get("paginate") is not None:
        if p["paginate"] is not False or p.get("page") is not None:
            raise _NoLine
        parts.append("page all")
    if p.get("page") is not None:
        parts.append(f"page {_whole(p['page'])}")
    return " ".join(["interactive", ", ".join(parts)]).rstrip()


def _write_gt(p: dict[str, Any]) -> str:
    return f"gt {_code(p['code'])}"


_WRITERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "filter": _write_filter, "sort": _write_sort, "select": _write_select,
    "drop": _write_drop, "rename": _write_rename, "move": _write_move, "cast": _write_cast,
    "fill": _write_fill, "replace": _write_replace, "mutate": _write_mutate,
    "dedupe": _write_dedupe, "aggregate": _write_aggregate, "count": _write_count,
    "pivot": _write_pivot, "tabulate": _write_tabulate, "unpivot": _write_unpivot,
    "split": _write_split, "combine": _write_combine,
    "bin": _write_bin, "slice": _write_slice, "sample": _write_sample, "join": _write_join,
    "concat": _write_concat, "window_agg": _write_window_agg, "sql": _write_sql,
    "polars": _write_polars,
    # (Table steps)
    "stub": _write_stub, "group": _write_group, "locale": _write_locale,
    "title": _write_title, "spanner": _write_spanner, "label": _write_label,
    "place": _write_place, "hide": _write_hide, "align": _write_align,
    "width": _write_width, "format": _write_format, "missing": _write_missing,
    "color": _write_color, "style": _write_style, "footnote": _write_footnote,
    "source": _write_source, "stylize": _write_stylize, "stripe": _write_stripe,
    "substitute": _write_substitute, "merge": _write_merge, "stubhead": _write_stubhead,
    "indent": _write_indent, "summary": _write_summary, "options": _write_options,
    "gt": _write_gt, "highlight": _write_highlight, "spanners": _write_spanners,
    "rotate": _write_rotate, "theme": _write_theme, "interactive": _write_interactive,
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


def step_line(step: Step | TableStep) -> str | None:
    """The line that says `step` (see `FORMS` and `TABLE_FORMS`), or None if no line does."""
    writer = _WRITERS.get(step.kind)
    if writer is None:
        plugin_type = _plugin_type(step.kind) if isinstance(step, Step) else None
        if plugin_type is None:
            return None
        writer = functools.partial(_write_plugin, plugin_type)
    try:
        line = writer(_canonical(step.kind, step.params))
    except (_NoLine, KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None
    return None if "\n" in line or "\r" in line else line


def exact_line(step: Step | TableStep) -> tuple[str, dict[str, Any]] | None:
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


def _all_forms() -> dict[str, tuple[str, str]]:
    """Every verb's form: the data steps', the plugins' steps', then the table steps'."""
    return {**FORMS, **plugin_forms(), **TABLE_FORMS}


def verb_of(line: str) -> str:
    """A line's verb (its first word, in lower case), or "" if it has none."""
    m = _PLAIN.match(line.strip())
    return m.group().lower() if m else ""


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
    all_forms = _all_forms()
    if not body or (verb_match is not None and verb_match.end() == len(body)):
        typed = body.lower()
        verbs = [v for v in all_forms if v.startswith(typed)]
        completed = next((v for v in verbs if v.startswith(body) and v != body), None)
        form = all_forms[typed][0] if typed in all_forms else None
        if form is None and len(verbs) == 1:
            form = all_forms[verbs[0]][0]
        return Completion(
            text + completed[len(body) :] if body and completed else None,
            verbs,
            form,
            len(text) - len(body),
        )
    verb = verb_match.group().lower() if verb_match else ""
    if verb not in all_forms:
        return Completion()
    form = all_forms[verb][0]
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
    keywords = KEYWORDS.get(verb) or _plugin_keywords(verb)
    words = [*columns, *(w for w in keywords if w not in columns)]
    matches = [w for w in words if w.lower().startswith(partial.lower()) and w != partial]
    first = next((w for w in matches if w.startswith(partial)), matches[0] if matches else None)
    at = len(text) - len(partial)
    completed = text[:at] + _quoted_name(first) if first else None
    return Completion(completed, [_quoted_name(w) for w in matches], form, at)


def _plugin_keywords(verb: str) -> tuple[str, ...]:
    step_type = _plugin_type(verb)
    return tuple(step_type.options) if step_type is not None else ()


def _quoted_name(name: str) -> str:
    return name if _PLAIN.fullmatch(name) else '"' + name.replace('"', '""') + '"'


__all__ = [
    "EXTRAS",
    "FORMS",
    "KEYWORDS",
    "TABLE_FORMS",
    "TYPES",
    "Completion",
    "complete",
    "exact_line",
    "parse_step",
    "plugin_forms",
    "split_steps",
    "step_line",
]
