"""Tables from the clipboard, and the system clipboard itself.

`parse_table` reads text copied from a spreadsheet (tab-separated), a CSV file, or a
web page. Tables copied from web pages (Wikipedia's especially) come with titles,
footnote markers like ``[a]``, header rows split over several lines, headers spanning
sub-columns, and rows split in two (a rank on one line, the rest on the next); the
parser untangles these, so the rows come out as the page shows them.

`table_frame` turns a parsed table into a DataFrame, reading each column as numbers,
booleans, or dates where all of its values are.

`to_tsv` and `to_html_table` write cells as spreadsheets paste them.

`read_clipboard` and `write_clipboard` use the platform's clipboard tools (pbpaste and
pbcopy, wl-paste and wl-copy, xclip or xsel, or PowerShell).
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from html import escape

import polars as pl

#: Footnote markers, like [a] and [12]
FOOTNOTE = re.compile(r"\[[a-zA-Z0-9]+\]")

#: Text in the first rows that marks a table from a web page
UNIT_INDICATORS = [
    "mi2", "km2", "/ mi2", "/ km2", "%", "°N", "°W", "°E", "°S", "[tonnes]", "[kg",
    "[m (ft)]", "[ft]", "(ft)", "(m)", "lbs",
]  # fmt: skip

#: Words that make a row look like column names
HEADER_WORDS = [
    "name", "rank", "title", "height", "floor", "city", "country", "year", "comment",
    "animal", "mass", "length",
]  # fmt: skip

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]  # fmt: skip


@dataclass
class PastedTable:
    """A table read from the clipboard.

    Attributes:
        rows: The rows, as text, each with a cell per column (column names first, if
            `has_headers`).
        has_headers: Whether the first row looks like column names.
        separator: What separated the cells ("\\t" or ","), or None for one column.
        web_style: Whether the table looks like one copied from a web page.
    """

    rows: list[list[str]]
    has_headers: bool
    separator: str | None
    web_style: bool = False

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def body(self, header: bool) -> list[list[str]]:
        """The rows of values (without the column names, if `header`)."""
        return self.rows[1:] if header else self.rows


def parse_table(content: str) -> PastedTable | None:
    """The table in copied text, or None if it's a single value (or nothing)."""
    try:
        lines = filter_title_lines(content.strip().replace("\r\n", "\n").split("\n"))
        if not lines or not content.strip():
            return None
        first = lines[0]
        if "\t" in first:
            separator: str | None = "\t"
        elif "," in first:
            separator = ","
        elif len(lines) == 1:
            return None  # A single value
        else:
            separator = None

        rows = []
        for line in lines:
            if separator == ",":
                cells = next(csv.reader([line], skipinitialspace=True), [])
            elif separator:
                cells = line.split(separator)
            else:
                cells = [line]
            rows.append([cell.strip() for cell in cells])
        max_cols = max(len(r) for r in rows)
        processed, has_headers = process_web_table(rows, max_cols)
        processed = [r + [""] * (max_cols - len(r)) for r in processed]
        if len(processed) < 2:
            has_headers = False  # A single row is values (there'd be no rows else)
        return PastedTable(processed, has_headers, separator, detect_web_table(rows))
    except Exception:
        return None


def _filled(row: list[str]) -> int:
    return len([cell for cell in row if cell and cell.strip()])


def _is_number(text: str, chars: str = ".") -> bool:
    for ch in chars:
        text = text.replace(ch, "")
    return text.isdigit()


def filter_title_lines(lines: list[str]) -> list[str]:
    """Lines without a title: lines with no tabs before the first tab-separated line.

    Lines with no tabs within the table stay (a rank on a line of its own, say, which
    `merge_split_rows` joins to the rest of its row)."""
    first = next((i for i, line in enumerate(lines) if "\t" in line), 0)
    return lines[first:]


def detect_web_table(rows: list[list[str]]) -> bool:
    """Whether rows look like a table copied from a web page (Wikipedia, say): with
    footnote markers, irregular rows at the top, or units in the first rows."""
    if len(rows) < 2:
        return False
    footnotes = any(
        cell and "[" in cell and "]" in cell and FOOTNOTE.search(cell)
        for row in rows[:10]
        for cell in row
    )
    counts = [n for row in rows[:5] if (n := len([c for c in row if c.strip()])) > 0]
    irregular = len(set(counts)) > 1 if counts else False
    units = any(
        cell and any(unit in cell for unit in UNIT_INDICATORS) for row in rows[:5] for cell in row
    )
    return footnotes or irregular or units


def detect_complex_headers(rows: list[list[str]]) -> bool:
    """Whether a web table's headers are irregular enough to need rebuilding."""
    if len(rows) < 4:
        return False
    first = rows[:4]
    counts = [n for row in first if (n := len([c for c in row if c.strip()])) > 0]
    irregular = len(set(counts)) >= 3
    coordinates = any(
        cell and ("°N" in cell or "°S" in cell) and ("°W" in cell or "°E" in cell)
        for row in rows[3:8]
        for cell in row
    )
    unit_rows = False
    for row in first[1:]:
        if 0 < len([c for c in row if c.strip()]) <= 4:
            text = " ".join(row).lower()
            if any(unit in text for unit in ["mi2", "km2", "ft", "m", "°", "%"]):
                unit_rows = True
                break
    return irregular and (coordinates or unit_rows)


def detect_split_rows(rows: list[list[str]]) -> bool:
    """Whether rows alternate between a rank alone and the rest of its row."""
    if len(rows) < 4:
        return False
    header_cols = len([c for c in rows[0] if c.strip()])
    if header_cols < 5:
        return False
    single = multi = 0
    for row in rows[1 : min(11, len(rows))]:
        filled = len([c for c in row if c.strip()])
        if filled == 1:
            first = row[0].strip() if row else ""
            if first.isdigit() or (len(first) <= 3 and _is_number(first)):
                single += 1
        elif filled >= header_cols - 2:
            multi += 1
    return single >= 2 and multi >= 2 and abs(single - multi) <= 2


def detect_multiline_headers(rows: list[list[str]]) -> bool:
    """Whether column names (and their units) are split over the first few rows."""
    if len(rows) < 4:
        return False
    region = rows[:5]
    counts = [n for row in region if (n := len([c for c in row if c.strip()])) > 0]
    varying = len(set(counts)) > 1
    units = ["[tonnes]", "[kg", "[m (ft)]", "[ft]", "(ft)", "(m)", "mi2", "km2", "%"]
    unit_rows = sum(1 for row in region if any(u in " ".join(row).lower() for u in units))
    data_start = False
    for row in rows[3 : min(7, len(rows))]:
        first = row[0].strip() if row and row[0] else ""
        if first.isdigit() or (len(first) <= 3 and _is_number(first)):
            data_start = True
            break
    return varying and unit_rows >= 1 and data_start


def detect_spanning_headers(rows: list[list[str]]) -> bool:
    """Whether a column name spans sub-columns named on the next row."""
    if len(rows) < 3:
        return False
    first, second = rows[0], rows[1]
    first_cols = len([c for c in first if c.strip()])
    second_cols = len([c for c in second if c.strip()])
    if first_cols >= 6 and second_cols >= 2 and second_cols < first_cols / 2:
        return not any(
            cell and cell.strip() and (len(cell.strip()) > 50 or _is_number(cell.strip(), ".,-"))
            for cell in second
        )
    return False


def process_web_table(rows: list[list[str]], max_cols: int) -> tuple[list[list[str]], bool]:
    """Rows of a table as the page shows them (merging split headers and rows, dropping
    footnote markers), and whether the first is column names."""
    if len(rows) < 2:
        for row in rows:
            row.extend([""] * (max_cols - len(row)))
        return rows, len(rows) > 0

    processed: list[list[str]] = []
    has_headers = False
    web = detect_web_table(rows)
    split = detect_split_rows(rows)
    multiline = detect_multiline_headers(rows)
    spanning = detect_spanning_headers(rows)
    complex_headers = detect_complex_headers(rows)

    if not (web or split or multiline or spanning or complex_headers):
        for row in rows:
            row.extend([""] * (max_cols - len(row)))
            processed.append(row)
        if len(processed) > 1:
            # Column names are mostly not numbers, where the values below them are
            first = sum(1 for cell in processed[0] if _is_number(cell, ".-"))
            second = sum(1 for cell in processed[1] if _is_number(cell, ".-"))
            has_headers = first < second and first < len(processed[0]) * 0.5
        return processed, has_headers

    if split:
        processed = merge_split_rows(rows, max_cols)
        has_headers = len(processed) > 0 and is_header_row(processed[0])
    elif spanning:
        headers, start = merge_spanning_headers(rows, max_cols)
        if headers:
            processed.append(headers)
            has_headers = True
        processed.extend(reconstruct_records(rows, start, max_cols))
    elif multiline:
        headers, start = merge_multiline_headers(rows, max_cols)
        if headers:
            processed.append(headers)
            has_headers = True
        for row in rows[start:]:
            cleaned = clean_web_row(row, max_cols)
            if any(cell.strip() for cell in cleaned):
                processed.append(cleaned)
    elif complex_headers:
        headers = general_headers(rows, max_cols)
        for row in rows[find_data_start(rows) :]:
            cleaned = clean_web_row(row, max_cols)
            if any(cell.strip() for cell in cleaned):
                processed.append(cleaned)
        if headers:
            processed.insert(0, headers)
            has_headers = True
    else:
        for row in rows:
            cleaned = clean_web_row(row, max_cols)
            if any(cell.strip() for cell in cleaned):
                processed.append(cleaned)
        if len(processed) > 1 and is_header_row(processed[0]):
            has_headers = True
    return processed, has_headers


def merge_multiline_headers(rows: list[list[str]], max_cols: int) -> tuple[list[str] | None, int]:
    """Column names from header rows split over several lines (with units added from
    the lines below a short name), and the index of the first row of values."""
    if len(rows) < 4:
        return None, 0
    start = 0
    for i, row in enumerate(rows):
        first = row[0].strip() if row and row[0] else ""
        if first.isdigit() and len([c for c in row if c.strip()]) >= max_cols * 0.6:
            start = i
            break
    if start == 0:
        start = max(3, len(rows) // 2)
    header_rows = rows[:start]
    if not header_rows:
        return [f"Column_{i + 1}" for i in range(max_cols)], start

    primary = header_rows[0]
    merged = []
    for col in range(max_cols):
        if col < len(primary) and primary[col].strip():
            text = primary[col].strip()
            if len(text) <= 15:  # A short name may have its unit below it
                for row in header_rows[1:]:
                    if col < len(row) and row[col].strip():
                        unit = row[col].strip()
                        if (
                            len(unit) <= 10
                            and any(ch in unit for ch in "[]()")
                            and unit not in text
                        ):
                            text = f"{text} {unit}"
                            break
            text = FOOTNOTE.sub("", text).strip()
            merged.append(text or f"Column_{col + 1}")
            continue
        for row in header_rows[1:]:
            if col < len(row) and row[col].strip():
                text = FOOTNOTE.sub("", row[col].strip()).strip()
                merged.append(text or f"Column_{col + 1}")
                break
        else:
            merged.append(f"Column_{col + 1}")
    return merged, start


def merge_spanning_headers(rows: list[list[str]], max_cols: int) -> tuple[list[str] | None, int]:
    """Column names where one spans sub-columns named on the next row (as "Writer(s) -
    Story"), and the index of the first row of values."""
    if len(rows) < 3:
        return None, 0
    main, sub = rows[0], rows[1]
    spanning = [
        i
        for i, header in enumerate(main)
        if header and any(term in header.lower() for term in ["writer", "author", "creator"])
    ]
    merged: list[str] = []
    if spanning and len(sub) >= 2:
        at = spanning[0]
        for i, header in enumerate(main):
            if i == at:
                for j, name in enumerate(sub):
                    merged.append(
                        f"{header} - {name.strip()}" if name.strip() else f"{header}_{j + 1}"
                    )
            else:
                merged.append(header)
    else:
        merged = main[:]
        if len(sub) >= 2:
            at = min(3, len(merged))
            for i, name in enumerate(sub):
                if name.strip():
                    merged.insert(at + i, name.strip())
    while len(merged) < max_cols:
        merged.append(f"Column_{len(merged) + 1}")
    return merged[:max_cols], 2


def general_headers(rows: list[list[str]], max_cols: int) -> list[str]:
    """Column names from the fullest of the first rows, cleaned of footnotes and symbols."""
    if len(rows) < 2:
        return [f"Column_{i + 1}" for i in range(max_cols)]
    best, most = None, 0
    for row in rows[:4]:
        meaningful = sum(1 for c in row if c and c.strip() and not c.strip().isdigit())
        if meaningful > most:
            best, most = row, meaningful
    if not best:
        return [f"Column_{i + 1}" for i in range(max_cols)]
    headers = []
    for i in range(max_cols):
        if i < len(best) and best[i] and best[i].strip():
            header = FOOTNOTE.sub("", best[i].strip()).strip()
            header = re.sub(r"[^\w\s()-]", "_", header).strip()
            headers.append(header or f"Column_{i + 1}")
        else:
            headers.append(f"Column_{i + 1}")
    return headers


def find_data_start(rows: list[list[str]]) -> int:
    """The index of the first row of values, after rows of headers."""
    for i, row in enumerate(rows):
        if i < 2:
            continue
        if _filled(row) >= len(row) * 0.5:
            first = row[0].strip() if row and row[0] else ""
            if (
                first.isdigit()
                or len(first) > 3
                or any(cell and len(cell.strip()) > 2 for cell in row[:3])
            ):
                return i
    return max(2, len(rows) // 4)


def reconstruct_records(rows: list[list[str]], start: int, max_cols: int) -> list[list[str]]:
    """Rows of values where a record goes on over continuation lines (a co-director,
    say), each merged into the record it continues."""
    if start >= len(rows):
        return []
    records: list[list[str]] = []
    current: list[str] | None = None
    for line in rows[start:]:
        filled = len([c for c in line if c.strip()])
        first = line[0].strip() if line and line[0] else ""
        new = (
            filled >= 3
            and len(first) > 2
            and not first.lower().startswith("co-")
            and not first.lower().startswith("copyright")
        )
        if filled >= 2 and len(line) >= 2:
            second = line[1].strip()
            if any(month in second for month in MONTHS) or any(ch.isdigit() for ch in second):
                new = True
        if new:
            if current:
                records.append((current + [""] * max_cols)[:max_cols])
            current = line[:] + [""] * (max_cols - len(line))
        elif current and filled > 0:
            for j, cell in enumerate(line):
                if cell and cell.strip():
                    start_at = len([c for c in current if c.strip()])
                    target = min(start_at + j, max_cols - 1)
                    if target < len(current):
                        if current[target].strip():
                            current[target] += f"; {cell.strip()}"
                        else:
                            current[target] = cell.strip()
    if current:
        records.append((current + [""] * max_cols)[:max_cols])
    return records


def merge_split_rows(rows: list[list[str]], max_cols: int) -> list[list[str]]:
    """Rows where a rank alone on a line is joined to the rest of its row, below it."""
    if len(rows) < 2:
        return rows
    merged = [rows[0]]
    i = 1
    while i < len(rows):
        row = rows[i]
        if (
            len([c for c in row if c.strip()]) == 1
            and row[0].strip().isdigit()
            and i + 1 < len(rows)
        ):
            following = rows[i + 1]
            if len([c for c in following if c.strip()]) >= 3:
                joined = [row[0].strip(), *following]
                merged.append((joined + [""] * max_cols)[:max_cols])
                i += 2
                continue
        merged.append((list(row) + [""] * max_cols)[:max_cols])
        i += 1
    return merged


def is_header_row(row: list[str]) -> bool:
    """Whether a row looks like column names: mostly text, or with several of the words
    column names often have."""
    if not row:
        return False
    text = numeric = 0
    for cell in row:
        cell = cell.strip()
        if not cell:
            continue
        if _is_number(cell, ".,-"):
            numeric += 1
        else:
            text += 1
    words = sum(1 for cell in row if any(word in cell.lower() for word in HEADER_WORDS))
    if words >= 3:
        return True
    total = text + numeric
    return total > 0 and text > numeric and text >= total * 0.6


def clean_web_row(row: list[str], max_cols: int) -> list[str]:
    """A row of a web table without footnote markers like [a], with Unicode minus signs
    as hyphens, and a cell per column."""
    cleaned = []
    for i in range(max_cols):
        if i < len(row):
            cell = re.sub(r"\[[a-z]\]", "", row[i].strip())
            cleaned.append(cell.replace("−", "-").strip())
        else:
            cleaned.append("")
    return cleaned


# -----------------------------------------------------------------------------
# Tables as DataFrames
# -----------------------------------------------------------------------------

_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_INT = re.compile(r"^-?\d+$")
_FLOAT = re.compile(r"^-?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_LEADING_ZERO = re.compile(r"^-?0\d")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clean_number(text: str) -> str:
    """Number text as a spreadsheet or web page shows it, as Polars reads numbers:
    without thousands separators or a plus sign, and with a hyphen for a minus sign."""
    text = text.strip().replace("−", "-")
    if _THOUSANDS.match(text):
        text = text.replace(",", "")
    return text[1:] if text.startswith("+") and len(text) > 1 else text


def column_names(header: list[str], count: int) -> list[str]:
    """`count` unique column names from a header row (blank ones as column_1, ...)."""
    names: list[str] = []
    for i in range(count):
        name = " ".join(header[i].split()) if i < len(header) else ""
        name = name or f"column_{i + 1}"
        base, n = name, 2
        while name in names:
            name, n = f"{base}_{n}", n + 1
        names.append(name)
    return names


def infer_column(name: str, texts: list[str]) -> pl.Series:
    """Cells of a pasted column as numbers, booleans, or dates where all of them are
    (blank cells are null), else as text."""
    values = [t.strip() or None for t in texts]
    present = [v for v in values if v is not None]
    if present:
        numbers = [clean_number(v) for v in present]
        cleaned = [clean_number(v) if v is not None else None for v in values]
        # Codes like 007 keep their zeros, and IDs too long for an Int64 their digits
        coded = any(_LEADING_ZERO.match(n) and "." not in n for n in numbers)
        if all(_INT.match(n) for n in numbers):
            if not coded and all(-(2**63) <= int(n) < 2**63 for n in numbers):
                return pl.Series(
                    name, [int(v) if v is not None else None for v in cleaned], pl.Int64
                )
        elif all(_FLOAT.match(n) for n in numbers) and not coded:
            return pl.Series(
                name, [float(v) if v is not None else None for v in cleaned], pl.Float64
            )
        if all(v.lower() in ("true", "false") for v in present):
            return pl.Series(name, [v.lower() == "true" if v is not None else None for v in values])
        if all(_DATE.match(v) for v in present):
            dates = pl.Series(name, values, pl.String).str.to_date("%Y-%m-%d", strict=False)
            if dates.null_count() == values.count(None):
                return dates
    return pl.Series(name, values, pl.String)


def table_frame(table: PastedTable, header: bool) -> pl.DataFrame:
    """A pasted table as a DataFrame (its first row as column names, if `header`)."""
    names = column_names(table.rows[0] if header and table.rows else [], table.num_cols)
    body = table.body(header)
    return pl.DataFrame(
        [
            infer_column(name, [row[j] if j < len(row) else "" for row in body])
            for j, name in enumerate(names)
        ]
    )


# -----------------------------------------------------------------------------
# The system clipboard
# -----------------------------------------------------------------------------


def _clipboard_commands(read: bool) -> list[list[str]]:
    """Commands that read (or write) the clipboard, in the order to try them."""
    if sys.platform == "darwin":
        return [["pbpaste"] if read else ["pbcopy"]]
    if sys.platform == "win32":
        if read:
            script = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-Clipboard -Raw"
        else:
            script = (
                "[Console]::InputEncoding = [Text.Encoding]::UTF8; "
                "Set-Clipboard -Value ([Console]::In.ReadToEnd())"
            )
        return [["powershell", "-NoProfile", "-Command", script]]
    commands = []
    if os.environ.get("WAYLAND_DISPLAY"):
        commands.append(["wl-paste", "--no-newline"] if read else ["wl-copy"])
    if os.environ.get("DISPLAY"):
        commands.append(["xclip", "-selection", "clipboard", "-o" if read else "-i"])
        commands.append(["xsel", "--clipboard", "--output" if read else "--input"])
    return commands


def _env() -> dict[str, str]:
    # pbpaste and pbcopy use the locale's encoding
    return {**os.environ, "LC_CTYPE": "UTF-8"} if sys.platform == "darwin" else dict(os.environ)


def read_clipboard(timeout: float = 2.0) -> str | None:
    """The system clipboard's text, or None if there's no clipboard tool (or no text)."""
    for command in _clipboard_commands(read=True):
        if shutil.which(command[0]) is None:
            continue
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout, env=_env())
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            text = result.stdout.decode("utf-8", errors="replace")
            # PowerShell ends its output with a newline of its own
            return text.removesuffix("\r\n") if sys.platform == "win32" else text
    return None


def write_clipboard(text: str, timeout: float = 2.0) -> bool:
    """Put text on the system clipboard; whether a clipboard tool took it."""
    for command in _clipboard_commands(read=False):
        if shutil.which(command[0]) is None:
            continue
        try:
            # xclip stays running to own the selection: its output mustn't be waited on
            result = subprocess.run(
                command,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                env=_env(),
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            return True
    return False


def to_tsv(rows: list[list[str]]) -> str:
    """Rows of cell text as tab-separated lines, as spreadsheets paste them (a cell with
    a tab, newline, or quote is quoted)."""

    def cell(text: str) -> str:
        if any(ch in text for ch in '\t\n\r"'):
            return '"' + text.replace('"', '""') + '"'
        return text

    return "\n".join("\t".join(cell(c) for c in row) for row in rows)


def to_html_table(rows: list[list[str]]) -> str:
    """Rows of cell text as an HTML table, as spreadsheets (and documents) paste them: a
    cell's tabs and quotes are its own, and its line breaks stay in it (in Excel too)."""

    def cell(text: str) -> str:
        lines = escape(text).replace("\r\n", "\n").split("\n")
        return "<td>" + '<br style="mso-data-placement:same-cell">'.join(lines) + "</td>"

    body = "".join("<tr>" + "".join(cell(c) for c in row) + "</tr>" for row in rows)
    return f"<table>{body}</table>"
