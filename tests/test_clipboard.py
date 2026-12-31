"""Tests for sweet.core.clipboard: pasted tables, their types, and the system clipboard."""

import datetime as dt
import sys

import polars as pl
import pytest

from sweet.core import clipboard
from sweet.core.clipboard import (
    clean_number,
    column_names,
    parse_table,
    table_frame,
    to_html_table,
    to_tsv,
)


def test_spreadsheet_cells_with_headers():
    table = parse_table("name\tage\nAda\t36\nAlan\t41\n")
    assert table.rows == [["name", "age"], ["Ada", "36"], ["Alan", "41"]]
    assert table.has_headers and table.separator == "\t"
    assert (table.num_rows, table.num_cols) == (3, 2)
    assert table.body(True) == [["Ada", "36"], ["Alan", "41"]]


def test_csv_with_quoted_commas():
    table = parse_table('city, note\r\nParis, "big, old"\r\nOslo, cold\r\n')
    assert table.separator == ","
    assert table.rows == [["city", "note"], ["Paris", "big, old"], ["Oslo", "cold"]]


def test_single_values_and_rows():
    assert parse_table("just one value") is None
    assert parse_table("  \n ") is None
    row = parse_table("a\tb\tc")
    assert row.rows == [["a", "b", "c"]] and not row.has_headers  # Values, not names
    column = parse_table("x\ny\nz")
    assert column.separator is None and column.rows == [["x"], ["y"], ["z"]]


def test_rows_are_padded_to_the_widest():
    table = parse_table("a\tb\tc\n1\t2\n3\t4\t5")
    assert all(len(r) == 3 for r in table.rows)


def test_web_table_with_title_footnotes_and_units():
    text = (
        "List of things\n"
        "Rank\tName\tHeight (m)\tYear\n"
        "1\tTower[a]\t828\t2010\n"
        "2\tSpire[b]\t−5.5\t2015\n"
    )
    table = parse_table(text)
    assert table.web_style and table.has_headers
    assert table.rows[0] == ["Rank", "Name", "Height (m)", "Year"]
    assert table.rows[1] == ["1", "Tower", "828", "2010"]
    assert table.rows[2][2] == "-5.5"  # Unicode minus as a hyphen
    assert (table.separator, table.num_rows, table.num_cols) == ("\t", 3, 4)


def test_rank_rows_split_from_their_values_are_joined():
    text = (
        "Rank\tCity\tProvince\tPopulation\tArea\n"
        "1\n"
        "Toronto\tOntario\t2,794,356\t631.1\n"
        "2\n"
        "Montreal\tQuebec\t1,762,949\t364.7\n"
        "3\n"
        "Calgary\tAlberta\t1,306,784\t820.6\n"
    )
    table = parse_table(text)
    assert table.has_headers
    assert table.rows[1] == ["1", "Toronto", "Ontario", "2,794,356", "631.1"]
    assert table.num_rows == 4


def test_table_frame_reads_column_types():
    text = (
        "id\tcode\tpop\tshare\tok\twhen\tnote\tbig\n"
        "1\t007\t2,794,356\t+1.5\ttrue\t2026-01-02\tx\t123456789012345678901\n"
        "2\t010\t−3\t\tFALSE\t\t\t1\n"
    )
    frame = table_frame(parse_table(text), header=True)
    assert frame.schema == pl.Schema(
        {
            "id": pl.Int64,
            "code": pl.String,  # Leading zeros: a code, not a number
            "pop": pl.Int64,
            "share": pl.Float64,
            "ok": pl.Boolean,
            "when": pl.Date,
            "note": pl.String,
            "big": pl.String,  # Too long for an Int64
        }
    )
    assert frame.row(0) == (
        1, "007", 2794356, 1.5, True, dt.date(2026, 1, 2), "x", "123456789012345678901",
    )  # fmt: skip
    assert frame.row(1) == (2, "010", -3, None, False, None, None, "1")


def test_table_frame_without_column_names():
    frame = table_frame(parse_table("1\t2\n3\t4"), header=False)
    assert frame.columns == ["column_1", "column_2"]
    assert frame["column_2"].to_list() == [2, 4]


def test_column_names_are_unique_and_never_blank():
    assert column_names(["a", "", "a", " b  c ", "a"], 6) == [
        "a", "column_2", "a_2", "b c", "a_3", "column_6",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "number"),
    [("1,234", "1234"), ("−12.5", "-12.5"), ("+3", "3"), ("1,23", "1,23"), (" 12 ", "12")],
)
def test_clean_number(text, number):
    assert clean_number(text) == number


def test_to_tsv_quotes_cells_that_need_it():
    assert to_tsv([["a", "b c"], ['say "hi"', "two\nlines"], ["", "\t"]]) == (
        'a\tb c\n"say ""hi"""\t"two\nlines"\n\t"\t"'
    )
    # What's copied pastes back as the same table
    assert parse_table(to_tsv([["x", "y"], ["1", "2"]])).rows == [["x", "y"], ["1", "2"]]


def test_to_html_table_keeps_each_cell_whole():
    rows = [["a", "<b> & c"], ['say "hi"', "two\nlines"], ["", "\t"]]
    assert to_html_table(rows) == (
        "<table><tr><td>a</td><td>&lt;b&gt; &amp; c</td></tr>"
        '<tr><td>say &quot;hi&quot;</td><td>two<br style="mso-data-placement:same-cell">'
        "lines</td></tr><tr><td></td><td>\t</td></tr></table>"
    )


# -----------------------------------------------------------------------------
# The system clipboard, with a stand-in for the platform's tools
# -----------------------------------------------------------------------------


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A clipboard in a file, read and written as pbpaste and pbcopy would."""
    path = tmp_path / "board.txt"
    path.write_text("")
    read = f"import sys; sys.stdout.buffer.write(open({str(path)!r}, 'rb').read())"
    write = f"import sys; open({str(path)!r}, 'wb').write(sys.stdin.buffer.read())"

    def commands(read_: bool) -> list[list[str]]:
        return [["no-such-tool"], [sys.executable, "-c", read if read_ else write]]

    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: commands(read))
    return path


def test_write_then_read_the_clipboard(board):
    assert clipboard.write_clipboard("名前\tâge\n1\t2")
    assert board.read_bytes().decode("utf-8") == "名前\tâge\n1\t2"
    assert clipboard.read_clipboard() == "名前\tâge\n1\t2"


def test_no_clipboard_tool(monkeypatch):
    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: [["no-such-tool"]])
    assert clipboard.read_clipboard() is None
    assert not clipboard.write_clipboard("x")


def test_a_failing_tool_is_no_clipboard(monkeypatch):
    fail = [[sys.executable, "-c", "raise SystemExit(1)"]]
    monkeypatch.setattr(clipboard, "_clipboard_commands", lambda read: fail)
    assert clipboard.read_clipboard() is None
    assert not clipboard.write_clipboard("x")
