"""Tables as text (`sweet.core.text_table`): headers, fitting to a width, and token budgets."""

import polars as pl
import pytest

from sweet.core import text_table
from sweet.core.stats import summarize
from sweet.core.text_table import draw, estimate_tokens


@pytest.fixture
def orders():
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "region": ["East", "West", None, "East"],
            "amount": [10.5, -5.25, 3.0, None],
        }
    )


def lines(text):
    return text.splitlines()


def test_a_table_has_names_types_and_rows(orders):
    text = draw(orders, width=80, color=False)
    assert lines(text)[0].startswith("┌") and lines(text)[-1].startswith("└")
    assert "│         id │ region     │     amount │" in text  # (Numbers right-aligned)
    assert "│        i64 │ str        │        f64 │" in text
    assert "│          2 │ West       │      -5.25 │" in text  # (Floats line up)
    assert "│          3 │ ∅          │       3.00 │" in text
    assert "\x1b[" not in text


def test_the_rows_not_shown_are_counted(orders):
    text = draw(orders.head(2), total=4, title="orders: 4 rows", width=80, color=False)
    assert lines(text)[0].strip() == "orders: 4 rows"
    assert lines(text)[-1] == "  … 2 more rows"
    assert draw(orders.head(0), width=80, color=False).endswith("(no rows)")
    title = "/a/long/path/to/orders.csv: 4 rows × 3 columns"  # (A long title is wrapped)
    long = lines(draw(orders, title=title, width=30, color=False))
    assert long[:2] == ["/a/long/path/to/orders.csv: 4", "  rows × 3 columns"]
    assert long[2].startswith("┌") and all(len(line) <= 30 for line in long)


def test_stats_add_nulls_and_a_sparkline(orders):
    text = draw(orders, stats=summarize(orders), width=80, color=False)
    header = lines(text)[2]
    assert "str · 25% ∅" in header and "f64 · 25% ∅" in header
    assert "i64 │" in header  # (No nulls, no share)
    assert any(mark in lines(text)[3] for mark in "▁▂▃▄▅▆▇█")
    empty = orders.head(0)  # (No sparklines: no line for them)
    assert lines(draw(empty, stats=summarize(empty), width=80, color=False))[3].startswith("└")


def test_long_values_are_cut():
    text = draw(pl.DataFrame({"note": ["x" * 50]}), width=80, color=False)
    assert "x" * 31 + "…" in text and "x" * 32 not in text


def test_columns_that_dont_fit_are_listed():
    frame = pl.DataFrame({f"column_{i}": [i] for i in range(10)})
    text = draw(frame, width=60, color=False)
    assert all(len(line) <= 60 for line in lines(text))
    assert "column_0" in lines(text)[1] and "column_9" not in lines(text)[1]
    assert "more columns: column_4 (i64), column_5 (i64)" in text
    # (Even one column too wide to fit shows)
    assert "column_0" in draw(pl.DataFrame({"column_0": ["y" * 30]}), width=20, color=False)


def test_a_budget_shows_fewer_rows_then_fewer_columns():
    frame = pl.DataFrame({f"c{i}": list(range(200)) for i in range(6)})
    whole = draw(frame, width=200, color=False)
    trimmed = draw(frame, width=200, color=False, budget=400)
    assert estimate_tokens(trimmed) <= 400 < estimate_tokens(whole)
    shown = sum(line.startswith("│") for line in lines(trimmed)) - 2  # (Less the header)
    assert 0 < shown < 200
    assert f"… {200 - shown} more rows ({shown} shown, to stay under 400 tokens)" in trimmed
    narrow = draw(frame, width=200, color=False, budget=120)  # (No rows fit, nor all columns)
    assert estimate_tokens(narrow) <= 120
    assert "+ 3 more columns: c3 (i64), c4 (i64), c5 (i64)" in narrow
    assert "… 200 more rows (0 shown, to stay under 120 tokens)" in narrow
    assert draw(frame, width=200, color=False, budget=10**6) == whole


def test_no_columns():
    assert draw(pl.DataFrame(), title="empty", color=False) == "empty\n(no columns)"


def test_width_and_color_follow_the_output(monkeypatch):
    monkeypatch.setattr(text_table.sys.stdout, "isatty", lambda: False, raising=False)
    monkeypatch.delenv("COLUMNS", raising=False)
    assert text_table.output_width() == 120 and not text_table.use_color()
    monkeypatch.setenv("COLUMNS", "64")
    assert text_table.output_width() == 64
    monkeypatch.setenv("COLUMNS", "5")
    assert text_table.output_width() == 20
