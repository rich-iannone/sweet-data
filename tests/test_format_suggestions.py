"""Tests for the formats Sweet suggests for a table's columns (sweet.core.format_suggestions),
from their types, their names, and their values."""

import datetime as dt

import polars as pl
import pytest

from sweet.core.format_suggestions import suggest_formats, words
from sweet.core.table_steps import TableStep
from sweet.core.text_form import parse_step, step_line


def suggested(frame: pl.DataFrame, *lines: str) -> dict[str, str]:
    """Each column's suggested format, as its line."""
    steps = [parse_step(line, frame.schema) for line in lines]
    return {f.column: step_line(f.step) for f in suggest_formats(frame, steps)}


def test_a_name_in_words():
    assert words("revenueUSD") == ["revenue", "usd"]
    assert words("Total_Sales 2024") == ["total", "sales", "2024"]
    assert words("store-id") == ["store", "id"]


def test_formats_from_the_columns_types():
    frame = pl.DataFrame({
        "day": [dt.date(2024, 1, 1), None],
        "when": [dt.datetime(2024, 1, 1, 12, 30), None],
        "at": [dt.time(9, 15), None],
        "took": [dt.timedelta(minutes=5), None],
        "open": [True, False],
        "site": ["https://posit.co", None],
        "contact": ["a@b.com", "c@d.org"],
        "trend": [[1, 2, 3], [3, 1]],
        "name": ["East", "West"],
    })
    assert suggested(frame) == {
        "day": "format day date yMMMd",
        "when": "format when datetime yMMMd Hm",
        "at": "format at time Hm",
        "took": "format took duration",
        "open": "format open boolean check-mark",
        "site": "format site url",
        "contact": "format contact email",
        "trend": "format trend nanoplot",
    }


@pytest.mark.parametrize(
    ("name", "values", "line"),
    [
        ("revenue", [1200.5, 980.0], "currency"),
        ("revenueUSD", [1200.5, 980.0], "currency USD"),
        ("price_eur", [3, 4], "currency EUR"),
        ("share", [0.2, 0.45], "percent decimals 1"),
        ("share", [2.5, 4.0], None),  # (Not fractions: not a share, then)
        ("growth_pct", [0.125, -0.03], "percent decimals 1"),
        ("growth_pct", [12.5, -3.0], "percent decimals 1 unscaled"),
        ("pct_done", [40, 100], "percent decimals 0 unscaled"),
        ("wait_mins", [5, 30], "duration minutes"),
        ("size_bytes", [1024, 2_048_000], "bytes"),
        ("visitors", [12000, 950], "integer"),
        ("visitors", [12, 950], None),  # (Whole numbers under 1,000 are best as they are)
        ("weight", [12.345, 1.2], "number"),
        ("weight", [12.5, 1.25], None),
        ("distance", [1500.5, 20.0], "number"),
        ("store_id", [1001, 1002], None),  # (A number that's a name)
        ("year", [2024, 2025], None),
        ("season", [2019, 2024], None),  # (Years, most likely)
        ("zip", [10001, 94103], None),
    ],
)
def test_formats_of_numbers_from_their_names_and_values(name, values, line):
    frame = pl.DataFrame({name: values})
    assert suggested(frame).get(name) == (f"format {name} {line}" if line else None)


def test_columns_the_table_has_a_format_for_or_names_rows_by_are_left_alone():
    frame = pl.DataFrame({
        "region": ["East", "West"],
        "revenue": [1200.5, 980.0],
        "cost": [400.0, 300.0],
        "day": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)],
        "fee": [None, None],
    }, schema_overrides={"fee": pl.Float64})
    assert suggested(frame, "format revenue number", "hide cost", "stub day") == {}
    # (A step that's off doesn't count)
    steps = [TableStep("format", {"columns": ["revenue"], "as": "number"}, enabled=False)]
    assert [f.column for f in suggest_formats(frame, steps)] == ["revenue", "cost", "day"]


def test_why_each_is_suggested():
    frame = pl.DataFrame({"revenue": [1.0], "day": [dt.date(2024, 1, 1)]})
    assert [f.why for f in suggest_formats(frame, [])] == ["money, by its name", "dates"]


def test_a_table_that_fails_still_gets_its_formats():
    frame = pl.DataFrame({"revenue": [1200.5, 980.0]})
    steps = [TableStep("gt", {"code": "gt.no_such_method()"})]
    assert [f.column for f in suggest_formats(frame, steps)] == ["revenue"]
