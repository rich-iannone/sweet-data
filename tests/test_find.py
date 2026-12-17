"""Tests for sweet.core.find: matching cells, counting matches, and the next match."""

import datetime as dt

import polars as pl
import pytest

from sweet.core.find import count_matches, match_expr, matches_in, next_match
from sweet.core.steps import Step, StepError


@pytest.fixture
def frame():
    return pl.DataFrame(
        {
            "name": ["Alice", "bob", "Ali", None, "Pascal"],
            "n": [10, 1, 210, 3, None],
            "on": [dt.date(2026, 1, 10), None, dt.date(2026, 1, 2), None, dt.date(2026, 1, 10)],
            "tags": [["a"], [], ["b"], None, ["al"]],
        }
    )


def exprs_for(frame, query, columns=None, **kw):
    columns = columns or frame.columns
    found = {c: match_expr(c, frame.schema[c], query, **kw) for c in columns}
    return {c: e for c, e in found.items() if e is not None}


def test_text_matches_within_cells_of_any_type(frame):
    exprs = exprs_for(frame, "al")
    assert "tags" not in exprs  # Lists aren't searched
    assert matches_in(frame, exprs) == {"name": {0, 2, 4}, "n": set(), "on": set()}
    assert matches_in(frame, exprs_for(frame, "10")) == {
        "name": set(),
        "n": {0, 2},
        "on": {0, 4},
    }
    case = exprs_for(frame, "al", ignore_case=False)
    assert matches_in(frame, case)["name"] == {4}


def test_regex_and_whole_cell_matches(frame):
    regex = exprs_for(frame, r"^\w{3}$", match="regex")
    assert matches_in(frame, regex) == {"name": {1, 2}, "n": {2}, "on": set()}
    cell = exprs_for(frame, "ALI", match="cell")
    assert matches_in(frame, cell)["name"] == {2}
    assert "n" not in cell and "on" not in cell  # "ALI" can't be a number or a date
    assert matches_in(frame, exprs_for(frame, "1", match="cell"))["n"] == {1}
    assert matches_in(frame, exprs_for(frame, "2026-01-10", match="cell"))["on"] == {0, 4}


def test_bad_regex_and_empty_queries():
    with pytest.raises(StepError, match="Invalid regular expression: unclosed group"):
        match_expr("name", pl.String, "(a", match="regex")
    assert match_expr("name", pl.String, "") is None
    with pytest.raises(StepError, match="match must be"):
        match_expr("name", pl.String, "a", match="glob")


def test_count_matches_and_which_one(frame):
    exprs = exprs_for(frame, "1")  # n: 10, 1, 210; on: 2026-01-10 (x2) and 2026-01-02
    columns = frame.columns
    assert count_matches(frame.lazy(), exprs, columns) == (6, None)
    assert count_matches(frame.lazy(), exprs, columns, at=(0, 1)) == (6, 1)
    assert count_matches(frame.lazy(), exprs, columns, at=(0, 2)) == (6, 2)
    assert count_matches(frame.lazy(), exprs, columns, at=(2, 2)) == (6, 5)
    assert count_matches(frame.lazy(), exprs, columns, at=(4, 2)) == (6, 6)
    assert count_matches(frame.lazy(), exprs, columns, at=(0, 0)) == (6, None)  # Not a match
    assert count_matches(frame.lazy(), {}, columns, at=(0, 0)) == (0, None)


def test_next_match_in_reading_order_wrapping(frame):
    exprs = exprs_for(frame, "1")
    lazy, columns = frame.lazy(), frame.columns
    assert next_match(lazy, exprs, columns, (0, 0)) == (0, 1)
    assert next_match(lazy, exprs, columns, (0, 1)) == (0, 2)
    assert next_match(lazy, exprs, columns, (0, 2)) == (1, 1)
    assert next_match(lazy, exprs, columns, (4, 2)) == (0, 1)  # Wraps to the top
    assert next_match(lazy, exprs, columns, (0, 1), backwards=True) == (4, 2)  # And bottom
    assert next_match(lazy, exprs, columns, (2, 2), backwards=True) == (2, 1)
    assert next_match(lazy, exprs, columns, (2, 1), backwards=True) == (1, 1)
    assert next_match(lazy, exprs, columns, (0, 1), inclusive=True) == (0, 1)
    assert next_match(lazy, exprs, columns, (3, 0)) == (4, 2)  # From a row with no match
    assert next_match(lazy, exprs_for(frame, "zzz"), columns, (0, 0)) is None


def test_searched_columns_keep_their_place_among_all(frame):
    exprs = exprs_for(frame, "1", columns=["on"])
    assert next_match(frame.lazy(), exprs, frame.columns, (0, 0)) == (0, 2)
    assert count_matches(frame.lazy(), exprs, frame.columns, at=(4, 2)) == (3, 3)


@pytest.mark.parametrize(
    "params",
    [
        {"find": "al", "replace": "AL", "ignore_case": True},
        {"find": "al", "replace": "AL"},
        {"find": r"^\w{3}$", "replace": "x", "match": "regex", "ignore_case": True},
        {"find": "ali", "replace": "x", "match": "cell", "ignore_case": True},
    ],
)
def test_replace_changes_what_find_finds(frame, params):
    match, ignore_case = params.get("match", "text"), params.get("ignore_case", False)
    found = matches_in(
        frame, exprs_for(frame, params["find"], ["name"], match=match, ignore_case=ignore_case)
    )
    after = Step("replace", {"columns": ["name"], **params}).apply(frame)
    changed = {i for i, (a, b) in enumerate(zip(frame["name"], after["name"])) if a != b}
    assert changed == found["name"]
