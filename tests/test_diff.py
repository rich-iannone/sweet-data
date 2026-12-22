"""Tests for the diff engine (sweet.core.diff)."""

import datetime as dt
import json

import polars as pl
import pytest

from sweet.core.diff import OLD_PREFIX, STATUS, diff_frames, diff_step, example_text, old_column
from sweet.core.steps import Step
from sweet.core.view import ROW_ID


@pytest.fixture
def df():
    return pl.DataFrame({"id": [1, 2, 3, 4], "name": ["a", "b", "c", "d"], "v": [10, None, 30, 40]})


class TestKeyedDiff:
    def test_added_removed_changed(self):
        before = pl.DataFrame({"k": [1, 2, 3], "x": [1, 2, 3]})
        after = pl.DataFrame({"k": [2, 3, 4], "x": [2, 30, 4], "y": [0, 0, 0]})
        d = diff_frames(before, after, key="k")
        assert (d.rows_added, d.rows_removed, d.rows_changed, d.rows_unchanged) == (1, 1, 1, 1)
        assert (d.rows_before, d.rows_after) == (3, 3)
        assert d.added_columns == ["y"]
        assert d.changed_by_column == {"x": 1}
        assert d.summary() == "+1 row · −1 row · +1 col · 1 col changed (1 cell)"

    def test_frame_has_status_and_old_values(self):
        before = pl.DataFrame({"k": [1, 2], "x": [1, 2]})
        after = pl.DataFrame({"k": [1, 2], "x": [1, 20]})
        frame = diff_frames(before, after, key="k").frame.collect()
        assert frame[STATUS].to_list() == ["=", "~"]
        assert frame[old_column("x")].to_list() == [None, 2]
        assert frame["x"].to_list() == [1, 20]

    def test_removed_rows_show_before_values_in_before_order(self):
        before = pl.DataFrame({"k": [5, 3, 9], "x": ["e", "c", "i"]})
        after = pl.DataFrame({"k": [9, 7], "x": ["i", "g"]})
        frame = diff_frames(before, after, key="k").frame.collect()
        assert frame.select("k", "x", STATUS).rows() == [
            (5, "e", "-"),
            (3, "c", "-"),
            (9, "i", "="),
            (7, "g", "+"),
        ]

    def test_nulls_compare_equal(self):
        before = pl.DataFrame({"k": [1], "x": [None]}, schema={"k": pl.Int64, "x": pl.Int64})
        d = diff_frames(before, before, key="k")
        assert not d.has_changes

    def test_type_change_without_value_change(self):
        before = pl.DataFrame({"k": [1, 2], "x": [1, 2]})
        after = before.with_columns(pl.col("x").cast(pl.String))
        d = diff_frames(before, after, key="k")
        assert d.type_changes == {"x": ("Int64", "String")}
        assert d.changed_by_column == {"x": 0}
        assert d.has_changes

    def test_type_change_shows_the_new_type(self):
        before = pl.DataFrame({"k": [1, 2, 3], "d": ["2026-01-02", "bad", "2026-01-04"]})
        after = before.filter(pl.col("k") != 3).with_columns(pl.col("d").str.to_date(strict=False))
        frame = diff_frames(before, after, key="k").frame.collect()
        assert frame.schema["d"] == pl.Date
        # A removed row's value is read as the new type too
        assert frame["d"].to_list() == [dt.date(2026, 1, 2), None, dt.date(2026, 1, 4)]
        assert frame[old_column("d")].to_list() == [None, "bad", None]

    def test_type_change_between_types_that_dont_convert(self):
        before = pl.DataFrame({"k": [1, 2], "x": [[1], [2]]})
        after = before.filter(pl.col("k") == 1).with_columns(pl.lit(True).alias("x"))
        d = diff_frames(before, after, key="k")
        assert (d.rows_changed, d.rows_removed) == (1, 1)
        frame = d.frame.collect()
        assert frame.schema["x"] == pl.Boolean
        assert frame["x"].to_list() == [True, None]
        assert frame[old_column("x")].to_list() == [[1], None]

    def test_type_change_from_a_type_without_text(self):
        # Polars won't cast a duration to text, but only says so once it meets one
        before = pl.DataFrame({"k": [1, 2], "x": [dt.timedelta(1), None]})
        after = before.with_columns(pl.col("x").dt.total_days().cast(pl.String))
        d = diff_frames(before, after, key="k")
        assert (d.rows_changed, d.rows_unchanged) == (1, 1)
        assert d.frame.collect()["x"].to_list() == ["1", None]

    def test_composite_key(self):
        before = pl.DataFrame({"a": [1, 1], "b": ["x", "y"], "v": [1, 2]})
        after = pl.DataFrame({"a": [1, 1], "b": ["x", "y"], "v": [1, 3]})
        assert diff_frames(before, after, key=["a", "b"]).rows_changed == 1

    def test_missing_key(self):
        with pytest.raises(ValueError, match="not in both"):
            diff_frames(pl.DataFrame({"a": [1]}), pl.DataFrame({"b": [1]}), key="a")

    def test_a_key_that_repeats(self):
        """Matching by a key that repeats would pair every row of a value with every other
        (four rows each, East twice, said "rows: 6 → 6"), so it's an error, naming the
        value on the most rows. Rows with a missing key match nothing, so they're fine."""
        before = pl.DataFrame(
            {"region": ["East", "West", "East", None, None], "v": [1, 2, 3, 4, 5]}
        )
        after = pl.DataFrame({"region": ["East", "West", "North"], "v": [1, 2, 3]})
        with pytest.raises(
            ValueError, match=r"^Key region isn't unique in the first table: 'East' is on 2 rows$"
        ):
            diff_frames(before, after, key="region")
        with pytest.raises(ValueError, match="in the second table"):
            diff_frames(after, before.lazy(), key="region")
        d = diff_frames(
            after, after.with_columns(pl.lit(None, pl.String).alias("region")), key="region"
        )
        assert (d.rows_removed, d.rows_added) == (3, 3)
        pairs = pl.DataFrame({"a": [1, 1, 2, 2, 2], "b": ["x", "x", "y", "y", "y"]})
        with pytest.raises(
            ValueError, match=r"Key \(a, b\) isn't unique .*: \(2, 'y'\) is on 3 rows"
        ):
            diff_frames(pairs, pairs, key=["a", "b"])
        # (A step's rows can repeat a row id, as a join's matches do)
        lineage = pl.DataFrame({ROW_ID: [0, 1, 1], "v": [1, 2, 2]})
        assert diff_frames(lineage.head(2), lineage, key=[ROW_ID]).rows_after == 3

    def test_without_key_counts_only(self):
        d = diff_frames(pl.DataFrame({"a": [1, 2]}), pl.DataFrame({"a": [1]}))
        assert d.key is None and d.frame is None
        assert d.summary() == "−1 row"  # The same minus as when rows are matched
        assert d.has_changes

    def test_whole_rows_without_a_key(self):
        """Rows matched by their values: a changed row is one removed and one added, a row
        repeated is matched as often as both have it, and nulls match nulls."""
        before = pl.DataFrame({"id": [1, 2, 3, 4, 4], "x": ["a", None, "c", "d", "d"]})
        after = pl.DataFrame({"id": [1, 2, 3, 4, 5], "x": ["a", None, "C", "d", "e"]})
        d = diff_frames(before, after, whole_rows=True)
        assert d.whole_rows and d.key is None and d.has_changes
        assert (d.rows_added, d.rows_removed, d.rows_unchanged) == (2, 2, 3)
        assert d.summary() == "+2 rows · −2 rows"
        assert d.samples(1) == [{"status": "-", "row": 2, "values": {"id": 3, "x": "c"}}]
        assert example_text(d.samples(1)[0]) == "− row 3: id 3, x 'c'"
        assert diff_frames(before, before.lazy(), whole_rows=True).summary() == "no changes"
        reversed = diff_frames(before, before.reverse(), whole_rows=True)
        assert reversed.summary() == "rows reordered" and reversed.has_changes
        # (A row added at the start doesn't reorder the rest; a retyped column is matched
        # as the second table's type)
        grown = pl.concat([pl.DataFrame({"id": [0], "x": ["z"]}), before])
        d = diff_frames(before, grown.with_columns(pl.col("id").cast(pl.Float64)), whole_rows=True)
        assert d.summary() == "+1 row · 1 type change" and not d.reordered
        assert d.to_dict()["whole_rows"]

    def test_lazy_inputs(self):
        before = pl.LazyFrame({"k": [1, 2], "x": [1, 2]})
        after = pl.LazyFrame({"k": [1], "x": [5]})
        d = diff_frames(before, after, key="k")
        assert (d.rows_changed, d.rows_removed) == (1, 1)

    def test_temporal_values(self):
        before = pl.DataFrame({"k": [1], "d": [dt.date(2024, 1, 1)]})
        after = pl.DataFrame({"k": [1], "d": [dt.date(2024, 1, 2)]})
        assert diff_frames(before, after, key="k").changed_by_column == {"d": 1}

    def test_a_retyped_column_is_compared_by_value(self):
        """100 and 100.0 are the same number, and 10.5 isn't 10 (Float64 → Int64 would
        have read 10.5 as 10, if numbers weren't read both ways)."""
        before = pl.DataFrame({"k": [1, 2, 3], "v": [100, 10, 7]})
        after = pl.DataFrame({"k": [1, 2, 3], "v": [100.0, 10.5, None]})
        d = diff_frames(before, after, key="k")
        assert d.changed_by_column == {"v": 2}
        assert diff_frames(after, before, key="k").changed_by_column == {"v": 2}
        assert diff_frames(before, before.with_columns(pl.col("v").cast(pl.Float64)), key="k").rows_changed == 0
        parsed = pl.DataFrame({"k": [1, 2], "d": ["2024-01-01", "2024-01-02"]})
        dates = pl.DataFrame({"k": [1, 2], "d": [dt.date(2024, 1, 1), dt.date(2024, 1, 3)]})
        assert diff_frames(parsed, dates, key="k").changed_by_column == {"d": 1}
        unparsed = parsed.with_columns(pl.lit("n/a").alias("d"))
        assert diff_frames(unparsed, dates, key="k").changed_by_column == {"d": 2}

    def test_a_retyped_key_still_matches(self):
        before = pl.DataFrame({"id": [1, 2, 3], "v": [1, 2, 3]})
        after = pl.DataFrame({"id": ["1", "2", "4"], "v": [1, 5, 4]})
        d = diff_frames(before, after, key="id")
        assert (d.rows_changed, d.rows_removed, d.rows_added) == (1, 1, 1)
        with pytest.raises(ValueError, match="^Key id is Int64 in the first table and Struct"):
            diff_frames(before, pl.DataFrame({"id": [{"a": 1}], "v": [1]}), key="id")


class TestReports:
    def test_samples_and_json(self):
        before = pl.DataFrame({"k": [1, 2], "x": [1, 2]})
        after = pl.DataFrame({"k": [2, 3], "x": [20, 3]})
        d = diff_frames(before, after, key="k")
        samples = d.samples(10)
        assert {s["status"] for s in samples} == {"-", "~", "+"}
        changed = next(s for s in samples if s["status"] == "~")
        assert changed == {"status": "~", "key": {"k": 2}, "changes": {"x": {"from": 2, "to": 20}}}
        data = json.loads(d.to_json(sample=2))
        assert data["rows"]["added"] == 1 and len(data["samples"]) == 2

    def test_markdown(self):
        d = diff_frames(
            pl.DataFrame({"k": [1], "x": [1]}), pl.DataFrame({"k": [1], "x": [2]}), key="k"
        )
        md = d.to_markdown()
        assert md.startswith("**Diff:** 1 col changed (1 cell)")
        assert "| x | 1 |" in md
        assert md.endswith("Examples:\n\n- `~ k 1: x 1 → 2`")


class TestStepDiffs:
    @pytest.mark.parametrize(
        "step,summary",
        [
            (Step("filter", {"sql": "v > 15"}), "−2 rows"),
            (Step("mutate", {"column": "v", "sql": "v * 2"}), "1 col changed (3 cells)"),
            (
                Step("edit_cell", {"row": 1, "column": "name", "value": "B"}),
                "1 col changed (1 cell)",
            ),
            (Step("sort", {"columns": ["v"], "descending": True}), "rows reordered"),
            (Step("select", {"columns": ["name"]}), "−2 cols"),
            (Step("insert_row", {"values": {"id": 9}}), "+1 row"),
            (Step("delete_rows", {"rows": [0]}), "−1 row"),
            (Step("mutate", {"column": "w", "sql": "v + 1"}), "+1 col"),
            (Step("rename", {"mapping": {"name": "label"}}), "+1 col · −1 col"),
        ],
        ids=lambda x: x.label if isinstance(x, Step) else "",
    )
    def test_summaries(self, df, step, summary):
        assert diff_step(df, step).summary() == summary

    def test_aggregation_falls_back_to_counts(self, df):
        d = diff_step(df, Step("sql", {"query": "SELECT count(*) AS n FROM df"}))
        assert d.key is None
        assert d.rows_before == 4 and d.rows_after == 1

    def test_lineage_key_hidden_from_display_columns(self, df):
        d = diff_step(df, Step("filter", {"sql": "v > 15"}))
        assert d.key == [ROW_ID]
        cols = d.frame.collect_schema().names()
        assert cols[:4] == [ROW_ID, "id", "name", "v"]
        assert all(c.startswith("__sweet_") for c in cols if c not in ("id", "name", "v"))
        assert any(c.startswith(OLD_PREFIX) for c in cols)

    def test_sorted_preview_uses_after_order(self, df):
        frame = diff_step(df, Step("sort", {"columns": ["id"], "descending": True})).frame.collect()
        assert frame["id"].to_list() == [4, 3, 2, 1]

    def test_lazy_step_diff(self, df):
        d = diff_step(df.lazy(), Step("filter", {"sql": "v > 15"}))
        assert d.rows_removed == 2
