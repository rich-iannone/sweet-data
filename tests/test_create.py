"""Tests for making sheets (sweet.core.create) and the pipelines that keep their data."""

import datetime as dt
import re

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sweet.core.create import (
    MAX_CELLS,
    inline_code,
    inline_source,
    inline_sql,
    make_frame,
    parse_columns,
    read_inline,
)
from sweet.core.pipeline import Pipeline
from sweet.core.steps import Step, StepError
from sweet.core.workspace import Workspace


def errors(**kw) -> str:
    with pytest.raises(ValueError) as e:
        make_frame(**kw)
    return str(e.value)


class TestColumns:
    def test_names_and_types(self):
        specs = parse_columns(["region", "revenue: Int64", " closed : date "])
        assert specs == {"region": None, "revenue": pl.Int64(), "closed": pl.Date()}
        assert parse_columns({"a": "Float64", "b": None}) == {"a": pl.Float64(), "b": None}
        # (The type is after the last colon, so a name may have one)
        assert parse_columns(["time: start: Time"]) == {"time: start": pl.Time()}

    @pytest.mark.parametrize(
        "columns,message",
        [
            ("region", 'columns is a list, like ["region", "revenue: Int64"]'),
            (["a", " a "], "The column 'a' is named twice"),
            ([": Int64"], "A column needs a name"),
            (["a: number"], "Unknown type 'number' for 'a': use String, Int64, Float64,"),
            (["a: Categorical"], "A made sheet's columns are String, Int64, Float64, Boolean,"),
            (["a: List(Int64)"], "not List(Int64) for 'a'"),
            ([1], "A column is a name, or \"name: type\", not 1"),
        ],
    )
    def test_errors(self, columns, message):
        with pytest.raises(ValueError, match=re.escape(message)):
            parse_columns(columns)

    def test_columns_alone_make_an_empty_sheet(self):
        frame = make_frame(columns=["region", "revenue: Int64"])
        assert frame.height == 0 and frame.schema == {"region": pl.String, "revenue": pl.Int64}
        assert errors() == "A sheet needs columns: give rows, csv, or column names"


class TestRows:
    def test_objects(self):
        frame = make_frame(
            rows=[
                {"region": "East", "revenue": 120, "closed": "2026-01-31"},
                {"region": "West", "share": 0.5, "revenue": None, "won": True},
            ]
        )
        # Columns in the order the rows first use them; a missing key is null
        assert frame.columns == ["region", "revenue", "closed", "share", "won"]
        assert frame.schema == {
            "region": pl.String,
            "revenue": pl.Int64,
            "closed": pl.Date,  # (Text that's all ISO dates)
            "share": pl.Float64,
            "won": pl.Boolean,
        }
        assert frame.row(0) == ("East", 120, dt.date(2026, 1, 31), None, None)

    def test_kinds(self):
        frame = make_frame(rows=[{"n": 1, "t": "007", "d": "2026-01-31"}, {"n": 2.5, "d": "soon"}])
        assert frame.schema == {"n": pl.Float64, "t": pl.String, "d": pl.String}
        assert frame["n"].to_list() == [1.0, 2.5] and frame["t"].to_list() == ["007", None]

    def test_columns_type_the_objects(self):
        frame = make_frame(
            rows=[{"code": 7, "at": "2026-01-31 14:30"}], columns=["code: String", "at: Datetime"]
        )
        assert frame.row(0) == ("7", dt.datetime(2026, 1, 31, 14, 30))
        assert errors(rows=[{"a": 1}], columns=["b: Int64"]) == (
            "columns names 'b', which the rows don't have (they have 'a')"
        )

    def test_lists(self):
        frame = make_frame(
            rows=[["East", 120], ["West"]], columns=["region", "revenue: Float64"]
        )
        assert frame.rows() == [("East", 120.0), ("West", None)]  # (A short row is padded)
        assert errors(rows=[["East", 1, 2]], columns=["region", "n"]) == (
            "Row 1 has 3 values, but there are 2 columns ('region', 'n')"
        )
        assert errors(rows=[["East"]]).startswith("Rows given as lists need names: give columns")
        assert errors(rows=[["East"], {"a": 1}]) == (
            "Rows are all objects ({column: value}) or all lists of values"
        )

    def test_values_that_dont_fit(self):
        assert errors(rows=[{"a": 1}, {"a": "x"}]) == (
            "'a' mixes numbers and text (1 in row 1, \"x\" in row 2): give it one kind of value "
            '(null for a missing one), or a type in columns, like "a: String"'
        )
        assert errors(rows=[{"a": True}, {"a": 2}]).startswith("'a' mixes true/false and numbers")
        assert errors(rows=[{"a": [1]}]) == (
            "'a' has [1] in row 1: a cell holds one value (text, a number, true/false, or null)"
        )
        assert errors(rows=[{"a": 2**70}]) == (
            "'a' has a number too big for Int64: give it type String"
        )
        assert errors(rows=[{"a": "x"}], columns=["a: Int64"]).startswith(
            "'x' isn't a valid Int64"
        )
        message = errors(rows=[{"a": "next Tuesday"}], columns=["a: Date"])
        assert message.endswith(": write it like 2026-01-31")
        assert errors(rows=[{"a": 1}], csv="a\n1") == "Give rows or csv, not both"

    def test_size(self):
        assert make_frame(rows=[[i] for i in range(MAX_CELLS)], columns=["n"]).height == MAX_CELLS
        assert errors(rows=[[i] for i in range(MAX_CELLS + 1)], columns=["n"]) == (
            "That's 10,001 cells (10,001 rows × 1 column), and a made sheet holds up to 10,000: "
            "write the data to a file and open it instead"
        )


class TestCSV:
    def test_read_as_a_paste_is(self):
        frame = make_frame(csv='region, revenue,code,on\nEast,"1,234" ,007,true\n\nWest,,012,false\n')
        assert frame.schema == {
            "region": pl.String,
            "revenue": pl.Int64,
            "code": pl.String,  # (Leading zeros: a code, not a number)
            "on": pl.Boolean,
        }
        assert frame.rows() == [("East", 1234, "007", True), ("West", None, "012", False)]

    def test_quoted_values_and_tabs(self):
        frame = make_frame(csv='name,amount\n"Smith, Ann","1,234"\n')
        assert frame.row(0) == ("Smith, Ann", 1234)
        assert make_frame(csv="a\tb\n1,5\t2026-01-31\n").row(0) == ("1,5", dt.date(2026, 1, 31))

    def test_types_and_names(self):
        frame = make_frame(csv="region,revenue\nEast,120", columns=["revenue: Float64"])
        assert frame.schema == {"region": pl.String, "revenue": pl.Float64}
        assert make_frame(csv="East,120", header=False).columns == ["column_1", "column_2"]
        frame = make_frame(csv="East,120", columns=["region", "revenue"], header=False)
        assert frame.rows() == [("East", 120)]
        # A header with blanks or repeats is named as a paste's is
        assert make_frame(csv="a,,a\n1,2,3").columns == ["a", "column_2", "a_2"]

    def test_errors(self):
        assert errors(csv="a,b\n1,2,3") == (
            "Row 1 (1,2,3) has 3 values, but the header names 2 columns: quote a value with a "
            'comma in it ("1,234")'
        )
        assert errors(csv="  \n") == "The CSV is empty"
        assert errors(csv="a\n1", columns=["b: Int64"]) == (
            "columns names 'b', which the CSV's header doesn't (it has 'a')"
        )
        assert errors(csv="a\nx", columns=["a: Int64"]).startswith("'x' isn't a valid Int64")


class TestInlineSource:
    @pytest.fixture
    def frame(self):
        return pl.DataFrame(
            {
                "region": ["East", 'Wes"t, \'1\'', None, "Ünï\ncode"],
                "n": [1, None, -3, 2**40],
                "x": [1.5, float("inf"), None, -0.0],
                "ok": [True, False, None, True],
                "day": [dt.date(2026, 1, 31), None, dt.date(1999, 12, 31), dt.date(2026, 2, 1)],
                "at": [dt.datetime(2026, 1, 31, 14, 30, 5), None, None, None],
                "t": [dt.time(14, 30), None, None, dt.time(0, 0, 1)],
            }
        )

    def test_round_trip(self, frame):
        source = inline_source(frame)
        assert set(source) == {"data", "format"} and source["format"] == "csv"
        schema = {c: str(t) for c, t in frame.schema.items()}
        assert_frame_equal(read_inline(source, schema), frame)

    def test_not_kept(self):
        assert inline_source(pl.DataFrame()) is None
        assert inline_source(pl.DataFrame({"a": [[1]]})) is None
        assert inline_source(pl.DataFrame({"a": range(MAX_CELLS + 1)})) is None
        tz = pl.DataFrame({"a": [dt.datetime(2026, 1, 1)]}).with_columns(
            pl.col("a").dt.replace_time_zone("UTC")
        )
        assert inline_source(tz) is None
        with pytest.raises(StepError, match="inline data is CSV text"):
            read_inline({"data": "{}", "format": "json"}, None)

    def test_pipeline_yaml_replays(self, frame, tmp_path):
        ws = Workspace()
        name = ws.make_sheet(frame)
        assert name == "untitled" and ws.current_sheet_name == "untitled"
        assert ws.make_sheet(frame) == "untitled_2"
        ws.apply_step(Step("filter", {"sql": "n IS NOT NULL"}))
        path = ws.pipeline("untitled_2").save(tmp_path / "made.sweet.yaml")
        assert "data: |" in path.read_text()  # (Kept readable, as a block of CSV)
        replayed = Pipeline.load(path).run()
        assert_frame_equal(replayed, frame.filter(pl.col("n").is_not_null()))

    def test_polars_code(self, frame):
        source = inline_source(frame)
        schema = {c: str(t) for c, t in frame.schema.items()}
        imports, lines = inline_code(source, schema, "df")
        assert imports == ["import datetime"]
        assert all(len(line) <= 88 for line in lines)
        scope: dict = {}
        exec("\n".join(["import polars as pl", *imports, *lines]), scope)
        assert_frame_equal(scope["df"], frame)

    def test_sql(self, frame):
        schema = {c: str(t) for c, t in frame.schema.items()}
        sql = inline_sql(inline_source(frame), schema)
        assert_frame_equal(duckdb.sql(sql).pl(), frame)
        empty = make_frame(columns=["a: Int64", "b: Date"])
        sql = inline_sql(inline_source(empty), {"a": "Int64", "b": "Date"})
        assert_frame_equal(duckdb.sql(sql).pl(), empty)

    def test_exports(self, tmp_path):
        ws = Workspace()
        ws.make_sheet(make_frame(csv="region,revenue\nEast,120\nWest,95\nNorth,80"), "sales")
        ws.apply_step(Step("filter", {"sql": "revenue > 90"}))
        pipeline = ws.pipeline()
        expected = pl.DataFrame({"region": ["East", "West"], "revenue": [120, 95]})

        scope: dict = {}
        exec(pipeline.to_polars_script(), scope)
        assert_frame_equal(scope["df"], expected)
        assert_frame_equal(duckdb.sql(pipeline.to_sql()).pl(), expected)
        assert '"region": ["East", "West", "North"],' in pipeline.to_marimo()
        assert "{{ source(" in pipeline.to_dbt()  # (dbt reads its own tables)
        # An empty sheet's columns, typed, replay too
        ws.make_sheet(make_frame(columns=["a: Date"]), "empty")
        assert Pipeline.from_yaml(ws.pipeline("empty").to_yaml()).run().schema == {"a": pl.Date}
