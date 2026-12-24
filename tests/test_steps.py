"""Tests for sweet.core.steps, sweet.core.pipeline, and sweet.core.registry."""

import datetime as dt

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sweet.core.diff import diff_step
from sweet.core.pipeline import Pipeline
from sweet.core.registry import Registry
from sweet.core.steps import (
    STEP_TYPES,
    NotExportable,
    Step,
    StepError,
    StepType,
    aggregate_sql,
    eval_polars_expr,
    float_literals,
    parse_dtype,
    rows_filter_step,
    sql_holds,
    step_type,
    text_formats,
    typed_value,
)


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie", "Diana"],
            "age": [30, 25, 35, 28],
            "city": ["NYC", "LA", "NYC", "Chicago"],
            "revenue": [100.0, -5.0, 250.0, 80.0],
        }
    )


def run_code(code: str, df: pl.DataFrame) -> pl.DataFrame:
    """Execute a step's Polars rendering against `df`."""
    namespace = {"pl": pl, "df": df, "duckdb": duckdb}
    return eval(code, namespace)


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------


class TestRegistry:
    def test_register_and_get(self):
        reg = Registry("thing")
        reg.register("a", 1)
        assert reg.get("a") == 1
        assert "a" in reg
        assert reg.names() == ["a"]

    def test_decorator(self):
        reg = Registry("thing")

        @reg.register("f")
        def f():
            return 42

        assert reg.get("f")() == 42

    def test_duplicate_rejected_unless_replace(self):
        reg = Registry("thing")
        reg.register("a", 1)
        with pytest.raises(ValueError, match="already registered"):
            reg.register("a", 2)
        reg.register("a", 2, replace=True)
        assert reg.get("a") == 2

    def test_unknown_lists_known(self):
        reg = Registry("thing")
        reg.register("a", 1)
        with pytest.raises(KeyError, match="Known: a"):
            reg.get("zzz")

    def test_builtin_step_types_registered(self):
        for kind in [
            "filter", "sort", "select", "drop", "rename", "move", "cast", "fill",
            "mutate", "edit_cell", "insert_row", "delete_rows", "dedupe", "polars", "sql",
            "replace", "edit_cells", "aggregate", "pivot", "unpivot", "split", "combine", "bin",
            "slice", "sample", "concat", "count",
        ]:  # fmt: skip
            assert kind in STEP_TYPES


# -----------------------------------------------------------------------------
# Individual step types: apply + Polars rendering agree
# -----------------------------------------------------------------------------

POLARS_CASES = [
    Step("filter", {"expr": "pl.col('age') > 26"}),
    Step("filter", {"sql": "age > 26 AND city = 'NYC'"}),
    Step("sort", {"columns": ["age"], "descending": True}),
    Step("select", {"columns": ["name", "age"]}),
    Step("drop", {"columns": ["city"]}),
    Step("rename", {"mapping": {"name": "full_name"}}),
    Step("move", {"columns": ["city"], "to": "first"}),
    Step("move", {"columns": ["name", "age"], "to": "last"}),
    Step("move", {"columns": ["revenue"], "after": "name"}),
    Step("move", {"columns": ["name", "city"], "before": "revenue"}),
    Step("cast", {"columns": {"age": "float"}}),
    Step("cast", {"columns": {"age": "str"}, "strict": False}),
    Step("dedupe", {"columns": ["city"], "keep": "last"}),
    Step("mutate", {"column": "double_age", "expr": "pl.col('age') * 2"}),
    Step("mutate", {"column": "age", "sql": "age + 1"}),
    Step("edit_cell", {"row": 1, "column": "age", "value": 99, "dtype": "Int64"}),
    Step("edit_cell", {"row": 0, "column": "city", "value": None}),
    Step("insert_row", {"values": {"name": "Eve", "age": 40}}),
    Step("insert_row", {"values": {"name": "Zed"}, "index": 1}),
    Step("delete_rows", {"rows": [0, 2]}),
    Step("replace", {"columns": ["city"], "find": "NY", "replace": "New York"}),
    Step(
        "replace", {"columns": ["name", "city"], "find": "a", "replace": "$0", "ignore_case": True}
    ),
    Step(
        "replace",
        {"columns": ["name"], "find": r"^(\w)(\w+)$", "replace": "$2-$1", "match": "regex"},
    ),
    Step("replace", {"columns": ["city"], "find": "N", "replace": None}),
    Step(
        "replace",
        {
            "columns": ["city"],
            "find": "nyc",
            "replace": "Big Apple",
            "match": "cell",
            "ignore_case": True,
            "dtypes": {"city": "String"},
        },
    ),
    Step(
        "replace",
        {
            "columns": ["age"],
            "find": "25",
            "replace": "26",
            "match": "cell",
            "dtypes": {"age": "Int64"},
        },
    ),
    Step("replace", {"columns": ["age"], "find": "25", "replace": "", "match": "cell"}),
    Step(
        "edit_cells",
        {
            "columns": ["age", "city"],
            "rows": [3, 1],
            "values": [["40", "Boston"], [41, None]],
            "dtypes": ["Int64", "String"],
        },
    ),
    Step(
        "edit_cells", {"columns": ["revenue"], "rows": [0, 2], "value": None, "dtypes": ["Float64"]}
    ),
    Step("edit_cells", {"columns": ["name", "city"], "rows": [0, 1], "value": "X"}),
    Step("edit_cells", {"columns": ["age"], "rows": [2], "values": [["50"]]}),
    Step(
        "edit_cells",
        {
            "columns": ["name", "age"],
            "rows": [None, None],
            "values": [["Eve", "40"], ["Fay", ""]],
            "dtypes": ["String", "Int64"],
        },
    ),
    Step(
        "edit_cells",
        {"columns": ["age"], "rows": [2, None], "values": [["1"], [" 2 "]], "dtypes": ["Int64"]},
    ),
    Step("polars", {"code": "df.head(2)"}),
    Step("sql", {"query": "SELECT name, age * 10 AS a10 FROM df ORDER BY name"}),
]


@pytest.mark.parametrize("step", POLARS_CASES, ids=lambda s: s.label)
def test_polars_rendering_matches_apply(step, df):
    expected = step.apply(df)
    actual = run_code(step.to_polars(), df)
    assert_frame_equal(actual, expected)


def run_statements(code: str, df: pl.DataFrame) -> pl.DataFrame:
    """Execute a step's Polars statements (as an exported script has them) against `df`."""
    namespace = {"pl": pl, "df": df, "duckdb": duckdb}
    exec(code, namespace)
    return namespace["df"]


@pytest.mark.parametrize("step", POLARS_CASES, ids=lambda s: s.label)
def test_polars_statements_match_apply(step, df):
    assert_frame_equal(run_statements(step.to_polars_statements(), df), step.apply(df))


@pytest.fixture
def gaps():
    """A frame with nulls to fill, and text to read as other types."""
    return pl.DataFrame(
        {
            "k": [3, 1, 2, 5, 4],
            "x": [None, 1, None, None, 4],
            "s": ["a", None, "c", None, None],
            "when": [dt.date(2026, 1, 2), None, None, dt.date(2026, 1, 5), None],
            "ok": [True, None, False, None, None],
            "d": ["2026-01-02", None, "2026-01-03", "2026-01-05", "bad"],
            "b": [" Yes", "no", None, "1", "maybe"],
        }
    )


FILL_CASES = [
    Step("fill", {"columns": ["x"], "value": 0, "dtype": "Int64"}),
    Step("fill", {"columns": ["s"], "value": "?", "dtype": "String"}),
    Step("fill", {"columns": ["when"], "value": "2026-01-01", "dtype": "Date"}),
    Step("fill", {"columns": ["ok"], "value": True, "dtype": "Boolean"}),
    Step("fill", {"columns": ["x", "s"], "value": "7"}),  # Read as each column's type
    Step("fill", {"columns": ["x", "s"], "strategy": "down"}),
    Step("fill", {"columns": ["x"], "strategy": "up"}),
    Step("fill", {"columns": ["x"], "strategy": "down", "order_by": ["k"], "descending": True}),
    Step("cast", {"columns": {"d": "Date"}, "strict": False}),
    Step("cast", {"columns": {"d": "Datetime(time_unit='ms')"}, "strict": False}),
    Step("cast", {"columns": {"b": "Boolean"}, "strict": False}),
    Step("cast", {"columns": {"when": "String"}}),
    Step("edit_cell", {"row": 1, "column": "when", "value": "2027-03-04", "dtype": "Date"}),
    Step("edit_cell", {"row": 1, "column": "ok", "value": True, "dtype": "Boolean"}),
    Step("edit_cell", {"row": 0, "column": "x", "value": None, "dtype": "Int64"}),
    Step(
        "edit_cells",
        {
            "columns": ["when", "ok"],
            "rows": [1, 2],
            "values": [["2027-01-01", "yes"], ["", "false"]],
            "dtypes": ["Date", "Boolean"],
        },
    ),
    Step(
        "edit_cells",
        {"columns": ["when"], "rows": [0, None], "value": " 2027-05-06", "dtypes": ["Date"]},
    ),
    Step(
        "edit_cells",
        {"columns": ["x", "s"], "rows": [4], "value": "", "dtypes": ["Int64", "String"]},
    ),
    Step(
        "replace",
        {
            "columns": ["when"],
            "find": "2026-01-02",
            "replace": "2026-02-01",
            "match": "cell",
            "dtypes": {"when": "Date"},
        },
    ),
    Step(
        "replace",
        {
            "columns": ["ok"],
            "find": "true",
            "replace": "no",
            "match": "cell",
            "dtypes": {"ok": "Boolean"},
        },
    ),
    Step("replace", {"columns": ["x", "k"], "find": "1", "replace": "10", "match": "cell"}),
    Step(
        "replace",
        {"columns": ["d"], "find": r"(\d+)-(\d+)-(\d+)", "replace": "$3/$2/$1", "match": "regex"},
    ),
    Step("replace", {"columns": ["s", "b"], "find": "A", "replace": None, "ignore_case": True}),
]


@pytest.mark.parametrize("step", FILL_CASES, ids=lambda s: s.label)
def test_polars_rendering_matches_apply_with_nulls_and_text(step, gaps):
    expected = step.apply(gaps)
    assert_frame_equal(run_code(step.to_polars(), gaps), expected)
    assert_frame_equal(run_statements(step.to_polars_statements(), gaps), expected)


def test_edit_datetime_cells_with_their_full_type():
    df = pl.DataFrame({"at": [dt.datetime(2026, 1, 1, 9, 30), None]})
    step = Step(
        "edit_cells",
        {
            "columns": ["at"],
            "rows": [1, None],
            "values": [["2026-02-03 04:05"], ["2026-02-04"]],
            "dtypes": [str(df.schema["at"])],
        },
    )
    out = step.apply(df)
    assert out["at"].to_list()[1:] == [dt.datetime(2026, 2, 3, 4, 5), dt.datetime(2026, 2, 4)]
    assert_frame_equal(run_code(step.to_polars(), df), out)


def test_edit_datetime_cell_with_its_full_type():
    df = pl.DataFrame({"at": [dt.datetime(2026, 1, 1, 9, 30)]})
    step = Step(
        "edit_cell",
        {
            "row": 0,
            "column": "at",
            "value": "2026-02-03 04:05",
            "dtype": str(df.schema["at"]),  # "Datetime(time_unit='us', time_zone=None)"
        },
    )
    assert step.apply(df)["at"][0] == dt.datetime(2026, 2, 3, 4, 5)
    assert_frame_equal(run_code(step.to_polars(), df), step.apply(df))


SQL_CASES = [
    Step("filter", {"sql": "age > 26"}),
    Step("sort", {"columns": ["age", "name"], "descending": [True, False]}),
    Step("select", {"columns": ["name", "age"]}),
    Step("drop", {"columns": ["city"]}),
    Step("rename", {"mapping": {"name": "full_name"}}),
    Step("move", {"columns": ["city"], "to": "first"}),
    Step("move", {"columns": ["name", "age"], "to": "last"}),
    Step("move", {"columns": ["revenue"], "after": "name"}),
    Step("move", {"columns": ["name", "city"], "before": "revenue"}),
    Step("cast", {"columns": {"age": "Float64"}}),
    Step("mutate", {"column": "double_age", "sql": "age * 2"}),
    Step("mutate", {"column": "age", "sql": "age + 1"}),
    Step("sql", {"query": "SELECT city, count(*) AS n FROM df GROUP BY city ORDER BY city"}),
]


@pytest.mark.parametrize("step", SQL_CASES, ids=lambda s: s.label)
def test_sql_rendering_matches_apply(step, df):
    expected = step.apply(df)
    conn = duckdb.connect()
    conn.register("input", df.to_arrow())
    query = step.to_sql('"input"', df.columns)
    if step.kind != "sort" and "ORDER BY" not in query:
        query = f"SELECT * FROM ({query}) ORDER BY ALL"
        expected = expected.sort(expected.columns)
    actual = pl.from_arrow(conn.sql(query).to_arrow_table())
    assert_frame_equal(actual, expected, check_dtypes=False)


@pytest.mark.parametrize(
    "step",
    [
        Step("fill", {"columns": ["x"], "value": 0, "dtype": "Int64"}),
        Step("fill", {"columns": ["s"], "value": "?", "dtype": "String"}),
        Step("fill", {"columns": ["when"], "value": "2026-01-01", "dtype": "Date"}),
        Step("fill", {"columns": ["ok"], "value": "yes", "dtype": "Boolean"}),
        Step("cast", {"columns": {"d": "Date"}, "strict": False}),
    ],
    ids=lambda s: s.label,
)
def test_fill_sql_matches_apply(step, gaps):
    conn = duckdb.connect()
    conn.register("input", gaps.to_arrow())
    sql = step.to_sql('"input"', gaps.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY k").to_arrow_table())
    assert_frame_equal(actual, step.apply(gaps).sort("k"), check_dtypes=False)


@pytest.fixture
def dupes():
    """Rows with repeated values and ties, in an order worth keeping."""
    return pl.DataFrame(
        {
            "a": [1, 1, 2, None, None, 1, 2],
            "b": ["x", "x", "y", None, None, "z", "y"],
            "x": [None, 10, None, 30, None, None, 70],
        }
    )


@pytest.mark.parametrize(
    "step",
    [
        Step("fill", {"columns": ["x", "b"], "strategy": "down"}),
        Step("fill", {"columns": ["x"], "strategy": "up"}),
        Step("fill", {"columns": ["x"], "strategy": "down", "order_by": ["a"]}),
        Step("fill", {"columns": ["x"], "strategy": "up", "order_by": "a", "descending": True}),
        Step(
            "fill",
            {
                "columns": ["x"],
                "strategy": "down",
                "order_by": ["a", "b"],
                "descending": [True, False],
            },
        ),
        Step("dedupe", {}),
        Step("dedupe", {"keep": "last"}),
        Step("dedupe", {"columns": ["a"]}),
        Step("dedupe", {"columns": ["a", "b"], "keep": "last"}),
        Step("sort", {"columns": ["a"]}),  # Ties keep their order
        Step("sort", {"columns": ["b"], "descending": True, "nulls_last": True}),
    ],
    ids=lambda s: s.label,
)
def test_ordered_sql_matches_apply(step, dupes):
    """Steps whose result depends on row order export SQL that gives the same rows, in the
    same order."""
    conn = duckdb.connect()
    conn.register("input", dupes.to_arrow())
    actual = pl.from_arrow(conn.sql(step.to_sql('"input"', dupes.columns)).to_arrow_table())
    assert_frame_equal(actual, step.apply(dupes), check_dtypes=False)


@pytest.mark.parametrize("keep", ["first", "last"])
def test_dedupe_of_whole_rows_needs_no_columns_for_sql(dupes, keep):
    """It used to need them, so a pipeline without a `schema:` couldn't be exported."""
    rows = dupes.select("a", "b")  # (Three rows twice, one with nulls, and one once)
    conn = duckdb.connect()
    conn.register("input", rows.to_arrow())
    step = Step("dedupe", {"keep": keep})
    actual = pl.from_arrow(conn.sql(step.to_sql('"input"', None)).to_arrow_table())
    assert actual.height == 4
    assert_frame_equal(actual, step.apply(rows), check_dtypes=False)
    assert 'PARTITION BY "a"' in Step("dedupe", {"columns": ["a"]}).to_sql('"input"', None)


def test_an_expression_that_isnt_one_isnt_exported():
    """`a, r = b` used to be written in, and made `SELECT *, a, r = b AS "tax"`."""
    step = Step("mutate", {"column": "tax", "sql": "revenue * 0.1, r = round(revenue, 1)"})
    with pytest.raises(NotExportable, match=r"can't be exported to SQL: invalid expression"):
        step.to_sql('"input"', None)
    with pytest.raises(NotExportable, match="can't be exported to SQL"):
        Step("filter", {"sql": "a > 1, b > 2"}).to_sql('"input"', None)


def test_a_decimal_literal_is_a_float():
    """`revenue * 0.1` used to make a decimal column (and a different one in DuckDB)."""
    frame = pl.DataFrame({"revenue": [10.0, 25.5], "units": [3, 4]})
    steps = [
        Step("mutate", {"column": "tax", "sql": "revenue * 0.1"}),
        Step("mutate", {"column": "half", "sql": "units * .5 + 2."}),
        Step("aggregate", {"aggs": {"tax": "sum(revenue * 0.1)"}}),
    ]
    for step in steps:
        expected = step.apply(frame)
        assert expected.schema[expected.columns[-1]] == pl.Float64
        assert_frame_equal(run_code(step.to_polars(), frame), expected)
        conn = duckdb.connect()
        conn.register("input", frame.to_arrow())
        actual = pl.from_arrow(conn.sql(step.to_sql('"input"', frame.columns)).to_arrow_table())
        assert_frame_equal(actual, expected)
    filtered = Step("filter", {"sql": "revenue > 10.5"}).apply(frame)
    assert filtered["revenue"].to_list() == [25.5]


def test_a_filter_compares_a_date_to_a_date_in_text():
    """`Date >= '1973-07-01'` failed on a date column: "cannot compare 'date/datetime/time' to
    a string value", as Polars' SQL expressions don't cast the text (DuckDB does)."""
    frame = pl.DataFrame(
        {
            "Date": [dt.date(1973, 6, 1), dt.date(1973, 8, 1), dt.date(1973, 9, 1)],
            "ts": [dt.datetime(1973, 6, 1, 9), dt.datetime(1973, 8, 1, 9), dt.datetime(1973, 9, 1)],
            "time": [dt.time(9), dt.time(13), dt.time(18)],
            "text": ["1973-06-01", "1973-08-01", "1973-09-01"],
            "v": [1.5, 2.5, 3.5],
        }
    )
    wheres = {
        "Date >= '1973-07-01' AND v > 0.5": [2.5, 3.5],
        "'1973-07-01' > Date": [1.5],
        "ts BETWEEN '1973-07-01' AND '1973-08-01T12:00:00'": [2.5],
        "Date IN ('1973-06-01', '1973-09-01')": [1.5, 3.5],
        "time > '12:30'": [2.5, 3.5],
        "text >= '1973-08-01'": [2.5, 3.5],  # (Text, compared as text)
    }
    for where, kept in wheres.items():
        step = Step("filter", {"sql": where})
        expected = step.apply(frame)
        assert expected["v"].to_list() == kept, where
        assert_frame_equal(step.apply(frame.lazy()).collect(), expected)
        assert_frame_equal(run_code(step.to_polars(), frame), expected)
        conn = duckdb.connect()
        conn.register("input", frame.to_arrow())
        actual = pl.from_arrow(conn.sql(step.to_sql('"input"', frame.columns)).to_arrow_table())
        assert_frame_equal(actual, expected)
    # (A filter without one is as it was, and a condition is still one expression)
    assert Step("filter", {"sql": "v > 2"}).to_polars() == 'df.filter(pl.sql_expr("v > 2"))'
    with pytest.raises(StepError, match="expected an expression"):
        Step("filter", {"sql": "Date > '1973-07-01' ORDER BY v"}).apply(frame)


def test_window_agg_reads_times_in_text():
    """As a CSV's are read: it used to fail with `unsupported data type: str for temporal/index
    column`."""
    times = ["2026-01-01 00:10:00", "2026-01-01 00:50:00", "2026-01-01 01:05:00"]
    frame = pl.DataFrame({"ts": times, "temp": [1.0, 2.0, 4.0]})
    aggs = {"n": "count()", "avg": "avg(temp)"}
    step = Step("window_agg", {"time": "ts", "every": "1h", "aggs": aggs})
    out = step.apply(frame)
    assert out["ts"].dtype == pl.Datetime("us") and out["n"].to_list() == [2, 1]
    typed = frame.with_columns(pl.col("ts").str.to_datetime())
    for data in (frame, typed, frame.lazy()):
        assert_frame_equal(step.apply(data).lazy().collect(), out)
        assert_frame_equal(run_code(step.to_polars(), data).lazy().collect(), out)
        assert_frame_equal(run_statements(step.to_polars_statements(), data).lazy().collect(), out)
    with pytest.raises(StepError, match="failed"):
        step.apply(pl.DataFrame({"ts": ["soon"], "temp": [1.0]}))
    # `mean` is `avg` (as DuckDB and `pivot` take it), which Polars' SQL has only the name of
    meant = Step("window_agg", {"time": "ts", "every": "1h", "aggs": {**aggs, "avg": "mean(temp)"}})
    assert_frame_equal(meant.apply(frame), out)
    assert_frame_equal(run_code(meant.to_polars(), frame), out)


def test_mean_is_avg_but_in_text():
    assert aggregate_sql("mean(x) + MEAN (y)") == "avg(x) + avg (y)"
    assert aggregate_sql("""max('mean(') || "mean"(1) || x_mean(z)""") == (
        """max('mean(') || "mean"(1) || x_mean(z)"""
    )


def test_decimal_literals_leave_text_and_names_alone():
    assert float_literals("""a = '0.1' or "b.5" > 1.5 or c1.5 = 1.5e3""") == (
        """a = '0.1' or "b.5" > 1.5e0 or c1.5 = 1.5e3"""
    )
    assert float_literals("x in (1, 2.25, 'it''s 3.5')") == "x in (1, 2.25e0, 'it''s 3.5')"


def test_each_steps_input_columns():
    steps = [
        Step("mutate", {"column": "c", "sql": "a + 1"}),
        Step("drop", {"columns": ["a"]}, enabled=False),
        Step("drop", {"columns": ["b"]}),
        Step("dedupe", {}),
    ]
    pipeline = Pipeline(schema={"a": "Int64", "b": "String"}, steps=steps)
    assert pipeline.input_columns() == [["a", "b"], ["a", "b", "c"], ["a", "b", "c"], ["a", "c"]]
    assert 'PARTITION BY "a", "c"' in pipeline.to_sql(source_ref='"df"')
    assert Pipeline(steps=steps).input_columns() == [None] * 4


def test_sql_keeps_row_order_through_a_pipeline(tmp_path):
    """A sort with ties, then a fill down and a dedupe, over enough data (in enough row groups)
    for DuckDB to read it in parallel: the SQL gives Polars' rows in Polars' order."""
    n = 200_000
    frame = pl.DataFrame({"i": range(n)}).select(
        k=pl.col("i") % 97,
        x=pl.when(pl.col("i") % 3 == 0).then(pl.col("i")),
        g=pl.col("i") % 1_000,
    )
    path = tmp_path / "rows.parquet"
    frame.write_parquet(path, row_group_size=5_000)
    pipeline = Pipeline(
        source={"path": str(path), "format": "parquet"},
        schema={c: str(t) for c, t in frame.schema.items()},
        steps=[
            Step("sort", {"columns": ["k"]}),
            Step("fill", {"columns": ["x"], "strategy": "down"}),
            Step("dedupe", {"columns": ["k", "g"], "keep": "last"}),
        ],
    )
    result = pl.from_arrow(duckdb.connect().sql(pipeline.to_sql()).to_arrow_table())
    assert_frame_equal(result, pipeline.run(), check_dtypes=False)


MONEY = ["$1,234.50", "12%", "-€5", "(7)", "USD 1 234", None, "+3", "12.", "−4.25", " 42 kg"]


def test_cast_reads_numbers_in_text():
    df = pl.DataFrame({"k": range(len(MONEY)), "v": MONEY, "n": range(len(MONEY))})
    step = Step("cast", {"columns": {"v": "Float64", "n": "Float64"}, "numbers": True})
    out = step.apply(df)
    assert out["v"].to_list() == [1234.5, 12.0, -5.0, -7.0, 1234.0, None, 3.0, 12.0, -4.25, 42.0]
    assert out["n"].dtype == pl.Float64  # A number column is just cast
    assert step.label == "cast v, n: Float64 numbers in text"
    assert_frame_equal(run_code(step.to_polars(), df), out)
    assert_frame_equal(run_statements(step.to_polars_statements(), df), out)
    conn = duckdb.connect()
    conn.register("input", df.to_arrow())
    sql = step.to_sql('"input"', df.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY k").to_arrow_table())
    assert_frame_equal(actual, out, check_dtypes=False)
    # Whole numbers, and text with no number in it: strictly an error, else null
    whole = Step("cast", {"columns": {"v": "Int64"}, "numbers": True})
    assert whole.apply(pl.DataFrame({"v": ["$1,234", "12%"]}))["v"].to_list() == [1234, 12]
    with pytest.raises(StepError, match=r"'\$1,234.50' in v doesn't fit Int64"):
        whole.apply(df)
    bad = pl.DataFrame({"v": ["$5", "N/A"]})
    with pytest.raises(StepError, match=r"'N/A' in v doesn't fit Float64$"):
        Step("cast", {"columns": {"v": "Float64"}, "numbers": True}).apply(bad)
    lenient = Step("cast", {"columns": {"v": "Float64"}, "numbers": True, "strict": False})
    assert lenient.apply(bad)["v"].to_list() == [5.0, None]
    assert run_code(lenient.to_polars(), bad)["v"].to_list() == [5.0, None]


def test_text_formats_are_the_ways_the_values_read():
    """`01/02/2024` reads two ways, `01/13/2024` one, and ISO's dates as a cast reads them."""
    text = pl.Series
    days = text(["01/02/2024", "12/05/2024", None])
    assert text_formats([days], "Date") == ["%m/%d/%Y", "%d/%m/%Y"]
    assert text_formats([text(["01/13/2024", "02/01/2024"])], "Date") == ["%m/%d/%Y"]
    assert text_formats([text(["2024-01-02"])], "Date") == [None]
    assert text_formats([text(["2 Jan 2024", "13 Feb 2024"])], "Date") == ["%d %b %Y"]
    assert text_formats([text(["January 2, 2024"])], "Date") == ["%B %d, %Y"]
    assert text_formats([text(["01/02/24"])], "Date") == ["%m/%d/%y", "%d/%m/%y"]
    assert text_formats([text(["01/02/2024 21:30"])], "Datetime") == [
        "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M"
    ]  # fmt: skip
    assert text_formats([text(["9:05 PM", "10:30 AM"])], "Time") == ["%I:%M %p"]
    assert text_formats([text(["21:05", "10:30"])], "Time") == [None]
    # Each column read the same way, or none is
    assert text_formats([text(["01/13/2024"]), text(["13/01/2024"])], "Date") == []
    assert text_formats([text(["abc"])], "Date") == []
    assert text_formats([days], "Int64") == []
    assert text_formats([text([1, 2])], "Date") == []


def test_cast_reads_dates_in_a_format():
    df = pl.DataFrame(
        {
            "k": [1, 2, 3],
            "opened": ["01/02/2024", "03/04/2024", "12/05/2024"],
            "at": ["9:05 PM", "10:30 AM", None],
        }
    )
    formats = {"opened": "%m/%d/%Y", "at": "%I:%M %p"}
    step = Step("cast", {"columns": {"opened": "Date", "at": "Time"}, "formats": formats})
    out = step.apply(df)
    assert out["opened"].to_list() == [
        dt.date(2024, 1, 2), dt.date(2024, 3, 4), dt.date(2024, 12, 5)
    ]  # fmt: skip
    assert out["at"].to_list() == [dt.time(21, 5), dt.time(10, 30), None]
    assert step.label == "cast opened: Date as '%m/%d/%Y', at: Time as '%I:%M %p'"
    assert_frame_equal(run_code(step.to_polars(), df), out)
    conn = duckdb.connect()
    conn.register("input", df.to_arrow())
    sql = step.to_sql('"input"', df.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY k").to_arrow_table())
    assert_frame_equal(actual, out, check_dtypes=False)
    # Without one, a date that's only read month first says which format reads it
    late = pl.DataFrame({"k": [1, 2], "late": ["01/13/2024", "02/01/2024"]})
    with pytest.raises(StepError, match=r"in late doesn't fit Date.*: as '%m/%d/%Y' reads them$"):
        Step("cast", {"columns": {"late": "Date"}}).apply(late)
    # Not strictly, what the format doesn't read is null, in Polars and in SQL
    lenient = Step(
        "cast", {"columns": {"late": "Date"}, "formats": {"late": "%d/%m/%Y"}, "strict": False}
    )
    assert lenient.apply(late)["late"].to_list() == [None, dt.date(2024, 1, 2)]
    assert_frame_equal(run_code(lenient.to_polars(), late), lenient.apply(late))
    conn.register("late", late.to_arrow())
    sql = lenient.to_sql('"late"', late.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY k").to_arrow_table())
    assert actual["late"].to_list() == [None, dt.date(2024, 1, 2)]
    for params, error in [
        ({"columns": {"k": "Int32"}, "formats": {"k": "%Y"}}, "for a column cast to a date"),
        ({"columns": {"late": "Date"}, "formats": ["%Y"]}, "mapping of column -> format"),
        ({"columns": {"late": "Date"}, "formats": {"late": 5}}, "mapping of column -> format"),
    ]:
        with pytest.raises(StepError, match=error):
            Step("cast", params).apply(late)


def test_a_condition_reads_a_date_in_quotes_as_one():
    """As a filter does: `d >= '2026-01-01'` compares dates (a rule's check, and an alert's)."""
    df = pl.DataFrame(
        {
            "d": [dt.date(2025, 12, 31), dt.date(2026, 1, 1), None],
            "s": ["2025-12-31", "2026-01-01", None],
        }
    )
    assert sql_holds(df, "d >= '2026-01-01'").to_list() == [False, True, None]
    assert sql_holds(df, "s >= '2026-01-01'").to_list() == [False, True, None]  # (Text, as text)
    assert sql_holds(df, "d IS NULL").to_list() == [False, False, True]


@pytest.fixture
def words():
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Alice", "bob", "CHARLIE", None],
            "city": ["NYC", "LA", "nyc", "Chicago"],
            "age": [30, 25, 35, None],
            "on": [dt.date(2026, 1, 2), None, dt.date(2026, 1, 3), dt.date(2026, 1, 2)],
        }
    )


@pytest.mark.parametrize(
    "step",
    [
        Step("replace", {"columns": ["name", "city"], "find": "c", "replace": "k"}),
        Step("replace", {"columns": ["name"], "find": "c", "replace": "k", "ignore_case": True}),
        Step(
            "replace", {"columns": ["name"], "find": "a.", "replace": "$x\\", "ignore_case": True}
        ),
        Step(
            "replace",
            {"columns": ["name"], "find": r"^(\w)(\w*)$", "replace": "$2${1}", "match": "regex"},
        ),
        Step(
            "replace", {"columns": ["name"], "find": "[aeiou]", "replace": "$$\\", "match": "regex"}
        ),
        Step("replace", {"columns": ["city"], "find": "ny", "replace": None, "ignore_case": True}),
        Step("replace", {"columns": ["city"], "find": "LA", "replace": None}),
        Step("replace", {"columns": ["name"], "find": "^b", "replace": None, "match": "regex"}),
        Step(
            "replace",
            {
                "columns": ["city"],
                "find": "nyc",
                "replace": "New York",
                "match": "cell",
                "ignore_case": True,
                "dtypes": {"city": "String"},
            },
        ),
        Step(
            "replace",
            {
                "columns": ["city"],
                "find": "nyc",
                "replace": "",
                "match": "cell",
                "dtypes": {"city": "String"},
            },
        ),
        Step(
            "replace",
            {
                "columns": ["age"],
                "find": " 25",
                "replace": "",
                "match": "cell",
                "dtypes": {"age": "Int64"},
            },
        ),
        Step(
            "replace",
            {
                "columns": ["on"],
                "find": "2026-01-02",
                "replace": "2027-01-01",
                "match": "cell",
                "dtypes": {"on": "Date"},
            },
        ),
    ],
    ids=lambda s: s.label,
)
def test_replace_sql_matches_apply(step, words):
    conn = duckdb.connect()
    conn.register("input", words.to_arrow())
    sql = step.to_sql('"input"', words.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY id").to_arrow_table())
    assert_frame_equal(actual, step.apply(words), check_dtypes=False)


@pytest.mark.parametrize(
    "step",
    [
        Step("replace", {"columns": ["city"], "find": "NYC", "replace": None, "match": "cell"}),
        Step("replace", {"columns": ["age"], "find": "25", "replace": "26", "match": "cell"}),
        Step("replace", {"columns": ["on"], "find": "2026-01-02", "replace": None, "match": "cell"}),
    ],
    ids=lambda s: s.label,
)
def test_replace_cells_sql_without_the_types(step, words):
    """DuckDB reads the text as the column's type, as Sweet does. (Without `dtypes`, as in a
    pipeline written by hand, it used to have no SQL.)"""
    conn = duckdb.connect()
    conn.register("input", words.to_arrow())
    sql = step.to_sql('"input"', words.columns)
    actual = pl.from_arrow(conn.sql(f"SELECT * FROM ({sql}) ORDER BY id").to_arrow_table())
    assert_frame_equal(actual, step.apply(words), check_dtypes=False)


@pytest.mark.parametrize(
    "step",
    [
        Step("filter", {"expr": "pl.col('age') > 1"}),
        Step("mutate", {"column": "x", "expr": "pl.lit(1)"}),
        Step("edit_cell", {"row": 0, "column": "age", "value": 1}),
        Step("delete_rows", {"rows": [0]}),
        Step("polars", {"code": "df.head(1)"}),
        Step("edit_cells", {"columns": ["age"], "rows": [0], "value": 1}),
        Step("replace", {"columns": ["age"], "find": "1", "replace": "", "match": "cell"}),
        Step(
            "replace",
            {"columns": ["city"], "find": "a", "replace": "b", "match": "cell", "ignore_case": True},
        ),
        Step(
            "replace",
            {"columns": ["name"], "find": "(?P<a>A)", "replace": "${a}", "match": "regex"},
        ),
    ],
    ids=lambda s: s.label,
)
def test_non_sql_steps_raise_not_exportable(step, df):
    with pytest.raises(NotExportable, match="can't be exported to SQL"):
        step.to_sql('"input"', df.columns)


# -----------------------------------------------------------------------------
# Summarizing and reshaping
# -----------------------------------------------------------------------------


@pytest.fixture
def sales():
    """Rows to summarize and reshape: groups with nulls, text to split, numbers to bin."""
    return pl.DataFrame(
        {
            "region": ["East", "West", "East", None, "West", "East"],
            "month": ["feb", "jan", "jan", "feb", None, "jan"],
            "revenue": [10.0, 20.0, None, 5.0, 7.0, 3.0],
            "name": ["Ann Lee", "Bo", None, "Cy  Dee Fox", "Di Ma", "Ed Ng"],
            "age": [15, 40, 70, None, 18, 65],
            "q1": [1, 2, 3, 4, 5, 6],
            "q2": [7, None, 9, 10, 11, 12],
            "week": [2, 10, 1, 2, 10, None],
        }
    )


VERB_CASES = [
    Step("count", {"columns": ["region"]}),
    Step("count", {"columns": ["region", "month"]}),
    Step("count", {"columns": "week"}),
    Step("aggregate", {"by": "region", "aggs": {"total": "sum(revenue)", "orders": "count()"}}),
    Step("aggregate", {"aggs": {"total": "sum(revenue)", "n": "count(*)", "avg": "avg(age)"}}),
    Step("aggregate", {"by": ["region", "month"], "aggs": {"months": "count(DISTINCT q1)"}}),
    Step("aggregate", {"by": "region", "aggs": {"avg": "mean(revenue)", "top": "MEAN (age)"}}),
    Step("pivot", {"index": "region", "on": "month", "values": "revenue", "agg": "sum"}),
    Step("pivot", {"index": ["region"], "on": "month", "values": "revenue"}),
    Step("pivot", {"index": "region", "on": "month", "values": "revenue", "agg": "last"}),
    Step("pivot", {"index": "region", "on": "month", "agg": "count"}),
    Step("pivot", {"index": "region", "on": "month", "values": "revenue", "agg": "count"}),
    Step("pivot", {"index": "region", "on": "week", "values": "age", "agg": "avg"}),
    Step("pivot", {"on": "week", "values": "revenue", "agg": "max"}),
    Step("unpivot", {"columns": ["q1", "q2"]}),
    Step("unpivot", {"columns": ["q2", "q1"], "into": ["quarter", "units"], "index": "region"}),
    Step("split", {"column": "name", "by": " ", "into": ["first", "rest"]}),
    Step("split", {"column": "name", "by": " ", "into": ["a", "b", "c"], "keep": True}),
    Step("split", {"column": "name", "by": " ", "into": ["name", "last"]}),
    Step("combine", {"columns": ["region", "month"], "into": "key", "separator": "-"}),
    Step("combine", {"columns": ["region", "revenue"], "into": "label", "keep": True}),
    Step("combine", {"columns": ["month", "region"], "into": "region"}),
    Step("bin", {"column": "age", "breaks": [18, 65]}),
    Step("bin", {"column": "age", "breaks": [18, 65], "closed": "left", "into": "band"}),
    Step(
        "bin",
        {"column": "age", "breaks": [18, 65], "labels": ["kid", "adult", "senior"], "into": "age"},
    ),  # fmt: skip
    Step("bin", {"column": "revenue", "width": 5}),
    Step("bin", {"column": "revenue", "width": 2.5}),
    Step("slice", {"length": 2}),
    Step("slice", {"offset": -2}),
    Step("slice", {"offset": 1, "length": 3}),
    Step("slice", {"offset": -8, "length": 4}),
    Step("slice", {"offset": 4}),
    Step("sample", {"n": 3}),
    Step("sample", {"n": 3, "seed": 7}),
    Step("sample", {"fraction": 0.5}),
    Step("sample", {"n": 10}),
]


def check_everywhere(step: Step, frame: pl.DataFrame) -> pl.DataFrame:
    """Apply `step` eagerly and lazily, run its Polars code and statements, and run its SQL
    in DuckDB: all give the same rows, in the same order. Returns the result."""
    expected = step.apply(frame)
    assert_frame_equal(step.apply(frame.lazy()).collect(), expected)
    assert_frame_equal(run_code(step.to_polars(), frame), expected)
    assert_frame_equal(run_statements(step.to_polars_statements(), frame), expected)
    conn = duckdb.connect()
    conn.register("input", frame.to_arrow())
    actual = pl.from_arrow(conn.sql(step.to_sql('"input"', frame.columns)).to_arrow_table())
    assert_frame_equal(actual, expected, check_dtypes=False)
    return expected


@pytest.mark.parametrize("step", VERB_CASES, ids=lambda s: s.label)
def test_verbs_agree_in_polars_and_sql(step, sales):
    check_everywhere(step, sales)


class TestReshaping:
    def test_aggregate(self, sales):
        step = Step(
            "aggregate", {"by": "region", "aggs": {"total": "sum(revenue)", "orders": "count()"}}
        )
        out = step.apply(sales)
        assert out.rows() == [("East", 13.0, 3), ("West", 27.0, 2), (None, 5.0, 1)]
        assert step.label == "aggregate by region: total = sum(revenue), orders = count()"
        assert step.stateful
        out = Step("aggregate", {"aggs": {"n": "count()", "top": "max(age)"}}).apply(sales)
        assert out.rows() == [(6, 70)]
        for params, error in [
            ({"by": "region", "aggs": {"r": "revenue"}}, "'r = revenue' isn't an aggregate"),
            ({"by": "region", "aggs": {"region": "count()"}}, "also a group column: region"),
            ({"aggs": {}}, "'aggs' must map output names"),
            ({"by": "nope", "aggs": {"n": "count()"}}, "not found: nope"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("aggregate", params).apply(sales)

    def test_count(self, sales):
        step = Step("count", {"columns": ["region"]})
        out = step.apply(sales)
        # (The most common first; the same counts in order of their values, nulls last)
        assert out.columns == ["region", "count", "percent"]
        assert out.drop("percent").rows() == [("East", 3), ("West", 2), (None, 1)]
        assert out["percent"].to_list() == pytest.approx([50, 100 / 3, 100 / 6])
        assert out.schema["count"] == pl.Int64
        assert step.label == "count region"
        assert step.type.describe(step.params) == "Count the values of region"
        assert step.stateful
        both = Step("count", {"columns": ["month", "region"]}).apply(sales)
        assert both.drop("percent").rows()[:2] == [("jan", "East", 2), ("feb", "East", 1)]
        assert both["count"].sum() == sales.height
        # Counting a column named count, the counts are count_2 (and so on)
        named = sales.rename({"region": "count", "month": "percent"})
        out = Step("count", {"columns": ["count", "percent"]}).apply(named)
        assert out.columns == ["count", "percent", "count_2", "percent_2"]
        check_everywhere(Step("count", {"columns": ["count"]}), named)
        for params, error in [
            ({"columns": []}, "needs the columns to count"),
            ({"columns": ["nope"]}, "not found: nope"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("count", params).apply(sales)

    def test_pivot(self, sales):
        step = Step("pivot", {"index": "region", "on": "month", "values": "revenue", "agg": "sum"})
        out = step.apply(sales)
        # (West's row with no month is left out; a cell with nothing to sum is 0)
        assert out.columns == ["region", "feb", "jan"]
        assert out.rows() == [("East", 10.0, 3.0), ("West", 0.0, 20.0), (None, 5.0, 0.0)]
        assert step.label == "pivot region by month: sum(revenue)"
        rows = Step("pivot", {"index": "region", "on": "month", "agg": "count"})
        assert rows.apply(sales).rows() == [("East", 1, 2), ("West", 0, 1), (None, 1, 0)]
        assert rows.label == "pivot region by month: count()"
        # The new columns are in order of their names, as text (as DuckDB has them)
        weeks = Step("pivot", {"index": "region", "on": "week", "values": "q1", "agg": "first"})
        assert weeks.apply(sales).columns == ["region", "1", "10", "2"]

    def test_pivot_errors(self, sales):
        for params, error in [
            ({"on": "month", "agg": "sum"}, r"needs 'values' \(the column to sum\)"),
            ({"on": "month", "values": "revenue", "agg": "total"}, "agg must be one of"),
            ({"on": "month", "values": "q1", "index": ["region", "month"]}, "can't be in 'index'"),
            ({"on": "nope", "values": "q1"}, "not found: nope"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("pivot", params).apply(sales)
        clash = sales.rename({"q1": "jan"})
        with pytest.raises(StepError, match="columns that 'index' already has: jan"):
            Step("pivot", {"on": "month", "values": "revenue"}).apply(clash.lazy())

    def test_unpivot(self, sales):
        step = Step("unpivot", {"columns": ["q1", "q2"], "into": ["quarter", "units"],
                                "index": "region"})  # fmt: skip
        out = step.apply(sales)
        assert out.columns == ["region", "quarter", "units"]
        assert out.head(4).rows() == [
            ("East", "q1", 1), ("East", "q2", 7), ("West", "q1", 2), ("West", "q2", None),
        ]  # fmt: skip
        assert step.label == "unpivot q1, q2 into quarter, units keeping region"
        assert not step.stateful
        # Columns of different types are read as one they all fit
        assert Step("unpivot", {"columns": ["q1", "revenue"]}).apply(sales)["value"].dtype == (
            pl.Float64
        )
        for params, error in [
            ({"columns": ["q1"], "into": ["x", "x"]}, "'into' must name two columns"),
            ({"columns": ["q1"], "into": ["region", "v"]}, "already exists: region"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("unpivot", params).apply(sales)

    def test_split(self, sales):
        step = Step("split", {"column": "name", "by": " ", "into": ["first", "rest"]})
        out = step.apply(sales)
        assert out.columns[2:6] == ["revenue", "first", "rest", "age"]  # In the column's place
        assert out["first"].to_list() == ["Ann", "Bo", None, "Cy", "Di", "Ed"]
        assert out["rest"].to_list() == ["Lee", None, None, " Dee Fox", "Ma", "Ng"]
        assert step.label == "split name by ' ' into first, rest"
        kept = Step("split", {"column": "name", "by": " ", "into": ["a", "b"], "keep": True})
        assert kept.apply(sales).columns[3:6] == ["name", "a", "b"]
        for params, error in [
            ({"into": ["a"]}, "at least two columns"),
            ({"by": "", "into": ["a", "b"]}, "'by' must be a separator"),
            ({"into": ["a", "region"]}, "already exists: region"),
            ({"into": ["name", "b"], "keep": True}, "'name' is kept"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("split", {"column": "name", "by": " ", **params}).apply(sales)

    def test_combine(self, sales):
        step = Step("combine", {"columns": ["region", "month"], "into": "key", "separator": "-"})
        out = step.apply(sales)
        assert out.columns[:2] == ["key", "revenue"]
        # (Nulls are skipped)
        assert out["key"].to_list() == [
            "East-feb",
            "West-jan",
            "East-jan",
            "feb",
            "West",
            "East-jan",
        ]
        assert step.label == "combine region, month into key with '-'"
        kept = Step("combine", {"columns": ["region", "revenue"], "into": "x", "keep": True})
        out = kept.apply(sales)
        assert out.columns[:4] == ["region", "month", "revenue", "x"]
        assert out["x"][0] == "East 10.0"
        for params, error in [
            ({"columns": ["region"], "into": "x"}, "at least two different columns"),
            ({"columns": ["region", "month"], "into": "region", "keep": True}, "'region' is kept"),
            ({"columns": ["region", "month"], "into": "x", "separator": 1}, "must be text"),
            ({"columns": ["region", "month"], "into": "name"}, "already exists: name"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("combine", params).apply(sales)

    def test_bin(self, sales):
        step = Step("bin", {"column": "age", "breaks": [18, 65]})
        out = step.apply(sales)
        assert out.columns[4:6] == ["age", "age_bin"]
        assert out["age_bin"].to_list() == [
            "(-inf, 18]", "(18, 65]", "(65, inf)", None, "(-inf, 18]", "(18, 65]",
        ]  # fmt: skip
        assert step.label == "bin age at 18, 65"
        left = Step("bin", {"column": "age", "breaks": [18, 65], "closed": "left", "into": "band"})
        assert left.apply(sales)["band"].to_list() == [
            "(-inf, 18)", "[18, 65)", "[65, inf)", None, "[18, 65)", "[65, inf)",
        ]  # fmt: skip
        assert left.label == "bin age at 18, 65 closed left into band"
        named = Step("bin", {"column": "age", "breaks": [18], "labels": ["minor", "adult"],
                             "into": "age"})  # fmt: skip
        out = named.apply(sales)
        assert out.columns == sales.columns
        assert out["age"].to_list() == ["minor", "adult", "adult", None, "minor", "adult"]
        width = Step("bin", {"column": "revenue", "width": 5})
        assert width.apply(sales)["revenue_bin"].to_list() == [10, 20, None, 5, 5, 0]
        assert width.label == "bin revenue every 5"
        fine = Step("bin", {"column": "revenue", "width": 2.5})
        assert fine.apply(sales)["revenue_bin"].to_list() == [10.0, 20.0, None, 5.0, 5.0, 2.5]

    def test_bin_errors(self, sales):
        for params, error in [
            ({}, "needs 'breaks'"),
            ({"breaks": [1], "width": 2}, "not both"),
            ({"width": 0}, "above 0"),
            ({"width": 5, "labels": ["a"]}, "go with 'breaks'"),
            ({"breaks": [5, 5]}, "must go up"),
            ({"breaks": [5, "x"]}, "list of numbers"),
            ({"breaks": [5], "labels": ["a"]}, "2 for 1 break"),
            ({"breaks": [5], "closed": "both"}, "'right' or 'left'"),
            ({"breaks": [5], "into": "region"}, "already exists: region"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("bin", {"column": "age", **params}).apply(sales)

    def test_slice(self):
        frame = pl.DataFrame({"i": range(10)})
        for params, rows, label in [
            ({"length": 3}, [0, 1, 2], "slice first 3"),
            ({"offset": -2}, [8, 9], "slice last 2"),
            ({"offset": 4, "length": 2}, [4, 5], "slice 2 from 4"),
            ({"offset": -3, "length": 2}, [7, 8], "slice 2 from -3"),
            ({"offset": 8}, [8, 9], "slice from 8"),
            ({"offset": -12, "length": 4}, [0, 1], "slice 4 from -12"),
            ({"offset": 20}, [], "slice from 20"),
        ]:
            step = Step("slice", params)
            assert check_everywhere(step, frame)["i"].to_list() == rows, params
            assert step.label == label
        for params, error in [
            ({}, "needs an 'offset' or a 'length'"),
            ({"length": -1}, "0 or more"),
            ({"offset": 1.5}, "whole number"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("slice", params).apply(frame)

    def test_sample(self):
        frame = pl.DataFrame({"i": range(100)})
        step = Step("sample", {"n": 10})
        picked = check_everywhere(step, frame)["i"].to_list()
        assert len(picked) == 10 and picked == sorted(picked)  # In their order
        assert step.apply(frame)["i"].to_list() == picked  # The same rows every time
        seeded = check_everywhere(Step("sample", {"n": 10, "seed": 1}), frame)
        assert seeded["i"].to_list() != picked
        assert check_everywhere(Step("sample", {"fraction": 0.25}), frame).height == 25
        assert Step("sample", {"n": 500}).apply(frame).height == 100
        assert Step("sample", {"fraction": 0.25}).label == "sample 25%"
        assert Step("sample", {"n": 10, "seed": 1}).label == "sample 10 seed 1"
        for params, error in [
            ({}, "needs 'n'"),
            ({"n": 1, "fraction": 0.5}, "not both"),
            ({"fraction": 1.5}, "from 0 to 1"),
            ({"n": -1}, "0 or more"),
            ({"n": 2, "seed": 1.5}, "'seed' must be a whole number"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("sample", params).apply(frame)

    def test_concat(self, sales, tmp_path):
        path = tmp_path / "more.csv"
        pl.DataFrame({"region": ["North"], "revenue": [99], "extra": ["x"]}).write_csv(path)
        step = Step("concat", {"path": str(path)})
        out = check_everywhere(step, sales)
        assert out.columns == [*sales.columns, "extra"]
        assert out.row(6) == ("North", None, 99.0, None, None, None, None, None, "x")
        assert step.label == f"concat {path}"
        with pytest.raises(NotExportable, match="can't be exported to SQL"):
            Step("concat", {"path": "more.xlsx"}).to_sql('"input"', sales.columns)

    def test_previews(self, sales, tmp_path):
        """Steps that keep rows' identity preview row by row; the others, by counts."""

        def rows(step: Step) -> dict:
            return diff_step(sales, step).to_dict()["rows"]

        for step in [
            Step("aggregate", {"by": "region", "aggs": {"n": "count()"}}),
            Step("pivot", {"index": "region", "on": "month", "values": "revenue"}),
        ]:
            diff = diff_step(sales, step)
            assert diff.key is None and (diff.rows_before, diff.rows_after) == (6, 3)
        assert diff_step(sales, Step("unpivot", {"columns": ["q1", "q2"]})).rows_after == 12
        path = tmp_path / "more.csv"
        pl.DataFrame({"region": ["North"]}).write_csv(path)
        assert rows(Step("concat", {"path": str(path)}))["added"] == 1
        assert rows(Step("slice", {"length": 2}))["removed"] == 4
        assert rows(Step("sample", {"n": 2}))["removed"] == 4
        split = diff_step(sales, Step("split", {"column": "name", "by": " ", "into": ["a", "b"]}))
        assert split.added_columns == ["a", "b"] and split.removed_columns == ["name"]

    def test_columns_after_a_pivot_arent_known(self):
        """A pivot's columns come from its data, so the steps after it whose SQL needs their
        input's columns can't be exported to SQL; the others can."""
        frame = pl.DataFrame(
            {"region": ["E", "W", "E"], "month": ["jan", "feb", "feb"], "revenue": [1.0, 2.0, 3.0]}
        )
        pivot = Step("pivot", {"index": "region", "on": "month", "values": "revenue", "agg": "sum"})
        pipeline = Pipeline(
            schema={c: str(t) for c, t in frame.schema.items()},
            steps=[pivot, Step("filter", {"sql": "jan >= 0"}), Step("bin", {"column": "jan",
                                                                             "width": 10})],
        )  # fmt: skip
        assert pipeline.input_columns() == [frame.columns, None, None]
        with pytest.raises(NotExportable, match="bin jan every 10"):
            pipeline.to_sql(source_ref='"input"')
        pipeline.steps[2] = Step("bin", {"column": "jan", "width": 10, "into": "jan"})
        conn = duckdb.connect()
        conn.register("input", frame.to_arrow())
        actual = conn.sql(pipeline.to_sql(source_ref='"input"')).to_arrow_table()
        assert_frame_equal(pl.from_arrow(actual), pipeline.run(frame), check_dtypes=False)
        assert pipeline.run(frame).columns == ["region", "feb", "jan"]

    def test_sql_keeps_row_order_through_reshaping(self, tmp_path):
        """Sampling, slicing, a pivot taking each group's first value, and an unpivot, over
        data DuckDB reads in parallel: the SQL gives Polars' rows in Polars' order."""
        n = 200_000
        frame = pl.DataFrame({"i": range(n)}).select("i", k=pl.col("i") % 97, g=pl.col("i") % 1_000)
        path = tmp_path / "rows.parquet"
        frame.write_parquet(path, row_group_size=5_000)
        pipeline = Pipeline(
            source={"path": str(path), "format": "parquet"},
            schema={c: str(t) for c, t in frame.schema.items()},
            steps=[
                Step("sample", {"fraction": 0.3, "seed": 3}),
                Step("slice", {"offset": -40_000, "length": 30_000}),
                Step("bin", {"column": "g", "width": 250, "into": "g"}),
                Step("pivot", {"index": "k", "on": "g", "values": "i", "agg": "first"}),
                Step("unpivot", {"columns": ["0", "500"], "into": ["g", "i"]}),
            ],
        )
        result = pl.from_arrow(duckdb.connect().sql(pipeline.to_sql()).to_arrow_table())
        expected = pipeline.run()
        assert expected.columns == ["k", "250", "750", "g", "i"]
        assert expected.height == 194 and expected["i"].null_count() == 0
        assert_frame_equal(result, expected, check_dtypes=False)


ROWS_TO_MATCH = [
    [{"region": "East"}],
    [{"region": None}],
    [{"region": "East"}, {"region": "West"}],
    [{"region": "East"}, {"region": None}],
    [{"region": "East", "month": "jan"}],
    [{"region": None, "month": "feb"}, {"region": "West", "month": None}],
    [{"region": "East"}, {"month": "feb"}],
    [{"week": 10}, {"week": 2}],
    [{"region": "West"}, {"region": "West"}, {"region": None}],
]


@pytest.mark.parametrize("rows", ROWS_TO_MATCH, ids=str)
@pytest.mark.parametrize("exclude", [False, True])
def test_rows_filter_step(rows, exclude, sales):
    """The rows matching one of `rows` (a column's null matching null), or all the others,
    in Polars and DuckDB both."""
    step = rows_filter_step(rows, dict(sales.schema), exclude=exclude)

    def matches(row):
        return any(all(row[c] == v for c, v in match.items()) for match in rows)

    expected = [r for r in sales.rows(named=True) if matches(r) != exclude]
    assert step.apply(sales).rows(named=True) == expected
    conn = duckdb.connect()
    conn.register("input", sales.to_arrow())
    assert conn.sql(step.to_sql('"input"', sales.columns)).pl().rows(named=True) == expected


def test_rows_filter_step_lines(sales):
    dtypes = dict(sales.schema)
    lines = [
        ([{"region": "East"}], False, "filter region = 'East'"),
        ([{"region": "East"}], True, "filter region != 'East' or region is null"),
        ([{"region": "East"}, {"region": "West"}], False, "filter region in ('East', 'West')"),
        ([{"region": "East"}, {"region": None}], True, "filter region != 'East'"),
        ([{"region": "East"}, {"region": None}], False, "filter region = 'East' or region is null"),
        ([{"region": "East"}, {"region": "East"}], False, "filter region = 'East'"),
        ([{"region": "East", "week": 2}], False, "filter region = 'East' and week = 2"),
        (
            [{"region": "East", "week": 2}],
            True,
            "filter region is distinct from 'East' or week is distinct from 2",
        ),
    ]
    for rows, exclude, line in lines:
        assert rows_filter_step(rows, dtypes, exclude=exclude).label == line
    with pytest.raises(StepError, match="no values to filter on"):
        rows_filter_step([], dtypes)
    lists = {"tags": pl.List(pl.String)}
    with pytest.raises(StepError, match="several List"):
        rows_filter_step([{"tags": ["a"]}, {"tags": ["b"]}], lists)


class TestStepBehavior:
    def test_edit_cell_sets_value(self, df):
        out = Step("edit_cell", {"row": 2, "column": "name", "value": "Chuck"}).apply(df)
        assert out["name"].to_list() == ["Alice", "Bob", "Chuck", "Diana"]

    def test_edit_cell_casts_to_column_type(self, df):
        out = Step("edit_cell", {"row": 0, "column": "age", "value": "41"}).apply(df)
        assert out["age"][0] == 41
        assert out.schema["age"] == pl.Int64

    def test_edit_cell_out_of_range(self, df):
        with pytest.raises(StepError, match="out of range"):
            Step("edit_cell", {"row": 10, "column": "age", "value": 1}).apply(df)

    def test_insert_row_positions(self, df):
        out = Step("insert_row", {"values": {"name": "X"}, "index": 0}).apply(df)
        assert out["name"].to_list()[:2] == ["X", "Alice"]
        assert out.height == 5

    def test_delete_rows(self, df):
        out = Step("delete_rows", {"rows": [1, 3]}).apply(df)
        assert out["name"].to_list() == ["Alice", "Charlie"]

    def test_missing_column_is_clear_error(self, df):
        with pytest.raises(StepError, match="not found: nope"):
            Step("select", {"columns": ["nope"]}).apply(df)

    def test_missing_param(self, df):
        with pytest.raises(StepError, match="missing a parameter: mapping"):
            Step("rename", {}).apply(df)

    def test_unknown_dtype(self, df):
        with pytest.raises(StepError, match="Unknown data type"):
            Step("cast", {"columns": {"age": "Wibble"}}).apply(df)

    def test_column_names_with_open_or_file_are_fine(self):
        # The legacy string-eval guard rejected any expression containing "open"/"file"
        df = pl.DataFrame({"file_name": ["a", "b"], "opened": [1, 2]})
        out = Step("filter", {"expr": "pl.col('opened') > 1"}).apply(df)
        assert out["file_name"].to_list() == ["b"]

    def test_unknown_kind(self, df):
        with pytest.raises(KeyError, match="Unknown step type"):
            Step("teleport").apply(df)

    def test_labels(self):
        """A step's label is its line, or its type's description of it if no line says it."""
        assert Step("filter", {"sql": "a > 1"}).label == "filter a > 1"
        assert Step("sort", {"columns": ["a"]}).label == "sort a"
        assert Step("select", {"columns": ["a"]}, description="Keep a").label == "Keep a"
        assert Step("filter", {"expr": "pl.col('a') > 1"}).label == "Filter: pl.col('a') > 1"
        assert Step("edit_cell", {"row": 0, "column": "a", "value": 1}).label == (
            "Edit cell: a[0] = 1"
        )

    def test_stateful_flags(self):
        assert not Step("filter", {"sql": "a"}).stateful
        assert not Step("mutate", {"column": "a", "sql": "1"}).stateful
        assert Step("sort", {"columns": ["a"]}).stateful
        assert Step("sql", {"query": "select 1"}).stateful
        assert not Step("fill", {"columns": ["a"], "value": 0}).stateful
        assert Step("fill", {"columns": ["a"], "strategy": "down"}).stateful

    def test_new_labels(self):
        assert Step("move", {"columns": ["a", "b"], "to": "first"}).label == "move a, b to first"
        assert Step("move", {"columns": ["a"], "after": "c"}).label == "move a after c"
        assert Step("fill", {"columns": ["a"], "value": 0}).label == "fill a with 0"
        assert Step("fill", {"columns": ["a"], "strategy": "up"}).label == "fill a up"
        assert Step("dedupe", {"keep": "last"}).label == "dedupe keep last"

    def test_move_validation(self, df):
        for params, error in [
            ({"columns": ["age"]}, "needs one of"),
            ({"columns": ["age"], "before": "city", "after": "name"}, "needs one of"),
            ({"columns": ["age"], "to": "middle"}, "'to' must be"),
            ({"columns": ["age", "city"], "after": "city"}, "next to itself"),
            ({"columns": ["age"], "after": "nope"}, "not found: nope"),
            ({"columns": ["nope"], "to": "first"}, "not found: nope"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("move", params).apply(df)

    def test_move_is_relative_to_other_columns(self, df):
        step = Step("move", {"columns": ["name"], "after": "city"})
        assert step.apply(df).columns == ["age", "city", "name", "revenue"]
        # An earlier step dropped a column: name still goes after city
        assert step.apply(df.drop("age")).columns == ["city", "name", "revenue"]

    def test_fill_down_in_view_order(self, gaps):
        down = Step("fill", {"columns": ["x"], "strategy": "down"})
        assert down.apply(gaps)["x"].to_list() == [None, 1, 1, 1, 4]
        # As a view sorted by k shows the rows: 1 (k=1), then k=2 and k=3 take it
        ordered = Step("fill", {"columns": ["x"], "strategy": "down", "order_by": ["k"]})
        out = ordered.apply(gaps)
        assert out["x"].to_list() == [1, 1, 1, 4, 4]
        assert out["k"].to_list() == gaps["k"].to_list()  # The rows stay where they are
        assert ordered.label == "fill x down in order of k"

    def test_fill_value_must_fit_the_column(self, gaps):
        with pytest.raises(StepError, match="isn't a whole number"):
            Step("fill", {"columns": ["x"], "value": 0.5}).apply(gaps)
        with pytest.raises(StepError, match="failed"):
            Step("fill", {"columns": ["x"], "value": "lots"}).apply(gaps)
        with pytest.raises(StepError, match="needs a 'value'"):
            Step("fill", {"columns": ["x"]}).apply(gaps)
        with pytest.raises(StepError, match="strategy must be"):
            Step("fill", {"columns": ["x"], "strategy": "sideways"}).apply(gaps)

    def test_replace_text_in_cells(self, words):
        out = Step("replace", {"columns": ["name"], "find": "a", "replace": "4"}).apply(words)
        assert out["name"].to_list() == ["Alice", "bob", "CHARLIE", None]  # Matching case
        step = Step(
            "replace",
            {"columns": ["name", "city"], "find": "c", "replace": "*", "ignore_case": True},
        )
        out = step.apply(words.lazy()).collect()
        assert out["name"].to_list() == ["Ali*e", "bob", "*HARLIE", None]
        assert out["city"].to_list() == ["NY*", "LA", "ny*", "*hi*ago"]
        # Regex metacharacters in text are literal, and so is $ in the replacement
        step = Step(
            "replace", {"columns": ["name"], "find": ".", "replace": "$1", "ignore_case": True}
        )
        assert step.apply(pl.DataFrame({"name": ["a.b"]}))["name"][0] == "a$1b"

    def test_replace_regex_groups_and_null(self, words):
        step = Step(
            "replace",
            {"columns": ["name"], "find": r"^(\w)(\w*)$", "replace": "$2$1", "match": "regex"},
        )
        assert step.apply(words)["name"].to_list() == ["liceA", "obb", "HARLIEC", None]
        step = Step(
            "replace", {"columns": ["city"], "find": "ny", "replace": None, "ignore_case": True}
        )
        assert step.apply(words)["city"].to_list() == [None, "LA", None, "Chicago"]

    def test_replace_whole_cells_reads_each_columns_type(self, words):
        step = Step(
            "replace", {"columns": ["age"], "find": " 25 ", "replace": "26", "match": "cell"}
        )
        assert step.apply(words)["age"].to_list() == [30, 26, 35, None]
        step = Step("replace", {"columns": ["age"], "find": "30", "replace": "", "match": "cell"})
        assert step.apply(words)["age"].to_list() == [None, 25, 35, None]
        step = Step(
            "replace",
            {
                "columns": ["city"],
                "find": "NYC",
                "replace": "",
                "match": "cell",
                "ignore_case": True,
            },
        )
        assert step.apply(words)["city"].to_list() == ["", "LA", "", "Chicago"]  # Text stays text
        step = Step(
            "replace",
            {"columns": ["on"], "find": "2026-01-02", "replace": "2027-06-01", "match": "cell"},
        )
        assert step.apply(words)["on"].to_list()[::3] == [dt.date(2027, 6, 1)] * 2

    def test_replace_validation(self, words):
        for params, error in [
            (
                {"find": "1", "replace": "2", "columns": ["age", "name"]},
                r"text columns only \(age isn't\)",
            ),
            ({"find": "", "replace": "x", "columns": ["name"]}, "Type the text to find"),
            (
                {"find": "(a", "replace": "x", "columns": ["name"], "match": "regex"},
                "unclosed group",
            ),
            ({"find": "a", "replace": "x", "columns": ["name"], "match": "glob"}, "match must be"),
            ({"find": "a", "replace": 1, "columns": ["name"]}, "'replace' must be text"),
            (
                {"find": "abc", "replace": "1", "columns": ["age"], "match": "cell"},
                r"'abc' .* \(age\)",
            ),
            (
                {"find": "25", "replace": "x", "columns": ["age"], "match": "cell"},
                r"'x' .* \(age\)",
            ),
        ]:
            with pytest.raises(StepError, match=error):
                Step("replace", params).apply(words)

    def test_replace_labels(self):
        cols = ["a", "b", "c", "d", "e"]
        assert (
            Step("replace", {"columns": ["a"], "find": "x", "replace": "y"}).label
            == "replace 'x' with 'y' in a"
        )
        many = Step(
            "replace", {"columns": cols, "find": "x", "replace": None, "ignore_case": True}
        )
        assert many.label == "replace 'x' with null in a, b, c, d, e ignoring case"
        # (The description, for a step no line says, keeps to a few columns)
        assert many.type.describe(many.params) == (
            'Replace: "x" → null in a, b, c and 2 more (any case)'
        )
        assert (
            Step("replace", {"columns": ["a"], "find": "^x", "replace": "", "match": "regex"}).label
            == "replace regex '^x' with '' in a"
        )
        assert (
            Step("replace", {"columns": ["a"], "find": "0", "replace": "1", "match": "cell"}).label
            == "replace cells '0' with '1' in a"
        )

    def test_edit_cells_sets_a_block(self, df):
        step = Step(
            "edit_cells",
            {"columns": ["age", "city"], "rows": [2, 0], "values": [["36", "Boston"], [31, ""]]},
        )
        out = step.apply(df)
        assert out["age"].to_list() == [31, 25, 36, 28]
        assert out["city"].to_list() == ["", "LA", "Boston", "Chicago"]
        assert step.label == "Edit 4 cells in age, city"
        assert not step.stateful
        # Lazily too, with new rows at the end
        step = Step(
            "edit_cells",
            {
                "columns": ["name", "age"],
                "rows": [1, None],
                "values": [["Bo", None], ["Eve", "40"]],
            },
        )
        out = step.apply(df.lazy()).collect()
        assert out["name"].to_list() == ["Alice", "Bo", "Charlie", "Diana", "Eve"]
        assert out["age"].to_list() == [30, None, 35, 28, 40]
        assert out["city"][4] is None
        assert step.stateful
        assert step.label == "Edit 2 cells in name, age and add 1 row"

    def test_edit_cells_broadcasts_a_value(self, df):
        step = Step("edit_cells", {"columns": ["age", "revenue"], "rows": [0, 3], "value": " 1 "})
        out = step.apply(df)
        assert out["age"].to_list() == [1, 25, 35, 1]
        assert out["revenue"].to_list() == [1.0, -5.0, 250.0, 1.0]
        assert step.label == "Set 4 cells in age, revenue to ' 1 '"
        clear = Step("edit_cells", {"columns": ["age", "city"], "rows": [1], "value": None})
        assert clear.apply(df).row(1) == ("Bob", None, None, -5.0)
        assert clear.label == "Clear 2 cells in age, city"
        rows = Step(
            "edit_cells", {"columns": ["name"], "rows": [None, None], "values": [["A"], ["B"]]}
        )
        assert rows.label == "Add 2 rows"

    def test_edit_cells_validation(self, df):
        for params, error in [
            (
                {"columns": ["age"], "rows": [0], "values": [["abc"]]},
                r"'abc' isn't a valid Int64 \(age\)",
            ),
            ({"columns": ["age"], "rows": [9], "value": 1}, r"Row 9 is out of range \(0..3\)"),
            ({"columns": ["age"], "rows": [0, 0], "value": 1}, "more than once"),
            ({"columns": ["age"], "rows": [], "value": 1}, "at least one row"),
            ({"columns": ["age"], "rows": [0], "values": [[1, 2]]}, r"a list per row \(1 row\)"),
            ({"columns": ["age"], "rows": [0]}, "needs 'values'"),
            ({"columns": ["age"], "rows": [0], "value": 1, "dtypes": []}, "a type for each column"),
            ({"columns": ["nope"], "rows": [0], "value": 1}, "not found: nope"),
        ]:
            with pytest.raises(StepError, match=error):
                Step("edit_cells", params).apply(df)

    def test_cast_parses_text(self, gaps):
        out = Step("cast", {"columns": {"d": "Date", "b": "Boolean"}, "strict": False}).apply(gaps)
        assert out["d"].to_list() == [
            dt.date(2026, 1, 2), None, dt.date(2026, 1, 3), dt.date(2026, 1, 5), None,
        ]  # fmt: skip
        assert out["b"].to_list() == [True, False, None, True, None]
        with pytest.raises(StepError, match="failed: 'bad' in d doesn't fit Date$"):
            Step("cast", {"columns": {"d": "Date"}}).apply(gaps)
        with pytest.raises(StepError, match="'maybe' in b doesn't fit Boolean$"):
            Step("cast", {"columns": {"b": "Boolean"}}).apply(gaps)
        with pytest.raises(StepError, match=r"'a' in s doesn't fit Int64 \(nor does 1 other\)"):
            Step("cast", {"columns": {"s": "Int64"}}).apply(gaps)
        step = Step("cast", {"columns": {"d": "Date"}})
        lazy = step.apply(gaps.lazy())
        with pytest.raises(pl.exceptions.PolarsError):
            lazy.collect()  # Lazily, the error waits for the rows
        with pytest.raises(StepError, match="'bad' in d doesn't fit Date"):
            diff_step(gaps.lazy(), step)  # Which a preview reads

    def test_edit_cell_reads_text_as_the_column_type(self, gaps):
        out = Step("edit_cell", {"row": 1, "column": "when", "value": "2027-03-04"}).apply(gaps)
        assert out["when"][1] == dt.date(2027, 3, 4)
        out = Step("edit_cell", {"row": 1, "column": "ok", "value": "no"}).apply(gaps)
        assert out["ok"][1] is False
        with pytest.raises(StepError, match="failed"):
            Step("edit_cell", {"row": 1, "column": "when", "value": "soon"}).apply(gaps)

    def test_typed_value(self):
        assert typed_value("41", pl.Int64) == 41
        assert typed_value(" 2.5 ", pl.Float64) == 2.5
        assert typed_value("yes", pl.Boolean) is True
        assert typed_value("2026-01-02", pl.Date) == "2026-01-02"  # Dates stay text
        assert typed_value(" x ", pl.String) == " x "
        with pytest.raises(StepError, match="isn't a valid Int64"):
            typed_value("2.5", pl.Int64)
        with pytest.raises(StepError, match="isn't a valid Date"):
            typed_value("soon", pl.Date)

    def test_dedupe_ignores_row_ids(self):
        df = pl.DataFrame({"__sweet_row": [0, 1, 2], "a": [1, 1, 2]})
        assert Step("dedupe", {}).apply(df)["__sweet_row"].to_list() == [0, 2]
        assert Step("dedupe", {"keep": "last"}).apply(df)["__sweet_row"].to_list() == [1, 2]

    def test_parse_dtype(self):
        assert parse_dtype("int") == pl.Int64
        assert parse_dtype("Datetime(time_unit='ms')") == pl.Datetime("ms")
        assert parse_dtype("Datetime(time_unit='us', time_zone=None)") == pl.Datetime("us")
        assert parse_dtype("List(Int64)") == pl.List(pl.Int64)
        for code in ["__import__('os')", "Datetime(open('x'))", "List(1)"]:
            with pytest.raises(StepError, match="Unknown data type"):
                parse_dtype(code)


class TestExpressionSafety:
    def test_rejects_dunder(self):
        with pytest.raises(StepError, match="private"):
            eval_polars_expr("pl.col('a').__class__")

    def test_rejects_import(self):
        with pytest.raises(StepError):
            eval_polars_expr("__import__('os')")

    def test_no_dangerous_builtins(self):
        with pytest.raises(StepError, match="Could not evaluate"):
            eval_polars_expr("open('x')")

    def test_must_return_expr(self):
        with pytest.raises(StepError, match="Expected a Polars expression"):
            eval_polars_expr("1 + 1")

    def test_safe_builtins_available(self):
        assert isinstance(eval_polars_expr("pl.lit(len([1, 2]))"), pl.Expr)


class TestStepSerialization:
    def test_round_trip(self):
        step = Step("cast", {"columns": {"a": "Int64"}}, author="agent:claude", enabled=False)
        again = Step.from_dict(step.to_dict())
        assert again == step

    def test_defaults_omitted(self):
        d = Step("filter", {"sql": "a > 1"}, id="abc").to_dict()
        assert d == {"id": "abc", "kind": "filter", "params": {"sql": "a > 1"}}

    def test_missing_kind(self):
        with pytest.raises(StepError, match="missing 'kind'"):
            Step.from_dict({"params": {}})


class TestCustomStepType:
    def test_plugin_style_registration(self, df):
        @step_type("upper_test")
        class UpperStep(StepType):
            required = ("column",)

            def apply(self, df, params):
                return df.with_columns(pl.col(params["column"]).str.to_uppercase())

            def to_polars(self, params):
                return f"df.with_columns(pl.col({params['column']!r}).str.to_uppercase())"

        try:
            step = Step("upper_test", {"column": "name"})
            assert step.apply(df)["name"][0] == "ALICE"
            assert_frame_equal(run_code(step.to_polars(), df), step.apply(df))
        finally:
            STEP_TYPES.unregister("upper_test")


# -----------------------------------------------------------------------------
# Pipelines
# -----------------------------------------------------------------------------


@pytest.fixture
def csv_file(tmp_path, df):
    path = tmp_path / "people.csv"
    df.write_csv(path)
    return path


@pytest.fixture
def pipeline(csv_file, df):
    return Pipeline(
        name="clean-people",
        source={"path": str(csv_file), "format": "csv"},
        schema={c: str(t) for c, t in df.schema.items()},
        steps=[
            Step("filter", {"sql": "revenue > 0"}),
            Step("mutate", {"column": "rev_k", "sql": "revenue / 1000"}),
            Step("cast", {"columns": {"age": "Float64"}}),
            Step("rename", {"mapping": {"city": "metro"}}),
            Step("sort", {"columns": ["age"]}),
        ],
    )


class TestPipeline:
    def test_run_from_source(self, pipeline, df):
        out = pipeline.run()
        assert out.columns == ["name", "age", "metro", "revenue", "rev_k"]
        assert out["name"].to_list() == ["Diana", "Alice", "Charlie"]

    def test_run_upto(self, pipeline, df):
        assert pipeline.run(df, upto=1).height == 3
        assert "rev_k" not in pipeline.run(df, upto=1).columns
        assert_frame_equal(pipeline.run(df, upto=0), df)

    def test_disabled_steps_skipped(self, pipeline, df):
        pipeline.steps[0].enabled = False
        assert pipeline.run(df).height == 4

    def test_yaml_round_trip(self, pipeline, tmp_path):
        path = pipeline.save(tmp_path / "p.sweet.yaml")
        again = Pipeline.load(path)
        assert again.to_dict() == pipeline.to_dict()
        assert_frame_equal(again.run(), pipeline.run())

    def test_yaml_is_readable(self, pipeline):
        text = pipeline.to_yaml()
        assert "- do: filter revenue > 0\n" in text
        assert "- do: rename city -> metro\n" in text

    def test_yaml_ends_its_last_line(self, pipeline):
        """A saved pipeline is a text file, whose last line ends (`cat` it, and the prompt is
        on a line of its own)."""
        for text in (pipeline.to_yaml(), pipeline.to_dbt_sources()):
            assert text.endswith("\n") and not text.endswith("\n\n")

    def test_future_version_rejected(self):
        with pytest.raises(StepError, match="newer than this Sweet supports"):
            Pipeline.from_dict({"version": 99, "steps": []})

    def test_polars_script_reproduces_result(self, pipeline, tmp_path):
        out_path = tmp_path / "out.parquet"
        script = pipeline.to_polars_script(output=str(out_path))
        exec(compile(script, "pipeline.py", "exec"), {})
        assert_frame_equal(pl.read_parquet(out_path), pipeline.run())

    def test_sql_reproduces_result(self, pipeline):
        result = pl.from_arrow(duckdb.connect().sql(pipeline.to_sql()).to_arrow_table())
        assert_frame_equal(result, pipeline.run(), check_dtypes=False)

    def test_notes_are_comments_in_the_code(self, pipeline, tmp_path):
        """`compile` used to drop them."""
        pipeline.steps[1].note = "In thousands, for the report"
        script = pipeline.to_polars_script()
        assert "# Step 2: mutate rev_k = revenue / 1000\n# In thousands, for the report\n" in script
        sql = pipeline.to_sql()
        assert '  -- In thousands, for the report\n  "step_2" AS (' in sql
        result = pl.from_arrow(duckdb.connect().sql(sql).to_arrow_table())
        assert_frame_equal(result, pipeline.run(), check_dtypes=False)
        assert "-- mutate rev_k = revenue / 1000\n-- In thousands, for the report\n" in (
            pipeline.to_dbt()
        )
        notebook = pipeline.to_marimo()
        assert "    # In thousands, for the report\n    def _step(df):" in notebook
        compile(notebook, "notebook.py", "exec")
        assert script.count("# In") == 1  # (Only the step that has one)

    def test_sql_export_names_offending_steps(self, pipeline):
        pipeline.steps.append(Step("polars", {"code": "df.head(1)"}))
        with pytest.raises(NotExportable, match="polars"):
            pipeline.to_sql()

    def test_sql_with_sql_step(self, csv_file, df):
        p = Pipeline(
            source={"path": str(csv_file)},
            steps=[
                Step("filter", {"sql": "age < 35"}),
                Step("sql", {"query": "SELECT city, sum(revenue) AS total FROM df GROUP BY city"}),
            ],
        )
        result = pl.from_arrow(duckdb.connect().sql(p.to_sql()).to_arrow_table())
        assert_frame_equal(result.sort("city"), p.run().sort("city"), check_dtypes=False)

    def test_run_without_source_needs_df(self):
        with pytest.raises(StepError, match="no file source"):
            Pipeline(steps=[]).run()
