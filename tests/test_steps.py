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
    eval_polars_expr,
    parse_dtype,
    step_type,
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
]


@pytest.mark.parametrize("step", FILL_CASES, ids=lambda s: s.label)
def test_polars_rendering_matches_apply_with_nulls_and_text(step, gaps):
    expected = step.apply(gaps)
    assert_frame_equal(run_code(step.to_polars(), gaps), expected)
    assert_frame_equal(run_statements(step.to_polars_statements(), gaps), expected)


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


@pytest.mark.parametrize(
    "step",
    [
        Step("filter", {"expr": "pl.col('age') > 1"}),
        Step("mutate", {"column": "x", "expr": "pl.lit(1)"}),
        Step("edit_cell", {"row": 0, "column": "age", "value": 1}),
        Step("delete_rows", {"rows": [0]}),
        Step("fill", {"columns": ["age"], "strategy": "down"}),
        Step("dedupe", {}),
        Step("polars", {"code": "df.head(1)"}),
    ],
    ids=lambda s: s.kind,
)
def test_non_sql_steps_raise_not_exportable(step, df):
    with pytest.raises(NotExportable, match="can't be exported to SQL"):
        step.to_sql('"input"', df.columns)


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
        with pytest.raises(StepError, match="missing parameter"):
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
        assert Step("filter", {"sql": "a > 1"}).label == "Filter: a > 1"
        assert Step("sort", {"columns": ["a"]}).label == "Sort by: a (asc)"
        assert Step("select", {"columns": ["a"]}, description="Keep a").label == "Keep a"

    def test_stateful_flags(self):
        assert not Step("filter", {"sql": "a"}).stateful
        assert not Step("mutate", {"column": "a", "sql": "1"}).stateful
        assert Step("sort", {"columns": ["a"]}).stateful
        assert Step("sql", {"query": "select 1"}).stateful
        assert not Step("fill", {"columns": ["a"], "value": 0}).stateful
        assert Step("fill", {"columns": ["a"], "strategy": "down"}).stateful

    def test_new_labels(self):
        assert Step("move", {"columns": ["a", "b"], "to": "first"}).label == "Move: a, b first"
        assert Step("move", {"columns": ["a"], "after": "c"}).label == "Move: a after c"
        assert Step("fill", {"columns": ["a"], "value": 0}).label == "Fill: a with 0"
        assert Step("fill", {"columns": ["a"], "strategy": "up"}).label == "Fill: a up"
        assert Step("dedupe", {"keep": "last"}).label == "Dedupe (keep last)"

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
        assert ordered.label == "Fill: x down in order of k"

    def test_fill_value_must_fit_the_column(self, gaps):
        with pytest.raises(StepError, match="isn't a whole number"):
            Step("fill", {"columns": ["x"], "value": 0.5}).apply(gaps)
        with pytest.raises(StepError, match="failed"):
            Step("fill", {"columns": ["x"], "value": "lots"}).apply(gaps)
        with pytest.raises(StepError, match="needs a 'value'"):
            Step("fill", {"columns": ["x"]}).apply(gaps)
        with pytest.raises(StepError, match="strategy must be"):
            Step("fill", {"columns": ["x"], "strategy": "sideways"}).apply(gaps)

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
        assert "kind: filter" in text
        assert "sql: revenue > 0" in text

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
