"""Tests for sweet.core.text_form (steps as lines: read, written, split, and completed), and
where lines are taken: `Workspace.do`, the pipeline file, and `sweet do`."""

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from sweet import cli
from sweet.core.pipeline import Pipeline
from sweet.core.steps import Step, StepError
from sweet.core.table_steps import TableStep
from sweet.core.text_form import (
    EXTRAS,
    FORMS,
    KEYWORDS,
    TABLE_FORMS,
    complete,
    exact_line,
    parse_step,
    split_steps,
    step_line,
)
from sweet.core.text_form import _canonical as canonical
from sweet.core.workspace import Workspace

#: Every column the forms' examples name
COLUMNS = [
    "order_id", "region", "revenue", "cost", "jan", "feb", "dec", "name", "first", "last",
    "age", "ts", "email", "month", "qty", "order_date", "notes", "internal_id", "amt",
    "cust", "total", "customer_id", "unit price",
]  # fmt: skip


@pytest.mark.parametrize("verb", list(FORMS))
def test_every_example_reads_and_writes_back(verb):
    form, example = FORMS[verb]
    assert form.startswith(verb) and example.startswith(verb)
    step = parse_step(example, COLUMNS)
    assert step.kind == verb
    step.validate()
    line = step_line(step)
    assert line is not None
    again = parse_step(line, COLUMNS)
    assert canonical(verb, again.params) == canonical(verb, step.params)


@pytest.mark.parametrize("verb", list(TABLE_FORMS))
def test_every_table_example_reads_and_writes_back(verb):
    form, example = TABLE_FORMS[verb]
    assert form.startswith(verb) and example.startswith(verb)
    columns = [*COLUMNS, "units", "growth", "quarter"]
    step = parse_step(example, columns)
    assert isinstance(step, TableStep) and step.kind == verb
    step.validate()
    line = step_line(step)
    assert line is not None
    again = parse_step(line, columns)
    assert canonical(verb, again.params) == canonical(verb, step.params)


def test_data_and_table_verbs_are_apart():
    assert not set(FORMS) & set(TABLE_FORMS)


def test_every_verb_with_words_has_keywords_and_every_extra_is_a_verb():
    assert set(KEYWORDS) <= set(FORMS) | set(TABLE_FORMS)
    assert set(EXTRAS) <= set(FORMS) | set(TABLE_FORMS)


@pytest.mark.parametrize(
    ("line", "kind", "params"),
    [
        ("filter revenue > 0", "filter", {"sql": "revenue > 0"}),
        ("FILTER revenue > 0", "filter", {"sql": "revenue > 0"}),  # (Words ignore case)
        ("sort -revenue, region", "sort", {"columns": ["revenue", "region"],
                                           "descending": [True, False]}),
        ("sort revenue desc, region desc nulls last", "sort",
         {"columns": ["revenue", "region"], "descending": True, "nulls_last": True}),
        ("sort Revenue", "sort", {"columns": ["revenue"]}),  # (A column, ignoring case)
        ('sort "unit price"', "sort", {"columns": ["unit price"]}),
        ('select "say ""hi"""', "select", {"columns": ['say "hi"']}),
        ("select jan..dec, name", "select", {"columns": ["jan", "feb", "dec", "name"]}),
        ("drop notes", "drop", {"columns": ["notes"]}),
        ("rename amt -> amount, cust to customer", "rename",
         {"mapping": {"amt": "amount", "cust": "customer"}}),
        ("rename amt → amount", "rename", {"mapping": {"amt": "amount"}}),
        ("move total, cost to first", "move", {"columns": ["total", "cost"], "to": "first"}),
        ("move total last", "move", {"columns": ["total"], "to": "last"}),
        ("move total before revenue", "move", {"columns": ["total"], "before": "revenue"}),
        ("cast qty, age: Int64, ts: Datetime(time_unit='ms') numbers in text or null", "cast",
         {"columns": {"qty": "Int64", "age": "Int64", "ts": "Datetime(time_unit='ms')"},
          "numbers": True, "strict": False}),
        ("cast ts: pl.Date", "cast", {"columns": {"ts": "pl.Date"}}),
        ("cast order_date, ts: Date as '%m/%d/%Y', qty: Int64 or null", "cast",
         {"columns": {"order_date": "Date", "ts": "Date", "qty": "Int64"},
          "formats": {"order_date": "%m/%d/%Y", "ts": "%m/%d/%Y"}, "strict": False}),
        ("fill region with 'Unknown'", "fill", {"columns": ["region"], "value": "Unknown"}),
        ("fill qty with -1.5", "fill", {"columns": ["qty"], "value": -1.5}),
        ("fill qty with null", "fill", {"columns": ["qty"], "value": None}),
        ("fill region down in order of -ts, name", "fill",
         {"columns": ["region"], "strategy": "down", "order_by": ["ts", "name"],
          "descending": [True, False]}),
        ("fill region up", "fill", {"columns": ["region"], "strategy": "up"}),
        ("replace 'N/A' with null in region", "replace",
         {"columns": ["region"], "find": "N/A", "replace": None}),
        ("replace cells 0 with 1 in qty", "replace",
         {"columns": ["qty"], "find": "0", "replace": 1, "match": "cell"}),
        (r"replace regex '^\s+' with '' in name ignoring case", "replace",
         {"columns": ["name"], "find": r"^\s+", "replace": "", "match": "regex",
          "ignore_case": True}),
        ("replace 'it''s' with 'it is' in notes", "replace",
         {"columns": ["notes"], "find": "it's", "replace": "it is"}),
        ('mutate "net revenue" = revenue - cost', "mutate",
         {"column": "net revenue", "sql": "revenue - cost"}),
        ("dedupe", "dedupe", {}),
        ("dedupe keep last", "dedupe", {"keep": "last"}),
        ("dedupe on email, name", "dedupe", {"columns": ["email", "name"]}),
        ("aggregate total = sum(revenue)", "aggregate", {"aggs": {"total": "sum(revenue)"}}),
        ("aggregate by = count()", "aggregate", {"aggs": {"by": "count()"}}),  # (Named "by")
        ("aggregate by region, month: n = count(), top = max(revenue, cost)", "aggregate",
         {"aggs": {"n": "count()", "top": "max(revenue, cost)"}, "by": ["region", "month"]}),
        ("count region", "count", {"columns": ["region"]}),
        ('count Region, "unit price"', "count", {"columns": ["region", "unit price"]}),
        ("pivot by month: count()", "pivot", {"on": "month", "agg": "count"}),
        ("pivot region by month: revenue", "pivot",
         {"on": "month", "values": "revenue", "index": ["region"]}),
        ("pivot region by month: SUM(revenue)", "pivot",
         {"on": "month", "values": "revenue", "agg": "sum", "index": ["region"]}),
        ("unpivot jan, feb keeping region", "unpivot",
         {"columns": ["jan", "feb"], "index": ["region"]}),
        ("split name by ' ' into first, last keep", "split",
         {"column": "name", "by": " ", "into": ["first", "last"], "keep": True}),
        ("combine first, last into name with ', ' keep", "combine",
         {"columns": ["first", "last"], "into": "name", "separator": ", ", "keep": True}),
        ("bin age every 10 closed left into band", "bin",
         {"column": "age", "width": 10, "closed": "left", "into": "band"}),
        ("bin age at 18, 65.5", "bin", {"column": "age", "breaks": [18, 65.5]}),
        ("slice first 5", "slice", {"length": 5}),
        ("slice last 5", "slice", {"offset": -5}),
        ("slice from 10", "slice", {"offset": 10}),
        ("slice 5 from -10", "slice", {"offset": -10, "length": 5}),
        ("sample 100 seed 3", "sample", {"n": 100, "seed": 3}),
        ("sample 12.5%", "sample", {"fraction": 0.125}),
        ('join "my customers.csv" as csv on customer_id inner', "join",
         {"path": "my customers.csv", "format": "csv", "on": ["customer_id"], "how": "inner"}),
        ("concat more/orders.parquet", "concat", {"path": "more/orders.parquet"}),
        ("window_agg every 1d of ts by region: n = count()", "window_agg",
         {"time": "ts", "every": "1d", "aggs": {"n": "count()"}, "by": ["region"]}),
        ("sql select * from df where qty > 1", "sql", {"query": "select * from df where qty > 1"}),
        ("polars df.head(5)", "polars", {"code": "df.head(5)"}),
    ],
)  # fmt: skip
def test_lines_read_as_steps(line, kind, params):
    step = parse_step(line, COLUMNS)
    assert (step.kind, step.params) == (kind, params)
    again = parse_step(step_line(step), COLUMNS)
    assert canonical(kind, again.params) == canonical(kind, params)


def test_a_schema_records_the_types_the_forms_record():
    schema = {"qty": "Int64", "region": "String"}
    assert parse_step("fill qty with 0", schema).params == {
        "columns": ["qty"], "value": 0, "dtype": "Int64"
    }  # fmt: skip
    assert parse_step("replace cells 0 with null in qty", schema).params["dtypes"] == {
        "qty": "Int64"
    }
    # (Without the types, the step reads the value as the cells are)
    assert "dtype" not in parse_step("fill qty with 0", list(schema)).params


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("", "Write a step, like filter revenue > 0"),
        ("filtr a > 0", r"Unknown step 'filtr'. Did you mean filter\? Steps are: filter, sort,"),
        ("42", "Unknown step '42'"),
        ("sort 'region'", 'Names go in double quotes, like "unit price"'),
        ('fill region with "Unknown"', "Text goes in single quotes, like 'East'"),
        ("cast qty: Int46", r"Unknown type 'Int46' \(did you mean Int64\?\)"),
        ("cast ts: Datetime(time_unit='ms'", r"has no closing \)"),
        ("cast ts: Date as", "expected a format, like '%m/%d/%Y'"),
        ("select dec..jan", "In dec..jan, dec comes after jan"),
        ("select jan..nope", "Column not found: nope"),
        ('select "unit price', "The quotes at \"unit price aren't closed"),
        ("sort revenue extra", 'After "sort revenue": didn\'t expect "extra"'),
        ("move total somewhere",
         'expected "first", "last", "before", or "after", not "somewhere"'),
        ("rename amt amount", 'expected "->" and the new name, not "amount"'),
        ("aggregate t = sum(qty), t = count()", "'t' is named twice"),
        ("aggregate t = ", "expected a SQL aggregate"),
        ("pivot by month: total(qty)", "A pivot combines values with first, last, sum"),
        ("slice last 0", 'After "slice last": expected how many rows, not "0"'),
        ("slice first 1.5", "expected how many rows"),
        ("sample -5", "expected how many rows, or a percent like 10%"),
        ("sample 0.1", "Write a share of the rows as a percent, like: sample 10%"),
        ("join x.csv", 'After "join x.csv": expected "on"'),
        ("select", 'After "select": expected a column. Write it like: select order_id'),
        ("count", 'After "count": expected a column. Write it like: count region, month'),
    ],
)  # fmt: skip
def test_errors_say_what_was_expected(line, error):
    with pytest.raises(StepError, match=error):
        parse_step(line, COLUMNS)


def test_ranges_need_the_columns():
    with pytest.raises(StepError, match="jan..dec needs the sheet's columns"):
        parse_step("select jan..dec")
    # A bare name is taken as written without them
    assert parse_step("sort Revenue").params == {"columns": ["Revenue"]}


def test_names_that_are_words_or_odd_are_quoted():
    assert step_line(Step("select", {"columns": ["unit price", "a-b", "ok_1"]})) == (
        'select "unit price", "a-b", ok_1'
    )
    pivot = Step("pivot", {"index": ["by"], "on": "x", "values": "v"})
    assert step_line(pivot) == 'pivot "by" by x: v'
    assert parse_step(step_line(pivot)).params["index"] == ["by"]
    assert step_line(Step("concat", {"path": "my file.csv"})) == "concat 'my file.csv'"
    assert step_line(Step("concat", {"path": "on"})) == "concat 'on'"


def test_steps_no_line_says():
    for step in [
        Step("edit_cell", {"row": 0, "column": "a", "value": 1}),
        Step("filter", {"expr": "pl.col('a') > 0"}),
        Step("mutate", {"column": "b", "expr": "pl.col('a') * 2"}),
        Step("polars", {"code": "x = 1\ndf"}),
        Step("dedupe", {"keep": "none"}),
        Step("fill", {"columns": ["a"], "value": float("nan")}),
        Step("teleport", {}),
    ]:
        assert step_line(step) is None, step
        assert exact_line(step) is None


def test_exact_lines_keep_the_extras():
    assert exact_line(Step("fill", {"columns": ["qty"], "value": 0, "dtype": "Int64"})) == (
        "fill qty with 0", {"dtype": "Int64"}
    )  # fmt: skip
    assert exact_line(Step("mutate", {"column": "m", "sql": "a - b", "position": 0})) == (
        "mutate m = a - b", {"position": 0}
    )  # fmt: skip
    assert exact_line(Step("sql", {"query": "select * from t", "table": "t"})) == (
        "sql select * from t", {"table": "t"}
    )  # fmt: skip
    # One name is a list of it, and flags all the same are that flag
    assert exact_line(Step("sort", {"columns": "a", "descending": [True]})) == ("sort -a", {})


def test_a_line_that_reads_as_another_step_isnt_exact():
    """A param the line doesn't say (and isn't an extra) makes it not the step's line."""
    odd = Step("rename", {"mapping": {"a": "b"}, "extra": 1})
    assert step_line(odd) == "rename a -> b"
    assert exact_line(odd) is None
    # (A name like a range is quoted, so it reads back as the name)
    assert exact_line(Step("select", {"columns": ["a..b"]})) == ('select "a..b"', {})


@pytest.mark.parametrize(
    ("text", "steps"),
    [
        ("filter a > 0 | sort b", ["filter a > 0", "sort b"]),
        ("mutate x = a || b", ["mutate x = a || b"]),  # (SQL's concatenation)
        ("filter name = 'a|b'", ["filter name = 'a|b'"]),
        ('select "a|b"', ['select "a|b"']),
        ("polars df.filter((pl.col('a') > 0) | (pl.col('b') > 0))",
         ["polars df.filter((pl.col('a') > 0) | (pl.col('b') > 0))"]),
        ("sort b |", ["sort b"]),
        ("", []),
        (
            """
            filter a > 0
            # a note

            aggregate by region:
                total = sum(revenue),
                n = count()
            sort -total
            """,
            ["filter a > 0", "aggregate by region: total = sum(revenue), n = count()",
             "sort -total"],
        ),
    ],
)  # fmt: skip
def test_split_steps(text, steps):
    assert split_steps(text) == steps


@pytest.mark.parametrize(
    ("text", "columns", "completed", "choices", "start"),
    [
        ("fil", [], "filter", ["filter", "fill"], 0),
        ("  so", [], "  sort", ["sort", "source"], 2),  # (A table step's verb too)
        ("sort re", ["region", "revenue"], "sort region", ["region", "revenue"], 5),
        ('sort "un', ["unit price", "Units"], 'sort "unit price"', ['"unit price"'], 5),
        ("filter revenue > 0 | sort Un", ["unit price", "Units"],
         "filter revenue > 0 | sort Units", ['"unit price"', "Units"], 26),
        ("cast x: Int", ["x"], "cast x: Int64", ["Int64", "Int32", "Int16", "Int8"], 8),
        ("sort x de", ["x"], "sort x desc", ["desc"], 7),
        ("filter x = 'Ea", ["x"], None, [], 0),  # (In text)
        ("slice first 10", [], None, [], 0),  # (A number)
        ("frobnicate x", ["x"], None, [], 0),
    ],
)  # fmt: skip
def test_complete(text, columns, completed, choices, start):
    completion = complete(text, columns)
    assert completion.text == completed
    assert completion.choices == choices
    if choices:  # (A choice replaces the line from `start`)
        assert completion.start == start
        assert completion.text[start:] in choices


def test_complete_says_the_form():
    assert complete("").choices == list(FORMS) + list(TABLE_FORMS)
    assert complete("").form is None
    assert complete("fil").form is None  # (Two verbs fit)
    assert complete("filt").form == FORMS["filter"][0]
    assert complete("sort ").form == FORMS["sort"][0]
    assert complete("sort x de", ["x"]).form == FORMS["sort"][0]
    assert complete("stri").form == TABLE_FORMS["stripe"][0]


# -- where lines are taken ------------------------------------------------------------


@pytest.fixture
def ws():
    return Workspace().load_df(
        pl.DataFrame(
            {
                "region": ["East", "West", "East", None],
                "Revenue": [120.0, -5.0, 80.0, 40.0],
                "unit price": [1.5, 2.0, 2.5, 3.0],
            }
        ),
        name="sales",
    )


def test_workspace_do(ws):
    assert ws.do("filter Revenue > 0 | sort -revenue") is ws  # (A column, ignoring case)
    assert ws.df["Revenue"].to_list() == [120.0, 80.0, 40.0]
    assert [s.label for s in ws.steps()] == ["filter Revenue > 0", "sort -Revenue"]
    # Each line is read with the columns the one before left
    ws.do('mutate total = Revenue * "unit price"\nselect region..total')
    assert ws.df.columns == ["region", "Revenue", "unit price", "total"]
    assert ws.steps()[-1].params == {"columns": ["region", "Revenue", "unit price", "total"]}
    ws.do("sort total", author="agent:x")
    assert ws.steps()[-1].author == "agent:x"


def test_workspace_do_applies_all_or_none(ws):
    ws.do("filter Revenue > 0")
    ws.undo()
    assert ws.can_redo
    with pytest.raises(StepError, match=r"^Step 3 of 3 \(sort nope\): .*not found: nope"):
        ws.do("drop region | sort Revenue | sort nope")
    assert ws.steps() == [] and ws.df.height == 4
    assert not ws.can_redo  # (Applying cleared it, and the steps undone were never done)
    with pytest.raises(StepError, match=r"^After \"sort\": expected a column"):
        ws.do("sort")
    with pytest.raises(StepError, match="Write a step"):
        ws.do("  \n# just a note\n")


def test_missing_columns_say_what_they_look_like(ws):
    with pytest.raises(StepError, match=r"not found: Revenu \(did you mean Revenue\?\)"):
        ws.do("sort Revenu")
    # (In SQL, from Polars' error or DuckDB's)
    with pytest.raises(StepError, match=r"revenu \(did you mean Revenue\?\)") as e:
        ws.do("filter revenu > 0")
    assert "filter revenu" not in str(e.value)  # (The line says it, where it was written)
    with pytest.raises(StepError, match=r"not found: Regoin \(did you mean region\?\)"):
        Step("sort", {"columns": ["Regoin"]}).apply(ws.df)
    with pytest.raises(StepError, match="There's no table sales: the query reads the data as df"):
        ws.do("sql select * from sales")
    with pytest.raises(StepError, match="the query reads the data as t"):
        Step("sql", {"query": "select * from orders", "table": "t"}).apply(ws.df)


def test_a_join_of_an_open_sheet_reads_its_file(tmp_path, monkeypatch):
    """It read the sheet's name as a file: "Cannot detect format from extension ''"."""
    monkeypatch.chdir(tmp_path)
    pl.DataFrame({"id": [1, 2, 3], "amount": [10, 20, 30]}).write_csv("orders.csv")
    pl.DataFrame({"id": [1, 3], "name": ["Ann", "Cy"]}).write_parquet("customers.parquet")
    ws = Workspace()
    ws.read_sheets("orders.csv")
    ws.read_sheets("customers.parquet")
    ws.switch("orders")
    ws.do("join customers on id")
    assert ws.df.rows() == [(1, 10, "Ann"), (2, 20, None), (3, 30, "Cy")]
    assert ws.steps()[-1].params["path"] == "customers.parquet"
    assert ws.steps()[-1].label == "join customers.parquet on id"
    ws.undo()
    ws.do("concat customers")
    assert ws.df.height == 5
    ws.undo()
    # (A sheet with steps isn't its file: SQL over the sheets reads it as it is)
    ws.switch("customers")
    ws.do("filter id > 1")
    ws.switch("orders")
    with pytest.raises(StepError, match=r"the sheet customers has steps\. Q writes SQL over"):
        ws.do("join customers on id")
    with pytest.raises(StepError, match="union all by name select \\* from customers"):
        ws.do("concat customers")


def test_the_pipeline_file_writes_lines(ws, tmp_path):
    ws.do("filter Revenue > 0 | mutate double = Revenue * 2")
    ws.apply_step(Step("fill", {"columns": ["region"], "value": "?", "dtype": "String"}))
    ws.apply_step(Step("edit_cell", {"row": 0, "column": "region", "value": "North"}))
    pipeline = ws.pipeline()
    data = pipeline.to_dict()
    assert data["version"] == 2
    steps = data["steps"]
    assert [s.get("do") for s in steps] == [
        "filter Revenue > 0", "mutate double = Revenue * 2", "fill region with '?'", None,
    ]  # fmt: skip
    assert steps[2]["params"] == {"dtype": "String"}  # (What the line doesn't say)
    assert steps[3]["kind"] == "edit_cell" and "do" not in steps[3]
    assert "- do: filter Revenue > 0\n" in pipeline.to_yaml()
    again = Pipeline.from_yaml(pipeline.to_yaml())
    assert again.to_dict() == data
    assert [(s.kind, s.params) for s in again.steps] == [
        (s.kind, s.params) for s in pipeline.steps
    ]
    # Without a line, a pipeline is still written as version 1, which older Sweets read
    only_edits = Pipeline(steps=[Step("edit_cell", {"row": 0, "column": "a", "value": 1})])
    assert only_edits.to_dict()["version"] == 1


def test_steps_from_their_lines():
    assert Step.from_dict("sort -a").params == {"columns": ["a"], "descending": True}
    step = Step.from_dict({"do": "fill a with 0", "params": {"dtype": "Int64"}, "id": "x1"})
    assert (step.kind, step.params, step.id) == (
        "fill", {"columns": ["a"], "value": 0, "dtype": "Int64"}, "x1"
    )  # fmt: skip
    with pytest.raises(StepError, match="'do' \\(its line\\) or 'kind', not both"):
        Step.from_dict({"do": "sort a", "kind": "sort"})
    with pytest.raises(StepError, match="'do' is its line, as text"):
        Step.from_dict({"do": ["sort a"]})
    with pytest.raises(StepError, match="Unknown step 'srot'"):
        Pipeline.from_dict({"version": 2, "steps": [{"do": "srot a"}]})


# -- sweet do ----------------------------------------------------------------------------


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "sales.csv"
    pl.DataFrame(
        {"region": ["East", "West", "East"], "revenue": [120, -5, 80], "cost": [100, 1, 90]}
    ).write_csv(path)
    return path


def sweet(*args, input=None):
    return CliRunner().invoke(cli.main, [str(a) for a in args], input=input)


def test_sweet_do(sales_csv, tmp_path):
    result = sweet("do", sales_csv, "filter revenue > 0", "sort revenue | select region, revenue")
    assert result.exit_code == 0, result.output
    assert f"✓ 3 steps on {sales_csv}: 2 rows × 2 columns" in result.output
    assert "┌" in result.output and "East" in result.output  # (The rows)
    out, saved = tmp_path / "out.parquet", tmp_path / "clean.sweet.yaml"
    result = sweet("do", sales_csv, "mutate margin = revenue - cost", "-o", out, "--save", saved)
    assert result.exit_code == 0, result.output
    assert f"→ {out}" in result.output and f"replay it with `sweet run {saved}`" in result.output
    assert pl.read_parquet(out)["margin"].to_list() == [20, -6, -10]
    assert "- do: mutate margin = revenue - cost\n" in saved.read_text()
    replayed = sweet("run", saved, "-o", tmp_path / "again.parquet")
    assert replayed.exit_code == 0, replayed.output
    assert_frame_equal(pl.read_parquet(tmp_path / "again.parquet"), pl.read_parquet(out))


def test_sweet_do_from_stdin():
    result = sweet("do", "-", "filter n > 1", "--format", "csv", input="n,m\n1,a\n2,b\n3,c\n")
    assert result.exit_code == 0, result.output
    assert "✓ 1 step on -: 2 rows × 2 columns" in result.output


def test_sweet_do_errors(sales_csv, tmp_path):
    result = sweet("do", sales_csv)
    assert result.exit_code == 2
    assert 'Give steps to run, like "filter revenue > 0"' in result.output
    assert "  sort [-]col [desc], ... [nulls last]" in result.output  # (Every form)
    result = sweet("do", sales_csv, "sort revenue", "srot cost")
    assert result.exit_code == 2  # (Couldn't run)
    assert "Step 2 of 2 (srot cost): Unknown step 'srot'. Did you mean sort?" in result.output
    assert "Traceback" not in result.output
    result = sweet("do", tmp_path / "nope.csv", "sort a")
    assert result.exit_code == 2 and "Error" in result.output
    db = tmp_path / "two.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.sql("create table a as select 1 as x; create table b as select 2 as y")
    result = sweet("do", db, "sort x")
    assert result.exit_code == 2 and "has 2 tables (a, b): pass --table" in result.output
    result = sweet("do", db, "sort x", "--table", "a")
    assert result.exit_code == 0, result.output
