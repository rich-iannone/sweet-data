"""Mock clinical studies from trialforge (``trialforge://...``), and the tabulate step that
makes a demographics table of one."""

import subprocess
import sys

import polars as pl
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from sweet import cli
from sweet.core import databases, studies
from sweet.core.lesson import where
from sweet.core.pipeline import Pipeline
from sweet.core.sources import is_database
from sweet.core.steps import NotExportable, Step, StepError
from sweet.core.text_form import complete, exact_line, parse_step, step_line
from sweet.core.workspace import Workspace

pytest.importorskip("trialforge")

STUDY = "trialforge://parallel_continuous?seed=1"
DEMOGRAPHICS = (
    "tabulate AGE 'Age (years)', SEX 'Sex', RACE 'Race', HEIGHTBL 'Height (cm)' by TRT01P total"
)


@pytest.fixture
def adsl():
    return databases.connect(STUDY).read("ADSL")


@pytest.fixture
def small():
    """Two arms (and a row with none), a missing sex, and missing numbers."""
    return pl.DataFrame({
        "arm": ["A", "A", "B", None, "B"],
        "sex": ["F", None, "M", "F", "F"],
        "age": [30, 40, 50, 60, None],
        "wt": [60.5, 70.25, None, 80.0, 90.0],
    })  # fmt: skip


# -- the reader ------------------------------------------------------------------------


def test_a_target_is_a_design_and_its_parameters():
    target = "trialforge://parallel_continuous?n=120&seed=7&indication=hypertension&ratio=[1,2]"
    design, params, parts = studies.parse(target)
    assert design == "parallel_continuous"
    assert params == {"n": 120, "seed": 7, "indication": "hypertension", "ratio": [1, 2]}
    assert parts == ["n=120", "seed=7", "indication=hypertension", "ratio=[1,2]"]
    assert studies.parse("trialforge://")[:2] == ("", {})
    assert is_database(target) and is_database(STUDY)
    assert databases.database_format(STUDY) == "trialforge"
    assert not is_database("data?.csv")  # (A "?" in a file's name is still a glob)


def test_a_study_opens_as_its_datasets_adam_first():
    study = databases.connect(STUDY)
    assert isinstance(study, studies.Study) and study.name == "parallel_continuous"
    tables = study.tables()
    assert tables[:4] == ["ADSL", "ADAE", "ADLB", "ADVS"] and "DM" in tables
    adam = [studies.is_adam(t) for t in tables]
    assert adam == sorted(adam, reverse=True)
    adsl = study.read("ADSL")
    assert adsl.height == 300 and adsl["AGE"].dtype == pl.Int64
    assert adsl["TRT01P"].value_counts(sort=True)["count"].to_list() == [150, 150]
    assert isinstance(study.read("DM", lazy=True), pl.LazyFrame)
    assert study.source("ADSL") == {"uri": STUDY, "format": "trialforge", "table": "ADSL"}
    # A sheet's edits don't reach the study
    adsl[0, "AGE"] = 999
    assert study.read("ADSL")[0, "AGE"] != 999
    with pytest.raises(ValueError, match="has no table 'ADXX' .it has: ADSL, ADAE"):
        study.read("ADXX")


def test_a_study_without_a_seed_records_the_one_it_got():
    study = databases.connect("trialforge://parallel_continuous?n=40")
    assert study.target == f"trialforge://parallel_continuous?n=40&seed={study.study.seed}"
    again = databases.connect(study.target)
    assert_frame_equal(again.read("ADSL"), study.read("ADSL"))
    # (Made once: a seeded study is kept, an unseeded one is new each time)
    assert again.study is study.study
    assert databases.connect(study.target).study is study.study
    other = databases.connect("trialforge://parallel_continuous?n=40")
    assert other.study is not study.study and other.study.seed != study.study.seed


def test_a_study_that_cant_be_made_says_why(monkeypatch):
    with pytest.raises(ValueError, match="Name a study design: trialforge://parallel_continuous"):
        databases.connect("trialforge://")
    with pytest.raises(ValueError, match="Couldn't make the study"):
        databases.connect("trialforge://no_such_design?seed=1")
    with pytest.raises(ValueError, match="Couldn't make the study"):
        databases.connect("trialforge://parallel_continuous?seed=1&n=-5")
    monkeypatch.setitem(sys.modules, "trialforge", None)
    with pytest.raises(ValueError, match=r"pip install 'sweet-data\[trialforge\]'"):
        databases.connect("trialforge://parallel_continuous?seed=2")


def test_a_query_runs_duckdb_over_the_datasets():
    study = databases.connect(STUDY)
    arms = study.read(
        query="SELECT TRT01P, count(*) AS n FROM ADSL JOIN DM USING (USUBJID) GROUP BY 1 ORDER BY 1"
    )
    assert arms.rows() == [("Drug A 10 mg", 150), ("Placebo", 150)]
    with pytest.raises(ValueError, match="Only a single SELECT"):
        study.read(query="DROP TABLE ADSL")
    with pytest.raises(ValueError, match="NOPE"):
        study.read(query="SELECT * FROM NOPE")


def test_its_code_makes_the_study_again():
    study = databases.connect(STUDY)
    adsl = study.read("ADSL")
    for source, frame in [
        ({"uri": STUDY, "format": "trialforge", "table": "ADSL"}, adsl),
        ({"uri": STUDY, "format": "trialforge", "table": "DM"}, study.read("DM")),
        (
            {"uri": STUDY, "format": "trialforge", "query": "SELECT USUBJID, AGE FROM ADSL"},
            adsl.select("USUBJID", "AGE"),
        ),
    ]:
        imports, lines = databases.load_code(source, "out")
        scope = {}
        exec("\n".join(["import polars as pl", *imports, *lines]), scope)
        assert_frame_equal(scope["out"], frame, check_dtypes=False)
    assert lines[0] == "study = tf.study('parallel_continuous', seed=1)"
    assert studies.load_code({"uri": STUDY, "table": "DM"})[1] == [
        "df = tf.study('parallel_continuous', seed=1).sdtm['DM']"
    ]
    assert studies.r_code({"uri": STUDY, "table": "ADSL"}) == [
        'study <- trialforge::study("parallel_continuous", seed = 1)',
        'duckdb_register(con, "ADSL", study$adam[["ADSL"]])',
    ]
    many = studies.r_code({"uri": STUDY + "&ratio=[1,2]", "query": "SELECT 1"})
    assert many[0] == 'study <- trialforge::study("parallel_continuous", seed = 1, ratio = c(1, 2))'
    assert "duckdb_register(con, name, datasets[[name]])" in many[-1]


def test_a_pipeline_from_a_study(tmp_path):
    ws = Workspace().load("trialforge://parallel_continuous?n=60", table="ADSL")
    ws.do("filter AGE >= 50 | select USUBJID, AGE, TRT01P")
    pipeline = ws.pipeline()
    uri = pipeline.source["uri"]
    assert uri.startswith("trialforge://parallel_continuous?n=60&seed=")
    assert where(pipeline) == f"ADSL in {uri}"
    script = pipeline.to_python_script(output=str(tmp_path / "out.parquet"))
    assert "import trialforge as tf" in script
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path)
    assert_frame_equal(pl.read_parquet(tmp_path / "out.parquet"), ws.df)
    assert_frame_equal(Pipeline.from_yaml(pipeline.to_yaml()).run(), ws.df)
    r = pipeline.to_r_script()
    assert "study <- trialforge::study(" in r and 'FROM "ADSL"' in r


async def test_the_viewer_opens_a_study(monkeypatch):
    from sweet.ui.viewer import ViewerApp
    from sweet.ui.viewer.panels import PromptScreen

    from .test_viewer import SIZE, answer_prompt, settle

    notes = []
    monkeypatch.setattr(ViewerApp, "notify", lambda self, message, **kw: notes.append(message))
    app = ViewerApp([STUDY])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["sheets"][:2] == ["ADSL", "ADAE"] and app.sheet == "ADSL"
        assert f"Opened 20 datasets from {STUDY}" in notes[0]
        app.run_command("file.query")
        await settle(pilot)
        assert isinstance(app.screen, PromptScreen)
        assert app.screen.query_one("Input").value == 'SELECT * FROM "ADSL"'
        await answer_prompt(pilot, "SELECT ARM, count(*) AS n FROM DM GROUP BY 1")
        assert app.sheet == "query" and app.view.known_row_count == 2


# -- tabulate ----------------------------------------------------------------------------


def test_tabulate_makes_a_demographics_table(adsl):
    step = parse_step(DEMOGRAPHICS, adsl.schema)
    assert step.params["dtypes"] == {
        "AGE": "Int64", "SEX": "String", "RACE": "String", "HEIGHTBL": "Float64",
    }  # fmt: skip
    out = step.apply(adsl)
    assert out.columns == [
        "variable", "statistic", "Drug A 10 mg (N=150)", "Placebo (N=150)", "Total (N=300)",
    ]  # fmt: skip
    assert out.schema == pl.Schema({c: pl.String for c in out.columns})
    rows = {(r[0], r[1]): r[2:] for r in out.rows()}
    assert list(rows)[:6] == [
        ("Age (years)", "n"), ("Age (years)", "Mean (SD)"), ("Age (years)", "Median"),
        ("Age (years)", "Min, Max"), ("Sex", "F"), ("Sex", "M"),
    ]  # fmt: skip
    assert rows["Age (years)", "n"] == ("150", "150", "300")
    assert rows["Age (years)", "Mean (SD)"] == ("56.0 (9.48)", "56.0 (9.77)", "56.0 (9.61)")
    assert rows["Age (years)", "Min, Max"] == ("36, 80", "27, 80", "27, 80")  # (Whole numbers)
    assert rows["Sex", "F"] == ("73 (48.7%)", "66 (44.0%)", "139 (46.3%)")
    assert rows["Race", "WHITE"] == ("101 (67.3%)", "99 (66.0%)", "200 (66.7%)")
    assert rows["Height (cm)", "Min, Max"] == ("143.0, 193.0", "148.0, 195.0", "143.0, 195.0")
    assert out.height == 4 + 2 + 5 + 4
    assert step.label == DEMOGRAPHICS
    assert step.type.describe(step.params) == (
        "Tabulate AGE, SEX, RACE and 1 more by TRT01P with a total"
    )


def test_tabulate_counts_missing_values_and_leaves_out_rows_without_a_group(small):
    step = Step("tabulate", {"columns": ["age", "sex", "wt"], "labels": {"age": "Age"},
                             "by": "arm", "total": True, "decimals": 2})  # fmt: skip
    out = step.apply(small)
    assert out.columns == ["variable", "statistic", "A (N=2)", "B (N=2)", "Total (N=4)"]
    assert out.rows() == [
        ("Age", "n", "2", "1", "3"),
        ("Age", "Mean (SD)", "35.00 (7.071)", "50.00 (-)", "40.00 (10.000)"),
        ("Age", "Median", "35.00", "50.00", "40.00"),
        ("Age", "Min, Max", "30, 40", "50, 50", "30, 50"),
        ("sex", "F", "1 (50.00%)", "1 (50.00%)", "2 (50.00%)"),
        ("sex", "M", "0 (0.00%)", "1 (50.00%)", "1 (25.00%)"),
        ("sex", "Missing", "1 (50.00%)", "0 (0.00%)", "1 (25.00%)"),
        ("wt", "n", "2", "1", "3"),
        ("wt", "Mean (SD)", "65.38 (6.894)", "90.00 (-)", "73.58 (15.030)"),
        ("wt", "Median", "65.38", "90.00", "70.25"),
        ("wt", "Min, Max", "60.50, 70.25", "90.00, 90.00", "60.50, 90.00"),
    ]


def test_tabulate_without_groups_or_without_a_total(small):
    # Without `by`, all the rows are the one column (Total), whatever `total` says
    out = Step("tabulate", {"columns": ["sex", "age"]}).apply(small)
    assert out.columns == ["variable", "statistic", "Total (N=5)"]
    assert out.rows()[:3] == [
        ("sex", "F", "3 (60.0%)"), ("sex", "M", "1 (20.0%)"), ("sex", "Missing", "1 (20.0%)"),
    ]  # fmt: skip
    out = Step("tabulate", {"columns": ["age"], "by": "arm", "decimals": 0}).apply(small)
    assert out.columns == ["variable", "statistic", "A (N=2)", "B (N=2)"]
    assert out.rows()[1] == ("age", "Mean (SD)", "35 (7.1)", "50 (-)")
    # A group with nothing to work on has "-"s
    empty = small.with_columns(age=pl.when(pl.col("arm") == "B").then(None).otherwise("age"))
    rows = Step("tabulate", {"columns": ["age"], "by": "arm"}).apply(empty).rows()
    assert [r[3] for r in rows] == ["0", "-", "-", "-"]
    # A half is rounded away from zero (as in SAS; printf rounds it to even)
    rows = Step("tabulate", {"columns": ["x"]}).apply(pl.DataFrame({"x": [1.0, 1.5]})).rows()
    assert rows[1:3] == [("x", "Mean (SD)", "1.3 (0.35)"), ("x", "Median", "1.3")]
    eighths = pl.DataFrame({"y": ["a"] + ["b"] * 7})
    rows = Step("tabulate", {"columns": ["y"], "decimals": 0}).apply(eighths).rows()
    assert rows == [("y", "a", "1 (13%)"), ("y", "b", "7 (88%)")]
    # The groups are in order as text; a group can be numbers
    out = Step("tabulate", {"columns": ["sex"], "by": "age"}).apply(small)
    assert out.columns[2:] == ["30 (N=1)", "40 (N=1)", "50 (N=1)", "60 (N=1)"]


def test_tabulate_errors(small):
    for params, error in [
        ({"columns": ["age", "age"]}, "names a column twice"),
        ({"columns": ["age", "arm"], "by": "arm"}, "'arm' is the groups, so it can't be"),
        ({"columns": ["age"], "labels": {"wt": "Weight"}}, "not tabulated: wt"),
        ({"columns": ["age"], "labels": {"age": 3}}, "'labels' must map columns"),
        ({"columns": ["age"], "decimals": 12}, "from 0 to 9"),
        ({"columns": ["nope"]}, "not found: nope"),
        ({"columns": ["age"], "by": "nope"}, "not found: nope"),
    ]:
        with pytest.raises(StepError, match=error):
            Step("tabulate", params).apply(small)
    nobody = small.filter(pl.col("arm").is_null())
    with pytest.raises(StepError, match=r"no rows to tabulate \(with a arm\)"):
        Step("tabulate", {"columns": ["age"], "by": "arm"}).apply(nobody)
    with pytest.raises(StepError, match="no rows to tabulate$"):
        Step("tabulate", {"columns": ["age"]}).apply(small.clear())


def test_tabulate_as_a_line(small):
    for line in [
        "tabulate age",
        "tabulate age 'Age (years)', sex by arm",
        "tabulate age, sex 'Sex', wt by arm total decimals 2",
        "tabulate \"by\", age by arm",  # (A column named as a keyword is quoted)
    ]:
        frame = small.rename({"wt": "by"}) if '"by"' in line else small
        step = parse_step(line, frame.schema)
        assert step_line(step) == line
        assert exact_line(step)[0] == line
    step = parse_step("tabulate age 'Age', sex by arm total decimals 2")
    assert step.params == {
        "columns": ["age", "sex"], "labels": {"age": "Age"}, "by": "arm", "total": True,
        "decimals": 2,
    }  # fmt: skip
    # (Without a schema, no types; with one, they're recorded for the step's code)
    assert "dtypes" not in step.params
    assert parse_step("tabulate sex..wt", small.schema).params["columns"] == ["sex", "age", "wt"]
    for line, error in [
        ("tabulate", "expected a column"),
        ("tabulate sex..wt 'All'", "A label goes after one column, not a range"),
        ("tabulate age by", "the column of groups"),
        ("tabulate age decimals x", "how many decimals"),
    ]:
        with pytest.raises(StepError, match=error):
            parse_step(line, small.schema)
    assert complete("tabu").text == "tabulate"
    assert complete("tabulate age t", ["age", "sex"]).text == "tabulate age total"
    assert complete("tabulate age by s", ["age", "sex"]).text == "tabulate age by sex"


def test_tabulates_code_needs_its_columns_types(small):
    import duckdb

    bare = Step("tabulate", {"columns": ["age", "sex"], "by": "arm"})
    expected = bare.apply(small)
    with pytest.raises(NotExportable, match="needs its columns' types for its code"):
        bare.to_polars_statements()
    with pytest.raises(NotExportable, match="needs its columns' types"):
        Pipeline(steps=[bare]).to_sql(source_ref="input")
    # A pipeline gives them from its schema; a step made from a line records them
    schema = {c: str(t) for c, t in small.schema.items()}
    for pipeline in [
        Pipeline(steps=[bare], schema=schema),
        Pipeline(steps=[parse_step(bare.label, small.schema)]),
    ]:
        script = pipeline.to_python_script()
        assert "import duckdb" in script and "import trialforge" not in script
        scope = {"df": small}
        exec(script.replace("df = ...  # input DataFrame", ""), scope)
        assert_frame_equal(scope["df"], expected)
        conn = duckdb.connect()
        conn.register("small", small)
        sql = pipeline.to_sql(source_ref="small")
        assert_frame_equal(pl.from_arrow(conn.sql(sql).to_arrow_table()), expected)
        assert "import duckdb" in pipeline.to_marimo()
    assert "dtypes" not in bare.params  # (The pipeline's code had them, not the step)


def test_tabulate_in_the_workspace_and_sweet_do(tmp_path):
    ws = Workspace().load(STUDY, table="ADSL")
    ws.do(DEMOGRAPHICS)
    assert ws.df.columns[-1] == "Total (N=300)"
    path = ws.save_pipeline(tmp_path / "demographics.sweet.yaml")
    text = path.read_text()
    assert "tabulate AGE 'Age (years)'" in text and "dtypes:" in text
    assert_frame_equal(Pipeline.load(path).run(), ws.df)
    result = CliRunner().invoke(
        cli.main, ["do", STUDY, "--table", "ADSL", "tabulate SEX 'Sex' by TRT01P", "-o", "-"]
    )
    assert result.exit_code == 0, result.output
    assert "73 (48.7%)" in result.output and "Total" not in result.output
