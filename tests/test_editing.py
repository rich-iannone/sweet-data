"""Tests for editable pipelines, proposals, exports, and the run/compile/diff CLI."""

import json
import sys
import types

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner
from polars.testing import assert_frame_equal

from sweet import Workspace
from sweet.cli import main
from sweet.core.pipeline import Pipeline
from sweet.core.steps import Step, StepError


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "orders.csv"
    pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "region": ["N", "S", "N", "E", "S"],
            "amount": [100.0, -5.0, 250.0, 80.0, None],
        }
    ).write_csv(path)
    return path


@pytest.fixture(params=["eager", "lazy"])
def ws(request, csv_file):
    ws = Workspace().read(csv_file, lazy=request.param == "lazy")
    ws.apply_step(Step("filter", {"sql": "amount > 0"}, id="f1"))
    ws.apply_step(Step("mutate", {"column": "amount_k", "sql": "amount / 1000"}, id="m1"))
    ws.apply_step(Step("sort", {"columns": ["amount"], "descending": True}, id="s1"))
    return ws


def ids(ws):
    return ws.df["id"].to_list()


class TestEditing:
    def test_toggle(self, ws):
        assert ids(ws) == [3, 1, 4]
        ws.toggle_step("f1")
        assert ids(ws) == [5, 3, 1, 4, 2]  # nulls sort first by default
        assert ws.steps()[0].enabled is False
        ws.toggle_step("f1")
        assert ids(ws) == [3, 1, 4]

    def test_remove_and_undo(self, ws):
        ws.remove_step("s1")
        assert ids(ws) == [1, 3, 4]
        assert [s.id for s in ws.steps()] == ["f1", "m1"]
        ws.undo()
        assert ids(ws) == [3, 1, 4]
        assert [s.id for s in ws.steps()] == ["f1", "m1", "s1"]
        ws.redo()
        assert [s.id for s in ws.steps()] == ["f1", "m1"]

    def test_move(self, ws):
        ws.move_step("s1", 0)
        assert [s.id for s in ws.steps()] == ["s1", "f1", "m1"]
        assert ids(ws) == [3, 1, 4]

    def test_replace_keeps_id_and_position(self, ws):
        ws.replace_step("f1", Step("filter", {"sql": "region = 'N'"}))
        assert [s.id for s in ws.steps()] == ["f1", "m1", "s1"]
        assert ids(ws) == [3, 1]

    def test_insert(self, ws):
        ws.insert_step(1, Step("filter", {"sql": "region <> 'E'"}))
        assert ids(ws) == [3, 1]
        assert len(ws.steps()) == 4

    def test_failed_edit_changes_nothing(self, ws):
        with pytest.raises(ValueError):
            ws.replace_step("f1", Step("filter", {"sql": "nope > 1"}))
        assert ids(ws) == [3, 1, 4]
        assert [s.id for s in ws.steps()] == ["f1", "m1", "s1"]

    def test_unknown_step(self, ws):
        with pytest.raises(ValueError, match="No step"):
            ws.remove_step("zzz")

    def test_frame_at_time_travel(self, ws):
        assert ws.frame_at(0).lazy().collect().height == 5
        assert ws.frame_at(1).lazy().collect().height == 3
        assert "amount_k" in ws.frame_at(2).lazy().collect_schema()
        assert ids(ws) == [3, 1, 4]  # unchanged

    def test_branch_at(self, ws):
        ws.branch_at("raw_ish", 1)
        assert ws.current_sheet_name == "raw_ish"
        assert [s.id for s in ws.steps()] == ["f1"]
        assert sorted(ids(ws)) == [1, 3, 4]
        ws.apply_step(Step("filter", {"sql": "region = 'E'"}))
        assert ids(ws) == [4]
        ws.switch("orders")
        assert ids(ws) == [3, 1, 4]

    def test_pipeline_matches_after_edits(self, ws):
        ws.toggle_step("s1")
        ws.move_step("m1", 0)
        assert_frame_equal(ws.pipeline().run(), ws.df)

    def test_disabled_steps_excluded_from_codegen(self, ws):
        ws.toggle_step("f1")
        assert "amount > 0" not in ws.generate_code()

    def test_non_step_change_blocks_editing(self, csv_file):
        ws = Workspace().read(csv_file)
        commit = ws.commit("as read")["id"]
        ws.apply_step(Step("filter", {"sql": "amount > 0"}, id="f1"))
        ws.checkout(commit)
        with pytest.raises(ValueError, match="aren't steps"):
            ws.toggle_step("f1")

    def test_manual_step_blocks_replay(self, csv_file):
        ws = Workspace().read(csv_file)
        ws.record_manual(ws.df.head(2))
        ws.apply_step(Step("filter", {"sql": "amount > 0"}, id="f1"))
        with pytest.raises(ValueError, match="manual edit"):
            ws.toggle_step("f1")


@pytest.fixture(params=["eager", "lazy"])
def sales(request, tmp_path):
    path = tmp_path / "sales.csv"
    pl.DataFrame(
        {
            "region": ["East", "West", "East", "East", None, "West"],
            "month": [1, 1, 2, 2, 1, 2],
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    ).write_csv(path)
    return Workspace().read(path, lazy=request.param == "lazy")


SUM_BY_MONTH = Step("pivot", {"on": "month", "values": "amount", "agg": "sum"})


class TestDerivedSheets:
    """Frequency and pivot sheets: branches with a `count` or `pivot` step on the end,
    which filter the sheet they came from."""

    def test_frequency_sheet(self, sales):
        name = sales.derive_sheet("count region")
        assert name == "sales_count" and sales.current_sheet_name == name
        assert sales.df.select("region", "count").rows() == [("East", 3), ("West", 2), (None, 1)]
        assert [s.label for s in sales.steps()] == ["count region"]
        assert sales.derived_from(name) == "sales" and sales.derived_from("sales") is None
        assert sales.steps("sales") == []
        assert sales.frame_at(0, "sales").lazy().collect().shape == (6, 3)
        # (Made again, it's another sheet)
        assert sales.derive_sheet("count region", sheet_name="sales") == "sales_count_2"
        # It replays as any pipeline does
        assert_frame_equal(sales.pipeline(name).run(), sales._sheet(name).frame.lazy().collect())

    def test_drill_down_filters_the_source(self, sales):
        name = sales.derive_sheet({"do": "count region"})
        rows = sales.df.to_dicts()
        step = sales.drill_down(name, rows[:1])
        assert step.label == "filter region = 'East'"
        assert sales.current_sheet_name == "sales" and sales.df.height == 3
        # Another replaces it (undoably)
        again = sales.drill_down(name, rows[1:])
        assert again.id == step.id
        assert [s.label for s in sales.steps()] == ["filter region = 'West' or region is null"]
        assert sales.df["region"].to_list() == ["West", None, "West"]
        sales.undo()
        assert [s.label for s in sales.steps()] == ["filter region = 'East'"]
        # ! keeps the others
        sales.drill_down(name, rows[:1], exclude=True)
        assert sales.df["region"].to_list() == ["West", None, "West"]
        # A filter taken away isn't replaced: a new one is added
        sales.remove_step(step.id)
        sales.drill_down(name, rows[2:], author="agent")
        assert [(s.label, s.author) for s in sales.steps()] == [("filter region is null", "agent")]

    def test_counting_several_columns(self, sales):
        name = sales.derive_sheet("count region, month")
        rows = [r for r in sales.df.to_dicts() if r["region"] != "West"]
        step = sales.drill_down(name, rows)
        assert step.label == (
            "filter (region = 'East' and month = 2) or (region = 'East' and month = 1) "
            "or (region is null and month = 1)"
        )
        assert sales.df.height == 4

    def test_pivot_sheet(self, sales):
        name = sales.derive_sheet(SUM_BY_MONTH, name="by_month")
        assert name == "by_month" and sales.df.columns == ["region", "1", "2"]
        assert sales.df.rows() == [("East", 10.0, 70.0), ("West", 20.0, 60.0), (None, 50.0, 0.0)]
        rows = sales.df.to_dicts()
        # A cell: its row, and its column's value
        assert sales.drill_down(name, rows[:1], column="2").label == (
            "filter region = 'East' and month = 2"
        )
        assert sales.df["amount"].to_list() == [30.0, 40.0]
        # (Still, with the sheet filtered to month 2)
        assert sales.drill_down(name, rows[2:], column="1").label == (
            "filter region is null and month = 1"
        )
        # A column of the rows' own: the rows
        assert sales.drill_down(name, rows[1:2], column="region").label == (
            "filter region = 'West'"
        )
        assert len(sales.steps()) == 1

    def test_no_longer_derived(self, sales):
        name = sales.derive_sheet("count region")
        step = sales.steps()[-1]
        sales.toggle_step(step.id)
        assert sales.derived_from(name) is None
        with pytest.raises(ValueError, match="isn't a frequency or pivot sheet"):
            sales.drill_down(name, [{"region": "East"}])
        again = sales.derive_sheet("count month", sheet_name="sales")
        sales.undo()  # (The step, as for any branch)
        assert sales.steps(again) == [] and sales.derived_from(again) is None
        # Nor is one made otherwise, or one whose sheet has gone
        sales.branch_at("other", 0, sheet_name="sales")
        with pytest.raises(ValueError, match="isn't a frequency or pivot sheet"):
            sales.drill_down("other", [{"region": "East"}])
        from_other = sales.derive_sheet("count region")
        sales._workbook.remove_sheet("other")
        assert sales.derived_from(from_other) is None
        sorted_ = sales.derive_sheet("sort amount", sheet_name="sales")
        with pytest.raises(ValueError, match="isn't a frequency or pivot sheet"):
            sales.drill_down(sorted_, [{"region": "East"}])

    def test_errors(self, sales):
        with pytest.raises(ValueError, match="not found: zone"):
            sales.derive_sheet("count zone")
        with pytest.raises(ValueError, match="not a table step"):
            sales.derive_sheet({"do": "title 'Sales'"})
        assert sales.sheet_names == ["sales"]
        name = sales.derive_sheet("count region")
        with pytest.raises(StepError, match="no values"):
            sales.drill_down(name, [])
        assert sales.current_sheet_name == name and sales.steps("sales") == []
        sales.switch("sales").apply_step(Step("select", {"columns": ["month"]}))
        with pytest.raises(StepError, match="'sales' has no column 'region' now"):
            sales.drill_down(name, [{"region": "East"}])


class TestPreviewsAndProposals:
    def test_preview_step_changes_nothing(self, ws):
        d = ws.preview_step(Step("filter", {"sql": "region = 'N'"}))
        assert d.rows_removed == 1
        assert ids(ws) == [3, 1, 4]

    def test_preview_steps(self, ws):
        steps = ws.steps()
        steps[0].enabled = False
        d = ws.preview_steps(steps)
        assert d.rows_added == 2
        assert ids(ws) == [3, 1, 4]

    def test_propose_accept(self, ws):
        p = ws.propose(Step("filter", {"sql": "region = 'N'"}), author="agent:claude")
        assert ws.proposals == [p]
        assert ids(ws) == [3, 1, 4]
        ws.accept(p.id)
        assert ids(ws) == [3, 1]
        assert ws.steps()[-1].author == "agent:claude"
        assert ws.proposals == []
        actions = [e.action for e in ws.audit.entries]
        assert actions[-3:] == ["propose", "accept", "step"]

    def test_propose_reject(self, ws):
        p = ws.propose(Step("filter", {"sql": "region = 'N'"}))
        ws.reject(p.id)
        assert ws.proposals == [] and ids(ws) == [3, 1, 4]
        assert ws.audit.entries[-1].action == "reject"

    def test_invalid_proposal_rejected_up_front(self, ws):
        with pytest.raises(ValueError):
            ws.propose(Step("filter", {"sql": "nope = 1"}))

    def test_proposals_stack(self, ws):
        # Each is checked and previewed on top of the ones before it
        rename = ws.propose(Step("rename", {"mapping": {"amount_k": "k"}}), author="agent:a")
        uses = ws.propose(Step("filter", {"sql": "k > 0.1"}), author="agent:a")
        with pytest.raises(ValueError):  # (Not on the sheet as it is)
            ws.preview_step(Step("filter", {"sql": "k > 0.1"}))
        assert ws.preview_proposal(uses.id).rows_removed == 2
        assert ws.preview_proposal(rename.id).rows_removed == 0
        assert "k" in ws.stacked_frame().lazy().collect_schema()
        assert ids(ws) == [3, 1, 4]  # Nothing applied
        with pytest.raises(ValueError, match="in order: accept or reject 'rename amount_k -> k'"):
            ws.accept(uses.id)
        ws.accept(rename.id)
        ws.accept(uses.id)
        assert ids(ws) == [3] and ws.proposals == []
        assert [(p.id, p.status) for p in ws.decided] == [
            (rename.id, "accepted"),
            (uses.id, "accepted"),
        ]

    def test_proposals_stack_per_sheet(self, ws):
        ws.branch("other")
        here = ws.propose(Step("filter", {"sql": "id > 1"}))
        there = ws.propose(Step("filter", {"sql": "id > 3"}), sheet_name="orders")
        assert ws.pending() == [here] and ws.pending("orders") == [there]
        ws.accept(there.id)  # (Not behind `here`: that's another sheet)
        assert ws.pending("orders") == []

    def test_rejecting_one_rechecks_the_ones_after(self, ws):
        rename = ws.propose(Step("rename", {"mapping": {"amount_k": "k"}}), author="agent:a")
        uses = ws.propose(Step("filter", {"sql": "k > 0.1"}), author="agent:b")
        other = ws.propose(Step("filter", {"sql": "id > 1"}), author="agent:a")
        ws.reject(rename.id)
        assert ws.proposals == [other]
        assert [(p.id, p.status) for p in ws.decided] == [
            (rename.id, "rejected"),
            (uses.id, "dropped"),
        ]
        assert "k" in uses.reason and not uses.reason.startswith("Step '")
        assert uses.decided_by == "human"
        drop = ws.audit.entries[-1]
        assert drop.action == "drop" and drop.payload["proposer"] == "agent:b"
        assert drop.payload["reason"] == uses.reason

    def test_changes_under_proposals_recheck_them(self, ws):
        keeps = ws.propose(Step("filter", {"sql": "id > 1"}))
        fails = ws.propose(Step("filter", {"sql": "amount_k > 0.09"}))
        ws.toggle_step("s1")  # Still fine on top of this
        assert ws.proposals == [keeps, fails]
        ws.remove_step("m1")
        assert ws.proposals == [keeps] and fails.status == "dropped"
        ws.undo()  # (A dropped proposal stays dropped)
        assert ws.proposals == [keeps]

    def test_failed_accept_keeps_the_proposal(self, ws, monkeypatch):
        first = ws.propose(Step("filter", {"sql": "id > 1"}))
        second = ws.propose(Step("filter", {"sql": "id > 3"}))

        def fail(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(ws, "apply_step", fail)
        with pytest.raises(RuntimeError):
            ws.accept(first.id)
        assert ws.proposals == [first, second] and ws.decided == []

    def test_decided_proposals_kept_for_a_while(self, ws):
        ws.DECIDED_KEPT = 2
        made = [ws.propose(Step("filter", {"sql": f"id > {n}"})) for n in range(3)]
        for proposal in made:
            ws.reject(proposal.id)
        assert ws.decided == made[1:]


# -----------------------------------------------------------------------------
# Exports: each one reproduces the session's result
# -----------------------------------------------------------------------------


@pytest.fixture
def pipeline(csv_file):
    ws = Workspace().read(csv_file)
    ws.apply_step(Step("filter", {"sql": "amount > 0"}))
    ws.apply_step(Step("mutate", {"column": "amount_k", "sql": "amount / 1000"}))
    ws.apply_step(Step("rename", {"mapping": {"region": "area"}}))
    ws.apply_step(Step("sort", {"columns": ["amount"], "descending": True}))
    return ws.pipeline(), ws.df


def test_dbt_model_reproduces_result(pipeline, csv_file):
    p, expected = pipeline
    model = p.to_dbt(source_name="raw")
    assert "{{ source('raw', 'orders') }}" in model
    compiled = model.replace("{{ source('raw', 'orders') }}", f"read_csv_auto('{csv_file}')")
    result = pl.from_arrow(duckdb.connect().sql(compiled).to_arrow_table())
    assert_frame_equal(result, expected, check_dtypes=False)
    sources = p.to_dbt_sources()
    assert "name: raw" in sources and "name: orders" in sources


def _fake_marimo():
    """A stand-in for marimo that runs cells in order, passing returned names along."""

    class App:
        def __init__(self, **_):
            self.cells = []

        def cell(self, fn):
            self.cells.append(fn)
            return fn

        def run(self):
            import inspect

            namespace = {}
            for fn in self.cells:
                args = [namespace[name] for name in inspect.signature(fn).parameters]
                result = fn(*args)
                names = fn.__code__.co_consts  # noqa: F841 (documentation only)
                returned = result if isinstance(result, tuple) else (result,)
                source = inspect.getsource(fn).strip().splitlines()[-1]
                labels = source.replace("return (", "").rstrip(",)").split(",")
                for label, value in zip([x.strip() for x in labels if x.strip()], returned):
                    namespace[label] = value
            return namespace

    return types.SimpleNamespace(App=App)


def test_marimo_notebook_reproduces_result(pipeline, tmp_path, monkeypatch):
    p, expected = pipeline
    source = p.to_marimo()
    path = tmp_path / "nb.py"
    path.write_text(source)
    monkeypatch.setitem(sys.modules, "marimo", _fake_marimo())
    module = types.ModuleType("nb")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    namespace = module.app.run()
    last = f"df_{len(p.active_steps)}"
    assert_frame_equal(namespace[last], expected)


def test_marimo_with_sql_and_statement_steps(csv_file, tmp_path, monkeypatch):
    ws = Workspace().read(csv_file)
    ws.apply_step(Step("polars", {"code": "df = df.drop_nulls()\ndf = df.head(3)"}))
    ws.apply_step(
        Step("sql", {"query": "SELECT region, sum(amount) AS total FROM df GROUP BY 1 ORDER BY 1"})
    )
    source = ws.pipeline().to_marimo()
    assert "import duckdb" in source
    path = tmp_path / "nb.py"
    path.write_text(source)
    monkeypatch.setitem(sys.modules, "marimo", _fake_marimo())
    module = types.ModuleType("nb")
    exec(compile(source, str(path), "exec"), module.__dict__)
    assert_frame_equal(module.app.run()["df_2"], ws.df)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@pytest.fixture
def saved_pipeline(pipeline, tmp_path):
    p, expected = pipeline
    return p.save(tmp_path / "orders.sweet.yaml"), expected


def invoke(*args):
    return CliRunner().invoke(main, [str(a) for a in args], catch_exceptions=False)


def test_cli_run_replays_pipeline(saved_pipeline, tmp_path):
    path, expected = saved_pipeline
    out = tmp_path / "out.parquet"
    result = invoke("run", path, "-o", out)
    assert result.exit_code == 0, result.output
    assert "4 step(s)" in result.output
    assert_frame_equal(pl.read_parquet(out), expected)


def test_cli_run_on_new_input_reports_drift(saved_pipeline, tmp_path):
    path, _ = saved_pipeline
    new = tmp_path / "new.csv"
    pl.DataFrame({"id": [9], "region": ["W"], "amount": [5.0], "extra": [1]}).write_csv(new)
    result = invoke("run", path, "-i", new, "--format", "json")
    data = json.loads(result.output)
    assert data["rows"] == 1
    assert data["schema_drift"] == ["new input column 'extra'"]


def test_cli_run_replays_a_made_sheet(tmp_path):
    from sweet.core.create import make_frame

    ws = Workspace()
    ws.make_sheet(make_frame(csv="region,revenue\nEast,120\nWest,95\nNorth,80"), "sales")
    ws.apply_step(Step("filter", {"sql": "revenue > 90"}))
    path = ws.pipeline().save(tmp_path / "sales.sweet.yaml")
    result = invoke("run", path)
    assert result.exit_code == 0, result.output
    assert "1 step(s) on the data it holds: 2 rows × 2 cols" in result.output
    data = json.loads(invoke("run", path, "--format", "json").output)
    assert data["input"] is None and data["rows"] == 2 and data["schema_drift"] == []
    # It still replays on other data, as any pipeline does
    other = tmp_path / "other.csv"
    other.write_text("region,revenue\nSouth,99\n")
    assert json.loads(invoke("run", path, "-i", other, "--format", "json").output)["rows"] == 1


def test_cli_run_replays_a_frequency_sheet(csv_file, tmp_path):
    ws = Workspace().read(csv_file)
    path = ws.pipeline(ws.derive_sheet("count region")).save(tmp_path / "counts.sweet.yaml")
    assert [s["do"] for s in Pipeline.load(path).to_dict()["steps"]] == ["count region"]
    data = json.loads(invoke("run", path, "--format", "json").output)
    assert data["rows"] == 3 and data["schema_drift"] == []
    out = tmp_path / "counts.csv"
    assert invoke("run", path, "-o", out).exit_code == 0
    assert pl.read_csv(out).rows() == [("N", 2, 40.0), ("S", 2, 40.0), ("E", 1, 20.0)]


def test_cli_run_agent_steps_still_work(csv_file):
    result = invoke("run", csv_file, "trim_whitespace")
    assert result.exit_code == 0
    assert "Agent run" in result.output


@pytest.mark.parametrize("target", ["polars", "sql", "dbt", "marimo"])
def test_cli_compile(saved_pipeline, tmp_path, target):
    path, _ = saved_pipeline
    out = tmp_path / f"out_{target}.txt"
    result = invoke("compile", path, "--to", target, "-o", out)
    assert result.exit_code == 0, result.output
    assert out.read_text().strip()
    if target == "dbt":
        assert (tmp_path / "sources.yml").exists()


def test_cli_compile_polars_script_runs(saved_pipeline, tmp_path):
    path, expected = saved_pipeline
    script = invoke("compile", path, "--to", "polars").output
    namespace = {}
    exec(script, namespace)
    assert_frame_equal(namespace["df"], expected)


def test_cli_compile_unexportable(csv_file, tmp_path):
    ws = Workspace().read(csv_file)
    ws.apply_step(Step("polars", {"code": "df.head(1)"}))
    path = ws.save_pipeline(tmp_path / "p.sweet.yaml")
    result = CliRunner().invoke(main, ["compile", str(path), "--to", "sql"])
    assert result.exit_code != 0
    assert "can't be exported to SQL" in result.output


def test_cli_diff(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.parquet"
    pl.DataFrame({"id": [1, 2, 3], "x": [1, 2, 3]}).write_csv(a)
    pl.DataFrame({"id": [2, 3, 4], "x": [2, 30, 4]}).write_parquet(b)
    text = CliRunner().invoke(main, ["diff", str(a), str(b), "-k", "id"])
    assert text.exit_code == 1  # Differences found
    assert "+1 rows · −1 rows · 1 col changed (1 cell)" in text.output
    data = json.loads(
        CliRunner().invoke(main, ["diff", str(a), str(b), "-k", "id", "--format", "json"]).output
    )
    assert data["rows"] == {
        "before": 3,
        "after": 3,
        "added": 1,
        "removed": 1,
        "changed": 1,
        "unchanged": 1,
    }
    same = CliRunner().invoke(main, ["diff", str(a), str(a), "-k", "id"])
    assert same.exit_code == 0 and "no changes" in same.output
