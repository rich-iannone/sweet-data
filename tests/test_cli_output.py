"""What the commands print for people, scripts, and agents: `sweet peek`, tables of
results, `--json` on every command, and exit codes (0 done, 1 found something, 2 couldn't
run)."""

import json
from pathlib import Path

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core.text_table import estimate_tokens


@pytest.fixture(autouse=True)
def plain(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # (Short paths, in titles)
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("SWEET_DEBUG", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)


@pytest.fixture
def orders():
    path = Path("orders.csv")
    pl.DataFrame(
        {
            "id": list(range(1, 41)),
            "region": ["East", "West", None, "North"] * 10,
            "amount": [float(i) for i in range(40)],
        }
    ).write_csv(path)
    return path


def sweet(*args, input=None, env=None):
    return CliRunner().invoke(cli.main, [str(a) for a in args], input=input, env=env)


def output_json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


# -----------------------------------------------------------------------------
# sweet peek
# -----------------------------------------------------------------------------


def test_peek(orders):
    result = sweet("peek", orders)
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].strip() == f"{orders}: 40 rows × 3 columns"
    assert "│         id │ region      │     amount │" in result.stdout
    assert "str · 25% ∅" in lines[3]  # (Name, then type and nulls, then a sparkline)
    assert any(mark in lines[4] for mark in "▁▂▃▄▅▆▇█")
    assert "│         10 │ North       │      9.0 │" not in result.stdout  # (10 rows)
    assert lines[-1] == "  … 30 more rows"
    assert "\x1b[" not in result.stdout  # (No color but for a terminal)


def test_peek_some_rows_and_columns(orders):
    result = sweet("peek", orders, "-n", 3, "-c", "amount, region")
    assert result.exit_code == 0, result.output
    assert "40 rows × 2 columns" in result.stdout and " id " not in result.stdout
    assert result.stdout.index("amount") < result.stdout.index("region")
    assert result.stdout.splitlines()[-1] == "  … 37 more rows"
    result = sweet("peek", orders, "-c", "amount,nope")
    assert result.exit_code == 2
    assert f"No column nope in {orders} (it has id, region, amount)" in result.output


def test_peek_fits_a_width_and_a_budget(orders):
    result = sweet("peek", orders, "--width", 32)
    assert all(len(line) <= 32 for line in result.stdout.splitlines()), result.stdout
    assert "+ 1 more column: amount (f64)" in result.stdout
    result = sweet("peek", orders, "--budget", 250)
    assert estimate_tokens(result.stdout.rstrip("\n")) <= 250
    assert "… 34 more rows (6 shown, to stay under 250 tokens)" in result.stdout
    assert "more rows (" not in sweet("peek", orders, "--budget", 0).stdout


def test_peek_json(orders):
    peeked = output_json(sweet("peek", orders, "--json", "-n", 4))
    assert (peeked["source"], peeked["rows"], peeked["columns"]) == (str(orders), 40, 3)
    region = peeked["schema"][1]
    assert region["name"] == "region" and region["type"] == "String" and region["nulls"] == 10
    assert set(region) == {"name", "type", "nulls", "approx_distinct", "min", "max", "sparkline"}
    assert peeked["schema"][2]["min"] == 0.0 and peeked["schema"][2]["max"] == 39.0
    assert peeked["head"][2] == {"id": 3, "region": None, "amount": 2.0}
    trimmed = output_json(sweet("peek", orders, "--json", "-n", 40, "--budget", 600))
    assert 0 < len(trimmed["head"]) < 40
    assert estimate_tokens(json.dumps(trimmed, indent=2, ensure_ascii=False)) <= 600


def test_peek_a_database_and_stdin():
    db = Path("shop.duckdb")
    with duckdb.connect(str(db)) as conn:
        conn.sql("create table a as select 1 as x; create table b as select 2 as y")
    result = sweet("peek", db)
    assert result.exit_code == 2 and "has 2 tables (a, b): pass --table" in result.output
    result = sweet("peek", db, "--table", "a")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0].strip() == f"a in {db}: 1 row × 1 column"
    result = sweet("peek", "-", "--format", "csv", input="n,m\n1,a\n2,b\n")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0].strip() == "stdin: 2 rows × 2 columns"
    result = sweet("peek", "nope.csv")
    assert result.exit_code == 2 and "Error" in result.output


# -----------------------------------------------------------------------------
# Results as tables, and as JSON
# -----------------------------------------------------------------------------


def test_do_json(orders, tmp_path):
    done = output_json(sweet("do", orders, "filter amount > 30", "--json", "--show", 2))
    assert (done["steps"], done["rows"], done["columns"], done["output"]) == (1, 9, 3, None)
    assert done["schema"][0] == {"name": "id", "type": "Int64"}
    assert done["head"] == [
        {"id": 32, "region": "North", "amount": 31.0},
        {"id": 33, "region": "East", "amount": 32.0},
    ]
    out, saved = tmp_path / "out.csv", tmp_path / "big.sweet.yaml"
    done = output_json(
        sweet("do", orders, "filter amount > 30", "-o", out, "--save", saved, "--json")
    )
    assert done["output"] == str(out) and done["pipeline"] == str(saved) and done["head"] == []
    assert pl.read_csv(out).height == 9


def test_run_shows_its_result(orders, tmp_path):
    saved = tmp_path / "big.sweet.yaml"
    assert sweet("do", orders, "filter amount > 30", "--save", saved).exit_code == 0
    result = sweet("run", saved, "--show", 3)
    assert result.exit_code == 0, result.output
    assert "┌" in result.stdout and result.stdout.splitlines()[-1] == "  … 6 more rows"
    ran = output_json(sweet("run", saved, "--json", "--show", 1))
    assert (ran["steps"], ran["rows"], ran["schema_drift"]) == (1, 9, [])
    assert ran["head"] == [{"id": 32, "region": "North", "amount": 31.0}]
    again = output_json(sweet("run", saved, "--format", "json", "--show", 1))  # (As it was)
    assert again | {"seconds": 0} == ran | {"seconds": 0}


def test_agent_steps(orders):
    ran = output_json(sweet("run", orders, "trim_whitespace", "--json", "--show", 1))
    assert ran["success"] and ran["n_passed"] == 1 and ran["rows"] == 40
    assert ran["head"] == [{"id": 1, "region": "East", "amount": 0.0}]
    result = sweet("run", orders, "trim_whitespace")
    assert result.exit_code == 0 and "✓ Agent run: 1 passed" in result.stdout
    assert "┌" in result.stdout


def test_query(orders, tmp_path):
    sql = "select region, count(*) as n from orders group by region order by region"
    result = sweet("query", orders, sql)
    assert result.exit_code == 0, result.output
    assert "│ region     │          n │" in result.stdout and "│ East" in result.stdout
    queried = output_json(sweet("query", orders, sql, "--json", "--show", 1))
    assert queried["rows"] == 4 and queried["head"] == [{"region": "East", "n": 10}]
    out = tmp_path / "regions.csv"
    queried = output_json(sweet("query", orders, sql, "-e", out, "--json"))
    assert queried["output"] == str(out) and queried["head"] == []
    assert pl.read_csv(out).height == 4


def test_every_command_speaks_json(orders, tmp_path):
    assert output_json(sweet("describe", orders, "--json"))["rows"] == 40
    assert "import polars" in output_json(sweet("codegen", orders, "--json"))["code"]
    assert "SELECT" in output_json(sweet("generate", orders, "-f", "sql", "--json"))["code"]
    assert output_json(sweet("load", orders, "--json", "--show", 1))["head"][0]["id"] == 1
    assert output_json(sweet("infer-contract", orders, "--json"))["n_rows"] == 40
    made = output_json(sweet("augment", orders, "row_number", "--json"))
    assert made["column"] == "_row_number" and made["columns"] == 4
    filled = output_json(sweet("impute", orders, "region", "-m", "mode", "--json"))
    assert (filled["nulls_before"], filled["nulls_after"]) == (10, 0)
    out = tmp_path / "t.csv"
    written = output_json(sweet("new", "a", "b", "-r", "1,x", "-o", out, "--json"))
    assert written["rows"] == 1 and written["output"] == str(out)
    assert sweet("new", "a", "--json").exit_code == 2  # (--json needs -o)
    assert sweet("do", orders, "filter amount > 30", "--save", "big.sweet.yaml").exit_code == 0
    compiled = output_json(sweet("compile", "big.sweet.yaml", "--json"))
    assert compiled["to"] == "polars" and "df.filter" in compiled["code"]
    assert output_json(sweet("conventions", "show", "--json")) == {"path": None}


def test_old_json_spellings_still_work(orders):
    assert output_json(sweet("profile", orders, "--format", "json")) == output_json(
        sweet("profile", orders, "--json")
    )
    assert sweet("profile", orders, "--format", "text").stdout.startswith("  Sheet: orders")
    assert isinstance(output_json(sweet("semantic-types", orders, "--json-output")), list)
    assert "--json-output" not in sweet("semantic-types", "--help").stdout


def test_json_is_json_without_nans():
    path = Path("nan.parquet")
    pl.DataFrame({"x": [1.0, float("nan"), float("inf")]}).write_parquet(path)
    peeked = output_json(sweet("peek", path, "--json"))
    assert [row["x"] for row in peeked["head"]] == [1.0, None, None]


# -----------------------------------------------------------------------------
# Exit codes
# -----------------------------------------------------------------------------


def test_an_unexpected_error_is_one_line_and_exits_2(orders, monkeypatch):
    def boom(self):
        raise RuntimeError("It broke\n\nThe plan:\n  SCAN orders")

    monkeypatch.setattr("sweet.core.workspace.Workspace.describe", boom)
    result = sweet("describe", orders)
    assert result.exit_code == 2
    assert result.output == "Error: It broke\n" and "Traceback" not in result.output
    result = sweet("describe", orders, env={"SWEET_DEBUG": "1"})  # (The traceback)
    assert isinstance(result.exception, RuntimeError)


def test_checks_exit_1_when_they_find_something(orders, tmp_path):
    rules = tmp_path / "rules.yaml"
    rule = "rules:\n  - name: few\n    column: amount\n    check: '< 10'\n    severity: {}\n"
    rules.write_text(rule.format("warning"))
    assert sweet("validate", orders, "-r", rules).exit_code == 0  # (Warnings alone)
    rules.write_text(rule.format("error"))
    result = sweet("validate", orders, "-r", rules, "--json")
    assert result.exit_code == 1 and json.loads(result.stdout)["error_count"] == 1
    same = sweet("diff", orders, orders)
    assert same.exit_code == 0
    other = tmp_path / "other.csv"
    pl.read_csv(orders).head(5).write_csv(other)
    result = sweet("diff", orders, other, "--json")
    assert result.exit_code == 1 and json.loads(result.stdout)["rows"]["after"] == 5
    result = sweet("diff", orders, other, "--key", "region")  # (Ten rows say East)
    assert result.exit_code == 2
    assert result.output == (
        "Error: Key region isn't unique in the first table: 'East' is on 10 rows\n"
    )


def test_the_viewer_needs_a_terminal(orders, monkeypatch):
    # (In a script or an agent's shell, it would wait for keys that never come)
    monkeypatch.setattr("sweet.ui.viewer.app._has_terminal", lambda: False)
    result = sweet("peak", orders)
    assert result.exit_code == 2
    assert result.output == "Error: There's no command peak (sweet --help lists them)\n"
    result = sweet(orders)
    assert result.exit_code == 2
    assert result.output.startswith("Error: The viewer needs a terminal: for a look at data")
    assert sweet("do", orders, "filter amount > 30", "--save", "big.sweet.yaml").exit_code == 0
    result = sweet("demo", "big.sweet.yaml")
    assert result.exit_code == 2 and "needs a terminal" in result.output


def test_usage_errors_exit_2(orders):
    assert sweet("relationships", orders).exit_code == 2
    assert sweet("pipeline", orders, "-s", "nope").exit_code == 2
    result = sweet("generate", orders, "-r", "no-such-recipe")
    assert result.exit_code == 2 and "Unknown recipe: 'no-such-recipe'" in result.output
