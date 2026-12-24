"""What the commands print for people, scripts, and agents: `sweet peek`, tables of
results, `--json` on every command, and exit codes (0 done, 1 found something, 2 couldn't
run)."""

import importlib.util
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
    assert "… 33 more rows (7 shown, to stay under 250 tokens)" in result.stdout
    assert "more rows (" not in sweet("peek", orders, "--budget", 0).stdout


def test_peek_json(orders):
    peeked = output_json(sweet("peek", orders, "--json", "-n", 4))
    assert (peeked["source"], peeked["rows"], peeked["columns"]) == (str(orders), 40, 3)
    region = peeked["schema"][1]
    assert region["name"] == "region" and region["type"] == "String" and region["nulls"] == 10
    assert set(region) == {
        "name", "type", "nulls", "distinct", "distinct_exact", "min", "max", "sparkline"
    }
    assert (region["distinct"], region["distinct_exact"]) == (4, True)  # Null is one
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


def test_do_and_run_write_to_stdout(orders, tmp_path):
    """`-o -` used to say `Cannot detect format from extension ''`. What's said of the rows
    goes to stderr, so it isn't in them."""
    saved = tmp_path / "p.sweet.yaml"
    result = sweet("do", orders, "filter amount > 37", "-o", "-", "--save", saved)
    assert result.exit_code == 0, result.output
    assert result.stdout == "id,region,amount\n39,,38.0\n40,North,39.0\n"
    assert result.stderr.startswith("  ✓ 1 step on orders.csv: 2 rows × 3 columns")
    result = sweet("do", orders, "filter amount > 37", "-o", "-", "--to", "ndjson", "--json")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert rows == [{"id": 39, "region": None, "amount": 38.0}, {"id": 40, "region": "North", "amount": 39.0}]  # fmt: skip
    assert json.loads(result.stderr)["rows"] == 2
    result = sweet("run", saved, "-o", "-", "--to", "parquet")
    assert result.exit_code == 0, result.output
    assert pl.read_parquet(result.stdout_bytes).height == 2
    result = sweet("do", orders, "filter amount > 37", "-o", "-", "--to", "xml")
    assert result.exit_code == 2 and "Unsupported file format: xml" in result.output


def test_a_preview_reads_only_the_rows_it_shows(monkeypatch):
    """`do` and `run` used to collect every row of a lazy result to show the first ten."""
    pl.DataFrame({"n": range(5000)}).write_csv("many.csv")
    collected = []
    collect = pl.LazyFrame.collect

    def spy(self, *args, **kwargs):
        frame = collect(self, *args, **kwargs)
        collected.append(frame.height)
        return frame

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    steps = ("filter n >= 10", "--lazy", "--show", 2)
    result = sweet("do", "many.csv", *steps, "--save", "p.sweet.yaml")
    assert result.exit_code == 0, result.output
    assert "4,990 rows × 1 column" in result.stdout
    assert result.stdout.endswith("  … 4,988 more rows\n")
    assert collected and max(collected) <= 1000  # (A step is tried on the first 1,000)
    collected.clear()
    ran = output_json(sweet("run", "p.sweet.yaml", "--lazy", "--show", 2, "--json"))
    assert ran["rows"] == 4990 and ran["head"] == [{"n": 10}, {"n": 11}]
    assert collected and max(collected) <= 2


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


def test_run_names_the_step_that_failed(orders, tmp_path):
    """And the drift that likely says why: it used to print only `Column not found`."""
    saved = tmp_path / "p.sweet.yaml"
    steps = ("filter amount > 3", "mutate twice = amount * 2", "select id, region")
    assert sweet("do", orders, *steps, "--save", saved).exit_code == 0
    pl.read_csv(orders).drop("region").write_csv("new.csv")
    result = sweet("run", saved, "-i", "new.csv")
    assert result.exit_code == 2
    assert result.output.splitlines() == [
        "  ⚠ missing input column 'region'",
        "Error: Step 3 of 3 (select id, region): Column not found: region",
    ]
    result = sweet("do", orders, "filter amount > 3", "mutate x = region + 1")
    assert result.output.startswith("Error: Step 2 of 2 (mutate x = region + 1): arithmetic")


def test_run_reads_a_source_beside_the_pipeline(orders):
    """As `sweet demo` does (`run` used to read it from the working directory only)."""
    Path("sub").mkdir()
    pl.read_csv(orders).head(4).write_csv("sub/orders.csv")
    Path("sub/p.sweet.yaml").write_text(
        "version: 2\nsource:\n  path: orders.csv\nsteps:\n  - do: filter amount > 1\n"
    )
    ran = output_json(sweet("run", "sub/p.sweet.yaml", "--json"))
    assert ran["rows"] == 38  # (The working directory's, first)
    orders.unlink()
    ran = output_json(sweet("run", "sub/p.sweet.yaml", "--json"))
    assert (ran["input"], ran["rows"]) == (str(Path("sub/orders.csv")), 2)
    Path("sub/orders.csv").unlink()
    result = sweet("run", "sub/p.sweet.yaml")
    assert result.exit_code == 2 and ", here or beside sub/p.sweet.yaml" in result.output


def test_files_that_differ_read_by_name(tmp_path):
    """`--union-by-name` reads a glob's files whose columns differ, and a pipeline replays it."""
    Path("logs").mkdir()
    pl.DataFrame({"at": [1, 2], "level": ["info", "warn"]}).write_csv("logs/a.csv")
    pl.DataFrame({"at": [3], "message": ["disk full"]}).write_csv("logs/b.csv")
    result = sweet("peek", "logs/*.csv")
    assert result.exit_code == 2 and "--union-by-name reads them" in result.output
    peeked = output_json(sweet("peek", "logs/*.csv", "--union-by-name", "--json"))
    assert (peeked["rows"], peeked["columns"]) == (3, 3)
    saved = tmp_path / "logs.sweet.yaml"
    steps = ("logs/*.csv", "filter at > 1", "--union-by-name", "--save", saved, "--json")
    assert output_json(sweet("do", *steps))["rows"] == 2
    ran = output_json(sweet("run", saved, "--json"))
    assert ran["rows"] == 2 and ran["head"][1] == {"at": 3, "level": None, "message": "disk full"}
    assert output_json(sweet("load", "logs", "--union-by-name", "--json"))["rows"] == 3
    diff = sweet("diff", "logs/*.csv", "logs/a.csv", "--union-by-name", "--json")
    assert diff.exit_code == 1 and json.loads(diff.stdout)["rows"]["before"] == 3
    assert json.loads(diff.stdout)["summary"] == "−1 row · −1 col"


def test_agent_steps(orders):
    ran = output_json(sweet("run", orders, "trim_whitespace", "--json", "--show", 1))
    assert ran["success"] and ran["n_passed"] == 1 and ran["rows"] == 40
    assert ran["head"] == [{"id": 1, "region": "East", "amount": 0.0}]
    result = sweet("run", orders, "trim_whitespace")
    assert result.exit_code == 0 and "✓ Agent run: 1 passed" in result.stdout
    assert "┌" in result.stdout


def test_codegen_writes_the_steps_code(orders):
    """It used to print `# No transformations applied`, whatever the file, and take nothing
    else."""
    result = sweet("codegen", orders)
    assert result.exit_code == 0 and result.stdout == (
        'import polars as pl\n\ndf = pl.read_csv("orders.csv")\n'
    )
    script = sweet("codegen", orders, "filter amount > 30 | sort -amount", "drop region").stdout
    scope: dict = {}
    exec(script, scope)
    assert scope["df"].rows()[:2] == [(40, 39.0), (39, 38.0)]
    sql = output_json(sweet("codegen", orders, "filter amount > 30", "--to", "sql", "--json"))
    assert sql["to"] == "sql" and sql["steps"] == 1 and "WHERE amount > 30" in sql["code"]
    duckdb.connect("shop.duckdb").execute(
        "CREATE TABLE a AS SELECT 1 AS x; CREATE TABLE b AS SELECT 2 AS y"
    ).close()
    assert "pass --table" in sweet("codegen", "shop.duckdb").output
    assert 'SELECT * FROM "b"' in sweet("codegen", "shop.duckdb", "--table", "b").stdout
    failed = sweet("codegen", orders, "filter nope > 1")
    assert failed.exit_code == 2 and "not found: nope" in failed.output


def test_generate_says_a_step_it_doesnt_know(orders):
    """It used to leave it out of the code, unsaid."""
    result = sweet("generate", orders, "-s", "filter amount > 1")
    assert result.exit_code == 2
    assert "Unknown step: 'filter amount > 1'" in result.output
    assert "sweet codegen FILE STEPS" in result.output


def test_a_failed_agent_step_says_why(orders, monkeypatch):
    """It used to print the step's name and nothing else."""
    from sweet.agents.agent import BUILTIN_STEPS

    def broken(ws):
        raise ValueError("conversion failed for 'n/a'\n\nResolved plan: …")

    monkeypatch.setitem(BUILTIN_STEPS, "trim_whitespace", broken)
    result = sweet("run", orders, "trim_whitespace")
    assert result.exit_code == 1
    assert "    ✗ trim_whitespace: ValueError: conversion failed for 'n/a'\n" in result.stdout
    assert "Resolved plan" not in result.stdout
    seats = [str(i) for i in range(30)] + ["n/a"]
    pl.DataFrame({"seats": seats}).write_parquet("signups.parquet")
    result = sweet("run", "signups.parquet", "detect_and_cast_types")
    assert result.exit_code == 0, result.output
    assert "1 value in seats didn't parse, and is now null: 'n/a'" in result.stdout


def test_a_closed_pipe_ends_quietly(tmp_path):
    """As `| head -1` closes it. It used to print `Error: [Errno 32] Broken pipe`, and exit 2."""
    import subprocess
    import sys

    pl.DataFrame({"id": range(20_000), "name": ["a name"] * 20_000}).write_csv("big.csv")
    for args in (["do", "big.csv", "filter id >= 0", "--show", "20000"], ["peek", "big.csv"]):
        args += ["--json"]
        with subprocess.Popen(
            [sys.executable, "-m", "sweet", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc:
            assert proc.stdout.readline().strip() == b"{"
            proc.stdout.close()
            assert proc.wait(timeout=60) == 0
            assert proc.stderr.read() == b""


def test_profile_says_where_scan_went():
    text = " ".join(sweet("profile", "--help").output.split())
    assert "For each column's statistics, the sweet-labs plugin has `sweet scan`" in text


def test_outlier_rows_count_from_1(tmp_path):
    """As the viewer counts them (they used to count from 0)."""
    pl.DataFrame({"v": [10, 11, 9, 12, 500, 10, 11]}).write_csv("out.csv")
    result = sweet("detect-outliers", "out.csv")
    assert result.exit_code == 1, result.output  # (It found one)
    assert result.stdout.splitlines()[-1].split() == ["rows:", "5"]
    result = sweet("detect-outliers", "out.csv", "--json")
    assert result.exit_code == 1, result.output
    found = json.loads(result.stdout)
    assert found["columns"][0]["outlier_indices"] == [4]  # (Still from 0 there)
    values = [10, 11] * 40 + [500 + i for i in range(12)]
    pl.DataFrame({"v": values}).write_csv("many.csv")
    result = sweet("detect-outliers", "many.csv")
    assert result.stdout.splitlines()[-1].split()[-4:] == ["90,", "and", "2", "more"]


def test_the_detect_commands_exit_1_when_they_find_something():
    """As the other commands that find something do (a failed check, changes)."""
    pl.DataFrame({"v": [10, 11, 9, 12, 10, 11]}).write_csv("even.csv")
    result = sweet("detect-outliers", "even.csv")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[-1] == "    No outliers detected."
    pl.DataFrame({"email": ["a@example.com", "b@example.org"], "n": [1, 2]}).write_csv("pii.csv")
    assert sweet("detect-pii", "pii.csv").exit_code == 1
    assert sweet("detect-pii", "pii.csv", "--json").exit_code == 1
    assert sweet("detect-types", "pii.csv").exit_code == 1  # (email is flagged as PII)
    assert sweet("detect-pii", "even.csv").exit_code == 0
    assert sweet("detect-types", "even.csv").exit_code == 0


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
    out = tmp_path / "t.csv"
    written = output_json(sweet("new", "a", "b", "-r", "1,x", "-o", out, "--json"))
    assert written["rows"] == 1 and written["output"] == str(out)
    assert sweet("new", "a", "--json").exit_code == 2  # (--json needs -o)
    assert sweet("do", orders, "filter amount > 30", "--save", "big.sweet.yaml").exit_code == 0
    compiled = output_json(sweet("compile", "big.sweet.yaml", "--json"))
    assert compiled["to"] == "polars" and "df.filter" in compiled["code"]


def test_old_json_spellings_still_work(orders):
    assert output_json(sweet("profile", orders, "--format", "json")) == output_json(
        sweet("profile", orders, "--json")
    )
    assert sweet("profile", orders, "--format", "text").stdout.startswith("  Sheet: orders")


def test_json_is_json_without_nans():
    path = Path("nan.parquet")
    pl.DataFrame({"x": [1.0, float("nan"), float("inf")]}).write_parquet(path)
    peeked = output_json(sweet("peek", path, "--json"))
    assert [row["x"] for row in peeked["head"]] == [1.0, None, None]


# -----------------------------------------------------------------------------
# Exit codes
# -----------------------------------------------------------------------------


def test_an_unexpected_error_is_one_line_and_exits_2(orders, monkeypatch):
    def boom(self, **options):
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


def test_validate_fails_a_rule_it_cant_check(orders, tmp_path):
    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "rules:\n"
        "  - name: amount positive\n    column: amount\n    check: positive\n"
        "  - column: amount\n    check: '>= 0'\n"
        "  - name: region short\n    column: region\n    check: max_length(3)\n"
        "    severity: info\n"
    )
    result = sweet("validate", orders, "-r", rules)
    assert result.exit_code == 1
    lines = result.output.splitlines()
    assert lines[0] == "  Checked 3 rules: 1 passed, 1 error, 0 warnings, 1 info"
    assert lines[1].startswith(
        "  ✗ [error] amount positive: Can't be checked: 'positive' isn't a check Sweet knows"
    )
    assert lines[2].startswith("  ℹ [info] region short: Column 'region' has")
    assert lines[3] == "    Samples: 'East', 'West', 'North'"
    rules.write_text("rule:\n  - column: amount\n    check: '> 0'\n")  # (A misspelt key)
    result = sweet("validate", orders, "-r", rules)
    assert result.exit_code == 2
    assert result.output == "Error: Expected a `rules:` list, and found rule\n"
    rules.write_text("rules: []\n")
    result = sweet("validate", orders, "-r", rules)
    assert result.exit_code == 2 and result.output.endswith("has no rules\n")


def test_one_is_said_as_one():
    """Not "(s)": one rule, one suggestion, and one column."""
    pl.DataFrame({"id": [1, 2, 3], "name": [" a", "b", None]}).write_csv("t.csv")
    Path("r.yaml").write_text("rules:\n  - column: id\n    check: not_null\n")
    assert sweet("validate", "t.csv", "-r", "r.yaml").output == "  ✓ The rule passed.\n"
    assert sweet("suggest", "t.csv").output.startswith(
        "  1 suggestion:\n  1. [trim_whitespace] 1 column has leading/trailing whitespace → trim"
    )
    assert "Missing values: 1 (16.7% of all cells) across 1 column: name." in (
        sweet("describe", "t.csv").output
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
    result = sweet("generate", orders, "-r", "no-such-recipe")
    assert result.exit_code == 2 and "Unknown recipe: 'no-such-recipe'" in result.output


def test_the_labs_commands_say_where_they_went(orders):
    """They're the sweet-labs plugin's now (its tests try them), and not Sweet's to list."""
    if importlib.util.find_spec("sweet_labs"):
        pytest.skip("sweet-labs is installed")
    for args in (["semantic-types", orders], ["scan", "--help"], ["recipe", "list"]):
        result = sweet(*args)
        assert result.exit_code == 2
        assert result.output.splitlines()[-1] == (
            f"Error: `sweet {args[0]}` is in the sweet-labs plugin, with Sweet's other "
            "experimental features: pip install sweet-labs"
        )
    commands = sweet("--help").output.split("Commands:")[1].splitlines()
    listed = {line.split()[0] for line in commands if line.strip()}
    assert "profile" in listed and not cli.LABS & listed


# -----------------------------------------------------------------------------
# sweet commit, log, and diff
# -----------------------------------------------------------------------------


def test_commits_last_between_runs(orders):
    result = sweet("log", orders)
    assert result.exit_code == 0 and "No commits yet" in result.output
    result = sweet("diff", orders)
    assert result.exit_code == 2 and "has no commits to compare with" in result.output
    committed = output_json(sweet("commit", orders, "-m", "as it came", "--json"))
    assert Path(".sweet/commits/orders.csv/log.jsonl").exists()
    assert sweet("diff", orders, "-k", "id").exit_code == 0  # (Nothing changed since)
    frame = pl.read_csv(orders)
    frame.with_columns(amount=pl.when(pl.col("id") == 2).then(99.0).otherwise("amount")).write_csv(
        orders
    )
    assert sweet("commit", orders, "-m", "fixed an amount").exit_code == 0
    log = output_json(sweet("log", orders, "--json"))
    assert [e["message"] for e in log] == ["fixed an amount", "as it came"]
    assert log[0]["parent_id"] == committed["id"]
    lines = sweet("log", orders).output.splitlines()
    assert lines[0] == "  2 commits:" and lines[1].endswith("· 40 × 3 · fixed an amount")
    frame.write_csv(orders)  # (Back as it came)
    result = sweet("diff", orders, "-k", "id")
    assert result.exit_code == 1
    assert "    ~ id 2: amount 99.0 → 1.0" in result.output


def test_diff_examples_read_as_lines(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pl.DataFrame({"id": [1, 2, 3], "x": ["p", "q", "r"], "n": [1, 2, 3]}).write_csv(a)
    pl.DataFrame({"id": [2, 3, 4], "x": ["q", "R", None], "n": [2, 3, 4]}).write_csv(b)
    result = sweet("diff", a, b, "-k", "id")
    examples = result.output.split("examples:\n")[1].splitlines()
    assert examples == [
        "    − id 1: x 'p', n 1",
        "    ~ id 3: x 'r' → 'R'",
        "    + id 4: x null, n 4",
    ]
    long = tmp_path / "long.csv"
    pl.DataFrame({"id": [2, 3, 4], "x": ["q", "R", "z" * 200], "n": [2, 3, 4]}).write_csv(long)
    lines = sweet("diff", a, long, "-k", "id").output.splitlines()
    assert lines[-1].endswith("…") and len(lines[-1]) == 4 + 110


def test_diff_without_a_key_compares_whole_rows(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pl.DataFrame({"id": [1, 2, 3], "x": ["p", "q", "r"]}).write_csv(a)
    pl.DataFrame({"id": [1, 2, 3], "x": ["p", "Q", "r"]}).write_csv(b)
    result = sweet("diff", a, b)
    assert result.exit_code == 1  # (The same number of rows, but one changed)
    lines = result.output.splitlines()
    assert lines[:3] == ["  +1 row · −1 row", "  rows: 3 → 3", "  added 1 · removed 1 · unchanged 2"]
    assert "a changed row is one removed and one added" in lines[3]
    assert lines[-2:] == ["    − row 2: id 2, x 'q'", "    + row 2: id 2, x 'Q'"]
    assert sweet("diff", a, a).exit_code == 0
    markdown = sweet("diff", a, b, "--format", "markdown").output
    assert "- `− row 2: id 2, x 'q'`" in markdown and "{" not in markdown


def test_diff_keys_split_on_commas(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pl.DataFrame({"r": ["E", "E", "W"], "m": [1, 2, 1], "v": [1, 2, 3]}).write_csv(a)
    pl.DataFrame({"r": ["E", "E", "W"], "m": [1, 2, 1], "v": [1, 5, 3]}).write_csv(b)
    for keys in (["-k", "r,m"], ["-k", "r, m"], ["-k", "r", "-k", "m"]):
        result = sweet("diff", a, b, *keys, "--json")
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout)["key"] == ["r", "m"]
        assert json.loads(result.stdout)["rows"]["changed"] == 1
    assert "and 2 if they can't be compared" in " ".join(sweet("diff", "--help").output.split())


def test_diff_a_retyped_column_and_key(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pl.DataFrame({"id": [1, 2, 3], "v": [100, 200, 300]}).write_parquet(a)
    pl.DataFrame({"id": ["1", "2", "3"], "v": [100.0, 200.5, 300.0]}).write_parquet(b)
    diffed = json.loads(sweet("diff", a, b, "-k", "id", "--json").stdout)
    assert diffed["columns"]["type_changes"] == {"id": ["Int64", "String"], "v": ["Int64", "Float64"]}
    assert diffed["rows"]["changed"] == 1 and diffed["columns"]["changed_cells"] == {"v": 1}
    pl.DataFrame({"id": [[1], [2], [3]], "v": [1, 2, 3]}).write_parquet(b)
    result = sweet("diff", a, b, "-k", "id")
    assert result.exit_code == 2
    assert result.output.startswith("Error: Key id is Int64 in the first table and List(Int64)")


# -----------------------------------------------------------------------------
# Bundles, and a file's tables
# -----------------------------------------------------------------------------


@pytest.fixture
def bundle(orders):
    from sweet.core.workspace import Workspace

    pl.DataFrame({"region": ["East", "West"], "manager": ["Ana", "Bo"]}).write_csv("regions.csv")
    ws = Workspace()
    ws.read("orders.csv")
    ws.do("filter amount >= 20")
    ws.read("regions.csv")
    ws._workbook.set_current_sheet("orders")
    return ws.save("shop.sweet")


def test_a_bundle_reads_as_its_sheets(bundle):
    """peek, query, and describe read a bundle's sheets as a database's tables (each with
    its steps' result), and `open --json` says what it opens."""
    result = sweet("peek", bundle)
    assert result.exit_code == 2 and "has 2 tables (orders, regions): pass --table" in result.output
    peeked = output_json(sweet("peek", bundle, "--table", "orders", "--json"))
    assert (peeked["source"], peeked["rows"]) == ("orders in shop.sweet", 20)
    sql = "SELECT manager, COUNT(*) AS n FROM orders JOIN regions USING (region) GROUP BY 1 ORDER BY 1"
    queried = output_json(sweet("query", bundle, sql, "--json"))
    assert queried["head"] == [{"manager": "Ana", "n": 5}, {"manager": "Bo", "n": 5}]
    described = output_json(sweet("describe", bundle, "--table", "regions", "--json"))
    assert described["description"].startswith("Dataset 'regions': 2 rows × 2 columns.")
    opened = output_json(sweet("open", bundle, "--json"))
    assert (opened["sheets"], opened["active"]) == (["orders", "regions"], "orders")


def test_a_file_of_tables_says_how_to_read_one(bundle):
    """A command without --table says how to save one table as a file of its own (and
    one with it, to pass it), rather than the Python API's `table=`."""
    result = sweet("profile", bundle)
    assert result.exit_code == 2
    assert "shop.sweet has 2 tables (orders, regions): sweet profile reads one" in result.output
    assert "sweet load shop.sweet --table orders -e orders.parquet" in result.output
    assert "table=" not in result.output
    result = sweet("describe", bundle)
    assert result.exit_code == 2 and result.output.strip().endswith("pass --table")
    result = sweet("export", bundle, "out.csv")  # (Its --table is the table it writes to)
    assert result.exit_code == 2 and "sweet export reads one" in result.output


def test_files_that_differ_say_how_a_command_reads_them():
    Path("logs").mkdir()
    pl.DataFrame({"at": [1, 2], "level": ["info", "warn"]}).write_csv("logs/a.csv")
    pl.DataFrame({"at": [3], "message": ["disk full"]}).write_csv("logs/b.csv")
    result = sweet("profile", "logs")
    assert result.exit_code == 2
    assert "sweet load logs --union-by-name -e all.parquet makes one file" in result.output
    assert "for sweet profile to read" in result.output
    described = output_json(sweet("describe", "logs", "--union-by-name", "--json"))
    assert described["rows"] == 3


def test_describe_wraps_a_line_per_sentence(orders):
    result = sweet("describe", orders, "--width", "40")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "Dataset 'orders': 40 rows × 3 columns."
    assert all(len(line) <= 40 for line in lines) and len(lines) > 4
    assert "\n" not in output_json(sweet("describe", orders, "--json"))["description"]


def test_query_reads_the_table_named_for_the_file(orders):
    """As its help's example has it (`FROM orders`, for orders.csv)."""
    sql = "SELECT region, COUNT(*) AS n FROM orders GROUP BY region ORDER BY region"
    assert output_json(sweet("query", orders, sql, "--json"))["rows"] == 4
    assert "FROM orders GROUP BY region" in sweet("query", "--help").output


def test_sharing_a_pipeline_keeps_its_steps(orders):
    """`share` reads a pipeline's data as `run` does, and the bundle keeps its steps (with
    the data from before them, so they can be edited)."""
    from sweet.core.workspace import Workspace

    saved = ("orders.csv", "filter amount >= 30", "sort -amount", "--save", "big.sweet.yaml")
    assert sweet("do", *saved).exit_code == 0
    shared = output_json(sweet("share", "big.sweet.yaml", "big", "--json"))
    assert shared["sheets"] == ["orders"]  # (The pipeline's name, its sheet's)
    ws = Workspace.open("big.sweet")
    assert [s.kind for s in ws.steps()] == ["filter", "sort"]
    assert ws.df["amount"].to_list()[:2] == [39.0, 38.0]
    ws.edit_steps(ws.steps()[:1])
    assert ws.df["amount"].to_list()[:2] == [30.0, 31.0]
