"""Tests for how `sweet` routes arguments: targets to the viewer, or subcommands."""

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "sweet.ui.viewer.run_viewer",
        lambda targets, **kw: calls.append(("viewer", targets, kw)),
    )
    return calls


def run(*args, input=None):
    return CliRunner().invoke(cli.main, list(args), input=input, catch_exceptions=False)


def test_targets_open_the_viewer(launched):
    result = run("a.parquet", "logs/*.csv")
    assert result.exit_code == 0
    kind, targets, kw = launched[0]
    assert (kind, targets) == ("viewer", ["a.parquet", "logs/*.csv"])
    assert kw["stdin_data"] is None and kw["lazy"] is None
    assert kw["session"] == "" and kw["mask_pii"] is False  # Agents can attach by default


def test_file_option_and_lazy_flag(launched):
    run("--eager", "-f", "a.csv", "b.csv")
    assert launched[0][1] == ["a.csv", "b.csv"]
    assert launched[0][2]["lazy"] is False


def test_no_targets_opens_empty_viewer(launched):
    run()
    assert launched[0][:2] == ("viewer", [])


def test_session_flags(launched):
    run("--no-session", "a.csv")
    run("--session", "demo", "--mask-pii", "a.csv")
    assert launched[0][2]["session"] is None
    assert launched[1][2]["session"] == "demo" and launched[1][2]["mask_pii"] is True


def test_piped_stdin(launched):
    run(input="x,y\n1,2\n")
    kind, targets, kw = launched[0]
    assert targets == ["-"]
    assert kw["stdin_data"] == b"x,y\n1,2\n"


def test_databases_open_in_the_viewer(launched):
    run("warehouse.duckdb", "app.sqlite")
    run("--db", "postgres://host/db", "a.csv")
    assert launched[0][:2] == ("viewer", ["warehouse.duckdb", "app.sqlite"])
    assert launched[1][:2] == ("viewer", ["a.csv", "postgres://host/db"])


def test_subcommands_still_work(launched, tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("a,b\n1,2\n")
    result = run("profile", str(path))
    assert result.exit_code == 0
    assert launched == []
    assert "a" in result.output


def test_follow_keeps_stdin_open(launched, monkeypatch):
    monkeypatch.setattr(cli, "_keep_piped_stdin", lambda: 99)
    run("--follow")
    kind, targets, kw = launched[0]
    assert targets == ["-"] and kw["follow"] is True and kw["stdin_fd"] == 99


def test_follow_file(launched):
    run("-F", "events.ndjson")
    assert launched[0][1] == ["events.ndjson"] and launched[0][2]["follow"] is True


def test_new_opens_a_made_sheet(launched):
    run("new")
    run("new", "region", "revenue: Int64", "-n", "plan", "--no-session")
    run("new", "region", "revenue", "-r", "East,120", "-r", "West,95")
    (_, targets, kw), (_, _, typed), (_, _, rows) = launched
    assert targets == [] and kw["new_sheet"] == ("untitled", None) and kw["session"] == ""
    name, frame = typed["new_sheet"]
    assert name == "plan" and frame.height == 0 and typed["session"] is None
    assert dict(frame.schema) == {"region": pl.String, "revenue": pl.Int64}
    assert rows["new_sheet"][1].rows() == [("East", 120), ("West", 95)]


def test_new_from_csv(launched):
    run("new", "--csv", "a,b\n1,x\n", "b: String")
    run("new", "--csv", "-", input="a\tb\n1\t2026-01-31\n")
    first, piped = (kw["new_sheet"][1] for _, _, kw in launched)
    assert first.rows() == [(1, "x")]
    assert dict(piped.schema) == {"a": pl.Int64, "b": pl.Date}


def test_new_writes_a_file(launched, tmp_path):
    path = tmp_path / "plan.csv"
    result = run("new", "region", "revenue", "-r", "East,120", "-o", str(path))
    assert result.output == (
        f"Wrote {path}: 1 row × 2 columns (region String, revenue Int64)\n"
    )
    assert path.read_text() == "region,revenue\nEast,120\n" and launched == []


@pytest.mark.parametrize(
    "args,message",
    [
        (["-r", "East"], "Rows (-r) need COLUMNS to name them"),
        (["a", "-r", "1,2"], "Row 1 (1,2) has 2 values, but there is 1 column ('a'): quote"),
        (["a: number"], "Unknown type 'number' for 'a'"),
        (["a", "-r", "1", "--csv", "a\n1"], "Give rows (-r) or --csv, not both"),
        (["-o", "x.csv"], "Name the columns (or give rows or --csv) to write a table"),
    ],
)
def test_new_errors(launched, args, message):
    result = CliRunner().invoke(cli.main, ["new", *args])
    assert result.exit_code != 0 and message in result.output and launched == []
