"""The labs commands, back in `sweet` with the plugin installed: what they print, their
`--json`, and their exit codes; and the older tool set, with `sweet mcp --labs`."""

import json
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core.session import Session
from sweet.session.mcp import LocalBackend, SweetMCP
from sweet_labs import learning

AGENT = "agent:test"


@pytest.fixture(autouse=True)
def plain(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # (Short paths, and no .sweet/conventions.yaml)
    monkeypatch.delenv("COLUMNS", raising=False)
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


def sweet(*args):
    return CliRunner().invoke(cli.main, [str(a) for a in args])


def output_json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_the_commands_are_back():
    listed = sweet("--help").stdout
    commands = {line.split()[0] for line in listed.partition("Commands:")[2].splitlines() if line}
    assert cli.LABS <= commands  # (Importing sweet_labs, as these tests do, adds them)
    listed = sweet("plugins", "list").stdout
    lines = listed.splitlines()
    labs = [i for i, line in enumerate(lines) if line.strip().startswith("✓ labs (sweet-labs ")]
    assert labs, listed  # (Sweet loaded it: not ✗, as when this Sweet's too old for it)
    assert lines[labs[0] + 1].strip().startswith("commands: scan, serve, memory, pipeline")


def test_scan_labels_text_lengths(orders):
    """They used to print as the text's mean, min, and max."""
    result = sweet("scan", orders)
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    region = lines.index(next(line for line in lines if line.strip().startswith("region")))
    assert lines[region + 1].strip() == "length 4–5 (mean 4.33)"
    assert lines[region + 3].strip().startswith("mean=19.5  std=11.69  min=0.0  max=39.0")


def test_they_speak_json(orders):
    made = output_json(sweet("augment", orders, "row_number", "--json"))
    assert made["column"] == "_row_number" and made["columns"] == 4
    filled = output_json(sweet("impute", orders, "region", "-m", "mode", "--json"))
    assert (filled["nulls_before"], filled["nulls_after"]) == (10, 0)
    assert output_json(sweet("conventions", "show", "--json")) == {"path": None}
    assert output_json(sweet("memory", "show", "--json"))["n_run_records"] == 0


def test_old_json_spellings_still_work(orders):
    assert isinstance(output_json(sweet("semantic-types", orders, "--json-output")), list)
    assert "--json-output" not in sweet("semantic-types", "--help").stdout


def test_usage_errors_exit_2(orders):
    assert sweet("relationships", orders).exit_code == 2
    result = sweet("pipeline", orders, "-s", "nope")
    assert result.exit_code == 2 and "no stage 'nope'" in result.output


async def test_mcp_labs_adds_the_older_tools(people_session):
    labs = SweetMCP(LocalBackend(people_session, AGENT), labs=True)
    names = [t.name for t in await labs.list_tools()]
    assert "sweet_scan" in names and "view" in names
    result = await labs.call_tool("sweet_sheets", {})
    assert "people" in result[0].text  # (It shares the session's workspace)
    assert learning.watched(people_session.workspace)  # (And learns from its steps)


@pytest.fixture
def people_session():
    path = Path("people.csv")
    pl.DataFrame({"id": [1, 2, 3], "name": ["Ann", "Bo", "Cy"]}).write_csv(path)
    session = Session()
    session.open(str(path))
    return session
