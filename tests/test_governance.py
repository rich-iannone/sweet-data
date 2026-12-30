"""Scoped grants (what agents may reach), guards on exports, and `sweet audit`."""

import json
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from sweet.cli import main
from sweet.core import audit
from sweet.core.policy import EVERY_AGENT, Grant, Policy, PolicyError
from sweet.core.session import Session, SessionError

from .extras import needs_mcp

AGENT = "agent:claude"
SSN = "123-45-6789"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder (with `.sweet/`), as the working folder, with two files."""
    (tmp_path / ".sweet").mkdir()
    pl.DataFrame(
        {"id": [1, 2, 3], "name": ["Ann", "Bo", "Cy"], "ssn": [SSN, "987-65-4321", "5"]}
    ).write_csv(tmp_path / "people.csv")
    pl.DataFrame({"order": [1, 2], "id": [1, 3], "amount": [9.5, 20.0]}).write_csv(
        tmp_path / "orders.csv"
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def session_with(project: Path, grants: dict, mode: str = "auto") -> Session:
    path = project / ".sweet" / "policy.yaml"
    path.write_text(json.dumps({"mode": mode, "grants": grants}))  # (JSON is YAML)
    session = Session(policy=Policy.load(path))
    session.open(str(project / "people.csv"))
    session.open(str(project / "orders.csv"))
    return session


# -----------------------------------------------------------------------------
# Grants, as read from a policy
# -----------------------------------------------------------------------------


class TestGrant:
    def test_one_grant_for_every_agent(self):
        policy = Policy.from_dict({"grants": {"sheets": ["orders"], "operations": "query"}})
        assert policy.grants == {"*": Grant(sheets=["orders"], operations=["query"])}

    def test_by_agent(self):
        policy = Policy.from_dict({"grants": {"*": {"sheets": ["o*"]}, "claude": {"steps": []}}})
        assert [g.sheets for g in policy.grants_for(AGENT)] == [["o*"], None]
        assert len(policy.grants_for("agent:other")) == 1
        assert policy.grants_for("human") == [] and policy.grants_for("human:sam") == []

    def test_round_trip(self):
        data = {"grants": {"*": {"columns": ["id"]}, "claude": {"exports": ["pipeline"]}}}
        policy = Policy.from_dict(data)
        assert Policy.from_dict(policy.to_dict()).grants == policy.grants
        assert "grants" not in Policy().to_dict()

    @pytest.mark.parametrize(
        "grants, said",
        [
            ({"*": {"sheet": ["a"]}}, "Unknown key 'sheet'"),
            ({"*": {"operations": ["delete"]}}, "Unknown operation 'delete'"),
            ({"*": {"columns": [1]}}, "must be a list of names"),
            ({"*": ["orders"]}, "must be a mapping"),
            (["orders"], "'grants' in a policy must be a mapping"),
        ],
    )
    def test_mistakes(self, grants, said):
        with pytest.raises(ValueError, match=said):
            Policy.from_dict({"grants": grants})

    def test_both_grants_must_allow(self):
        grants = {"*": {"operations": ["query", "change"]}, "claude": {"operations": ["query"]}}
        policy = Policy.from_dict({"grants": grants})
        assert policy.may(AGENT, "query") and not policy.may(AGENT, "change")
        assert policy.may("agent:other", "change") and policy.may("human", "export")
        assert policy.grant_summary(AGENT) == {"operations": ["query"]}
        assert policy.grant_summary("human") is None


# -----------------------------------------------------------------------------
# Grants, in a session
# -----------------------------------------------------------------------------


class TestSheets:
    def test_only_granted_sheets(self, project):
        session = session_with(project, {"sheets": ["orders"]})
        assert [s["sheet"] for s in session.sheets(author=AGENT)] == ["orders"]
        assert [s["sheet"] for s in session.sheets()] == ["people", "orders"]
        status = session.status(AGENT)
        assert status["sheets"] == ["orders"] and status["grant"] == {"sheets": ["orders"]}
        assert "grants" not in status["masking"] and "grants" in session.status()["masking"]
        with pytest.raises(PolicyError, match="'people' isn't granted to agent:claude"):
            session.view("people", author=AGENT)
        with pytest.raises(PolicyError, match="isn't granted"):
            session.profile("people", author=AGENT)
        assert session.view("orders", author=AGENT)["total_rows"] == 2

    def test_queries_reach_only_granted_sheets(self, project):
        session = session_with(project, {"sheets": ["orders"]})
        assert session.query("SELECT sum(amount) AS s FROM orders", author=AGENT)["rows"]
        with pytest.raises(SessionError, match="Query failed"):
            session.query("SELECT * FROM people", author=AGENT)
        assert session.query("SELECT * FROM people")["returned"] == 3

    def test_current_sheet_not_granted(self, project):
        session = session_with(project, {"sheets": ["people"]})
        assert session.status(AGENT)["current_sheet"] is None  # (orders, opened last)
        with pytest.raises(PolicyError, match="The current sheet, 'orders',"):
            session.view(author=AGENT)

    def test_own_sheets(self, project):
        session = session_with(project, {"sheets": ["orders"]})
        made = session.create_sheet(csv="a,b\n1,2", name="scratch", author=AGENT)["sheet"]
        assert made == "scratch"
        assert [s["sheet"] for s in session.sheets(author=AGENT)] == ["orders", "scratch"]
        assert session.status(AGENT)["grant"]["own_sheets"] == ["scratch"]
        assert "scratch" not in [s["sheet"] for s in session.sheets(author="agent:other")]

    def test_undo_on_a_sheet_not_granted(self, project):
        session = session_with(project, {"sheets": ["orders"]})
        session.propose_step("filter id > 1", sheet="people")  # (The person's)
        with pytest.raises(PolicyError, match="not granted"):
            session.undo(author=AGENT)
        session.undo()
        session.propose_step("filter id > 1", sheet="orders", author=AGENT)
        session.undo(author=AGENT)


class TestColumns:
    def test_columns_not_granted_are_masked(self, project):
        session = session_with(project, {"sheets": ["people"], "columns": ["id", "name"]})
        view = session.view("people", author=AGENT)
        assert view["masked"] == {"ssn": "redact"} and SSN not in view["markdown"]
        assert SSN in session.view("people")["markdown"]
        assert SSN not in json.dumps(session.query("SELECT ssn FROM people", author=AGENT))

    def test_columns_made_from_them_too(self, project):
        session = session_with(project, {"sheets": ["people"], "columns": ["id", "name", "s*"]})
        assert session.masked_columns("people", AGENT) == {}
        session = session_with(project, {"sheets": ["people"], "columns": ["id", "name", "copy"]})
        session.propose_step("mutate copy = ssn", sheet="people")  # (The person's)
        masked = session.masked_columns("people", AGENT)
        assert set(masked) == {"ssn", "copy"}
        assert SSN not in json.dumps(session.view("people", author=AGENT))

    async def test_the_strip_says_so(self, project):
        from sweet.ui.viewer import ViewerApp

        policy = {"masks": {"ssn": "redact"}, "grants": {"columns": ["id"]}}
        (project / ".sweet" / "policy.yaml").write_text(json.dumps(policy))
        app = ViewerApp([str(project / "people.csv")])
        async with app.run_test(size=(120, 30)) as pilot:
            app.session.connect(AGENT)
            await pilot.pause(0.1)
            assert "🔒 1 mask rule, 1 grant" in str(app.query_one("#agent-strip").render())

    def test_every_agent_badge(self, project):
        session = session_with(
            project, {"*": {"columns": ["id", "name", "ssn"]}, "claude": {"columns": ["id"]}}
        )
        assert set(session.masked_columns("people", AGENT)) == {"name", "ssn"}
        assert session.masked_columns("people", EVERY_AGENT) == {}  # (The `*` grant's: none)


class TestOperations:
    def test_operations(self, project):
        session = session_with(project, {"operations": ["query"]})
        session.query("SELECT 1 AS one", author=AGENT)
        with pytest.raises(PolicyError, match="'change' isn't granted to agent:claude"):
            session.propose_step("filter id > 1", sheet="people", author=AGENT)
        with pytest.raises(PolicyError, match="'open' isn't granted"):
            session.open(str(project / "people.csv"), author=AGENT)
        with pytest.raises(PolicyError, match="'present' isn't granted"):
            session.narrate("Look", author=AGENT)
        with pytest.raises(PolicyError, match="'export' isn't granted"):
            session.export(str(project / "out.csv"), sheet="orders", author=AGENT)
        session.propose_step("filter id > 1", sheet="people")  # (People aren't limited)

    def test_kinds_of_steps(self, project):
        session = session_with(project, {"steps": ["filter"]})
        session.propose_step("filter id > 1", sheet="people", author=AGENT)
        with pytest.raises(PolicyError, match="'sort' steps aren't granted"):
            session.propose_step("sort name", sheet="people", author=AGENT)


class TestExports:
    def test_what(self, project):
        session = session_with(project, {"exports": ["pipeline", "csv"]})
        session.export(str(project / "o.sweet.yaml"), what="pipeline", sheet="orders", author=AGENT)
        session.export(str(project / "o.csv"), sheet="orders", author=AGENT)
        with pytest.raises(PolicyError, match=r"Exporting data \(as .parquet\) isn't granted"):
            session.export(str(project / "o.parquet"), sheet="orders", author=AGENT)

    def test_where(self, project):
        session = session_with(project, {"export_to": ["out"]})
        session.export(str(project / "out" / "o.csv"), sheet="orders", author=AGENT)
        assert (project / "out" / "o.csv").is_file()  # (out/ made, as it's granted)
        with pytest.raises(PolicyError, match="may export only into out"):
            session.export(str(project / "o.csv"), sheet="orders", author=AGENT)
        with pytest.raises(PolicyError, match="may export only into out"):
            session.export(str(project / "out" / ".." / "o.csv"), sheet="orders", author=AGENT)
        session.export(str(project / "o.csv"), sheet="orders")  # (The person may)

    def test_never_into_sweet_or_over_a_source(self, project):
        session = session_with(project, {})
        with pytest.raises(PolicyError, match=r"can't write into \.sweet/"):
            session.export(str(project / ".sweet" / "audit.jsonl"), sheet="orders", author=AGENT)
        with pytest.raises(PolicyError, match="A sheet was read from"):
            session.export(str(project / "orders.csv"), sheet="orders", author=AGENT)
        # (Without a policy file: the working folder's .sweet/)
        bare = Session(policy=Policy(mode="auto"))
        bare.open(str(project / "orders.csv"))
        with pytest.raises(PolicyError, match="into .sweet/"):
            bare.export(".sweet/x.csv", author=AGENT)


# -----------------------------------------------------------------------------
# The audit log, and `sweet audit`
# -----------------------------------------------------------------------------


@pytest.fixture
def logged(project):
    """A project with an audit log of two sessions."""
    (project / ".sweet" / "policy.yaml").write_text("mode: auto\n")
    for _ in range(2):
        session = Session(policy=Policy.discover())
        session.open(str(project / "people.csv"))
        session.propose_step("filter id > 1", author=AGENT)
        session.undo()
    return project / ".sweet" / "audit.jsonl"


def tamper(path: Path, line: int) -> None:
    lines = path.read_text().splitlines()
    lines[line] = lines[line].replace(AGENT, "human")
    path.write_text("\n".join(lines) + "\n")


class TestAudit:
    def test_find_log(self, project, logged):
        assert audit.find_log() == logged.resolve()
        assert audit.find_log(project / ".sweet") == logged.resolve()

    def test_no_log(self, tmp_path, project):
        with pytest.raises(audit.NoLog, match="once it has a policy"):
            audit.find_log(tmp_path.parent)
        (project / ".sweet" / "policy.yaml").write_text("mode: auto\n")
        with pytest.raises(audit.NoLog, match="No audit log yet"):
            audit.find_log()

    def test_verify(self, logged):
        chains = audit.verify(logged)
        assert [c["entries"] for c in chains] == [4, 4]
        assert all(c["intact"] and c["broken_at"] is None for c in chains)
        tamper(logged, 2)
        first, second = audit.verify(logged)
        assert (first["intact"], first["broken_at"], second["intact"]) == (False, 2, True)

    def test_records(self, logged):
        rows = audit.records(logged)
        assert len(rows) == 8 and list(rows[0]) == list(audit.COLUMNS)
        assert json.loads(rows[0]["payload"])["metadata"]["format"] == "csv"
        assert {r["author"] for r in audit.records(logged, author="agent")} == {AGENT}
        assert len(audit.records(logged, author="human")) == 6
        chain = rows[0]["chain"]
        assert {r["chain"] for r in audit.records(logged, chain=chain[:4])} == {chain}
        import datetime as dt

        later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)
        assert audit.records(logged, since=later) == []
        assert len(audit.records(logged, since=dt.datetime(2000, 1, 1))) == 8  # (No zone)
        tamper(logged, 2)
        assert [r["intact"] for r in audit.records(logged)][:4] == [True, True, False, False]

    @pytest.mark.parametrize("suffix", ["csv", "parquet", "jsonl", "json"])
    def test_write(self, logged, tmp_path, suffix):
        out = tmp_path / f"audit.{suffix}"
        audit.write(audit.records(logged), out)
        reader = {"csv": pl.read_csv, "parquet": pl.read_parquet, "jsonl": pl.read_ndjson}
        frame = reader.get(suffix, pl.read_json)(out)
        assert frame.columns == list(audit.COLUMNS) and frame.height == 8

    @needs_mcp
    async def test_refusals(self, project):
        from sweet.session.mcp import LocalBackend
        from sweet.session.server import SessionServer

        session = session_with(project, {"sheets": ["orders"], "exports": ["csv"]})
        with pytest.raises(PolicyError):
            await LocalBackend(session, AGENT).call("view", sheet="people")
        served = await SessionServer(session, name="t")._dispatch(
            "export", {"path": str(project / "o.parquet")}, AGENT
        )  # (On the current sheet, orders)
        assert "isn't granted" in served["error"]["message"]
        await SessionServer(session, name="t")._dispatch("view", {"sheet": "people"}, "human")
        refused = [e for e in session.workspace.audit.entries if e.action == "refused"]
        assert [(e.author, e.sheet, e.payload["call"]) for e in refused] == [
            (AGENT, "people", "view"),
            (AGENT, "orders", "export"),
        ]  # (A person is never refused by a grant; a refusal of theirs isn't recorded)
        assert "Exporting data (as .parquet)" in refused[1].payload["reason"]

    def test_not_a_log(self, tmp_path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"chain": "x", "seq": 0}\n')
        with pytest.raises(ValueError, match="isn't an audit log"):
            audit.verify(bad)
        bad.write_text("[1, 2]\n")
        with pytest.raises(ValueError, match="isn't an audit log"):
            audit.verify(bad)


class TestAuditCommand:
    def test_verify(self, logged):
        result = CliRunner().invoke(main, ["audit", "verify"])
        assert result.exit_code == 0, result.output
        assert "2 chains, 8 entries" in result.output and "Intact." in result.output
        tamper(logged, 6)
        result = CliRunner().invoke(main, ["audit", "verify"])
        assert result.exit_code == 1 and "BROKEN at entry 2" in result.output
        data = json.loads(CliRunner().invoke(main, ["audit", "verify", "--json"]).output)
        assert data["intact"] is False and [c["intact"] for c in data["chains"]] == [True, False]

    def test_verify_a_file(self, logged, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path.parent)
        result = CliRunner().invoke(main, ["audit", "verify", str(logged)])
        assert result.exit_code == 0 and "Intact." in result.output

    def test_no_log(self, project):
        result = CliRunner().invoke(main, ["audit", "verify"])
        assert result.exit_code == 2 and "No audit log" in result.output
        result = CliRunner().invoke(main, ["audit", "export"])
        assert result.exit_code == 2

    def test_export(self, logged, tmp_path):
        result = CliRunner().invoke(main, ["audit", "export", "--author", "agent"])
        assert result.exit_code == 0
        lines = [json.loads(line) for line in result.output.splitlines()]
        assert [(r["author"], r["action"]) for r in lines] == [(AGENT, "step")] * 2
        out = tmp_path / "audit.csv"
        args = ["audit", "export", "-o", str(out), "--since", "2000-01-01"]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0 and "Wrote 8 entries" in result.output
        assert pl.read_csv(out).height == 8
        result = CliRunner().invoke(main, ["audit", "export", "--since", "yesterday"])
        assert result.exit_code == 2 and "isn't an ISO 8601 time" in result.output
        data = json.loads(CliRunner().invoke(main, ["audit", "export", "--json"]).output)
        assert len(data) == 8 and data[0]["intact"] is True
