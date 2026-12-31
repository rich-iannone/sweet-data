"""Tests for the live co-pilot: policy, sessions, the session server, and `sweet mcp`."""

import asyncio
import datetime as dt
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from sweet.core.policy import Policy, PolicyError, detect_pii
from sweet.core.session import ControlError, Selection, Session, SessionError
from sweet.core.steps import Step
from sweet.session import RemoteError, SessionClient, SessionServer, list_sessions
from sweet.session.registry import SessionInfo

from .extras import needs_mcp

try:
    from sweet.session.mcp import STEP_HELP, TOOLS, LocalBackend, SweetMCP, headless_policy
except ModuleNotFoundError:  # (Without the mcp extra: the tests that need it skip)
    pass

AGENT = "agent:test"
SSNS = ["123-45-6789", "987-65-4321", "555-12-3456"]


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.csv"
    pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Ann", "Bo", "Cy"],
            "email": ["ann@x.com", "bo@y.org", "cy@z.net"],
            "ssn": SSNS,
            "amount": [10.0, -5.0, 30.0],
        }
    ).write_csv(path)
    return path


@pytest.fixture
def session(people):
    s = Session()
    s.open(str(people))
    return s


def leaks(text) -> list[str]:
    text = json.dumps(text, default=str) if not isinstance(text, str) else text
    return [v for v in SSNS if v in text or v[-4:] + '"' in text]


# -----------------------------------------------------------------------------
# Policy
# -----------------------------------------------------------------------------


class TestPolicy:
    def test_detect_pii(self, people):
        found = detect_pii(pl.read_csv(people))
        assert found == {"name": "name", "email": "email", "ssn": "ssn"}

    @pytest.mark.parametrize(
        "column,kind",
        [
            # Each of these was flagged, as its letters held a pattern's
            *[(c, None) for c in ["hotel_id", "cancelled", "excellent_rating", "intel_score"]],
            *[(c, None) for c in ["fax_free", "adobe_version", "zip_count", "satellite"]],
            *[(c, None) for c in ["product_name", "customer_id", "is_mobile", "loyalty_card"]],
            # And these weren't
            *[(c, "name") for c in ["name", "customer", "customerName", "emergency_contact"]],
            ("ship_address", "address"), ("ZIPCode", "address"), ("address_line_1", "address"),
            ("email_address", "email"), ("IPAddress", "ip_address"), ("clientIP", "ip_address"),
            ("phone2", "phone"), ("work_mobile", "phone"), ("birthDate", "date_of_birth"),
            ("social_security_number", "ssn"), ("card_no", "credit_card"),
            # A machine's address isn't a place
            *[(c, None) for c in ["mac_address", "macAddr", "server_address", "wallet_address"]],
            ("home_address", "address"), ("billing_address", "address"),
        ],
    )
    def test_detect_pii_by_the_words_of_a_name(self, column, kind):
        """A name's words say what it holds, not the letters in it."""
        assert detect_pii(pl.DataFrame({column: [1, 2]})).get(column) == kind

    def test_digits_alone_arent_a_phone(self):
        """An ID, or a date, written as digits was a phone."""
        frame = pl.DataFrame(
            {
                "ref": ["00012345", "00012346", "00012347"],
                "day": ["20260302", "20260303", "20260304"],
                "amount": ["123456.789", "1.234.567", "98765.4321"],
                "contact": ["+1-555-0100", "(555) 123-4567", "+44 20 7946 0958"],
            }
        )
        assert detect_pii(frame) == {"contact": "phone"}

    @pytest.mark.parametrize(
        "method,first", [("redact", "•••"), ("partial", "•••6789"), ("null", None)]
    )
    def test_methods(self, method, first):
        p = Policy()
        p.add_mask("ssn", method)
        out = p.mask_frame(pl.DataFrame({"ssn": [SSNS[0], None]}))
        assert out["ssn"].to_list() == [first, None]

    def test_hash_is_stable_and_joinable(self):
        p = Policy()
        p.add_mask("k", "hash")
        a = p.mask_frame(pl.DataFrame({"k": ["x", "y", "x"]}))["k"].to_list()
        assert a[0] == a[2] != a[1] and a[0].startswith("h:")

    def test_agents_only_tighten(self):
        p = Policy(mode="auto")
        p.add_mask("ssn", "redact")
        with pytest.raises(PolicyError):
            p.remove_mask("ssn", author=AGENT)
        with pytest.raises(PolicyError):
            p.add_mask("ssn", "partial", author=AGENT)
        p.add_mask("ssn", "null", author=AGENT)  # Stronger is fine
        with pytest.raises(PolicyError):
            p.set_mask_pii(True, author=AGENT) or p.set_mask_pii(False, author=AGENT)
        p.set_mode("propose", author=AGENT)
        with pytest.raises(PolicyError):
            p.set_mode("auto", author=AGENT)

    def test_taint(self):
        p = Policy()
        p.add_mask("ssn")
        cols = ["id", "ssn"]
        assert p.propagate(Step("rename", {"mapping": {"ssn": "s"}}), cols, ["id", "s"]) == ["s"]
        assert p.propagate(
            Step("mutate", {"column": "c", "sql": "UPPER(ssn)"}), cols, [*cols, "c"]
        ) == ["c"]
        assert (
            p.propagate(Step("mutate", {"column": "d", "sql": "id * 2"}), cols, [*cols, "d"]) == []
        )
        assert p.propagate(Step("sql", {"query": "SELECT ssn AS id FROM df"}), cols, ["id"]) == [
            "id"
        ]

    def test_load_policy_file(self, tmp_path):
        (tmp_path / ".sweet").mkdir()
        (tmp_path / ".sweet" / "policy.yaml").write_text(
            "mode: read-only\nmask_pii: true\nmasks:\n  salary: hash\n"
        )
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        p = Policy.discover(sub)
        assert p.mode == "read-only" and p.mask_pii and p.masks["salary"].method == "hash"


# -----------------------------------------------------------------------------
# Masking can't leak through any agent-facing method
# -----------------------------------------------------------------------------


class TestNoLeaks:
    @pytest.fixture(autouse=True)
    def _mask(self, session):
        session.set_policy(mask="ssn", mode="auto")

    def test_view_and_markdown(self, session):
        out = session.view(author=AGENT)
        assert not leaks(out) and out["masked"] == {"ssn": "redact"}
        assert "•••" in out["markdown"]

    def test_human_sees_raw(self, session):
        assert SSNS[0] in session.view()["markdown"]

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT ssn FROM people",
            "SELECT ssn AS name FROM people",
            "SELECT UPPER(ssn) AS x, SUBSTR(ssn, 1, 3) AS y FROM people",
            "SELECT name || ssn AS z FROM people",
            "SELECT MAX(ssn) AS m FROM people",
        ],
    )
    def test_queries(self, session, sql):
        assert not leaks(session.query(sql, author=AGENT))

    def test_profile_hides_values(self, session):
        stats = session.profile(author=AGENT)["columns"]["ssn"]
        assert stats["masked"] == "redact" and "top_values" not in stats and "min" not in stats
        assert not leaks(stats)

    def test_derived_columns_stay_masked(self, session):
        for step in [
            Step("mutate", {"column": "copy", "sql": "ssn"}),
            Step("rename", {"mapping": {"ssn": "tax_id"}}),
            Step("sql", {"query": "SELECT tax_id AS amount2, * FROM df"}),
        ]:
            result = session.propose_step(step, author=AGENT)
            assert not leaks(result)
        assert not leaks(session.view(author=AGENT))
        assert not leaks(session.query("SELECT * FROM people", author=AGENT))

    def test_preview_masks_columns_before_they_exist(self, session):
        session.set_policy(mode="propose")
        result = session.propose_step(
            Step("mutate", {"column": "leak", "sql": "CASE WHEN id = 1 THEN ssn END"}), author=AGENT
        )
        assert result["status"] == "proposed" and not leaks(result)

    def test_preview_masks_through_pending_proposals(self, session):
        session.set_policy(mode="propose")
        session.propose_step(Step("rename", {"mapping": {"ssn": "tax_id"}}), author=AGENT)
        # (Overwriting a column, so the preview has samples of the changed cells)
        result = session.propose_step(
            Step("mutate", {"column": "name", "sql": "tax_id"}), author=AGENT
        )
        assert result["status"] == "proposed" and result["stacked_on"] == 1
        assert result["preview"]["samples"] and not leaks(result)

    def test_reshaping_keeps_masks(self, session):
        """Columns that splitting, combining, aggregating, unpivoting, or pivoting make from
        a masked column are masked too."""
        for step in [
            Step("split", {"column": "ssn", "by": "-", "into": ["area", "rest"], "keep": True}),
            Step("combine", {"columns": ["name", "ssn"], "into": "tag", "keep": True}),
            Step("unpivot", {"columns": ["ssn", "email"], "into": ["field", "secret"]}),
            Step("aggregate", {"by": "name", "aggs": {"top": "max(ssn)"}}),
            Step("pivot", {"index": "id", "on": "name", "values": "ssn"}),
        ]:
            assert not leaks(session.preview(step, author=AGENT)), step.label
        session.propose_step(Step("split", {"column": "ssn", "by": "-", "into": ["a", "b"]}),
                             author=AGENT)  # fmt: skip
        assert not leaks(session.view(author=AGENT))

    def test_no_pivot_on_a_masked_column(self, session):
        """A pivot on a masked column would make its values into column names."""
        pivot = Step("pivot", {"index": "id", "on": "ssn", "agg": "count"})
        with pytest.raises(PolicyError, match="'ssn' is masked"):
            session.propose_step(pivot, author=AGENT)
        assert session.preview(pivot)["columns"]["added"] == sorted(SSNS)  # The person may
        session.set_policy(mode="propose")
        session.propose_step(Step("rename", {"mapping": {"ssn": "tax_id"}}), author=AGENT)
        with pytest.raises(PolicyError, match="'tax_id' is masked"):
            session.propose_step(Step("pivot", {"on": "tax_id", "agg": "count"}), author=AGENT)
        session.set_policy(mode="auto")
        filtered = session.propose_step(Step("filter", {"sql": "amount > 0"}), author=AGENT)
        with pytest.raises(PolicyError, match="'ssn' is masked"):
            session.step_action("replace", filtered["step"], step=pivot.to_dict(), author=AGENT)

    def test_diff_samples(self, session):
        session.workspace.branch("b")
        session.workspace.apply_step(Step("mutate", {"column": "ssn", "sql": "ssn || '!'"}))
        assert not leaks(session.diff("people", "b", key=["id"], author=AGENT))

    def test_selection(self, session):
        session.set_selection(Selection("people", 0, 3, ["name", "ssn"]))
        out = session.get_selection(author=AGENT)
        assert not leaks(out) and SSNS[0] in json.dumps(session.get_selection())

    def test_data_export_blocked_pipeline_allowed(self, session, tmp_path):
        with pytest.raises(PolicyError):
            session.export(str(tmp_path / "x.csv"), author=AGENT)
        session.export(str(tmp_path / "p.sweet.yaml"), what="pipeline", author=AGENT)
        session.export(str(tmp_path / "x.csv"))  # The person may

    def test_a_made_sheets_pipeline_holds_its_data(self, session, tmp_path):
        session.create_sheet(rows=[{"name": "Ann", "ssn": SSNS[0]}], name="made")
        session.set_policy(mask="ssn")
        with pytest.raises(PolicyError, match="only the dbt export"):
            session.export(str(tmp_path / "m.sweet.yaml"), what="pipeline", author=AGENT)
        with pytest.raises(PolicyError):
            session.export(str(tmp_path / "m.py"), what="polars", author=AGENT)
        session.export(str(tmp_path / "m.sql"), what="dbt", author=AGENT)
        assert not leaks((tmp_path / "m.sql").read_text())
        session.export(str(tmp_path / "m.sweet.yaml"), what="pipeline")  # The person may
        assert SSNS[0] in (tmp_path / "m.sweet.yaml").read_text()
        # (Agents see a made sheet masked like any other)
        made = session.create_sheet(rows=[{"ssn": SSNS[1]}], author=AGENT)
        assert made["masked"] == {"ssn": "redact"} and not leaks(made)

    def test_mask_pii(self, session):
        session.set_policy(unmask="ssn")
        session.set_policy(mask_pii=True, author=AGENT)  # Agents may turn it on
        out = session.view(author=AGENT)
        assert not leaks(out) and "ann@x.com" not in json.dumps(out)

    @pytest.mark.parametrize(
        "step",
        [
            "cast ssn: Int64",
            "mutate x = CAST(ssn AS INTEGER)",
            "mutate x = STRPTIME(ssn, '%Y')",
            "filter CAST(ssn AS INTEGER) > 0",
            Step("polars", {"code": "df.with_columns(pl.col('ssn').cast(pl.Int64))"}),
            Step("sql", {"query": "SELECT CAST(ssn AS INTEGER) AS x FROM df"}),
        ],
        ids=lambda step: step if isinstance(step, str) else step.kind,
    )
    @pytest.mark.parametrize("mode", ["auto", "propose"])
    def test_errors_hide_masked_values(self, session, step, mode):
        """Errors quote the values that didn't fit, so an agent reads them without."""
        session.set_policy(mode=mode)
        with pytest.raises(SessionError) as e:
            session.propose_step(step, author=AGENT)
        message = str(e.value)
        assert not leaks(message) and "•••" in message and "ssn" in message
        if isinstance(step, Step) and step.kind == "polars":  # (Its quotes, as written)
            assert "Step 'polars df.with_columns(pl.col('ssn').cast(pl.Int64))' failed" in message
        with pytest.raises(SessionError) as e:
            session.propose_step(step)  # The person sees what didn't fit
        assert leaks(str(e.value))

    def test_errors_from_steps_run_again_hide_masked_values(self, session):
        """Removing, turning off, or replacing a step runs the ones after it again."""
        first = session.propose_step("mutate ssn = REPLACE(ssn, '-', '')", author=AGENT)
        session.propose_step("cast ssn: Int64", author=AGENT)
        for action, step in [("toggle", None), ("remove", None), ("replace", "mutate id = 1")]:
            with pytest.raises(SessionError, match="doesn't fit Int64") as e:
                session.step_action(action, first["step"], step=step, author=AGENT)
            assert not leaks(str(e.value))

    def test_alert_errors_hide_masked_values(self, session, people):
        session.add_alert({"sql": "CAST(ssn AS INTEGER) > 0"}, author=AGENT)
        session.monitors["people"].check(pl.read_csv(people))
        alert = session.alerts(author=AGENT)["recent"][0]
        assert alert["kind"] == "error" and "ssn" in alert["message"]
        assert not leaks(alert) and leaks(session.alerts()["recent"][0])

    def test_writing_over_a_column_masks_it(self, session):
        """A step that writes into a column there already, from a masked one."""
        session.propose_step("aggregate by name: amount = max(ssn)", author=AGENT)
        assert session.view(author=AGENT)["masked"]["amount"] == "redact"
        assert not leaks(session.view(author=AGENT))
        session.undo(author=AGENT)
        session.propose_step(Step("combine", {"columns": ["name", "ssn"], "into": "name"}),
                             author=AGENT)  # fmt: skip
        assert session.view(author=AGENT)["masked"]["name"] == "redact"
        assert not leaks(session.view(author=AGENT))

    @pytest.mark.parametrize("kind", ["join", "concat"])
    @pytest.mark.parametrize("mode", ["auto", "propose"])
    def test_personal_data_brought_in_is_masked(self, session, people, tmp_path, kind, mode):
        """With PII masking on, a join or a stack brings in columns detected as it."""
        cities = tmp_path / "cities.csv"
        pl.DataFrame({"id": [1, 2, 3], "city": ["Oslo", "Lima", "Pune"]}).write_csv(cities)
        session.set_policy(unmask="ssn", mask_pii=True, mode=mode)
        session.open(str(cities))
        params = {"path": str(people)} | ({"on": "id"} if kind == "join" else {})
        out = session.propose_step(Step(kind, params), sheet="cities", author=AGENT)
        seen = [out]
        if mode == "auto":
            assert {"ssn", "email"} <= set(session.view("cities", author=AGENT)["masked"])
            seen += [
                session.view("cities", author=AGENT),
                session.query("SELECT * FROM cities", author=AGENT),
                session.profile("cities", author=AGENT),
            ]
        assert not leaks(seen) and "ann@x.com" not in json.dumps(seen, default=str)

    def test_agents_cant_weaken_a_pii_mask(self, session):
        session.set_policy(mask_pii=True)
        with pytest.raises(PolicyError, match="can't weaken the mask on 'email'"):
            session.set_policy(mask="email", method="partial", author=AGENT)
        session.set_policy(mask="email", method="null", author=AGENT)  # Stronger is fine


# -----------------------------------------------------------------------------
# Permissions and attention
# -----------------------------------------------------------------------------


class TestPermissions:
    def test_read_only(self, session):
        session.set_policy(mode="read-only")
        with pytest.raises(PolicyError):
            session.propose_step(Step("filter", {"sql": "amount > 0"}), author=AGENT)
        assert session.view(author=AGENT)["total_rows"] == 3

    def test_propose_mode(self, session):
        result = session.propose_step(Step("filter", {"sql": "amount > 0"}), author=AGENT)
        assert result["status"] == "proposed"
        assert session.view()["total_rows"] == 3
        with pytest.raises(PolicyError):
            session.undo(author=AGENT)
        with pytest.raises(PolicyError):
            session.decide(result["proposal"], True, author=AGENT)
        session.decide(result["proposal"], True)
        assert session.view()["total_rows"] == 2
        assert session.workspace.steps()[0].author == AGENT

    def test_auto_mode(self, session):
        session.set_policy(mode="auto")
        result = session.propose_step(Step("filter", {"sql": "amount > 0"}), author=AGENT)
        assert result["status"] == "applied"
        step_id = session.workspace.steps()[0].id
        session.step_action("toggle", step_id, author=AGENT)
        assert session.view()["total_rows"] == 3
        session.undo(author=AGENT)
        assert session.view()["total_rows"] == 2

    def test_highlights(self, session):
        h = session.highlight(row=1, column="amount", note="negative", author=AGENT)
        assert h["kind"] == "cell"
        session.highlight(column="name", author="human")
        session.clear_highlights(author=AGENT)  # Agents clear only their own
        assert [x.author for x in session.highlights.values()] == ["human"]
        with pytest.raises(SessionError):
            session.highlight(column="nope", author=AGENT)

    def test_highlights_on_rows_go_when_rows_change(self, session):
        # Row highlights are by position, so once a step moves rows they'd point elsewhere
        session.highlight(row=1, column="amount", note="negative", author=AGENT)
        session.highlight(column="name", author=AGENT)
        session.propose_step(Step("filter", {"sql": "amount > 0"}), author="human")
        assert [h.kind for h in session.highlights.values()] == ["column"]

    def test_view_options(self, session):
        out = session.view(where="amount > 0", sort=["-amount"], columns=["name"], author=AGENT)
        assert out["total_rows"] == 2 and [r["name"] for r in out["rows"]] == ["Cy", "Ann"]

    def test_view_where_compares_a_date_to_text(self, tmp_path):
        """As a filter step does: it failed with "cannot compare 'date/datetime/time' to a string
        value"."""
        path = tmp_path / "days.parquet"
        days = [dt.date(2026, 3, 1), dt.date(2026, 3, 2), dt.date(2026, 3, 3)]
        pl.DataFrame({"day": days, "n": [1, 2, 3]}).write_parquet(path)
        s = Session()
        s.open(str(path))
        out = s.view(where="day >= '2026-03-02'", author=AGENT)
        assert out["total_rows"] == 2 and [r["n"] for r in out["rows"]] == [2, 3]

    def test_markdown_budget(self, session):
        out = session.view(max_chars=120)
        assert out["returned"] < 3 and "more rows not shown" in out["markdown"]

    def test_screen_without_ui(self, session):
        assert session.screen(author=AGENT)["ui"] is False
        with pytest.raises(SessionError):
            session.command("view.sort_ascending", author=AGENT)


class TestDemoGate:
    async def test_continuous_paces(self, session):
        session.start_demo("continuous", speed=4.0)
        loop = asyncio.get_running_loop()
        start = loop.time()
        await session.gate(AGENT)
        assert loop.time() - start >= 0.25

    async def test_step_mode_waits_for_advance(self, session):
        session.start_demo("step")
        task = asyncio.create_task(session.gate(AGENT))
        await asyncio.sleep(0.05)
        assert not task.done()
        session.advance()
        await asyncio.wait_for(task, 1)

    async def test_take_over_and_resume(self, session):
        session.start_demo("step")
        task = asyncio.create_task(session.gate(AGENT))
        await asyncio.sleep(0.05)
        session.take_control()
        with pytest.raises(ControlError):
            await asyncio.wait_for(task, 1)
        with pytest.raises(ControlError):
            await session.gate(AGENT)
        await session.gate("human")  # People are never gated
        session.resume()
        session.end_demo()
        await session.gate(AGENT)
        actions = [e.action for e in session.workspace.audit.entries]
        assert "take_control" in actions and "resume" in actions


class TestWait:
    @pytest.fixture(autouse=True)
    def _viewer(self, session):
        session.ui = SimpleNamespace()  # (Someone is there to decide)

    @staticmethod
    def propose(session, step, author=AGENT):
        step = Step("filter", {"sql": step}) if isinstance(step, str) else step
        return session.propose_step(step, author=author)["proposal"]

    async def test_returns_once_all_are_decided(self, session):
        first, second = self.propose(session, "amount > 0"), self.propose(session, "id > 1")
        task = asyncio.create_task(session.wait(timeout=5, author=AGENT))
        await asyncio.sleep(0.05)
        session.decide(first, True)
        await asyncio.sleep(0.05)
        assert not task.done()  # (One is still pending)
        session.decide(second, False)
        out = await asyncio.wait_for(task, 2)
        assert [(d["id"], d["status"]) for d in out["decided"]] == [
            (first, "accepted"),
            (second, "rejected"),
        ]
        assert out["pending"] == [] and "note" not in out
        # Each decision is returned once, unless asked for by id
        again = await session.wait(author=AGENT)
        assert again["decided"] == [] and "Nothing is waiting" in again["note"]
        by_id = await session.wait(proposal=first, author=AGENT)
        assert by_id["decided"][0]["status"] == "accepted"

    async def test_one_proposal(self, session):
        first, second = self.propose(session, "amount > 0"), self.propose(session, "id > 1")
        task = asyncio.create_task(session.wait(proposal=first, timeout=5, author=AGENT))
        await asyncio.sleep(0.05)
        session.decide(first, False)
        out = await asyncio.wait_for(task, 2)
        assert [d["id"] for d in out["decided"]] == [first]
        assert [p["id"] for p in out["pending"]] == [second]

    async def test_drops_come_with_the_reason(self, session):
        rename = self.propose(session, Step("rename", {"mapping": {"amount": "amt"}}))
        uses = self.propose(session, "amt > 0")
        session.decide(rename, False)
        out = await session.wait(author=AGENT)
        dropped = out["decided"][1]
        assert dropped["id"] == uses and dropped["status"] == "dropped"
        assert "amt" in dropped["reason"]

    async def test_timeout(self, session):
        proposal = self.propose(session, "amount > 0")
        out = await session.wait(timeout=0.1, author=AGENT)
        assert [p["id"] for p in out["pending"]] == [proposal]
        assert out["note"].startswith("Still waiting after 0.1s")
        # (The time it says is the time it waited, at least 0.1 s and at most 300)
        out = await session.wait(timeout=0, author=AGENT)
        assert out["note"].startswith("Still waiting after 0.1s")

    async def test_only_their_own(self, session):
        self.propose(session, "amount > 0", author="agent:other")
        out = await asyncio.wait_for(session.wait(timeout=5, author=AGENT), 1)
        assert out["pending"] == [] and "Nothing is waiting" in out["note"]

    async def test_without_a_viewer(self, session):
        session.ui = None
        self.propose(session, "amount > 0")
        out = await asyncio.wait_for(session.wait(timeout=5, author=AGENT), 1)
        assert "no viewer" in out["note"] and len(out["pending"]) == 1

    async def test_unknown_proposal(self, session):
        with pytest.raises(SessionError, match="No proposal with id 'nope'"):
            await session.wait(proposal="nope", author=AGENT)


# -----------------------------------------------------------------------------
# Session server
# -----------------------------------------------------------------------------


@pytest.fixture
def sessions_dir(monkeypatch):
    # Unix socket paths must be short, so avoid pytest's long tmp paths
    directory = Path(tempfile.mkdtemp(dir="/tmp", prefix="sw"))
    monkeypatch.setenv("SWEET_SESSIONS_DIR", str(directory))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


class TestServer:
    async def test_round_trip(self, session, sessions_dir):
        server = SessionServer(session, name="t")
        info = await server.start()
        assert (sessions_dir / "t.json").stat().st_mode & 0o777 == 0o600
        client = await SessionClient.connect("t", client="claude")
        assert client.status["agents"] == ["agent:claude"]
        assert (await client.call("view", limit=1))["returned"] == 1
        with pytest.raises(RemoteError) as e:
            await client.call("undo")
        assert e.value.code == -32001
        with pytest.raises(RemoteError) as e:
            await client.call("frobnicate")
        assert e.value.code == -32601
        with pytest.raises(RemoteError):
            await client.call("view", nonsense=1)
        await client.close()
        await asyncio.sleep(0.05)
        assert session.agents == {}
        await server.stop()
        assert list_sessions(sessions_dir) == []
        assert not Path(info.socket).exists()

    async def test_bad_token(self, session, sessions_dir):
        server = SessionServer(session, name="t")
        info = await server.start()
        with pytest.raises(RemoteError, match="Authentication"):
            await SessionClient.connect(info=SessionInfo(**{**info.__dict__, "token": "x"}))
        await server.stop()

    async def test_clients_cannot_claim_to_be_human(self, session, sessions_dir):
        server = SessionServer(session, name="t")
        await server.start()
        client = await SessionClient.connect("t", client="human")
        assert client.status["agents"] == ["agent:human"]
        result = await client.call(
            "propose_step", step={"kind": "filter", "params": {"sql": "id > 1"}}, author="human"
        )
        assert result["status"] == "proposed"  # Still an agent: not applied directly
        await client.close()
        await server.stop()

    async def test_create_sheet(self, session, sessions_dir):
        server = SessionServer(session, name="t")
        await server.start()
        client = await SessionClient.connect("t", client="claude")
        made = await client.call("create_sheet", csv="a,b\n1,x\n")
        assert made["sheet"] == "untitled" and made["columns"] == {"a": "Int64", "b": "String"}
        assert "| 1 | x |" in made["markdown"]
        (entry,) = [e for e in session.workspace.audit.entries if e.action == "create"]
        assert entry.author == "agent:claude"
        await client.close()
        await server.stop()

    async def test_events(self, session, sessions_dir):
        server = SessionServer(session, name="t")
        await server.start()
        client = await SessionClient.connect("t", client="a")
        events = client.subscribe()
        first = asyncio.ensure_future(events.__anext__())
        await asyncio.sleep(0.05)
        session.highlight(column="name")
        event = await asyncio.wait_for(first, 2)
        assert event["type"] == "highlight"
        await client.close()
        await server.stop()

    async def test_stale_sessions_cleaned(self, sessions_dir):
        stale = SessionInfo("old", str(sessions_dir / "old.sock"), "t", 999999, "2020", "/")
        (sessions_dir / "old.json").write_text(json.dumps(stale.__dict__))
        assert list_sessions(sessions_dir) == []
        assert not (sessions_dir / "old.json").exists()


# -----------------------------------------------------------------------------
# MCP surface
# -----------------------------------------------------------------------------


@needs_mcp
class TestMCP:
    @pytest.fixture
    def mcp(self, session):
        return SweetMCP(LocalBackend(session, AGENT))

    async def call(self, mcp, name, **args):
        return (await mcp.call_tool(name, args))[0].text

    async def test_tool_surface_is_slim(self, mcp):
        tools = await mcp.list_tools()
        assert len(tools) <= 25
        size = len(json.dumps([t.model_dump() for t in tools]))
        # (The 70 of the sweet-labs plugin's larger tool set: `sweet mcp --labs`)
        legacy_size = 36_116
        assert size < legacy_size / 2  # Far less context per session

    async def test_tools(self, mcp, session, tmp_path):
        assert "propose" in await self.call(mcp, "status")
        view = await self.call(mcp, "view", limit=2)
        assert view.startswith("people: rows 0–2 of 3")
        assert "Ann" in await self.call(mcp, "query", sql="SELECT name FROM people WHERE id = 1")
        assert "amount: Float64" in await self.call(mcp, "profile")
        proposal = await self.call(
            mcp, "propose_step", step={"kind": "filter", "params": {"sql": "amount > 0"}}
        )
        assert proposal.startswith("Proposed") and "Effect: removes 1 of 3 rows" in proposal
        assert "waiting for the person" in await self.call(mcp, "steps")
        assert "cell" in await self.call(mcp, "highlight", row=1, column="amount", note="negative")
        assert "cleared" in await self.call(mcp, "highlight", clear=True)
        assert "steps" in await self.call(
            mcp, "export", path=str(tmp_path / "p.sweet.yaml"), what="pipeline"
        )
        assert "masks" in await self.call(mcp, "set_policy", mask="ssn")
        # (A tool argument named like the backend's own `method`)
        assert '"method":"hash"' in await self.call(mcp, "set_policy", mask="name", method="hash")
        assert "•••" in await self.call(mcp, "view")
        assert "Nothing is selected" in await self.call(mcp, "get_selection")
        assert '"ui":false' in await self.call(mcp, "screen")

    async def test_create_sheet(self, mcp, session):
        session.set_policy(mode="read-only")  # (Making a sheet changes no data)
        text = await self.call(
            mcp, "create_sheet", rows=[["East", 120], ["West", 95]], columns=["region", "revenue"]
        )
        assert text.splitlines() == [
            "Made the sheet 'untitled': 2 rows × 2 columns (region String, revenue Int64). "
            "'untitled' is now the current sheet: calls without sheet use it.",
            "| # | region | revenue |",
            "|---|---|---|",
            "| 0 | East | 120 |",
            "| 1 | West | 95 |",
        ]
        (result,) = await mcp.call_tool("create_sheet", {"columns": ["day: Date"], "name": "plan"})
        assert result.text == (
            "Made the sheet 'plan': 0 rows × 1 column (day Date). "
            "'plan' is now the current sheet: calls without sheet use it."
        )
        with pytest.raises(RuntimeError, match="'a' mixes numbers and text"):
            await self.call(mcp, "create_sheet", rows=[{"a": 1}, {"a": "x"}])
        assert session.workspace.sheet_names == ["people", "untitled", "plan"]

    async def test_stacked_proposals_and_wait(self, mcp, session):
        session.ui = SimpleNamespace()
        await self.call(mcp, "propose_step", step={"kind": "filter", "params": {"sql": "id > 1"}})
        second = await self.call(
            mcp, "propose_step", step={"kind": "filter", "params": {"sql": "amount > 0"}}
        )
        assert "on top of 1 pending proposal)" in second and "call wait" in second
        first, later = session.workspace.proposals
        session.decide(first.id, True)
        text = await self.call(mcp, "wait", timeout=0.1)
        assert text.splitlines() == [
            f"Accepted [{first.id}] filter id > 1",
            f"Still pending: [{later.id}] filter amount > 0",
            "Still waiting after 0.1s; call wait again to keep waiting",
        ]

    async def test_steps_as_lines(self, mcp, session):
        """A step can be its line, read with the columns the proposals before it leave."""
        session.ui = SimpleNamespace()
        text = await self.call(mcp, "propose_step", step="rename Amount -> amt")
        assert text.startswith("Proposed: rename amount -> amt (id ")  # (Ignoring case)
        text = await self.call(mcp, "propose_step", step="filter amt > 0")
        assert text.startswith("Proposed: filter amt > 0 (id ") and "on top of 1" in text
        with pytest.raises(RuntimeError, match="One step at a time"):
            await self.call(mcp, "propose_step", step="filter amt > 0 | sort amt")
        with pytest.raises(RuntimeError, match="Unknown step 'srot'. Did you mean sort?"):
            await self.call(mcp, "propose_step", step="srot amt")
        assert [p.step.label for p in session.workspace.proposals] == [
            "rename amount -> amt", "filter amt > 0",
        ]  # fmt: skip

    async def test_errors_are_tool_errors(self, mcp):
        with pytest.raises(RuntimeError, match="propose"):
            await self.call(mcp, "undo")

    async def test_labs_needs_the_plugin(self, session, monkeypatch):
        """The larger tool set is the sweet-labs plugin's (its tests try it)."""
        monkeypatch.setitem(sys.modules, "sweet_labs", None)  # (Not installed)
        with pytest.raises(RuntimeError, match="isn't installed: pip install sweet-labs"):
            SweetMCP(LocalBackend(session, AGENT), labs=True)
        assert SweetMCP(LocalBackend(session, AGENT)).labs is False


@needs_mcp
class TestHeadless:
    """A session with no viewer: its policy, and what it tells the agent."""

    @pytest.fixture(autouse=True)
    def _elsewhere(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)  # (Where there's no policy file, unless a test writes one)
        monkeypatch.delenv("SWEET_MASK_PII", raising=False)

    @staticmethod
    def write_policy(tmp_path, text):
        (tmp_path / ".sweet").mkdir(exist_ok=True)
        (tmp_path / ".sweet" / "policy.yaml").write_text(text)

    async def call(self, mcp, name, **args):
        return (await mcp.call_tool(name, args))[0].text

    def test_starts_in_auto(self):
        policy = headless_policy()
        assert policy.mode == "auto" and not policy.active

    def test_reads_the_policy_file_and_mode_overrides_it(self, tmp_path):
        self.write_policy(tmp_path, "masks:\n  ssn: hash\n")
        policy = headless_policy()
        assert policy.mode == "auto" and policy.masks["ssn"].method == "hash"
        self.write_policy(tmp_path, "mode: read-only\nmask_pii: true\n")
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        policy = headless_policy(start=sub)  # (From a parent directory, as the viewer reads it)
        assert policy.mode == "read-only" and policy.mask_pii
        assert headless_policy("propose").mode == "propose"  # --mode wins over the file
        assert Policy.discover().mode == "read-only"  # (The viewer's reading is unchanged)
        (tmp_path / ".sweet" / "policy.yaml").write_text("mask_pii: true\n")
        assert Policy.discover().mode == "propose"  # (Nor is the viewer's default)

    def test_mask_pii_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("SWEET_MASK_PII", "1")
        assert headless_policy().mask_pii

    @pytest.mark.parametrize("text", ["masks: [oops\n", "mode: yolo\n", "- a list\n"])
    def test_a_broken_policy_file_stops_the_server(self, tmp_path, text):
        """Rather than starting without the masks it asks for."""
        self.write_policy(tmp_path, text)
        with pytest.raises(SystemExit, match=r"sweet mcp: .*policy\.yaml"):
            headless_policy()

    @pytest.mark.parametrize("text", ["masks: [oops\n", "masks:\n  email: scramble\n", "- a\n"])
    def test_a_broken_policy_file_stops_the_viewer(self, tmp_path, monkeypatch, text):
        """It used to open with the default policy, showing the columns the file masks."""
        from click.testing import CliRunner

        from sweet import cli
        from sweet.ui.viewer.app import BadPolicy, ViewerApp, read_policy

        self.write_policy(tmp_path, text)
        with pytest.raises(BadPolicy, match=r"^Can't read .*policy\.yaml: .+ fix the file"):
            read_policy()
        with pytest.raises(BadPolicy):
            ViewerApp([], session=None)
        monkeypatch.setattr("sweet.ui.viewer.app._has_terminal", lambda: True)
        (tmp_path / "people.csv").write_text("id,email\n1,a@x.com\n")
        result = CliRunner().invoke(cli.main, ["people.csv"])
        assert result.exit_code == 2 and result.output.startswith("Error: Can't read ")
        (tmp_path / ".sweet" / "policy.yaml").write_text("masks:\n  email: hash\n")
        assert read_policy().masks["email"].method == "hash"

    async def test_a_policy_file_keeps_the_audit_log_beside_it(self, tmp_path, people):
        """It used to be kept in memory only, and gone when the session ended."""
        from sweet.core.journal import Journal

        mcp = SweetMCP(LocalBackend(Session(policy=headless_policy()), AGENT))
        await self.call(mcp, "open", target=str(people))
        assert not (tmp_path / ".sweet").exists()  # (No policy file: nothing's written)
        self.write_policy(tmp_path, "masks:\n  email: hash\n")
        policy = headless_policy()
        assert policy.path == tmp_path / ".sweet" / "policy.yaml" and policy == Policy(
            mode="auto", masks=policy.masks, salt=policy.salt
        )  # (Where it was read from isn't part of it)
        for _ in range(2):  # (Two sessions share the file)
            session = Session(policy=policy)
            mcp = SweetMCP(LocalBackend(session, AGENT))
            await self.call(mcp, "open", target=str(people))
            await self.call(mcp, "propose_step", step="filter amount > 0")
        audit = tmp_path / ".sweet" / "audit.jsonl"
        assert session.workspace.audit.kept == audit
        chains = Journal.chains(audit)
        assert len(chains) == 2 and all(j.verify() is None for j in chains.values())
        actions = [(e.action, e.author) for e in chains[session.workspace.audit.chain].entries]
        assert ("open", AGENT) in actions and ("step", AGENT) in actions

    async def test_agent_changes_data_and_undoes_it(self, people):
        mcp = SweetMCP(LocalBackend(Session(policy=headless_policy()), AGENT))
        opened = json.loads(await self.call(mcp, "open", target=str(people)))
        assert opened["note"] == "'people' is now the current sheet: calls without sheet use it."
        assert '"mode":"auto"' in await self.call(mcp, "status")
        applied = await self.call(
            mcp, "propose_step", step={"kind": "filter", "params": {"sql": "amount > 0"}}
        )
        assert applied.startswith("Applied: filter amount > 0 (step ")
        assert "\nEffect: removes 1 of 3 rows\n" in applied
        assert "of 2" in await self.call(mcp, "view")
        await self.call(mcp, "undo")
        assert "of 3" in await self.call(mcp, "view")
        await self.call(mcp, "redo")
        (step,) = mcp.backend.session.workspace.steps("people")
        await self.call(mcp, "steps", action="toggle", step_id=step.id)
        assert "(disabled)" in await self.call(mcp, "steps")

    async def test_read_only_still_reads(self, people):
        mcp = SweetMCP(LocalBackend(Session(policy=headless_policy("read-only")), AGENT))
        await self.call(mcp, "open", target=str(people))
        assert "of 3" in await self.call(mcp, "view")
        with pytest.raises(RuntimeError, match="read-only"):
            await self.call(mcp, "propose_step", step={"kind": "dedupe", "params": {}})

    async def test_agent_makes_a_sheet_and_changes_it(self):
        mcp = SweetMCP(LocalBackend(Session(policy=headless_policy()), AGENT))
        text = await self.call(mcp, "create_sheet", csv="region,revenue\nEast,120\nWest,95")
        assert text.startswith("Made the sheet 'untitled': 2 rows × 2 columns")
        applied = await self.call(
            mcp, "propose_step", step={"kind": "filter", "params": {"sql": "revenue > 100"}}
        )
        assert applied.startswith("Applied: filter revenue > 100 (step ")
        assert "Effect: removes 1 of 2 rows" in applied
        assert "of 1" in await self.call(mcp, "view")

    async def test_proposals_say_nobody_can_accept_them(self, session):
        mcp = SweetMCP(LocalBackend(session, AGENT))  # (Propose mode, as with --mode propose)
        step = {"kind": "filter", "params": {"sql": "amount > 0"}}
        text = await self.call(mcp, "propose_step", step=step)
        assert text.startswith("Proposed") and "Nobody can accept it here" in text
        assert "launch_session" in text and "--mode auto" in text
        session.ui = SimpleNamespace()  # (With a viewer, the person decides)
        assert "Nobody" not in await self.call(mcp, "propose_step", step=step)

    def test_a_database_opens_on_its_first_table(self, tmp_path):
        import duckdb

        path = tmp_path / "shop.duckdb"
        with duckdb.connect(str(path)) as con:
            con.execute("CREATE TABLE customers AS SELECT range AS id FROM range(5)")
            con.execute("CREATE TABLE orders AS SELECT range AS id FROM range(10)")
        session = Session(policy=headless_policy())
        opened = session.open(str(path), author=AGENT)
        assert opened["note"] == (
            "'customers', the first of the 2 sheets opened, is now the current sheet: "
            "calls without sheet use it."
        )
        assert session.view(author=AGENT)["sheet"] == "customers"
        session.ui = SimpleNamespace()
        note = session.open(str(path), table="orders", name="o", author=AGENT)["note"]
        assert note.endswith("It's the tab the person is on, so it changes if they switch tabs.")

    async def test_a_folder_whose_columns_differ_opens_by_name(self, tmp_path):
        """open had no union_by_name, so an agent couldn't open them (and was told of
        --union-by-name, which it can't pass)."""
        logs = tmp_path / "logs"
        logs.mkdir()
        pl.DataFrame({"day": [1, 2], "hits": [5, 6]}).write_csv(logs / "jan.csv")
        pl.DataFrame({"day": [3], "hits": [7], "status": ["ok"]}).write_csv(logs / "feb.csv")
        mcp = SweetMCP(LocalBackend(Session(policy=headless_policy()), AGENT))
        with pytest.raises(RuntimeError) as e:
            await self.call(mcp, "open", target=str(logs))
        assert "union_by_name=true reads them by the columns' names" in str(e.value)
        assert "--union-by-name" not in str(e.value)
        opened = json.loads(await self.call(mcp, "open", target=str(logs), union_by_name=True))
        assert opened["sheet"] == "logs" and opened["rows"] == 3

    def test_strict_cast_errors_say_how_to_let_it_through(self, tmp_path):
        path = tmp_path / "money.csv"
        pl.DataFrame({"amount": ["1", "$1,234", "N/A"], "code": ["7", "x", None]}).write_csv(path)
        session = Session(policy=Policy(mode="auto"))
        session.open(str(path))

        def error(params, author=AGENT):
            with pytest.raises(SessionError) as e:
                session.propose_step(Step("cast", params), author=author)
            return str(e.value)

        text = error({"columns": {"amount": "Float64"}})
        assert "'$1,234' in amount doesn't fit Float64 (nor does 1 other)." in text
        assert '"numbers": true' in text and '"strict": false' in text
        # With no number in the value, or numbers already on, only strict is worth trying
        text = error({"columns": {"code": "Int64"}})
        assert text.endswith(
            "'x' in code doesn't fit Int64. "
            'Pass "strict": false to make the values that don\'t fit null.'
        )
        text = error({"columns": {"amount": "Float64"}, "numbers": True})
        assert "'N/A'" in text and '"strict": false' in text and '"numbers"' not in text
        assert "Pass" not in error({"columns": {"amount": "Float64"}}, author="human")
        # A step sent as its line is told which line would let it through
        with pytest.raises(SessionError) as e:
            session.propose_step("cast amount: Float64", author=AGENT)
        assert str(e.value).endswith(
            "Write `cast amount: Float64 numbers in text` to read the number in each value "
            '(as in "$1,234.50"), or `cast amount: Float64 or null` to make the values that '
            "don't fit null."
        )
        with pytest.raises(SessionError, match="Write `cast code: Int64 or null` to make"):
            session.propose_step("cast code: Int64", author=AGENT)

    def test_steps_replaced_and_previewed_as_lines(self, people):
        session = Session(policy=Policy(mode="auto"))
        session.open(str(people))
        applied = session.propose_step("filter amount > 0", author=AGENT)
        assert (applied["status"], applied["label"]) == ("applied", "filter amount > 0")
        session.step_action(
            "replace", applied["step"], step="filter amount > 20", author=AGENT
        )
        assert [s.label for s in session.workspace.steps()] == ["filter amount > 20"]
        assert session.workspace.df["id"].to_list() == [3]
        assert session.preview("drop name", author=AGENT)["columns"]["removed"] == ["name"]
        with pytest.raises(SessionError, match="One step at a time"):
            session.preview("sort id\nsort name", author=AGENT)


@needs_mcp
def test_step_help_covers_every_kind():
    """propose_step's help gives every kind an agent can use: its line's form (with each
    option), or, for cell edits, its params."""
    from sweet.core.steps import STEP_TYPES
    from sweet.core.text_form import FORMS

    for kind in STEP_TYPES.names():
        if kind in FORMS:
            assert FORMS[kind][0] in STEP_HELP, kind
        elif kind != "manual":  # (Changes made outside the step system)
            assert f"{kind} {{" in STEP_HELP, kind
    options = ("numbers in text", "or null", "in order of", "nulls last", "ignoring case",
               "keep last", "keeping", "into name", "with 'sep'", "labels", "closed left",
               "seed", "inner", "as format", "position?", "table?")  # fmt: skip
    for option in options:
        assert option in STEP_HELP, option


@needs_mcp
def test_tool_names_unique():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names))


@needs_mcp
async def test_the_catalog_lists_the_tools():
    """The docs site's MCP reference lists the tools from `catalog`, which runs none: each as
    agents get it, but with a list of types written out, each parameter described, and the
    step forms listed as code."""
    from mcp import Client, MCPError

    from sweet.session.mcp import catalog

    from sweet import __version__

    async with Client(catalog) as client:
        listed = (await client.list_tools()).tools
        with pytest.raises(MCPError, match="Method not found"):
            await client.call_tool("status", {})
        assert (client.server_info.name, client.server_info.version) == ("sweet", __version__)
    assert [t.name for t in listed] == [t.name for t in TOOLS]
    tools = {t.name: t for t in listed}
    step = {"type": "string or object", "description": "The step's line, or {kind, params}"}
    assert tools["propose_step"].input_schema["properties"]["step"] == step
    view = tools["view"].input_schema["properties"]["limit"]
    assert view == {"type": "integer", "description": "How many rows to show", "default": 20}
    for documented, tool in zip(listed, TOOLS, strict=True):
        shown = documented.input_schema["properties"]
        for name, p in tool.input_schema["properties"].items():
            if isinstance(p.get("type"), list):
                p = p | {"type": " or ".join(p["type"])}
            assert shown[name] | p == shown[name], f"{tool.name}.{name}"
            assert shown[name]["description"]
        assert documented.model_dump(exclude={"input_schema", "description"}) == tool.model_dump(
            exclude={"input_schema", "description"}
        )
        if STEP_HELP not in tool.description:
            # As agents get it, but with "such as" for "e.g." and its JSON as code
            text = documented.description.replace("(such as ", "(e.g. ").replace("`", "")
            assert text == tool.description
    alerts = tools["alerts"].description
    assert '`{"sql": "temp_c < 60"}`' in alerts
    agents = next(t for t in TOOLS if t.name == "propose_step").description
    shown = tools["propose_step"].description
    assert shown.startswith(agents.removesuffix(STEP_HELP))
    assert "\n- `filter <condition>`\n" in shown


@needs_mcp
async def test_sweet_mcp_over_stdio(people, sessions_dir, tmp_path):
    """`sweet mcp --headless` speaks MCP over stdio (official client), and with nobody to
    accept proposals, the agent's steps apply."""
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sweet", "mcp", "--headless", "--client", "e2e"],
        env={"SWEET_SESSIONS_DIR": str(sessions_dir), "PATH": "/usr/bin:/bin"},
        cwd=tmp_path,  # (Where there's no .sweet/policy.yaml)
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            tools = {t.name for t in (await client.list_tools()).tools}
            assert {"open", "view", "propose_step", "screen", "set_policy"} <= tools
            opened = await client.call_tool("open", {"target": str(people)})
            assert not opened.is_error
            view = await client.call_tool("view", {"limit": 2})
            assert "people: rows 0–2 of 3" in view.content[0].text
            step = {"kind": "filter", "params": {"sql": "amount > 0"}}
            applied = await client.call_tool("propose_step", {"step": step})
            assert applied.content[0].text.startswith("Applied")
            undone = await client.call_tool("undo", {})
            assert not undone.is_error
            await client.call_tool("set_policy", {"mode": "propose"})  # (Agents can lower it)
            denied = await client.call_tool("undo", {})
            assert denied.is_error and "auto" in denied.content[0].text


@needs_mcp
def test_mcp_mode_flag(monkeypatch):
    """`sweet mcp --mode` reaches the server, and only takes a mode Sweet knows."""
    from click.testing import CliRunner

    import sweet.session.mcp as server
    from sweet.cli import main

    seen = {}

    async def serve(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(server, "serve", serve)
    result = CliRunner().invoke(main, ["mcp", "--headless", "--mode", "read-only"])
    assert result.exit_code == 0, result.output
    assert seen["mode"] == "read-only" and seen["headless"]
    assert CliRunner().invoke(main, ["mcp"]).exit_code == 0 and seen["mode"] is None
    assert CliRunner().invoke(main, ["mcp", "--mode", "yolo"]).exit_code == 2
    monkeypatch.setitem(sys.modules, "sweet_labs", None)  # (Not installed)
    seen.clear()
    result = CliRunner().invoke(main, ["mcp", "--headless", "--labs"])
    assert result.exit_code == 2 and not seen
    assert result.output == (
        "Error: --labs is the larger tool set of the sweet-labs plugin, which isn't installed: "
        "pip install sweet-labs\n"
    )
