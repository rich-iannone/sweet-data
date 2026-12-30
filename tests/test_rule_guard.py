"""Rules that gate changes: what a step does to a sheet's data quality rules
(`Workspace.set_rules`, `guard`, `rule_changes`), the rules' Pointblank report
(`sweet.core.rule_report`), and an agent's step that breaks one waiting for the person
(`Session.propose_step`)."""

import datetime as dt
from types import SimpleNamespace

import polars as pl
import pytest

from sweet.core.policy import Policy
from sweet.core.rule_report import validation
from sweet.core.rules import check, compare, parse_rules
from sweet.core.session import Session, SessionError
from sweet.core.steps import Step
from sweet.core.workspace import Workspace

from .extras import needs_mcp

try:
    from sweet.session.mcp import _format_proposal
except ModuleNotFoundError:  # (Without the mcp extra: the tests that need it skip)
    pass

AGENT = "agent:test"
NAN = float("nan")

RULES = [
    {"name": "revenue positive", "column": "revenue", "check": "> 0"},
    {"name": "region known", "column": "region", "check": "in(N, S, E, W)"},
    {"name": "region given", "column": "region", "check": "not_null", "severity": "warning"},
]


@pytest.fixture
def ws():
    ws = Workspace()
    ws.load_df(
        pl.DataFrame({"region": ["N", "S", "E", None], "revenue": [10, 20, -5, 7]}), name="sales"
    )
    ws.set_rules(RULES)
    return ws


def texts(changes) -> list[str]:
    return [c.text() for c in changes or []]


# -----------------------------------------------------------------------------
# The report agrees with the rules
# -----------------------------------------------------------------------------

AGREE = pl.DataFrame(
    {
        "i": [1, -2, None, 4, 4],
        "f": [1.5, NAN, None, -3.0, 100.0],
        "g": [1.0, 2.0, None, 3.0, 3.0],
        "s": ["ab", "abc", None, "Xyz", "ab"],
        "d": pl.Series([1, 2, None, 3, 2]).cast(pl.Int32),
        "b": [True, False, None, True, True],
        "on": [dt.date(2025, 12, 31), dt.date(2026, 1, 1), None, dt.date(2026, 6, 1), None],
    }
)


@pytest.mark.parametrize(
    "column, condition",
    [
        ("i", "> 0"),
        ("i", "between(-5, 5)"),
        ("f", "> 0"),  # (NaN: Polars orders it after every number)
        ("f", "< 50"),
        ("f", "== 1.5"),
        ("f", "!= 1.5"),
        ("g", "<= 2"),
        ("g", "between(1.5, 3)"),
        ("f", "between(0, 50)"),
        ("s", "> b"),  # (Text compares as text)
        ("i", "unique"),
        ("s", "unique"),
        ("s", "in(ab, abc)"),
        ("s", "in(ab, abc, Xyz)"),
        ("d", "in(1, 2)"),  # (A number compares with the set as text)
        ("b", "in(true)"),
        ("s", 'regex("^a")'),
        ("s", 'regex("^[a-z]{2}$")'),
        ("s", "min_length(3)"),
        ("s", "max_length(2)"),
        ("i", "not_null"),
        ("i", "type(int)"),
        ("i", "type(string)"),
        ("i", "max_null_pct(20)"),
        ("i", "max_null_pct(19.9)"),
        (None, "i + g > 2"),
        ("on", ">= '2026-01-01'"),  # (A date in quotes is a date)
        ("on", "between('2026-01-01', '2026-03-31')"),
        (None, "on >= '2026-01-01'"),
        ("gone", "not_null"),  # (A column that isn't there)
        ("i", "regex(x)"),  # (A rule that can't be checked: i isn't text)
        (None, "__import__('os')"),
    ],
)
@pytest.mark.parametrize("severity", ["error", "warning"])
def test_the_report_counts_as_the_rules_do(column, condition, severity):
    """Each rule's Pointblank step fails where the rule does, on the same rows, and reaches
    the threshold of the rule's severity."""
    rule = {"name": "r", "column": column, "check": condition, "severity": severity}
    rules = parse_rules([rule])
    (violation,) = checked = check(AGREE, rules)
    (info,) = validation(AGREE, rules, violations=checked).validation_info
    reached = info.error if violation is None or violation.severity == "error" else info.warning
    assert bool(reached) == (violation is not None)
    assert not (info.error and info.warning)  # (Only the severity's own threshold)
    if violation is not None and violation.failing_rows:
        assert info.n_failed == violation.failing_rows
    elif violation is not None:  # (It fails for the table as a whole: one test unit)
        assert info.n_failed >= 1
    elif "max_null_pct" not in condition:  # (Its threshold counts the nulls it allows)
        assert info.n_failed == 0


def test_an_info_rule_reaches_no_threshold():
    rules = parse_rules([{"name": "r", "column": "i", "check": "> 0", "severity": "info"}])
    (info,) = validation(AGREE, rules).validation_info
    assert info.n_failed == 1 and not (info.warning or info.error or info.critical)


def test_the_report_is_a_table_with_no_links_and_says_names_as_written(ws):
    ws.set_rules([{"name": "<b>big</b> *x*", "column": "revenue", "check": "> 0"}])
    html = ws.rule_report(title="Rules · a test").as_raw_html()
    assert "&lt;b&gt;big" in html and "*x*" in html and "<b>big</b>" not in html
    assert "Rules · a test" in html and "sales" in html
    assert 'src="http' not in html  # (Its icons are inline: the HTML view loads none)


# -----------------------------------------------------------------------------
# What a change does to the rules
# -----------------------------------------------------------------------------


def test_compare_says_how_each_rule_changes():
    rules = parse_rules(
        [
            {"name": "a", "column": "x", "check": "> 0"},
            {"name": "b", "column": "x", "check": "< 10"},
            {"name": "c", "column": "x", "check": "!= 5"},
            {"name": "d", "column": "x", "check": "not_null", "severity": "warning"},
            {"name": "e", "column": "y", "check": "not_null"},
        ]
    )
    before = check(pl.DataFrame({"x": [1, 5, 20, 30], "y": [1, None, 3, 4]}), rules)
    after = check(pl.DataFrame({"x": [-1, 5, 2, None]}), rules)
    changes = {c.rule.name: c for c in compare(rules, before, after)}
    assert {n: c.change for n, c in changes.items()} == {
        "a": "breaks",
        "b": "fixes",
        "d": "breaks",
        "e": "worse",  # (Its column is gone: worse than any number of rows)
    }  # (c fails on the one row both before and after: unchanged)
    assert changes["a"].text() == "✗ breaks a (error): 1 row fails"
    assert changes["b"].text() == "✓ fixes b (error): 2 → 0 rows"
    assert changes["a"].blocks and changes["d"].harms and not changes["d"].blocks
    assert not changes["b"].harms
    assert changes["e"].text().startswith("✗ worse e (error): ")
    assert changes["a"].to_dict() == {
        "rule": "a",
        "change": "breaks",
        "severity": "error",
        "failing_rows": [0, 1],
        "message": changes["a"].message,
    }


def test_rows_failing_more_or_fewer_is_worse_or_better():
    rules = parse_rules([{"name": "a", "column": "x", "check": "> 0"}])
    one = check(pl.DataFrame({"x": [-1, 1]}), rules)
    two = check(pl.DataFrame({"x": [-1, -2]}), rules)
    (worse,), (better,) = compare(rules, one, two), compare(rules, two, one)
    assert worse.text() == "✗ worse a (error): 1 → 2 rows" and worse.blocks
    assert better.text() == "↑ better a (error): 2 → 1 rows" and not better.harms
    assert compare(rules, one, one) == []


# -----------------------------------------------------------------------------
# Workspace
# -----------------------------------------------------------------------------


def test_rules_are_set_from_a_file_and_say_why_they_cant_be(ws, tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("rules:\n  - name: positive\n    column: revenue\n    check: '> 0'\n")
    ws.set_rules(path)
    assert [r.name for r in ws.rules()] == ["positive"] and ws.rules_source() == str(path)
    with pytest.raises(ValueError, match="Can't read the rules in .*nowhere.yaml"):
        ws.set_rules(tmp_path / "nowhere.yaml")
    path.write_text("rules: [\n  - : :\n")
    with pytest.raises(ValueError, match="Can't read the rules in .*rules.yaml: YAML parse"):
        ws.set_rules(path)
    assert [r.name for r in ws.rules()] == ["positive"]  # (Kept, when new ones can't be read)
    ws.set_rules(None)
    assert ws.rules() == [] and ws.rules_source() is None and ws.check_rules() == []
    events = [e for e in ws.audit.entries if e.action == "rules"]
    assert events[-1].payload == {"rules": [], "source": None}


def test_check_rules_on_the_data_or_a_frame(ws):
    violations = ws.check_rules()
    assert [v.rule_name if v else None for v in violations] == [
        "revenue positive",
        None,
        "region given",
    ]
    after = ws.check_rules(frame=pl.DataFrame({"region": ["N"], "revenue": [1]}))
    assert after == [None, None, None]


def test_a_proposal_says_what_it_does_to_the_rules(ws):
    first = ws.propose(Step("filter", {"sql": "revenue > 0"}), author=AGENT)
    assert texts(first.guard) == ["✓ fixes revenue positive (error): 1 → 0 rows"]
    # (On top of the first, which leaves no row that fails it)
    second = ws.propose(Step("mutate", {"column": "revenue", "sql": "revenue - 15"}), author=AGENT)
    assert texts(second.guard) == ["✗ breaks revenue positive (error): 2 rows fail"]
    third = ws.propose(Step("drop", {"columns": ["region"]}), author=AGENT)
    # (A rule on a column that's gone fails for the whole table: worse than any rows)
    assert [(c.rule.name, c.change) for c in third.guard] == [
        ("region known", "breaks"),
        ("region given", "worse"),
    ]
    # Rejecting the first: the ones after it apply without it
    ws.reject(first.id)
    assert texts(second.guard) == ["✗ worse revenue positive (error): 1 → 3 rows"]
    # A table step changes no rule
    table = ws.propose({"kind": "title", "params": {"title": "Sales"}}, author=AGENT)
    assert table.guard is None
    # New rules: each proposal says again
    ws.set_rules([{"name": "few", "check": "revenue < 100"}])
    assert texts(second.guard) == [] and texts(third.guard) == []


def test_a_step_applied_rechecks_the_proposals(ws):
    proposal = ws.propose(Step("filter", {"sql": "region IS NOT NULL"}), author=AGENT)
    assert texts(proposal.guard) == ["✓ fixes region given (warning): 1 → 0 rows"]
    ws.do("filter revenue > 8")  # (Drops the row with no region)
    assert texts(proposal.guard) == []


def test_guard_and_rule_changes(ws):
    step = Step("mutate", {"column": "revenue", "sql": "revenue * -1"})
    assert texts(ws.guard(step)) == ["✗ worse revenue positive (error): 1 → 3 rows"]
    after = ws.preview_step(Step("filter", {"sql": "revenue > 0"})).after
    assert texts(ws.rule_changes(after)) == ["✓ fixes revenue positive (error): 1 → 0 rows"]
    assert ws.guard({"kind": "title", "params": {"title": "T"}}) == []
    ws.set_rules(None)
    assert ws.guard(step) == [] and ws.rule_changes(after) == []


def test_a_branch_is_checked_against_its_sheets_rules(ws):
    ws.branch("copy")
    assert [r.name for r in ws.rules("copy")] == [r["name"] for r in RULES]


def test_a_lazy_sheets_rules_check_its_first_rows(tmp_path, monkeypatch):
    path = tmp_path / "big.parquet"
    pl.DataFrame({"n": [1, 2, 3, -4, -5]}).write_parquet(path)
    ws = Workspace()
    ws.read(str(path), lazy=True)
    ws.set_rules([{"name": "positive", "column": "n", "check": "> 0"}])
    assert ws._sheet(None).is_lazy and ws.check_rules()[0].failing_rows == 2
    monkeypatch.setattr(ws, "RULE_ROWS", 3)
    assert ws.check_rules() == [None]


def test_the_report_needs_rules(ws):
    assert "revenue positive" in ws.rule_report().as_raw_html()
    ws.set_rules(None)
    with pytest.raises(ValueError, match="has no rules"):
        ws.rule_report()


# -----------------------------------------------------------------------------
# Session: an agent's step that breaks a rule waits for the person
# -----------------------------------------------------------------------------


@pytest.fixture
def session():
    s = Session(policy=Policy(mode="auto"))
    s.workspace.load_df(
        pl.DataFrame(
            {
                "region": ["East", "West", None],
                "revenue": [10, 5, 3],
                "ssn": ["123-45-6789", "987-65-4321", "111-22-3333"],
            }
        ),
        name="d",
    )
    s.workspace.set_rules(
        [
            {"name": "revenue positive", "column": "revenue", "check": "> 0"},
            {
                "name": "region given",
                "column": "region",
                "check": "not_null",
                "severity": "warning",
            },
        ]
    )
    return s


def test_with_no_viewer_an_agents_breaking_step_isnt_added(session):
    with pytest.raises(SessionError) as e:
        session.propose_step("mutate revenue = revenue - 6", author=AGENT)
    assert "Not applied: it breaks rules" in str(e.value)
    assert "✗ breaks revenue positive (error): 2 rows fail" in str(e.value)
    assert "launch_session" in str(e.value)
    assert session.workspace.steps() == [] and session.workspace.proposals == []


@needs_mcp
def test_a_step_that_keeps_the_error_rules_applies_and_says_what_it_does(session):
    result = session.propose_step("filter region IS NOT NULL", author=AGENT)
    assert result["status"] == "applied"
    assert result["rules"] == ["✓ fixes region given (warning): 1 → 0 rows"]
    text = _format_proposal(result)
    assert "Rules: ✓ fixes region given (warning): 1 → 0 rows" in text
    # (A warning rule broken doesn't hold a step)
    result = session.propose_step("mutate region = NULL", author=AGENT)
    assert result["status"] == "applied" and result["rules"][0].startswith("✗ breaks region")


@needs_mcp
def test_with_a_viewer_an_agents_breaking_step_waits_for_the_person(session):
    session.ui = SimpleNamespace()  # (Someone is there to decide)
    result = session.propose_step("mutate revenue = revenue - 6", author=AGENT)
    assert result["status"] == "proposed" and "waits for the person" in result["held"]
    assert result["rules"] == ["✗ breaks revenue positive (error): 2 rows fail"]
    text = _format_proposal(result)
    assert "It breaks rules the data is checked against, so it waits for the person" in text
    assert "Rules: ✗ breaks revenue positive (error): 2 rows fail" in text
    assert session.workspace.steps() == []
    (proposal,) = session.workspace.proposals
    assert texts(proposal.guard) == result["rules"]
    # The person's own steps apply: they can see what they do
    result = session.propose_step("mutate revenue = revenue - 100", author="human")
    assert result["status"] == "applied" and result["rules"][0].startswith("✗ breaks")


@needs_mcp
def test_in_propose_mode_a_proposal_says_what_it_does(session):
    session.ui = SimpleNamespace()
    session.policy.set_mode("propose")
    result = session.propose_step("mutate revenue = revenue - 6", author=AGENT)
    assert result["status"] == "proposed" and "held" not in result
    assert result["rules"] == ["✗ breaks revenue positive (error): 2 rows fail"]
    assert "the person will accept or reject it" in _format_proposal(result)


def test_what_an_agent_hears_of_the_rules_hides_masked_values(session):
    session.policy.add_mask("ssn")
    session.workspace.set_rules(
        [{"name": "ssn digits", "column": "ssn", "check": "type(Int64)"}]
    )
    result = session.propose_step("mutate ssn = '123-45-6789'", author=AGENT)
    said = " ".join(result.get("rules", []))
    assert "123-45-6789" not in said and "987-65-4321" not in said
    assert "rules" not in result or all("ssn digits" in line for line in result["rules"])

