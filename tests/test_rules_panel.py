"""The rules in the viewer: the rules panel (V) says which of the sheet's data quality rules
hold, and what a preview does to them; accepting a change that breaks an error rule asks
first; and the HTML view shows the rules as their Pointblank report. (`sweet FILE --rules`,
or Load rules…, sets them.)"""

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core import renderers
from sweet.core.text_form import parse_step
from sweet.ui.html import parts
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.panels import ConfirmScreen, PromptScreen
from sweet.ui.viewer.rules_panel import NO_RULES

from .test_html_view import Page, open_view, opened  # noqa: F401 (A fixture)
from .test_viewer_images import drawn, png  # noqa: F401 (A fixture)

SIZE = (140, 36)
AGENT = "agent:test"

RULES = """rules:
  - name: revenue positive
    column: revenue
    check: "> 0"
  - name: region given
    column: region
    check: not_null
    severity: warning
  - name: region known
    column: region
    check: in(East, West, North, South)
"""


@pytest.fixture
def sales(tmp_path):
    path = tmp_path / "sales.csv"
    pl.DataFrame(
        {"region": ["East", "West", "North", None], "revenue": [1200.5, 980.0, 5.0, 10.0]}
    ).write_csv(path)
    return path


@pytest.fixture
def rules(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(RULES)
    return path


async def settle(pilot):
    await pilot.pause(0.3)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause(0.05)


def panel(app) -> dict[str, str]:
    """The rules panel's parts, as text."""
    shown = app.rules_panel
    return {
        part: str(shown.query_one(f"#rules-{part}").render())
        for part in ("title", "note", "change", "text")
    }


def toasts(app) -> list[str]:
    return [str(n.message) for n in app._notifications]


def topbar(app) -> str:
    return str(app.query_one("#topbar").render())


async def answer(pilot, text: str) -> None:
    assert isinstance(pilot.app.screen, PromptScreen)
    pilot.app.screen.query_one("Input").value = text
    await pilot.press("enter")
    await settle(pilot)


# -----------------------------------------------------------------------------
# The rules panel
# -----------------------------------------------------------------------------


async def test_the_rules_panel_says_which_rules_hold(sales, rules):
    """Started with rules, the viewer opens the panel: a line for each rule, with the rows
    that fail it and some of their values. V hides it, and shows it again."""
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert app.screen_state()["rules_panel_open"]
        shown = panel(app)
        assert shown["title"] == "Rules · 1 of 3 fail"
        assert "from rules.yaml" in shown["note"]
        assert shown["change"] == ""  # (No change previewed)
        assert shown["text"].splitlines() == [
            "✓ revenue positive",
            "  > 0",  # (Its check, which its name doesn't say)
            "⚠ region given  1 row fails (warning)",
            "  not_null",
            "✓ region known",
            "  in(East, West, North, South)",
        ]
        await pilot.press("V")
        await settle(pilot)
        assert not app.screen_state()["rules_panel_open"]
        await pilot.press("V")
        await settle(pilot)
        assert app.screen_state()["rules_panel_open"]


async def test_a_failing_rule_shows_some_of_its_values(tmp_path):
    path = tmp_path / "sales.csv"
    pl.DataFrame({"revenue": [-1.5, 2.0, -3.0, -4.0, -5.0]}).write_csv(path)
    (tmp_path / "rules.yaml").write_text(RULES)
    app = ViewerApp([str(path)], rules=str(tmp_path / "rules.yaml"))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        shown = panel(app)
        assert shown["title"] == "Rules · 3 of 3 fail"
        lines = shown["text"].splitlines()
        assert lines[:2] == [
            "✗ revenue positive  4 rows fail (error)",
            "  > 0 · e.g. -1.5, -3, -4",
        ]
        # (There's no region column: the rule fails for the whole table, and says why)
        assert lines[2:4] == [
            "⚠ region given  fails (warning)",
            "  not_null · Column 'region' does not exist",
        ]


async def test_a_sheet_without_rules_and_load_rules(sales, rules, tmp_path):
    """Without rules, the panel says how to load them; Load rules… asks for a file, says
    why it can't read one, and, with the path cleared, stops checking the sheet."""
    app = ViewerApp([str(sales)])
    app.system_clipboard = False
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        await pilot.press("V")
        await settle(pilot)
        assert panel(app)["title"] == "Rules" and "No rules yet" in panel(app)["text"]
        app.run_command("file.rules")
        await settle(pilot)
        assert app.screen.query_one("Input").value == ""
        await answer(pilot, str(rules))
        assert toasts(app)[-1] == "Checking sales against 3 rules from rules.yaml"
        assert panel(app)["title"] == "Rules · 1 of 3 fail"
        # A file that isn't rules: said, and the rules kept
        bad = tmp_path / "bad.yaml"
        bad.write_text("rules: [\n  - : :\n")
        app.run_command("file.rules")
        await settle(pilot)
        assert app.screen.query_one("Input").value == str(rules)  # (The file it has)
        await answer(pilot, str(bad))
        assert toasts(app)[-1].startswith("Can't read the rules in ")
        assert list(app._notifications)[-1].severity == "error"
        assert len(app.workspace.rules("sales")) == 3
        # The path cleared: no rules
        app.run_command("file.rules")
        await settle(pilot)
        await answer(pilot, "")
        assert toasts(app)[-1] == "sales isn't checked against rules now"
        assert app.workspace.rules("sales") == []
        assert "No rules yet" in panel(app)["text"]


def test_no_rules_says_how_to_load_them():
    assert "Load rules…" in NO_RULES and "--rules" in NO_RULES


async def test_the_panel_follows_the_step_viewed_and_a_lazy_sheet(tmp_path, rules):
    path = tmp_path / "sales.parquet"
    pl.DataFrame({"region": ["East", None], "revenue": [1.0, -2.0]}).write_parquet(path)
    app = ViewerApp([str(path)], rules=str(rules), lazy=True)
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert "on its first 100,000 rows" in panel(app)["note"]
        assert panel(app)["title"] == "Rules · 2 of 3 fail"
        app.workspace.do("filter revenue > 0")
        app._data_changed()
        await settle(pilot)
        assert panel(app)["title"] == "Rules · all 3 hold"
        app.view.set_mode(at_step=0)  # (The source, before the step)
        app._data_changed()
        await settle(pilot)
        assert "as of step 0" in panel(app)["note"]
        assert panel(app)["title"] == "Rules · 2 of 3 fail"


# -----------------------------------------------------------------------------
# A preview, and accepting a change that breaks a rule
# -----------------------------------------------------------------------------


async def test_a_preview_says_what_it_does_to_the_rules_and_accepting_it_asks(sales, rules):
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app._preview_new_step(parse_step("mutate revenue = revenue - 100"))
        await settle(pilot)
        assert "✗ breaks revenue positive" in topbar(app)
        shown = panel(app)
        assert shown["title"] == "Rules · 2 of 3 fail"  # (As the preview leaves the data)
        assert "as the preview leaves the data" in shown["note"]
        assert shown["change"].splitlines() == [
            "The change previewed",
            "✗ breaks revenue positive (error): 2 rows fail",
            "It breaks an error rule, so a asks before it accepts it",
        ]
        # a asks; Escape keeps the preview
        await pilot.press("a")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmScreen)
        message = str(app.screen.query_one("#confirm-message").render())
        assert "breaks rules the data is checked against" in message
        assert "✗ breaks revenue positive (error): 2 rows fail" in message
        await pilot.press("escape")
        await settle(pilot)
        assert app._pending is not None and app.workspace.steps() == []
        # Asked again, it's accepted
        await pilot.press("a")
        await settle(pilot)
        await pilot.press("enter")
        await settle(pilot)
        assert app._pending is None and len(app.workspace.steps()) == 1
        assert panel(app)["change"] == "" and panel(app)["title"] == "Rules · 2 of 3 fail"


async def test_a_change_that_keeps_the_error_rules_is_accepted_without_asking(sales, rules):
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app._preview_new_step(parse_step("filter region IS NOT NULL"))
        await settle(pilot)
        assert "✓ fixes region given" in topbar(app)
        assert panel(app)["change"].splitlines()[1:] == [
            "✓ fixes region given (warning): 1 → 0 rows"
        ]
        await pilot.press("a")
        await settle(pilot)
        assert not isinstance(app.screen, ConfirmScreen)
        assert len(app.workspace.steps()) == 1
        # (A change that does nothing to them says so)
        app._preview_new_step(parse_step("sort revenue"))
        await settle(pilot)
        assert panel(app)["change"].splitlines() == ["The change previewed", "changes none of them"]


async def test_an_agents_proposal_says_what_it_does_and_accepting_it_asks(sales, rules):
    """A proposal that breaks a rule says so in its toast and in the steps panel; accepting
    it, previewed or not, asks first."""
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.workspace.propose(parse_step("mutate revenue = revenue - 100"), author=AGENT)
        await settle(pilot)
        assert "✗ breaks revenue positive" in toasts(app)[-1]
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        proposal = str(options.get_option_at_index(options.option_count - 1).prompt)
        assert "✗ breaks revenue positive" in proposal
        # Not previewed: a asks
        await pilot.press("escape")
        app.grid.focus()
        await pilot.press("a")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmScreen)
        message = str(app.screen.query_one("#confirm-message").render())
        assert f"({AGENT}) breaks rules the data is checked against" in message
        await pilot.press("escape")
        await settle(pilot)
        assert len(app.workspace.proposals) == 1
        # Previewed: the topbar and the panel say what it does, and a asks
        app._preview_proposal(app.workspace.proposals[0].id)
        await settle(pilot)
        assert "✗ breaks revenue positive" in topbar(app)
        assert "✗ breaks revenue positive (error): 2 rows fail" in panel(app)["change"]
        await pilot.press("a")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("enter")
        await settle(pilot)
        assert app.workspace.proposals == [] and len(app.workspace.steps()) == 1


async def test_new_rules_say_again_what_a_preview_does(sales, rules, tmp_path):
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app._preview_new_step(parse_step("mutate revenue = revenue - 100"))
        await settle(pilot)
        assert "breaks" not in topbar(app)
        app.workspace.set_rules(str(rules), author=AGENT)  # (Its event: the viewer hears)
        await settle(pilot)
        assert "✗ breaks revenue positive" in topbar(app)


# -----------------------------------------------------------------------------
# sweet FILE --rules
# -----------------------------------------------------------------------------


def test_the_rules_flag_checks_its_file_first(monkeypatch, sales, rules, tmp_path):
    launched = []
    monkeypatch.setattr("sweet.ui.viewer.run_viewer", lambda t, **kw: launched.append(kw))
    result = CliRunner().invoke(cli.main, [str(sales), "--rules", str(rules)])
    assert result.exit_code == 0 and launched[0]["rules"] == str(rules)
    bad = tmp_path / "bad.yaml"
    bad.write_text("rules: [\n  - : :\n")
    empty = tmp_path / "empty.yaml"
    empty.write_text("rules: []\n")
    for path in (bad, empty, tmp_path / "nowhere.yaml"):
        result = CliRunner().invoke(cli.main, [str(sales), "-r", str(path)])
        assert result.exit_code == 2 and "Invalid value for '--rules'" in result.output
    assert len(launched) == 1


async def test_rules_that_cant_be_read_on_starting_are_said(sales, tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("rules: [\n  - : :\n")
    app = ViewerApp([str(sales)], rules=str(path))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert toasts(app)[-1].startswith("Can't read the rules in ")
        assert not app.screen_state()["rules_panel_open"]


# -----------------------------------------------------------------------------
# The rules as their report
# -----------------------------------------------------------------------------


async def test_the_rules_panel_shows_the_report_as_an_image(sales, rules, drawn):  # noqa: F811
    app = ViewerApp([str(sales)], rules=str(rules), images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        shown = app.rules_panel
        image = shown.query_one("#rules-image")
        assert shown.shows_image and image.display and image.png == png()
        assert not shown.query_one("#rules-text").display
        assert panel(app)["title"] == "Rules · 1 of 3 fail"  # (Over the report)
        assert "revenue positive" in drawn[-1].as_raw_html()  # (The rules' report)
        app.run_command("rules.image")
        await settle(pilot)
        assert not shown.shows_image and not image.display
        assert "region given" in panel(app)["text"]
        assert toasts(app)[-1] == "The rules panel shows the rules in text"
        app.run_command("rules.image")
        await settle(pilot)
        assert shown.shows_image and image.display


async def test_without_images_or_chrome_the_rules_are_in_text(sales, rules, monkeypatch):
    app = ViewerApp([str(sales)], rules=str(rules))
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        app.run_command("rules.image")
        await settle(pilot)
        assert "doesn't show images" in toasts(app)[-1]

    def render(table, form, **options):
        raise renderers.RenderError(renderers.NO_CHROME)

    monkeypatch.setattr(renderers, "render", render)
    app = ViewerApp([str(sales)], rules=str(rules), images="halfcell")
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        assert not app.rules_panel.shows_image and "region given" in panel(app)["text"]
        assert "The rules are in text: " + renderers.NO_CHROME in toasts(app)


# -----------------------------------------------------------------------------
# The HTML view
# -----------------------------------------------------------------------------


async def test_the_page_shows_the_rules(sales, rules, opened):  # noqa: F811
    """The rules part is the rules' Pointblank report, as the rules panel shows them, with
    what a preview does to them; a proposal in the steps part says what it does too."""
    app = ViewerApp([str(sales)])
    async with app.run_test(size=SIZE) as pilot:
        await settle(pilot)
        view = await open_view(pilot)
        page = await Page.open(view)
        await page.until(lambda p: "grid" in p.parts)
        assert page.parts["rules"] == ""  # (No rules)
        app.workspace.set_rules(str(rules))
        await settle(pilot)
        await page.until(lambda p: "<h2>Rules · 1 of 3 fail</h2>" in p.parts["rules"])
        part = page.parts["rules"]
        assert '<div class="gt-card">' in part and "revenue positive" in part
        assert "From rules.yaml" in part and "The change previewed" not in part
        app._preview_new_step(parse_step("mutate revenue = revenue - 100"))
        await settle(pilot)
        await page.until(lambda p: "The change previewed" in p.parts["rules"])
        part = page.parts["rules"]
        assert "<h2>Rules · 2 of 3 fail</h2>" in part
        assert '<li class="rule bad">✗ breaks revenue positive (error): 2 rows fail</li>' in part
        assert "As the change previewed leaves the data" in part
        app.action_escape()
        app.workspace.propose(parse_step("filter region IS NOT NULL"), author=AGENT)
        await settle(pilot)
        await page.until(lambda p: "Proposed" in p.parts["steps"])
        assert (
            '<ul class="rules"><li class="rule good">✓ fixes region given (warning): 1 → 0 rows'
            in page.parts["steps"]
        )
        app.workspace.set_rules(None)
        await settle(pilot)
        await page.until(lambda p: p.parts["rules"] == "")
        assert '<ul class="rules">' not in page.parts["steps"]
        page.close()


def test_the_rules_part():
    html = parts.rules("Rules · <1>", "<table></table>", note="From a & b")
    assert "<h2>Rules · &lt;1&gt;</h2>" in html and '<div class="gt-card"><table>' in html
    assert '<p class="hint">From a &amp; b</p>' in html and "effect" not in html
    html = parts.rules("Rules", "<table></table>", changes=[])
    assert '<p class="effect">The change previewed</p>' in html
    assert '<p class="hint">changes none of them</p>' in html
    html = parts.rules("Rules", changes=[("✗ <b>", "bad")], error="It can't <be>")
    assert '<li class="rule bad">✗ &lt;b&gt;</li>' in html and "It can&#x27;t &lt;be&gt;" in html
