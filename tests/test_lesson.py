"""Demonstrations: step notes, captions, lessons played in the viewer, and `sweet demo`."""

from types import SimpleNamespace

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core import lesson as lessons
from sweet.core.diff import diff_frames, diff_step
from sweet.core.pipeline import Pipeline
from sweet.core.session import Session, SessionError
from sweet.core.steps import Step, StepError
from sweet.core.text_form import parse_step
from sweet.ui.viewer import ViewerApp

from .extras import needs_mcp

try:
    from sweet.session.mcp import LocalBackend, SweetMCP
except ModuleNotFoundError:  # (Without the mcp extra: the tests that need it skip)
    pass

SIZE = (120, 30)

LESSON = """\
name: tidy-signups
source:
  path: signups.csv
steps:
  - do: dedupe on email keep last
    note: People who signed up twice keep their latest row.
  - do: filter amount > 0
  - do: rename name to person
"""


@pytest.fixture
def signups():
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Ann", "Bo", "Cy", "Di"],
            "email": ["ann@x.org", "bo@x.org", "ann@x.org", "di@x.org"],
            "amount": [10, -5, 30, -1],
            "area": ["north", "south", "north", "east"],
        }
    )


@pytest.fixture
def lesson(tmp_path, signups):
    """A lesson beside its data, as they travel together."""
    signups.write_csv(tmp_path / "signups.csv")
    path = tmp_path / "tidy.sweet.yaml"
    path.write_text(LESSON)
    return path


def effect(frame, line):
    step = parse_step(line)
    return lessons.effect(step, diff_step(frame, step))


# -----------------------------------------------------------------------------
# Notes and captions
# -----------------------------------------------------------------------------


def test_a_note_rides_along_in_the_pipeline_file(tmp_path):
    step = Step.from_dict({"do": "filter amount > 0", "note": "  Refunds\n are negative.  "})
    assert step.note == "Refunds are negative."
    path = Pipeline(steps=[step, parse_step("sort amount")]).save(tmp_path / "p.sweet.yaml")
    text = path.read_text()
    assert "note: Refunds are negative." in text
    first, second = Pipeline.load(path).steps
    assert (first.note, second.note) == ("Refunds are negative.", "")
    assert "note" not in second.to_dict()


@pytest.mark.parametrize(
    "line,said",
    [
        ("dedupe on email keep last", "removes 1 of 4 rows"),
        ("filter amount > 100", "removes all 4 rows"),
        ("rename name to person", "renames name to person"),
        ("drop area", "drops the column area"),
        ("drop area, email", "drops the columns email and area"),  # (In table order)
        ("cast amount: Float64", "makes amount Float64"),
        ("sort amount", "reorders the rows"),
    ],
)
def test_effects(signups, line, said):
    assert effect(signups, line) == said


def test_effects_of_new_and_changed_values(signups):
    assert effect(signups, "mutate double = amount * 2") == "adds the column double"
    assert effect(signups, "fill amount with 0") == "changes nothing"
    assert effect(signups, "replace 'north' with 'N' in area") == "changes 2 cells in area"


def test_effect_of_a_cast_that_empties_cells():
    """A cast "or null" loses the values that don't fit its type, so it says how many (a
    value that was already missing isn't counted)."""
    frame = pl.DataFrame({"ozone": ["41", "NA", "12", None], "solar": ["190", "NA", "NA", "1"]})
    assert effect(frame, "cast ozone: Int64 or null") == (
        "makes ozone Int64, emptying 1 cell that doesn't fit"
    )
    diff = diff_step(frame, parse_step("cast ozone, solar: Int64 or null"))
    assert diff.effect() == "makes ozone Int64 and solar Int64, emptying 3 cells that don't fit"
    assert diff.emptied_by_column == {"ozone": 1, "solar": 2}
    assert diff.to_dict()["columns"]["emptied_cells"] == {"ozone": 1, "solar": 2}
    assert "emptied_cells" not in diff_step(frame, parse_step("drop solar")).to_dict()["columns"]


def test_effect_of_a_new_table(signups):
    """An aggregate's rows aren't the ones it started with: it says what it makes."""
    said = effect(signups, "aggregate by area: total = sum(amount), orders = count()")
    assert said == "turns 4 rows into 3 with area, total and orders"


def test_effect_lists_parts():
    before = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    after = pl.DataFrame({"a": [1, 2], "b": ["x", "Y"], "c": [0, 0]})
    diff = diff_frames(before, after, key="a")
    assert diff.effect() == "removes 1 of 3 rows, adds the column c and changes 1 cell in b"
    assert diff_frames(before, before, key="a").effect() == "changes nothing"


def test_caption(signups):
    step = parse_step("dedupe on email keep last")
    assert lessons.caption(step, diff_step(signups, step)) == (
        "dedupe on email keep last: removes 1 of 4 rows"
    )


# -----------------------------------------------------------------------------
# Lessons as text
# -----------------------------------------------------------------------------


def test_lesson_as_text(lesson, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path.parent)  # (Its data is found beside it)
    pipeline = Pipeline.load(lesson)
    frame = lessons.load_input(pipeline, lesson)
    assert frame.shape == (4, 5)
    assert lessons.to_text(pipeline, frame, lesson=lesson).splitlines() == [
        "tidy-signups: 3 steps on signups.csv (4 rows × 5 columns)",
        "",
        "1. dedupe on email keep last: removes 1 of 4 rows",
        "   People who signed up twice keep their latest row.",
        "2. filter amount > 0: removes 2 of 3 rows",
        "3. rename name -> person: renames name to person",
        "",
        "After 3 steps: 1 row × 5 columns",
    ]
    assert lessons.outline(pipeline).splitlines() == [
        "1. dedupe on email keep last",
        "   People who signed up twice keep their latest row.",
        "2. filter amount > 0",
        "3. rename name -> person",
    ]


def test_lesson_as_data(lesson, signups):
    pipeline = Pipeline.load(lesson)
    played = lessons.to_dict(pipeline, signups, lesson=lesson)
    assert played == {
        "lesson": "tidy-signups", "on": "signups.csv", "rows": 4, "columns": 5, "length": 3,
        "steps": [
            {"label": "dedupe on email keep last", "effect": "removes 1 of 4 rows",
             "note": "People who signed up twice keep their latest row."},
            {"label": "filter amount > 0", "effect": "removes 2 of 3 rows", "note": ""},
            {"label": "rename name -> person", "effect": "renames name to person", "note": ""},
        ],
        "after": {"rows": 1, "columns": 5},
    }  # fmt: skip
    assert lessons.as_text(played) == lessons.to_text(pipeline, signups, lesson=lesson)
    failed = lessons.to_dict(pipeline, signups.drop("amount"), lesson=lesson)
    assert len(failed["steps"]) == 1 and "after" not in failed
    assert failed["failed"]["step"] == 2 and failed["failed"]["label"] == "filter amount > 0"
    assert "amount" in failed["failed"]["error"]


def test_lesson_on_other_data(lesson, tmp_path):
    other = tmp_path / "other.csv"
    pl.DataFrame({"name": ["Ed"], "email": ["e@x.org"], "amount": [3]}).write_csv(other)
    pipeline = Pipeline.load(lesson)
    frame = lessons.load_input(pipeline, lesson, str(other))
    text = lessons.to_text(pipeline, frame, lesson=lesson, input=str(other))
    assert text.splitlines()[0] == f"tidy-signups: 3 steps on {other} (1 row × 3 columns)"
    assert "2. filter amount > 0: changes nothing" in text


def test_lesson_that_fails_partway(lesson, signups):
    pipeline = Pipeline.load(lesson)
    text = lessons.to_text(pipeline, signups.drop("amount"), lesson=lesson)
    assert text.splitlines()[-1].startswith("2. filter amount > 0: fails here: ")
    assert "After" not in text


def test_lesson_without_data(tmp_path):
    path = tmp_path / "x.sweet.yaml"
    Pipeline(steps=[parse_step("sort a")]).save(path)
    with pytest.raises(StepError, match="no data to start from: give it some with --input"):
        lessons.load_input(Pipeline.load(path), path)
    assert lessons.title(Pipeline.load(path), path) == "x"


def test_lesson_keeping_its_data(tmp_path):
    path = tmp_path / "kept.sweet.yaml"
    path.write_text(
        "source:\n  data: |\n    a,b\n    1,x\n    2,y\n  format: csv\n"
        "steps:\n  - do: filter a > 1\n"
    )
    pipeline = Pipeline.load(path)
    text = lessons.to_text(pipeline, lessons.load_input(pipeline, path), lesson=path)
    assert text.splitlines()[0] == "kept: 1 step on the data it keeps (2 rows × 2 columns)"
    assert "1. filter a > 1: removes 1 of 2 rows" in text


# -----------------------------------------------------------------------------
# Through the session (and MCP)
# -----------------------------------------------------------------------------


@pytest.fixture
def session(lesson):
    s = Session()
    s.open(str(lesson.parent / "signups.csv"))
    return s


def test_proposals_carry_notes_and_effects(session):
    session.ui = SimpleNamespace()
    result = session.propose_step(
        "dedupe on email keep last", note=" Latest  wins. ", author="agent:test"
    )
    assert result["preview"]["effect"] == "removes 1 of 4 rows"
    (proposal,) = session.workspace.proposals
    assert proposal.step.note == "Latest wins."
    session.decide(proposal.id, True)
    exported = session.workspace.pipeline("signups").to_yaml()
    assert "note: Latest wins." in exported  # (So a demonstration saves as a lesson)


def test_play_without_a_viewer(session, lesson):
    result = session.play(str(lesson), author="agent:test")
    assert result["status"] == "read" and result["steps"] == 3
    assert "1. dedupe on email keep last: removes 1 of 4 rows" in result["text"]
    with pytest.raises(SessionError, match="No lesson at"):
        session.play(str(lesson.parent / "missing.sweet.yaml"))


@needs_mcp
async def test_mcp_demo_play(session, lesson):
    mcp = SweetMCP(LocalBackend(session, "agent:test"))
    (text,) = await mcp.call_tool("demo", {"action": "play", "path": str(lesson)})
    assert text.text.startswith("No viewer is attached, so this is the lesson as text.\n")
    assert len(await mcp.list_tools()) <= 25
    with pytest.raises(Exception, match="play needs path"):
        await mcp.call_tool("demo", {"action": "play"})


# -----------------------------------------------------------------------------
# In the viewer
# -----------------------------------------------------------------------------


def caption(app):
    return app.screen_state().get("caption")


async def test_playing_a_lesson(lesson, monkeypatch):
    monkeypatch.chdir(lesson.parent)
    app = ViewerApp([], lesson=(Pipeline.load(lesson), str(lesson), None), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        state = app.screen_state()
        assert state["mode"] == "lesson" and state["steps"] == []
        assert state["lesson"] == {"name": "tidy-signups", "step": 0, "of": 3, "error": None}
        assert caption(app) == "0/3  tidy-signups: 3 steps on signups.csv · space shows the first"

        await pilot.press("space")
        assert caption(app) == (
            "1/3  dedupe on email keep last: removes 1 of 4 rows\n"
            "People who signed up twice keep their latest row."
        )
        assert app.screen_state()["preview"]["rows"]["removed"] == 1  # (Its diff in the grid)
        assert "LESSON 1/3" in str(app.query_one("#topbar").render())
        await pilot.press("space")
        assert caption(app) == "2/3  filter amount > 0: removes 2 of 3 rows"
        await pilot.press("backspace")
        assert caption(app).startswith("1/3  dedupe on email keep last")
        assert app.screen_state()["steps"] == ["dedupe on email keep last"]

        await pilot.press("e")  # (Editing waits until the lesson's left)
        assert app.screen.is_modal is False
        await pilot.press("space", "space")
        assert caption(app) == "3/3  rename name -> person: renames name to person"
        await pilot.press("space")  # (After the last, space finishes)
        state = app.screen_state()
        assert state["mode"] == "live" and "lesson" not in state and caption(app) is None
        assert state["steps"] == [
            "dedupe on email keep last", "filter amount > 0", "rename name -> person"
        ]
        assert app.query_one("#caption").has_class("hidden")
        assert app._unsaved() == []  # (The lesson has its steps)


async def test_leaving_a_lesson_partway(lesson, monkeypatch):
    monkeypatch.chdir(lesson.parent)
    app = ViewerApp([], lesson=(Pipeline.load(lesson), str(lesson), None), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("backspace")  # (At the start, nothing to take back)
        assert app.screen_state()["lesson"]["step"] == 0
        await pilot.press("space", "escape")
        state = app.screen_state()
        assert state["mode"] == "live" and state["steps"] == ["dedupe on email keep last"]
        assert [n.message for n in app._notifications][-1] == (  # (It said "after 1 of 3 steps")
            "Left the lesson after step 1 of 3: the sheet keeps it"
            " · u undoes it, and p saves it as a pipeline"
        )
        await pilot.press("u")
        assert app.screen_state()["steps"] == []


@pytest.mark.parametrize(
    "keys,said",
    [
        ([], "Left the lesson before step 1 of 3"),
        (["space"] * 2, "Left the lesson after step 2 of 3: the sheet keeps the 2 steps"
         " · u undoes one, and p saves them as a pipeline"),
    ],
)
async def test_leaving_a_lesson_says_what_the_sheet_keeps(lesson, monkeypatch, keys, said):
    monkeypatch.chdir(lesson.parent)
    app = ViewerApp([], lesson=(Pipeline.load(lesson), str(lesson), None), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press(*keys, "escape")
        assert [n.message for n in app._notifications][-1] == said


async def test_a_lesson_step_that_fails(lesson, tmp_path):
    other = tmp_path / "no_amount.csv"
    pl.DataFrame({"name": ["Ed", "Ed"], "email": ["e@x.org"] * 2}).write_csv(other)
    app = ViewerApp([], lesson=(Pipeline.load(lesson), str(lesson), str(other)), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("space", "space")
        state = app.screen_state()
        assert state["lesson"]["step"] == 1 and state["lesson"]["error"]
        assert caption(app).startswith("2/3  filter amount > 0: fails here: ")
        await pilot.press("space")  # (It stops there)
        assert app.screen_state()["lesson"]["step"] == 1
        await pilot.press("backspace")
        assert app.screen_state()["lesson"]["error"] is None
        assert caption(app).startswith("1/3  dedupe on email keep last: removes 1 of 2 rows")


async def test_a_lesson_keeping_its_data(tmp_path):
    path = tmp_path / "kept.sweet.yaml"
    path.write_text(
        "source:\n  data: |\n    a,b\n    1,x\n    2,y\n  format: csv\nsteps:\n"
        "  - do: filter a > 1\n    note: Only the second.\n"
    )
    app = ViewerApp([], lesson=(Pipeline.load(path), str(path), None), session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app.sheet == "kept"
        await pilot.press("space")
        assert caption(app) == "1/1  filter a > 1: removes 1 of 2 rows\nOnly the second."


async def test_play_from_the_session(lesson, monkeypatch):
    monkeypatch.chdir(lesson.parent)
    app = ViewerApp([str(lesson.parent / "signups.csv")], session=None)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        result = app.session.play(str(lesson), author="agent:test")
        assert result["status"] == "playing" and result["outline"].startswith("1. dedupe")
        await pilot.pause()
        assert app.screen_state()["sheets"] == ["signups", "signups_2"]
        assert app.sheet == "signups_2" and app.screen_state()["mode"] == "lesson"
        await pilot.press("space")
        assert caption(app).startswith("1/3  dedupe on email keep last")
        app.show_sheet("signups")  # (The lesson plays on its own sheet)
        await pilot.pause()
        assert app.screen_state()["mode"] == "live" and caption(app) is None
        app.show_sheet("signups_2")
        await pilot.pause()
        assert caption(app).startswith("1/3  dedupe on email keep last")
        assert app.screen_state()["preview"]["rows"]["removed"] == 1


def test_sweet_demo(lesson, monkeypatch):
    launched = []
    monkeypatch.setattr(
        "sweet.ui.viewer.run_viewer", lambda targets, **kw: launched.append((targets, kw))
    )
    monkeypatch.chdir(lesson.parent)
    result = CliRunner().invoke(cli.main, ["demo", str(lesson)], catch_exceptions=False)
    assert result.exit_code == 0
    ((targets, kw),) = launched
    pipeline, path, data = kw["lesson"]
    assert targets == [] and path == str(lesson) and data is None and kw["session"] == ""
    assert [s.label for s in pipeline.steps][0] == "dedupe on email keep last"

    result = CliRunner().invoke(cli.main, ["demo", str(lesson), "--print"])
    assert result.exit_code == 0 and len(launched) == 1
    assert result.output.splitlines()[2] == "1. dedupe on email keep last: removes 1 of 4 rows"

    empty = lesson.parent / "empty.sweet.yaml"
    empty.write_text("steps: []\n")
    result = CliRunner().invoke(cli.main, ["demo", str(empty)])
    assert result.exit_code != 0 and "has no steps to play" in result.output


def test_sweet_demo_json(lesson, monkeypatch, signups):
    import json

    monkeypatch.chdir(lesson.parent)
    result = CliRunner().invoke(cli.main, ["demo", str(lesson), "--json"])
    assert result.exit_code == 0, result.output
    played = json.loads(result.output)
    assert played["lesson"] == "tidy-signups" and played["after"] == {"rows": 1, "columns": 5}
    other = lesson.parent / "other.csv"
    signups.drop("amount").write_csv(other)
    result = CliRunner().invoke(cli.main, ["demo", str(lesson), "--json", "--input", str(other)])
    assert result.exit_code == 1  # (A step fails: it ran, and found that)
    assert json.loads(result.output)["failed"]["step"] == 2
    result = CliRunner().invoke(cli.main, ["demo", str(lesson), "--print", "-i", str(other)])
    assert result.exit_code == 1 and "2. filter amount > 0: fails here: " in result.output


def test_sweet_demo_print_needs_data(tmp_path):
    path = tmp_path / "x.sweet.yaml"
    Pipeline(steps=[parse_step("sort a")]).save(path)
    result = CliRunner().invoke(cli.main, ["demo", str(path), "--print"])
    assert result.exit_code == 2 and "give it some with --input" in result.output

