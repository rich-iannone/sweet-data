"""An agent attached over the session socket to a running viewer (Textual pilot)."""

import asyncio
import shutil
import tempfile
from pathlib import Path

import polars as pl
import pytest
from textual.worker import WorkerCancelled

from sweet.session import RemoteError, SessionClient
from sweet.ui.viewer import ViewerApp
from sweet.ui.viewer.panels import ConfirmScreen

SIZE = (130, 34)
SSN = "123-45-6789"


@pytest.fixture(autouse=True)
def sessions_dir(monkeypatch):
    directory = Path(tempfile.mkdtemp(dir="/tmp", prefix="sw"))
    monkeypatch.setenv("SWEET_SESSIONS_DIR", str(directory))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.csv"
    pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Ann", "Bo", "Cy", "Di"],
            "ssn": [SSN, "987-65-4321", "555-12-3456", "111-22-3333"],
            "amount": [10.0, -5.0, 30.0, -1.0],
        }
    ).write_csv(path)
    return path


async def settle(pilot, seconds=0.3):
    await pilot.pause(seconds)
    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass
    await pilot.pause(0.05)


async def attach(pilot, name="live"):
    await settle(pilot)
    client = await SessionClient.connect(name, client="claude")
    await settle(pilot, 0.1)
    return client


async def test_agent_attaches_and_is_shown(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        strip = app.query_one("#agent-strip")
        assert not strip.has_class("hidden")
        assert "agent:claude" in str(strip.render())
        await client.close()
        await settle(pilot)
        assert strip.has_class("hidden")


async def test_masking_from_the_viewer(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        assert SSN in (await client.call("view"))["markdown"]  # Masking is off by default
        app.grid.move_cursor(column="ssn")
        assert app.grid.render_line(1).text.count("PII?") == 2  # (name and ssn) Not masked
        await pilot.press("m")
        await settle(pilot)
        assert "🔒" in app.grid.render_line(1).text
        view = await client.call("view")
        assert SSN not in view["markdown"] and view["masked"] == {"ssn": "redact"}
        with pytest.raises(RemoteError):
            await client.call("set_policy", unmask="ssn")
        assert SSN in app.grid.render_line(4).text  # The person still sees raw values
        await client.close()


async def test_proposal_reviewed_by_the_person(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        result = await client.call(
            "propose_step", step={"kind": "filter", "params": {"sql": "amount > 0"}}
        )
        assert result["status"] == "proposed"
        await settle(pilot)
        assert app.view.known_row_count == 4  # Nothing applied yet
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        options.highlighted = options.option_count - 1  # The proposal
        await pilot.press("enter")
        await settle(pilot)
        assert app.screen_state()["mode"] == "preview"
        assert app.grid.render_line(1).text.count("PII?") == 2  # (A preview's headers too)
        await pilot.press("a")
        await settle(pilot)
        assert app.view.known_row_count == 2
        assert app.workspace.steps()[0].author == "agent:claude"
        with pytest.raises(RemoteError):  # Agents can't accept things themselves
            await client.call("command", command_id="preview.accept")
        await client.close()


async def test_table_step_proposal_in_the_table_panel(people):
    """A table step an agent proposes previews in the table panel, and `screen` says what
    the panel shows, not the table."""
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await client.call("set_policy", mask="ssn")
        result = await client.call("propose_step", step="format amount currency USD")
        assert result["status"] == "proposed"
        await settle(pilot)
        await pilot.press("t")
        await settle(pilot)
        options = app.steps_panel.option_list
        options.highlighted = options.option_count - 1  # The proposal
        await pilot.press("enter")
        await settle(pilot)
        text = str(app.table_panel.query_one("#table-text").render())
        assert "$10.00" in text and "123-45-" in text  # (The person sees it all)
        screen = await client.call("screen")
        assert screen["table_panel_open"] and screen["table_panel"].startswith("proposal ")
        assert SSN not in str(screen)
        await pilot.press("a")
        await settle(pilot)
        assert [s.label for s in app.workspace.table_steps("people")] == [
            "format amount currency USD"
        ]
        assert (await client.call("screen"))["table_panel"] == "every table step"
        table = await client.call("table")
        assert "$10.00" in table["table"] and SSN not in table["table"]
        await client.call("command", command_id="panel.table")  # Agents can close it
        await settle(pilot)
        assert not (await client.call("screen"))["table_panel_open"]
        await client.close()


async def test_auto_mode_applies_live(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await pilot.press("M")  # propose -> auto
        await settle(pilot)
        assert app.session.policy.mode == "auto"
        await client.call("propose_step", step={"kind": "filter", "params": {"sql": "amount > 0"}})
        await settle(pilot)
        assert app.view.known_row_count == 2
        await pilot.press("ctrl+x")  # Stop agents
        await settle(pilot)
        assert app.session.policy.mode == "read-only"
        with pytest.raises(RemoteError):
            await client.call("propose_step", step={"kind": "filter", "params": {"sql": "id > 1"}})
        await client.close()


async def test_highlight_selection_screen_and_commands(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await client.call("highlight", row=1, column="amount", note="negative amount", color="red")
        await settle(pilot)
        assert app.grid.cursor_row == 1 and app.grid.current_column == "amount"
        assert "negative amount" in str(app.query_one("#status").render())

        app.grid.move_cursor(row=0, column="name")
        await pilot.press("shift+down", "shift+right")
        await settle(pilot)
        selection = await client.call("get_selection")
        assert selection["selection"]["rows"] == [0, 2]
        assert selection["selection"]["columns"] == ["name", "ssn"]

        app.grid.move_cursor(row=0, column="amount")
        await client.call("command", command_id="view.sort_descending")
        await settle(pilot)
        screen = await client.call("screen")
        assert screen["sort"] == [{"column": "amount", "descending": True}]
        assert "Cy" in screen["visible_markdown"].splitlines()[2]
        assert screen["highlights"][0]["note"] == "negative amount"

        await pilot.press("H")
        await settle(pilot)
        assert app.session.highlights == {}
        await client.close()


async def test_demo_step_mode_and_take_over(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await client.call("start_demo", mode="step")
        task = asyncio.ensure_future(client.call("narrate", text="Let's look at amounts"))
        await settle(pilot, 0.2)
        assert not task.done()  # Step mode: each visible action waits for space
        await pilot.press("space")
        await asyncio.wait_for(task, 2)
        await settle(pilot)
        assert "Let's look at amounts" in str(app.query_one("#agent-strip").render())

        pending = asyncio.ensure_future(client.call("highlight", column="name"))
        await settle(pilot, 0.2)
        await pilot.press("down")  # Any other key: the person takes control
        with pytest.raises(RemoteError) as e:
            await asyncio.wait_for(pending, 2)
        assert e.value.code == -32002
        assert (await client.call("status"))["control"] == "human"
        await pilot.press("ctrl+r")
        await settle(pilot)
        assert (await client.call("status"))["control"] == "shared"
        await client.call("end_demo")
        await client.close()


async def test_demo_shows_each_proposal_with_its_caption(people):
    """In a demonstration, each proposal shows as its diff under a caption, and space
    accepts it and lets the agent go on."""
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await client.call("start_demo", mode="step")
        task = asyncio.ensure_future(
            client.call("propose_step", step="filter amount > 0", note="Refunds are negative.")
        )
        await settle(pilot, 0.2)
        await pilot.press("space")  # (It shows once the person's ready)
        await asyncio.wait_for(task, 2)
        await settle(pilot)
        state = app.screen_state()
        assert state["mode"] == "preview" and state["preview"]["rows"]["removed"] == 2
        assert state["caption"] == "filter amount > 0: removes 2 of 4 rows\nRefunds are negative."
        assert "space or a accept" in str(app.query_one("#topbar").render())
        assert not app._proposal_toasts  # (The caption says what it is)

        task = asyncio.ensure_future(client.call("propose_step", step="sort amount desc"))
        await settle(pilot, 0.2)
        await pilot.press("space")  # Accepts the first, and the agent proposes the next
        await asyncio.wait_for(task, 2)
        await settle(pilot)
        state = app.screen_state()
        assert state["steps"] == ["filter amount > 0"]
        assert state["caption"] == "sort -amount: reorders the rows"
        await pilot.press("r")  # (Deciding doesn't take control)
        await settle(pilot)
        status = await client.call("status")
        assert status["control"] == "shared" and app.screen_state()["mode"] == "live"
        await client.call("end_demo")
        await client.close()


async def test_a_and_r_decide_a_demos_step_and_go_on(people):
    """They used to decide it, but the agent waited on: only space let it go on."""
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        await client.call("start_demo", mode="step")
        steps = ["filter amount > 0", "sort amount desc", "rename name to who"]
        task = asyncio.ensure_future(client.call("propose_step", step=steps[0]))
        await settle(pilot, 0.2)
        await pilot.press("a")  # (Nothing to accept yet: it shows the first)
        await asyncio.wait_for(task, 2)
        for step, key in zip(steps[1:], "ar"):  # (Accepts the filter, rejects the sort)
            task = asyncio.ensure_future(client.call("propose_step", step=step))
            await settle(pilot, 0.2)
            await pilot.press(key)
            await asyncio.wait_for(task, 2)
            await settle(pilot)
        state = app.screen_state()
        assert state["steps"] == ["filter amount > 0"]
        assert state["caption"] == "rename name -> who: renames name to who"
        await pilot.press("r")  # (Rejects the rename, with nothing waiting)
        await settle(pilot)
        status = await client.call("status")
        state = app.screen_state()
        assert state["steps"] == ["filter amount > 0"] and state["mode"] == "live"
        assert status["control"] == "shared"
        await client.call("end_demo")
        await client.close()


async def test_demo_shows_each_step_applied(people):
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        app.session.set_policy(mode="auto", author="human")
        await client.call("start_demo", mode="continuous", speed=4.0)
        await client.call("propose_step", step="filter amount > 0")
        await settle(pilot)
        state = app.screen_state()
        assert state["mode"] == "applied" and state["steps"] == ["filter amount > 0"]
        assert state["caption"] == "filter amount > 0: removes 2 of 4 rows"
        assert "APPLIED" in str(app.query_one("#topbar").render())
        await client.call("propose_step", step="rename name to who")
        await settle(pilot)
        assert app.screen_state()["caption"] == "rename name -> who: renames name to who"
        await client.call("end_demo")  # (The live data is back once it ends)
        await settle(pilot)
        state = app.screen_state()
        assert state["mode"] == "live" and "caption" not in state
        await client.close()


async def test_demo_plays_a_lesson(people, tmp_path):
    path = tmp_path / "lesson.sweet.yaml"
    path.write_text(f"source:\n  path: {people}\nsteps:\n  - do: filter amount > 0\n")
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        result = await client.call("play", path=str(path))
        await settle(pilot)
        assert result["status"] == "playing" and result["outline"] == "1. filter amount > 0"
        assert app.screen_state()["lesson"] == {
            "name": "lesson", "step": 0, "of": 1, "error": None
        }
        await pilot.press("space")
        assert app.screen_state()["caption"] == "1/1  filter amount > 0: removes 2 of 4 rows"
        await client.close()


async def test_open_from_agent(people, tmp_path):
    other = tmp_path / "other.csv"
    pl.DataFrame({"x": [1, 2]}).write_csv(other)
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        result = await client.call("open", target=str(other))
        await settle(pilot)
        assert result["sheet"] == "other"
        assert app.screen_state()["sheets"] == ["people", "other"]
        await client.close()


async def test_an_agent_opens_a_folder_by_name_and_names_its_sheet(people, tmp_path):
    """open's union_by_name: files whose columns differ were asked of the person, and the
    agent told only "Couldn't open"; its name was the file's, not the one given."""
    logs = tmp_path / "logs"
    logs.mkdir()
    pl.DataFrame({"day": [1, 2], "hits": [5, 6]}).write_csv(logs / "jan.csv")
    pl.DataFrame({"day": [3], "hits": [7], "status": ["ok"]}).write_csv(logs / "feb.csv")
    app = ViewerApp([str(people)], session="live")
    async with app.run_test(size=SIZE) as pilot:
        client = await attach(pilot)
        with pytest.raises(RemoteError, match="union_by_name=true reads them by the columns"):
            await client.call("open", target=str(logs))
        await settle(pilot)
        assert not isinstance(app.screen, ConfirmScreen)
        result = await client.call("open", target=str(logs), union_by_name=True, name="hits")
        await settle(pilot)
        assert result["sheet"] == "hits" and result["rows"] == 3
        assert app.screen_state()["sheets"] == ["people", "hits"]
        await client.close()
