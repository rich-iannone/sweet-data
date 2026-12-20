"""Tests for table steps (sweet.core.table_steps): a sheet's second stage, which makes its
data a presentation table. The same steps make the table in the session, in its files (as
text, HTML, RTF, Typst, Word, ...), and in the Python and R scripts Sweet writes.

The golden files are in tests/golden/table_steps: `SWEET_UPDATE_GOLDEN=1 pytest
tests/test_table_steps.py` writes them again (look at the diff before keeping it)."""

import hashlib
import json
import os
import subprocess
import sys
import typing
import zipfile
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import cli
from sweet.core.bundle import save_bundle
from sweet.core.pipeline import Pipeline
from sweet.core.renderers import save_table, table_text
from sweet.core.session import Session, SessionError
from sweet.core.steps import Step, StepError
from sweet.core.table_steps import (
    DATE_STYLES,
    TABLE_ID,
    TableStep,
    any_step,
    build_table,
    is_table_path,
    r_save,
    r_table,
    r_untranslated,
    sql_condition_r,
    table_warning,
)
from sweet.core.text_form import TABLE_FORMS, parse_step, step_line
from sweet.core.workspace import Workspace

GOLDEN = Path(__file__).parent / "golden" / "table_steps"
UPDATE = bool(os.environ.get("SWEET_UPDATE_GOLDEN"))

SALES = pl.DataFrame(
    {
        "region": ["East", "West", "North", "South", "East", "West"],
        "quarter": ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2"],
        "revenue": [1200.5, 980.0, 1530.25, None, 1410.0, 875.5],
        "growth": [0.12, -0.05, 0.31, 0.02, 0.18, -0.11],
        "units": [120, 98, 153, 40, 141, 88],
    }
)

#: The table the golden files hold
LINES = [
    "title 'Sales by region' subtitle 'First half'",
    "label revenue 'Revenue', growth 'Growth', units 'Units'",
    "format revenue currency USD",
    "format growth percent decimals 1",
    "missing as '—'",
    "spanner 'Money' over revenue, growth",
    "stub region",
    "group by quarter",
    "footnote 'Before tax' on revenue",
    "source 'Source: the sales team'",
    "style revenue bold where revenue > 1000",
    "align units center",
]


def sales_steps() -> list[TableStep]:
    steps = [parse_step(line, SALES.schema) for line in LINES]
    assert all(isinstance(s, TableStep) for s in steps)
    return steps


def golden(name: str, text: str) -> None:
    """`text` is what golden file `name` holds (or, updating, becomes it)."""
    path = GOLDEN / name
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.exists(), f"No golden file {name}: run with SWEET_UPDATE_GOLDEN=1"
    assert text == path.read_text(encoding="utf-8")


@pytest.fixture
def ws():
    return Workspace().load_df(SALES, name="sales")


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "sales.csv"
    SALES.write_csv(path)
    return path


# -----------------------------------------------------------------------------
# The record, its lines, and its checks
# -----------------------------------------------------------------------------


def test_any_step_says_which_stage():
    assert isinstance(any_step({"do": "title 'Sales'"}), TableStep)
    assert isinstance(any_step({"kind": "stripe", "params": {}}), TableStep)
    assert isinstance(any_step({"do": "filter units > 1"}), Step)
    assert isinstance(any_step("hide units"), TableStep)
    step = TableStep("title", {"title": "Sales"}, id="t1", author="agent:x", enabled=False)
    again = any_step(step.to_dict())
    assert again == step and again.to_dict() == step.to_dict()


def test_a_data_step_under_table_says_where_it_goes():
    with pytest.raises(StepError, match="'filter units > 1' is a data step: it goes under"):
        TableStep.from_dict({"do": "filter units > 1"})
    with pytest.raises(StepError, match="'sort' is a data step"):
        TableStep.from_dict({"kind": "sort", "params": {}})
    with pytest.raises(StepError, match="Unknown table step 'frobnicate'. Table steps are:"):
        TableStep.from_dict({"kind": "frobnicate"})


def test_date_styles_are_gts():
    from great_tables import _formats

    assert set(DATE_STYLES) == set(typing.get_args(_formats.DateStyle))


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("color units palette 'red'", "A palette is two or more colors, or a palette's name"),
        ("color units palette 'nope'", "not just 'nope'"),
        ("format region currency USD", "region"),
        ("hide nope", r"Column\(s\) not found: nope"),
        ("width region 12em", "px"),
    ],
)
def test_a_table_step_that_cant_work_says_so_as_it_is_added(ws, line, error):
    with pytest.raises((StepError, ValueError), match=error):
        ws.do(line)
    assert ws.table_steps() == []


def test_a_palette_by_name_or_colors(ws):
    ws.do("color units palette 'Blues' | color growth palette 'red', 'white', 'green'")
    html = ws.build_table().as_raw_html()
    assert html.count("background-color: #") >= 2 * SALES.height


def test_lines_name_columns_ignoring_case(ws):
    step = parse_step("label REVENUE 'Revenue'", SALES.schema)
    assert step.params["labels"] == {"revenue": "Revenue"}
    assert step_line(step) == "label revenue 'Revenue'"


# -----------------------------------------------------------------------------
# The table, as text and as files (golden)
# -----------------------------------------------------------------------------


def test_the_table_as_text():
    table = build_table(SALES, sales_steps())
    golden("sales.txt", table_text(table, width=100) + "\n")
    assert "\x1b[" not in table_text(table) and "\x1b[" in table_text(table, color=True)
    narrow = table_text(table, width=40)
    assert max(len(line) for line in narrow.splitlines()) <= 40


def test_the_table_in_color_has_its_fills_and_text_that_reads_on_them():
    steps = [
        parse_step("color units palette 'Blues'", SALES.schema),
        parse_step("style region fill 'lightyellow' where units > 50", SALES.schema),
        parse_step("style quarter fill 'navy', color 'yellow'", SALES.schema),
    ]
    text = table_text(build_table(SALES, steps), color=True)
    assert "\x1b[38;2;255;255;255m\x1b[48;2;8;48;107m" in text  # (The darkest blue's)
    # A fill with no text color gets black or white text, whichever reads on it
    assert "\x1b[48;2;255;255;224m\x1b[38;2;0;0;0m" in text
    assert "\x1b[38;2;255;255;0m\x1b[48;2;0;0;128m" in text  # (Its own, kept)
    assert "\x1b[48;2;" not in table_text(build_table(SALES, steps[:0]), color=True)


@pytest.mark.parametrize("suffix", [".rtf", ".typ", ".tex"])
def test_the_table_as_a_file(tmp_path, suffix):
    path = save_table(build_table(SALES, sales_steps()), tmp_path / f"sales{suffix}")
    golden(f"sales{suffix}", path.read_text(encoding="utf-8"))


def test_the_table_as_html_is_the_same_each_time(tmp_path):
    path = save_table(build_table(SALES, sales_steps()), tmp_path / "sales.html")
    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and f'id="{TABLE_ID}"' in html
    assert "Sales by region" in html and "$1,200.50" in html and "Before tax" in html
    golden("sales.html.sha256", hashlib.sha256(html.encode()).hexdigest() + "\n")


@pytest.mark.parametrize("suffix", [".docx", ".pptx", ".xlsx"])
def test_the_table_as_an_office_file(tmp_path, suffix):
    path = save_table(build_table(SALES, sales_steps()), tmp_path / f"sales{suffix}")
    with zipfile.ZipFile(path) as zf:
        text = " ".join(zf.read(n).decode("utf-8", "replace") for n in zf.namelist())
    # (A spreadsheet keeps the number, with its format)
    assert "Sales by region" in text
    assert ("<v>1200.5</v>" if suffix == ".xlsx" else "$1,200.50") in text


def test_what_a_table_cant_be_saved_as(tmp_path):
    table = build_table(SALES, [])
    with pytest.raises(StepError, match=r"\.html, \.htm, \.png, \.pdf, \.docx.*, not \.csv"):
        save_table(table, tmp_path / "t.csv")


def test_which_files_are_the_table():
    assert is_table_path("t.docx", False) and is_table_path("t.HTML", False)
    assert is_table_path("t.png", False) and is_table_path("t.PDF", False)
    assert not is_table_path("t.csv", True) and not is_table_path("t.parquet", True)
    assert is_table_path("t.xlsx", True) and not is_table_path("t.xlsx", False)


def test_a_long_table_is_said_to_be():
    assert table_warning(1_000) is None
    assert "1,001 rows: a presentation table is usually far fewer" in table_warning(1_001)


def test_disabled_steps_are_skipped():
    steps = sales_steps()
    for step in steps:
        step.enabled = step.kind != "title"
    assert "Sales by region" not in table_text(build_table(SALES, steps))


# -----------------------------------------------------------------------------
# Scripts: Python makes the same table; R writes what it can
# -----------------------------------------------------------------------------


def pipeline(source: Path) -> Pipeline:
    return Pipeline(
        steps=[parse_step("filter units > 50", SALES.schema)],
        source={"path": str(source), "format": "csv"},
        table=sales_steps(),
    )


@pytest.mark.parametrize("suffix", [".html", ".typ", ".rtf"])
def test_the_python_script_makes_the_same_table(tmp_path, sales_csv, suffix):
    made, direct = tmp_path / f"made{suffix}", tmp_path / f"direct{suffix}"
    p = pipeline(sales_csv)
    script = tmp_path / "make.py"
    script.write_text(p.to_python_script(output=str(made)))
    ran = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    save_table(p.build_table(), direct)
    assert made.read_bytes() == direct.read_bytes()


def test_the_python_script_saves_the_data_for_a_data_file(tmp_path, sales_csv):
    out = tmp_path / "out.parquet"
    script = pipeline(sales_csv).to_python_script(output=str(out))
    assert "table = (" in script and "write_parquet" in script and "gridwell" not in script
    exec(compile(script, "make.py", "exec"), {})
    assert pl.read_parquet(out).height == 5


def test_the_polars_script_has_no_table(sales_csv):
    script = pipeline(sales_csv).to_polars_script()
    assert "great_tables" not in script and "GT(" not in script


def test_the_r_script(sales_csv):
    p = pipeline(sales_csv)
    script = p.to_r_script(output="sales.docx")
    assert "library(gt)" in script
    assert (
        'table <- gt(df, rowname_col = "region", groupname_col = "quarter", '
        'id = "sweet-table") |>' in script
    )
    assert 'tab_header(title = "Sales by region", subtitle = "First half")' in script
    assert 'fmt_currency(columns = revenue, currency = "USD")' in script
    assert "rows = revenue > 1000" in script
    assert script.rstrip().endswith('gtsave(table, "sales.docx")')
    assert r_untranslated(p.table) == []


def test_what_r_cant_say_is_a_comment():
    steps = [
        parse_step("style revenue bold where region LIKE 'E%'", SALES.schema),
        parse_step("stripe", SALES.schema),
    ]
    assert [s.label for s in r_untranslated(steps)] == [steps[0].label]
    lines = r_table(steps, "t.svg")
    assert f"  # Not translated: {steps[0].label}" in lines
    assert lines[-1] == "# gt can't save a table as .svg: the Python script can"
    # (The pipe joins the calls written, not the comment)
    assert lines[0].endswith(" |>") and "opt_row_striping()" in lines[-2]


def test_the_python_script_makes_a_plain_table_for_a_tables_file(tmp_path, sales_csv):
    """A table's file is the table, table steps or not, as in `sweet do -o`."""
    p = Pipeline(source={"path": str(sales_csv), "format": "csv"})
    script = p.to_python_script(output=str(tmp_path / "t.html"))
    assert "GT(df" in script and 'write_raw_html("' in script and "write_csv" not in script
    script = p.to_python_script(output="t.png")
    assert "table.gtsave('t.png')" in script.replace('"', "'") and "gridwell" not in script


@pytest.mark.parametrize(
    ("output", "has_steps", "line"),
    [
        ("t.docx", True, 'gtsave(table, "t.docx")'),
        ("t.html", False, 'gtsave(table, "t.html")'),
        ("t.svg", True, "# gt can't save a table as .svg: the Python script can"),
        ("t.xlsx", True, "# gt can't save a table as .xlsx: the Python script can"),
        ("t.csv", True, 'write.csv(df, "t.csv", row.names = FALSE, na = "")'),
        (
            "t.xlsx",
            False,
            "# The R script saves the data only as .csv: the Python script can save it as .xlsx",
        ),
    ],
)
def test_the_r_script_saves_the_table_or_the_data(output, has_steps, line):
    assert r_save(output, has_steps) == line


@pytest.mark.parametrize(
    ("sql", "r"),
    [
        ("revenue > 100 AND region = 'East'", 'revenue > 100 & region == "East"'),
        ("region IS NOT NULL", "!is.na(region)"),
        ("region IS NULL OR units <> 2", "is.na(region) | units != 2"),
        ("region IN ('East', 'West')", 'region %in% c("East", "West")'),
        ("x NOT IN (1, 2)", "!(x %in% c(1, 2))"),
        ('"unit price" >= 2', "`unit price` >= 2"),
        ("NOT (a = 1 OR b <> 2)", "!(a == 1 | b != 2)"),
        ("name LIKE 'A%'", None),
        ("upper(name) = 'A'", None),
        ("a || b = 'x'", None),
    ],
)
def test_sql_conditions_in_r(sql, r):
    assert sql_condition_r(sql) == r


# -----------------------------------------------------------------------------
# The workspace: a second stage, with the data steps' machinery
# -----------------------------------------------------------------------------


def test_lines_go_to_their_stage(ws):
    ws.do("filter units > 50 | title 'Sales' | format revenue currency USD")
    assert [s.kind for s in ws.steps()] == ["filter"]
    assert [s.kind for s in ws.table_steps()] == ["title", "format"]
    assert ws.df.height == 5  # (Table steps leave the data as it is)
    p = ws.pipeline()
    assert [s.kind for s in p.table] == ["title", "format"]
    assert "Sales" in table_text(ws.build_table())


def test_a_failing_line_applies_none(ws):
    with pytest.raises(StepError, match=r"Step 2 of 2 \(hide nope\)"):
        ws.do("title 'Sales' | hide nope")
    assert ws.table_steps() == []


def test_undo_and_redo(ws):
    ws.do("title 'Sales'")
    ws.do("stripe")
    ws.undo()
    assert [s.kind for s in ws.table_steps()] == ["title"]
    ws.redo()
    assert [s.kind for s in ws.table_steps()] == ["title", "stripe"]


def test_toggle_move_replace_remove(ws):
    ws.do("filter units > 50 | title 'Sales' | stripe | hide units")
    title, stripe, hide = ws.table_steps()
    ws.toggle_step(stripe.id)
    assert [s.enabled for s in ws.table_steps()] == [True, False, True]
    ws.move_step(hide.id, 0)
    assert [s.kind for s in ws.table_steps()] == ["hide", "title", "stripe"]
    ws.move_step(hide.id, 99)  # (Within the table steps)
    assert [s.kind for s in ws.table_steps()] == ["title", "stripe", "hide"]
    assert [s.kind for s in ws.steps()] == ["filter"]
    ws.replace_step(title.id, parse_step("title 'Revenue'", SALES.schema))
    assert ws.table_steps()[0].params["title"] == "Revenue"
    with pytest.raises(ValueError, match="table step"):
        ws.replace_step(title.id, parse_step("sort units", SALES.schema))
    with pytest.raises((StepError, ValueError), match="nope"):
        ws.replace_step(title.id, parse_step("hide nope"))
    ws.remove_step(hide.id)
    assert [s.kind for s in ws.table_steps()] == ["title", "stripe"]
    for _ in range(4):
        ws.undo()
    assert [s.kind for s in ws.table_steps()] == ["title", "stripe", "hide"]


def test_a_data_step_that_drops_a_tables_column_fails_the_table(ws):
    ws.do("label units 'Units'")
    ws.do("drop units")  # (The data can change: the table then says what's wrong)
    with pytest.raises(StepError, match="label units 'Units'"):
        ws.build_table()


def test_proposals_apply_in_order_across_stages(ws):
    first = ws.propose(parse_step("filter units > 50", SALES.schema), author="agent:a")
    second = ws.propose(parse_step("title 'Sales'"), author="agent:a")
    with pytest.raises(ValueError, match="Proposals apply in order: accept or reject"):
        ws.accept(second.id)
    table = ws.preview_table_proposal(second.id)
    assert "Sales" in table_text(table)
    with pytest.raises(ValueError, match="data step"):
        ws.preview_table_proposal(first.id)
    ws.accept(first.id)
    ws.accept(second.id)
    assert [s.author for s in ws.table_steps()] == ["agent:a"]
    assert [e.action for e in ws.audit.entries][-2:] == ["accept", "table"]


def test_a_proposal_that_no_longer_fits_is_dropped(ws):
    proposal = ws.propose(parse_step("label units 'Units'", SALES.schema), author="agent:a")
    ws.do("drop units")
    assert ws.proposals == []
    dropped = ws.decided[-1]
    assert dropped.id == proposal.id and dropped.status == "dropped"
    assert "units" in dropped.reason


def test_a_table_proposal_is_checked_on_the_data_proposals_before_it(ws):
    ws.propose(parse_step("drop units", SALES.schema), author="agent:a")
    with pytest.raises((StepError, ValueError), match="units"):
        ws.propose(parse_step("hide units", SALES.schema), author="agent:a")


def test_the_pipeline_file_has_a_table_section(ws, tmp_path):
    ws.do("filter units > 50 | title 'Sales' | format revenue currency USD")
    path = ws.save_pipeline(tmp_path / "p.sweet.yaml")
    text = path.read_text()
    assert "version: 3" in text and "table:" in text
    assert "do: title 'Sales'" in text and "do: format revenue currency USD" in text
    again = Pipeline.load(path)
    assert again.table == ws.table_steps()
    assert Pipeline.from_yaml(again.to_yaml()).to_dict() == again.to_dict()
    # (A step written as its kind and params works too)
    p = Pipeline.from_yaml("version: 3\nsteps: []\ntable:\n  - kind: stripe\n")
    assert [s.kind for s in p.table] == ["stripe"]
    with pytest.raises(StepError, match="is a data step"):
        Pipeline.from_yaml("version: 3\nsteps: []\ntable:\n  - do: sort units\n")


def test_a_bundle_keeps_the_table(ws, tmp_path):
    ws.do("title 'Sales' | stripe")
    ws.toggle_step(ws.table_steps()[1].id)
    path = save_bundle(ws, tmp_path / "b")
    again = Workspace.open(path)
    assert again.table_steps("sales") == ws.table_steps("sales")


# -----------------------------------------------------------------------------
# The session: previews, masks, and export
# -----------------------------------------------------------------------------

AGENT = "agent:test"
SSNS = ["123-45-6789", "987-65-4321", "555-12-3456"]


@pytest.fixture
def session(tmp_path):
    path = tmp_path / "people.csv"
    people = {"name": ["Ann", "Bo", "Cy"], "ssn": SSNS, "amount": [10.0, -5.0, 30.0]}
    pl.DataFrame(people).write_csv(path)
    s = Session()
    s.open(str(path))
    return s


def test_a_table_step_previews_as_the_table(session):
    preview = session.preview("title 'People'")
    assert preview["effect"] == "changes how the table looks, not the data"
    assert "People" in preview["table"] and preview["rows_shown"] == 3


def test_agents_see_the_table_masked(session):
    session.set_policy(mask="ssn", mode="auto")
    preview = session.preview("label ssn 'SSN'", author=AGENT)
    assert preview["masked"] == ["ssn"] and not any(v in preview["table"] for v in SSNS)
    session.propose_step("title 'People'", author=AGENT)
    table = session.table(author=AGENT)
    assert "People" in table["table"] and not any(v in table["table"] for v in SSNS)
    assert any(v in session.table()["table"] for v in SSNS)  # (The person sees them)


def test_an_agents_table_proposal(session):
    session.set_policy(mode="propose")
    out = session.propose_step("title 'People'", author=AGENT)
    assert out["status"] == "proposed" and "People" in out["preview"]["table"]
    steps = session.steps()
    assert steps["proposals"][0]["stage"] == "table" and steps["table"] == []
    session.decide(out["proposal"], True)
    assert [s["label"] for s in session.steps()["table"]] == ["title 'People'"]


async def test_the_table_tool(session):
    """MCP's `table` draws the table its table steps make, masked; `steps` lists them as T1,
    T2, ..., and a table step's proposal comes back with the table."""
    from sweet.session.mcp import LocalBackend, SweetMCP

    mcp = SweetMCP(LocalBackend(session, AGENT))

    async def call(name, **args):
        return (await mcp.call_tool(name, args))[0].text

    assert (await call("table")).startswith("people: the table (no table steps yet), rows 0–3")
    session.propose_step("title 'People'")
    session.propose_step("format amount currency USD")
    session.set_policy(mask="ssn", mode="propose")
    table = await call("table", rows=2)
    assert table.startswith("people: the table (2 table steps), rows 0–2\nMasked: ssn\n")
    assert "People" in table and "$10.00" in table and "Cy" not in table
    assert not any(v in table for v in SSNS)
    proposal = await call("propose_step", step="label amount 'Amount'")
    assert proposal.startswith("Proposed: label amount 'Amount'")
    assert "Effect: changes how the table looks, not the data\nMasked: ssn\n" in proposal
    assert "Amount" in proposal and not any(v in proposal for v in SSNS)
    steps = await call("steps")
    assert "\nT1. [" in steps and "] title 'People' — human" in steps
    assert "\nT2. [" in steps and "proposed table step [" in steps
    # With a number masked as text, its format doesn't fit: the table is drawn without it
    session.set_policy(mask="amount")
    table = await call("table")
    assert "Masked: amount, ssn\nDrawn without (they don't fit masked values): " in table
    assert "format amount currency USD" in table and "$10.00" not in table
    screen = await call("screen")
    assert not any(v in screen for v in SSNS)


def test_export_the_table_and_its_scripts(session, tmp_path):
    session.propose_step("title 'People'")
    session.export(str(tmp_path / "t.html"), what="table")
    assert "People" in (tmp_path / "t.html").read_text()
    session.export(str(tmp_path / "t.py"), what="python")
    assert "tab_header" in (tmp_path / "t.py").read_text()
    session.export(str(tmp_path / "t.R"), what="r")
    assert 'tab_header(title = "People")' in (tmp_path / "t.R").read_text()
    session.set_policy(mask="ssn")
    with pytest.raises(Exception, match="Table export is blocked while masks are active"):
        session.export(str(tmp_path / "u.html"), what="table", author=AGENT)


def test_export_says_table_or_data_by_the_path(session, tmp_path):
    """Without `what`, a table's file is the table (an .xlsx only with table steps), as
    `sweet do -o` says, and any other file the data."""
    said = []
    session.subscribe(lambda event, data: said.append((event, data.get("what"))))
    session.export(str(tmp_path / "d.xlsx"))
    session.propose_step("title 'People'")
    session.export(str(tmp_path / "t.html"))
    session.export(str(tmp_path / "t.xlsx"))
    session.export(str(tmp_path / "d.csv"))
    assert "People" in (tmp_path / "t.html").read_text()
    assert pl.read_excel(tmp_path / "d.xlsx").height == pl.read_csv(tmp_path / "d.csv").height
    exports = [what for event, what in said if event == "export"]
    assert exports == ["data", "table", "table", "data"]


def test_a_table_that_cant_be_saved_says_why(session, tmp_path, monkeypatch):
    import nokap

    def no_chrome():
        raise nokap.ChromeNotFoundError("none")

    monkeypatch.setattr(nokap, "find_chrome", no_chrome)
    with pytest.raises(SessionError, match="needs Chrome or Chromium.*sweet install-chrome"):
        session.export(str(tmp_path / "t.png"), what="table")
    with pytest.raises(SessionError, match="needs Chrome or Chromium"):
        session.export(str(tmp_path / "t.pdf"))  # (A PDF is the table)
    with pytest.raises(SessionError, match=r"not \.odt"):
        session.export(str(tmp_path / "t.odt"), what="table")


# -----------------------------------------------------------------------------
# The command line
# -----------------------------------------------------------------------------


@pytest.fixture
def cwd(monkeypatch, tmp_path, sales_csv):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    return tmp_path


def sweet(*args, input=None):
    return CliRunner().invoke(cli.main, [str(a) for a in args], input=input)


def test_do_prints_the_table(cwd):
    steps = ("filter units > 50", "title 'Sales'", "format revenue currency USD")
    result = sweet("do", "sales.csv", *steps)
    assert result.exit_code == 0, result.output
    assert result.output.startswith("  ✓ 1 step(s) and 2 table step(s) on sales.csv: 5 rows")
    assert "Sales" in result.output and "$1,200.50" in result.output
    assert "\x1b[" not in result.output
    result = sweet("do", "sales.csv", "title 'Sales'", "--show", 2)
    assert "(the first 2 of 6 rows: --show for more)" in result.output


@pytest.mark.parametrize("suffix", [".docx", ".rtf", ".typ", ".html", ".xlsx"])
def test_do_saves_the_table(cwd, suffix):
    result = sweet("do", "sales.csv", "title 'Sales'", "-o", f"t{suffix}")
    assert result.exit_code == 0, result.output
    assert f"→ t{suffix} (the table)" in result.output
    assert (cwd / f"t{suffix}").stat().st_size > 0


def test_data_files_are_still_the_data(cwd):
    result = sweet("do", "sales.csv", "title 'Sales'", "-o", "t.csv")
    assert result.exit_code == 0, result.output
    assert pl.read_csv(cwd / "t.csv").height == 6
    result = sweet("do", "sales.csv", "title 'Sales'", "-o", "t.xlsx", "--to", "excel")
    assert result.exit_code == 0, result.output
    assert pl.read_excel(cwd / "t.xlsx").columns == SALES.columns  # (The data's)
    result = sweet("do", "sales.csv", "filter units > 50", "-o", "u.xlsx")
    assert pl.read_excel(cwd / "u.xlsx").height == 5  # (No table steps: the data)


def test_do_json(cwd):
    done = json.loads(sweet("do", "sales.csv", "title 'Sales'", "--json").stdout)
    assert (done["steps"], done["table_steps"], done["output_kind"]) == (0, 1, None)
    assert "Sales" in done["table"] and done["table_warning"] is None
    done = json.loads(sweet("do", "sales.csv", "stripe", "-o", "t.typ", "--json").stdout)
    assert done["output_kind"] == "table" and done["table"] is None
    done = json.loads(sweet("do", "sales.csv", "stripe", "-o", "t.csv", "--json").stdout)
    assert done["output_kind"] == "data"


def test_a_long_table_warns(cwd):
    pl.DataFrame({"n": range(1_200)}).write_csv(cwd / "long.csv")
    result = sweet("do", "long.csv", "title 'Long'", "-o", "t.html")
    assert result.exit_code == 0, result.output
    assert "The table has 1,200 rows: a presentation table is usually far fewer" in result.stderr


def test_do_says_which_table_step_fails(cwd):
    result = sweet("do", "sales.csv", "title 'Sales'", "hide nope")
    assert result.exit_code != 0
    assert "Step 2 of 2 (hide nope): Column(s) not found: nope" in result.output


def test_do_without_steps_lists_the_table_forms(cwd):
    result = sweet("do", "sales.csv")
    assert "Table steps:" in result.output and TABLE_FORMS["stripe"][0] in result.output


def test_run_and_compile(cwd):
    result = sweet(
        "do", "sales.csv", "filter units > 50", "title 'Sales'", "--save", "p.sweet.yaml"
    )
    assert result.exit_code == 0, result.output
    result = sweet("run", "p.sweet.yaml")
    assert result.exit_code == 0, result.output
    assert "Sales" in result.output and "1 step(s) and 1 table step(s)" in result.output
    result = sweet("run", "p.sweet.yaml", "-o", "t.rtf")
    assert result.exit_code == 0 and "→ t.rtf (the table)" in result.output
    result = sweet("compile", "p.sweet.yaml", "--to", "python", "--save-as", "t.docx")
    assert result.exit_code == 0, result.output
    assert "gridwell.Table.from_gt(table).save('t.docx')" in result.stdout.replace('"', "'")
    result = sweet("compile", "p.sweet.yaml", "--to", "r", "--save-as", "t.docx")
    assert result.exit_code == 0 and 'gtsave(table, "t.docx")' in result.stdout
    result = sweet("compile", "p.sweet.yaml", "--to", "sql", "--save-as", "t.docx")
    assert result.exit_code == 2 and "--save-as is for --to polars, python, or r" in result.output


def test_compile_r_says_what_it_cant_write(cwd):
    sweet("do", "sales.csv", "style revenue bold where region LIKE 'E%'", "--save", "p.sweet.yaml")
    result = sweet("compile", "p.sweet.yaml", "--to", "r")
    assert result.exit_code == 0, result.output
    assert "⚠ Not written in R (a comment in the script says so)" in result.stderr
    assert "# Not translated:" in result.stdout
    done = json.loads(sweet("compile", "p.sweet.yaml", "--to", "r", "--json").stdout)
    assert len(done["untranslated"]) == 1
    result = sweet("compile", "p.sweet.yaml", "--to", "r", "--save-as", "t.svg")
    assert "⚠ gt can't save a table as .svg: the Python script can" in result.stderr


def test_follow_doesnt_write_a_table(cwd):
    sweet("do", "sales.csv", "title 'Sales'", "--save", "p.sweet.yaml")
    result = sweet("run", "p.sweet.yaml", "--follow", "-o", "t.html")
    assert result.exit_code == 2 and "--follow writes a stream's rows, not a table" in result.output


def test_gt_takes_steps(cwd):
    result = sweet(
        "gt", "sales.csv", "t.html", "filter units > 50", "label revenue 'Revenue'",
        "--title", "Sales", "--fmt-currency", "revenue",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    html = (cwd / "t.html").read_text()
    assert "Sales" in html and "Revenue" in html and "$1,200.50" in html
    assert "South" not in html  # (Filtered out)
    result = sweet("gt", "sales.csv", "t.typ", "hide nope")
    assert result.exit_code != 0 and "nope" in result.output
