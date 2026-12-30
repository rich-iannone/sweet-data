"""Plugins (sweet.plugin, sweet.core.plugins): a package with an entry point adds steps,
readers, writers, `sweet compile` targets, viewer panels, and subcommands, with no change
to Sweet; `sweet plugins list` and `doctor` say what's installed and what's wrong with it;
and a pipeline names the plugins it needs, so a Sweet without them says what to install."""

import json
import runpy
import sys
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import Workspace, __version__, cli
from sweet.core import plugin_template, plugins, registry
from sweet.core.io import READERS, WRITERS
from sweet.core.panels import PANELS, PanelData, PanelView, draw, image_uri
from sweet.core.pipeline import EXPORTERS, Pipeline
from sweet.core.registry import Registry
from sweet.core.steps import STEP_TYPES, Step, StepError
from sweet.core.table_sets import SOURCES
from sweet.core.text_form import parse_step, plugin_forms, step_line

from .extras import needs_mcp

#: A plugin of each thing a plugin can add
GEO = '''
"""A plugin of each thing."""

import polars as pl

from sweet import plugin


def zscore(column):
    return (column - column.mean()) / column.std()


@plugin.step_type("zscore")
class ZScore(plugin.StepType):
    """A column as z-scores."""

    required = ("column",)
    options = ("into", "digits")
    column_params = ("column",)
    example = "zscore fare into fare_z"
    imports = ("import sweet_geo",)

    def apply(self, df, params):
        out = zscore(pl.col(params["column"]))
        if params.get("digits") is not None:
            out = out.round(params["digits"])
        return df.with_columns(out.alias(self._into(params)))

    def to_polars(self, params):
        out = f"sweet_geo.zscore(pl.col({params['column']!r}))"
        if params.get("digits") is not None:
            out += f".round({params['digits']})"
        return f"df.with_columns({out}.alias({self._into(params)!r}))"

    def to_sql(self, params, input_ref, columns):
        column, into = plugin.sql_name(params["column"]), plugin.sql_name(self._into(params))
        return (
            f"SELECT *, ({column} - AVG({column}) OVER ()) / STDDEV_SAMP({column}) OVER () "
            f"AS {into} FROM {input_ref}"
        )

    def _into(self, params):
        return params.get("into") or f"{params['column']}_z"


@plugin.reader("psv", extensions=".psv")
def read_psv(path, **options):
    """Values separated by |."""
    return pl.read_csv(path, separator="|", **options)


@plugin.writer("psv", extensions=".psv")
def write_psv(df, path):
    df.write_csv(path, separator="|")


@plugin.exporter("steps-list")
def steps_list(pipeline):
    return "".join(f"- {step.label}\\n" for step in pipeline.active_steps)


@plugin.panel("spread", title="Spread")
def spread(data):
    """The column's range."""
    values = data.collect()[data.column]
    return f"{data.column}: {values.min()} to {values.max()}"
'''


def sweet(*args, input=None):
    return CliRunner().invoke(cli.main, [str(a) for a in args], input=input)


def installed():
    """The installed plugins (not those that come with Sweet)."""
    return [p for p in plugins.plugins() if not p.builtin]


#: What `sweet plugins list` says of the plugins that come with Sweet
BUILTINS_LISTED = (
    "  ✓ huggingface (built in)\n"
    "      sources: hf\n"
    "  ✓ kaggle (built in)\n"
    "      sources: kaggle\n"
)


@pytest.fixture
def geo(install_plugin):
    return install_plugin("sweet-geo", {"sweet_geo/__init__.py": GEO}, requires=["polars"])


@pytest.fixture
def fares(tmp_path):
    path = tmp_path / "fares.csv"
    pl.DataFrame({"fare": [1.0, 2.0, 3.0], "who": ["a", "b", "c"]}).write_csv(path)
    return path


# -----------------------------------------------------------------------------
# What a plugin adds
# -----------------------------------------------------------------------------


def test_a_plugin_adds_a_step_a_reader_a_writer_a_target_and_a_panel(geo):
    (geo_plugin,) = installed()
    assert geo_plugin.loaded and (geo_plugin.dist, geo_plugin.version) == ("sweet-geo", "0.1.0")
    assert geo_plugin.adds() == {
        "steps": ["zscore"],
        "readers": ["psv"],
        "writers": ["psv"],
        "exporters": ["steps-list"],
        "panels": ["spread"],
    }
    for reg, name in [(STEP_TYPES, "zscore"), (READERS, "psv"), (WRITERS, "psv"),
                      (EXPORTERS, "steps-list"), (PANELS, "spread")]:  # fmt: skip
        assert name in reg and reg.owner(name) == "geo"
    assert PANELS.get("spread").description == "The column's range."
    # (Sweet's own are still Sweet's)
    assert READERS.owner("csv") is None and STEP_TYPES.owner("filter") is None


TICKS = '''
from sweet import plugin


class Ticks(plugin.StreamSource):
    kind = "tick"

    def __init__(self, url, format="auto"):
        super().__init__(format)
        self.url = url

    async def batches(self):
        for i in range(2):
            yield [{"n": i, "url": self.url}]


@plugin.stream_source("tick")
def ticks(url, format="auto"):
    return Ticks(url, format)
'''


def test_a_plugins_stream_source(install_plugin, tmp_path):
    import asyncio

    from sweet.core.stream import is_stream_target, stream_source

    install_plugin("sweet-ticks", {"sweet_ticks/__init__.py": TICKS})
    assert is_stream_target("tick://here") and not is_stream_target("tock://here")
    source = stream_source("tick://here")

    async def read():
        return [rows async for rows in source.batches()]

    assert asyncio.run(read()) == [[{"n": 0, "url": "tick://here"}], [{"n": 1, "url": "tick://here"}]]
    assert source.source == {"stream": "tick", "format": "auto"}
    assert plugins.get("ticks").adds() == {"stream sources": ["tick"]}
    # (`sweet run --follow` runs a pipeline on it)
    saved = tmp_path / "p.sweet.yaml"
    saved.write_text("version: 2\nsteps:\n- do: filter n > 0\n")
    result = sweet("run", saved, "--follow", "-i", "tick://here")
    assert result.exit_code == 0, result.output
    assert [json.loads(line)["n"] for line in result.output.splitlines()] == [1]


GREET = '''
import click

from sweet import plugin


@plugin.command
@click.command()
@click.argument("name")
@click.option("--loud", is_flag=True, help="In capitals")
def greet(name, loud):
    """Say hello to NAME."""
    text = f"Hello, {name}!"
    click.echo(text.upper() if loud else text)


@plugin.command
@click.group(name="geo-tools")
def tools():
    """The plugin's other commands."""


@tools.command()
def where():
    click.echo("here")
'''


def test_a_plugins_commands(install_plugin):
    site = install_plugin("sweet-greet", {"sweet_greet/__init__.py": GREET})
    result = sweet("greet", "Ann", "--loud")
    assert result.exit_code == 0 and result.output == "HELLO, ANN!\n"
    assert sweet("geo-tools", "where").output == "here\n"
    assert "--loud  In capitals" in sweet("greet", "--help").output
    listed = sweet("--help").output.split("Commands:")[1].splitlines()
    assert "  greet            Say hello to NAME." in listed
    assert any(line.split()[0] == "geo-tools" for line in listed if line.strip())
    assert plugins.get("greet").adds() == {"commands": ["greet", "geo-tools"]}
    assert "      commands: greet, geo-tools\n" in sweet("plugins", "list").output
    # (Sweet's own still come first, and a word that's no command is still a file to open)
    assert sweet("peek", "--help").exit_code == 0
    assert sweet("nope").output == "Error: There's no command nope (sweet --help lists them)\n"
    sys.path.remove(str(site))  # (Uninstalled: its commands go with it)
    sys.modules.pop("sweet_greet", None)
    plugins.reset()
    result = sweet("greet", "Ann")
    assert result.exit_code == 2 and "no command greet" in result.output
    assert "greet" not in cli.CLI_COMMANDS


def test_a_plugins_command_names():
    import click

    from sweet import plugin

    with pytest.raises(TypeError, match="goes on a click command"):
        plugin.command(lambda: None)
    with pytest.raises(ValueError, match="one of Sweet's own commands"):
        plugin.command(click.Command("peek"))
    with pytest.raises(ValueError, match="a lowercase word"):
        plugin.command(click.Command("Geo Code"))
    assert "Geo Code" not in cli.CLI_COMMANDS and "peek" not in cli.CLI_COMMANDS


def test_a_plugins_step_reads_runs_and_writes_its_line(geo):
    step = parse_step("zscore fare into fare_z digits 2")
    assert (step.kind, step.params) == ("zscore", {"column": "fare", "into": "fare_z", "digits": 2})
    assert step_line(step) == "zscore fare into fare_z digits 2"
    assert step_line(parse_step('zscore "fare amount"')) == 'zscore "fare amount"'
    out = step.apply(pl.DataFrame({"fare": [1.0, 2.0, 3.0]}))
    assert out["fare_z"].to_list() == [-1.0, 0.0, 1.0]
    with pytest.raises(StepError, match="'into' is given twice"):
        parse_step("zscore fare into a into b")
    with pytest.raises(StepError, match='expected "into" or "digits", not "onto a"'):
        parse_step("zscore fare onto a")
    assert plugin_forms() == {
        "zscore": ("zscore column [into value] [digits value]", "zscore fare into fare_z")
    }


def test_an_unknown_step_names_the_plugins_steps(geo):
    with pytest.raises(StepError) as e:
        parse_step("zscor fare")
    assert "Did you mean zscore?" in str(e.value) and "from plugins: zscore" in str(e.value)
    assert "`sweet plugins list`" in str(e.value)


def test_a_pipeline_of_a_plugins_steps_names_it_and_compiles(geo, fares, tmp_path):
    ws = Workspace().load(fares)
    ws.do("zscore fare into fare_z")
    pipeline = ws.pipeline()
    data = pipeline.to_dict()
    assert data["requires"] == {"sweet-geo": ">=0.1.0"}
    saved = pipeline.save(tmp_path / "z.sweet.yaml")
    script = Pipeline.load(saved).to_polars_script()
    assert "import sweet_geo" in script and "sweet_geo.zscore(pl.col('fare'))" in script
    # (The script runs, where the plugin's installed)
    out = tmp_path / "out.csv"
    (tmp_path / "z.py").write_text(script + f"\ndf.write_csv({str(out)!r})\n")
    runpy.run_path(str(tmp_path / "z.py"))
    assert pl.read_csv(out)["fare_z"].to_list() == [-1.0, 0.0, 1.0]
    result = sweet("compile", saved, "--to", "sql")
    assert result.exit_code == 0, result.output
    assert "STDDEV_SAMP" in result.output


def test_a_plugins_reader_and_writer(geo, tmp_path):
    path = tmp_path / "a.psv"
    path.write_text("a|b\n1|x\n2|y\n")
    ws = Workspace().load(path)
    assert ws.df.columns == ["a", "b"]
    # (A script reads it by calling the plugin's reader, importing its module)
    script = ws.pipeline().to_polars_script()
    assert "import sweet_geo" in script
    assert f"sweet_geo.read_psv({json.dumps(str(path))})" in script
    assert ws.pipeline().to_dict()["requires"] == {"sweet-geo": ">=0.1.0"}
    WRITERS.get("psv").write(ws.df, tmp_path / "b.psv")
    assert (tmp_path / "b.psv").read_text().startswith("a|b\n")
    # (`sweet export` writes a file of its extension with it)
    result = sweet("export", path, tmp_path / "c.psv")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "c.psv").read_text() == "a|b\n1|x\n2|y\n"


def test_a_plugins_compile_target(geo, fares, tmp_path):
    saved = tmp_path / "z.sweet.yaml"
    result = sweet("do", fares, "zscore fare", "--save", saved)
    assert result.exit_code == 0, result.output
    result = sweet("compile", saved, "--to", "steps-list")
    assert result.exit_code == 0, result.output
    assert result.output == "- zscore fare\n"
    result = sweet("compile", saved, "--to", "nope")
    assert result.exit_code == 2 and "steps-list" in result.output
    assert "steps-list" in sweet("compile", "--help").output


def test_a_target_that_fails_names_its_plugin(install_plugin, fares, tmp_path):
    code = (
        "from sweet import plugin\n\n"
        "@plugin.exporter('broken')\ndef broken(pipeline):\n    raise RuntimeError('oops')\n\n"
        "@plugin.exporter('bytes')\ndef as_bytes(pipeline):\n    return b'no'\n"
    )
    install_plugin("sweet-bad", {"sweet_bad/__init__.py": code})
    saved = tmp_path / "p.sweet.yaml"
    Workspace().load(fares).pipeline().save(saved)
    result = sweet("compile", saved, "--to", "broken")
    assert result.exit_code == 2
    assert "The broken target (the plugin bad's) failed: oops" in result.output
    result = sweet("compile", saved, "--to", "bytes")
    assert result.exit_code == 2 and "gave a bytes, not text" in result.output


def test_sweet_do_lists_the_plugins_steps(geo):
    result = sweet("do", "--help")
    assert result.exit_code == 0
    usage = sweet("do", "x.csv")  # (No steps: the usage, with the plugins' steps)
    assert "zscore column [into value] [digits value]" in usage.output


@needs_mcp
def test_mcp_propose_step_lists_the_plugins_steps(geo):
    import asyncio

    from sweet.core.session import Session
    from sweet.session.mcp import TOOLS, LocalBackend, SweetMCP, headless_policy

    backend = LocalBackend(Session(policy=headless_policy()), "agent:claude")
    tools = asyncio.run(SweetMCP(backend).list_tools())
    (propose,) = [t for t in tools if t.name == "propose_step"]
    assert propose.description.endswith(
        "Plugins' steps: zscore column [into value] [digits value]. "
        "Examples: zscore fare into fare_z."
    )
    # (The catalog the docs read is Sweet's own)
    assert "zscore" not in next(t for t in TOOLS if t.name == "propose_step").description


# -----------------------------------------------------------------------------
# Governance
# -----------------------------------------------------------------------------

#: A step that writes a column over another, which Sweet can't see it does
COPY = '''
import polars as pl
from sweet import plugin


@plugin.step_type("copy")
class Copy(plugin.StepType):
    required = ("column",)
    options = ("to",)
    column_params = ("column", "to")

    def apply(self, df, params):
        return df.with_columns(pl.col(params["column"]).alias(params["to"]))
'''

SSNS = ["123-45-6789", "987-65-4321"]


@pytest.fixture
def people(tmp_path):
    from sweet.core.session import Session

    path = tmp_path / "people.csv"
    pl.DataFrame({"id": [1, 2], "name": ["Ann", "Bo"], "ssn": SSNS}).write_csv(path)
    session = Session()
    session.open(str(path))
    return session


def test_an_agents_plugin_step_is_a_proposal(geo, people):
    people.set_policy(mode="propose")
    out = people.propose_step("zscore id into id_z", author="agent:claude")
    assert out["status"] == "proposed" and "id_z" not in people.workspace.df.columns
    people.workspace.accept(out["proposal"])
    assert people.workspace.steps()[-1].author == "agent:claude"


def test_a_plugins_step_of_a_masked_column_masks_its_result(install_plugin, people):
    install_plugin("sweet-copy", {"sweet_copy/__init__.py": COPY})
    people.set_policy(mask="ssn", mode="auto")
    people.propose_step("copy id to id2", author="agent:claude")
    assert "id2" not in people.policy.masks  # (It names no masked column)
    out = people.propose_step("copy ssn to name", author="agent:claude")
    seen = json.dumps([out, people.view(author="agent:claude")], default=str)
    assert not any(ssn in seen for ssn in SSNS)
    assert people.policy.masks["name"].reason == "derived from a masked column"
    # (Each column after it: which it wrote, and with what, is the plugin's own)
    assert {"id", "id2", "name"} <= set(people.policy.masks)


# -----------------------------------------------------------------------------
# The decorators' checks
# -----------------------------------------------------------------------------


def test_a_plugins_names_cant_be_sweets_own():
    from sweet import plugin

    with pytest.raises(ValueError, match="one of Sweet's own steps"):
        plugin.step_type("filter")
    with pytest.raises(ValueError, match="a lowercase word"):
        plugin.step_type("Z Score")
    with pytest.raises(ValueError, match="one of `sweet compile`'s own targets"):
        plugin.exporter("sql")
    with pytest.raises(ValueError, match="follows one of sheet, column, cell"):
        plugin.panel("p", follows="row")

    class Bad(plugin.StepType):
        required = ("column",)
        column_params = ("col",)

    with pytest.raises(ValueError, match="column_params that aren't its params: col"):
        plugin.step_type("bad_one")(Bad)
    assert "bad_one" not in STEP_TYPES
    with pytest.raises(TypeError, match="plugin.StepType subclass"):
        plugin.step_type("bad_two")(object)


def test_sweets_own_registrations_while_a_plugin_loads_are_sweets():
    reg: Registry[int] = Registry("test thing")
    registry.loading = "geo"
    try:
        exec("reg.register('ours', 1)", {"__name__": "sweet.core.stream", "reg": reg})
        exec("reg.register('theirs', 2)", {"__name__": "sweet_geo", "reg": reg})
    finally:
        registry.loading = None
    assert reg.owner("ours") is None and reg.owner("theirs") == "geo"


def test_a_plugin_replacing_a_name_puts_it_back_when_taken_away():
    reg: Registry[int] = Registry("test thing")
    reg.register("csv", 1)
    reg.register("csv", 2, replace=True, owner="geo")
    assert reg.get("csv") == 2 and reg.owner("csv") == "geo"
    assert reg.unregister_owner("geo") == ["csv"]
    assert reg.get("csv") == 1 and reg.owner("csv") is None


# -----------------------------------------------------------------------------
# Panels
# -----------------------------------------------------------------------------


def test_drawing_a_panel_says_why_it_failed():
    from sweet.core.panels import Panel

    data = PanelData(pl.DataFrame({"a": [1]}), column="a")

    def panel(fn):
        return Panel("p", "P", fn)

    assert draw(panel(lambda d: "a"), data) == (PanelView(text="a"), "")
    assert draw(panel(lambda d: None), data) == (PanelView(), "")
    assert draw(panel(lambda d: 1 / 0), data)[1] == "ZeroDivisionError: division by zero"
    assert draw(panel(lambda d: 3), data)[1] == "It drew a int, not text or a PanelView"
    assert draw(panel(lambda d: PanelView(png=b"GIF89a")), data)[1] == (
        "It drew an image that isn't a PNG"
    )
    assert draw(panel(lambda d: PanelView(svg=b"<svg/>")), data)[1] == (
        "Its SVG is a bytes, not a string"
    )


def test_a_panels_image_as_a_data_uri():
    assert image_uri(PanelView(text="a")) is None
    assert image_uri(PanelView(svg="<svg/>")) == "data:image/svg+xml;base64,PHN2Zy8+"
    assert image_uri(PanelView(png=b"\x89PNG\r\n\x1a\n")).startswith("data:image/png;base64,")


def test_a_lazy_sheets_panel_data_collects():
    data = PanelData(pl.LazyFrame({"a": [1, 2]}))
    assert data.collect()["a"].to_list() == [1, 2]


# -----------------------------------------------------------------------------
# `sweet plugins list`
# -----------------------------------------------------------------------------


def test_plugins_list_says_what_each_adds(geo, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    result = sweet("plugins", "list")
    assert result.exit_code == 0
    assert result.output == (
        "  ✓ geo (sweet-geo 0.1.0)\n"
        "      steps: zscore · readers: psv · writers: psv · exporters: steps-list · "
        "panels: spread\n" + BUILTINS_LISTED
    )
    # (Wrapped to the terminal, between names)
    monkeypatch.setenv("COLUMNS", "60")
    assert sweet("plugins", "list").output.splitlines()[1:3] == [
        "      steps: zscore · readers: psv · writers: psv ·",
        "        exporters: steps-list · panels: spread",
    ]
    out = json.loads(sweet("plugins", "list", "--json").output)
    assert out["enabled"] is True
    entry, *builtins = out["plugins"]
    assert entry["name"] == "geo" and entry["state"] == "loaded" and "builtin" not in entry
    assert entry["package"] == "sweet-geo" and entry["adds"]["steps"] == ["zscore"]
    assert [(b["name"], b["builtin"], b["package"]) for b in builtins] == [
        ("huggingface", True, "sweet-data"), ("kaggle", True, "sweet-data")
    ]  # fmt: skip


def test_plugins_list_without_plugins():
    plugins.reset()
    result = sweet("plugins", "list")
    assert result.exit_code == 0
    assert result.output == BUILTINS_LISTED + (
        "  No other plugins are installed. `sweet plugins new NAME` starts one.\n"
    )


def test_sweet_plugins_0_loads_none(geo, monkeypatch, fares):
    monkeypatch.setenv("SWEET_PLUGINS", "0")
    plugins.reset()
    assert "zscore" not in STEP_TYPES
    result = sweet("plugins", "list")
    assert "Plugins are off (SWEET_PLUGINS=0)" in result.output
    assert "○ geo (sweet-geo 0.1.0): off" in result.output
    # (Sweet's own still load)
    assert BUILTINS_LISTED in result.output and "hf" in SOURCES
    with pytest.raises(StepError, match=r"needs the plugin geo \(sweet-geo\), and plugins are off"):
        Pipeline.from_dict({"requires": {"sweet-geo": ">=0.1"}, "steps": []})


# -----------------------------------------------------------------------------
# A pipeline's `requires:`
# -----------------------------------------------------------------------------


def test_a_pipeline_needing_a_missing_plugin_says_what_to_install(fares, tmp_path):
    plugins.reset()
    saved = tmp_path / "z.sweet.yaml"
    saved.write_text(
        "version: 2\nrequires:\n  sweet-nowhere: '>=0.2'\n"
        f"source:\n  path: {fares}\nsteps:\n- do: nowhere fare\n"
    )
    result = sweet("run", saved)
    assert result.exit_code == 2
    assert "The pipeline needs sweet-nowhere>=0.2, which isn't installed here" in result.output
    assert "pip install 'sweet-nowhere>=0.2'" in result.output


def test_requires_checks_the_versions(geo):
    Pipeline.from_dict({"requires": {"sweet-geo": "0.1"}, "steps": []})  # (At least 0.1)
    Pipeline.from_dict({"requires": {"sweet-geo": "*", "polars": None}, "steps": []})
    with pytest.raises(StepError, match=r"needs sweet-geo>=0.2, which isn't installed"):
        Pipeline.from_dict({"requires": {"sweet-geo": ">=0.2"}, "steps": []})
    with pytest.raises(StepError, match="isn't a version range"):
        Pipeline.from_dict({"requires": {"sweet-geo": "soon"}, "steps": []})
    with pytest.raises(StepError, match="maps each package it needs"):
        Pipeline.from_dict({"requires": ["sweet-geo"], "steps": []})
    # (A development build of Sweet is the release it leads up to)
    Pipeline.from_dict({"requires": {"sweet-data": f">={__version__.split('.dev')[0]}"}})


def test_a_pipelines_given_requires_are_kept(geo):
    pipeline = Pipeline.from_dict({"requires": {"duckdb": ">=1.0"}, "steps": ["zscore fare"]})
    assert pipeline.to_dict()["requires"] == {"sweet-geo": ">=0.1.0", "duckdb": ">=1.0"}


# -----------------------------------------------------------------------------
# `sweet plugins doctor`
# -----------------------------------------------------------------------------


def test_doctor_says_a_good_plugin_has_no_problems(geo):
    result = sweet("plugins", "doctor")
    assert result.exit_code == 0, result.output
    assert result.output.startswith("  ✓ geo (sweet-geo 0.1.0)\n")
    assert result.output.endswith("\n  No problems\n")


def test_doctor_on_broken_plugins(install_plugin, tmp_path):
    install_plugin(
        "sweet-needy",
        {"sweet_needy/__init__.py": "import not_a_real_package\n"},
        requires=["not-a-real-package>=1.0"],
    )
    install_plugin("sweet-typo", {"sweet_typo/__init__.py": "def broken(:\n"})
    install_plugin(
        "sweet-clash",
        {"sweet_clash/__init__.py": (
            "from sweet import plugin\n\n"
            "@plugin.panel('fine')\ndef fine(data):\n    return ''\n\n"
            "@plugin.reader('csv', extensions='.csv')\ndef read(path):\n    return None\n"
        )},
    )  # fmt: skip
    install_plugin(
        "sweet-future",
        {"sweet_future/__init__.py": "raise SystemExit('never imported')\n"},
        requires=["sweet-data>=99"],
    )
    found = {p.name: p for p in installed()}
    assert all(p.state == "failed" for p in found.values())
    # (What one registered before it failed is taken back)
    assert "fine" not in PANELS
    result = sweet("plugins", "doctor")
    assert result.exit_code == 1
    out = result.output
    assert "✗ needy (sweet-needy 0.1.0)" in out
    assert "✗ It didn't load: ModuleNotFoundError: No module named 'not_a_real_package'" in out
    assert "→ Install what it needs: pip install 'not-a-real-package>=1.0'" in out
    assert "✗ It needs not-a-real-package>=1.0, which isn't installed" in out
    typo = str(tmp_path / "site-packages" / "sweet_typo" / "__init__.py")
    assert f"✗ It didn't load: SyntaxError: invalid syntax (at {typo}:1)" in out
    assert "→ It's a bug in sweet-typo: tell its author" in out
    assert "reader 'csv' is already registered" in out
    assert "→ The name is one of Sweet's own: the plugin has to call it something else" in out
    assert f"It needs sweet-data>=99, and this is {__version__}" in out
    assert "\n  5 problems\n" in out
    report = json.loads(sweet("plugins", "doctor", "--json").output)
    assert report["problems"] == 5
    assert {p["name"]: len(p["problems"]) for p in report["plugins"] if not p.get("builtin")} == {
        "clash": 1, "future": 1, "needy": 2, "typo": 1
    }  # fmt: skip
    # (The list says why each didn't load too)
    listed = sweet("plugins", "list").output
    assert "✗ future (sweet-future 0.1.0): didn't load" in listed
    assert "→ pip install 'sweet-data>=99'" in listed


def test_two_plugins_of_one_name(install_plugin):
    code = "from sweet import plugin\n\n@plugin.panel('{0}')\ndef p(data):\n    return ''\n"
    install_plugin("sweet-one", {"sweet_one/__init__.py": code.format("one")},
                   entry_points={"same": "sweet_one"})  # fmt: skip
    install_plugin("sweet-two", {"sweet_two/__init__.py": code.format("two")},
                   entry_points={"same": "sweet_two"})  # fmt: skip
    found = installed()
    assert [p.state for p in found] == ["loaded", "failed"]
    assert found[1].error == "Another plugin is called 'same' too"
    assert found[1].hint == "Uninstall one of them"


def test_doctor_notes_what_may_break(install_plugin):
    code = '''
from sweet import plugin
from sweet.core import stats


@plugin.step_type("halve")
class Halve(plugin.StepType):
    required = ("column",)
    column_params = ("column",)
    example = "halve [fare]"

    def apply(self, df, params):
        return df


@plugin.step_type("nothing")
class Nothing(plugin.StepType):
    pass
'''
    install_plugin("sweet-iffy", {"sweet_iffy/__init__.py": code})
    install_plugin("sweet-empty", {"sweet_empty/__init__.py": "x = 1\n"})
    result = sweet("plugins", "doctor")
    assert result.exit_code == 1
    out = result.output
    assert "· It uses Sweet's insides (sweet.core.stats), not only sweet.plugin" in out
    assert "· Its step type 'halve' has no Polars code (to_polars())" in out
    assert "✗ Its step type 'halve' has an example that doesn't read" in out
    assert "Write it like: halve [fare]" not in out  # (That's the example that doesn't read)
    assert "✗ Its step type 'nothing' has no apply(), so it can't run" in out
    assert "✗ It adds nothing: importing sweet_empty registered no step type" in out


def test_doctor_checks_a_pipeline(geo, tmp_path):
    saved = tmp_path / "p.sweet.yaml"
    saved.write_text(
        "version: 2\nrequires:\n  sweet-geo: '>=0.1'\n  sweet-gone: '>=1'\n"
        "steps:\n- do: zscore fare\n- do: buffer geom 10\n"
    )
    result = sweet("plugins", "doctor", saved)
    assert result.exit_code == 1
    assert f"  ✗ {saved}\n" in result.output
    assert "✗ The pipeline needs sweet-gone>=1, which isn't installed here" in result.output
    assert "✗ Step 2 is a 'buffer' step, which neither Sweet nor an installed plugin has" in (
        result.output
    )
    assert "\n  2 problems\n" in result.output
    report = json.loads(sweet("plugins", "doctor", saved, "--json").output)
    assert report["pipeline"]["path"] == str(saved) and len(report["pipeline"]["problems"]) == 2
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    result = sweet("plugins", "doctor", tmp_path / "list.yaml")
    assert result.exit_code == 2 and "isn't a pipeline" in result.output


# -----------------------------------------------------------------------------
# `sweet plugins new`: the template
# -----------------------------------------------------------------------------


def test_plugin_names():
    assert plugin_template.names("sweet-geo") == ("sweet-geo", "sweet_geo", "geo")
    assert plugin_template.names("Sweet.Maps_2") == ("Sweet.Maps_2", "sweet_maps_2", "maps_2")
    assert plugin_template.names("mapping") == ("mapping", "mapping", "mapping")
    with pytest.raises(ValueError, match="can't be a package's name"):
        plugin_template.names("-geo")


def test_the_templates_sweet_floor():
    floor = plugin_template._floor
    assert (floor("0.31.2"), floor("1.0"), floor("0.32.dev4+g12")) == (
        ">=0.31", ">=1.0", ">=0.32.dev0"
    )
    assert floor("0+unknown") == floor("nonsense") == ""


def test_a_new_plugin_installs_loads_and_passes_its_tests(install_plugin, tmp_path, monkeypatch):
    folder = tmp_path / "sweet-geo"
    result = sweet("plugins", "new", "sweet-geo", "--dir", folder)
    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"  ✓ The plugin geo (sweet-geo) is in {folder}\n")
    made = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    assert made == ["README.md", "pyproject.toml", "src/sweet_geo/__init__.py",
                    "tests/test_sweet_geo.py"]  # fmt: skip
    pyproject = (folder / "pyproject.toml").read_text()
    assert '[project.entry-points."sweet.plugins"]\ngeo = "sweet_geo"' in pyproject
    floor = plugin_template._floor(__version__)
    assert f'dependencies = ["sweet-data{floor}"]' in pyproject
    # (Installed, as `pip install -e` would)
    source = (folder / "src" / "sweet_geo" / "__init__.py").read_text()
    install_plugin("sweet-geo", {"sweet_geo/__init__.py": source},
                   requires=[f"sweet-data{floor}"])  # fmt: skip
    (geo_plugin,) = installed()
    assert geo_plugin.loaded, geo_plugin.error
    assert geo_plugin.adds() == {
        "steps": ["zscore"], "readers": ["psv"], "exporters": ["markdown"], "panels": ["spread"]
    }  # fmt: skip
    doctor = sweet("plugins", "doctor")
    geo_says = doctor.output.split("  ✓ huggingface")[0]
    assert doctor.exit_code == 0 and "\n      · " not in geo_says, doctor.output
    # (Its tests pass)
    tests = runpy.run_path(str(folder / "tests" / "test_sweet_geo.py"))
    for name, test in tests.items():
        if name.startswith("test_"):
            test(tmp_path) if name == "test_psv" else test()
    assert sweet("plugins", "new", "sweet-geo", "--dir", folder).exit_code == 2  # (Not empty)


def test_the_templates_panel_and_target(install_plugin, tmp_path):
    files = plugin_template.files("sweet-geo", __version__)
    install_plugin("sweet-geo", {"sweet_geo/__init__.py": files["src/sweet_geo/__init__.py"]})
    view, error = draw(PANELS.get("spread"), PanelData(pl.DataFrame({"x": [1, 5]}), column="x"))
    assert not error and view.text.startswith("x\n\n   min  1") and view.svg.startswith("<svg")
    assert draw(PANELS.get("spread"), PanelData(pl.DataFrame({"s": ["a"]}), column="s"))[0].text == (
        "s is String, not numbers"
    )
    ws = Workspace().load_df(pl.DataFrame({"fare": [1.0, 2.0]}))
    ws.do("zscore fare")
    saved = ws.pipeline().save(tmp_path / "z.sweet.yaml")
    result = sweet("compile", saved, "--to", "markdown")
    assert result.exit_code == 0 and "1. `zscore fare`" in result.output
    sql = sweet("compile", saved, "--to", "sql")
    assert sql.exit_code == 0 and "STDDEV_SAMP" in sql.output


def test_the_module_is_imported_once_per_load(geo):
    assert "zscore" in STEP_TYPES and "sweet_geo" in sys.modules
    plugins.reset()
    assert "sweet_geo" not in sys.modules and "zscore" not in STEP_TYPES._items
    assert "zscore" in STEP_TYPES  # (Read again: found and loaded again)
    assert Step("zscore", {"column": "a"}).label == "zscore a"


def test_a_plugin_named_by_a_function_is_called(install_plugin):
    code = (
        "from sweet import plugin\n\n"
        "def register():\n"
        "    plugin.panel('later')(lambda data: 'hi')\n"
    )
    install_plugin("sweet-late", {"sweet_late/__init__.py": code},
                   entry_points={"late": "sweet_late:register"})  # fmt: skip
    assert "later" in PANELS and PANELS.owner("later") == "late"


def test_where_a_path_is_in_the_failures_message(install_plugin, tmp_path):
    install_plugin("sweet-oops", {"sweet_oops/__init__.py": "x = 1\nraise ValueError('no')\n"})
    (oops,) = plugins.failed()
    assert oops.error == "ValueError: no"
    assert Path(oops.where.rsplit(":", 1)[0]).name == "__init__.py"
    assert oops.where.endswith(":2")


def test_an_installed_plugin_in_a_new_sweet(geo, fares, tmp_path):
    """In a Sweet of its own (a new process), as after `pip install`: the plugin's step runs
    from the command line, and without the plugin, the pipeline says what to install."""
    import os
    import subprocess

    saved = tmp_path / "z.sweet.yaml"
    env = {**os.environ, "PYTHONPATH": str(geo), "SWEET_PLUGINS": "1"}

    def run(*args, env=env):
        return subprocess.run(
            [sys.executable, "-m", "sweet", *map(str, args)],
            capture_output=True, text=True, env=env, timeout=120,
        )  # fmt: skip

    made = run("do", fares, "zscore fare into fare_z", "--save", saved)
    assert made.returncode == 0, made.stderr
    assert 'requires:\n  sweet-geo: ">=0.1.0"' in saved.read_text()
    ran = run("run", saved, "--json")
    assert ran.returncode == 0, ran.stderr
    assert "fare_z" in ran.stdout
    without = run("run", saved, env={**os.environ, "PYTHONPATH": ""})
    assert without.returncode == 2
    assert "pip install 'sweet-geo>=0.1.0'" in without.stdout + without.stderr
