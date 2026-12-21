"""Tests of sweet-whittaker's step (`gam`) and its panel (Smooths)."""

import polars as pl
import pytest

wk = pytest.importorskip("whittaker")
pytest.importorskip("vl_convert")

import sweet_whittaker  # noqa: E402
from sweet import Workspace, plugin  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"
SEASONS = "gam 'co2 ~ s(t) + s(month, bs=\"cc\")'"


@pytest.fixture(scope="module")
def co2():
    return pl.DataFrame(wk.load_dataset("co2"))


def results(data, line):
    ws = Workspace().load_df(data)
    ws.do(line)
    return ws


def test_gam_is_whittakers_partial_effects(co2):
    ws = results(co2, SEASONS + " points 50")
    model = wk.GAM('co2 ~ s(t) + s(month, bs="cc")').fit(co2)
    t, month = model.partial_dependence(n_points=50)
    df = ws.df
    assert df.schema == pl.Schema(sweet_whittaker.SCHEMA)
    assert df["term"].unique(maintain_order=True).to_list() == ["s(t)", "s(month, bs='cc')"]
    assert df.filter(pl.col("term") == "s(t)")["effect"].to_list() == pytest.approx(
        list(t.effect)
    )
    seasons = df.filter(pl.col("variable") == "month")
    assert seasons["x"].to_list() == pytest.approx(list(month.x["month"]))
    assert seasons["edf"][0] == pytest.approx(month.edf)
    assert df["x2"].is_null().all()
    assert ws.pipeline().steps[0].label == SEASONS + " points 50"


def test_a_2d_smooth_is_a_grid(co2):
    df = results(co2, "gam 'co2 ~ te(t, month)'").df
    model = wk.GAM("co2 ~ te(t, month)").fit(co2)
    (grid,) = model.partial_dependence(n_points=100)
    assert df.height == 225 and df["variable2"].unique().to_list() == ["month"]
    # (The first variable's values outer, as Whittaker evaluates them)
    assert df["x"][:15].n_unique() == 1 and df["x2"][:15].to_list() == pytest.approx(
        list(grid.x["month"])
    )
    assert df["effect"].to_list() == pytest.approx(list(grid.effect))


def test_gams_options(co2):
    counts = pl.DataFrame({"x": [float(i) for i in range(60)],
                           "n": [int(3 + 2 * (i % 7 == 0)) for i in range(60)]})  # fmt: skip
    df = results(counts, "gam 'n ~ s(x, k=5)' family Poisson method REML points 10").df
    assert df.height == 10
    with pytest.raises(plugin.StepError, match="Whittaker has no family 'nope': it has beta"):
        results(counts, "gam 'n ~ s(x)' family nope")
    with pytest.raises(plugin.StepError, match="needs settings a line can't give"):
        results(counts, "gam 'n ~ s(x)' family multinomial")
    with pytest.raises(plugin.StepError, match="The method is one of GCV, REML, ML"):
        results(counts, "gam 'n ~ s(x)' method fast")
    with pytest.raises(plugin.StepError, match="in quotes: 'y ~ s\\(x\\)'"):
        results(counts, "gam n")


def test_the_step_says_its_columns(co2):
    assert sweet_whittaker.Gam.makes_sheet
    empty = sweet_whittaker.Gam().apply(co2.clear(), {"formula": "co2 ~ s(t)"})
    assert empty.schema == pl.Schema(sweet_whittaker.SCHEMA)


def test_a_scripts_code_does_the_same(co2):
    ws = results(co2, SEASONS + " family gaussian method REML points 20")
    script = ws.pipeline().to_polars_script().replace("df = ...  # input DataFrame", "")
    assert "import whittaker as wk" in script and "import sweet_whittaker" in script
    assert "family=wk.Gaussian()" in script
    scope = {"df": co2.lazy()}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].equals(ws.df)


def test_the_panel_draws_the_smooths(co2):
    effects = results(co2, SEASONS).df
    view = sweet_whittaker.smooths(plugin.PanelData(effects))
    assert view.png.startswith(PNG)
    assert view.text.startswith("Smooth terms' partial effects (on the link scale)")
    assert "s(month, bs='cc')  7.12  <0.001" in view.text
    row = effects.filter(pl.col("term") == "s(t)").row(0, named=True)
    marked = sweet_whittaker.smooths(plugin.PanelData(effects, row=row))
    assert "s(t) at t = 1958: " in marked.text


def test_the_panel_draws_a_grid(co2):
    effects = results(co2, "gam 'co2 ~ te(t, month)'").df
    view = sweet_whittaker.smooths(plugin.PanelData(effects, row=effects.row(16, named=True)))
    assert view.png.startswith(PNG)
    assert "te(t, month) at t = 1960.99, month = 1.79: " in view.text


def test_the_panel_of_other_data_says_how_to_make_results(co2):
    assert "gam 'y ~ s(x) + s(z)'" in sweet_whittaker.smooths(plugin.PanelData(co2))
