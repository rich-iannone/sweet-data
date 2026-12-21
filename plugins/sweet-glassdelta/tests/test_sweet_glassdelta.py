"""Tests of sweet-glassdelta's step (`meta`) and its panel (Meta-analysis)."""

import math

import polars as pl
import pytest

gd = pytest.importorskip("glassdelta")
pytest.importorskip("vl_convert")

import sweet_glassdelta  # noqa: E402
from sweet import Workspace, plugin  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"
LINE = "meta RR tpos, tneg, cpos, cneg labels author"


@pytest.fixture(scope="module")
def bcg():
    """The 13 trials of the BCG vaccine, glassdelta's example."""
    return gd.dat_bcg(backend="polars")


def results(data, line=LINE):
    ws = Workspace().load_df(data)
    ws.do(line)
    return ws


def test_meta_is_glassdeltas_meta_analysis(bcg):
    ws = results(bcg)
    effects = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg",
                             labels="author")  # fmt: skip
    assert ws.df.equals(sweet_glassdelta.table(gd.meta(effects)))
    assert ws.df.schema == pl.Schema(sweet_glassdelta.SCHEMA)
    assert ws.pipeline().steps[0].label == LINE
    pooled = ws.df.filter(pl.col("study") == "Pooled").row(0, named=True)
    # (As glassdelta's docs, and metafor, say: a risk ratio of 0.489, from 0.344 to 0.696)
    assert [round(pooled[c], 3) for c in ("estimate", "conf_low", "conf_high")] == [
        0.489, 0.344, 0.696
    ]  # fmt: skip
    assert round(pooled["i2"], 1) == 92.2 and pooled["weight"] == 100
    studies = ws.df.filter(pl.col("tau2").is_null())
    assert studies.height == 13 and math.isclose(studies["weight"].sum(), 100)
    assert studies["estimate"].to_list() == pytest.approx(studies["yi"].exp().to_list())


def test_metas_options(bcg):
    fixed = results(bcg, LINE + " method fe level 0.9").df
    assert fixed["method"].unique().to_list() == ["FE"] and fixed["level"][0] == 0.9
    assert fixed["tau2"][-1] == 0 and fixed["pred_low"][-1] is None  # (No prediction interval)
    wide = results(bcg).df
    assert (fixed["conf_high"] - fixed["conf_low"])[0] < (wide["conf_high"] - wide["conf_low"])[0]
    assert results(bcg, "meta rr tpos, tneg, cpos, cneg").df["study"][0] == "Study 1"


def test_effects_already_worked_out_are_pooled_as_they_are(bcg):
    logs = results(bcg).df.filter(pl.col("tau2").is_null()).select("study", "yi", "vi")
    pooled = results(logs, "meta GEN yi, vi labels study").df
    assert pooled["measure"][0] == "GEN"
    assert pooled["estimate"][-1] == pytest.approx(-0.7145, abs=1e-4)  # (A log, as given)


def test_effects_are_shown_as_the_forest_plot_shows_them():
    data = pl.DataFrame({"r": [0.3, 0.45, 0.2], "x": [5, 9, 3], "n": [30, 40, 25]})
    proportions = results(data, "meta PLO x, n").df  # (Pooled as logits)
    assert proportions["estimate"][:3].to_list() == pytest.approx([5 / 30, 9 / 40, 3 / 25])
    correlations = results(data, "meta ZCOR r, n").df  # (Pooled as Fisher's z)
    assert correlations["estimate"][:3].to_list() == pytest.approx([0.3, 0.45, 0.2])
    text = sweet_glassdelta.forest(plugin.PanelData(proportions)).text
    assert text.startswith("3 studies: proportions, by their logits (PLO)")
    assert f"Pooled: {proportions['estimate'][-1]:.3f}" in text


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("meta XYZ tpos, tneg", "glassdelta has no measure 'XYZ': it has SMD, MD, OR, RR"),
        ("meta RR tpos, tneg", "RR takes 4 columns, in this order .*: ai, bi, ci, di; not 2"),
        (LINE + " method best", "glassdelta pools by REML, FE, .*, not 'best'"),
        (LINE + " level 95", "between 0 and 1"),
    ],
)
def test_a_line_glassdelta_cant_do_says_why(bcg, line, error):
    with pytest.raises(plugin.StepError, match=error):
        results(bcg, line)


def test_the_step_makes_a_sheet_and_says_its_columns(bcg):
    assert sweet_glassdelta.Meta.makes_sheet
    params = {"measure": "RR", "columns": ["tpos", "tneg", "cpos", "cneg"]}
    empty = sweet_glassdelta.Meta().apply(bcg.clear(), params)
    assert empty.schema == pl.Schema(sweet_glassdelta.SCHEMA)
    assert sweet_glassdelta.Meta().explain(bcg, {**params, "columns": ["author", "tneg"]}) == (
        "author is String, not numbers"
    )


@pytest.mark.parametrize("line", [LINE + " method DL level 0.9", "meta OR tpos, tneg, cpos, cneg"])
def test_a_scripts_code_does_the_same(bcg, line):
    ws = results(bcg, line)
    script = ws.pipeline().to_polars_script().replace("df = ...  # input DataFrame", "")
    assert "import glassdelta as gd" in script and "import sweet_glassdelta" in script
    scope = {"df": bcg.lazy()}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].equals(ws.df)


def test_the_panel_draws_the_forest_plot(bcg):
    sheet = results(bcg).df
    view = sweet_glassdelta.forest(plugin.PanelData(sheet))
    assert view.png.startswith(PNG)
    assert view.text.split("\n") == [
        "13 studies: risk ratios (RR), pooled by a random-effects model (REML)",
        "",
        "Pooled: 0.489 (0.344 to 0.696), p <0.001",
        "Prediction interval: 0.155 to 1.549",
        "Heterogeneity: τ² 0.313, I² 92.2%, Q 152.2 on 12 df (p <0.001)",
    ]
    marked = sweet_glassdelta.forest(plugin.PanelData(sheet, row=sheet.row(9, named=True)))
    # (The second of two "Rosenthal et al")
    assert marked.text.split("\n")[-1] == "Rosenthal et al: 0.254 (0.149 to 0.431), weight 8.4%"
    assert marked.png != view.png


def test_the_plot_picks_out_the_cursors_study(bcg):
    effects = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    spec = sweet_glassdelta._marked(gd.forest_plot(gd.meta(effects)).to_dict(), 4)
    picked = [layer for view in spec["hconcat"] for layer in view["layer"]
              if {"filter": "datum.row == 4"} in layer.get("transform", [])]  # fmt: skip
    left = [layer for view in spec["hconcat"] for layer in view["layer"]
            if {"filter": "datum.row != 4"} in layer.get("transform", [])]  # fmt: skip
    assert len(picked) == len(left) >= 4  # (The label, the interval, the square, the numbers)
    assert all(layer["mark"]["color"] == sweet_glassdelta.ACCENT for layer in picked)


def test_the_plot_fits_beside_the_grid(bcg):
    effects = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    spec = gd.forest_plot(gd.meta(effects)).to_dict()
    tall = [view["height"] for view in spec["hconcat"]]
    spec = sweet_glassdelta._compact(spec)
    assert "title" not in spec  # (The panel's text says the heterogeneity)
    assert [view["height"] for view in spec["hconcat"]] == [round(h * 0.78) for h in tall]


def test_a_fixed_effect_has_no_prediction_interval_or_tau2(bcg):
    sheet = results(bcg, LINE + " method FE").df
    text = sweet_glassdelta.forest(plugin.PanelData(sheet)).text
    assert "pooled by a fixed-effect model (FE)" in text
    assert "Prediction interval" not in text and "τ²" not in text


def test_the_panel_pools_the_studies_in_the_sheet_again(bcg):
    sheet = results(bcg).df.filter(pl.col("study") != "TPT Madras")
    text = sweet_glassdelta.forest(plugin.PanelData(sheet)).text.split("\n")
    assert text[0].startswith("12 studies") and text[2].startswith("Pooled: 0.452")
    assert text[-1] == (
        "(The studies in the sheet, pooled again: its Pooled row is of the studies the step "
        "pooled)"
    )


def test_the_panel_of_other_data_says_how_to_make_results(bcg):
    assert LINE in sweet_glassdelta.forest(plugin.PanelData(bcg))
