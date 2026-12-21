"""Tests of sweet-greenwood's steps (`km`, `cox`) and its panel (Survival)."""

import polars as pl
import pytest

gw = pytest.importorskip("greenwood")
pytest.importorskip("vl_convert")

import sweet_greenwood  # noqa: E402
from sweet import Workspace, plugin  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def lung():
    return gw.load_dataset("lung")


def results(lung, line):
    ws = Workspace().load_df(lung)
    ws.do(line)
    return ws


def test_km_is_greenwoods_curves(lung):
    ws = results(lung, "km time status by sex")
    surv = gw.Outcome.surv(time="time", event="status")
    expected = gw.tidy(gw.KaplanMeier().fit(surv, data=lung, by="sex"))
    assert ws.df.equals(expected)
    assert ws.df.schema == pl.Schema(sweet_greenwood.KM_SCHEMA)
    assert ws.pipeline().steps[0].label == "km time status by sex"


def test_kms_options(lung):
    whole = results(lung, "km time status level 0.9").df
    assert whole["strata"].unique().to_list() == ["all"]
    wide = results(lung, "km time status").df
    assert (whole["conf_high"] - whole["conf_low"]).sum() < (
        wide["conf_high"] - wide["conf_low"]
    ).sum()
    with pytest.raises(plugin.StepError, match="between 0 and 1"):
        results(lung, "km time status level 95")


def test_cox_is_greenwoods_hazard_ratios(lung):
    ws = results(lung, 'cox time status age, sex, "ph.ecog"')
    surv = gw.Outcome.surv(time="time", event="status")
    fit = gw.CoxPH().fit(surv, ["age", "sex", "ph.ecog"], data=lung)
    assert ws.df.equals(gw.tidy(fit, exponentiate=True))
    assert ws.df["term"].to_list() == ["age", "sex", "ph.ecog"]
    strata = results(lung, "cox time status age strata sex").df
    assert strata["term"].to_list() == ["age"]


def test_the_steps_make_sheets_and_say_their_columns(lung):
    assert sweet_greenwood.KaplanMeier.makes_sheet and sweet_greenwood.Cox.makes_sheet
    empty = sweet_greenwood.Cox().apply(lung.clear(), {"time": "time", "event": "status",
                                                       "terms": ["age"]})  # fmt: skip
    assert empty.schema == pl.Schema(sweet_greenwood.COX_SCHEMA)


@pytest.mark.parametrize(
    "line", ["km time status by sex level 0.9", 'cox time status age, "ph.ecog" strata sex']
)
def test_a_scripts_code_does_the_same(lung, line):
    ws = results(lung, line)
    script = ws.pipeline().to_polars_script().replace("df = ...  # input DataFrame", "")
    assert "import greenwood as gw" in script
    scope = {"df": lung.lazy()}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"].equals(ws.df)


def test_the_panel_draws_the_curves(lung):
    curves = results(lung, "km time status by sex").df
    view = sweet_greenwood.survival(plugin.PanelData(curves))
    assert view.png.startswith(PNG)
    # (The medians, as Greenwood says them)
    assert "sex=1  138  112     270 (212 to 310)" in view.text
    assert "sex=2  90   53      426 (348 to 550)" in view.text
    row = curves.row(40, named=True)
    marked = sweet_greenwood.survival(plugin.PanelData(curves, row=row))
    assert "At 183 (sex=1): 62.2% surviving (54.7% to 70.9%), 86 at risk" in marked.text


def test_the_panel_draws_the_hazard_ratios(lung):
    terms = results(lung, "cox time status age, sex").df
    view = sweet_greenwood.survival(plugin.PanelData(terms, row=terms.row(1, named=True)))
    assert view.png.startswith(PNG)
    assert view.text.startswith("Hazard ratios (CI)")
    assert "sex   0.599 (0.431 to 0.831)  0.002" in view.text  # (As R's survival says)


def test_the_panel_of_other_data_says_how_to_make_results(lung):
    assert "km time status by sex" in sweet_greenwood.survival(plugin.PanelData(lung))


def test_medians_where_a_curve_is_half_for_a_while():
    first_below = sweet_greenwood._first_below
    assert first_below([1, 2, 3, 4], [0.9, 0.5, 0.5, 0.25]) == 3.0  # (Between 2 and 4)
    assert first_below([1, 2], [0.9, 0.6]) is None
    assert first_below([1, 2, 3], [0.9, None, 0.4]) == 3
