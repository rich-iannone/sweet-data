"""sweet-glassdelta: meta-analyses from glassdelta, in Sweet Data.

A step pools the studies in a sheet, a row each, and its result is a table of its own: on
the viewer's command line (`:`), it makes a new sheet and leaves the data as it was.

- `meta RR tpos, tneg, cpos, cneg labels author`: each study's effect (here a risk ratio,
  of the counts of a 2×2 table), and the effects pooled by a random-effects model: a row
  per study, with its effect, the effect's confidence interval and the study's weight, and
  a row of the pooled effect, with its p-value, its prediction interval, and how much the
  studies' effects differ (τ², I²)

The panel *Meta-analysis* (`I` in the viewer) draws a sheet of its results as glassdelta's
forest plot, marking the cursor's study.

glassdelta is imported when a step runs (not as Sweet loads the plugin), as it takes a while.
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from sweet import plugin

#: Each of glassdelta's measures, and the columns it takes, in order (glassdelta's names
#: for them): `GEN` is of effects already worked out, and their variances
MEASURES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("SMD", "MD"), ("m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i")),
    **dict.fromkeys(("OR", "RR", "RD", "PETO"), ("ai", "bi", "ci", "di")),
    **dict.fromkeys(("COR", "ZCOR"), ("ri", "ni")),
    **dict.fromkeys(("PLO", "PR", "PFT"), ("xi", "ni")),
    "IRR": ("x1i", "t1i", "x2i", "t2i"),
    "IRLN": ("xi", "ti"),
    "SMCR": ("m1i", "m2i", "sd1i", "ni", "ri"),
    "SMCC": ("m1i", "m2i", "sd1i", "sd2i", "ni", "ri"),
    **dict.fromkeys(("ROM", "CVR"), ("m1i", "m2i", "sd1i", "sd2i", "n1i", "n2i")),
    "VR": ("sd1i", "sd2i", "n1i", "n2i"),
    "MN": ("mi", "sdi", "ni"),
    "GEN": ("yi", "vi"),
}

#: What each measure's effects are, for the panel to say
NAMES = {
    "SMD": "standardized mean differences, Hedges' g", "MD": "mean differences",
    "OR": "odds ratios", "RR": "risk ratios", "RD": "risk differences",
    "PETO": "Peto's odds ratios", "COR": "correlations", "ZCOR": "correlations, by Fisher's z",
    "PLO": "proportions, by their logits", "PR": "proportions",
    "PFT": "proportions, by Freeman-Tukey double arcsines", "IRR": "incidence rate ratios",
    "IRLN": "incidence rates, by their logs", "SMCR": "standardized mean changes",
    "SMCC": "standardized mean changes", "ROM": "ratios of means",
    "CVR": "ratios of coefficients of variation", "VR": "ratios of standard deviations",
    "MN": "means", "GEN": "effects",
}  # fmt: skip

#: glassdelta's ways of pooling the effects: a fixed (or common) effect, or random effects,
#: their variance estimated by each of the others
METHODS = ("REML", "FE", "CE", "DL", "ML", "PM", "EB", "SJ")
_FIXED = ("FE", "CE")

#: The measures whose effects are logs (of ratios, or a rate), shown as what they're logs of
_LOGS = ("OR", "RR", "IRR", "IRLN", "ROM", "PETO", "CVR", "VR")

_NUMBERS = ("estimate", "conf_low", "conf_high", "weight", "p_value", "pred_low", "pred_high",
            "tau2", "i2", "yi", "vi")  # fmt: skip
#: The columns of a sheet a `meta` step makes
SCHEMA = {"study": pl.String, **dict.fromkeys(_NUMBERS, pl.Float64), "measure": pl.String,
          "method": pl.String, "level": pl.Float64}  # fmt: skip

#: The pooled effect's row's name
POOLED = "Pooled"

#: The color the cursor's study is picked out in
ACCENT = "#d62728"

#: How tall the plot's rows are, of glassdelta's (shorter, to fit beside the grid)
ROWS = 0.78


def _gd():
    import glassdelta

    return glassdelta


# -- The results ----------------------------------------------------------------------------


def _shown(expr: pl.Expr, measure: str) -> pl.Expr:
    """Effects as glassdelta's forest plot shows them: a ratio, not its log; a proportion, not
    its logit; a correlation, not its Fisher's z."""
    if measure in _LOGS:
        return expr.exp()
    if measure == "PLO":
        return ((-expr).exp() + 1).pow(-1)
    if measure == "ZCOR":
        return expr.tanh()
    if measure == "PFT":  # (The simple inverse of the double arcsine, as glassdelta's)
        return expr.clip(0, math.pi / 2).sin() ** 2
    return expr


def table(result: Any) -> pl.DataFrame:
    """A meta-analysis's results (glassdelta's `MetaResult`) as a table, the one `meta` makes:
    a row per study it pooled, and a row of the pooled effect. (Scripts call this.)

    The effects (`estimate`, and its confidence interval) are as glassdelta's forest plot
    shows them (a ratio, not its log, say), and `yi` and `vi` are as they were pooled, with
    their variances (the pooled effect's standard error, squared). The weights are percents.
    """
    studies = result.to_dataframe(studies=True, backend="polars")
    pooled = pl.DataFrame(
        {
            "label": [POOLED], "yi": [result.estimate], "vi": [result.se**2],
            "ci_low": [result.ci_low], "ci_high": [result.ci_high], "weight": [100.0],
            "p_value": [result.pval], "pred_low": [_or_none(result.pred_low)],
            "pred_high": [_or_none(result.pred_high)], "tau2": [result.tau2], "i2": [result.i2],
        },
        schema_overrides=dict.fromkeys(("pred_low", "pred_high"), pl.Float64),
    )  # fmt: skip
    measure = result.measure
    rows = pl.concat([studies.drop("se"), pooled], how="diagonal_relaxed")
    return rows.select(
        pl.col("label").cast(pl.String).alias("study"),
        _shown(pl.col("yi"), measure).alias("estimate"),
        _shown(pl.col("ci_low"), measure).alias("conf_low"),
        _shown(pl.col("ci_high"), measure).alias("conf_high"),
        "weight", "p_value",
        _shown(pl.col("pred_low"), measure).alias("pred_low"),
        _shown(pl.col("pred_high"), measure).alias("pred_high"),
        "tau2", "i2", "yi", "vi",
        pl.lit(measure).alias("measure"), pl.lit(result.method).alias("method"),
        pl.lit(float(result.conf_level)).alias("level"),
    ).cast(SCHEMA)  # fmt: skip


# -- The step -------------------------------------------------------------------------------


def _measure(params: dict[str, Any]) -> str:
    return str(params["measure"]).upper()


def _effect_args(params: dict[str, Any]) -> dict[str, Any]:
    """effect_size()'s arguments (but the data)."""
    measure = _measure(params)
    args: dict[str, Any] = {"measure": measure}
    args.update(zip(MEASURES[measure], params["columns"]))
    if "labels" in params:
        args["labels"] = params["labels"]
    return args


def _meta_args(params: dict[str, Any]) -> dict[str, Any]:
    """meta()'s arguments (but the effects)."""
    args: dict[str, Any] = {}
    if "method" in params:
        args["method"] = str(params["method"]).upper()
    if "level" in params:
        args["conf_level"] = params["level"]
    return args


def _code(args: dict[str, Any]) -> str:
    return "".join(f", {name}={value!r}" for name, value in args.items())


@plugin.step_type("meta")
class Meta(plugin.StepType):
    """A meta-analysis of the studies in the sheet, a row each: their effects, of the measure
    `measure` (`RR`, a risk ratio, say) on the columns in `columns` (for `RR`, a 2×2 table's
    counts: the first group's events and non-events, then the second's), or effects already
    worked out (`GEN`, on columns of the effects and their variances), pooled by `method`
    (`REML`, random effects, if it isn't given; `FE` for a fixed effect). A row per study,
    named by `labels`, with its effect, the effect's confidence interval (at `level`, 0.95
    if it isn't given) and its weight, and a row of the pooled effect, with its p-value, its
    prediction interval, and how much the studies' effects differ (τ², I²)."""

    required = ("measure", "columns")
    options = ("labels", "method", "level")
    column_params = ("labels",)
    column_list_params = ("columns",)
    example = "meta RR tpos, tneg, cpos, cneg labels author"
    imports = ("import glassdelta as gd", "import sweet_glassdelta")
    lazy = False
    stateful = True
    makes_sheet = True

    def validate(self, params):
        super().validate(params)
        measure = _measure(params)
        if measure not in MEASURES:
            raise plugin.StepError(
                f"glassdelta has no measure {params['measure']!r}: it has " + ", ".join(MEASURES)
            )
        takes, given = MEASURES[measure], len(params["columns"])
        if given != len(takes):
            raise plugin.StepError(
                f"{measure} takes {len(takes)} columns, in this order (glassdelta's names for "
                f"them): {', '.join(takes)}; not {given}"
            )
        method = str(params.get("method", "REML")).upper()
        if method not in METHODS:
            raise plugin.StepError(
                f"glassdelta pools by {', '.join(METHODS)}, not {params['method']!r}"
            )
        level = params.get("level")
        if level is not None and not (isinstance(level, (int, float)) and 0 < level < 1):
            raise plugin.StepError(
                f"The confidence level is between 0 and 1 (0.95, say), not {level!r}"
            )

    def apply(self, df, params):
        if df.is_empty():
            return pl.DataFrame(schema=SCHEMA)  # (What its columns will be)
        gd = _gd()
        effects = gd.effect_size(df, **_effect_args(params))
        return table(gd.meta(effects, **_meta_args(params)))

    def to_polars(self, params):
        effects = f"gd.effect_size(df.lazy().collect(){_code(_effect_args(params))})"
        return f"sweet_glassdelta.table(gd.meta({effects}{_code(_meta_args(params))}))"

    def describe(self, params):
        return f"A meta-analysis ({_measure(params)}) of " + ", ".join(params["columns"])

    def explain(self, df, params):
        schema = df.collect_schema()
        for column in params["columns"]:
            dtype = schema.get(column)
            if dtype is not None and not dtype.is_numeric():
                return f"{column} is {dtype}, not numbers"
        return None


# -- The panel ------------------------------------------------------------------------------

HOW = (
    "This panel draws a meta-analysis. On the command line (:), a line like `meta RR tpos, "
    "tneg, cpos, cneg labels author` pools the studies in a sheet (here by their risk "
    "ratios, of the counts of a 2×2 table) and makes a sheet of the results: this panel "
    "draws the sheet, as a forest plot."
)


@plugin.panel("meta", title="Meta-analysis", follows="cell")
def forest(data: plugin.PanelData):
    """A sheet of a `meta` step's results, as glassdelta's forest plot of its studies (pooled
    again, as they are in the sheet), marking the cursor's study."""
    if not set(SCHEMA) <= set(data.frame.collect_schema().names()):
        return HOW
    rows = data.collect().select(list(SCHEMA)).cast(SCHEMA)
    studies = rows.filter(
        pl.col("tau2").is_null() & pl.col("yi").is_finite() & pl.col("vi").is_finite()
    )
    if studies.is_empty():
        return plugin.PanelView(text="The sheet has no studies to pool")
    measure, method, level = (studies[c][0] for c in ("measure", "method", "level"))
    gd = _gd()
    effects = gd.effect_size(studies, measure=measure, yi="yi", vi="vi", labels="study")
    result = gd.meta(effects, method=method, conf_level=level)
    lines = _about(result, rows)
    spec = _compact(gd.forest_plot(result, width=640).to_dict())
    at = _at(studies, data.row)
    if at is not None:
        study = studies.row(at, named=True)
        lines += ["", f"{study['study']}: {_interval(study)}, weight {study['weight']:.1f}%"]
        spec = _marked(spec, at + 1)
    return plugin.PanelView(text="\n".join(lines), png=_png(spec))


def _about(result: Any, rows: pl.DataFrame) -> list[str]:
    """What the panel says of the pooled effect."""
    model = ("a fixed-effect model" if result.method in _FIXED
             else "a random-effects model")  # fmt: skip
    what = NAMES.get(result.measure, "effects")
    studies = f"{result.k:,} " + ("study" if result.k == 1 else "studies")
    lines = [f"{studies}: {what} ({result.measure}), pooled by {model} ({result.method})"]
    measure = result.measure
    shown = pl.DataFrame({"v": [result.estimate, result.ci_low, result.ci_high]}).select(
        _shown(pl.col("v"), measure)
    )["v"]
    lines += ["", f"Pooled: {shown[0]:.3f} ({shown[1]:.3f} to {shown[2]:.3f}), "
              f"p {_p(result.pval)}"]  # fmt: skip
    if result.method not in _FIXED and _finite(result.pred_low) and _finite(result.pred_high):
        pred = pl.DataFrame({"v": [result.pred_low, result.pred_high]}).select(
            _shown(pl.col("v"), measure)
        )["v"]
        lines.append(f"Prediction interval: {pred[0]:.3f} to {pred[1]:.3f}")
    spread = f"I² {result.i2:.1f}%, Q {result.q:.1f} on {result.q_df} df (p {_p(result.q_pval)})"
    if result.method not in _FIXED:
        spread = f"τ² {result.tau2:.3g}, " + spread
    lines.append(f"Heterogeneity: {spread}")
    given = rows.filter(pl.col("tau2").is_not_null())
    if given.height and not math.isclose(given["yi"][0], result.estimate, rel_tol=1e-9,
                                         abs_tol=1e-12):  # fmt: skip
        lines.append(f"(The studies in the sheet, pooled again: its {POOLED} row is of the "
                     "studies the step pooled)")  # fmt: skip
    return lines


def _at(studies: pl.DataFrame, row: dict[str, Any] | None) -> int | None:
    """Where the cursor's study is among the studies (None if it isn't on one)."""
    if not row or row.get("tau2") is not None or row.get("yi") is None:
        return None
    for i, (study, yi, vi) in enumerate(studies.select("study", "yi", "vi").iter_rows()):
        if (study, yi, vi) == (row.get("study"), row.get("yi"), row.get("vi")):
            return i
    return None


def _compact(spec: dict[str, Any]) -> dict[str, Any]:
    """glassdelta's forest plot, its rows shorter, and without its title (the heterogeneity,
    which the panel's text says)."""
    spec.pop("title", None)
    for view in spec.get("hconcat", []):
        if isinstance(view.get("height"), (int, float)):
            view["height"] = round(view["height"] * ROWS)
    return spec


def _marked(spec: dict[str, Any], n: int) -> dict[str, Any]:
    """glassdelta's forest plot with its `n`th study (from 1) picked out: each of its
    studies' marks drawn without that study, and again for it alone, in the accent color
    (and its text in bold)."""
    datasets = spec.get("datasets", {})
    studies = {name for name, values in datasets.items()
               if values and all(v.get("is_summary") == 0 for v in values)}  # fmt: skip
    for view in spec.get("hconcat", []):
        layers = view.get("layer", [])
        for i, layer in enumerate(list(layers)):
            if (layer.get("data") or {}).get("name") not in studies:
                continue
            transform = layer.get("transform", [])
            layers[i] = {**layer, "transform": [*transform, {"filter": f"datum.row != {n}"}]}
            mark = layer["mark"] if isinstance(layer["mark"], dict) else {"type": layer["mark"]}
            mark = {**mark, "color": ACCENT, "opacity": 1}
            if mark.get("type") == "text":
                mark["fontWeight"] = "bold"
            layers.append({**layer, "mark": mark,
                           "transform": [*transform, {"filter": f"datum.row == {n}"}]})  # fmt: skip
    return spec


def _png(spec: dict[str, Any]) -> bytes:
    """`spec` drawn as a PNG (by vl-convert, without a browser)."""
    import vl_convert

    return vl_convert.vegalite_to_png(spec, scale=2)


# -- Text -----------------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _interval(row: dict[str, Any]) -> str:
    if not (_finite(row["conf_low"]) and _finite(row["conf_high"])):
        return f"{row['estimate']:.3f}"
    return f"{row['estimate']:.3f} ({row['conf_low']:.3f} to {row['conf_high']:.3f})"


def _or_none(value: Any) -> float | None:
    return value if _finite(value) else None


def _p(value: Any) -> str:
    if not _finite(value):
        return "?"
    return "<0.001" if value < 0.001 else f"{value:.3f}"
