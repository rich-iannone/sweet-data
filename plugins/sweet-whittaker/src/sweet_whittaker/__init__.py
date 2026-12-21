"""sweet-whittaker: generalized additive models from Whittaker, in Sweet Data.

A step fits a GAM to a sheet's data, and its result is a table of its own: on the viewer's
command line (`:`), it makes a new sheet and leaves the data as it was.

- `gam 'co2 ~ s(t) + s(month, bs="cc")'`: each smooth term's partial effect, a row per
  point it's evaluated at, with its confidence band, its effective degrees of freedom, and
  its p-value (a 2-D smooth, `te(x, z)`, is evaluated over a grid of both)

The panel *Smooths* (`I` in the viewer) draws a sheet of them: each term's effect and band
(a heat map, for a 2-D one), marking the cursor's row.

Whittaker is imported when the step runs (not as Sweet loads the plugin), as it takes a
while.
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from sweet import plugin

#: The columns of a sheet of smooths' effects (`variable2` and `x2` are a 2-D smooth's)
SCHEMA = {
    "term": pl.String,
    "variable": pl.String,
    "x": pl.Float64,
    "variable2": pl.String,
    "x2": pl.Float64,
    **dict.fromkeys(("effect", "std_error", "conf_low", "conf_high", "edf", "p_value"),
                    pl.Float64),
}  # fmt: skip

METHODS = ("GCV", "REML", "ML")

#: The terms' colors, one per term
PALETTE = ("#1f4e79", "#b3541e", "#2e7d32", "#6a3d9a", "#8c564b", "#c2185b", "#00838f")


def _wk():
    import whittaker

    return whittaker


def partial_effects(model: Any, *, points: int = 100, level: float = 0.95) -> pl.DataFrame:
    """A fitted Whittaker GAM's smooth terms' partial effects, as a table: a row per point
    each is evaluated at (`points` of them, or a grid of about that many for a 2-D smooth),
    with the effect and its confidence band (at `level`), and the term's effective degrees
    of freedom and p-value. (The `gam` step's table, for scripts.)"""
    import numpy as np

    tests = {t.term_label: t for t in model.smooth_tests()}
    frames = []
    for result in model.partial_dependence(n_points=points, level=level):
        names = list(result.x)
        if len(names) == 1:
            x, variable2, x2 = result.x[names[0]], None, None
        else:  # (A grid of both, the first's values outer)
            first, second = result.x[names[0]], result.x[names[1]]
            x, variable2 = np.repeat(first, len(second)), names[1]
            x2 = np.tile(second, len(first))
        test = tests.get(result.term)
        n = len(result.effect)
        frames.append(pl.DataFrame({
            "term": [result.term] * n,
            "variable": [names[0]] * n,
            "x": x,
            "variable2": [variable2] * n,
            "x2": x2 if x2 is not None else [None] * n,
            "effect": result.effect,
            "std_error": result.se,
            "conf_low": result.lower,
            "conf_high": result.upper,
            "edf": [float(result.edf)] * n,
            "p_value": [float(test.p_value) if test is not None else None] * n,
        }, schema=SCHEMA))  # fmt: skip
    return pl.concat(frames) if frames else pl.DataFrame(schema=SCHEMA)


def _family(name: str | None) -> Any:
    """Whittaker's family called `name` (ignoring case, and _ or -), made with its
    defaults; None for none (a Gaussian one)."""
    if name is None:
        return None
    wk = _wk()

    def key(text: str) -> str:
        return text.replace("_", "").replace("-", "").lower()

    families = {key(c.__name__): c for c in _subclasses(wk.Family)}
    family = families.get(key(name))
    if family is None:
        raise plugin.StepError(
            f"Whittaker has no family '{name}': it has " + ", ".join(sorted(
                c.__name__.lower() for c in families.values()
            ))
        )  # fmt: skip
    try:
        return family()
    except TypeError as e:
        raise plugin.StepError(
            f"The family {family.__name__} needs settings a line can't give ({e}): fit it in "
            "Python"
        ) from e


def _subclasses(cls: type) -> list[type]:
    out = []
    for sub in cls.__subclasses__():
        out += [sub, *_subclasses(sub)]
    return out


# -- The step -------------------------------------------------------------------------------


@plugin.step_type("gam")
class Gam(plugin.StepType):
    """A generalized additive model of `formula` (`'y ~ s(x) + s(z)'`, in Whittaker's
    terms, as mgcv's), of `family` (gaussian if it isn't given; poisson, binomial, gamma, and
    others) with its smoothness chosen by `method` (GCV, REML, or ML): its smooth terms'
    partial effects, a row per point each is evaluated at (`points`, 100 if it isn't
    given), with their confidence bands, effective degrees of freedom, and p-values."""

    required = ("formula",)
    options = ("family", "method", "points")
    example = "gam 'y ~ s(x) + s(z)' family poisson"
    imports = ("import whittaker as wk", "import sweet_whittaker")
    lazy = False
    stateful = True
    makes_sheet = True

    def validate(self, params):
        super().validate(params)
        if not isinstance(params["formula"], str) or "~" not in params["formula"]:
            raise plugin.StepError(
                f"A GAM's formula says what's modeled on what, in quotes: 'y ~ s(x)', not "
                f"{params['formula']!r}"
            )
        if params.get("method", "GCV") not in METHODS:
            raise plugin.StepError(f"The method is one of {', '.join(METHODS)}")
        points = params.get("points", 100)
        if not (isinstance(points, int) and not isinstance(points, bool) and 2 <= points <= 10_000):
            raise plugin.StepError(f"The points are a whole number, 100 say, not {points!r}")

    def apply(self, df, params):
        if df.is_empty():
            return pl.DataFrame(schema=SCHEMA)  # (What its columns will be)
        model = _wk().GAM(params["formula"], family=_family(params.get("family")))
        fitted = model.fit(df, method=params.get("method", "GCV"))
        return partial_effects(fitted, points=params.get("points", 100))

    def to_polars(self, params):
        family = _family(params.get("family"))  # (Checked, so the code works)
        family = f", family=wk.{type(family).__name__}()" if family is not None else ""
        method = f", method={params['method']!r}" if "method" in params else ""
        return (
            f"sweet_whittaker.partial_effects(wk.GAM({params['formula']!r}{family})"
            f".fit(df.lazy().collect(){method}), points={params.get('points', 100)!r})"
        )

    def describe(self, params):
        family = f" ({params['family']})" if "family" in params else ""
        return f"A GAM of {params['formula']}{family}"


# -- The panel ------------------------------------------------------------------------------

HOW = (
    "This panel draws a GAM's smooth terms. On the command line (:), a line like "
    "`gam 'y ~ s(x) + s(z)'` fits one and makes a sheet of its terms' effects: this panel "
    "draws the sheet."
)


@plugin.panel("smooths", title="Smooths", follows="cell")
def smooths(data: plugin.PanelData):
    """A GAM's smooth terms' partial effects and their bands, of a sheet a `gam` step
    made, marking the cursor's row."""
    if not {"term", "x", "effect", "conf_low", "conf_high"} <= set(
        data.frame.collect_schema().names()
    ):
        return HOW
    effects = data.collect().select([c for c in SCHEMA if c in data.frame.collect_schema()])
    effects = effects.drop_nulls(["term", "x", "effect"])
    if effects.is_empty():
        return plugin.PanelView(text="The sheet has no effects to draw")
    terms = effects["term"].unique(maintain_order=True).to_list()
    lines = [("term", "edf", "p")]
    charts = []
    beside = len(terms) > 1  # (Two charts to a row, so a panel shows two terms whole)
    for i, term in enumerate(terms):
        rows = effects.filter(pl.col("term") == term)
        first = rows.row(0, named=True)
        lines.append((term, _num(first.get("edf")), _p(first.get("p_value"))))
        cursor = data.row if data.row and data.row.get("term") == term else None
        two_d = "x2" in rows.columns and rows["x2"].is_not_null().any()
        chart = _grid_chart if two_d else _line_chart
        charts.append(chart(rows, PALETTE[i % len(PALETTE)], cursor, narrow=beside))
    text = "Smooth terms' partial effects (on the link scale)\n\n" + _table(lines)
    if data.row and data.row.get("term") in terms and _is_number(data.row.get("effect")):
        row = data.row
        at = f"{row.get('variable') or 'x'} = {_num(row.get('x'))}"
        if _is_number(row.get("x2")):
            at += f", {row.get('variable2') or 'x2'} = {_num(row['x2'])}"
        band = ""
        if _is_number(row.get("conf_low")) and _is_number(row.get("conf_high")):
            band = f" ({_num(row['conf_low'])} to {_num(row['conf_high'])})"
        text += f"\n\n{row['term']} at {at}: {_num(row['effect'])}{band}"
    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "background": "white",
        "concat": charts,
        "columns": 2 if beside else 1,
        "spacing": 18,
        "config": {
            "font": "Helvetica, Arial, sans-serif",
            "view": {"stroke": None},
            "axis": {"labelFontSize": 12, "titleFontSize": 12, "gridColor": "#eee"},
            "title": {"fontSize": 13, "anchor": "start"},
        },
    }
    return plugin.PanelView(text=text, png=_png(spec))


def _line_chart(rows: pl.DataFrame, color: str, cursor: dict[str, Any] | None, *,
                narrow: bool = False) -> dict[str, Any]:  # fmt: skip
    variable = rows["variable"][0] or "x"
    x = {"field": "x", "type": "quantitative", "title": variable, "scale": {"zero": False},
         "axis": {"format": "~r"}}  # fmt: skip
    y = {"field": "effect", "type": "quantitative", "title": "effect", "scale": {"zero": False}}
    layers: list[dict[str, Any]] = [
        {"mark": {"type": "rule", "color": "#999", "strokeDash": [4, 3]},
         "encoding": {"y": {"datum": 0, "type": "quantitative"}}},
        {"transform": [{"filter": "isValid(datum.conf_low) && isValid(datum.conf_high)"}],
         "mark": {"type": "area", "opacity": 0.2, "color": color},
         "encoding": {"x": x, "y": {**y, "field": "conf_low"}, "y2": {"field": "conf_high"}}},
        {"mark": {"type": "line", "color": color, "strokeWidth": 2},
         "encoding": {"x": x, "y": y}},
    ]  # fmt: skip
    if cursor is not None and _is_number(cursor.get("x")) and _is_number(cursor.get("effect")):
        layers.append(_mark({"x": cursor["x"], "effect": cursor["effect"]}, x, y))
    return {
        "title": _title(rows),
        "data": {"values": _values(rows.select("x", "effect", "conf_low", "conf_high"))},
        "width": 250 if narrow else 420,
        "height": 150,
        "layer": layers,
    }


def _grid_chart(rows: pl.DataFrame, color: str, cursor: dict[str, Any] | None, *,
                narrow: bool = False) -> dict[str, Any]:  # fmt: skip
    rows = rows.drop_nulls(["x2"])
    cells = rows.select("x", "x2", "effect").with_columns(
        *_edges("x"), *_edges("x2")
    )  # fmt: skip
    first, second = rows["variable"][0] or "x", rows["variable2"][0] or "x2"
    x = {"field": "x_lo", "type": "quantitative", "title": first, "scale": {"zero": False,
         "nice": False}, "axis": {"format": "~r"}}  # fmt: skip
    y = {"field": "x2_lo", "type": "quantitative", "title": second, "scale": {"zero": False,
         "nice": False}, "axis": {"format": "~r"}}  # fmt: skip
    top = float(cells["effect"].abs().max() or 1.0)
    layers: list[dict[str, Any]] = [{
        "mark": {"type": "rect"},
        "encoding": {
            "x": x, "x2": {"field": "x_hi"}, "y": y, "y2": {"field": "x2_hi"},
            "color": {"field": "effect", "type": "quantitative", "title": "effect",
                      "scale": {"scheme": "blueorange", "domain": [-top, top]}},
        },
    }]  # fmt: skip
    if cursor is not None and _is_number(cursor.get("x")) and _is_number(cursor.get("x2")):
        layers.append(_mark({"x_lo": cursor["x"], "x2_lo": cursor["x2"]}, x, y))
    return {
        "title": _title(rows),
        "data": {"values": _values(cells)},
        "width": 220 if narrow else 380,
        "height": 150 if narrow else 220,
        "layer": layers,
    }


def _edges(column: str) -> list[pl.Expr]:
    """Where each cell of a grid's `column` starts and ends: halfway to its neighbors."""
    values = pl.col(column)
    step = (values.max() - values.min()) / (values.n_unique() - 1).clip(lower_bound=1)
    step = pl.when(step > 0).then(step).otherwise(1.0)
    return [(values - step / 2).alias(f"{column}_lo"), (values + step / 2).alias(f"{column}_hi")]


def _mark(point: dict[str, Any], x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any]:
    """The cursor's row, as a point."""
    return {
        "data": {"values": [point]},
        "mark": {"type": "point", "filled": True, "size": 90, "color": "#111", "stroke": "white",
                 "strokeWidth": 1.5},
        "encoding": {"x": {k: v for k, v in x.items() if k != "title"},
                     "y": {k: v for k, v in y.items() if k != "title"}},
    }  # fmt: skip


def _title(rows: pl.DataFrame) -> str:
    first = rows.row(0, named=True)
    edf = f"  (edf {_num(first['edf'])})" if _is_number(first.get("edf")) else ""
    return f"{first['term']}{edf}"


def _values(rows: pl.DataFrame) -> list[dict[str, Any]]:
    return rows.with_columns(pl.selectors.float().fill_nan(None)).to_dicts()


def _png(spec: dict[str, Any]) -> bytes:
    """`spec` drawn as a PNG (by vl-convert, without a browser)."""
    import vl_convert

    return vl_convert.vegalite_to_png(spec, scale=2)


# -- Text -----------------------------------------------------------------------------------


def _table(rows: list[tuple[str, ...]]) -> str:
    """Rows of text, in columns."""
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip() for row in rows
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value))


def _num(value: Any) -> str:
    if not _is_number(value):
        return "?"
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))  # (Years, say: no commas)
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:.6g}"


def _p(value: Any) -> str:
    if not _is_number(value):
        return ""
    return "<0.001" if value < 0.001 else f"{value:.3f}"
