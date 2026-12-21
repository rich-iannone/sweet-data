"""sweet-greenwood: survival models from Greenwood, in Sweet Data.

Two steps fit a model to a sheet's data, and their result is a table of its own: on the
viewer's command line (`:`), each makes a new sheet and leaves the data as it was.

- `km time status by sex`: Kaplan-Meier survival curves, a row per time (and group), with
  the number at risk, the events and censorings, and the survival estimate and its
  confidence interval (`gw.tidy` of a `KaplanMeier`)
- `cox time status age, sex`: a Cox model's hazard ratios, a row per term (`gw.tidy` of a
  `CoxPH`, exponentiated)

The panel *Survival* (`I` in the viewer) draws a sheet of their results: the curves, with
their confidence bands and censoring marks, or the hazard ratios as a forest plot, marking
the cursor's row.

Greenwood is imported when a step runs (not as Sweet loads the plugin), as it takes a while.
"""

from __future__ import annotations

import json
import math
from typing import Any

import polars as pl

from sweet import plugin

_NUMBERS = ("time", "n_risk", "n_event", "n_censor", "estimate", "std_error", "conf_low",
            "conf_high")  # fmt: skip
#: The columns of a sheet of Kaplan-Meier curves, and of a Cox model's terms
KM_SCHEMA = {"strata": pl.String, **dict.fromkeys(_NUMBERS, pl.Float64)}
COX_SCHEMA = {
    "term": pl.String,
    **dict.fromkeys(("estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"),
                    pl.Float64),
}  # fmt: skip

#: The curves' colors (Greenwood's), one per group
PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf")  # fmt: skip


def _gw():
    import greenwood

    return greenwood


def _surv_code(params: dict[str, Any]) -> str:
    return f"gw.Outcome.surv(time={params['time']!r}, event={params['event']!r})"


def _level_code(params: dict[str, Any]) -> str:
    return f"conf_level={params['level']!r}" if "level" in params else ""


def _check_level(params: dict[str, Any]) -> None:
    level = params.get("level")
    if level is not None and not (isinstance(level, (int, float)) and 0 < level < 1):
        raise plugin.StepError(f"The confidence level is between 0 and 1 (0.95, say), not {level!r}")


def _not_numbers(df, *columns: str) -> str | None:
    schema = df.collect_schema()
    for column in columns:
        dtype = schema.get(column)
        if dtype is not None and not (dtype.is_numeric() or dtype == pl.Boolean):
            return f"{column} is {dtype}, not numbers"
    return None


# -- Steps ----------------------------------------------------------------------------------


@plugin.step_type("km")
class KaplanMeier(plugin.StepType):
    """Kaplan-Meier survival curves of the times in `time` and the events in `event` (1 or
    true for an event, 0 or false for a censoring; or 2 and 1, as R codes them), for each
    of `by`'s values if it's given: a row per time, with the number at risk, the events,
    the censorings, and the survival estimate and its confidence interval (at `level`,
    0.95 if it isn't given)."""

    required = ("time", "event")
    options = ("by", "level")
    column_params = ("time", "event", "by")
    example = "km time status by sex"
    imports = ("import greenwood as gw",)
    lazy = False
    stateful = True
    makes_sheet = True

    def validate(self, params):
        super().validate(params)
        _check_level(params)

    def apply(self, df, params):
        if df.is_empty():
            return pl.DataFrame(schema=KM_SCHEMA)  # (What its columns will be)
        gw = _gw()
        kwargs = {"conf_level": params["level"]} if "level" in params else {}
        surv = gw.Outcome.surv(time=params["time"], event=params["event"])
        fit = gw.KaplanMeier(**kwargs).fit(surv, data=df, by=params.get("by"))
        return gw.tidy(fit)

    def to_polars(self, params):
        by = f", by={params['by']!r}" if "by" in params else ""
        return (
            f"gw.tidy(gw.KaplanMeier({_level_code(params)}).fit({_surv_code(params)}, "
            f"data=df.lazy().collect(){by}))"
        )

    def describe(self, params):
        by = f", by {params['by']}" if "by" in params else ""
        return f"Kaplan-Meier curves of {params['time']} and {params['event']}{by}"

    def explain(self, df, params):
        return _not_numbers(df, params["time"], params["event"])


@plugin.step_type("cox")
class Cox(plugin.StepType):
    """A Cox proportional hazards model of the times in `time` and the events in `event`
    (as `km` reads them), on the columns in `terms`, with a baseline hazard for each of
    `strata`'s values if it's given: a row per term, with its hazard ratio, the ratio's
    confidence interval (at `level`), and its p-value."""

    required = ("time", "event", "terms")
    options = ("strata", "level")
    column_params = ("time", "event", "strata")
    column_list_params = ("terms",)
    example = "cox time status age, sex"
    imports = ("import greenwood as gw",)
    lazy = False
    stateful = True
    makes_sheet = True

    def validate(self, params):
        super().validate(params)
        _check_level(params)

    def apply(self, df, params):
        if df.is_empty():
            return pl.DataFrame(schema=COX_SCHEMA)
        gw = _gw()
        kwargs = {"conf_level": params["level"]} if "level" in params else {}
        surv = gw.Outcome.surv(time=params["time"], event=params["event"])
        fit = gw.CoxPH(**kwargs).fit(
            surv, list(params["terms"]), data=df, strata=params.get("strata")
        )
        return gw.tidy(fit, exponentiate=True)

    def to_polars(self, params):
        strata = f", strata={params['strata']!r}" if "strata" in params else ""
        return (
            f"gw.tidy(gw.CoxPH({_level_code(params)}).fit({_surv_code(params)}, "
            f"{list(params['terms'])!r}, data=df.lazy().collect(){strata}), exponentiate=True)"
        )

    def describe(self, params):
        return f"A Cox model of {params['time']} and {params['event']} on " + ", ".join(
            params["terms"]
        )

    def explain(self, df, params):
        return _not_numbers(df, params["time"], params["event"])


# -- The panel ------------------------------------------------------------------------------

HOW = (
    "This panel draws a survival model's results. On the command line (:), a line like "
    "`km time status by sex` makes a sheet of Kaplan-Meier curves, and `cox time status "
    "age, sex` a sheet of a Cox model's hazard ratios: this panel draws the sheet."
)


@plugin.panel("survival", title="Survival", follows="cell")
def survival(data: plugin.PanelData):
    """Kaplan-Meier curves, or a forest plot of hazard ratios, of a sheet a `km` or `cox`
    step made, marking the cursor's row."""
    columns = set(data.frame.collect_schema().names())
    if set(KM_SCHEMA) <= columns:
        return _curves_view(data)
    if {"term", "estimate", "conf_low", "conf_high"} <= columns:
        return _forest_view(data)
    return HOW


def _curves_view(data: plugin.PanelData) -> plugin.PanelView:
    curves = data.collect().select(list(KM_SCHEMA)).cast({c: pl.Float64 for c in _NUMBERS})
    curves = curves.drop_nulls(["strata", "time", "estimate"])
    if curves.is_empty():
        return plugin.PanelView(text="The sheet has no curves to draw")
    groups = curves["strata"].unique(maintain_order=True).to_list()
    lines = []
    for group in groups:
        rows = curves.filter(pl.col("strata") == group).sort("time")
        times = rows["time"].to_list()
        median = _first_below(times, rows["estimate"].to_list())
        low = _first_below(times, rows["conf_low"].to_list())
        high = _first_below(times, rows["conf_high"].to_list())
        lines.append((
            group, _num(rows["n_risk"][0]), _num(rows["n_event"].sum()),
            "not reached" if median is None else
            f"{_num(median)} ({_num(low) if low is not None else '?'} to "
            f"{_num(high) if high is not None else '?'})",
        ))  # fmt: skip
    head = ("group", "n", "events", "median (CI)")
    text = "Kaplan-Meier curves\n\n" + _table([head, *lines])
    cursor = _cursor(data.row, ("strata", "time", "estimate"))
    if cursor is not None:
        row = data.row
        band = ""
        if _is_number(row.get("conf_low")) and _is_number(row.get("conf_high")):
            band = f" ({_pct(row['conf_low'])} to {_pct(row['conf_high'])})"
        at_risk = f", {_num(row['n_risk'])} at risk" if _is_number(row.get("n_risk")) else ""
        text += (
            f"\n\nAt {_num(row['time'])} ({row['strata']}): {_pct(row['estimate'])} "
            f"surviving{band}{at_risk}"
        )
    return plugin.PanelView(text=text, png=_png(_curves_chart(curves, groups, cursor)))


def _forest_view(data: plugin.PanelData) -> plugin.PanelView:
    terms = data.collect()
    keep = [c for c in ("term", "estimate", "conf_low", "conf_high", "p_value") if c in terms.columns]
    terms = terms.select(keep).drop_nulls(["term", "estimate"])
    if terms.is_empty():
        return plugin.PanelView(text="The sheet has no terms to draw")
    terms = terms.cast({c: pl.Float64 for c in keep if c != "term"})
    # (Hazard ratios are above 0, and drawn on a log scale, about 1)
    ratios = bool(terms.select(pl.min_horizontal("estimate", "conf_low").min() > 0).item())
    lines = []
    for row in terms.iter_rows(named=True):
        band = ""
        if _is_number(row["conf_low"]) and _is_number(row["conf_high"]):
            band = f" ({_num(row['conf_low'])} to {_num(row['conf_high'])})"
        p = _p(row.get("p_value"))
        lines.append((row["term"], f"{_num(row['estimate'])}{band}", p))
    title = "Hazard ratios" if ratios else "Estimates"
    text = f"{title} (CI)\n\n" + _table([("term", "estimate", "p"), *lines])
    cursor = data.row.get("term") if data.row else None
    chart = _forest_chart(terms, ratios, cursor)
    return plugin.PanelView(text=text, png=_png(chart))


def _first_below(times: list[float], values: list[float | None]) -> float | None:
    """The time a curve first falls to 0.5 or below: where it's exactly 0.5 for a while,
    the middle of that time (as R's survival package says the median is); None if it
    doesn't."""
    for i, value in enumerate(values):
        if value is None or math.isnan(value) or value > 0.5 + 1e-10:
            continue
        if value > 0.5 - 1e-10:
            later = next((t for t, v in zip(times[i + 1 :], values[i + 1 :])
                          if v is not None and v < 0.5 - 1e-10), None)  # fmt: skip
            return (times[i] + later) / 2 if later is not None else times[i]
        return times[i]
    return None


def _curves_chart(curves: pl.DataFrame, groups: list[str], cursor) -> dict[str, Any]:
    # (Each curve starts at 1, at time 0)
    start = pl.DataFrame(
        {"strata": groups, "time": 0.0, "estimate": 1.0, "conf_low": 1.0, "conf_high": 1.0,
         "n_censor": 0.0}  # fmt: skip
    )
    rows = pl.concat([start, curves.select(start.columns)])
    colors = list(PALETTE[: len(groups)]) or [PALETTE[0]]
    scale = {"domain": groups, "range": colors}
    many = len(groups) > 1
    color = {"field": "strata", "type": "nominal", "scale": scale, "title": None} if many else {
        "value": PALETTE[0]
    }  # fmt: skip
    x = {"field": "time", "type": "quantitative", "title": "Time"}
    y = {"field": "estimate", "type": "quantitative", "title": "Survival",
         "scale": {"domain": [0, 1]}, "axis": {"format": "%"}}  # fmt: skip
    layers: list[dict[str, Any]] = [
        {
            "transform": [{"filter": "isValid(datum.conf_low) && isValid(datum.conf_high)"}],
            "mark": {"type": "area", "interpolate": "step-after", "opacity": 0.18},
            "encoding": {"x": x, "y": {**y, "field": "conf_low"}, "y2": {"field": "conf_high"},
                         "fill": {**color, "legend": None}},  # fmt: skip
        },
        {
            "mark": {"type": "line", "interpolate": "step-after", "strokeWidth": 2},
            "encoding": {"x": x, "y": y, "color": color},
        },
        {
            "transform": [{"filter": "datum.n_censor > 0"}],
            "mark": {"type": "tick", "orient": "vertical", "size": 7, "thickness": 1.5},
            "encoding": {"x": x, "y": y, "color": color},
        },
    ]
    if cursor is not None:
        strata, time, estimate = cursor
        layers.append({
            "data": {"values": [{"time": time, "estimate": estimate}]},
            "mark": {"type": "point", "filled": True, "size": 90, "color": "#111",
                     "stroke": "white", "strokeWidth": 1.5},
        })  # fmt: skip
        layers[-1]["encoding"] = {"x": x, "y": y}
    return _spec(rows, layers, width=440, height=240, legend=many)


def _forest_chart(terms: pl.DataFrame, ratios: bool, cursor: str | None) -> dict[str, Any]:
    y = {"field": "term", "type": "nominal", "sort": None, "title": None}
    title = "Hazard ratio" if ratios else "Estimate"
    scale = {"type": "log", "zero": False} if ratios else {"zero": False}
    x = {"field": "estimate", "type": "quantitative", "title": title, "scale": scale}
    shade = {"condition": {"test": f"datum.term === {json.dumps(cursor)}", "value": "#d62728"},
             "value": "#1f4e79"}  # fmt: skip
    layers = [
        {
            "mark": {"type": "rule", "strokeDash": [4, 3], "color": "#888"},
            "encoding": {"x": {"datum": 1 if ratios else 0, "type": "quantitative",
                               "scale": scale}},  # fmt: skip
        },
        {
            "transform": [{"filter": "isValid(datum.conf_low) && isValid(datum.conf_high)"}],
            "mark": {"type": "rule", "strokeWidth": 2},
            "encoding": {"y": y, "x": {**x, "field": "conf_low"}, "x2": {"field": "conf_high"},
                         "color": shade},  # fmt: skip
        },
        {
            "mark": {"type": "square", "size": 90, "opacity": 1},
            "encoding": {"y": y, "x": x, "color": shade},
        },
    ]
    return _spec(terms, layers, width=420, height=max(60, 26 * terms.height), legend=False)


def _spec(rows: pl.DataFrame, layers: list[dict[str, Any]], *, width: int, height: int,
          legend: bool) -> dict[str, Any]:  # fmt: skip
    """A Vega-Lite chart of `rows`, in `layers`."""
    values = rows.with_columns(pl.selectors.float().fill_nan(None)).to_dicts()
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": values},
        "width": width,
        "height": height,
        "background": "white",
        "layer": layers,
        "config": {
            "font": "Helvetica, Arial, sans-serif",
            "view": {"stroke": None},
            "axis": {"labelFontSize": 12, "titleFontSize": 12, "gridColor": "#eee"},
            "legend": {"orient": "top", "labelFontSize": 12, "symbolType": "stroke"}
            if legend else {"disable": True},
        },
    }  # fmt: skip


def _png(spec: dict[str, Any]) -> bytes:
    """`spec` drawn as a PNG (by vl-convert, without a browser)."""
    import vl_convert

    return vl_convert.vegalite_to_png(spec, scale=2)


# -- Text -----------------------------------------------------------------------------------


def _cursor(row: dict[str, Any] | None, keys: tuple[str, ...]) -> tuple[Any, ...] | None:
    if not row or any(row.get(k) is None for k in keys):
        return None
    values = tuple(row[k] for k in keys)
    return None if any(isinstance(v, float) and math.isnan(v) for v in values) else values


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
        return f"{int(value):,}"
    return f"{value:,.3g}" if abs(value) < 1000 else f"{value:,.0f}"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _p(value: Any) -> str:
    if not _is_number(value):
        return ""
    return "<0.001" if value < 0.001 else f"{value:.3f}"
