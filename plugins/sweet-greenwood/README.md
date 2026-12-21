# sweet-greenwood

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data) that fits
[Greenwood](https://github.com/rich-iannone/greenwood)'s survival models to a sheet, and shows
their results as sheets and their plots in the viewer.

```bash
pip install sweet-greenwood
```

## The steps

Each fits a model to the sheet's data, and its result is a table: on the viewer's command line
(`:`), it makes a new sheet of the results and leaves the data as it was.

| Line | Makes |
|------|-------|
| `km time status` | Kaplan-Meier survival curves: a row per time, with the number at risk, the events and censorings, and the survival estimate and its confidence interval |
| `km time status by sex` | A curve for each of `sex`'s values (the `strata` column says which) |
| `cox time status age, sex` | A Cox model's hazard ratios: a row per term, with the ratio's confidence interval and p-value |
| `cox time status age strata inst` | The same, with a baseline hazard for each of `inst`'s values |

`time` and `status` are columns: the times, and whether each was an event (1 or true) or a
censoring (0 or false), or 2 and 1 as R's survival package codes them. `level 0.9` sets the
confidence level (0.95 if it isn't given). A column whose name isn't a plain word goes in double
quotes: `cox time status age, "ph.ecog"`.

The results are Greenwood's `gw.tidy` of the model, and a pipeline's script fits it the same way:

```python
df = gw.tidy(gw.KaplanMeier().fit(gw.Outcome.surv(time='time', event='status'), data=df.lazy().collect(), by='sex'))
```

## The panel

**Survival** (press `I` in the viewer) draws a sheet of results: the Kaplan-Meier curves, with
their confidence bands and censoring marks and each group's median survival, or the hazard
ratios as a forest plot. It marks the cursor's row. (The plots are drawn by vl-convert, with no
browser, in terminals that show images; elsewhere the panel shows the text.)
