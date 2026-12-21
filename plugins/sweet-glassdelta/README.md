# sweet-glassdelta

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data) that pools a sheet's
studies with [glassdelta](https://github.com/rich-iannone/glassdelta)'s meta-analyses, and shows
the results as a sheet and its forest plot in the viewer.

```bash
pip install sweet-glassdelta
```

## The step

It pools the studies in the sheet, a row each, and its result is a table: on the viewer's command
line (`:`), it makes a new sheet of the results and leaves the data as it was.

| Line | Makes |
|------|-------|
| `meta RR tpos, tneg, cpos, cneg labels author` | Each study's risk ratio, of the counts of a 2×2 table, pooled by a random-effects model: a row per study, with its effect, the effect's confidence interval and the study's weight, and a row of the pooled effect, with its p-value, its prediction interval, and τ² and I² |
| `meta SMD m1, sd1, n1, m2, sd2, n2` | Standardized mean differences (Hedges' g) of two groups' means, standard deviations and sizes |
| `meta GEN yi, vi labels study` | Effects already worked out, and their variances, pooled as they are |
| `meta OR tpos, tneg, cpos, cneg method FE` | Odds ratios, pooled by a fixed-effect model |

The measure is one of glassdelta's (`OR`, `RR`, `RD`, `SMD`, `MD`, `COR`, `ZCOR`, `PLO`, `PR`,
`IRR`, and others), and its columns come in glassdelta's order: for a 2×2 table, the first
group's events and non-events, then the second's. A line with the wrong number of columns says
what the measure takes. `method` is how the effects are pooled (`REML` if it isn't given; `DL`,
`PM`, `ML` and others for random effects; `FE` for a fixed effect), and `level 0.9` sets the
confidence level (0.95 if it isn't given). A column whose name isn't a plain word goes in double
quotes.

The effects are shown as glassdelta's forest plot shows them, a ratio and not its log, say; `yi`
and `vi` keep them as they were pooled. A pipeline's script pools them the same way:

```python
df = sweet_glassdelta.table(gd.meta(gd.effect_size(df.lazy().collect(), measure='RR', ai='tpos', bi='tneg', ci='cpos', di='cneg', labels='author')))
```

## The panel

**Meta-analysis** (press `I` in the viewer) draws a sheet of results as glassdelta's forest plot:
each study's effect and interval, sized by its weight, the pooled effect and its prediction
interval, and the heterogeneity. It marks the cursor's study. It pools the studies in the sheet
again, so with some filtered out, it shows the rest pooled (and says the sheet's Pooled row is of
the studies the step pooled). (The plots are drawn by vl-convert, with no browser, in terminals
that show images; elsewhere the panel shows the text.)
