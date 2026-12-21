# sweet-whittaker

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data) that fits
[Whittaker](https://github.com/rich-iannone/whittaker)'s generalized additive models to a
sheet, and shows their smooth terms as sheets and plots in the viewer.

```bash
pip install sweet-whittaker
```

## The step

`gam` fits a GAM to the sheet's data, and its result is a table: on the viewer's command line
(`:`), it makes a new sheet of the model's smooth terms and leaves the data as it was.

| Line | Fits |
|------|------|
| `gam 'co2 ~ s(t) + s(month, bs="cc")'` | A Gaussian GAM, its smoothness chosen by GCV |
| `gam 'count ~ s(temperature) + depth' family poisson` | A Poisson one (also `binomial`, `gamma`, `negativebinomial`, `tweedie`, `beta`, ...) |
| `gam 'y ~ te(x, z)' method REML points 400` | A 2-D smooth, its smoothness chosen by REML, over a grid of about 400 points |

The formula, in quotes, is Whittaker's (as mgcv's). The sheet has a row for each point each
smooth term is evaluated at (`points`, 100 if it isn't given): the term, the variable and its
value `x` (and `variable2` and `x2` for a 2-D smooth), the partial `effect` (on the link scale)
with its `std_error`, `conf_low` and `conf_high`, and the term's `edf` and `p_value`.

A pipeline's script fits the model the same way, and makes the table with this plugin's
`partial_effects`:

```python
df = sweet_whittaker.partial_effects(wk.GAM('co2 ~ s(t)').fit(df.lazy().collect()), points=100)
```

## The panel

**Smooths** (press `I` in the viewer) draws a sheet of smooth terms: each term's effect and its
band (a heat map, for a 2-D one), with its effective degrees of freedom and p-value, marking the
cursor's row. (The plots are drawn by vl-convert, with no browser, in terminals that show images;
elsewhere the panel shows the text.)
