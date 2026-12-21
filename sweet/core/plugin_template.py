"""A new plugin's package, for `sweet plugins new`: one of each thing a plugin can add, to
change or delete, its entry point, and tests.

    sweet-geo/
    ├── pyproject.toml          the entry point Sweet finds it by, and the Sweets it works with
    ├── README.md
    ├── src/sweet_geo/__init__.py
    └── tests/test_sweet_geo.py
"""

from __future__ import annotations

import re
from pathlib import Path

GUIDE = "https://rich-iannone.github.io/sweet-data/user-guide/plugins.html"

_DIST = re.compile(r"[A-Za-z][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z]")


def names(name: str) -> tuple[str, str, str]:
    """(package, module, plugin) for a plugin called `name`: `sweet-geo` is the package
    sweet-geo, the module sweet_geo, and the plugin geo.

    Raises:
        ValueError: If `name` can't be a package's name.
    """
    if not _DIST.fullmatch(name):
        raise ValueError(
            f"'{name}' can't be a package's name: use letters, digits, and - or _ "
            "(like sweet-geo)"
        )
    module = re.sub(r"[-_.]+", "_", name).lower()
    plugin = module.removeprefix("sweet_") or module
    return name, module, plugin


def files(name: str, sweet_version: str) -> dict[str, str]:
    """The plugin's files, by their paths in its folder."""
    dist, module, plugin = names(name)
    floor = _floor(sweet_version)
    return {
        "pyproject.toml": PYPROJECT.format(dist=dist, module=module, plugin=plugin, floor=floor),
        "README.md": README.format(dist=dist, module=module, plugin=plugin, guide=GUIDE),
        f"src/{module}/__init__.py": MODULE.replace("{dist}", dist),
        f"tests/test_{module}.py": TESTS.replace("{module}", module).replace("{dist}", dist),
    }


def write(name: str, folder: Path, sweet_version: str) -> list[Path]:
    """Write the plugin's package in `folder` (which mustn't have anything in it).

    Raises:
        FileExistsError: If `folder` has files in it.
    """
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} isn't empty: give a new folder (--dir)")
    written = []
    for relative, text in files(name, sweet_version).items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(path)
    return written


def _floor(version: str) -> str:
    """The least Sweet the plugin needs: this one's release (major.minor), as the plugin
    API it's written for came with it. (From a development build of the next release, its
    development builds too, which pip installs only when they're named.)"""
    from packaging.version import InvalidVersion, Version

    try:
        v = Version(version)
    except InvalidVersion:
        return ""
    if v.local and v.release == (0,):  # (0+unknown: Sweet run from its source, unbuilt)
        return ""
    major, minor = (*v.release, 0)[:2]
    return f">={major}.{minor}" + (".dev0" if v.is_prerelease else "")


PYPROJECT = """\
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "{dist}"
version = "0.1.0"
description = "A Sweet Data plugin"
readme = "README.md"
requires-python = ">=3.12"
# (The Sweets it works with: one that isn't doesn't load it, and says why)
dependencies = ["sweet-data{floor}"]

[project.optional-dependencies]
test = ["pytest"]

# How Sweet finds the plugin: its name, and the module Sweet imports
[project.entry-points."sweet.plugins"]
{plugin} = "{module}"
"""

README = """\
# {dist}

A plugin for [Sweet Data](https://github.com/rich-iannone/sweet-data). It adds:

- a step, `zscore`: `zscore fare into fare_z` makes `fare_z`, of `fare` as z-scores
- a reader of `.psv` files (values separated by `|`)
- a `sweet compile` target: `sweet compile clean.sweet.yaml --to markdown` writes the
  pipeline's steps as a Markdown list
- a viewer panel, *Spread* (press `I` in the viewer): the quartiles of the cursor's column

## Trying it

```bash
pip install -e '.[test]'
sweet plugins list        # {plugin}, and what it adds
sweet plugins doctor      # anything wrong with it
pytest
```

## Making it yours

It's all in `src/{module}/__init__.py`. Change each thing, or delete it, and rename what
you keep: two plugins can't add a step (or a reader, a target, a panel) of the same name.
Sweet's guide to plugins says what each decorator takes: {guide}
"""

MODULE = '''\
"""{dist}: a Sweet Data plugin.

Sweet imports this module (the entry point in pyproject.toml names it) the first time it
needs a step type, a reader, and so on, and what's registered here is the plugin's:
`sweet plugins list` shows it, and `sweet plugins doctor` checks it. It imports nothing of
Sweet's but `sweet.plugin`, the plugin API.
"""

from __future__ import annotations

import polars as pl

from sweet import plugin


# -- A step: `zscore fare into fare_z` ---------------------------------------------------


@plugin.step_type("zscore")
class ZScore(plugin.StepType):
    """A column's values as z-scores: how many standard deviations each is from the mean."""

    # The step's line is its verb, its required params in order, then any options, each
    # as its name and value: `zscore fare` or `zscore fare into fare_z`
    required = ("column",)
    options = ("into",)
    column_params = ("column",)
    example = "zscore fare into fare_z"

    def apply(self, df, params):
        """The step, done to a DataFrame (or a LazyFrame: it works on either)."""
        column, into = pl.col(params["column"]), self._into(params)
        return df.with_columns(((column - column.mean()) / column.std()).alias(into))

    def to_polars(self, params):
        """The same, as Polars code (for `sweet compile`, and the steps panel's code)."""
        column = f"pl.col({params['column']!r})"
        z = f"(({column} - {column}.mean()) / {column}.std())"
        return f"df.with_columns({z}.alias({self._into(params)!r}))"

    def to_sql(self, params, input_ref, columns):
        """The same, as DuckDB SQL reading `input_ref` (or None, if it has no SQL)."""
        column, into = plugin.sql_name(params["column"]), plugin.sql_name(self._into(params))
        return (
            f"SELECT *, ({column} - AVG({column}) OVER ()) / STDDEV_SAMP({column}) OVER () "
            f"AS {into} FROM {input_ref}"
        )

    def explain(self, df, params):
        """Why the step failed on `df`, in plainer words than Polars' error (or None)."""
        dtype = df.collect_schema().get(params["column"])
        if dtype is not None and not dtype.is_numeric():
            return f"{params['column']} is {dtype}, not numbers"
        return None

    def _into(self, params):
        return params.get("into") or f"{params['column']}_z"


# -- A reader: .psv files -----------------------------------------------------------------


@plugin.reader(
    "psv",
    extensions=".psv",
    # (How a script reads the file; without it, the script calls read_psv)
    code=lambda path: f"pl.read_csv({path!r}, separator='|')",
    scan=lambda path, **options: pl.scan_csv(path, separator="|", **options),
)
def read_psv(path, **options):
    """A file of values separated by |, with the columns' names on its first line."""
    return pl.read_csv(path, separator="|", **options)


# -- A `sweet compile --to markdown` target ------------------------------------------------


@plugin.exporter("markdown")
def to_markdown(pipeline):
    """The pipeline's steps, as a Markdown list."""
    source = (pipeline.source or {}).get("path", "the data")
    lines = [f"# {pipeline.name or 'Pipeline'}", "", f"From `{source}`:", ""]
    for i, step in enumerate(pipeline.active_steps, 1):
        lines.append(f"{i}. `{step.label}`" + (f": {step.note}" if step.note else ""))
    return "\\n".join(lines) + "\\n"


# -- A viewer panel: the cursor's column's spread -----------------------------------------


@plugin.panel("spread", title="Spread", follows="column")
def spread(data):
    """The quartiles of the cursor's column, and a box of them."""
    if data.column is None:
        return "Move to a column of numbers"
    values = data.collect()[data.column].drop_nulls()
    if not values.dtype.is_numeric():
        return f"{data.column} is {values.dtype}, not numbers"
    if values.is_empty():
        return f"{data.column} has no values"
    labels = ("min", "25%", "median", "75%", "max")
    stats = [float(values.quantile(q, "linear")) for q in (0, 0.25, 0.5, 0.75, 1)]
    text = "\\n".join(f"{label:>6}  {value:,.4g}" for label, value in zip(labels, stats))
    return plugin.PanelView(text=f"{data.column}\\n\\n{text}", svg=_box(stats))


def _box(stats):
    """A box plot of the quartiles, as an SVG."""
    low, high = stats[0], stats[-1]

    def x(value):
        return 20 + 360 * (value - low) / ((high - low) or 1)

    q0, q1, q2, q3, q4 = (round(x(v), 1) for v in stats)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="80" viewBox="0 0 400 80">'
        '<rect width="400" height="80" fill="white"/>'
        f'<line x1="{q0}" x2="{q4}" y1="40" y2="40" stroke="#555" stroke-width="2"/>'
        f'<rect x="{q1}" y="18" width="{q3 - q1}" height="44" fill="#cfe3ff" stroke="#246"/>'
        f'<line x1="{q2}" x2="{q2}" y1="18" y2="62" stroke="#246" stroke-width="4"/>'
        "</svg>"
    )
'''

TESTS = '''\
"""Tests of {dist}'s step, reader, `sweet compile` target, and panel."""

import polars as pl

import {module}
from sweet import Workspace, plugin


def test_zscore():
    ws = Workspace().load_df(pl.DataFrame({"fare": [1.0, 2.0, 3.0]}))
    ws.do("zscore fare into fare_z")
    assert ws.df["fare_z"].to_list() == [-1.0, 0.0, 1.0]
    # (Its Polars code does the same)
    df = pl.DataFrame({"fare": [1.0, 2.0, 3.0]})
    code = {module}.ZScore().to_polars({"column": "fare", "into": "fare_z"})
    assert eval(code, {"pl": pl, "df": df})["fare_z"].to_list() == [-1.0, 0.0, 1.0]


def test_psv(tmp_path):
    path = tmp_path / "a.psv"
    path.write_text("a|b\\n1|x\\n2|y\\n")
    ws = Workspace().load(path)
    assert ws.df.columns == ["a", "b"]


def test_markdown():
    ws = Workspace().load_df(pl.DataFrame({"fare": [1.0, 2.0, 3.0]}))
    ws.do("zscore fare")
    assert "1. `zscore fare`" in {module}.to_markdown(ws.pipeline())


def test_spread():
    view = {module}.spread(plugin.PanelData(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), column="x"))
    assert "median" in view.text
    assert view.svg.startswith("<svg")
'''
