"""Sweet's plugin API: what a plugin uses to add step types, readers, writers, sources of
tables, `sweet compile` targets, viewer panels, stream sources, and subcommands.

A plugin is a package with an entry point in the `sweet.plugins` group, naming the module
Sweet imports (see `sweet.core.plugins`). Its module registers what it adds with these
decorators, and imports nothing else of Sweet's, so it keeps working as Sweet changes
inside: this module is the API, and `API_VERSION` says which it is.

    from sweet import plugin

    @plugin.step_type("zscore")
    class ZScore(plugin.StepType):
        required = ("column",)
        options = ("into",)
        column_params = ("column",)
        example = "zscore fare into fare_z"

        def apply(self, df, params): ...

`sweet plugins new` writes a plugin's package to start from, and `sweet plugins doctor`
checks one. What a plugin adds runs inside Sweet's governance: its steps are journaled and
audited as every step is, and agents see their results only as masking allows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import polars as pl

from .core.io import READERS, WRITERS, Reader, Writer
from .core.panels import FOLLOWS, PANELS, Panel, PanelData, PanelView
from .core.pipeline import EXPORTERS, TARGETS, Exporter, Pipeline
from .core.steps import STEP_TYPES, NotExportable, Step, StepError, StepType, q
from .core.stream import STREAM_SOURCES, StreamSource
from .core.table_sets import SOURCES, Source

__all__ = [
    "API_VERSION",
    "NotExportable",
    "PanelData",
    "PanelView",
    "Pipeline",
    "Step",
    "StepError",
    "StepType",
    "StreamSource",
    "command",
    "exporter",
    "panel",
    "reader",
    "source",
    "sql_name",
    "step_type",
    "stream_source",
    "writer",
]

#: The plugin API's version: it goes up when something here changes in a way a plugin
#: written for the last one would notice
API_VERSION = 1

_VERB = re.compile(r"[a-z][a-z0-9_]*")
_PARAM = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TARGET = re.compile(r"[a-z][a-z0-9_-]*")


def sql_name(name: str) -> str:
    """A column's name as SQL writes it (quoted), for a step type's `to_sql`."""
    return q(name)


def _owner(obj: Any) -> str | None:
    from .core.plugins import owner_of

    return owner_of(getattr(obj, "__module__", "") or "")


def step_type(kind: str) -> Callable[[type[StepType]], type[StepType]]:
    """Add a step type: a `StepType` subclass, registered under `kind`, the verb its line
    starts with.

    The class says its params: `required` (given in order, in its line), `options` (given
    after them, each as its name and value), `column_params` (the params that name a
    column), and `column_list_params` (the params that are lists of columns). It needs
    `apply` (the step, done to a DataFrame or LazyFrame) and should have `to_polars` (the
    same as Polars code, for scripts); `to_sql` and `describe` are optional. A line reads
    other values as words or 'quoted text', numbers, true, false, null, and lists in
    brackets: `zscore fare into fare_z`.

    Raises:
        ValueError: If `kind` or a param's name can't be read in a line, or the verb is
            one of Sweet's own.
    """
    from .core.text_form import FORMS, TABLE_FORMS

    if not _VERB.fullmatch(kind):
        raise ValueError(
            f"A step type's kind is the verb its line starts with: a lowercase word, not {kind!r}"
        )
    if kind in FORMS or kind in TABLE_FORMS:
        raise ValueError(
            f"'{kind}' is one of Sweet's own steps: a plugin's has to be called something else"
        )

    def register(cls: type[StepType]) -> type[StepType]:
        if not (isinstance(cls, type) and issubclass(cls, StepType)):
            raise TypeError(f"@plugin.step_type({kind!r}) goes on a plugin.StepType subclass")
        params = [*cls.required, *cls.options]
        bad = [p for p in params if not _PARAM.fullmatch(p)]
        if bad:
            raise ValueError(
                f"The step type '{kind}' has params a line can't name: {', '.join(bad)}"
            )
        if len(set(params)) < len(params):
            raise ValueError(
                f"The step type '{kind}' names a param twice in required and options"
            )
        unknown = [p for p in (*cls.column_params, *cls.column_list_params) if p not in params]
        if unknown:
            raise ValueError(
                f"The step type '{kind}' has column_params that aren't its params: "
                + ", ".join(unknown)
            )
        cls.kind = kind
        STEP_TYPES.register(kind, cls(), owner=_owner(cls))
        return cls

    return register


def _extensions(extensions: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(extensions, str):
        extensions = (extensions,)
    return tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions)


def _call(fn: Callable[..., Any], *args: str) -> tuple[Callable[[str], str], tuple[str, ...]]:
    """The code calling `fn` from its module (for scripts), and the import it needs."""
    module = fn.__module__
    name = f"{module}.{fn.__qualname__}"
    return (
        lambda path: f"{name}({', '.join([*args, json.dumps(path)])})",
        (f"import {module}",),
    )


def _call_table(
    fn: Callable[..., Any],
) -> tuple[Callable[[str, str], str], tuple[str, ...]]:
    """The code calling `fn` from its module and taking one of the tables it gives (as a
    DataFrame, if it's a LazyFrame)."""
    called, needs = _call(fn)
    return (lambda where, table: f"{called(where)}[{json.dumps(table)}].lazy().collect()"), needs


def reader(
    name: str,
    *,
    extensions: str | tuple[str, ...] | list[str],
    code: Callable[..., str] | None = None,
    imports: tuple[str, ...] | None = None,
    scan: Callable[..., pl.LazyFrame] | None = None,
    tables: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Add a reader: a function of a file's path (and any options) returning a Polars
    DataFrame, for files with these extensions, as the format `name`.

    `code` is how a script reads the file: a function of the path (a string) returning a
    Polars expression that reads it. By default the script calls the function, importing
    its module.
    `scan` is a function returning a LazyFrame, if the format can be read lazily.

    With `tables=True`, a file holds several tables (a graph's nodes and edges): the
    function returns them as a dict of DataFrames (or LazyFrames) by name, and the file
    opens as a database does, a sheet per table, with Query database running SQL over
    them. `code` is then a function of the path and a table's name; by default a script
    calls the function and takes the table from what it returns.
    """
    if tables:
        return _tables_reader(name, extensions=extensions, code=code, imports=imports)

    def register(fn: Callable[..., Any]) -> Callable[..., Any]:
        def read(path: Any, **options: Any) -> pl.DataFrame:
            out = fn(path, **options)
            if isinstance(out, pl.LazyFrame):
                return out.collect()
            if not isinstance(out, pl.DataFrame):
                raise TypeError(
                    f"The {name} reader gave a {type(out).__name__}, not a Polars DataFrame"
                )
            return out

        called, needs = _call(fn)
        READERS.register(
            name,
            Reader(
                name,
                _extensions(extensions),
                read,
                code or called,
                scan,
                imports=tuple(imports) if imports is not None else (() if code else needs),
            ),
            owner=_owner(fn),
        )
        return fn

    return register


def _tables_reader(
    name: str,
    *,
    extensions: str | tuple[str, ...] | list[str],
    code: Callable[[str, str], str] | None,
    imports: tuple[str, ...] | None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(fn: Callable[..., Any]) -> Callable[..., Any]:
        def read(path: Any, **options: Any) -> pl.DataFrame:
            raise ValueError(
                f"{path} is a {name} file, which holds several tables: open it to read each "
                "as a sheet"
            )

        called, needs = _call_table(fn)
        READERS.register(
            name,
            Reader(
                name,
                _extensions(extensions),
                read,
                code or called,
                imports=tuple(imports) if imports is not None else (() if code else needs),
                tables=fn,
            ),
            owner=_owner(fn),
        )
        return fn

    return register


def source(
    scheme: str,
    *,
    code: Callable[[str, str], str] | None = None,
    imports: tuple[str, ...] | None = None,
    match: Callable[[str], bool] | None = None,
) -> Callable[[Callable[[str], Any]], Callable[[str], Any]]:
    """Add a source of tables: a function of a URL with this scheme (`kaggle://owner/data`)
    returning its tables, as a dict of DataFrames (or LazyFrames) by name.

    The URL opens as a database does: a sheet per table, with Query database running SQL
    over them. `code` is how a script reads a table: a function of the URL and the table's
    name returning a Polars expression; by default the script calls the function and takes
    the table from what it returns. `match` is a function of a URL saying whether the
    source opens it (by default it opens all of the scheme's).

    Raises:
        ValueError: If `scheme` isn't a lowercase word.
    """
    if not _TARGET.fullmatch(scheme):
        raise ValueError(f"A source's scheme is a lowercase word (like kaggle), not {scheme!r}")

    def register(fn: Callable[[str], Any]) -> Callable[[str], Any]:
        called, needs = _call_table(fn)
        SOURCES.register(
            scheme,
            Source(
                scheme,
                fn,
                code or called,
                imports=tuple(imports) if imports is not None else (() if code else needs),
                match=match,
            ),
            owner=_owner(fn),
        )
        return fn

    return register


def writer(
    name: str,
    *,
    extensions: str | tuple[str, ...] | list[str],
    code: Callable[[str], str] | None = None,
    imports: tuple[str, ...] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Add a writer: a function of a DataFrame and a path that saves the DataFrame there, for
    files with these extensions, as the format `name`.

    `code` is how a script saves `df`: a function of the path (a string) returning a
    statement that saves it. By default the script calls the function, importing its
    module.
    """

    def register(fn: Callable[..., Any]) -> Callable[..., Any]:
        called, needs = _call(fn, "df")
        WRITERS.register(
            name,
            Writer(
                name,
                _extensions(extensions),
                fn,
                code or called,
                imports=tuple(imports) if imports is not None else (() if code else needs),
            ),
            owner=_owner(fn),
        )
        return fn

    return register


def exporter(name: str) -> Callable[[Callable[[Pipeline], str]], Callable[[Pipeline], str]]:
    """Add a `sweet compile --to` target: a function of a pipeline that returns it written for
    another tool (as text), which `sweet compile` prints or saves (`-o`).

    Raises:
        ValueError: If `name` isn't a lowercase word, or is one of Sweet's own targets.
    """
    if not _TARGET.fullmatch(name):
        raise ValueError(f"A target's name is a lowercase word (like markdown), not {name!r}")
    if name in TARGETS:
        raise ValueError(
            f"'{name}' is one of `sweet compile`'s own targets: a plugin's has to be called "
            "something else"
        )

    def register(fn: Callable[[Pipeline], str]) -> Callable[[Pipeline], str]:
        EXPORTERS.register(name, Exporter(name, fn), owner=_owner(fn))
        return fn

    return register


def command(cmd: Any) -> Any:
    """Add a subcommand: a click command (or group), which `sweet NAME` runs beside Sweet's
    own, by the command's name.

        @plugin.command
        @click.command(name="geocode")
        @click.argument("path")
        def geocode(path): ...

    Raises:
        TypeError: If `cmd` isn't a click command.
        ValueError: If its name isn't a lowercase word, or is one of Sweet's own commands.
    """
    import click

    from .cli import CLI_COMMANDS, main
    from .core import registry

    if not isinstance(cmd, click.Command):
        raise TypeError(
            "@plugin.command goes on a click command (above @click.command or @click.group)"
        )
    name = cmd.name or ""
    if not _TARGET.fullmatch(name):
        raise ValueError(f"A command's name is a lowercase word (like geocode), not {name!r}")
    if name in main.commands:
        raise ValueError(
            f"'{name}' is one of Sweet's own commands: a plugin's has to be called something else"
        )
    owner = _owner(cmd.callback) if cmd.callback else registry.loading
    CLI_COMMANDS.register(name, cmd, owner=owner)
    return cmd


def panel(
    name: str, *, title: str | None = None, follows: str = "column"
) -> Callable[[Callable[[PanelData], Any]], Callable[[PanelData], Any]]:
    """Add a viewer panel: a function of `PanelData` (the sheet's data, and where the cursor
    is) returning text, or a `PanelView` (text, and an SVG or a PNG).

    The viewer draws it again when what it `follows` changes: "sheet" (the data),
    "column" (the cursor's column, too), or "cell" (the cursor's cell, too).
    """
    if follows not in FOLLOWS:
        raise ValueError(f"A panel follows one of {', '.join(FOLLOWS)}, not {follows!r}")

    def register(fn: Callable[[PanelData], Any]) -> Callable[[PanelData], Any]:
        shown = title or name.replace("_", " ").replace("-", " ").capitalize()
        PANELS.register(name, Panel(name, shown, fn, follows, _summary(fn)), owner=_owner(fn))
        return fn

    return register


def stream_source(
    scheme: str,
) -> Callable[[Callable[..., StreamSource]], Callable[..., StreamSource]]:
    """Add a live stream source: a function of a URL with this scheme (`mqtt://...`) and a
    format, returning a `StreamSource` whose `batches()` yields lists of rows."""

    def register(fn: Callable[..., StreamSource]) -> Callable[..., StreamSource]:
        STREAM_SOURCES.register(scheme.lower(), fn, owner=_owner(fn))
        return fn

    return register


def _summary(fn: Any) -> str:
    """The first line of a function's docstring."""
    doc = (getattr(fn, "__doc__", None) or "").strip()
    return doc.split("\n\n")[0].replace("\n", " ").strip()
