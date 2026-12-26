"""Pipelines: an ordered list of steps over a source, persisted as YAML.

A pipeline is what a Sweet session *means*: where the data came from and every
step applied to it. It can be saved (``pipeline.sweet.yaml``), replayed on new
data, and exported as a Polars script or a DuckDB SQL query. A sheet made in Sweet
(`sweet new`, say) has no file behind it, so its pipeline keeps its data as the source
(see `sweet.core.create`). A sheet a SQL query made of other sheets has the query as its
source, with their pipelines (see `sweet.core.queries`).

Example file::

    version: 2
    name: clean-orders
    source:
      path: orders.csv
      format: csv
    steps:
      - do: filter revenue > 0
        id: 3f2a1c9e
      - do: "cast created_at: Date"
        id: 8b1d0e4f
      - id: 5c0d2b7a
        kind: edit_cell
        params:
          row: 12
          column: region
          value: West

A step is written as its line (see `sweet.core.text_form`) where one says it exactly, with
any `params` the line doesn't say beside it, and otherwise by its `kind` and `params`.
(Version 1 files have no lines, so a pipeline without any is still written as version 1.)

A pipeline can also say how its data is shown as a table: its `table:` steps (see
`sweet.core.table_steps`), written as the data steps are, make a Great Tables table of the
data steps' result. (A file with a table is version 3.)

    table:
      - do: title 'Orders' subtitle 'Paid, by region'
        id: 2e9c0a41
      - do: format revenue currency USD
        id: 7a1f3b5d

And it can say how its data is plotted: its `plot:`, a histogram, a scatter plot, or a line
chart of the result's columns (see `sweet.core.plots`). (A file with a plot is version 4.)

    plot:
      kind: scatter
      x: Temp
      y: Ozone
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import polars as pl

from . import databases, queries, studies
from .create import inline_code, inline_sql, is_inline, read_inline
from .io import READERS, format_for_path, read_file
from .plots import Figure, Plot, figure
from .registry import Registry
from .steps import STEP_TYPES, NotExportable, Step, StepError, q
from .table_steps import (
    TableStep,
    is_table_path,
    python_table,
    r_raw,
    r_string,
    r_table,
)

PIPELINE_VERSION = 4
PIPELINE_SUFFIX = ".sweet.yaml"
#: The steps whose Polars code runs DuckDB
DUCKDB_STEPS = ("sql", "tabulate")
#: What `sweet compile --to` writes without a plugin
TARGETS = ("polars", "python", "r", "sql", "dbt", "marimo")


@dataclass
class Pipeline:
    """A source plus ordered steps.

    Attributes:
        steps: Steps in application order (disabled steps are skipped).
        source: Where the input comes from, e.g. ``{"path": "a.csv", "format": "csv"}``,
            or ``{"path": "shop.duckdb", "format": "duckdb", "table": "orders"}``, or
            ``{"data": "<CSV text>", "format": "csv"}`` for data kept in the pipeline
            (read with `schema`). ``None`` means the input DataFrame must be supplied
            to `run()`.
        name: Optional pipeline name.
        schema: Optional input schema ({column: dtype name}), used for SQL
            rendering and for detecting input drift.
        requires: Plugins the pipeline depends on ({name: version spec}).
        table: Table steps, which make a table of the steps' result (disabled ones are
            skipped).
        plot: How the steps' result is plotted, if it is.
    """

    steps: list[Step] = field(default_factory=list)
    source: dict[str, Any] | None = None
    name: str | None = None
    schema: dict[str, str] | None = None
    requires: dict[str, str] = field(default_factory=dict)
    table: list[TableStep] = field(default_factory=list)
    plot: Plot | None = None

    @property
    def active_steps(self) -> list[Step]:
        return [s for s in self.steps if s.enabled]

    @property
    def active_table(self) -> list[TableStep]:
        return [s for s in self.table if s.enabled]

    # -- execution -------------------------------------------------------------

    def load_source(self, *, beside: str | Path | None = None) -> pl.DataFrame:
        """The pipeline's input, read from its source. (The files a query's sheets read are
        looked for `beside` a file, if they're missing here.)"""
        if is_inline(self.source):
            return read_inline(self.source, self.schema)
        if queries.is_query(self.source):
            return queries.read(self.source, beside=beside)
        if databases.is_database_source(self.source):
            try:
                return databases.read_source(self.source)
            except ValueError as e:
                raise StepError(str(e)) from e
        if not self.source or "path" not in self.source:
            raise StepError("Pipeline has no file source; pass a DataFrame to run()")
        return read_file(self.source["path"], self.source.get("format"))

    def run(self, df: pl.DataFrame | None = None, *, upto: int | None = None) -> pl.DataFrame:
        """Apply the pipeline's steps.

        Args:
            df: Input data. Loaded from `source` if omitted.
            upto: Only apply the first `upto` steps (counting disabled ones),
                to view the data at an intermediate point.
        """
        if df is None:
            df = self.load_source()
        for step in self.steps[:upto]:
            if step.enabled:
                df = step.apply(df)
        return df

    def build_table(self, df: pl.DataFrame | None = None) -> Any:
        """The pipeline's table: the steps' result (on `df`, or the source), made a GT
        table by the table steps."""
        from .table_steps import build_table

        return build_table(self.run(df), self.table)

    def build_plot(self, df: pl.DataFrame | None = None) -> Figure:
        """The pipeline's plot of the steps' result (on `df`, or the source), as a figure to
        draw (see `sweet.core.plots`).

        Raises:
            StepError: If it has no plot, or the plot's columns aren't in the result.
        """
        if self.plot is None:
            raise StepError("The pipeline has no plot")
        return figure(self.plot, self.run(df))

    # -- export ----------------------------------------------------------------

    def to_polars_script(self, *, output: str | None = None) -> str:
        """Render a standalone Python script that reproduces the pipeline's data (and
        saves it at `output`)."""
        return self._python_script(output, table=False)

    def to_python_script(self, *, output: str | None = None) -> str:
        """Render a standalone Python script that makes the pipeline's data and then, if
        it has table steps, its table, with Great Tables. `output` is where the script
        saves the table, if it's a table's file (.html, .docx, ...), or else the data.
        With no table steps it's the Polars script."""
        return self._python_script(output, table=True)

    def _python_script(self, output: str | None, *, table: bool) -> str:
        table_steps = self.active_table if table else []
        # (A table's file is the table, with table steps or without, as in `sweet do -o`)
        saves_table = table and bool(output) and is_table_path(output, bool(table_steps))
        imports, code = self._data_code()
        table_imports, table_lines = (
            python_table(table_steps, output if saves_table else None, self.result_schema())
            if table_steps or saves_table
            else ([], [])
        )
        imports += table_imports
        save = []
        if output and not saves_table:
            from .io import WRITERS

            writer = WRITERS.get(format_for_path(output, WRITERS))
            imports += writer.imports
            save = ["", writer.code(output)]
        lines = ["import polars as pl", *sorted(set(imports)), "", *code, *save]
        if table_lines:
            lines += ["", "# The table", *table_lines]
        return "\n".join(lines) + "\n"

    def to_r_script(self, *, output: str | None = None) -> str:
        """Render an R script that makes the pipeline's data with DuckDB (running the
        pipeline's SQL) and its table with gt, saving the table at `output` if given.
        A table step Sweet can't write in R is a comment saying so (see
        `sweet.core.table_steps.r_untranslated`).

        Raises:
            NotExportable: If the data can't be made in DuckDB: a step has no SQL, or the
                source is a database server or a file DuckDB doesn't read.
        """
        source = self.source or {}
        fmt = source.get("format")
        if databases.is_database_source(source) and fmt in databases.SERVERS:
            raise NotExportable(
                f"The R script reads its data with DuckDB, which it can't from a {fmt} server: "
                "export the pipeline's SQL and run it there"
            )
        if not queries.loads_itself(self.source) and self._sql_source_ref() == q("input"):
            what = f"a {fmt} source" if fmt else "a pipeline without a source"
            raise NotExportable(f"The R script reads its data with DuckDB, which can't read {what}")
        sql = self.to_sql()
        connect = "dbConnect(duckdb())"
        if fmt == "duckdb":
            connect = f"dbConnect(duckdb(), dbdir = {r_string(source['path'])}, read_only = TRUE)"
        # (A mock study is made in R, and its datasets registered in DuckDB by name)
        study = studies.r_code(source) if fmt == "trialforge" else []
        lines = [
            f"# Made by Sweet from pipeline '{self.name}'" if self.name else "# Made by Sweet",
            "library(DBI)",
            "library(duckdb)",
            "library(gt)",
            "",
            f"con <- {connect}",
            *study,
            f"df <- dbGetQuery(con, {r_raw(sql)})",
            "dbDisconnect(con, shutdown = TRUE)",
            "",
            *r_table(self.table, output),
        ]
        return "\n".join(lines) + "\n"

    def _sql_ctes(
        self, source_ref: str | None = None, *, source_query: str | None = None
    ) -> tuple[list[tuple[str, str]], str]:
        """[(cte name, query)] for the source (`source_query`, or all of `source_ref`) and
        each active step, plus the last name.

        Raises:
            NotExportable: If any active step has no SQL rendering.
        """
        inputs = [c for step, c in zip(self.steps, self.input_columns()) if step.enabled]
        ctes = [("source", source_query or f"SELECT * FROM {source_ref}")]
        prev = q("source")
        problems = []
        for i, (step, columns) in enumerate(zip(self._code_steps(), inputs), 1):
            try:
                ctes.append((f"step_{i}", step.to_sql(prev, columns)))
            except NotExportable as e:
                problems.append(str(e))
            prev = q(f"step_{i}")
        if problems:
            raise NotExportable("\n".join(problems))
        return ctes, ctes[-1][0]

    def input_columns(self) -> list[list[str] | None]:
        """Each step's input columns (None where they aren't known: with no source schema,
        after a step that fails on it, or after a pivot, whose columns are its data's
        values). A step that's switched off sees the input of the step after it."""
        return [columns for columns, _ in self._inputs()]

    def result_schema(self) -> pl.Schema | None:
        """The types of the steps' result, where they're known (as `input_columns` knows
        the steps' columns)."""
        return self._stages()[1]

    def _inputs(self) -> list[tuple[list[str] | None, pl.Schema | None]]:
        """Each step's input columns (see `input_columns`) and, where they're known, its
        input's types."""
        return self._stages()[0]

    def _stages(self) -> tuple[list[tuple[list[str] | None, pl.Schema | None]], pl.Schema | None]:
        """Each step's input (as `_inputs`), and the types of the steps' result."""
        columns = list(self.schema) if self.schema else None
        sample = self._empty_input()
        inputs = []
        for step in self.steps:
            inputs.append((columns, sample.schema if sample is not None else None))
            if not step.enabled:
                continue
            if step.kind in STEP_TYPES and step.type.columns_from_data:
                sample, columns = None, None
                continue
            try:
                sample = step.apply(sample) if sample is not None else None
                columns = sample.columns if sample is not None else None
            except StepError:
                sample, columns = None, None
        return inputs, sample.schema if sample is not None else None

    def _code_steps(self) -> list[Step]:
        """The active steps, for their code: a tabulate with its input's types, where the
        source's schema says them (else the types it recorded)."""
        steps = []
        for step, (_, schema) in zip(self.steps, self._inputs()):
            if not step.enabled:
                continue
            columns = step.params.get("columns") if step.kind == "tabulate" else None
            columns = [columns] if isinstance(columns, str) else columns
            if schema is not None and columns and all(c in schema for c in columns):
                dtypes = {c: str(schema[c]) for c in columns}
                step = replace(step, params={**step.params, "dtypes": dtypes})
            steps.append(step)
        return steps

    def to_sql(self, *, source_ref: str | None = None) -> str:
        """Render the pipeline as a single DuckDB query built from CTEs.

        Args:
            source_ref: SQL expression for the input relation. Defaults to a
                DuckDB table function reading the source file (or, for data kept in
                the pipeline, its values).

        Raises:
            NotExportable: If any active step has no SQL rendering.
        """
        if source_ref is None:
            ctes, last = self._sql_ctes(source_query=self._source_sql())
        else:
            ctes, last = self._sql_ctes(source_ref)
        notes = ["", *(step.note for step in self.active_steps)]  # (The source has none)
        body = ",\n  ".join(
            (f"-- {note}\n  " if note else "") + f"{q(name)} AS ({query})"
            for (name, query), note in zip(ctes, notes)
        )
        return f"WITH\n  {body}\nSELECT * FROM {q(last)}"

    def _source_sql(self) -> str:
        """The query of the pipeline's source alone: reading its file (or making the data it
        keeps, or running its query of other sheets)."""
        if is_inline(self.source):
            return inline_sql(self.source, self.schema)
        if queries.is_query(self.source):
            return queries.to_sql(self.source)
        return f"SELECT * FROM {self._sql_source_ref()}"

    def to_dbt(self, *, source_name: str = "raw", table: str | None = None) -> str:
        """Render the pipeline as a dbt model (SQL over ``{{ source(...) }}``).

        Pair it with a sources entry declaring `source_name`.`table` (see
        `to_dbt_sources()`).

        Raises:
            NotExportable: If any active step has no SQL rendering.
        """
        table = table or self.name or "data"
        ref = f"{{{{ source('{source_name}', '{table}') }}}}"
        ctes, last = self._sql_ctes(ref)
        lines = [f"-- Generated by Sweet from pipeline '{self.name or table}'", ""]
        lines.append("with")
        for i, (name, query) in enumerate(ctes):
            comma = "," if i < len(ctes) - 1 else ""
            step = self.active_steps[i - 1] if i else None
            lines.append(f"-- {step.label if step else 'source'}")
            lines += [f"-- {step.note}"] if step and step.note else []
            lines.append(f"{q(name)} as (\n    {query}\n){comma}")
        lines.append(f"select * from {q(last)}")
        return "\n".join(lines) + "\n"

    def to_dbt_sources(self, *, source_name: str = "raw", table: str | None = None) -> str:
        """A dbt `sources.yml` declaring the pipeline's input."""
        from yaml12 import format_yaml

        table = table or self.name or "data"
        entry: dict[str, Any] = {"name": table}
        if self.source and ("path" in self.source or "uri" in self.source):
            entry["meta"] = {"sweet_source": self.source.get("path") or self.source["uri"]}
            if "table" in self.source:
                entry["meta"]["sweet_table"] = self.source["table"]
        if self.schema:
            entry["columns"] = [{"name": c, "data_type": t} for c, t in self.schema.items()]
        sources = {"version": 2, "sources": [{"name": source_name, "tables": [entry]}]}
        return format_yaml(sources).rstrip("\n") + "\n"

    def to_marimo(self) -> str:
        """Render the pipeline as a marimo notebook: one cell per step.

        Each step produces its own frame (`df_1`, `df_2`, ...), because marimo
        cells can't redefine each other's variables.
        """
        steps = self._code_steps()
        extra, load_lines = self._load_code("df_0")
        extra = list(dict.fromkeys([*extra, *self._plugin_imports(steps, bool(load_lines))]))
        uses_duckdb = any(s.kind in DUCKDB_STEPS for s in steps) or "import duckdb" in extra
        imports = ["import polars as pl"] + (["import duckdb"] if uses_duckdb else [])
        imports += [i for i in extra if i != "import duckdb"]
        modules = ", ".join(["pl"] + (["duckdb"] if uses_duckdb else []))
        modules += "".join(f", {i.split()[-1]}" for i in extra if i != "import duckdb")

        def cell(args: str, body: list[str], returns: str) -> list[str]:
            return [
                "",
                "@app.cell",
                f"def _({args}):",
                *[f"    {line}" if line else "" for line in body],
                f"    return ({returns},)",
                "",
            ]

        out = ["import marimo", "", '__generated_with = "sweet"', "app = marimo.App()", ""]
        out += cell("", imports, modules)
        if load_lines:
            body = load_lines
        elif self.source and "path" in self.source:
            body = [f"df_0 = {self._read_code()}"]
        else:
            body = ["df_0 = pl.DataFrame()  # replace with your input data"]
        out += cell(modules, [*body, "df_0"], "df_0")
        for i, step in enumerate(steps, 1):
            body = [f"# Step {i}: {step.label}", *([f"# {step.note}"] if step.note else [])]
            body.append("def _step(df):")
            body += [f"    {line}" for line in step.to_polars_statements().splitlines()]
            body += ["    return df", "", f"df_{i} = _step(df_{i - 1})", f"df_{i}"]
            out += cell(f"df_{i - 1}, {modules}", body, f"df_{i}")
        out += ["", 'if __name__ == "__main__":', "    app.run()", ""]
        return "\n".join(out)

    def _data_code(self, *, sheet: str | None = None) -> tuple[list[str], list[str]]:
        """(imports, statements) making the pipeline's data as `df`: reading its source, then
        each active step. (`sheet` names the sheet it makes, in the steps' comments.)"""
        steps = self._code_steps()
        imports, lines = self._load_code("df")
        imports += self._plugin_imports(steps, bool(lines))
        if any(s.kind in DUCKDB_STEPS for s in steps):
            imports.append("import duckdb")
        if not lines and self.source and "path" in self.source:
            lines = [f"df = {self._read_code()}"]
        elif not lines:
            lines = ["df = ...  # input DataFrame"]
        for i, step in enumerate(steps, 1):
            which = f"{sheet}, step" if sheet else "Step"
            lines += ["", f"# {which} {i}: {step.label}"]
            lines += [f"# {step.note}"] if step.note else []
            lines.append(step.to_polars_statements())
        return imports, lines

    def _plugin_imports(self, steps: list[Step], loads_itself: bool) -> list[str]:
        """What the steps' code imports beyond Polars (a plugin's step's module, say), and
        what the source's reader's code does (unless the source `loads_itself`)."""
        imports = [i for step in steps for i in step.type.imports]
        if not loads_itself and self.source and "path" in self.source:
            fmt = self.source.get("format") or format_for_path(self.source["path"])
            imports += READERS.get(fmt).imports if fmt in READERS else []
            imports += ["import glob"] if self.source.get("union_by_name") else []
        return imports

    def _read_code(self) -> str:
        """Polars code reading the pipeline's file source (its files, matched by column
        name, if it read them so)."""
        path = self.source["path"]
        fmt = self.source.get("format") or format_for_path(path)
        if self.source.get("union_by_name"):
            from .sources import union_code

            return union_code(path, fmt)
        return READERS.get(fmt).code(path)

    def _load_code(self, var: str) -> tuple[list[str], list[str]]:
        """(imports, statements) reading a database source (or making the data a pipeline
        keeps, or running its query of other sheets) into `var`; empty for files."""
        if is_inline(self.source):
            return inline_code(self.source, self.schema, var)
        if queries.is_query(self.source):
            return queries.load_code(self.source, var)
        if not databases.is_database_source(self.source):
            return [], []
        return databases.load_code(self.source, var)

    def _sql_source_ref(self) -> str:
        if databases.is_database_source(self.source):
            return databases.sql_ref(self.source) or q("input")
        if not self.source or "path" not in self.source:
            return q("input")
        path = self.source["path"].replace("'", "''")
        fmt = self.source.get("format") or format_for_path(path)
        fn = {"csv": "read_csv_auto", "parquet": "read_parquet", "json": "read_json_auto",
              "ndjson": "read_json_auto"}.get(fmt)  # fmt: skip
        if fn is None:
            return q("input")
        if self.source.get("union_by_name"):
            return f"{fn}('{path}', union_by_name = true)"
        return f"{fn}('{path}')"

    def _empty_input(self) -> pl.DataFrame | None:
        """An empty frame with the input schema, for propagating column names."""
        if not self.schema:
            return None
        from .steps import parse_dtype

        try:
            return pl.DataFrame(schema={c: parse_dtype(t) for c, t in self.schema.items()})
        except StepError:
            return None

    # -- serialization ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        steps = [_step_dict(s) for s in self.steps]
        version = (
            4 if self.plot else 3 if self.table else 2 if any("do" in s for s in steps) else 1
        )
        d: dict[str, Any] = {"version": version}
        if self.name:
            d["name"] = self.name
        requires = {**self.plugins_needed(), **self.requires}
        if requires:
            d["requires"] = requires
        if self.source:
            d["source"] = dict(self.source)
        if self.schema:
            d["schema"] = dict(self.schema)
        d["steps"] = steps
        if self.table:
            d["table"] = [_step_dict(s) for s in self.table]
        if self.plot:
            d["plot"] = self.plot.to_dict()
        return d

    def plugins_needed(self) -> dict[str, str]:
        """The packages of the plugins whose steps (or reader of its source) the pipeline
        uses, each with the version installed as the least it needs. (The pipeline's file
        says them as its `requires:`, with any others it was given.)"""
        from .plugins import requires_of

        formats = []
        if self.source and isinstance(self.source.get("path"), str):
            try:
                formats.append(self.source.get("format") or format_for_path(self.source["path"]))
            except ValueError:
                pass
        return requires_of([s.kind for s in self.steps], formats)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Pipeline:
        from .plugins import check_requires

        version = d.get("version", PIPELINE_VERSION)
        if version > PIPELINE_VERSION:
            raise StepError(
                f"Pipeline file version {version} is newer than this Sweet supports "
                f"({PIPELINE_VERSION}). Upgrade Sweet to run it."
            )
        # (Before the steps are read: a plugin's step's line doesn't read without it)
        check_requires(d.get("requires"))
        table = d.get("table") or []
        if not isinstance(table, list):
            raise StepError("A pipeline's table: is a list of table steps")
        return cls(
            steps=[Step.from_dict(s) for s in d.get("steps") or []],
            source=d.get("source"),
            name=d.get("name"),
            schema=d.get("schema"),
            requires=dict(d.get("requires") or {}),
            table=[TableStep.from_dict(s) for s in table],
            plot=Plot.from_dict(d["plot"]) if d.get("plot") is not None else None,
        )

    def to_yaml(self) -> str:
        from yaml12 import format_yaml

        # (yaml12 leaves off the last line's newline, which a text file ends with)
        return format_yaml(self.to_dict()).rstrip("\n") + "\n"

    @classmethod
    def from_yaml(cls, text: str) -> Pipeline:
        from yaml12 import parse_yaml

        data = parse_yaml(text)
        if not isinstance(data, dict):
            raise StepError("Pipeline YAML must be a mapping")
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_yaml())
        return path

    @classmethod
    def load(cls, path: str | Path) -> Pipeline:
        return cls.from_yaml(Path(path).read_text())


@dataclass(frozen=True)
class Exporter:
    """A target a plugin adds to `sweet compile --to`: a function of the pipeline that
    returns it as another tool's code (or another file's text)."""

    name: str
    export: Callable[[Pipeline], str]


#: The targets plugins add to `sweet compile --to` (Sweet's own are `TARGETS`)
EXPORTERS: Registry[Exporter] = Registry("exporter")


def _step_dict(step: Step | TableStep) -> dict[str, Any]:
    """A step as the pipeline file writes it: its line (and the params the line doesn't
    say), if a line says it exactly; else its kind and params."""
    from .text_form import exact_line

    exact = exact_line(step)
    if exact is None:
        return step.to_dict()
    line, extras = exact
    d: dict[str, Any] = {"do": line, "id": step.id}
    if extras:
        d["params"] = extras
    return {**d, **{k: v for k, v in step.to_dict().items() if k not in ("id", "kind", "params")}}
