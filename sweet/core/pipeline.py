"""Pipelines: an ordered list of steps over a source, persisted as YAML.

A pipeline is what a Sweet session *means*: where the data came from and every
step applied to it. It can be saved (``pipeline.sweet.yaml``), replayed on new
data, and exported as a Polars script or a DuckDB SQL query. A sheet made in Sweet
(`sweet new`, say) has no file behind it, so its pipeline keeps its data as the source
(see `sweet.core.create`).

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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from . import databases
from .create import inline_code, inline_sql, is_inline, read_inline
from .io import READERS, format_for_path, read_file
from .steps import STEP_TYPES, NotExportable, Step, StepError, q

PIPELINE_VERSION = 2
PIPELINE_SUFFIX = ".sweet.yaml"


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
    """

    steps: list[Step] = field(default_factory=list)
    source: dict[str, Any] | None = None
    name: str | None = None
    schema: dict[str, str] | None = None
    requires: dict[str, str] = field(default_factory=dict)

    @property
    def active_steps(self) -> list[Step]:
        return [s for s in self.steps if s.enabled]

    # -- execution -------------------------------------------------------------

    def load_source(self) -> pl.DataFrame:
        if is_inline(self.source):
            return read_inline(self.source, self.schema)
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

    # -- export ----------------------------------------------------------------

    def to_polars_script(self, *, output: str | None = None) -> str:
        """Render a standalone Python script that reproduces the pipeline."""
        steps = self.active_steps
        imports, load = self._load_code("df")
        if any(s.kind == "sql" for s in steps):
            imports.append("import duckdb")
        lines = ["import polars as pl", *sorted(set(imports)), ""]

        if load:
            lines += load
        elif self.source and "path" in self.source:
            path = self.source["path"]
            fmt = self.source.get("format") or format_for_path(path)
            lines.append(f"df = {READERS.get(fmt).code(path)}")
        else:
            lines.append("df = ...  # input DataFrame")

        for i, step in enumerate(steps, 1):
            lines.append("")
            lines.append(f"# Step {i}: {step.label}")
            lines += [f"# {step.note}"] if step.note else []
            lines.append(step.to_polars_statements())

        if output:
            from .io import WRITERS

            lines.append("")
            lines.append(WRITERS.get(format_for_path(output, WRITERS)).code(output))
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
        for i, (step, columns) in enumerate(zip(self.active_steps, inputs), 1):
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
        columns = list(self.schema) if self.schema else None
        sample = self._empty_input()
        inputs = []
        for step in self.steps:
            inputs.append(columns)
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
        return inputs

    def to_sql(self, *, source_ref: str | None = None) -> str:
        """Render the pipeline as a single DuckDB query built from CTEs.

        Args:
            source_ref: SQL expression for the input relation. Defaults to a
                DuckDB table function reading the source file (or, for data kept in
                the pipeline, its values).

        Raises:
            NotExportable: If any active step has no SQL rendering.
        """
        if source_ref is None and is_inline(self.source):
            ctes, last = self._sql_ctes(source_query=inline_sql(self.source, self.schema))
        else:
            ctes, last = self._sql_ctes(source_ref or self._sql_source_ref())
        notes = ["", *(step.note for step in self.active_steps)]  # (The source has none)
        body = ",\n  ".join(
            (f"-- {note}\n  " if note else "") + f"{q(name)} AS ({query})"
            for (name, query), note in zip(ctes, notes)
        )
        return f"WITH\n  {body}\nSELECT * FROM {q(last)}"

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
        steps = self.active_steps
        extra, load_lines = self._load_code("df_0")
        uses_duckdb = any(s.kind == "sql" for s in steps) or "import duckdb" in extra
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
            path = self.source["path"]
            fmt = self.source.get("format") or format_for_path(path)
            body = [f"df_0 = {READERS.get(fmt).code(path)}"]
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

    def _load_code(self, var: str) -> tuple[list[str], list[str]]:
        """(imports, statements) reading a database source (or making the data a pipeline
        keeps) into `var`; empty for files."""
        if is_inline(self.source):
            return inline_code(self.source, self.schema, var)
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
        d: dict[str, Any] = {"version": PIPELINE_VERSION if any("do" in s for s in steps) else 1}
        if self.name:
            d["name"] = self.name
        if self.requires:
            d["requires"] = dict(self.requires)
        if self.source:
            d["source"] = dict(self.source)
        if self.schema:
            d["schema"] = dict(self.schema)
        d["steps"] = steps
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Pipeline:
        version = d.get("version", PIPELINE_VERSION)
        if version > PIPELINE_VERSION:
            raise StepError(
                f"Pipeline file version {version} is newer than this Sweet supports "
                f"({PIPELINE_VERSION}). Upgrade Sweet to run it."
            )
        return cls(
            steps=[Step.from_dict(s) for s in d.get("steps") or []],
            source=d.get("source"),
            name=d.get("name"),
            schema=d.get("schema"),
            requires=dict(d.get("requires") or {}),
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


def _step_dict(step: Step) -> dict[str, Any]:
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
