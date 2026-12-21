"""Mock clinical studies from trialforge, opened as a database of their datasets.

A ``trialforge://`` target names a study design (an archetype) and, as a query string, the
study's size, seed, ID, and any of the design's controls. It opens as a sheet for each of
the study's datasets, ADaM (ADSL, ADAE, ...) and then SDTM (DM, AE, ...), and Query
database runs DuckDB SQL over all of them. A value in the query string is read as JSON
(``ratio=[1,2]``, ``ni_margin=null``) or else is text (``indication=hypertension``).

A study without a seed gets one, which the sheets' source records (so a pipeline made
from it makes the same study again): ``trialforge://parallel_continuous`` opens as
``trialforge://parallel_continuous?seed=…``. The same study made twice is the same data
(in Python or R), so studies made in this session are kept and not made again.

Examples of targets::

    trialforge://parallel_continuous
    trialforge://parallel_continuous?seed=1
    trialforge://parallel_continuous?n=120&seed=7&indication=hypertension&ratio=[1,2]
    trialforge://oncology_solid_tumor?seed=42&os_hr=0.6
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any
from urllib.parse import parse_qsl

import polars as pl

from .databases import _WHOLE, SELECT_ONLY, WHOLE, Database, _statement
from .table_steps import r_string, r_value

SCHEME = "trialforge://"
MISSING = "A trialforge:// study needs trialforge: pip install 'sweet-data[trialforge]'"
#: Studies kept for this session, by design and parameters (each is a few MB)
KEEP = 4

_studies: OrderedDict[str, Any] = OrderedDict()
_lock = threading.Lock()


def parse(target: str) -> tuple[str, dict[str, Any], list[str]]:
    """A target's design, its parameters (values read as JSON, or else text), and the
    query string's parts as written."""
    rest = target.split("://", 1)[1] if "://" in target else target
    design, _, query = rest.partition("?")
    design = design.strip("/")
    parts = [part for part in query.split("&") if part]
    params = {}
    for key, value in parse_qsl(query, keep_blank_values=True):
        try:
            params[key] = json.loads(value)
        except ValueError:
            params[key] = value
    return design, params, parts


def make(design: str, params: dict[str, Any]) -> Any:
    """The trialforge study of `design` with `params` (as `parse` reads them).

    Raises:
        ValueError: If trialforge isn't installed, or doesn't make such a study.
    """
    try:
        import trialforge
    except ImportError:
        raise ValueError(MISSING) from None
    if not design:
        names = ", ".join(trialforge.archetypes())
        raise ValueError(f"Name a study design: {SCHEME}parallel_continuous (or {names})")
    # (A study without a seed is a new one each time)
    key = json.dumps([design, params], sort_keys=True, default=str) if "seed" in params else ""
    with _lock:
        if key in _studies:
            _studies.move_to_end(key)
            return _studies[key]
    try:
        study = trialforge.study(design, **params)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(f"Couldn't make the study: {e}") from None
    with _lock:
        params = {**params, "seed": study.seed}
        _studies[json.dumps([design, params], sort_keys=True, default=str)] = study
        while len(_studies) > KEEP:
            _studies.popitem(last=False)
    return study


def is_adam(name: str) -> bool:
    """Whether a study's dataset is ADaM (whose names start with AD) rather than SDTM."""
    return name.upper().startswith("AD")


class Study(Database):
    """A trialforge study's datasets, as a database's tables: ADaM, then SDTM.

    Attributes:
        target: The study as a ``trialforge://`` target, with its seed.
        study: trialforge's study.
    """

    def __init__(self, target: str, format: str = "trialforge") -> None:
        self.format = format
        self.path = None
        self.design, params, parts = parse(target)
        self.study = make(self.design, params)
        if "seed" not in params:
            parts.append(f"seed={self.study.seed}")
        self.target = SCHEME + self.design + ("?" + "&".join(parts) if parts else "")

    @property
    def name(self) -> str:
        return self.design

    @property
    def label(self) -> str:
        return self.target

    def size(self) -> int:
        return 0  # (Already in memory)

    def datasets(self) -> dict[str, pl.DataFrame]:
        return {**self.study.adam, **self.study.sdtm}

    def tables(self) -> list[str]:
        return list(self.datasets())

    def read(
        self, table: str | None = None, *, query: str | None = None, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        if query is not None:
            frame = self._query(query)
        elif table in self.datasets():
            frame = self.datasets()[table].clone()  # (A sheet's edits don't reach the study)
        else:
            raise self._no_table(table)
        return frame.lazy() if lazy else frame

    def _query(self, query: str) -> pl.DataFrame:
        import duckdb

        con = duckdb.connect()
        try:
            for name, frame in self.datasets().items():
                con.register(name, frame)
            statements = con.extract_statements(query)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError(SELECT_ONLY)
            sql = f"SELECT * FROM (\n{_statement(statements[0].query)}\n)"
            return pl.from_arrow(con.sql(sql).to_arrow_table()).cast(WHOLE)
        except duckdb.Error as e:
            raise ValueError(str(e)) from None
        finally:
            con.close()


# -- pipelines -------------------------------------------------------------------------


def load_code(source: dict[str, Any], var: str = "df") -> tuple[list[str], list[str]]:
    """Python (imports, statements) that make a study's dataset (or query) into `var`."""
    design, params, _ = parse(source["uri"])
    args = ", ".join([repr(design), *(f"{k}={v!r}" for k, v in params.items())])
    table = source.get("table")
    if source.get("query") is None:
        where = "adam" if is_adam(table) else "sdtm"
        return ["import trialforge as tf"], [f"{var} = tf.study({args}).{where}[{table!r}]"]
    return ["import duckdb", "import trialforge as tf"], [
        f"study = tf.study({args})",
        "con = duckdb.connect()",
        "for name, data in {**study.adam, **study.sdtm}.items():",
        "    con.register(name, data)",
        f"{var} = con.sql({source['query']!r}).pl().cast({_WHOLE})",
    ]


def r_code(source: dict[str, Any], con: str = "con") -> list[str]:
    """R lines that make a study and register its dataset (or, for a query, all of them)
    in the DuckDB connection `con`, by name."""
    design, params, _ = parse(source["uri"])
    args = ", ".join([r_string(design), *(f"{k} = {r_value(v)}" for k, v in params.items())])
    lines = [f"study <- trialforge::study({args})"]
    table = source.get("table")
    if source.get("query") is None:
        where = "adam" if is_adam(table) else "sdtm"
        dataset = f"study${where}[[{r_string(table)}]]"
        return [*lines, f"duckdb_register({con}, {r_string(table)}, {dataset})"]
    return [
        *lines,
        "datasets <- c(study$adam, study$sdtm)",
        f"for (name in names(datasets)) duckdb_register({con}, name, datasets[[name]])",
    ]
