"""Demonstrations: a pipeline file played a step at a time, each step captioned with
what it does.

A demonstration (a *lesson*) is an ordinary pipeline file whose steps have notes::

    name: tidy-signups
    source:
      path: signups.csv
    steps:
      - do: dedupe email keep last
        note: People who signed up twice keep their latest row.

`sweet demo lesson.sweet.yaml` opens it in the viewer before its first step, and the
person steps through it, each step's diff in the grid under its caption (see
`sweet.ui.viewer`). `sweet demo --print`, and an agent without a viewer, read it as text
(`to_text`), and `sweet demo --json` as data (`to_dict`). A caption is the step's label
and what it did, in words: "dedupe email keep last: removes 14 of 2,310 rows".
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import polars as pl

from .create import is_inline
from .databases import is_database_source
from .diff import TableDiff, diff_step
from .pipeline import Pipeline
from .queries import describe, is_query, loads_itself
from .steps import Step, StepError


def effect(step: Step, diff: TableDiff) -> str:
    """What `step` did, in words, from its `diff` (see `TableDiff.effect`)."""
    if step.kind == "move" and not diff.has_changes:
        return "reorders the columns"
    renamed = step.params.get("mapping") if step.kind == "rename" else None
    return diff.effect(renamed=renamed if isinstance(renamed, dict) else None)


def caption(step: Step, diff: TableDiff) -> str:
    """A step's caption: its label and what it did."""
    return f"{step.label}: {effect(step, diff)}"


def source_path(pipeline: Pipeline, lesson: str | Path | None = None) -> str | None:
    """The file a pipeline reads (its database, for a database source), or None for one
    that keeps its data. A relative path missing from the working directory is looked for
    beside the lesson file, where a lesson and its data usually travel together."""
    source = pipeline.source or {}
    path = source.get("path") or source.get("uri")
    if is_inline(source) or not path:
        return None
    if lesson is not None and "://" not in path and not Path(path).is_absolute():
        beside = Path(lesson).parent / path
        if not Path(path).exists() and beside.exists():
            return str(beside)
    return str(path)


def load_input(
    pipeline: Pipeline, lesson: str | Path | None = None, input: str | None = None
) -> pl.DataFrame:
    """The data a lesson starts from: `input` if given, else its pipeline's source (see
    `source_path`).

    Raises:
        StepError: If there's no data to start from, or it can't be read.
    """
    from .sources import is_database, open_source

    source = pipeline.source or {}
    if input is None and loads_itself(source):
        return pipeline.load_source(beside=lesson)
    target = input or source_path(pipeline, lesson)
    if target is None:
        raise StepError("The lesson has no data to start from: give it some with --input")
    database = is_database(target)
    try:
        frame = open_source(
            target,
            format=None if input else source.get("format"),
            table=source.get("table") if database else None,
            query=source.get("query") if database else None,
            union_by_name=bool(source.get("union_by_name")) and input is None,
        ).frame
    except (OSError, ValueError) as e:
        raise StepError(f"Couldn't read {target}: {e}") from e
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def walk(pipeline: Pipeline, frame: pl.DataFrame) -> Iterator[tuple[Step, TableDiff]]:
    """Each enabled step of `pipeline` with its diff, applying them in turn to `frame`.

    Raises:
        StepError: At the first step that fails (after yielding the ones before it).
    """
    for step in pipeline.active_steps:
        diff = diff_step(frame, step)
        yield step, diff
        frame = step.apply(frame)
        if isinstance(frame, pl.LazyFrame):
            frame = frame.collect()


def where(pipeline: Pipeline, input: str | None = None) -> str:
    """Where a lesson's data comes from, as its first line says: `input` if given, else
    its pipeline's source (as the file has it)."""
    if input is not None:
        return input
    source = pipeline.source or {}
    if is_inline(source):
        return "the data it keeps"
    if is_query(source):
        return describe(source)
    path = source.get("path") or source.get("uri")
    if not path:
        return "data given with --input"
    if is_database_source(source) and source.get("table"):
        study = source["format"] == "trialforge"  # (Its name is all of it)
        return f"{source['table']} in {path if study else Path(path).name}"
    return str(path)


def outline(pipeline: Pipeline) -> str:
    """A lesson's steps and notes, numbered (without running them)."""
    lines = []
    for n, step in enumerate(pipeline.active_steps, 1):
        lines.append(f"{n}. {step.label}")
        if step.note:
            lines.append(f"   {step.note}")
    return "\n".join(lines)


def title(pipeline: Pipeline, lesson: str | Path | None = None) -> str:
    """A lesson's name: its pipeline's, or else its file's."""
    if pipeline.name:
        return pipeline.name
    if lesson is None:
        return "lesson"
    return Path(lesson).name.removesuffix(".yaml").removesuffix(".yml").removesuffix(".sweet")


def to_dict(
    pipeline: Pipeline,
    frame: pl.DataFrame,
    *,
    lesson: str | Path | None = None,
    input: str | None = None,
) -> dict:
    """A lesson as data, run on `frame` (read from `input`, if it was given): each step's
    label, effect, and note, the shape it leaves, and, if a step fails, which and why."""
    steps = pipeline.active_steps
    result: dict = {
        "lesson": title(pipeline, lesson),
        "on": where(pipeline, input),
        "rows": frame.height,
        "columns": frame.width,
        "length": len(steps),
        "steps": [],
    }
    last = None
    try:
        for step, diff in walk(pipeline, frame):
            result["steps"].append(
                {"label": step.label, "effect": effect(step, diff), "note": step.note}
            )
            last = diff
    except StepError as e:
        failing = steps[len(result["steps"])]
        result["failed"] = {
            "step": len(result["steps"]) + 1, "label": failing.label, "error": why(failing, e)
        }  # fmt: skip
        return result
    if last is not None and last.after is not None:
        names = [c for c in last.after.collect_schema().names() if not c.startswith("__sweet_")]
        result["after"] = {"rows": last.rows_after, "columns": len(names)}
    return result


def to_text(
    pipeline: Pipeline,
    frame: pl.DataFrame,
    *,
    lesson: str | Path | None = None,
    input: str | None = None,
) -> str:
    """A lesson as text: each step's caption and note, numbered, run on `frame` (read
    from `input`, if it was given)."""
    return as_text(to_dict(pipeline, frame, lesson=lesson, input=input))


def as_text(played: dict) -> str:
    """`to_dict`'s account of a lesson, as `to_text` tells it."""
    count = f"{played['length']} step{'s' * (played['length'] != 1)}"
    start = f"{count} on {played['on']} ({shape(played['rows'], played['columns'])})"
    lines = [f"{played['lesson']}: {start}", ""]
    for i, step in enumerate(played["steps"], 1):
        lines.append(f"{i}. {step['label']}: {step['effect']}")
        if step["note"]:
            lines.append(f"   {step['note']}")
    if failed := played.get("failed"):
        lines.append(f"{failed['step']}. {failed['label']}: fails here: {failed['error']}")
    elif after := played.get("after"):
        lines += ["", f"After {count}: {shape(after['rows'], after['columns'])}"]
    return "\n".join(lines)


def why(step: Step, error: Exception) -> str:
    """Why `step` failed, without the "Step '…' failed: " its error starts with."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    return text.removeprefix(f"Step '{step.label}' failed: ")


def shape(rows: int, columns: int) -> str:
    """E.g. "2,310 rows × 6 columns"."""
    return f"{rows:,} row{'s' * (rows != 1)} × {columns} column{'s' * (columns != 1)}"
