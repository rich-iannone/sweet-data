"""Workspace: High-level programmatic API for Sweet data operations.

This module provides the `Workspace` class — a standalone engine that can be used
headlessly (without the TUI), by AI agents via MCP, or programmatically in scripts.
It wraps the existing Workbook/Sheet/Transform core with a fluent API and
operation journaling for undo/redo.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import polars as pl

from .journal import Journal
from .pipeline import Pipeline
from .plots import Figure, Plot, check_plot, figure
from .rules import Rule, RuleChange, Violation
from .steps import (
    NotExportable,
    Step,
    StepError,
    drill_keys,
    frame_schema,
    rows_filter_step,
)
from .table_steps import TableStep, any_step, check_step, check_table
from .transforms import TransformStep, compute_dataframe_hash, generate_polars_code
from .workbook import Sheet, Workbook

ROW_ID_COLUMN = "__sweet_row"


#: Why a table step has no data diff
_TABLE_NOT_DATA = "A table step changes how the table looks, not the data: see table_preview"


def _copies(steps: list[TableStep]) -> list[TableStep]:
    """Copies of table steps (so one list's changes don't reach another's)."""
    return copy.deepcopy(steps)


def _enabled(transform_steps: list[TransformStep]) -> list[TransformStep]:
    """Transform steps whose underlying step is enabled."""
    return [
        t for t in transform_steps if (t.metadata or {}).get("step", {}).get("enabled", True)
    ]


#: Signature for workspace event listeners: ``listener(event_type, details)``.
Listener = Callable[[str, dict[str, Any]], None]


class OperationKind(str, Enum):
    """Types of operations that can be journaled."""

    LOAD = "load"
    TRANSFORM = "transform"
    SCHEMA_CHANGE = "schema_change"
    BRANCH = "branch"
    SWITCH_SHEET = "switch_sheet"
    ADD_SHEET = "add_sheet"
    REMOVE_SHEET = "remove_sheet"
    EXPORT = "export"
    SYNTHESIZE = "synthesize"
    IMPUTE = "impute"
    AUGMENT = "augment"
    RECIPE = "recipe"
    TABLE = "table"
    PLOT = "plot"


@dataclass
class Operation:
    """A single journaled operation with undo support.

    Attributes:
        id: Unique identifier for this operation.
        timestamp: When the operation was performed.
        kind: The type of operation.
        sheet: Name of the sheet this operation targeted.
        expr: Expression string (for transforms).
        metadata: Additional context about the operation.
        input_hash: Hash of the data before the operation.
        output_hash: Hash of the data after the operation.
        snapshot: DataFrame snapshot before the operation (for undo).
        author: Who performed the operation ("human", "agent:<name>", ...).
        step: The applied step as a dict, for step-based operations.
        transform_step: The TransformStep this operation appended to its sheet.
        redo_snapshot: DataFrame state after the operation, kept once undone (for redo).
        table_snapshot: The sheet's table steps before the operation, for a change to
            them (they're the operation's undo; the data stays as it is).
        redo_table: The table steps after it, kept once undone (for redo).
        plot_snapshot: The sheet's plot before a change to it (a PLOT operation's undo).
        redo_plot: The plot after it, kept once undone (for redo).
    """

    id: str
    timestamp: datetime
    kind: OperationKind
    sheet: str
    expr: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    input_hash: str = ""
    output_hash: str = ""
    snapshot: pl.DataFrame | pl.LazyFrame | None = field(default=None, repr=False)
    author: str = "human"
    step: dict[str, Any] | None = None
    transform_step: TransformStep | None = field(default=None, repr=False)
    redo_snapshot: pl.DataFrame | pl.LazyFrame | None = field(default=None, repr=False)
    steps_snapshot: list[TransformStep] | None = field(default=None, repr=False)
    redo_steps: list[TransformStep] | None = field(default=None, repr=False)
    table_snapshot: list[TableStep] | None = field(default=None, repr=False)
    redo_table: list[TableStep] | None = field(default=None, repr=False)
    plot_snapshot: Plot | None = field(default=None, repr=False)
    redo_plot: Plot | None = field(default=None, repr=False)


@dataclass
class Proposal:
    """A step that has been suggested (e.g. by an agent) but not applied.

    A sheet's pending proposals stack: each applies on top of the ones before it. (A
    proposed table step stacks on the sheet's table steps and the table steps proposed
    before it.)

    Attributes:
        id: Proposal id.
        sheet: Sheet the step would apply to.
        step: The proposed step.
        author: Who proposed it.
        created: When it was proposed.
        status: "pending", then "accepted", "rejected", or "dropped" (a change before it
            made it fail; `reason` says how).
        reason: Why it was dropped.
        decided_by: Who accepted or rejected it, or whose change dropped it.
        guard: What it does to its sheet's rules (`Workspace.set_rules`), on top of the
            proposals before it: the rules it breaks, makes worse or better, or fixes. None
            for a sheet without rules, or a table step.
    """

    id: str
    sheet: str
    step: Step | TableStep
    author: str
    created: datetime
    status: str = "pending"
    reason: str = ""
    decided_by: str = ""
    guard: list[RuleChange] | None = None


class Workspace:
    """High-level programmatic API for Sweet data operations.

    The Workspace is the primary interface for both human-driven (TUI/CLI) and
    agent-driven (MCP/SDK) data work. It manages sheets, tracks operations
    with full undo/redo, and produces reproducible transformation code.

    Examples:
        >>> ws = Workspace()
        >>> ws.load("sales.csv")
        >>> ws.transform("df.filter(pl.col('revenue') > 1000)")
        >>> ws.branch("high-revenue")
        >>> ws.export("filtered.parquet")
        >>> print(ws.history())
    """

    def __init__(self) -> None:
        self._workbook = Workbook()
        self._journal: list[Operation] = []
        self._redo_stack: list[Operation] = []
        self._version_store: Any = None  # Lazy-loaded VersionStore
        self._pattern_store: Any = None  # Lazy-loaded PatternStore
        self._learning_enabled: bool = True  # Track usage patterns
        self.audit = Journal()  # Append-only, hash-chained record of everything
        self._listeners: list[Listener] = []
        self._sources: dict[str, dict[str, Any]] = {}  # sheet -> source description
        self._proposals: dict[str, Proposal] = {}  # Pending, oldest first
        self._decided: dict[str, Proposal] = {}  # The last DECIDED_KEPT decided, oldest first
        self._live: dict[str, Any] = {}  # sheet -> LiveTable (for streaming sheets)
        self._streams: dict[str, Any] = {}  # sheet -> StreamSource
        self._databases: dict[str, Any] = {}  # database path or URI -> Database
        self._rules: dict[str, tuple[list[Rule], str | None]] = {}  # sheet -> rules, from
        self._derived: dict[str, dict[str, Any]] = {}  # sheet -> where `derive_sheet` made it

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def current_sheet_name(self) -> str | None:
        """Name of the active sheet."""
        return self._workbook.current_sheet_name

    @property
    def current_sheet(self) -> Sheet | None:
        """The active Sheet object."""
        return self._workbook.current_sheet

    @property
    def sheet_names(self) -> list[str]:
        """List of all sheet names in the workspace."""
        return self._workbook.get_sheet_names()

    @property
    def df(self) -> pl.DataFrame | None:
        """The active sheet's DataFrame (convenience accessor)."""
        sheet = self.current_sheet
        return sheet.df if sheet else None

    @property
    def lazy(self) -> pl.LazyFrame | None:
        """The active sheet's data as a LazyFrame (its plan, if the sheet is lazy)."""
        sheet = self.current_sheet
        return sheet.lf if sheet else None

    @property
    def shape(self) -> tuple[int, int] | None:
        """Shape (rows, cols) of the active sheet's data.

        For lazy sheets this counts rows without materializing the data.
        """
        sheet = self.current_sheet
        if sheet is None or not sheet.has_data():
            return None
        if sheet.is_lazy:
            lf = sheet.lf
            rows = lf.select(pl.len()).collect(engine="streaming").item()
            return (rows, len(lf.collect_schema()))
        return sheet.df.shape

    @property
    def schema(self) -> dict[str, str]:
        """Schema of the active sheet as `{column: dtype}`."""
        sheet = self.current_sheet
        return sheet.get_schema() if sheet else {}

    # -------------------------------------------------------------------------
    # Events
    # -------------------------------------------------------------------------

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Call `listener(event_type, details)` after every workspace change.

        Event types: "load", "step", "undo", "redo", "branch", "switch",
        "export", and the other `OperationKind` values.

        Returns:
            A function that unsubscribes the listener.
        """
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def _emit(self, event: str, details: dict[str, Any]) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, details)
            except Exception:
                pass  # A broken listener must never break the engine

    # -------------------------------------------------------------------------
    # Steps & Pipelines
    # -------------------------------------------------------------------------

    def apply_step(
        self,
        step: Step | TableStep | dict[str, Any],
        *,
        author: str | None = None,
        result: pl.DataFrame | None = None,
    ) -> "Workspace":
        """Apply a step to the active sheet, journaled and undoable.

        A table step (see `sweet.core.table_steps`) goes on the sheet's table steps: it
        changes how the table looks, and leaves the data as it is.

        Args:
            step: A `Step` or `TableStep`, or its dict form
                (``{"kind": "filter", "params": {...}}``, or ``{"do": "title 'Sales'"}``).
            author: Overrides the step's author ("human", "agent:<name>", ...).
            result: The step's output, if it was already computed elsewhere (e.g. by
                the TUI's code panel). The step is journaled as producing it. (On a lazy
                sheet, a LazyFrame is taken as already checked.)

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If no data is loaded, or the step is invalid or fails.
        """
        if isinstance(step, dict):
            step = any_step(step)
        if author is not None:
            step.author = author

        sheet = self._require_active_sheet()
        if not sheet.has_data():
            raise ValueError("No data loaded in active sheet")
        if isinstance(step, TableStep):
            return self._apply_table_step(sheet, step)

        # Lazy sheets stay lazy: the step extends the query plan, and the old
        # plan is the (nearly free) undo snapshot.
        lazy = sheet.is_lazy and (result is None or isinstance(result, pl.LazyFrame))
        input_hash = "" if sheet.is_lazy else compute_dataframe_hash(sheet.df)
        snapshot = sheet.lf if sheet.is_lazy else sheet.df.clone()
        new_df = step.apply(sheet.frame) if result is None else result
        if lazy and result is None:
            self._probe(step, new_df)

        step_dict = step.to_dict()
        sheet.frame = new_df
        new_schema = new_df.collect_schema() if lazy else new_df.schema
        transform_step = self._transform_step(step, new_schema, input_hash)
        metadata = {
            k: v for k, v in transform_step.metadata.items() if k not in ("step", "op_expr")
        }
        op_expr = transform_step.metadata.get("op_expr", transform_step.expr)
        sheet.transform_steps.append(transform_step)

        self._record_operation(
            kind=OperationKind.TRANSFORM,
            sheet=sheet.name,
            expr=op_expr,
            metadata=metadata,
            input_hash=input_hash,
            output_hash="" if lazy else compute_dataframe_hash(new_df),
            snapshot=snapshot,
            author=step.author,
            step=step_dict,
            transform_step=transform_step,
        )

        if self._learning_enabled and step.kind not in ("sql", "manual"):
            try:
                from .patterns import observe_transform

                before = (
                    snapshot.collect_schema()
                    if isinstance(snapshot, pl.LazyFrame)
                    else snapshot.schema
                )
                schema = {col: str(dtype) for col, dtype in before.items()}
                observe_transform(
                    self._get_pattern_store(), op_expr, schema, description=step.description
                )
            except Exception:
                pass  # Learning is best-effort, never block transforms

        return self

    def _apply_table_step(self, sheet: Sheet, step: TableStep) -> "Workspace":
        check_step(sheet.frame, sheet.table_steps, step)
        self._set_table(
            sheet, [*_copies(sheet.table_steps), step], step.label, step.author, step.to_dict()
        )
        return self

    def _set_table(
        self,
        sheet: Sheet,
        steps: list[TableStep],
        description: str,
        author: str,
        step: dict[str, Any] | None = None,
    ) -> None:
        """Give `sheet` these table steps, journaled (and undoable) as one operation."""
        before = sheet.table_steps
        sheet.table_steps = steps
        self._record_operation(
            kind=OperationKind.TABLE,
            sheet=sheet.name,
            metadata={"description": description, "table": [s.to_dict() for s in steps]},
            author=author,
            step=step,
            table_snapshot=before,
        )

    def table_steps(self, sheet_name: str | None = None) -> list[TableStep]:
        """The sheet's table steps (copies: change them through the workspace)."""
        return _copies(self._sheet(sheet_name).table_steps)

    def stacked_table(
        self, sheet_name: str | None = None, *, until: str | None = None
    ) -> list[TableStep]:
        """The sheet's table steps, then the pending table steps proposed for it (those
        before proposal `until`, if given)."""
        sheet = self._sheet(sheet_name)
        steps = _copies(sheet.table_steps)
        for proposal in self.pending(sheet.name):
            if proposal.id == until:
                break
            if isinstance(proposal.step, TableStep):
                steps.append(proposal.step)
        return steps

    def build_table(self, sheet_name: str | None = None, *, rows: int | None = None) -> Any:
        """The sheet's table: its data (the first `rows`, if given) as a GT table, made
        by its table steps."""
        from .table_steps import build_table

        sheet = self._sheet(sheet_name)
        if not sheet.has_data():
            raise ValueError("No data loaded in the sheet")
        frame = sheet.frame if rows is None else sheet.frame.head(rows)
        return build_table(frame, sheet.table_steps)

    def set_plot(
        self,
        plot: Plot | dict[str, Any] | None,
        *,
        sheet_name: str | None = None,
        author: str = "human",
    ) -> "Workspace":
        """Give a sheet (default: active) a plot (a `Plot`, or its mapping), in place of any
        it has, or with None, take its plot away: journaled, so it's undone as a step is.

        Raises:
            StepError: If the plot isn't one, or its columns aren't the sheet's numbers or
                dates.
        """
        sheet = self._sheet(sheet_name)
        if not sheet.has_data():
            raise ValueError("No data loaded in the sheet")
        if plot is not None and not isinstance(plot, Plot):
            plot = Plot.from_dict(plot)
        if plot is not None:
            check_plot(plot, frame_schema(sheet.frame))
        if plot == sheet.plot:
            return self
        before, sheet.plot = sheet.plot, plot
        self._record_operation(
            kind=OperationKind.PLOT,
            sheet=sheet.name,
            metadata={
                "description": plot.describe() if plot else f"no plot (was {before.describe()})",
                "plot": plot.to_dict() if plot else None,
            },
            author=author,
            plot_snapshot=before,
        )
        return self

    def plot(self, sheet_name: str | None = None) -> Plot | None:
        """The sheet's plot, if it has one."""
        return self._sheet(sheet_name).plot

    def build_plot(self, sheet_name: str | None = None) -> Figure:
        """The sheet's plot of its data, as a figure to draw (see `sweet.core.plots`).

        Raises:
            StepError: If the sheet has no plot, or it doesn't fit the data now (its column
                was dropped, say).
        """
        sheet = self._sheet(sheet_name)
        if sheet.plot is None:
            raise StepError("The sheet has no plot")
        if not sheet.has_data():
            raise ValueError("No data loaded in the sheet")
        return figure(sheet.plot, sheet.frame)

    def table_preview(
        self,
        step: TableStep,
        *,
        sheet_name: str | None = None,
        stacked: bool = False,
        rows: int = 20,
        until: str | None = None,
    ) -> Any:
        """The table with `step` added (on the sheet's first `rows`), without adding it.
        With `stacked`, the pending proposals (before `until`) are taken as accepted.

        Raises:
            StepError: If the step doesn't fit the data, or the table fails with it.
        """
        from .table_steps import build_table

        sheet = self._sheet(sheet_name)
        if stacked:
            frame, steps = self.stacked_frame(sheet.name, until=until), self.stacked_table(
                sheet.name, until=until
            )
        else:
            frame, steps = sheet.frame, _copies(sheet.table_steps)
        head = frame.head(rows)
        head = head.collect() if isinstance(head, pl.LazyFrame) else head
        check_step(head, steps, step)
        return build_table(head, [*steps, step])

    def amend_step(self, step: Step, *, author: str | None = None) -> "Workspace":
        """Replace the step just applied to the active sheet, without a new undo entry.

        Repeated small edits (moving a column one place at a time) become one step,
        which one undo reverses.

        Raises:
            ValueError: If the last change wasn't a step on the active sheet, or the new
                step fails.
        """
        if author is not None:
            step.author = author
        sheet = self._require_active_sheet()
        op = self._journal[-1] if self._journal else None
        if (
            op is None
            or op.sheet != sheet.name
            or op.transform_step is None
            or op.steps_snapshot is not None
            or not sheet.transform_steps
            or sheet.transform_steps[-1] is not op.transform_step
        ):
            raise ValueError("The last change isn't a step that can be amended")

        lazy = isinstance(op.snapshot, pl.LazyFrame)
        new_df = step.apply(op.snapshot)
        if lazy:
            self._probe(step, new_df)
        schema = new_df.collect_schema() if lazy else new_df.schema
        transform_step = self._transform_step(step, schema, op.input_hash)
        sheet.frame = new_df
        sheet.transform_steps[-1] = transform_step
        op.transform_step = transform_step
        op.step = step.to_dict()
        op.expr = transform_step.metadata.get("op_expr", transform_step.expr)
        op.output_hash = "" if lazy else compute_dataframe_hash(new_df)
        op.timestamp = datetime.now(timezone.utc)
        self._audit("amend", sheet.name, {"operation": op.id, "step": op.step}, author=step.author)
        return self

    def record_manual(
        self, df: pl.DataFrame, *, description: str = "Manual edit", author: str = "human"
    ) -> "Workspace":
        """Replace the active sheet's data with `df` as a journaled, undoable change.

        Use this only for changes that can't (yet) be expressed as a step. The
        change is recorded as a non-replayable `manual` step, so exporting or
        replaying the pipeline reports it instead of silently diverging.
        """
        return self.apply_step(
            Step("manual", {"description": description}, author=author), result=df
        )

    #: Rows evaluated to sanity-check a step on a lazy sheet before accepting it.
    LAZY_PROBE_ROWS = 1_000

    @staticmethod
    def _probe(step: Step, lf: pl.LazyFrame) -> None:
        """Evaluate the start of a lazy result so most step errors surface immediately.

        Errors in rows beyond the probe still only appear when those rows are read.
        """
        from .steps import StepError

        try:
            lf.head(Workspace.LAZY_PROBE_ROWS).collect()
        except Exception as e:
            raise StepError(f"Step '{step.label}' failed: {e}") from e

    @staticmethod
    def _transform_step(step: Step, schema: Any, input_hash: str = "") -> TransformStep:
        """The legacy `TransformStep` record for `step` (kept for codegen and history)."""
        metadata: dict[str, Any] = {"description": step.description or step.label}
        if step.kind == "sql":
            # Keep the shape codegen expects for SQL steps
            code = f"-- SQL: {step.params['query']}"
            op_expr = step.params["query"]
            metadata["type"] = "sql"
            metadata["description"] = step.description or f"SQL: {step.params['query']}"
        elif step.kind == "polars":
            code = op_expr = step.params["code"]
        else:
            try:
                code = op_expr = step.to_polars()
            except NotExportable:
                code = op_expr = f"# {step.label} (not reproducible)"
        if op_expr != code:
            metadata["op_expr"] = op_expr
        return TransformStep(
            expr=code,
            input_hash=input_hash,
            output_schema={col: str(dtype) for col, dtype in schema.items()},
            metadata={**metadata, "step": step.to_dict()},
        )

    # -------------------------------------------------------------------------
    # Editing pipelines
    # -------------------------------------------------------------------------

    def steps(self, sheet_name: str | None = None) -> list[Step]:
        """The steps of a sheet (default: active), in order, including disabled ones."""
        return self.pipeline(sheet_name).steps

    def _sheet(self, sheet_name: str | None) -> Sheet:
        name = sheet_name or self.current_sheet_name
        if name is None or name not in self._workbook.sheets:
            raise ValueError("No active sheet. Load data first.")
        return self._workbook.sheets[name]

    def _replay(self, sheet: Sheet, steps: list[Step]) -> tuple[Any, list[TransformStep]]:
        """Apply `steps` to the sheet's base data; returns (frame, transform steps)."""
        if sheet.base is None:
            raise ValueError(
                f"Sheet '{sheet.name}' has changes that aren't steps (e.g. imputation or a "
                "checkout), so its steps can't be replayed or edited."
            )
        frame = sheet.base
        records = []
        for step in steps:
            if step.enabled:
                frame = step.apply(frame)
            schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
            records.append(self._transform_step(step, schema))
        if isinstance(frame, pl.LazyFrame) and steps:
            self._probe(steps[-1], frame)
        return frame, records

    def frame_at(self, index: int, sheet_name: str | None = None) -> Any:
        """The sheet's data after its first `index` steps (time travel; read-only)."""
        sheet = self._sheet(sheet_name)
        steps = self.steps(sheet.name)
        if index >= len(steps):
            return sheet.frame
        frame, _ = self._replay(sheet, steps[: max(index, 0)])
        return frame

    def edit_steps(
        self,
        steps: list[Step],
        *,
        description: str = "Edit steps",
        author: str = "human",
        sheet_name: str | None = None,
    ) -> "Workspace":
        """Replace a sheet's steps and rebuild its data from the base (undoable).

        Raises:
            ValueError: If the sheet can't be rebuilt or a step fails (nothing changes).
        """
        sheet = self._sheet(sheet_name)
        frame, records = self._replay(sheet, steps)
        snapshot, steps_snapshot = sheet.frame, list(sheet.transform_steps)
        sheet.frame = frame
        sheet.transform_steps = records
        self._record_operation(
            kind=OperationKind.TRANSFORM,
            sheet=sheet.name,
            metadata={"description": description, "steps": [s.to_dict() for s in steps]},
            snapshot=snapshot,
            author=author,
            steps_snapshot=steps_snapshot,
        )
        return self

    def _edit(
        self, sheet_name: str | None, change, description: str, author: str, *, table: bool = False
    ) -> "Workspace":
        if table:
            return self._edit_table(sheet_name, change, description, author)
        steps = self.steps(sheet_name)
        new_steps = change(steps)
        return self.edit_steps(new_steps, description=description, author=author, sheet_name=sheet_name)

    def _edit_table(
        self, sheet_name: str | None, change, description: str, author: str
    ) -> "Workspace":
        """Change the sheet's table steps (as `change` says), if the table still makes (or
        didn't before)."""
        sheet = self._sheet(sheet_name)
        new_steps = change(_copies(sheet.table_steps))
        try:
            check_table(sheet.frame, sheet.table_steps)
        except StepError:
            pass  # (The table didn't make before, so the change may be what mends it)
        else:
            check_table(sheet.frame, new_steps)
        self._set_table(sheet, new_steps, description, author)
        return self

    def _in_table(self, step_id: str, sheet_name: str | None) -> bool:
        """Whether `step_id` is one of the sheet's table steps."""
        return any(s.id == step_id for s in self._sheet(sheet_name).table_steps)

    @staticmethod
    def _find(steps: list[Step], step_id: str) -> int:
        for i, s in enumerate(steps):
            if s.id == step_id:
                return i
        raise ValueError(f"No step with id '{step_id}'")

    def toggle_step(
        self, step_id: str, enabled: bool | None = None, *, author: str = "human", sheet_name: str | None = None
    ) -> "Workspace":
        """Enable or disable a step (flip it if `enabled` is None)."""

        def change(steps):
            i = self._find(steps, step_id)
            steps[i].enabled = (not steps[i].enabled) if enabled is None else enabled
            return steps

        table = self._in_table(step_id, sheet_name)
        return self._edit(sheet_name, change, f"Toggle step {step_id}", author, table=table)

    def remove_step(self, step_id: str, *, author: str = "human", sheet_name: str | None = None) -> "Workspace":
        def change(steps):
            del steps[self._find(steps, step_id)]
            return steps

        table = self._in_table(step_id, sheet_name)
        return self._edit(sheet_name, change, f"Remove step {step_id}", author, table=table)

    def move_step(
        self, step_id: str, index: int, *, author: str = "human", sheet_name: str | None = None
    ) -> "Workspace":
        """Move a step to position `index` (0-based) among the sheet's steps (or its
        table steps, for a table step)."""

        def change(steps):
            step = steps.pop(self._find(steps, step_id))
            steps.insert(max(0, min(index, len(steps))), step)
            return steps

        table = self._in_table(step_id, sheet_name)
        description = f"Move step {step_id} to {index}"
        return self._edit(sheet_name, change, description, author, table=table)

    def replace_step(
        self,
        step_id: str,
        step: Step | TableStep,
        *,
        author: str = "human",
        sheet_name: str | None = None,
    ) -> "Workspace":
        """Replace a step (keeping its id and position): a data step with a data step, a
        table step with a table step."""
        table = self._in_table(step_id, sheet_name)
        if table != isinstance(step, TableStep):
            stage = "table step" if table else "data step"
            raise ValueError(f"Step '{step_id}' is a {stage}: replace it with a {stage}")
        if table:
            step.validate(frame_schema(self._sheet(sheet_name).frame))

        def change(steps):
            i = self._find(steps, step_id)
            step.id = step_id
            steps[i] = step
            return steps

        return self._edit(sheet_name, change, f"Edit step {step_id}", author, table=table)

    def insert_step(
        self,
        index: int,
        step: Step | TableStep,
        *,
        author: str = "human",
        sheet_name: str | None = None,
    ) -> "Workspace":
        """Insert a step at `index` among the sheet's steps (or table steps, for a table
        step)."""

        def change(steps):
            steps.insert(max(0, min(index, len(steps))), step)
            return steps

        table = isinstance(step, TableStep)
        if table:
            step.validate(frame_schema(self._sheet(sheet_name).frame))
        return self._edit(sheet_name, change, f"Insert step at {index}", author, table=table)

    def branch_at(self, name: str, index: int, *, sheet_name: str | None = None) -> "Workspace":
        """Create a new sheet from the data after the first `index` steps."""
        sheet = self._sheet(sheet_name)
        if name in self._workbook.sheets:
            raise ValueError(f"Sheet '{name}' already exists")
        frame = self.frame_at(index, sheet.name)
        branch = Sheet(
            name=name,
            transform_steps=list(sheet.transform_steps[: max(index, 0)]),
            parent=sheet,
            base=sheet.base,
        )
        branch.frame = frame
        branch.table_steps = _copies(sheet.table_steps)
        branch.plot = sheet.plot
        self._workbook.sheets[name] = branch
        sheet.branches[name] = branch
        self._workbook.set_current_sheet(name)
        if sheet.name in self._sources:
            self._sources[name] = dict(self._sources[sheet.name])
        if sheet.name in self._rules:  # (A branch is checked against its sheet's rules)
            self._rules[name] = self._rules[sheet.name]
        self._record_operation(
            kind=OperationKind.BRANCH, sheet=name, metadata={"from_sheet": sheet.name, "at_step": index}
        )
        return self

    def derive_sheet(
        self,
        step: Step | dict[str, Any] | str,
        *,
        sheet_name: str | None = None,
        name: str | None = None,
        author: str | None = None,
    ) -> str:
        """Make a new sheet of what `step` makes of a sheet (default: active), which stays
        as it is: a branch of it with the step on the end, such as a frequency sheet (a
        `count` step) or a pivot sheet. The new sheet becomes active, and knows the sheet it
        came from (see `derived_from` and `drill_down`).

        Returns:
            The new sheet's name: `name` (default: the sheet's and the step's kind, like
            `orders_count`), made unique.

        Raises:
            ValueError: For a table step, or a step that fails (no sheet is made).
        """
        step = any_step(step)
        if isinstance(step, TableStep):
            raise ValueError(f"A sheet is made by a data step, not a table step ({step.label})")
        source = self._sheet(sheet_name)
        if not source.has_data():
            raise ValueError("No data loaded in the sheet")
        result = step.apply(source.frame)  # (Before the sheet is made: it may fail)
        if isinstance(result, pl.LazyFrame):
            self._probe(step, result)
        keys = drill_keys(step, frame_schema(source.frame).names())
        spread = {}  # (A pivot's new columns, and the values of `on` they were made of)
        if keys is not None and keys[1] is not None:
            values = source.frame.lazy().select(pl.col(keys[1]).drop_nulls().unique()).collect()
            column = values.to_series()
            spread = dict(zip(column.cast(pl.String).to_list(), column.to_list()))
        name = self._unique_sheet_name(name or f"{source.name}_{step.kind}")
        self.branch_at(name, len(self.steps(source.name)), sheet_name=source.name)
        self._workbook.sheets[name].table_steps = []  # (The sheet's table isn't this one's)
        self._workbook.sheets[name].plot = None  # (Nor its plot)
        self._rules.pop(name, None)  # (Nor are its rules, for other columns)
        self.apply_step(step, author=author, result=result)
        self._derived[name] = {"from": source.name, "step": step.id, "keys": keys, "spread": spread}
        return name

    def derived_from(self, sheet_name: str | None = None) -> str | None:
        """The sheet that a sheet `derive_sheet` made (default: active) came from, while
        that sheet is open and the step that made this one is still on; else None."""
        name = sheet_name or self.current_sheet_name
        origin = self._derived.get(name or "")
        if origin is None or origin["from"] not in self._workbook.sheets:
            return None
        on = any(s.id == origin["step"] and s.enabled for s in self.steps(name))
        return origin["from"] if on else None

    def linked_sheets(self, sheet_name: str | None = None) -> dict[str, str]:
        """The sheets of the other tables of the file, URL, or database a sheet's table is
        from (a graph's edges, for a sheet of its nodes): {table: sheet}, each the first
        sheet of it (not one `derive_sheet` made). Empty for a sheet of a table alone."""
        name = sheet_name or self.current_sheet_name
        source = self._sources.get(name or "") or {}
        where = source.get("path") or source.get("uri")
        if where is None or source.get("table") is None:
            return {}
        out: dict[str, str] = {}
        for other in self._workbook.sheets:
            theirs = self._sources.get(other) or {}
            if other == name or other in self._derived:
                continue
            if (theirs.get("path") or theirs.get("uri")) != where:
                continue
            table = theirs.get("table")
            if theirs.get("format") == source.get("format") and table is not None:
                if table != source["table"]:
                    out.setdefault(table, other)
        return out

    def drill_down(
        self,
        sheet_name: str,
        rows: list[dict[str, Any]],
        *,
        column: str | None = None,
        exclude: bool = False,
        author: str | None = None,
    ) -> Step:
        """Filter the sheet a frequency or pivot sheet came from to the rows behind some of
        its rows (or, with `exclude`, to all the others): those with the values counted,
        or with the pivot's row values, and where `column` is one of the columns the pivot
        made, its value too. `rows` are the sheet's rows (as `{column: value}`).

        A filter made this way replaces the last one from the same sheet, while that's still
        a step of the sheet it filtered (undoably, as any edit of the steps is). The sheet
        filtered (`derived_from`'s) becomes active.

        Returns:
            The filter step.

        Raises:
            ValueError: If the sheet wasn't made by a `count` or `pivot` step (or that's
                off), or the values can't be filtered on.
        """
        source = self.derived_from(sheet_name)
        origin = self._derived.get(sheet_name, {})
        if source is None or origin.get("keys") is None:
            raise ValueError(f"'{sheet_name}' isn't a frequency or pivot sheet of an open sheet")
        keys, on = origin["keys"]
        schema = frame_schema(self._sheet(source).frame)
        missing = [k for k in [*keys, *([on] if on else [])] if k not in schema]
        if missing:
            raise StepError(f"'{source}' has no column {missing[0]!r} now")
        spread = on is not None and column not in keys and column in origin["spread"]
        matches: list[dict[str, Any]] = []
        for row in rows:
            match = {k: row.get(k) for k in keys}
            if spread:
                match[on] = origin["spread"][column]
            if match not in matches:
                matches.append(match)
        step = rows_filter_step(matches, dict(schema), exclude=exclude)
        if author is not None:
            step.author = author
        previous = origin.get("filter")
        if previous is not None and any(s.id == previous for s in self.steps(source)):
            self.replace_step(previous, step, author=step.author, sheet_name=source)
        else:
            self._workbook.set_current_sheet(source)
            try:
                self.apply_step(step)
            except Exception:
                self._workbook.set_current_sheet(sheet_name)
                raise
        self._workbook.set_current_sheet(source)
        origin["filter"] = step.id
        return step

    # -------------------------------------------------------------------------
    # Previews and proposals
    # -------------------------------------------------------------------------

    def preview_step(
        self,
        step: Step | dict[str, Any],
        *,
        sheet_name: str | None = None,
        stacked: bool = False,
    ):
        """What `step` would change, as a `TableDiff` (nothing is applied).

        Args:
            stacked: Preview it on top of the sheet's pending proposals, as a new proposal
                would apply.
        """
        from .diff import diff_step

        if isinstance(step, dict):
            step = any_step(step)
        if isinstance(step, TableStep):
            raise ValueError(_TABLE_NOT_DATA)
        sheet = self._sheet(sheet_name)
        frame = self.stacked_frame(sheet.name) if stacked else sheet.frame
        return diff_step(frame, step)

    def preview_proposal(self, proposal_id: str):
        """What a pending proposal would change, on top of the ones before it."""
        from .diff import diff_step

        proposal = self._get_proposal(proposal_id)
        if isinstance(proposal.step, TableStep):
            raise ValueError(_TABLE_NOT_DATA)
        return diff_step(self.stacked_frame(proposal.sheet, until=proposal_id), proposal.step)

    def preview_table_proposal(self, proposal_id: str, *, rows: int = 20) -> Any:
        """The table a pending table step proposal would make (on the sheet's first
        `rows`), on top of the proposals before it."""
        proposal = self._get_proposal(proposal_id)
        if not isinstance(proposal.step, TableStep):
            raise ValueError("That proposal is a data step: see preview_proposal")
        return self.table_preview(
            proposal.step, sheet_name=proposal.sheet, stacked=True, rows=rows, until=proposal_id
        )

    def stacked_frame(self, sheet_name: str | None = None, *, until: str | None = None):
        """A sheet's data with its pending proposals applied (lazily), up to proposal
        `until` (not included). (Proposed table steps leave the data as it is.)"""
        sheet = self._sheet(sheet_name)
        frame = sheet.frame
        for proposal in self.pending(sheet.name):
            if proposal.id == until:
                break
            if isinstance(proposal.step, Step):
                frame = proposal.step.apply(frame.lazy())
        return frame

    def preview_steps(self, steps: list[Step], *, sheet_name: str | None = None):
        """What replacing a sheet's steps with `steps` would change, as a `TableDiff`.

        Rows are matched by lineage from the sheet's base data where the steps
        preserve it; otherwise only schema and row counts are compared.
        """
        from .diff import diff_frames
        from .steps import keep_lineage

        sheet = self._sheet(sheet_name)
        if sheet.base is None:
            raise ValueError(f"Sheet '{sheet.name}' can't be rebuilt from steps")

        def run(step_list: list[Step]) -> pl.LazyFrame:
            frame = sheet.base.lazy().with_row_index(ROW_ID_COLUMN)
            for step in step_list:
                if step.enabled:
                    frame = keep_lineage(step).apply(frame)
            return frame.lazy()

        old, new = run(self.steps(sheet.name)), run(steps)
        if ROW_ID_COLUMN in old.collect_schema() and ROW_ID_COLUMN in new.collect_schema():
            return diff_frames(old, new, key=[ROW_ID_COLUMN])
        return diff_frames(
            old.drop(ROW_ID_COLUMN, strict=False), new.drop(ROW_ID_COLUMN, strict=False)
        )

    #: Decided proposals kept, for agents waiting on them
    DECIDED_KEPT = 200
    #: Audit actions that change a sheet's data, after which its proposals are checked again
    _RECHECK = frozenset(
        {"step", "transform", "amend", "undo", "redo", "reject", "schema_change", "impute"}
        | {"synthesize", "augment", "recipe", "load", "table"}
    )

    @property
    def proposals(self) -> list[Proposal]:
        """Pending proposals, oldest first."""
        return list(self._proposals.values())

    @property
    def decided(self) -> list[Proposal]:
        """The latest decided proposals (accepted, rejected, or dropped), oldest first."""
        return list(self._decided.values())

    def pending(self, sheet_name: str | None = None) -> list[Proposal]:
        """A sheet's pending proposals (default: active), in the order they apply."""
        name = self._sheet(sheet_name).name
        return [p for p in self._proposals.values() if p.sheet == name]

    def propose(
        self,
        step: Step | TableStep | dict[str, Any],
        *,
        author: str = "human",
        sheet_name: str | None = None,
    ) -> Proposal:
        """Record a step (or table step) as a pending proposal (not applied), on top of the
        sheet's pending ones. Validates it first.

        Raises:
            ValueError: If the step would fail on the sheet's data (with the pending
                proposals applied), or a table step would make the table fail.
        """
        if isinstance(step, dict):
            step = any_step(step)
        sheet = self._sheet(sheet_name)
        if isinstance(step, TableStep):  # (Each raises if the step fails)
            self.table_preview(step, sheet_name=sheet.name, stacked=True)
        else:
            self.preview_step(step, sheet_name=sheet.name, stacked=True)
        step.author = author
        proposal = Proposal(
            id=uuid.uuid4().hex[:8],
            sheet=sheet.name,
            step=step,
            author=author,
            created=datetime.now(timezone.utc),
        )
        if sheet.name in self._rules and isinstance(step, Step):
            proposal.guard = self.guard(step, sheet_name=sheet.name)
        self._proposals[proposal.id] = proposal
        self._audit("propose", sheet.name, {"proposal": proposal.id, "step": step.to_dict()}, author=author)
        return proposal

    def accept(self, proposal_id: str, *, author: str = "human") -> "Workspace":
        """Apply a proposal's step (journaled with the proposer as the step's author).

        Raises:
            ValueError: If a proposal before it on its sheet is still pending (they apply
                in order), or the step fails.
        """
        proposal = self._get_proposal(proposal_id)
        first = self.pending(proposal.sheet)[0]
        if first is not proposal:
            raise ValueError(
                f"Proposals apply in order: accept or reject '{first.step.label}' first"
            )
        # (Out of the stack first, so the change re-checks only the ones after it)
        del self._proposals[proposal_id]
        self._audit("accept", proposal.sheet, {"proposal": proposal_id}, author=author)
        previous = self.current_sheet_name
        self._workbook.set_current_sheet(proposal.sheet)
        try:
            self.apply_step(proposal.step, author=proposal.author)
        except Exception:
            self._proposals = {proposal_id: proposal, **self._proposals}
            raise
        finally:
            if previous in self._workbook.sheets:
                self._workbook.set_current_sheet(previous)
        self._decide(proposal, "accepted", author)
        return self

    def reject(self, proposal_id: str, *, author: str = "human") -> "Workspace":
        """Discard a proposal (any of them: the ones after it are checked again)."""
        proposal = self._get_proposal(proposal_id)
        del self._proposals[proposal_id]
        self._decide(proposal, "rejected", author)
        self._audit("reject", proposal.sheet, {"proposal": proposal_id}, author=author)
        return self

    def _decide(self, proposal: Proposal, status: str, by: str, reason: str = "") -> None:
        proposal.status, proposal.decided_by, proposal.reason = status, by, reason
        self._decided[proposal.id] = proposal
        while len(self._decided) > self.DECIDED_KEPT:
            del self._decided[next(iter(self._decided))]

    def _recheck(self, sheet_name: str, author: str) -> None:
        """Check a sheet's pending proposals again, in order, after a change before them,
        and drop the ones that no longer apply (each `drop` is audited with the reason)."""
        pending = [p for p in self._proposals.values() if p.sheet == sheet_name]
        sheet = self._workbook.sheets.get(sheet_name)
        frame = sheet.frame.lazy() if sheet is not None and sheet.has_data() else None
        table = _copies(sheet.table_steps) if sheet is not None else []
        for proposal in pending:
            try:
                if frame is None:
                    raise ValueError("its sheet is gone")
                if isinstance(proposal.step, TableStep):
                    check_step(frame, table, proposal.step)
                    table.append(proposal.step)
                    continue
                after = proposal.step.apply(frame)
                after = after.lazy() if isinstance(after, pl.DataFrame) else after
                self._probe(proposal.step, after)
            except Exception as e:
                reason = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
                label = proposal.step.label
                reason = reason.removeprefix(f"Step '{label}' failed: ")
                reason = reason.removeprefix(f"Table step '{label}' failed: ")
                del self._proposals[proposal.id]
                self._decide(proposal, "dropped", author, reason)
                payload = {
                    "proposal": proposal.id,
                    "step": proposal.step.to_dict(),
                    "proposer": proposal.author,
                    "reason": reason,
                }
                self._audit("drop", sheet_name, payload, author=author)
                continue
            frame = after

    def _get_proposal(self, proposal_id: str) -> Proposal:
        try:
            return self._proposals[proposal_id]
        except KeyError:
            raise ValueError(f"No proposal with id '{proposal_id}'") from None

    def pipeline(self, sheet_name: str | None = None) -> Pipeline:
        """The steps applied to a sheet (default: active), as a `Pipeline`.

        Transforms recorded without a structured step (e.g. by older code paths)
        are represented as free-form `polars` steps.
        """
        name = sheet_name or self.current_sheet_name
        if name is None or name not in self._workbook.sheets:
            raise ValueError("No active sheet. Load data first.")
        sheet = self._workbook.sheets[name]

        steps = []
        for ts in sheet.transform_steps:
            meta = ts.metadata or {}
            if "step" in meta:
                steps.append(Step.from_dict(meta["step"]))
            elif meta.get("type") == "sql":
                steps.append(Step("sql", {"query": ts.expr.removeprefix("-- SQL: ")}))
            else:
                steps.append(
                    Step("polars", {"code": ts.expr}, description=meta.get("description", ""))
                )

        source = self._sources.get(name)
        if name in self._streams:  # The stream's format is known once lines arrive
            source = {**(source or {}), **self._streams[name].source}
        return Pipeline(
            steps=steps,
            source={k: v for k, v in source.items() if k != "schema"} if source else None,
            name=name,
            schema=source.get("schema") if source else None,
            table=_copies(sheet.table_steps),
            plot=sheet.plot,
        )

    def save_pipeline(self, path: str | Path, sheet_name: str | None = None) -> Path:
        """Write the active sheet's pipeline to a ``.sweet.yaml`` file."""
        return self.pipeline(sheet_name).save(path)

    # -------------------------------------------------------------------------
    # Data Loading
    # -------------------------------------------------------------------------

    def load(
        self,
        source: str | Path,
        *,
        name: str | None = None,
        format: str | None = None,
        query: str | None = None,
        table: str | None = None,
        selector: int = 0,
    ) -> "Workspace":
        """Load data from a file, URL, database, or web page into a new sheet.

        Args:
            source: Data source — file path, URL, or database connection string.
            name: Name for the sheet. Auto-derived from source if None.
            format: File format ("csv", "parquet", "json"). Auto-detected if None.
            query: SQL query (for database sources).
            table: Table name (for database sources).
            selector: Table index when source contains multiple tables (web pages).

        Returns:
            self (for method chaining).

        Raises:
            FileNotFoundError: If a local file source does not exist.
            ValueError: If format is unsupported or source type unknown.
            ConnectionError: If a remote source is unreachable.
        """
        from .connectors import detect_source_type, load_source
        from .sources import GLOB_CHARS, is_database

        source_str = str(source)
        source_type = detect_source_type(source_str)
        globbed = GLOB_CHARS & set(source_str) and not Path(source_str).exists()

        if (source_type == "file" and globbed) or is_database(source_str):
            # (As `read` and the CLI open them: files as one table, a database by a table)
            self._load_opened(source_str, name=name, format=format, table=table, query=query)
        elif source_type == "file":
            # Preserve original file-loading path for local files
            path = Path(source_str)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")

            if name is None:
                name = path.stem
            if format is None:
                format = self._detect_format(path)

            sheet = self._workbook.load_sheet_from_file(name, path, format)
            self._source_file = str(path)
            self._sources[name] = {
                "path": str(path),
                "format": format,
                "schema": {c: str(t) for c, t in sheet.df.schema.items()},
            }

            self._record_operation(
                kind=OperationKind.LOAD,
                sheet=name,
                metadata={"source": str(path), "format": format},
                output_hash=compute_dataframe_hash(sheet.df) if sheet.df is not None else "",
            )
        else:
            # URL, database, or web table — use connectors module
            df, meta = load_source(
                source_str, name=name, format=format,
                query=query, table=table, selector=selector,
            )

            if name is None:
                # Derive name from source
                if source_type == "url":
                    from urllib.parse import urlparse
                    path_part = urlparse(source_str).path
                    name = Path(path_part).stem or "data"
                elif source_type == "database":
                    name = table or "query_result"
                elif source_type == "web_table":
                    name = f"table_{selector}"
                else:
                    name = "data"

            sheet = self._workbook.add_sheet(name, df)
            self._source_file = source_str
            self._sources[name] = {"uri": source_str}

            self._record_operation(
                kind=OperationKind.LOAD,
                sheet=name,
                metadata=meta,
                output_hash=compute_dataframe_hash(df),
            )

        return self

    def _load_opened(
        self,
        target: str,
        *,
        name: str | None,
        format: str | None,
        table: str | None,
        query: str | None,
    ) -> None:
        """`load` a glob, or a database's table (or query), into memory, as a new sheet."""
        from dataclasses import replace

        from .sources import open_sources

        # (Lazily at first, so a database's tables aren't read just to count them)
        opened = open_sources(target, format=format, lazy=True, table=table, query=query)
        if len(opened) > 1:
            opened[0].database.close()
            listed = ", ".join(o.name for o in opened)
            raise ValueError(
                f"{target} has {len(opened)} tables ({listed}): pass table= (or read() "
                "opens a sheet for each)"
            )
        (one,) = opened
        frame = one.frame.collect() if one.lazy else one.frame
        if one.database is not None:
            one.database.close()  # (Until it's queried again)
        added = self._add_opened(replace(one, frame=frame), name)
        if self._workbook.current_sheet_name is None:
            self._workbook.set_current_sheet(added)  # (As the first sheet loaded is)

    def read(
        self,
        target: str | Path,
        *,
        name: str | None = None,
        format: str | None = None,
        lazy: bool | None = None,
        stdin: Any = None,
        table: str | None = None,
        query: str | None = None,
    ) -> "Workspace":
        """Open a file, glob, directory, remote URL, database, or stdin ("-") as new sheets.

        Large, remote, and multi-file sources are opened lazily: nothing is read
        until rows or statistics are requested, and steps extend the query plan.
        A database opens as one sheet per table and view (see `read_sheets()`).

        Args:
            target: What to open (see `sweet.core.sources.open_source`).
            name: Sheet name (derived from the target by default; made unique).
            format: Override format detection.
            lazy: Force lazy or eager loading.
            stdin: Binary stream to read when `target` is "-".
            table: For a database, open only this table or view.
            query: For a database, open the rows of this SELECT (in its own SQL) instead.

        Returns:
            self (for method chaining).
        """
        self.read_sheets(
            target, name=name, format=format, lazy=lazy, stdin=stdin, table=table, query=query
        )
        return self

    def read_sheets(
        self,
        target: str | Path,
        *,
        name: str | None = None,
        format: str | None = None,
        lazy: bool | None = None,
        stdin: Any = None,
        table: str | None = None,
        query: str | None = None,
        on_skip: Callable[[str, Exception], None] | None = None,
    ) -> list[str]:
        """Open `target` (as `read()` does) and return the new sheets' names.

        A database opens as one sheet per table and view, each named for its table
        (`name` names the sheet only when there's one); the first becomes active.
        `on_skip(table, error)` hears of tables that can't be read (without it, they raise).
        """
        from .sources import open_sources

        opened = open_sources(
            str(target),
            format=format,
            lazy=lazy,
            stdin=stdin,
            table=table,
            query=query,
            on_skip=on_skip,
        )
        return self.add_sheets(opened, name)

    def add_sheets(self, opened: list[Any], name: str | None = None) -> list[str]:
        """Add what `sources.open_sources()` opened as sheets, and return their names.

        (So the opening, which can be slow for a database server, can happen elsewhere, as
        on a thread.) `name` names the sheet only when there's one; the first becomes active.
        """
        names = [self._add_opened(o, name if len(opened) == 1 else None) for o in opened]
        self._workbook.set_current_sheet(names[0])
        return names

    def query_database(
        self, sql: str, sheet: str | None = None, *, lazy: bool | None = None
    ) -> str:
        """Run `sql` (one SELECT) in the database `sheet` came from; the rows open as a sheet.

        The new sheet (named "query") becomes active; its name is returned. The query is in
        the database's own SQL (DuckDB's, SQLite's, Postgres's, ...), over all its tables.

        Raises:
            ValueError: If the sheet isn't from a database, or the query fails.
        """
        from .databases import connect, is_database_source
        from .sources import OpenedSource

        name = sheet or self.current_sheet_name
        source = self._sources.get(name or "", {})
        if not is_database_source(source):
            raise ValueError(f"Sheet '{name}' isn't from a database")
        where = source.get("path") or source.get("uri")
        db = self._databases.get(where) or connect(where, source["format"])
        if lazy is None:
            lazy = self._workbook.sheets[name].is_lazy
        frame = db.read(query=sql, lazy=lazy)
        new = self._add_opened(OpenedSource(frame, "query", db.source(query=sql), database=db))
        self._workbook.set_current_sheet(new)
        if not lazy:
            db.close()
        return new

    def _add_opened(self, opened: Any, name: str | None = None) -> str:
        """Add an `OpenedSource` as a new sheet; returns its (unique) name."""
        name = self._unique_sheet_name(name or opened.name)
        sheet = Sheet(name=name, df=None, lf=None)
        sheet.frame = opened.frame
        sheet.base = opened.frame
        self._workbook.sheets[name] = sheet

        schema = opened.frame.collect_schema() if opened.lazy else opened.frame.schema
        self._sources[name] = {
            **opened.source,
            "schema": {c: str(t) for c, t in schema.items()},
        }
        if opened.database is not None:
            self._databases[opened.database.label] = opened.database
        if "path" in opened.source:
            self._source_file = opened.source["path"]
        self._record_operation(
            kind=OperationKind.LOAD,
            sheet=name,
            metadata={**opened.source, "lazy": opened.lazy},
            output_hash="" if opened.lazy else compute_dataframe_hash(opened.frame),
        )
        return name

    # -------------------------------------------------------------------------
    # Live (streaming) sheets
    # -------------------------------------------------------------------------

    def read_stream(
        self,
        target: str,
        *,
        name: str | None = None,
        format: str = "auto",
        capacity: int = 1_000_000,
        spill_dir: str | Path | None = None,
        stdin: Any = None,
        from_start: bool = True,
    ):
        """Open a live sheet over a stream (a growing file, "-" for stdin, or ws(s)://).

        Returns ``(table, source)``. Rows only arrive while something runs
        ``sweet.core.stream.pump(source, table)`` on an event loop; call
        `refresh_live()` to bring the sheet up to date with its buffer.
        """
        from .stream import LiveTable, stream_source

        source = stream_source(target, format=format, stdin=stdin, from_start=from_start)
        name = self._unique_sheet_name(name or source.name)
        table = LiveTable(name, capacity=capacity, spill_dir=spill_dir)
        sheet = Sheet(name=name, df=None, lf=None)
        sheet.frame = table.snapshot().lazy()
        sheet.base = sheet.frame
        sheet.live_version = table.version
        self._workbook.sheets[name] = sheet
        self._workbook.set_current_sheet(name)
        self._live[name] = table
        self._streams[name] = source
        self._sources[name] = dict(source.source)
        self._record_operation(
            kind=OperationKind.LOAD, sheet=name, metadata={**source.source, "live": True}
        )
        return table, source

    def live_table(self, sheet_name: str | None = None):
        """The LiveTable behind a live sheet (None for ordinary sheets)."""
        return self._live.get(sheet_name or self.current_sheet_name or "")

    def refresh_live(self, sheet_name: str | None = None) -> bool:
        """Re-run a live sheet's steps over its latest buffered rows.

        This is a data refresh, not an edit: nothing is journaled. Returns True if
        the sheet changed. If the steps fail on the new rows, the sheet shows the
        raw rows and the error is kept in ``table.error``.
        """
        from .steps import StepError

        name = sheet_name or self.current_sheet_name
        table = self._live.get(name or "")
        if table is None:
            return False
        sheet = self._workbook.sheets[name]
        if getattr(sheet, "live_version", None) == table.version:
            return False
        base = table.snapshot().lazy()
        sheet.base = base
        try:
            frame, records = self._replay(sheet, self.steps(name))
        except (StepError, ValueError) as e:
            table.error = f"Steps failed on new rows: {e}"
            frame, records = base, sheet.transform_steps
        sheet.frame = frame
        sheet.transform_steps = records
        sheet.live_version = table.version
        schema = base.collect_schema()
        if self._sources.get(name, {}).get("schema") is None and len(schema) > 2:
            self._sources[name]["schema"] = {
                c: str(t) for c, t in schema.items() if not c.startswith("__sweet_")
            }
        return True

    def _unique_sheet_name(self, base: str) -> str:
        name, n = base, 2
        while name in self._workbook.sheets:
            name, n = f"{base}_{n}", n + 1
        return name

    def load_df(
        self, df: pl.DataFrame, *, name: str = "data", source: dict[str, Any] | None = None
    ) -> "Workspace":
        """Load a Polars DataFrame directly.

        Args:
            df: Polars DataFrame to load.
            name: Name for the sheet.
            source: Where the data came from, if known (e.g. ``{"path": "a.csv",
                "format": "csv"}``). Recorded so the sheet's pipeline can be replayed.

        Returns:
            self (for method chaining).
        """
        sheet = self._workbook.add_sheet(name, df)
        if source:
            self._sources[name] = {
                **source,
                "schema": {c: str(t) for c, t in df.schema.items()},
            }

        self._record_operation(
            kind=OperationKind.LOAD,
            sheet=name,
            metadata={"source": "dataframe", "shape": df.shape},
            output_hash=compute_dataframe_hash(df),
        )

        return self

    def make_sheet(
        self, df: pl.DataFrame, name: str = "untitled", *, source: dict[str, Any] | None = None
    ) -> str:
        """Add `df`, made in Sweet rather than read from somewhere, as a new sheet, and make
        it current. Returns its name: `name`, or `name_2` (and so on) if that's taken.

        Its pipeline keeps the data as its source (if it's small enough), so it replays, or
        has `source` (that of a query of other sheets, say), if given.
        """
        from .create import inline_source

        name = self._unique_sheet_name(name)
        self.load_df(df, name=name, source=source or inline_source(df))
        self._workbook.set_current_sheet(name)
        return name

    # -------------------------------------------------------------------------
    # Transformations
    # -------------------------------------------------------------------------

    def transform(self, expr: str, *, description: str = "") -> "Workspace":
        """Apply a Polars expression to the active sheet.

        The expression receives `df` (the current DataFrame) and `pl` (polars module)
        in its evaluation context.

        Args:
            expr: Python expression that transforms the DataFrame.
                  Example: "df.filter(pl.col('age') > 30)"
            description: Human-readable description of what this transform does.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If no sheet is active, no data is loaded, or expression is invalid.
        """
        return self.apply_step(Step("polars", {"code": expr}, description=description))

    def query(self, sql: str, *, author: str | None = None) -> "Workspace":
        """Run a DuckDB query over the open sheets, each a table named after its sheet.

        A query that reads only the active sheet is a `sql` step of it. Any other (one
        that joins two sheets, say, or reads none) makes a new sheet of its rows, which
        becomes active (see `query_sheets`).

        Args:
            sql: SQL query string.

        Returns:
            self (for method chaining).

        Raises:
            StepError: If the query fails.
        """
        from .queries import clean

        name = self.current_sheet_name
        if name is not None and self.sheets_read(sql) == [name]:
            return self.apply_step(Step("sql", {"query": clean(sql), "table": name}), author=author)
        self.query_sheets(sql, author=author)
        return self

    def sheets_read(self, sql: str) -> list[str]:
        """The open sheets a DuckDB query reads, in order (each is a table named after its
        sheet, matched without regard to case)."""
        from .queries import sheets_read

        return sheets_read(sql, self.sheet_names)

    def query_sheets(self, sql: str, *, name: str = "query", author: str | None = None) -> str:
        """Run a DuckDB query over the open sheets, each a table named after its sheet, and
        open its rows as a new sheet, which becomes active.

        The new sheet's pipeline has the query as its source, with the pipelines of the
        sheets it read, so it replays (see `sweet.core.queries`).

        Returns:
            The new sheet's name: `name`, made unique.

        Raises:
            StepError: If the query fails (no sheet is made).
        """
        from .queries import query_source, run

        read = self.sheets_read(sql)
        frames = {}
        for sheet_name in read:
            frames[sheet_name] = self._workbook.sheets[sheet_name].frame
            if frames[sheet_name] is None:
                raise StepError(f"The sheet {sheet_name} has no data")
        df = run(sql, frames, sheets=self.sheet_names)
        source = query_source(sql, {n: self.pipeline(n) for n in read})
        new = self._unique_sheet_name(name)
        self._workbook.add_sheet(new, df)
        self._sources[new] = {**source, "schema": {c: str(t) for c, t in df.schema.items()}}
        self._workbook.set_current_sheet(new)
        self._record_operation(
            kind=OperationKind.LOAD,
            sheet=new,
            metadata={"query": source["sql"], "sheets": read},
            output_hash=compute_dataframe_hash(df),
            author=author or "human",
        )
        return new

    def filter(self, condition: str) -> "Workspace":
        """Filter rows by a condition expression.

        Args:
            condition: Polars filter expression (e.g., "pl.col('age') > 30").

        Returns:
            self (for method chaining).
        """
        return self.apply_step(Step("filter", {"expr": condition}))

    def select(self, *columns: str) -> "Workspace":
        """Select specific columns.

        Args:
            columns: Column names to keep.

        Returns:
            self (for method chaining).
        """
        return self.apply_step(Step("select", {"columns": list(columns)}))

    def sort(self, *columns: str, descending: bool = False) -> "Workspace":
        """Sort by one or more columns.

        Args:
            columns: Column names to sort by.
            descending: Sort in descending order.

        Returns:
            self (for method chaining).
        """
        return self.apply_step(Step("sort", {"columns": list(columns), "descending": descending}))

    def do(self, text: str, *, author: str | None = None) -> "Workspace":
        """Apply steps written as lines, like ``ws.do("filter revenue > 0")`` (see
        `sweet.core.text_form` for how a line is written).

        Several steps go on lines of their own, or between `|`s. They're applied in turn,
        each read with the columns the one before left; if one fails, none is applied.

        Args:
            text: The steps.
            author: Who wrote them ("human", "agent:<name>", ...).

        Returns:
            self (for method chaining).

        Raises:
            StepError: If a line can't be read, or its step fails (saying which, of several).
        """
        from .text_form import parse_step, split_steps

        lines = split_steps(text)
        if not lines:
            raise StepError("Write a step, like filter revenue > 0")
        applied = 0
        try:
            for line in lines:
                step = None
                sheet = self._require_active_sheet()
                schema = frame_schema(sheet.frame) if sheet.has_data() else None
                step = parse_step(line, schema)
                self.apply_step(step, author=author)
                applied += 1
        except ValueError as e:
            for _ in range(applied):
                self.undo()
            if applied:
                del self._redo_stack[-applied:]  # (Undone, so they were never done)
            if len(lines) > 1:
                where = f"Step {applied + 1} of {len(lines)} ({lines[applied]})"
                why = str(e)
                if step is not None:
                    why = why.removeprefix(f"Step '{step.label}' failed: ")
                    why = why.removeprefix(f"Table step '{step.label}' failed: ")
                raise StepError(f"{where}: {why}") from e
            raise StepError(str(e)) from e
        return self

    # -------------------------------------------------------------------------
    # Branching & Sheets
    # -------------------------------------------------------------------------

    def branch(self, name: str) -> "Workspace":
        """Create a new branch from the active sheet.

        A branch is a copy of the current sheet that can be transformed independently.
        Use this for exploratory analysis without affecting the original data.

        Args:
            name: Name for the new branch/sheet.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If name already exists or no active sheet.
        """
        from_sheet = self._require_active_sheet().name

        self._workbook.branch_sheet(name)
        self._workbook.set_current_sheet(name)
        if from_sheet in self._sources:
            self._sources[name] = dict(self._sources[from_sheet])
        if from_sheet in self._rules:  # (A branch is checked against its sheet's rules)
            self._rules[name] = self._rules[from_sheet]

        self._record_operation(
            kind=OperationKind.BRANCH,
            sheet=name,
            metadata={"from_sheet": from_sheet},
        )

        return self

    def switch(self, name: str) -> "Workspace":
        """Switch to a different sheet.

        Args:
            name: Name of the sheet to switch to.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If sheet does not exist.
        """
        self._workbook.set_current_sheet(name)

        self._record_operation(
            kind=OperationKind.SWITCH_SHEET,
            sheet=name,
        )

        return self

    # -------------------------------------------------------------------------
    # Inspection
    # -------------------------------------------------------------------------

    def inspect(self, n_rows: int = 5) -> dict[str, Any]:
        """Inspect the active sheet: schema, shape, and sample rows.

        Args:
            n_rows: Number of sample rows to include.

        Returns:
            Dictionary with keys: name, shape, schema, sample, null_counts.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            return {
                "name": sheet.name,
                "shape": (0, 0),
                "schema": {},
                "sample": [],
                "null_counts": {},
            }

        sample = sheet.df.head(n_rows)

        return {
            "name": sheet.name,
            "shape": sheet.df.shape,
            "schema": {col: str(dtype) for col, dtype in sheet.df.schema.items()},
            "sample": sample.to_dicts(),
            "null_counts": {col: sheet.df[col].null_count() for col in sheet.df.columns},
        }

    def scan(self) -> dict[str, Any]:
        """Deep statistical profile of the active sheet via Pointblank DataScan.

        Returns a per-column summary including types, missingness, uniqueness,
        descriptive statistics (mean, median, std, quartiles, min, max),
        and sample values. A text column's statistics are of its values' lengths: it
        says so with `"stats_of": "length"`.

        Returns:
            Dictionary with keys: name, shape, columns (list of per-column dicts).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        import json as json_mod

        from pointblank import DataScan

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        ds = DataScan(sheet.df, tbl_name=sheet.name)
        raw = json_mod.loads(ds.to_json())

        # Flatten each column's nested statistics into one dict per column
        columns = []
        for col in raw.get("columns", []):
            col_info: dict[str, Any] = {k: v for k, v in col.items() if k != "statistics"}
            col_info.update(col.get("statistics") or {})
            dtype = sheet.df.schema.get(col_info.get("colname", ""))
            if dtype == pl.String and "mean" in col_info:
                col_info["stats_of"] = "length"  # (DataScan's statistics of text)
            columns.append(col_info)

        return {
            "name": sheet.name,
            "shape": sheet.df.shape,
            "columns": columns,
        }

    def validate(
        self,
        *,
        checks: list[dict[str, Any]] | None = None,
        yaml_path: str | None = None,
        thresholds: dict[str, float] | None = None,
        get_extracts: bool = False,
    ) -> dict[str, Any]:
        """Run data validation on the active sheet via Pointblank.

        Accepts either a list of check dictionaries or a path to a YAML
        validation file. If neither is provided, runs a default set of checks
        (non-null for all columns + rows_distinct + rows_complete).

        Args:
            checks: List of validation check dicts. Each dict has:
                - "type": Validation method name (e.g., "col_vals_gt",
                  "col_vals_not_null", "col_vals_between", "col_vals_in_set",
                  "col_vals_regex", "rows_distinct", "rows_complete",
                  "col_schema_match")
                - "column": Column name(s) to check (not required for row-level checks)
                - Additional keys passed as kwargs to the method
            yaml_path: Path to a Pointblank YAML validation file.
            thresholds: Threshold levels as {"warning": float, "error": float,
                "critical": float}. Fractions (0-1) represent percentage of failures.
                Integers > 1 represent absolute failure counts.
            get_extracts: If True, include the failing rows for each step in the
                results (under "extracts" key in each step dict).

        Returns:
            Dictionary with keys: all_passed, n_steps, steps (list of step results).
            When get_extracts=True, each step also has "extracts" (list of row dicts).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        from pointblank import Validate

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        if yaml_path is not None:
            from pointblank import yaml_interrogate

            v = yaml_interrogate(yaml_path, set_tbl=sheet.df)
        else:
            # Build Validate object with optional thresholds
            validate_kwargs: dict[str, Any] = {}
            if thresholds:
                from pointblank import Thresholds

                validate_kwargs["thresholds"] = Thresholds(
                    warning=thresholds.get("warning"),
                    error=thresholds.get("error"),
                    critical=thresholds.get("critical"),
                )

            v = Validate(sheet.df, **validate_kwargs)

            if checks is None:
                # Default: comprehensive check
                for col_name in sheet.df.columns:
                    v = v.col_vals_not_null(col_name)
                v = v.rows_distinct()
                v = v.rows_complete()
            else:
                for check in checks:
                    method_name = check["type"]
                    column = check.get("column")
                    kwargs = {k: v_val for k, v_val in check.items() if k not in ("type", "column")}

                    # Handle schema check specially
                    if method_name == "col_schema_match" and "schema" in kwargs:
                        from pointblank.schema import Schema as PBSchema

                        schema_def = kwargs.pop("schema")
                        pb_schema = PBSchema(columns=[(c["name"], c["dtype"]) for c in schema_def])
                        v = v.col_schema_match(pb_schema, **kwargs)
                        continue

                    method = getattr(v, method_name, None)
                    if method is None:
                        raise ValueError(f"Unknown validation method: {method_name}")
                    if column is not None:
                        v = method(column, **kwargs)
                    else:
                        v = method(**kwargs)

            v = v.interrogate()

        # Extract results
        steps = []
        for i, step_info in enumerate(v.validation_info, 1):
            step_dict: dict[str, Any] = {
                "step": i,
                "type": step_info.assertion_type,
                "column": step_info.column,
                "n": step_info.n,
                "n_passed": step_info.n_passed,
                "n_failed": step_info.n_failed,
                "f_passed": round(step_info.n_passed / step_info.n, 4) if step_info.n else 1.0,
                "f_failed": round(step_info.n_failed / step_info.n, 4) if step_info.n else 0.0,
                "all_passed": step_info.all_passed,
                "warning": step_info.warning,
                "error": step_info.error,
                "critical": step_info.critical,
            }

            if get_extracts and step_info.n_failed > 0:
                try:
                    extract_df = v.get_data_extracts(i=i, frame=True)
                    # Drop internal row number column and convert to dicts
                    if "_row_num_" in extract_df.columns:
                        extract_df = extract_df.drop("_row_num_")
                    step_dict["extracts"] = extract_df.head(50).to_dicts()
                except Exception:
                    step_dict["extracts"] = []

            steps.append(step_dict)

        return {
            "all_passed": v.all_passed(),
            "n_steps": len(steps),
            "steps": steps,
        }

    def get_sundered_data(self) -> dict[str, pl.DataFrame]:
        """Split the active sheet into passing and failing rows.

        Runs a default validation (non-null + rows_complete) and splits the data
        into rows that pass all checks vs. rows that fail at least one check.
        This is useful for separating clean data from dirty data.

        Returns:
            Dictionary with keys "pass" and "fail", each a Polars DataFrame.

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        from pointblank import Validate

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        v = Validate(sheet.df)
        for col_name in sheet.df.columns:
            v = v.col_vals_not_null(col_name)
        v = v.interrogate()

        pass_df = v.get_sundered_data(type="pass")
        fail_df = v.get_sundered_data(type="fail")

        return {"pass": pass_df, "fail": fail_df}

    # -------------------------------------------------------------------------
    # PII Detection
    # -------------------------------------------------------------------------

    def detect_pii(self) -> dict[str, Any]:
        """Detect columns likely containing Personally Identifiable Information.

        Uses pattern matching on column names and sampled values to flag columns
        that may contain PII (emails, phone numbers, SSNs, credit cards, IP
        addresses, etc.).

        Returns:
            Dictionary with keys: name, pii_columns (list of dicts with column,
            pii_type, confidence, sample_matches).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        import re

        from sweet.core.policy import PII_NAME_ENDINGS, pii_name_kind

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        # Name-based (from the name's words: see pii_name_kind), with pay as well
        endings = {
            **PII_NAME_ENDINGS,
            "salary": ["salary", "income", "wage", "wages", "compensation"],
        }

        # Value-based patterns (ordered: more specific first)
        value_patterns: dict[str, re.Pattern[str]] = {
            "ssn": re.compile(r"^\d{3}-\d{2}-\d{4}$"),
            "credit_card": re.compile(r"^\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}$"),
            "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
            "ip_address": re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"),
            "phone": re.compile(r"^[\+]?[(]?\d{1,4}[)]?[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{0,4}$"),
        }

        pii_columns: list[dict[str, Any]] = []

        for col_name in sheet.df.columns:
            # Check column name
            name_match = pii_name_kind(col_name, endings)

            # Check values for string columns
            value_match = None
            value_confidence = 0.0
            dtype = sheet.df[col_name].dtype
            if dtype in (pl.Utf8, pl.String):
                non_null = sheet.df[col_name].drop_nulls()
                if non_null.len() > 0:
                    sample_size = min(100, non_null.len())
                    sample_vals = non_null.head(sample_size).to_list()

                    # Patterns are ordered most-specific-first; take first high match
                    for pii_type, pattern in value_patterns.items():
                        matches = sum(1 for v in sample_vals if pattern.match(str(v)))
                        confidence = matches / len(sample_vals)
                        if confidence >= 0.7:
                            value_match = pii_type
                            value_confidence = confidence
                            break

            # Report if either name or value triggered
            if name_match or value_match:
                pii_type = value_match or name_match
                confidence = value_confidence if value_match else 0.8
                pii_columns.append(
                    {
                        "column": col_name,
                        "pii_type": pii_type,
                        "confidence": round(confidence, 3),
                        "detected_by": "value_pattern" if value_match else "column_name",
                    }
                )

        return {
            "name": sheet.name,
            "pii_columns": pii_columns,
            "has_pii": len(pii_columns) > 0,
        }

    # -------------------------------------------------------------------------
    # Relationship / Join-Key Detection
    # -------------------------------------------------------------------------

    def detect_relationships(self) -> dict[str, Any]:
        """Detect potential join keys across sheets in the workspace.

        Analyzes column names, types, and cardinality to find columns that
        likely represent foreign-key relationships between sheets.

        Returns:
            Dictionary with keys: relationships (list of dicts with
            sheet_a, column_a, sheet_b, column_b, relationship_type, confidence).

        Raises:
            ValueError: If fewer than 2 sheets are loaded.
        """
        sheets = self._workbook.get_sheet_names()

        if len(sheets) < 2:
            raise ValueError("Need at least 2 sheets to detect relationships")

        relationships: list[dict[str, Any]] = []

        # Collect column metadata per sheet
        sheet_cols: dict[str, dict[str, dict[str, Any]]] = {}
        for sheet_name in sheets:
            sheet = self._workbook.sheets[sheet_name]
            if sheet.df is None or sheet.df.height == 0:
                continue
            cols_info: dict[str, dict[str, Any]] = {}
            for col_name in sheet.df.columns:
                col = sheet.df[col_name]
                cols_info[col_name] = {
                    "dtype": col.dtype,
                    "n_unique": col.n_unique(),
                    "null_pct": col.null_count() / sheet.df.height,
                    "is_unique": col.n_unique() == sheet.df.height,
                }
            sheet_cols[sheet_name] = cols_info

        sheet_names_list = list(sheet_cols.keys())

        # Compare pairs of sheets
        for i, sheet_a in enumerate(sheet_names_list):
            for sheet_b in sheet_names_list[i + 1 :]:
                cols_a = sheet_cols[sheet_a]
                cols_b = sheet_cols[sheet_b]

                for col_a_name, col_a_info in cols_a.items():
                    for col_b_name, col_b_info in cols_b.items():
                        # Must be same base dtype
                        if col_a_info["dtype"] != col_b_info["dtype"]:
                            continue

                        confidence = 0.0

                        # Name similarity (exact match or common FK patterns)
                        if col_a_name == col_b_name:
                            confidence += 0.4
                        elif col_a_name.endswith("_id") and col_a_name[:-3] in sheet_b.lower():
                            confidence += 0.5
                        elif col_b_name.endswith("_id") and col_b_name[:-3] in sheet_a.lower():
                            confidence += 0.5
                        elif col_a_name in col_b_name or col_b_name in col_a_name:
                            confidence += 0.2

                        if confidence == 0.0:
                            continue

                        # One side is unique (potential PK)
                        if col_a_info["is_unique"] or col_b_info["is_unique"]:
                            confidence += 0.3

                        # Low null percentage
                        if col_a_info["null_pct"] < 0.05 and col_b_info["null_pct"] < 0.05:
                            confidence += 0.1

                        # Value overlap check (sample-based)
                        if confidence >= 0.4:
                            df_a = self._workbook.sheets[sheet_a].df
                            df_b = self._workbook.sheets[sheet_b].df
                            if df_a is not None and df_b is not None:
                                vals_a = set(df_a[col_a_name].drop_nulls().head(200).to_list())
                                vals_b = set(df_b[col_b_name].drop_nulls().head(200).to_list())
                                if vals_a and vals_b:
                                    overlap = len(vals_a & vals_b) / min(len(vals_a), len(vals_b))
                                    confidence += overlap * 0.3

                        if confidence >= 0.5:
                            # Determine relationship type
                            if col_a_info["is_unique"] and col_b_info["is_unique"]:
                                rel_type = "one-to-one"
                            elif col_a_info["is_unique"]:
                                rel_type = "one-to-many"
                            elif col_b_info["is_unique"]:
                                rel_type = "many-to-one"
                            else:
                                rel_type = "many-to-many"

                            relationships.append(
                                {
                                    "sheet_a": sheet_a,
                                    "column_a": col_a_name,
                                    "sheet_b": sheet_b,
                                    "column_b": col_b_name,
                                    "relationship_type": rel_type,
                                    "confidence": round(min(confidence, 1.0), 3),
                                }
                            )

        # Sort by confidence descending
        relationships.sort(key=lambda r: r["confidence"], reverse=True)

        return {"relationships": relationships}

    # -------------------------------------------------------------------------
    # Schema Contracts
    # -------------------------------------------------------------------------

    def infer_contract(self) -> dict[str, Any]:
        """Infer a schema contract for the active sheet.

        Analyzes column types, nullability, uniqueness, and value ranges to
        produce a contract that can be enforced on future data.

        Returns:
            Dictionary describing the inferred contract with keys: name,
            columns (list of column contracts).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        df = sheet.df
        columns: list[dict[str, Any]] = []

        for col_name in df.columns:
            col = df[col_name]
            dtype = col.dtype

            contract: dict[str, Any] = {
                "column": col_name,
                "dtype": str(dtype),
                "nullable": col.null_count() > 0,
                "unique": col.n_unique() == df.height,
            }

            # For numeric columns, include range
            if dtype.is_numeric():
                non_null = col.drop_nulls()
                if non_null.len() > 0:
                    contract["min"] = non_null.min()
                    contract["max"] = non_null.max()

            # For string columns, include cardinality info
            if dtype in (pl.Utf8, pl.String):
                n_unique = col.n_unique()
                contract["n_unique"] = n_unique
                contract["is_categorical"] = n_unique <= 20

                # Store allowed values for low-cardinality columns
                if n_unique <= 20:
                    contract["allowed_values"] = sorted(col.drop_nulls().unique().to_list())

            columns.append(contract)

        return {
            "name": sheet.name,
            "n_rows": df.height,
            "columns": columns,
        }

    def enforce_contract(self, contract: dict[str, Any]) -> dict[str, Any]:
        """Enforce a schema contract against the active sheet.

        Checks the current data against a previously inferred (or manually
        defined) contract. Reports violations.

        Args:
            contract: A contract dict (as returned by infer_contract()).

        Returns:
            Dictionary with keys: passed, violations (list of violation dicts).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        df = sheet.df
        violations: list[dict[str, Any]] = []

        for col_contract in contract.get("columns", []):
            col_name = col_contract["column"]

            # Check column existence
            if col_name not in df.columns:
                violations.append(
                    {
                        "column": col_name,
                        "violation": "missing_column",
                        "message": f"Column '{col_name}' not found in data",
                    }
                )
                continue

            col = df[col_name]

            # Check dtype
            if str(col.dtype) != col_contract.get("dtype"):
                violations.append(
                    {
                        "column": col_name,
                        "violation": "dtype_mismatch",
                        "expected": col_contract["dtype"],
                        "actual": str(col.dtype),
                    }
                )

            # Check nullability
            if not col_contract.get("nullable", True) and col.null_count() > 0:
                violations.append(
                    {
                        "column": col_name,
                        "violation": "unexpected_nulls",
                        "null_count": col.null_count(),
                    }
                )

            # Check uniqueness
            if col_contract.get("unique") and col.n_unique() != df.height:
                violations.append(
                    {
                        "column": col_name,
                        "violation": "uniqueness_violated",
                        "n_unique": col.n_unique(),
                        "n_rows": df.height,
                    }
                )

            # Check numeric range
            if "min" in col_contract and col.dtype.is_numeric():
                non_null = col.drop_nulls()
                if non_null.len() > 0:
                    actual_min = non_null.min()
                    actual_max = non_null.max()
                    if actual_min < col_contract["min"]:
                        violations.append(
                            {
                                "column": col_name,
                                "violation": "below_minimum",
                                "expected_min": col_contract["min"],
                                "actual_min": actual_min,
                            }
                        )
                    if "max" in col_contract and actual_max > col_contract["max"]:
                        violations.append(
                            {
                                "column": col_name,
                                "violation": "above_maximum",
                                "expected_max": col_contract["max"],
                                "actual_max": actual_max,
                            }
                        )

            # Check allowed values for categorical columns
            if "allowed_values" in col_contract:
                allowed = set(col_contract["allowed_values"])
                actual_vals = set(col.drop_nulls().unique().to_list())
                unexpected = actual_vals - allowed
                if unexpected:
                    violations.append(
                        {
                            "column": col_name,
                            "violation": "unexpected_values",
                            "unexpected": sorted(unexpected)[:20],
                        }
                    )

        # Check for extra columns not in contract
        contract_cols = {c["column"] for c in contract.get("columns", [])}
        extra_cols = set(df.columns) - contract_cols
        if extra_cols:
            violations.append(
                {
                    "column": None,
                    "violation": "extra_columns",
                    "columns": sorted(extra_cols),
                }
            )

        return {
            "passed": len(violations) == 0,
            "n_violations": len(violations),
            "violations": violations,
        }

    # -------------------------------------------------------------------------
    # Suggested Casts
    # -------------------------------------------------------------------------

    def suggest_casts(self) -> list[dict[str, Any]]:
        """Suggest type casts for string columns that contain typed data.

        Wraps detect_types() and returns only actionable cast suggestions
        with the Polars expression needed to apply them.

        Returns:
            List of dicts with keys: column, from_type, to_type, expression,
            confidence.

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        type_info = self.detect_types()

        cast_suggestions: list[dict[str, Any]] = []

        for col_info in type_info["suggestions"]:
            if col_info.get("suggestion") is None:
                continue

            detected = col_info["detected_type"]
            col_name = col_info["column"]

            # Build the Polars expression for the cast. (A value that doesn't parse, as `n/a`
            # in numbers, becomes null: a guess can be right for most values, not all)
            expr_map = {
                "iso_date": f"pl.col('{col_name}').str.to_date('%Y-%m-%d', strict=False)",
                "iso_datetime": f"pl.col('{col_name}').str.to_datetime(strict=False)",
                "us_date": f"pl.col('{col_name}').str.to_date('%m/%d/%Y', strict=False)",
                "integer": f"pl.col('{col_name}').cast(pl.Int64, strict=False)",
                "float": f"pl.col('{col_name}').cast(pl.Float64, strict=False)",
                "boolean": (
                    f"pl.col('{col_name}').str.to_lowercase()"
                    f".is_in(['true', 'yes', '1']).alias('{col_name}')"
                ),
            }

            expression = expr_map.get(detected)
            if expression:
                cast_suggestions.append(
                    {
                        "column": col_name,
                        "from_type": col_info["current_type"],
                        "to_type": col_info["suggestion"],
                        "expression": expression,
                        "confidence": col_info["confidence"],
                    }
                )

        return cast_suggestions

    def apply_casts(self) -> "Workspace":
        """Apply all high-confidence suggested casts to the active sheet.

        Only applies casts with confidence >= 0.9. Records as a transform
        for undo support.

        Returns:
            self (for method chaining).
        """
        suggestions = self.suggest_casts()

        high_confidence = [s for s in suggestions if s["confidence"] >= 0.9]
        if not high_confidence:
            return self

        # Build a single with_columns expression
        exprs = [s["expression"] for s in high_confidence]
        combined = f"df.with_columns([{', '.join(exprs)}])"

        cols = ", ".join(s["column"] for s in high_confidence)
        return self.transform(combined, description=f"Auto-cast columns: {cols}")

    def suggest(self, *, max_suggestions: int = 20) -> list[dict[str, Any]]:
        """Suggest transforms based on detected data patterns.

        Analyzes the active sheet for common patterns (currency extraction,
        whitespace trimming, date parsing, column merging, etc.) and returns
        actionable suggestions with Polars expressions.

        Args:
            max_suggestions: Maximum number of suggestions to return.

        Returns:
            List of suggestion dicts with keys: kind, description, columns,
            expression, confidence, priority, metadata.

        Raises:
            ValueError: If no active sheet or no data loaded.
        """
        sheet = self._require_active_sheet()
        if sheet.df is None:
            raise ValueError("No data loaded in the active sheet.")

        from .suggestions import suggest_transforms

        suggestions = suggest_transforms(sheet.df, max_suggestions=max_suggestions)
        return [s.to_dict() for s in suggestions]

    def learned_suggestions(self, *, min_count: int | None = None) -> list[dict[str, Any]]:
        """Get suggestions based on learned usage patterns.

        Returns recommendations from patterns that have been observed
        multiple times across previous transforms.

        Args:
            min_count: Minimum observation count to include. Defaults to 3.

        Returns:
            List of suggestion dicts with: kind, trigger, action, count, confidence, source.

        Raises:
            ValueError: If no active sheet or no data loaded.
        """
        sheet = self._require_active_sheet()
        if sheet.df is None:
            raise ValueError("No data loaded in the active sheet.")

        columns = {col: str(dtype) for col, dtype in sheet.df.schema.items()}
        store = self._get_pattern_store()
        return store.suggestions_for(columns, min_count=min_count)

    def patterns_summary(self) -> dict[str, Any]:
        """Get a summary of learned usage patterns.

        Returns:
            Dict with total_patterns, actionable_patterns, kinds breakdown,
            and top patterns.
        """
        store = self._get_pattern_store()
        return store.summary()

    def forget_patterns(self, *, kind: str | None = None, trigger: str | None = None) -> int:
        """Remove learned patterns.

        Args:
            kind: Remove only this kind. None = all.
            trigger: Remove only this trigger. None = all.

        Returns:
            Number of patterns removed.
        """
        store = self._get_pattern_store()
        return store.forget(kind=kind, trigger=trigger)

    # -------------------------------------------------------------------------
    # Bundle (Shareable Workspaces)
    # -------------------------------------------------------------------------

    def save(
        self,
        path: str | Path,
        *,
        description: str = "",
        include_journal: bool = True,
    ) -> Path:
        """Save the workspace as a .sweet bundle file.

        Creates a portable archive containing all sheets, transforms,
        and operation history that can be shared and restored.

        Args:
            path: Output file path (.sweet extension added if missing).
            description: Optional description for the bundle.
            include_journal: Whether to include operation history.

        Returns:
            Path to the created bundle file.

        Raises:
            ValueError: If no sheets or no data loaded.
        """
        from .bundle import save_bundle

        return save_bundle(
            self, path, description=description, include_journal=include_journal
        )

    @classmethod
    def open(cls, path: str | Path) -> "Workspace":
        """Restore a workspace from a .sweet bundle file.

        Args:
            path: Path to the .sweet bundle file.

        Returns:
            A new Workspace instance with restored state.

        Raises:
            ValueError: If the file is not a valid bundle.
            FileNotFoundError: If the file doesn't exist.
        """
        from .bundle import load_bundle
        from .transforms import TransformStep

        bundle = load_bundle(path)
        ws = cls()

        # Restore sheets
        for name, df in bundle["sheets"].items():
            ws.load_df(df, name=name)

            # Restore transform steps
            if name in bundle["transforms"]:
                sheet = ws._workbook.sheets[name]
                for step_data in bundle["transforms"][name]:
                    step = TransformStep(
                        expr=step_data["expr"],
                        input_hash=step_data["input_hash"],
                        output_schema=step_data["output_schema"],
                        metadata=step_data.get("metadata"),
                    )
                    sheet.transform_steps.append(step)
            if name in bundle["tables"]:
                ws._workbook.sheets[name].table_steps = [
                    TableStep.from_dict(d) for d in bundle["tables"][name]
                ]
            if name in bundle["plots"]:
                ws._workbook.sheets[name].plot = Plot.from_dict(bundle["plots"][name])

        # Restore current sheet
        current = bundle["manifest"].get("current_sheet")
        if current and current in ws.sheet_names:
            ws._workbook.set_current_sheet(current)

        # Restore source file reference
        source = bundle["manifest"].get("source_file")
        if source:
            ws._source_file = source

        return ws

    @staticmethod
    def inspect_bundle(path: str | Path) -> dict[str, Any]:
        """Inspect a .sweet bundle without fully loading it.

        Args:
            path: Path to the .sweet bundle file.

        Returns:
            Dict with manifest, file size, and data sizes per sheet.
        """
        from .bundle import inspect_bundle

        return inspect_bundle(path)

    # -------------------------------------------------------------------------
    # Semantic Column Understanding
    # -------------------------------------------------------------------------

    def semantic_types(self, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
        """Infer semantic types for all columns in the active sheet.

        Uses column name patterns and content analysis to determine what
        each column represents (identifier, email, currency, etc.).

        Args:
            min_confidence: Only include results with confidence >= this value.

        Returns:
            List of dicts with keys: column, semantic_type, confidence, reasoning.
        """
        self._require_active_sheet()
        from .semantics import infer_semantic_types

        results = infer_semantic_types(self.df)
        out = [
            {
                "column": r.column,
                "semantic_type": r.semantic_type.value,
                "confidence": r.confidence,
                "reasoning": r.reasoning,
            }
            for r in results
            if r.confidence >= min_confidence
        ]
        return out

    def discover_joins(
        self, *, min_confidence: float = 0.6, min_overlap: float = 0.3
    ) -> list[dict[str, Any]]:
        """Discover potential join relationships across loaded sheets.

        Compares columns with matching semantic types and measures value
        overlap to suggest joins.

        Args:
            min_confidence: Minimum semantic confidence for columns to consider.
            min_overlap: Minimum Jaccard overlap to suggest a join.

        Returns:
            List of dicts with keys: left_sheet, left_column, right_sheet,
            right_column, semantic_type, confidence, overlap_ratio, description.
        """
        from .semantics import discover_joins

        sheets = {
            name: sheet.df
            for name, sheet in self._workbook.sheets.items()
            if sheet.df is not None
        }
        if len(sheets) < 2:
            return []

        results = discover_joins(
            sheets, min_confidence=min_confidence, min_overlap=min_overlap
        )
        return [
            {
                "left_sheet": r.left_sheet,
                "left_column": r.left_column,
                "right_sheet": r.right_sheet,
                "right_column": r.right_column,
                "semantic_type": r.semantic_type.value,
                "confidence": round(r.confidence, 3),
                "overlap_ratio": round(r.overlap_ratio, 3),
                "description": r.description,
            }
            for r in results
        ]

    # -------------------------------------------------------------------------
    # Data Synthesis & Augmentation
    # -------------------------------------------------------------------------

    def synthesize(self, rows: int = 1000, *, seed: int | None = None) -> "Workspace":
        """Generate synthetic data matching the active sheet's schema and profile.

        Creates a new sheet named ``<current>_synthetic`` with realistic
        fake data that mirrors the distributions of the original.

        Args:
            rows: Number of rows to generate.
            seed: Random seed for reproducibility.

        Returns:
            Self (with the new synthetic sheet active).
        """
        self._require_active_sheet()
        from .synthesis import synthesize

        synthetic_df = synthesize(self.df, rows=rows, seed=seed)
        source_name = self.current_sheet_name
        new_name = f"{source_name}_synthetic"
        self.load_df(synthetic_df, name=new_name)
        self.switch(new_name)
        self._record_operation(
            OperationKind.SYNTHESIZE, new_name,
            metadata={"rows": rows, "seed": seed, "source": source_name},
        )
        return self

    def impute(self, column: str, *, method: str = "median") -> "Workspace":
        """Fill null values in a column using the specified strategy.

        Args:
            column: Column name to impute.
            method: One of "mean", "median", "mode", "forward",
                "backward", "zero", "interpolate".

        Returns:
            Self (with imputed data in the active sheet).
        """
        self._require_active_sheet()
        from .synthesis import impute

        snapshot = self.df
        new_df = impute(self.df, column, method=method)
        self.current_sheet.df = new_df
        self._record_operation(
            OperationKind.IMPUTE, self.current_sheet_name,
            metadata={"column": column, "method": method},
            snapshot=snapshot,
        )
        return self

    def augment(self, kind: str) -> "Workspace":
        """Add a derived column to the active sheet.

        Args:
            kind: Augmentation type — "fill_rate", "row_hash", or
                "row_number".

        Returns:
            Self (with the new column added).
        """
        self._require_active_sheet()
        from .synthesis import augment_fill_rate, augment_row_hash, augment_row_number

        snapshot = self.df
        if kind == "fill_rate":
            self.current_sheet.df = augment_fill_rate(self.df)
        elif kind == "row_hash":
            self.current_sheet.df = augment_row_hash(self.df)
        elif kind == "row_number":
            self.current_sheet.df = augment_row_number(self.df)
        else:
            raise ValueError(f"Unknown augmentation kind '{kind}'. Valid: fill_rate, row_hash, row_number")
        self._record_operation(
            OperationKind.AUGMENT, self.current_sheet_name,
            metadata={"kind": kind},
            snapshot=snapshot,
        )
        return self

    # -------------------------------------------------------------------------
    # Correlation Analysis
    # -------------------------------------------------------------------------

    def correlations(self, *, method: str = "pearson", min_abs: float = 0.0) -> dict[str, Any]:
        """Compute pairwise correlations between numeric columns.

        Args:
            method: Correlation method — "pearson" or "spearman".
            min_abs: Only include pairs with |correlation| >= this value.

        Returns:
            Dictionary with keys: method, pairs (list of dicts with
            column_a, column_b, correlation).

        Raises:
            ValueError: If no sheet is active, no data loaded, fewer than
                2 numeric columns, or invalid method.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        if method not in ("pearson", "spearman"):
            raise ValueError(f"Unknown correlation method: {method}. Use 'pearson' or 'spearman'.")

        numeric_cols = [col for col in sheet.df.columns if sheet.df[col].dtype.is_numeric()]

        if len(numeric_cols) < 2:
            raise ValueError("Need at least 2 numeric columns for correlation analysis")

        pairs: list[dict[str, Any]] = []

        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1 :]:
                # Drop rows where either column is null
                subset = sheet.df.select([col_a, col_b]).drop_nulls()
                if subset.height < 3:
                    continue

                corr = subset.select(pl.corr(col_a, col_b, method=method)).item()

                if corr is not None and abs(corr) >= min_abs:
                    pairs.append(
                        {
                            "column_a": col_a,
                            "column_b": col_b,
                            "correlation": round(corr, 4),
                        }
                    )

        # Sort by absolute correlation descending
        pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)

        return {
            "method": method,
            "n_numeric_columns": len(numeric_cols),
            "pairs": pairs,
        }

    def schema_info(self) -> dict[str, Any]:
        """Get schema information via Pointblank Schema inference.

        Returns column names, types, and structural metadata about the
        active sheet's data.

        Returns:
            Dictionary with keys: name, columns (list of {name, dtype}).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        from pointblank.schema import Schema as PBSchema

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        pb_schema = PBSchema(tbl=sheet.df)
        columns = [
            {"name": col_name, "dtype": col_type} for col_name, col_type in pb_schema.columns
        ]

        return {
            "name": sheet.name,
            "n_rows": sheet.df.height,
            "n_cols": sheet.df.width,
            "columns": columns,
        }

    def detect_types(self) -> dict[str, Any]:
        """Detect semantic types and suggest casts for the active sheet.

        Analyzes string columns for patterns that suggest a more specific type
        (dates, emails, URLs, integers, floats, booleans). Also flags potential
        PII columns.

        Returns:
            Dictionary with keys: name, suggestions (list of per-column dicts with
            column, current_type, detected_type, suggestion, confidence, pii).

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        import re

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        suggestions: list[dict[str, Any]] = []

        # Patterns for semantic type detection
        patterns = {
            "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
            "url": re.compile(r"^https?://\S+$"),
            "ipv4": re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"),
            "iso_date": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
            "iso_datetime": re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"),
            "us_date": re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),
            "integer": re.compile(r"^-?\d+$"),
            "float": re.compile(r"^-?\d+\.\d+$"),
            "boolean": re.compile(r"^(true|false|yes|no|1|0)$", re.IGNORECASE),
            "phone": re.compile(r"^[\+]?[\d\s\-\(\)]{7,15}$"),
            "uuid": re.compile(
                r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
            ),
        }

        # PII-indicating patterns
        pii_patterns = {"email", "phone", "ipv4"}
        pii_column_names = re.compile(
            r"(ssn|social.?security|passport|credit.?card|phone|email|address|"
            r"zip.?code|postal|birth.?date|dob|salary|income)",
            re.IGNORECASE,
        )

        for col_name in sheet.df.columns:
            dtype = sheet.df[col_name].dtype
            col_suggestion: dict[str, Any] = {
                "column": col_name,
                "current_type": str(dtype),
                "detected_type": None,
                "suggestion": None,
                "confidence": 0.0,
                "pii": False,
            }

            # Check column name for PII indicators
            if pii_column_names.search(col_name):
                col_suggestion["pii"] = True

            # Only analyze string columns for type suggestions
            if dtype == pl.Utf8 or dtype == pl.String:
                # Sample non-null values for pattern matching
                non_null = sheet.df[col_name].drop_nulls()
                if non_null.len() == 0:
                    suggestions.append(col_suggestion)
                    continue

                sample_size = min(100, non_null.len())
                sample_vals = non_null.head(sample_size).to_list()

                # Test each pattern
                best_match = None
                best_confidence = 0.0

                for pattern_name, pattern in patterns.items():
                    matches = sum(1 for v in sample_vals if pattern.match(str(v)))
                    confidence = matches / len(sample_vals)

                    if confidence > best_confidence and confidence >= 0.8:
                        best_match = pattern_name
                        best_confidence = confidence

                if best_match:
                    col_suggestion["detected_type"] = best_match
                    col_suggestion["confidence"] = round(best_confidence, 3)

                    # Map detected type to Polars cast suggestion
                    cast_map = {
                        "iso_date": "Cast to pl.Date (format: '%Y-%m-%d')",
                        "iso_datetime": "Cast to pl.Datetime",
                        "us_date": "Cast to pl.Date (format: '%m/%d/%Y')",
                        "integer": "Cast to pl.Int64",
                        "float": "Cast to pl.Float64",
                        "boolean": "Cast to pl.Boolean",
                    }
                    col_suggestion["suggestion"] = cast_map.get(best_match)

                    # Check for PII in detected patterns
                    if best_match in pii_patterns:
                        col_suggestion["pii"] = True

            suggestions.append(col_suggestion)

        return {
            "name": sheet.name,
            "suggestions": suggestions,
        }

    def detect_outliers(self, *, method: str = "iqr", threshold: float = 1.5) -> dict[str, Any]:
        """Detect outliers in numeric columns of the active sheet.

        Args:
            method: Detection method. "iqr" (interquartile range) or "zscore".
            threshold: For IQR method, the multiplier (default 1.5).
                      For zscore method, the number of standard deviations (default 3.0).

        Returns:
            Dictionary with keys: name, method, threshold, columns (list of
            per-column dicts with column, n_outliers, outlier_bounds, outlier_indices).

        Raises:
            ValueError: If no sheet is active, no data loaded, or invalid method.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        if method not in ("iqr", "zscore"):
            raise ValueError(f"Unknown outlier method: {method}. Use 'iqr' or 'zscore'.")

        if method == "zscore" and threshold == 1.5:
            threshold = 3.0  # sensible default for zscore

        results: list[dict[str, Any]] = []

        for col_name in sheet.df.columns:
            dtype = sheet.df[col_name].dtype
            if not dtype.is_numeric():
                continue

            col_data = sheet.df[col_name].drop_nulls()
            if col_data.len() < 4:
                continue

            if method == "iqr":
                q1 = col_data.quantile(0.25)
                q3 = col_data.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
            else:  # zscore
                mean = col_data.mean()
                std = col_data.std()
                if std == 0:
                    continue
                lower = mean - threshold * std
                upper = mean + threshold * std

            # Find outlier indices
            outlier_mask = (sheet.df[col_name] < lower) | (sheet.df[col_name] > upper)
            outlier_indices = [
                i for i, is_outlier in enumerate(outlier_mask.to_list()) if is_outlier
            ]

            results.append(
                {
                    "column": col_name,
                    "n_outliers": len(outlier_indices),
                    "lower_bound": round(lower, 6),
                    "upper_bound": round(upper, 6),
                    "outlier_indices": outlier_indices[:50],  # Cap at 50 indices
                }
            )

        return {
            "name": sheet.name,
            "method": method,
            "threshold": threshold,
            "columns": results,
        }

    def describe(self) -> str:
        """Generate a natural language description of the active sheet's data.

        Uses the scan results and schema to produce a plain-English summary
        suitable for both humans and LLM context. Does not call an external LLM —
        produces a deterministic description from statistics.

        Returns:
            A plain-English description of the dataset.

        Raises:
            ValueError: If no sheet is active or no data loaded.
        """
        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data loaded in active sheet")

        df = sheet.df
        n_rows, n_cols = df.shape
        parts: list[str] = []

        # Opening summary
        parts.append(f"Dataset '{sheet.name}': {n_rows:,} rows × {n_cols} columns.")

        # Column type breakdown
        type_counts: dict[str, int] = {}
        for dtype in df.dtypes:
            category = (
                "numeric"
                if dtype.is_numeric()
                else ("temporal" if dtype.is_temporal() else "string/other")
            )
            type_counts[category] = type_counts.get(category, 0) + 1

        type_parts = [f"{count} {cat}" for cat, count in type_counts.items()]
        parts.append(f"Column types: {', '.join(type_parts)}.")

        # Completeness
        total_cells = n_rows * n_cols
        total_nulls = sum(df[col].null_count() for col in df.columns)
        if total_nulls == 0:
            parts.append("Data is fully complete (no missing values).")
        else:
            pct_missing = (total_nulls / total_cells) * 100
            null_cols = [col for col in df.columns if df[col].null_count() > 0]
            parts.append(
                f"Missing values: {total_nulls:,} ({pct_missing:.1f}% of all cells) "
                f"across {len(null_cols)} column(s): {', '.join(null_cols[:5])}"
                f"{'...' if len(null_cols) > 5 else ''}."
            )

        # Numeric column summaries
        numeric_cols = [col for col in df.columns if df[col].dtype.is_numeric()]
        if numeric_cols:
            summaries = []
            for col in numeric_cols[:5]:  # Cap at 5
                col_data = df[col].drop_nulls()
                if col_data.len() > 0:
                    min_v = col_data.min()
                    max_v = col_data.max()
                    mean_v = col_data.mean()
                    summaries.append(f"'{col}' ranges {min_v}–{max_v} (mean: {mean_v:.4g})")
            if summaries:
                parts.append("Numeric highlights: " + "; ".join(summaries) + ".")

        # String column cardinality
        str_cols = [col for col in df.columns if df[col].dtype in (pl.Utf8, pl.String)]
        if str_cols:
            low_card = []
            for col in str_cols:
                n_unique = df[col].n_unique()
                if n_unique <= 10:
                    low_card.append(f"'{col}' ({n_unique} unique values)")
            if low_card:
                parts.append(f"Categorical columns: {', '.join(low_card[:5])}.")

        # Duplicate info
        n_dupes = n_rows - df.unique().height
        if n_dupes > 0:
            parts.append(f"Contains {n_dupes:,} duplicate row(s).")

        return " ".join(parts)

    def sample(self, n: int = 10) -> pl.DataFrame | None:
        """Get a random sample of rows from the active sheet.

        Args:
            n: Number of rows to sample.

        Returns:
            Sampled DataFrame, or None if no data.
        """
        if self.df is None:
            return None
        n = min(n, self.df.height)
        return self.df.sample(n) if n > 0 else self.df.head(0)

    # -------------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------------

    def export(
        self,
        dest: str | Path,
        *,
        format: str | None = None,
        table: str | None = None,
        mode: str = "replace",
    ) -> "Workspace":
        """Export the active sheet to a file, database, or cloud storage.

        Args:
            dest: Destination — file path, cloud URL (s3://, gs://), or
                database connection string (postgresql://, sqlite://, etc.).
            format: File format. Auto-detected from extension if None.
            table: Table name for database destinations.
            mode: Write mode for databases — 'replace', 'append', or 'fail'.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If no data to export or unsupported format/destination.
        """
        from .exporters import export_to

        sheet = self._require_active_sheet()

        if sheet.df is None:
            raise ValueError("No data to export")

        meta = export_to(
            sheet.df, str(dest), format=format, table=table, mode=mode
        )

        self._record_operation(
            kind=OperationKind.EXPORT,
            sheet=sheet.name,
            metadata=meta,
        )

        return self

    def to_great_table(
        self,
        *,
        title: str | None = None,
        subtitle: str | None = None,
        rowname_col: str | None = None,
        groupname_col: str | None = None,
        fmt_number: list[str] | None = None,
        fmt_currency: list[str] | None = None,
        fmt_percent: list[str] | None = None,
        fmt_integer: list[str] | None = None,
        locale: str | None = None,
        source_note: str | None = None,
        striping: bool = False,
        stylize: int | None = None,
    ) -> "Any":
        """Create a great_tables GT object from the active sheet, made by its table steps
        and then the steps these arguments say.

        Args:
            title: Table title.
            subtitle: Table subtitle.
            rowname_col: Column to use as row names.
            groupname_col: Column to use for row grouping.
            fmt_number: Columns to format as numbers.
            fmt_currency: Columns to format as currency.
            fmt_percent: Columns to format as percentages.
            fmt_integer: Columns to format as integers.
            locale: Locale for formatting.
            source_note: Source note at table footer.
            striping: Enable row striping.
            stylize: Built-in style preset (1-6).

        Returns:
            A great_tables GT object.

        Raises:
            ImportError: If great_tables is not installed.
            ValueError: If no active sheet or invalid columns.
        """
        from .gt_export import to_great_table

        sheet = self._require_active_sheet()
        if sheet.df is None:
            raise ValueError("No data to export")

        return to_great_table(
            sheet.df,
            title=title,
            subtitle=subtitle,
            rowname_col=rowname_col,
            groupname_col=groupname_col,
            fmt_number=fmt_number,
            fmt_currency=fmt_currency,
            fmt_percent=fmt_percent,
            fmt_integer=fmt_integer,
            locale=locale,
            source_note=source_note,
            striping=striping,
            stylize=stylize,
            steps=sheet.table_steps,
        )

    # -------------------------------------------------------------------------
    # History & Code Generation
    # -------------------------------------------------------------------------

    def history(self) -> list[Operation]:
        """Get the full operation journal.

        Returns:
            List of all operations performed in this workspace session.
        """
        return list(self._journal)

    def history_summary(self) -> list[dict[str, Any]]:
        """Get a concise summary of the operation journal (no snapshots).

        Returns:
            List of dicts with operation metadata.
        """
        return [
            {
                "id": op.id,
                "timestamp": op.timestamp.isoformat(),
                "kind": op.kind.value,
                "sheet": op.sheet,
                "expr": op.expr,
                "description": op.metadata.get("description", ""),
            }
            for op in self._journal
        ]

    def generate_code(self) -> str:
        """Generate reproducible Polars code from the active sheet's transforms.

        Returns:
            Python code string that reproduces the transformations.
        """
        sheet = self._require_active_sheet()
        return generate_polars_code(_enabled(sheet.transform_steps))

    def generate_pipeline(
        self,
        *,
        format: str = "polars",
        source: str | None = None,
        output: str | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> str:
        """Generate production-ready pipeline code from transform history.

        Args:
            format: Output format — 'polars', 'sql', 'dbt', or 'script'.
            source: Source file path (for loader/comments). Uses loaded file if None.
            output: Output file path (for export line).
            name: Pipeline/model name.
            description: Description for the generated code.

        Returns:
            Generated code string.

        Raises:
            ValueError: If no active sheet or unknown format.
        """
        from .codegen import generate_pipeline

        sheet = self._require_active_sheet()
        # Use the loaded file path as source if not provided
        if source is None:
            source = getattr(self, "_source_file", None)

        return generate_pipeline(
            _enabled(sheet.transform_steps),
            format=format,
            source=source,
            output=output,
            name=name,
            description=description,
            schema=dict(sheet.df.schema) if sheet.df is not None else None,
        )

    # -------------------------------------------------------------------------
    # Undo / Redo
    # -------------------------------------------------------------------------

    def undo(self) -> "Workspace":
        """Undo the most recent operation that changed data.

        Any journaled operation with a snapshot can be undone (transforms, SQL,
        checkouts, imputation, recipes...). Loads, exports, and sheet switches
        are skipped.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If there is nothing to undo.
        """
        for i in range(len(self._journal) - 1, -1, -1):
            op = self._journal[i]
            if op.snapshot is None and op.table_snapshot is None and op.kind != OperationKind.PLOT:
                continue
            sheet = self._workbook.sheets.get(op.sheet)
            if sheet is not None and op.kind == OperationKind.PLOT:
                op.redo_plot, sheet.plot = sheet.plot, op.plot_snapshot
            elif sheet is not None and op.table_snapshot is not None:
                # A change to the table: the data stays as it is
                op.redo_table, sheet.table_steps = sheet.table_steps, list(op.table_snapshot)
            elif sheet is not None:
                op.redo_snapshot = sheet.frame
                sheet.frame = op.snapshot
                if op.steps_snapshot is not None:
                    op.redo_steps = list(sheet.transform_steps)
                    sheet.transform_steps = list(op.steps_snapshot)
                elif op.transform_step is not None and op.transform_step in sheet.transform_steps:
                    sheet.transform_steps.remove(op.transform_step)

            self._journal.pop(i)
            self._redo_stack.append(op)
            self._audit("undo", op.sheet, {"operation": op.id, "step": op.step})
            return self

        raise ValueError("Nothing to undo")

    def redo(self) -> "Workspace":
        """Redo the most recently undone operation.

        Restores the exact post-operation state rather than re-running it, so
        redo is correct for every kind of operation (including SQL and checkouts).

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If there is nothing to redo.
        """
        if not self._redo_stack:
            raise ValueError("Nothing to redo")

        op = self._redo_stack[-1]
        sheet = self._workbook.sheets.get(op.sheet)
        if sheet is None:
            raise ValueError(f"Sheet '{op.sheet}' no longer exists")
        if not sheet.has_data():
            raise ValueError(f"Sheet '{op.sheet}' has no data")
        self._redo_stack.pop()

        if op.kind in (OperationKind.TABLE, OperationKind.PLOT):
            if op.kind == OperationKind.PLOT:
                op.plot_snapshot, sheet.plot, op.redo_plot = sheet.plot, op.redo_plot, None
            else:
                op.table_snapshot, sheet.table_steps = sheet.table_steps, list(op.redo_table or [])
                op.redo_table = None
            op.timestamp = datetime.now(timezone.utc)
            self._journal.append(op)
            self._audit("redo", op.sheet, {"operation": op.id, "step": op.step})
            return self

        op.snapshot = sheet.frame
        if op.redo_snapshot is not None:
            sheet.frame = op.redo_snapshot
        elif op.step is not None:
            sheet.frame = Step.from_dict(op.step).apply(sheet.frame)
        op.redo_snapshot = None
        if op.redo_steps is not None:
            op.steps_snapshot = list(sheet.transform_steps)
            sheet.transform_steps = op.redo_steps
            op.redo_steps = None
        elif op.transform_step is not None:
            sheet.transform_steps.append(op.transform_step)

        op.timestamp = datetime.now(timezone.utc)
        self._journal.append(op)
        self._audit("redo", op.sheet, {"operation": op.id, "step": op.step})
        return self

    @property
    def can_undo(self) -> bool:
        """Whether there are operations that can be undone."""
        return any(
            op.snapshot is not None
            or op.table_snapshot is not None
            or op.kind == OperationKind.PLOT
            for op in self._journal
        )

    @property
    def can_redo(self) -> bool:
        """Whether there are operations that can be redone."""
        return len(self._redo_stack) > 0

    # -------------------------------------------------------------------------
    # Version Control
    # -------------------------------------------------------------------------

    def _get_version_store(self) -> Any:
        """Lazy-load the VersionStore."""
        if self._version_store is None:
            from .versioning import VersionStore

            self._version_store = VersionStore()
        return self._version_store

    def keep_commits(self, folder: str | Path) -> "Workspace":
        """Keep commits in a folder, so they last between runs (`sweet commit` keeps a
        file's in `.sweet/commits/<name>/` beside it). Commits already there are read back,
        for `version_log`, `diff`, and `checkout`.

        Returns:
            self (for method chaining).
        """
        from .versioning import VersionStore

        self._version_store = VersionStore(folder)
        return self

    def _get_pattern_store(self) -> Any:
        """Lazy-load the PatternStore."""
        if self._pattern_store is None:
            from .patterns import PatternStore

            self._pattern_store = PatternStore()
        return self._pattern_store

    def commit(self, message: str) -> dict[str, Any]:
        """Create a versioned snapshot of the current sheet's data.

        Args:
            message: Commit message describing this state.

        Returns:
            Dict with commit info (id, message, timestamp, shape).

        Raises:
            ValueError: If no active sheet or no data.
        """
        sheet = self._require_active_sheet()
        if sheet.df is None:
            raise ValueError("No data to commit.")

        store = self._get_version_store()
        c = store.commit(sheet.df, sheet.name, message, metadata={"ops": len(self._journal)})

        return {
            "id": c.id,
            "message": c.message,
            "timestamp": c.timestamp.isoformat(),
            "sheet": c.sheet_name,
            "shape": c.shape,
        }

    def version_log(
        self, *, sheet: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Get commit history for the workspace.

        Args:
            sheet: Filter to a specific sheet. None = all commits.
            limit: Maximum number of commits to return.

        Returns:
            List of commit summaries (most recent first).
        """
        store = self._get_version_store()
        # Default to current sheet if one exists
        if sheet is None and self.current_sheet_name:
            sheet = self.current_sheet_name

        commits = store.log(sheet, limit=limit)
        return [
            {
                "id": c.id,
                "message": c.message,
                "timestamp": c.timestamp.isoformat(),
                "sheet": c.sheet_name,
                "shape": c.shape,
                "parent_id": c.parent_id,
            }
            for c in commits
        ]

    def checkout(self, commit_id: str) -> "Workspace":
        """Restore the active sheet's data to a previous commit.

        Args:
            commit_id: The commit ID (or unique prefix) to restore.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If commit not found or no active sheet.
        """
        store = self._get_version_store()
        commit = store.get_commit(commit_id)
        df = commit.snapshot.clone()

        sheet = self._require_active_sheet()

        # Record current state for undo
        self._record_operation(
            kind=OperationKind.TRANSFORM,
            sheet=sheet.name,
            expr=f"checkout('{commit_id}')",
            metadata={"description": f"Checkout commit {commit.id}: {commit.message}"},
            snapshot=sheet.df.clone() if sheet.df is not None else None,
        )

        sheet.df = df
        return self

    def diff(
        self,
        target: str | pl.DataFrame | None = None,
        *,
        key_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Diff the current sheet against a commit, another sheet, or a DataFrame.

        Args:
            target: A commit ID, sheet name, or DataFrame to compare against.
                If None, diffs against the most recent commit.
            key_columns: Columns to use as row identity for matching.

        Returns:
            Dict with diff summary and details.

        Raises:
            ValueError: If no active sheet or target not found.
        """
        from .versioning import diff as compute_diff

        sheet = self._require_active_sheet()
        if sheet.df is None:
            raise ValueError("No data in active sheet.")

        current_df = sheet.df

        # Resolve target
        if target is None:
            # Diff against most recent commit for this sheet
            store = self._get_version_store()
            commits = store.log(sheet.name, limit=1)
            if not commits:
                raise ValueError("No commits to diff against. Commit first.")
            target_df = commits[0].snapshot
        elif isinstance(target, pl.DataFrame):
            target_df = target
        else:
            # Try as commit ID first, then as sheet name
            store = self._get_version_store()
            try:
                commit = store.get_commit(target)
                target_df = commit.snapshot
            except ValueError:
                # Try as sheet name
                other_sheet = self._workbook.sheets.get(target)
                if other_sheet is None or other_sheet.df is None:
                    raise ValueError(
                        f"'{target}' is not a valid commit ID or sheet name."
                    )
                target_df = other_sheet.df

        result = compute_diff(target_df, current_df, key_columns=key_columns)

        return {
            "has_changes": result.has_changes,
            "summary": result.summary(),
            "rows_added": result.rows_added,
            "rows_removed": result.rows_removed,
            "rows_modified": result.rows_modified,
            "columns_added": result.columns_added,
            "columns_removed": result.columns_removed,
            "schema_changes": result.schema_changes,
            "shape_left": result.shape_left,
            "shape_right": result.shape_right,
            "sample_changes": result.sample_changes,
        }

    # -------------------------------------------------------------------------
    # Team Conventions
    # -------------------------------------------------------------------------

    def load_conventions(self, path: str | Path | None = None) -> "Workspace":
        """Load team conventions from a YAML file.

        If no path is given, searches for ``.sweet/conventions.yaml``
        walking up from the current directory.

        Args:
            path: Explicit path to conventions YAML, or None to auto-discover.

        Returns:
            Self (conventions are stored for subsequent validation).

        Raises:
            FileNotFoundError: If no conventions file is found.
        """
        from .conventions import find_conventions_file, load_conventions

        if path is None:
            found = find_conventions_file()
            if found is None:
                raise FileNotFoundError(
                    "No .sweet/conventions.yaml found. "
                    "Use 'sweet conventions init' to create one."
                )
            path = found

        self._conventions = load_conventions(path)
        return self

    def check_conventions(self, *, sheet_name: str | None = None) -> list[dict[str, Any]]:
        """Validate the active sheet against loaded conventions.

        Args:
            sheet_name: Override sheet name for validation (defaults to current).

        Returns:
            List of violation dicts with keys: rule, message, column, sheet, severity.

        Raises:
            ValueError: If no conventions have been loaded.
        """
        self._require_active_sheet()

        conventions = getattr(self, "_conventions", None)
        if conventions is None:
            raise ValueError(
                "No conventions loaded. Call load_conventions() first."
            )

        from .conventions import validate

        name = sheet_name or self.current_sheet_name or ""
        violations = validate(self.df, conventions, sheet_name=name)
        return [
            {
                "rule": v.rule,
                "message": v.message,
                "column": v.column,
                "sheet": v.sheet,
                "severity": v.severity,
            }
            for v in violations
        ]

    # -------------------------------------------------------------------------
    # Natural Language Transforms
    # -------------------------------------------------------------------------

    def nl_transform(self, text: str) -> "Workspace":
        """Apply a transformation described in natural language.

        Translates the text into a Polars expression and applies it
        to the active sheet. Raises ValueError if the text cannot be
        translated.

        Args:
            text: Natural language description of the operation.

        Returns:
            Self (with the transform applied).

        Raises:
            ValueError: If the text cannot be translated to an expression.
        """
        self._require_active_sheet()
        from .nl_translate import translate

        result = translate(text)
        if result is None:
            raise ValueError(
                f"Could not translate to a Polars expression: {text!r}"
            )
        self.transform(result.expression, description=text)
        return self

    def nl_translate(self, text: str) -> dict[str, Any] | None:
        """Translate natural language to a Polars expression without applying it.

        Useful for previewing what would be executed.

        Args:
            text: Natural language description of the operation.

        Returns:
            Dict with keys: expression, description, confidence, operation.
            None if no translation is possible.
        """
        from .nl_translate import translate

        result = translate(text)
        if result is None:
            return None
        return {
            "expression": result.expression,
            "description": result.description,
            "confidence": result.confidence,
            "operation": result.operation,
        }

    def nl_pipeline(self, text: str) -> "Workspace":
        """Apply multiple transformations described in natural language.

        Splits on 'then', ';', or numbered steps and applies each in order.

        Args:
            text: Natural language with one or more operations.

        Returns:
            Self (with all translatable transforms applied).

        Raises:
            ValueError: If no operations could be translated.
        """
        self._require_active_sheet()
        from .nl_translate import translate_multi

        results = translate_multi(text)
        if not results:
            raise ValueError(
                f"Could not translate any operations from: {text!r}"
            )
        for r in results:
            self.transform(r.expression, description=r.description)
        return self

    # -------------------------------------------------------------------------
    # Anomaly Explanation
    # -------------------------------------------------------------------------

    def explain_anomalies(
        self,
        *,
        z_threshold: float = 3.0,
        iqr_factor: float = 1.5,
        null_cluster_threshold: float = 0.10,
    ) -> list[dict[str, Any]]:
        """Detect and explain anomalies in the active sheet.

        Returns a list of anomaly dicts with keys: column, kind, severity,
        description, rows, values, stats, explanation.
        """
        self._require_active_sheet()
        from .anomalies import explain_anomalies

        results = explain_anomalies(
            self.df,
            z_threshold=z_threshold,
            iqr_factor=iqr_factor,
            null_cluster_threshold=null_cluster_threshold,
        )
        return [a.to_dict() for a in results]

    # -------------------------------------------------------------------------
    # Cross-Dataset Intelligence
    # -------------------------------------------------------------------------

    def discover_relationships(
        self,
        *,
        min_match_rate: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Discover relationships between columns across all loaded sheets.

        Returns a list of relationship dicts sorted by confidence.
        """
        from .relationships import discover_relationships

        sheets = {name: sheet.df for name, sheet in self._workbook.sheets.items()}
        results = discover_relationships(sheets, min_match_rate=min_match_rate)
        return [r.to_dict() for r in results]

    def suggest_joins(self, *, min_match_rate: float = 0.5) -> list[dict[str, Any]]:
        """Suggest join operations based on discovered relationships.

        Returns a list of join suggestion dicts sorted by confidence.
        """
        from .relationships import suggest_joins

        sheets = {name: sheet.df for name, sheet in self._workbook.sheets.items()}
        results = suggest_joins(sheets, min_match_rate=min_match_rate)
        return [s.to_dict() for s in results]

    def auto_join(
        self,
        left_sheet: str,
        right_sheet: str,
        *,
        min_match_rate: float = 0.5,
        join_type: str | None = None,
        target_name: str | None = None,
    ) -> "Workspace":
        """Automatically join two sheets by discovering the best join key.

        Creates a new sheet with the join result.

        Args:
            left_sheet: Name of the left sheet.
            right_sheet: Name of the right sheet.
            min_match_rate: Minimum overlap fraction for key discovery.
            join_type: Override join type ("inner", "left").
            target_name: Name for the resulting sheet (default: left_right_joined).

        Returns:
            Self (with new joined sheet as active).

        Raises:
            ValueError: If sheets not found or no join key discovered.
        """
        if left_sheet not in self._workbook.sheets:
            raise ValueError(f"Sheet not found: {left_sheet!r}")
        if right_sheet not in self._workbook.sheets:
            raise ValueError(f"Sheet not found: {right_sheet!r}")

        from .relationships import auto_join

        left_df = self._workbook.sheets[left_sheet].df
        right_df = self._workbook.sheets[right_sheet].df

        result_df, suggestion = auto_join(
            left_df,
            right_df,
            left_name=left_sheet,
            right_name=right_sheet,
            min_match_rate=min_match_rate,
            join_type=join_type,
        )

        name = target_name or f"{left_sheet}_{right_sheet}_joined"
        self.load_df(result_df, name=name)
        self.switch(name)
        self._record_operation(
            OperationKind.TRANSFORM,
            name,
            metadata={
                "action": "auto_join",
                "left": left_sheet,
                "right": right_sheet,
                "join_keys": suggestion.join_keys if suggestion else [],
                "join_type": suggestion.join_type if suggestion else "unknown",
            },
        )
        return self

    # -------------------------------------------------------------------------
    # Data Quality Rules
    # -------------------------------------------------------------------------

    def validate_rules(
        self,
        rules: list | dict | str,
    ) -> dict:
        """Validate the active sheet against data quality rules.

        Args:
            rules: Either a list of rule dicts, a dict with a 'rules' key,
                   or a file path to a YAML rules file.

        Returns:
            Dict with keys: passed, rules_checked, rules_passed,
            error_count, warning_count, violations.
        """
        self._require_active_sheet()
        from .rules import load_rules_from_file, parse_rules, validate

        if isinstance(rules, str):
            parsed = load_rules_from_file(rules)
        else:
            parsed = parse_rules(rules)

        result = validate(self.df, parsed)
        return result.to_dict()

    #: The rows of a lazy sheet its rules check: its first
    RULE_ROWS = 100_000

    def set_rules(
        self,
        rules: list | dict | str | Path | None,
        *,
        sheet_name: str | None = None,
        author: str = "human",
    ) -> "Workspace":
        """Check a sheet (default: active) against data quality rules from now on (see
        `rules.parse_rules`), or stop, with None. A branch of it is checked against them too.

        Each pending proposal on it then says what it would do to them (`Proposal.guard`),
        and so does `guard` for any step; `check_rules` checks them on the data, and
        `rule_report` makes their Pointblank report.

        Args:
            rules: A rules file's path, its rules (a list of rule dicts or `Rule`s, or a dict
                with a `rules` key), or None.

        Raises:
            ValueError: If the rules can't be read.
        """
        from .rules import load_rules_from_file, parse_rules

        sheet = self._sheet(sheet_name)
        if rules is None:
            self._rules.pop(sheet.name, None)
            parsed, source = [], None
        elif isinstance(rules, (str, Path)):
            try:
                parsed, source = load_rules_from_file(rules), str(rules)
            except Exception as e:  # (A file that isn't there, isn't YAML, or has no rules)
                why = e.strerror if isinstance(e, OSError) and e.strerror else str(e).strip()
                why = why.splitlines()[0] if why else type(e).__name__
                raise ValueError(f"Can't read the rules in {rules}: {why}") from e
        elif isinstance(rules, list) and all(isinstance(r, Rule) for r in rules):
            parsed, source = list(rules), None
        else:
            parsed, source = parse_rules(rules), None
        if rules is not None:
            self._rules[sheet.name] = (parsed, source)
        self._guard_pending(sheet.name)
        payload = {"rules": [r.name for r in parsed], "source": source}
        self._audit("rules", sheet.name, payload, author=author)
        return self

    def rules(self, sheet_name: str | None = None) -> list[Rule]:
        """The rules a sheet (default: active) is checked against (see `set_rules`)."""
        return list(self._rules.get(self._sheet(sheet_name).name, ([], None))[0])

    def rules_source(self, sheet_name: str | None = None) -> str | None:
        """The file a sheet's rules are from (None for rules given as data, or none)."""
        return self._rules.get(self._sheet(sheet_name).name, ([], None))[1]

    def check_rules(
        self, sheet_name: str | None = None, *, frame: Any = None
    ) -> list[Violation | None]:
        """Check a sheet's rules (see `set_rules`) on its data: each rule's `Violation`, or
        None for a rule that holds, in the rules' order. A lazy sheet's rules check its first
        `RULE_ROWS` rows.

        Args:
            frame: The data to check in the sheet's place: as a preview would leave it, say.
        """
        from .rules import check

        sheet = self._sheet(sheet_name)
        rules = self.rules(sheet.name)
        if not rules:
            return []
        return check(self._rule_frame(sheet, sheet.frame if frame is None else frame), rules)

    def guard(
        self,
        step: Step | dict[str, Any],
        *,
        sheet_name: str | None = None,
        stacked: bool = True,
    ) -> list[RuleChange]:
        """What `step` would do to a sheet's rules (see `set_rules`): each rule it would
        break, make worse or better, or fix. On the sheet's data with its pending proposals
        applied, as a new proposal would apply, unless not `stacked`. Empty for a sheet
        without rules, or a table step.

        Raises:
            StepError: If the step fails on the data.
        """
        if isinstance(step, dict):
            step = any_step(step)
        sheet = self._sheet(sheet_name)
        if not self.rules(sheet.name) or isinstance(step, TableStep):
            return []
        frame = self.stacked_frame(sheet.name) if stacked else sheet.frame
        return self.rule_changes(step.apply(frame.lazy()), sheet_name=sheet.name, before=frame)

    def rule_changes(
        self, after: Any, *, sheet_name: str | None = None, before: Any = None
    ) -> list[RuleChange]:
        """What a change that leaves a sheet's data as `after` does to its rules (see
        `set_rules`), from `before` (default: its data now): as `guard` says for a step.
        Empty for a sheet without rules."""
        from .rules import check, compare

        sheet = self._sheet(sheet_name)
        rules = self.rules(sheet.name)
        if not rules:
            return []
        old = check(self._rule_frame(sheet, sheet.frame if before is None else before), rules)
        return compare(rules, old, check(self._rule_frame(sheet, after), rules))

    def rule_report(
        self, sheet_name: str | None = None, *, frame: Any = None, title: str = "Rules"
    ) -> Any:
        """A sheet's rules (see `set_rules`), checked on its data (or `frame`, as in
        `check_rules`), as a Pointblank report: a Great Tables table, a row for each rule.

        Raises:
            ValueError: If the sheet has no rules.
        """
        from .rule_report import report

        sheet = self._sheet(sheet_name)
        rules = self.rules(sheet.name)
        if not rules:
            raise ValueError(f"Sheet '{sheet.name}' has no rules: see set_rules")
        source = self.rules_source(sheet.name)
        df = self._rule_frame(sheet, sheet.frame if frame is None else frame)
        label = f"Rules from {Path(source).name}" if source else None
        return report(df, rules, title=title, name=sheet.name, label=label)

    def _rule_frame(self, sheet: Sheet, frame: Any) -> pl.DataFrame:
        """`frame` (`sheet`'s data, or as a step leaves it) as its rules check it: collected,
        without Sweet's own columns, and to its first `RULE_ROWS` rows for a lazy sheet."""
        lf = frame.lazy()
        names = [c for c in lf.collect_schema().names() if not c.startswith("__sweet_")]
        if sheet.is_lazy:
            return lf.select(names).head(self.RULE_ROWS).collect(engine="streaming")
        if isinstance(frame, pl.DataFrame):
            return frame.select(names)
        return lf.select(names).collect()

    def _guard_pending(self, sheet_name: str) -> None:
        """Work out again what each of a sheet's pending proposals does to its rules, in
        order (each on top of the ones before it). A proposal that fails has no guard (a
        recheck drops it), and the ones after it apply without it."""
        from .rules import check, compare

        pending = [p for p in self._proposals.values() if p.sheet == sheet_name]
        sheet = self._workbook.sheets.get(sheet_name)
        rules = self._rules.get(sheet_name, ([], None))[0]
        if not pending:
            return
        if not rules or sheet is None or not sheet.has_data():
            for proposal in pending:
                proposal.guard = None
            return
        frame = sheet.frame.lazy()
        before = check(self._rule_frame(sheet, frame), rules)
        for proposal in pending:
            if isinstance(proposal.step, TableStep):
                proposal.guard = None
                continue
            try:
                after_frame = proposal.step.apply(frame).lazy()
                after = check(self._rule_frame(sheet, after_frame), rules)
            except Exception:
                proposal.guard = None
                continue
            proposal.guard = compare(rules, before, after)
            frame, before = after_frame, after

    # -------------------------------------------------------------------------
    # Recipes
    # -------------------------------------------------------------------------

    def run_recipe(
        self,
        recipe_name_or_path: str,
        params: dict | None = None,
        *,
        stop_on_error: bool = True,
    ) -> dict:
        """Execute a recipe against the active sheet.

        Parameters
        ----------
        recipe_name_or_path
            Name of a built-in recipe, or path to a YAML recipe file.
        params
            Parameter overrides for the recipe.
        stop_on_error
            If True, stop at the first failing step.

        Returns
        -------
        dict
            Recipe execution result summary.
        """
        from .recipes import BUILTIN_RECIPES, execute_recipe, load_recipe

        sheet = self._require_active_sheet()

        # Resolve recipe
        if recipe_name_or_path in BUILTIN_RECIPES:
            recipe = BUILTIN_RECIPES[recipe_name_or_path]
        else:
            recipe = load_recipe(recipe_name_or_path)

        # Execute
        new_df, result = execute_recipe(
            sheet.df, recipe, params, stop_on_error=stop_on_error
        )

        # Apply result to active sheet
        snapshot = sheet.df if result.success else None
        if result.success:
            sheet.df = new_df

        self._record_operation(
            OperationKind.RECIPE,
            sheet.name,
            metadata={
                "recipe": recipe.name,
                "params": params or {},
                "success": result.success,
                "steps_completed": result.steps_completed,
                "total_steps": result.total_steps,
            },
            snapshot=snapshot,
        )
        return result.to_dict()

    def list_recipes(self, recipe_dir: str | None = None) -> list[dict]:
        """List available recipes.

        Parameters
        ----------
        recipe_dir
            Optional directory to scan for user recipe YAML files.

        Returns
        -------
        list[dict]
            List of recipe summaries.
        """
        from .recipes import list_recipes

        return list_recipes(include_builtin=True, recipe_dir=recipe_dir)

    # -------------------------------------------------------------------------
    # Private Helpers
    # -------------------------------------------------------------------------

    def _require_active_sheet(self) -> Sheet:
        """Get the active sheet or raise ValueError."""
        sheet = self.current_sheet
        if sheet is None:
            raise ValueError("No active sheet. Load data first.")
        return sheet

    def _record_operation(
        self,
        kind: OperationKind,
        sheet: str,
        expr: str | None = None,
        metadata: dict[str, Any] | None = None,
        input_hash: str = "",
        output_hash: str = "",
        snapshot: pl.DataFrame | None = None,
        *,
        author: str = "human",
        step: dict[str, Any] | None = None,
        transform_step: TransformStep | None = None,
        steps_snapshot: list[TransformStep] | None = None,
        table_snapshot: list[TableStep] | None = None,
        plot_snapshot: Plot | None = None,
    ) -> Operation:
        """Record an operation in the undo journal and the audit log, then notify listeners.
        (`table_snapshot` is the sheet's table steps before a change to them, and
        `plot_snapshot` its plot before a PLOT operation.)"""
        op = Operation(
            id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc),
            kind=kind,
            sheet=sheet,
            expr=expr,
            metadata=metadata or {},
            input_hash=input_hash,
            output_hash=output_hash,
            snapshot=snapshot,
            author=author,
            step=step,
            transform_step=transform_step,
            steps_snapshot=steps_snapshot,
            table_snapshot=table_snapshot,
            plot_snapshot=plot_snapshot,
        )
        self._journal.append(op)
        if snapshot is not None and step is None and steps_snapshot is None:
            # A data change outside the step system: the sheet can't be rebuilt from steps
            target = self._workbook.sheets.get(sheet)
            if target is not None:
                target.base = None
        # Any new data change invalidates the redo stack (standard undo/redo behavior)
        if snapshot is not None or table_snapshot is not None or kind == OperationKind.PLOT:
            self._redo_stack.clear()

        payload: dict[str, Any] = {"operation": op.id, "metadata": op.metadata}
        if expr is not None:
            payload["expr"] = expr
        if step is not None:
            payload["step"] = step
        if input_hash or output_hash:
            payload["input_hash"], payload["output_hash"] = input_hash, output_hash
        if kind == OperationKind.PLOT:
            action = "plot"
        elif table_snapshot is not None:
            action = "table"
        else:
            action = "step" if step is not None else kind.value
        self._audit(action, sheet, payload, author=author)
        return op

    def _audit(
        self, action: str, sheet: str, payload: dict[str, Any], *, author: str = "human"
    ) -> None:
        self.audit.append(action, sheet=sheet, author=author, payload=payload)
        if action in self._RECHECK and sheet in self._rules:  # (Before listeners hear of it)
            self._guard_pending(sheet)
        self._emit(action, {"sheet": sheet, "author": author, **payload})
        if action in self._RECHECK and any(p.sheet == sheet for p in self._proposals.values()):
            self._recheck(sheet, author)

    @staticmethod
    def _detect_format(path: Path) -> str:
        """Detect file format from extension."""
        from .io import format_for_path

        return format_for_path(path)
