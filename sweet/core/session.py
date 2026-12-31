"""Session: the shared surface through which people and agents work on data.

A `Session` wraps a `Workspace` with the things collaboration needs:

- a `Policy` (agent permission mode and column masks), applied to everything
  an agent reads
- shared attention: the human's selection, and the agent's highlights and
  annotations
- agent presence, narration, and demonstration playback with human take-over
- an event stream, so UIs and remote clients see each other's changes

It works headless (an agent working alone) or attached to the viewer, which
supplies a `ui` adapter for screen state and commands. The session server
(`sweet.session.server`) exposes these methods to other processes.

Every method takes `author`: "human" for the person at the keyboard, or
"agent:<name>" for agents. Permissions and masking depend on it.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from .audit import AUDIT_FILE
from .diff import CHANGED_PREFIX, OLD_PREFIX, TableDiff, diff_frames, is_internal, old_column
from .lesson import effect
from .policy import (
    MODES,
    REDACTED,
    ColumnMask,
    Policy,
    PolicyError,
    detect_pii,
    is_agent,
    references_any,
)
from .steps import Step, StepError, filter_sql, frame_schema, parse_dtype
from .renderers import png_size, render, table_text
from .rules import RuleChange
from .table_steps import TableStep, any_step, build_table
from .text_form import parse_step, split_steps, step_line
from .view import ROW_ID, TableView
from .alerts import Alert, AlertMonitor, rule_from_dict
from .stream import pump
from .workspace import Workspace

EventListener = Callable[[str, dict[str, Any]], None]



class SessionError(Exception):
    """A request couldn't be carried out."""


class ControlError(SessionError):
    """The person at the keyboard has taken control; agents must wait for them to resume."""


class Conflict(SessionError):
    """A change from the HTML view is out of step with the viewer: another viewer has
    control, it shows something other than the sheet's live data, or the rows have changed
    since the page showed them."""


class Unconfirmed(Conflict):
    """A change from the HTML view breaks rules the data is checked against: the person
    confirms it first (the message asks them)."""


@dataclass
class Highlight:
    """Something an agent (or person) points at: a cell, a row, or a column."""

    id: str
    sheet: str
    kind: str  # "cell" | "row" | "column"
    row: int | None  # Row id (position in the sheet's data) for cell/row highlights
    column: str | None
    color: str = "yellow"
    note: str = ""
    author: str = "human"


@dataclass
class Selection:
    """The person's current selection: view rows [start, end) of some columns."""

    sheet: str
    start: int
    end: int
    columns: list[str]
    row_ids: list[int] = field(default_factory=list)


class Session:
    """See the module docstring."""

    def __init__(
        self,
        workspace: Workspace | None = None,
        *,
        policy: Policy | None = None,
        ui: Any = None,
        name: str = "sweet",
    ) -> None:
        self.workspace = workspace or Workspace()
        self.policy = policy or Policy()
        if self.policy.path is not None:  # (A project with a policy keeps its audit log)
            self.workspace.audit.keep(self.policy.path.parent / AUDIT_FILE)
        self.ui = ui
        self.name = name
        self.highlights: dict[str, Highlight] = {}
        self.selection: Selection | None = None
        self.agents: dict[str, dict[str, Any]] = {}
        self.narration: str = ""
        self.control = "shared"  # "human" once the person takes over a demo
        self.demo: dict[str, Any] | None = None  # {"mode": "step"|"continuous", "speed": float}
        self._listeners: list[EventListener] = []
        self._views: dict[str, TableView] = {}
        self._pii: dict[str, dict[str, str]] = {}
        self._advance = asyncio.Event()
        # Live data: alert monitors per sheet, recent alerts, and agents waiting in `watch`
        self.monitors: dict[str, AlertMonitor] = {}
        self.recent_alerts: list[Alert] = []
        self._alert_count = 0  # Alerts ever raised (recent_alerts keeps the last 200)
        self._alert_seen: dict[str, int] = {}  # author -> alerts already returned by watch
        self._watchers: list[asyncio.Queue] = []
        self._pumps: dict[str, asyncio.Task] = {}
        # Agents waiting in `wait` (woken from any thread), and the decisions it has returned
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._reported: set[str] = set()
        # People at other viewers (`sweet attach`), by name, and which viewer has control
        # (None: the host's, the viewer the session started in), with those asking for it.
        # An unattended host (`sweet web` on files) has no one at it: control goes to guests.
        self.viewers: dict[str, dict[str, Any]] = {}
        self.host_name = _viewer_name(os.environ.get("USER") or "") or "host"
        self.controller: str | None = None
        self.requests: list[str] = []
        self.unattended = False
        self.workspace.subscribe(self._on_workspace_event)

    # -- events -------------------------------------------------------------------

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def emit(self, event: str, **data: Any) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, data)
            except Exception:
                pass

    def _on_workspace_event(self, event: str, details: dict[str, Any]) -> None:
        sheet = details.get("sheet")
        if event in ("step", "amend", "transform", "undo", "redo") and sheet:
            self._retaint(sheet)
            # (The attached viewer's too: another viewer's change reaches it only later)
            for views in (self._views, getattr(self.ui, "views", None) or {}):
                view = views.get(sheet)
                if view is not None:
                    view.invalidate()
            self._forget_rows(sheet)
        if event == "load" and sheet and "query" in (details.get("metadata") or {}):
            self._taint_query(sheet, details["metadata"])
        if event in ("accept", "reject", "drop", "step", "table"):
            for loop, wake in list(self._waiters):
                try:
                    loop.call_soon_threadsafe(wake.set)
                except RuntimeError:  # (Its loop has closed)
                    pass
        self.emit(event, **details)

    def _forget_rows(self, sheet: str) -> None:
        """Drop the highlights on `sheet`'s rows, which point at positions a change may move."""
        stale = [h.id for h in self.highlights.values() if h.sheet == sheet and h.row is not None]
        for key in stale:
            del self.highlights[key]
        if stale:
            self.emit("highlight", cleared=stale)

    # -- helpers ------------------------------------------------------------------

    def _sheet_name(self, sheet: str | None, author: str = "human") -> str:
        name = sheet or self.workspace.current_sheet_name
        if name is None or name not in self.workspace._workbook.sheets:
            raise SessionError("No such sheet. Open data first (sheets lists what's open).")
        if not self.policy.may_see(author, name):
            said = f"The sheet '{name}'" if sheet else f"The current sheet, '{name}',"
            raise PolicyError(
                f"{said} isn't granted to {author}: sheets lists the ones you may see"
            )
        if self.workspace.refresh_live(name):
            # (Counted at once, and a viewer's own view keeps its stats, a little stale, as
            # the viewer's refresh of its live sheets does: else its header would say
            # "counting… rows", and its sparklines "…", till the viewer's next refresh)
            shown = name in (getattr(self.ui, "views", None) or {})
            self.view_for(name).refresh(stats=not shown)
        return name

    def view_for(self, sheet: str) -> TableView:
        """The TableView for a sheet (shared with the attached UI, if any)."""
        if self.ui is not None and hasattr(self.ui, "views") and sheet in self.ui.views:
            return self.ui.views[sheet]
        if sheet not in self._views:
            self._views[sheet] = TableView(self.workspace, sheet)
        return self._views[sheet]

    def pii(self, sheet: str) -> dict[str, str]:
        """Columns of `sheet` that look like personal data (cached)."""
        if sheet not in self._pii:
            base = self.workspace._workbook.sheets[sheet]
            frame = base.base if base.base is not None else base.lf
            try:
                self._pii[sheet] = detect_pii(frame)
            except Exception:
                self._pii[sheet] = {}
        return self._pii[sheet]

    def masked_columns(self, sheet: str, author: str | None = None) -> dict[str, str]:
        """{column: method} for `sheet`'s columns masked from agents, with those `author`'s
        grants don't let it read (`EVERY_AGENT`: those masked from every agent)."""
        columns = self.view_for(sheet).columns
        return self.policy.masked_columns(columns, self.pii(sheet), author)

    def frame_for(self, sheet: str, author: str) -> pl.LazyFrame:
        """A sheet's data as `author` may see it (masked for agents)."""
        lf = self.workspace._workbook.sheets[sheet].lf
        if is_agent(author):
            lf = self.policy.mask_frame(lf, self.pii(sheet), author)
        return lf

    def _mask_rows(
        self, frame: pl.DataFrame, sheet: str, author: str, policy: Policy | None = None
    ) -> pl.DataFrame:
        if not is_agent(author):
            return frame
        policy = policy or self.policy
        masked = policy.masked_columns(
            [c for c in frame.columns if not c.startswith("__sweet_")], self.pii(sheet), author
        )
        exprs = []
        for column, method in masked.items():
            exprs.append(policy._mask_expr(column, method))
            if old_column(column) in frame.columns:
                exprs.append(policy._mask_expr(old_column(column), method))
        return frame.with_columns(exprs) if exprs else frame

    def _retaint(self, sheet_name: str) -> None:
        """Extend masks to columns derived (by any step) from masked columns, and to
        columns steps brought in that look like personal data, while PII masking is on."""
        if not self.policy.active:
            return
        sheet = self.workspace._workbook.sheets.get(sheet_name)
        if sheet is None:
            return
        pii = self.pii(sheet_name)
        base = sheet.base if sheet.base is not None else None
        columns = (
            (base.collect_schema() if isinstance(base, pl.LazyFrame) else base.schema).names()
            if base is not None
            else None
        )
        base_columns = columns
        for record in sheet.transform_steps:
            after = list(record.output_schema)
            step_dict = (record.metadata or {}).get("step")
            if columns is not None and step_dict:
                added = self.policy.propagate(Step.from_dict(step_dict), columns, after, pii)
                if added:
                    self.emit(
                        "policy", policy=self.policy.to_dict(), reason="derived", columns=added
                    )
            columns = after
        if base_columns is not None and sheet.transform_steps:
            added = self._mask_new_pii(self.policy, sheet.lf, base_columns)
            if added:
                self.emit("policy", policy=self.policy.to_dict(), reason="pii", columns=added)

    def _taint_query(self, sheet_name: str, metadata: dict[str, Any]) -> None:
        """Mask all of a query's sheet's columns if the query mentions a masked column of a
        sheet it read, as for a `sql` step (anything it makes could carry masked values)."""
        sheets = self.workspace._workbook.sheets
        if not self.policy.active or sheet_name not in sheets:
            return
        before: list[str] = []
        pii: dict[str, str] = {}
        for name in metadata.get("sheets") or []:
            if name in sheets and sheets[name].frame is not None:
                names = frame_schema(sheets[name].frame).names()
                before += [c for c in names if c not in before and not is_internal(c)]
                pii.update(self.pii(name))
        after = frame_schema(sheets[sheet_name].frame).names()
        step = Step("sql", {"query": metadata.get("query") or ""})
        added = self.policy.propagate(step, before, after, pii)
        if added:
            self.emit("policy", policy=self.policy.to_dict(), reason="derived", columns=added)

    def _mask_new_pii(self, policy: Policy, frame: Any, before: list[str]) -> list[str]:
        """While PII masking is on, mask the columns of `frame` that aren't in `before` (a
        join or a concat brought them in, say) and look like personal data. Returns them."""
        if not policy.mask_pii:
            return []
        new = [
            c
            for c in frame.lazy().collect_schema().names()
            if c not in before and c not in policy.masks and not c.startswith("__sweet_")
        ]
        if not new:
            return []
        try:
            found = detect_pii(frame.lazy().select(new))
        except Exception:
            return []
        for column, kind in found.items():
            policy.masks[column] = ColumnMask(column, "redact", "policy", f"detected PII ({kind})")
        return list(found)

    def _allow(self, author: str, operation: str) -> None:
        """Check `author`'s grants let it do `operation` (see `Grant`)."""
        if is_agent(author) and not self.policy.may(author, operation):
            raise PolicyError(
                f"'{operation}' isn't granted to {author}: the person grants it in the "
                "session's policy (.sweet/policy.yaml)"
            )

    def _allow_step(self, author: str, step: Any) -> None:
        """Check `author`'s grants let it add a step of `step`'s kind."""
        if is_agent(author) and not self.policy.may_step(author, step.kind):
            raise PolicyError(f"'{step.kind}' steps aren't granted to {author}")

    def _visible(self, author: str) -> list[str]:
        """The sheets `author` may see."""
        return [s for s in self.workspace.sheet_names if self.policy.may_see(author, s)]

    def _own(self, author: str, sheets: list[str]) -> None:
        """`sheets` are ones `author` opened or made: it may see them, whatever its grants."""
        if is_agent(author) and sheets:
            self.policy.own.setdefault(author, set()).update(sheets)

    def _require(self, author: str, need: str) -> None:
        """Check `author` may change data ("propose" or "auto" level)."""
        if not is_agent(author):
            return
        self._allow(author, "change")
        mode = self.policy.mode
        if mode == "read-only":
            raise PolicyError(
                "The session is read-only for agents; ask the person to change the mode"
            )
        if need == "auto" and mode != "auto":
            raise PolicyError(
                "This needs 'auto' mode; in 'propose' mode, use propose_step and let the person decide"
            )

    # -- presence --------------------------------------------------------------------

    def connect(self, author: str, info: dict[str, Any] | None = None) -> dict[str, Any]:
        self.agents[author] = {"connected": True, **(info or {})}
        self._alert_seen.setdefault(author, self._alert_count)
        self.workspace.audit.append("connect", author=author, payload=info or {})
        self.emit("agent", author=author, connected=True)
        return self.status(author)

    def disconnect(self, author: str) -> None:
        if self.agents.pop(author, None) is not None:
            self.workspace.audit.append("disconnect", author=author)
            self.emit("agent", author=author, connected=False)

    def refused(self, author: str, call: str, reason: str, sheet: Any = None) -> None:
        """Record that an agent's `call` was refused (by its grant, a guard, a mask, or the
        mode), and why, in the audit log: on `sheet`, or the current one, for a call on one."""
        if not is_agent(author):
            return
        method = getattr(self, call, None)
        if sheet is None and callable(method) and "sheet" in inspect.signature(method).parameters:
            sheet = self.workspace.current_sheet_name
        self.workspace.audit.append(
            "refused",
            sheet=sheet if isinstance(sheet, str) else "",
            author=author,
            payload={"call": call, "reason": reason},
        )

    def status(self, author: str = "human") -> dict[str, Any]:
        sheets = self._visible(author)
        current = self.workspace.current_sheet_name
        out = {
            "session": self.name,
            "mode": self.policy.mode,
            "control": self.control,
            "demo": self.demo,
            "agents": list(self.agents),
            "sheets": sheets,
            "current_sheet": current if current in sheets else None,
            "masking": self._policy_for(author),
            "ui": self.ui is not None,
            "live": {
                name: table.status()
                for name, table in self.workspace._live.items()
                if name in sheets
            },
        }
        grant = self.policy.grant_summary(author)
        if grant is not None:
            out["grant"] = grant
        if self.viewers:
            out["viewers"] = [*([] if self.unattended else [self.host_name]), *self.viewers]
            out["in_control"] = self.holder
        return out

    # -- viewers ----------------------------------------------------------------------

    def attach(self, name: str, info: dict[str, Any] | None = None) -> str:
        """A person joins at another viewer (`sweet attach`). Returns the name they're
        known by: `name`, made unique. One viewer has control at a time (see
        `ask_control`); the others look around on their own."""
        base = _viewer_name(name) or "guest"
        name, n = base, 2
        while name in self.viewers or name == self.host_name:
            name, n = f"{base}-{n}", n + 1
        self.viewers[name] = dict(info or {})
        self.workspace.audit.append("attach", author=f"human:{name}", payload=info or {})
        if self.unattended and self.controller is None:
            self._hand(name, "system")
        self._viewers_changed()
        return name

    def detach(self, name: str) -> None:
        """The person at viewer `name` left. If they had control, it goes back to the host
        (or, for an unattended host, to the next viewer asking for it, or else the first)."""
        if self.viewers.pop(name, None) is None:
            return
        if name in self.requests:
            self.requests.remove(name)
        self.workspace.audit.append("detach", author=f"human:{name}")
        if self.controller == name:
            after = (self.requests or list(self.viewers)) if self.unattended else []
            self._hand(after[0] if after else None, "system")
        self._viewers_changed()

    @property
    def holder(self) -> str | None:
        """The name of the person whose viewer has control (None: no one's, at an
        unattended host)."""
        if self.controller is None:
            return None if self.unattended else self.host_name
        return self.controller

    def in_control(self, seat: str | None) -> bool:
        """Whether the viewer at `seat` (None: the host's) has control."""
        return seat == self.controller

    def ask_control(self, seat: str | None) -> str:
        """The viewer at `seat` (None: the host's) asks for control. The host takes it back
        at once, as does a guest of an unattended host when no one has it; another waits
        for the person in control to hand it over (`give_control`). Returns "has" (it had
        it), "taken", or "asked"."""
        if self.in_control(seat):
            return "has"
        if seat is None or (self.unattended and self.controller is None):
            self.give_control(seat)
            return "taken"
        if seat not in self.viewers:
            raise SessionError(f"No viewer '{seat}'")
        if seat not in self.requests:
            self.requests.append(seat)
            self._viewers_changed()
        return "asked"

    def give_control(self, to: str | None) -> None:
        """Give control to the viewer `to` (None: the host's). The person giving it is the
        one asking (their viewer's seat says who, as for the audit log)."""
        if to is not None and to not in self.viewers:
            raise SessionError(f"No viewer '{to}'")
        if to != self.controller:
            self._hand(to, "human")
            self._viewers_changed()

    def _hand(self, to: str | None, author: str) -> None:
        self.controller = to
        if to in self.requests:
            self.requests.remove(to)
        holder = self.holder
        self.workspace.audit.append("control", author=author, payload={"to": holder})

    def _viewers_changed(self) -> None:
        self.emit(
            "viewers",
            viewers=list(self.viewers),
            in_control=self.holder,
            requests=list(self.requests),
        )

    # -- reading ------------------------------------------------------------------

    def open(
        self,
        target: str,
        *,
        name: str | None = None,
        follow: bool = False,
        table: str | None = None,
        union_by_name: bool = False,
        author: str = "human",
    ) -> dict[str, Any]:
        """Open data as a new sheet (allowed in every mode: it doesn't change existing data).

        With `follow` (or a ws:// URL), the sheet is live: new rows keep arriving. A
        database opens one sheet per table and view (or just `table`); the result
        describes the first, and lists them all under "opened". A glob's or a folder's
        files whose columns differ are read by the columns' names with `union_by_name`.
        Its "note" says which sheet is now current, the one calls without a sheet use.
        """
        from .sources import ColumnsDiffer
        from .stream import is_stream_target

        self._allow(author, "open")
        live = follow or is_stream_target(target)
        before = set(self.workspace.sheet_names)
        skipped: dict[str, str] = {}
        try:
            if self.ui is not None and hasattr(self.ui, "open_target"):
                # (Columns that differ are said to the agent, rather than asked of the person;
                # without union_by_name, the viewer's own, as it was started, is used)
                opened = self.ui.open_target(
                    target,
                    follow=live,
                    table=table,
                    name=name,
                    union_by_name=union_by_name or None,
                    ask=False,
                )
                if not opened:
                    raise SessionError(f"Couldn't open {target}")
            elif live:
                self.start_stream(target, name=name)
            else:
                self.workspace.read_sheets(
                    target,
                    name=name,
                    table=table,
                    on_skip=lambda t, e: skipped.update({t: str(e)}),
                    union_by_name=union_by_name,
                )
        except ColumnsDiffer as e:
            hint = (
                "union_by_name=true reads them by the columns' names, with nulls where a file "
                "hasn't one"
            )
            raise SessionError(e.saying(hint)) from e
        except (FileNotFoundError, ValueError) as e:
            raise SessionError(str(e)) from e
        sheet = self.workspace.current_sheet_name
        opened = [s for s in self.workspace.sheet_names if s not in before]
        self._own(author, opened)
        self.workspace.audit.append("open", sheet=sheet, author=author, payload={"target": target})
        self.emit("open", sheet=sheet, author=author)
        result = self.describe_sheet(sheet, author=author)
        if len(opened) > 1:
            result["opened"] = opened
        if skipped:
            result["skipped"] = skipped
        first = f", the first of the {len(opened)} sheets opened," if len(opened) > 1 else ""
        note = f"'{sheet}'{first} is now the current sheet: calls without sheet use it."
        if self.ui is not None:
            note += " It's the tab the person is on, so it changes if they switch tabs."
        result["note"] = note
        return result

    def create_sheet(
        self,
        *,
        rows: list[Any] | None = None,
        csv: str | None = None,
        columns: Any = None,
        header: bool = True,
        name: str | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """Make a new sheet from `rows`, a `csv` snippet, or just `columns` (names and
        types), and make it current (see `sweet.core.create.make_frame`). Allowed in
        every mode, as `open` is: it doesn't change existing data.

        The result describes the sheet and shows it whole, as "markdown" (up to 500 rows).
        Its pipeline keeps the data, so it replays and exports with it.
        """
        from .create import make_frame

        self._allow(author, "open")
        try:
            frame = make_frame(rows=rows, csv=csv, columns=columns, header=header)
        except ValueError as e:
            raise SessionError(str(e)) from e
        wanted = (name or "").strip() or "untitled"
        sheet = self.workspace.make_sheet(frame, wanted)
        self._own(author, [sheet])
        if self.ui is not None and hasattr(self.ui, "show_made_sheet"):
            self.ui.show_made_sheet(sheet, author=author)
        self.workspace.audit.append(
            "create",
            sheet=sheet,
            author=author,
            payload={"rows": frame.height, "columns": frame.columns},
        )
        self.emit("create", sheet=sheet, author=author)
        result = self.describe_sheet(sheet, author=author)
        table = self.view(sheet, limit=500, max_chars=12_000, author=author)
        result["markdown"] = table["markdown"]
        taken = f"(There's already a sheet '{wanted}'.) " if sheet != wanted else ""
        note = f"{taken}'{sheet}' is now the current sheet: calls without sheet use it."
        if self.ui is not None:
            note += " It's the tab the person is on, so it changes if they switch tabs."
        result["note"] = note
        return result

    # -- live data -------------------------------------------------------------------

    def start_stream(
        self, target: str, *, name: str | None = None, stdin: Any = None, **options: Any
    ) -> str:
        """Open a live sheet and start ingesting it on the running event loop. Returns its name."""
        try:
            table, source = self.workspace.read_stream(target, name=name, stdin=stdin, **options)
        except (FileNotFoundError, ValueError) as e:
            raise SessionError(str(e)) from e
        sheet = table.name
        self.monitors[sheet] = AlertMonitor(sheet, self._on_alert)
        table.subscribe(lambda batch, sheet=sheet: self._on_rows(sheet, batch))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as e:
            raise SessionError("Live sheets need a running event loop") from e
        self._pumps[sheet] = loop.create_task(pump(source, table))
        return sheet

    def stop_stream(self, sheet: str) -> None:
        task = self._pumps.pop(sheet, None)
        if task is not None:
            task.cancel()

    def _on_rows(self, sheet: str, batch: pl.DataFrame) -> None:
        monitor = self.monitors.get(sheet)
        if monitor is not None and monitor.rules:
            table = self.workspace.live_table(sheet)
            monitor.check(self._live_output(sheet, batch), table.snapshot() if table else None)
        self.emit("rows", sheet=sheet, count=batch.height)

    def _live_output(self, sheet: str, batch: pl.DataFrame) -> pl.DataFrame:
        """New rows after the sheet's steps, when those steps work row by row."""
        steps = [s for s in self.workspace.steps(sheet) if s.enabled]
        if not steps or any(s.stateful for s in steps):
            return batch
        try:
            frame = batch
            for step in steps:
                frame = step.apply(frame)
            return frame
        except StepError:
            return batch

    def _on_alert(self, alert: Alert) -> None:
        self.recent_alerts.append(alert)
        self.recent_alerts = self.recent_alerts[-200:]
        self._alert_count += 1
        self.workspace.audit.append(
            "alert",
            sheet=alert.sheet,
            author="system",
            payload={"rule": alert.rule, "message": alert.message},
        )
        self.emit("alert", alert=alert.to_dict())
        for queue in list(self._watchers):
            queue.put_nowait(alert)

    def _alert_for(self, alert: Alert, author: str) -> dict[str, Any]:
        data = alert.to_dict()
        data.pop("seqs", None)
        if data["samples"] and is_agent(author):
            masked = self._mask_rows(pl.DataFrame(data["samples"]), alert.sheet, author)
            data["samples"] = masked.to_dicts()
        if is_agent(author) and alert.sheet in self.workspace._workbook.sheets:
            # (A rule that failed says why, maybe with values from the rows it read)
            monitor = self.monitors.get(alert.sheet)
            rule = monitor.rules.get(alert.rule) if monitor else None
            reads = [alert.rule, getattr(rule, "sql", "")]
            data["message"] = self._scrub(
                data["message"], alert.sheet, reads, always=True, author=author
            )
        return data

    def add_alert(
        self, rule: dict[str, Any], *, sheet: str | None = None, author: str = "human"
    ) -> dict[str, Any]:
        """Add a live check: ``{"sql": "temp < 60"}`` or ``{"column": "temp", "stat": "null_rate", "threshold": 0.1}``."""
        name = self._sheet_name(sheet, author)
        self._allow(author, "alert")
        monitor = self.monitors.setdefault(name, AlertMonitor(name, self._on_alert))
        try:
            parsed = rule_from_dict(rule)
        except (TypeError, ValueError) as e:
            raise SessionError(str(e)) from e
        monitor.add(parsed)
        self.workspace.audit.append("alert_rule", sheet=name, author=author, payload=rule)
        self.emit("alert_rule", sheet=name, rule=parsed.name, author=author)
        return {"sheet": name, "rules": monitor.describe()}

    def alerts(
        self, *, sheet: str | None = None, limit: int = 20, author: str = "human"
    ) -> dict[str, Any]:
        """Rules and recent alerts (for one sheet, or all)."""
        seen = self.policy.may_see
        recent = [
            a for a in self.recent_alerts if sheet in (None, a.sheet) and seen(author, a.sheet)
        ][-limit:]
        rules = {
            name: m.describe()
            for name, m in self.monitors.items()
            if sheet in (None, name) and seen(author, name)
        }
        return {"rules": rules, "recent": [self._alert_for(a, author) for a in recent]}

    async def watch(
        self, *, sheet: str | None = None, timeout: float = 30.0, author: str = "human"
    ) -> dict[str, Any]:
        """Return alerts this author hasn't seen yet, or wait (up to `timeout` seconds)
        for the next one; otherwise return a status update."""
        # Agents' cursors start when they connect; anyone else starts from now
        unseen = self._alert_count - self._alert_seen.setdefault(author, self._alert_count)
        backlog = self.recent_alerts[-unseen:] if unseen > 0 else []
        backlog = [
            a for a in backlog if sheet in (None, a.sheet) and self.policy.may_see(author, a.sheet)
        ]
        self._alert_seen[author] = self._alert_count
        if backlog:
            return {
                "alert": self._alert_for(backlog[0], author),
                "more": [self._alert_for(a, author) for a in backlog[1:]],
            }
        queue: asyncio.Queue = asyncio.Queue()
        self._watchers.append(queue)
        try:
            deadline = asyncio.get_running_loop().time() + max(0.1, min(float(timeout), 300.0))
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    alert = await asyncio.wait_for(queue.get(), remaining)
                except asyncio.TimeoutError:
                    break
                if sheet in (None, alert.sheet) and self.policy.may_see(author, alert.sheet):
                    self._alert_seen[author] = self._alert_count
                    return {"alert": self._alert_for(alert, author)}
        finally:
            self._watchers.remove(queue)
        live = {
            n: t.status()
            for n, t in self.workspace._live.items()
            if sheet in (None, n) and self.policy.may_see(author, n)
        }
        return {"alert": None, "note": f"No alerts in {timeout:g}s", "live": live}

    async def wait(
        self, *, proposal: str | None = None, timeout: float = 60.0, author: str = "human"
    ) -> dict[str, Any]:
        """Wait (up to `timeout` seconds) until the person has decided on all of this
        author's pending proposals, or on `proposal`. Returns the decisions `wait` hasn't
        returned yet (or `proposal`'s), and what's still pending."""
        ws = self.workspace
        if proposal and proposal not in ws._proposals and proposal not in ws._decided:
            raise SessionError(f"No proposal with id '{proposal}'")

        def mine(p: Any) -> bool:
            return p.id == proposal if proposal else p.author == author

        def waiting() -> list[Any]:
            return [p for p in ws.proposals if mine(p)]

        note = None
        if waiting() and self.ui is None:
            note = (
                "Nobody can accept or reject proposals here: this session has no viewer. "
                "Call launch_session (or attach, once the person has opened Sweet) and "
                "propose them there."
            )
        elif waiting():
            timeout = max(0.1, min(float(timeout), 300.0))
            loop = asyncio.get_running_loop()
            waiter = (loop, asyncio.Event())
            self._waiters.append(waiter)
            try:
                deadline = loop.time() + timeout
                while waiting():
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    waiter[1].clear()
                    try:
                        await asyncio.wait_for(waiter[1].wait(), remaining)
                    except asyncio.TimeoutError:
                        break
            finally:
                self._waiters.remove(waiter)
            if waiting():
                note = f"Still waiting after {timeout:g}s; call wait again to keep waiting"
        decided = [p for p in ws.decided if mine(p) and (proposal or p.id not in self._reported)]
        self._reported = {p.id for p in ws.decided} & (self._reported | {p.id for p in decided})
        if not decided and not waiting() and note is None:
            note = "Nothing is waiting: you have no pending proposals"
        out: dict[str, Any] = {
            "decided": [
                {"id": p.id, "label": p.step.label, "sheet": p.sheet, "status": p.status}
                | ({"reason": p.reason} if p.reason else {})
                for p in decided
            ],
            "pending": [
                {"id": p.id, "label": p.step.label, "sheet": p.sheet}
                for p in ws.proposals
                if p.author == author
            ],
        }
        if note:
            out["note"] = note
        return out

    def describe_sheet(self, sheet: str, *, author: str = "human") -> dict[str, Any]:
        view = self.view_for(sheet)
        source = self.workspace._sources.get(sheet, {})
        masked = self.masked_columns(sheet, author) if is_agent(author) else {}
        return {
            "sheet": sheet,
            "rows": view.row_count(),
            "columns": {c: str(t) for c, t in view.schema.items() if not c.startswith("__sweet_")},
            "masked": masked,
            "pii": self.pii(sheet),
            "lazy": view.is_lazy,
            "steps": len(self.workspace.steps(sheet)),
            "table_steps": len(self.workspace.table_steps(sheet)),
            "source": source.get("path") or source.get("uri"),
        }

    def sheets(self, *, author: str = "human") -> list[dict[str, Any]]:
        return [self.describe_sheet(s, author=author) for s in self._visible(author)]

    def view(
        self,
        sheet: str | None = None,
        *,
        offset: int = 0,
        limit: int = 20,
        columns: list[str] | None = None,
        where: str | None = None,
        sort: list[str] | None = None,
        max_chars: int = 6000,
        author: str = "human",
    ) -> dict[str, Any]:
        """A window of rows, as data and as a token-budgeted Markdown table.

        Args:
            where: Optional SQL filter for this view only (not a step).
            sort: Optional column names to sort this view by ("-col" for descending).
            max_chars: Truncate the Markdown (by rows) to about this many characters.
        """
        name = self._sheet_name(sheet, author)
        lf = self.frame_for(name, author).with_row_index(ROW_ID)
        if where:
            lf = filter_sql(lf, where)
        if sort:
            lf = lf.sort(
                [s.lstrip("-") for s in sort],
                descending=[s.startswith("-") for s in sort],
                nulls_last=True,
            )
        if columns:
            missing = [c for c in columns if c not in lf.collect_schema()]
            if missing:
                said = "Unknown column" if len(missing) == 1 else "Unknown columns"
                raise SessionError(f"{said}: {', '.join(missing)}")
            lf = lf.select([ROW_ID, *columns])
        limit = max(0, min(limit, 500))
        try:
            window = lf.slice(offset, limit).collect()
            total = (
                lf.select(pl.len()).collect(engine="streaming").item()
                if where
                else self.view_for(name).row_count()
            )
        except Exception as e:
            raise SessionError(f"Couldn't read rows: {e}") from e
        markdown, shown = _markdown(window, max_chars)
        return {
            "sheet": name,
            "offset": offset,
            "total_rows": total,
            "returned": shown,
            "columns": [c for c in window.columns if c != ROW_ID],
            "masked": self.masked_columns(name, author) if is_agent(author) else {},
            "markdown": markdown,
            "rows": window.head(shown).to_dicts(),
        }

    def profile(
        self, sheet: str | None = None, *, columns: list[str] | None = None, author: str = "human"
    ) -> dict[str, Any]:
        """Column statistics. Masked columns report counts only, never values."""
        name = self._sheet_name(sheet, author)
        stats = self.view_for(name).stats(columns)
        masked = self.masked_columns(name, author) if is_agent(author) else {}
        out = {}
        for column, st in stats.items():
            entry = st.to_dict()
            if column in masked:
                entry = {
                    k: entry[k]
                    for k in (
                        "name",
                        "dtype",
                        "kind",
                        "count",
                        "null_count",
                        "null_fraction",
                        "n_unique",
                        "distinct_exact",
                    )
                }
                entry["masked"] = masked[column]
            out[column] = entry
        return {"sheet": name, "columns": out}

    def query(self, sql: str, *, limit: int = 50, author: str = "human") -> dict[str, Any]:
        """Run read-only SQL (Polars SQL) over the open sheets, each named by its sheet name.

        Agents query masked copies of the data, so results can't reveal masked values, and
        only the sheets they may see.
        """
        self._allow(author, "query")
        context = pl.SQLContext(
            {name: self.frame_for(name, author) for name in self._visible(author)}
        )
        try:
            result = (
                context.execute(sql, eager=False)
                .head(max(1, min(limit, 1000)))
                .collect()
            )
        except Exception as e:
            raise SessionError(f"Query failed: {e}") from e
        markdown, shown = _markdown(result, 6000)
        return {
            "columns": result.columns,
            "returned": shown,
            "markdown": markdown,
            "rows": result.head(shown).to_dicts(),
        }

    def steps(self, sheet: str | None = None, *, author: str = "human") -> dict[str, Any]:
        name = self._sheet_name(sheet, author)
        return {
            "sheet": name,
            "steps": [
                {**s.to_dict(), "label": s.label, "author": s.author, "enabled": s.enabled}
                for s in self.workspace.steps(name)
            ],
            "table": [
                {**s.to_dict(), "label": s.label, "author": s.author, "enabled": s.enabled}
                for s in self.workspace.table_steps(name)
            ],
            "proposals": [
                {
                    "id": p.id,
                    "step": p.step.to_dict(),
                    "label": p.step.label,
                    "author": p.author,
                    "stage": "table" if isinstance(p.step, TableStep) else "data",
                }
                for p in self.workspace.proposals
                if p.sheet == name
            ],
        }

    def diff(
        self,
        before: str,
        after: str,
        *,
        key: list[str] | None = None,
        sample: int = 5,
        author: str = "human",
    ) -> dict[str, Any]:
        """Diff two sheets (masked samples for agents), matching rows by `key`, or whole."""
        b, a = self._sheet_name(before, author), self._sheet_name(after, author)
        result = diff_frames(
            self.frame_for(b, author), self.frame_for(a, author), key=key, whole_rows=not key
        )
        return result.to_dict(sample=sample)

    def preview(
        self,
        step: Step | dict[str, Any] | str,
        *,
        sheet: str | None = None,
        stacked: bool | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """What a step (a `Step`, its dict form, or its line) would change (masked samples
        for agents), without applying it.

        Args:
            stacked: Preview it on top of the sheet's pending proposals (default: when it
                would be a proposal itself, from an agent in 'propose' mode).
        """
        name = self._sheet_name(sheet, author)
        line = isinstance(step, str)
        step = self._read_step(step, name, author)
        return self._preview(step, name, stacked, author, line)[1]

    def _read_step(
        self, step: Step | TableStep | dict[str, Any] | str, sheet: str, author: str
    ) -> Step | TableStep:
        """A step (or table step) given as a `Step`, its dict form, or its line. A line is
        read with the columns the step would see: the pending proposals' too, if it would
        be one."""
        if isinstance(step, (Step, TableStep)):
            return step
        if not isinstance(step, str):
            return any_step(step)
        lines = split_steps(step)
        if len(lines) > 1:
            raise SessionError("One step at a time: send the others after this one")
        if is_agent(author) and self.policy.mode == "propose":
            frame = self.workspace.stacked_frame(sheet)
        else:
            frame = self.workspace._workbook.sheets[sheet].frame
        return parse_step(lines[0] if lines else "", frame_schema(frame))

    def _preview(
        self, step: Step | TableStep, name: str, stacked: bool | None, author: str, line: bool
    ) -> tuple[TableDiff | None, dict[str, Any]]:
        """What `step` would change: the diff, and its summary as `author` may see it. (A
        table step changes the table, not the data: there's no diff, and the summary has the
        table, drawn in text.)"""
        if stacked is None:
            stacked = is_agent(author) and self.policy.mode == "propose"
        if isinstance(step, TableStep):
            return None, self._table_preview(step, name, stacked, author, line)
        policy = None
        if is_agent(author) and self.policy.active:
            # Mask columns the step would derive from masked ones, before it's applied
            # (and the ones the pending proposals under it would)
            import copy

            policy = copy.deepcopy(self.policy)
            before = self.view_for(name).columns
            for earlier in self.workspace.pending(name) if stacked else []:
                frame = self.workspace.stacked_frame(name, until=earlier.id)
                frame = earlier.step.apply(frame.lazy())
                later = frame.collect_schema().names()
                policy.propagate(earlier.step, before, later, self.pii(name))
                self._mask_new_pii(policy, frame, before)
                before = later
            self._check_unmasking(step, policy, name, author)
        try:
            result = self.workspace.preview_step(step, sheet_name=name, stacked=stacked)
            if policy is not None:
                after = (
                    result.after.collect_schema().names() if result.after is not None else before
                )
                policy.propagate(step, before, after, self.pii(name))
                if result.after is not None:
                    self._mask_new_pii(policy, result.after, before)
            summary = self._diff_summary(result, name, author, policy=policy)
        except (StepError, ValueError, pl.exceptions.PolarsError) as e:
            frame = self.workspace.stacked_frame(name) if stacked else None
            if not isinstance(e, (StepError, ValueError)):
                # (A lazy step can fail as its rows are read, here for the samples)
                ran_on = self.workspace._workbook.sheets[name].frame if frame is None else frame
                e = step.failure(ran_on, e)
            if policy is not None:
                e = self._masked_error(e, name, step, author, policy=policy, frame=frame)
            raise _step_error(step, e, author, line=line) from e
        summary["effect"] = effect(step, result)
        return result, summary

    def _table_preview(
        self, step: TableStep, name: str, stacked: bool, author: str, line: bool
    ) -> dict[str, Any]:
        """The table with `step` added, on the sheet's first rows, drawn in text (with masked
        values masked, for agents)."""
        ws = self.workspace
        try:
            ws.table_preview(step, sheet_name=name, stacked=stacked)  # (Raises if it fails)
        except (StepError, ValueError) as e:
            if is_agent(author):
                e = self._masked_error(e, name, step, author)
            raise _step_error(step, e, author, line=line) from e
        frame = ws.stacked_frame(name) if stacked else ws._workbook.sheets[name].frame
        steps = [*(ws.stacked_table(name) if stacked else ws.table_steps(name)), step]
        out = self._table_text(frame, steps, name, author)[1]
        return {"effect": "changes how the table looks, not the data", **out}

    def _table_text(
        self, frame: Any, steps: list[TableStep], name: str, author: str, rows: int = 20
    ) -> tuple[Any, dict[str, Any]]:
        """The table `steps` make of `frame`'s first `rows` (a GT table), and what's said of
        it: the table drawn in text; for agents, with masked values masked (and the labels
        of the steps on masked columns, under `left_out`, when the table is drawn without
        them)."""
        head = frame.head(rows)
        head = head.collect() if isinstance(head, pl.LazyFrame) else head
        out: dict[str, Any] = {}
        masked = self.masked_columns(name, author) if is_agent(author) else {}
        tries = [steps]
        if masked:
            head = self._mask_rows(head, name, author)
            # (Steps on masked columns may not fit their masked values: then the table is
            # shown without them)
            tries.append(
                [
                    s
                    for s in steps
                    if s.kind != "gt" and not masked.keys() & set(s.type.columns(s.params))
                ]
            )
            out["masked"] = sorted(masked)
        error: Exception | None = None
        for attempt in tries:
            try:
                table = build_table(head, attempt)
                out["table"] = table_text(table)  # (Which is where a step that can't fails)
                break
            except (StepError, ValueError) as e:
                error = error or e
        else:
            raise SessionError(str(error))
        if attempt is not steps:
            out["left_out"] = [s.label for s in steps if s.enabled and s not in attempt]
        out["rows_shown"] = head.height
        return table, out

    def table(
        self, sheet: str | None = None, *, rows: int = 20, author: str = "human"
    ) -> dict[str, Any]:
        """The sheet's table (its first `rows`), drawn in text, as `author` may see it.

        Raises:
            SessionError: If the table can't be made (a table step doesn't fit the data).
        """
        name = self._sheet_name(sheet, author)
        steps = self.workspace.table_steps(name)
        frame = self.workspace._workbook.sheets[name].frame
        out = self._table_text(frame, steps, name, author, rows)[1]
        return {"sheet": name, **out, "steps": len(steps)}

    async def table_image(
        self, sheet: str | None = None, *, rows: int = 20, author: str = "human"
    ) -> dict[str, Any]:
        """The sheet's table (its first `rows`) as a PNG, as `author` may see it: `png`
        (base64) and its `size` (width and height, in pixels), with what `table` says but
        the drawing. It's drawn in Chrome, in a thread, so the viewer doesn't wait.

        Raises:
            SessionError: If the table can't be made, or drawn (there's no Chrome, say).
        """
        name = self._sheet_name(sheet, author)
        steps = self.workspace.table_steps(name)
        frame = self.workspace._workbook.sheets[name].frame
        table, out = self._table_text(frame, steps, name, author, rows)
        del out["table"]
        try:
            png = await asyncio.to_thread(render, table, "png")
        except StepError as e:
            raise SessionError(str(e)) from e
        return {
            "sheet": name,
            **out,
            "steps": len(steps),
            "png": base64.b64encode(png).decode("ascii"),
            "size": list(png_size(png)),
        }

    def _check_unmasking(self, step: Step, policy: Policy, sheet: str, author: str) -> None:
        """Refuse an agent's step that would show masked values outside their columns: a
        pivot on a masked column makes its values into column names."""
        on = step.params.get("on") if step.kind == "pivot" else None
        if isinstance(on, str) and policy.masked_columns([on], self.pii(sheet), author):
            raise PolicyError(
                f"'{on}' is masked, and a pivot on it would show its values as column names"
            )

    def _masked_error(
        self,
        error: Exception,
        sheet: str,
        step: Step,
        author: str,
        *,
        policy: Policy | None = None,
        frame: Any = None,
    ) -> Exception:
        """`step`'s failure as `author`, an agent, may read it (see `_scrub`). Free-form
        code might read any column, so its errors are always scrubbed."""
        code = step.kind in ("polars", "sql", "manual", "gt")
        message = self._scrub(
            str(error), sheet, _reads(step), policy=policy, frame=frame, always=code, author=author
        )
        return error if message == str(error) else StepError(message)

    def _scrub(
        self,
        message: str,
        sheet: str,
        reads: list[str],
        *,
        policy: Policy | None = None,
        frame: Any = None,
        always: bool = False,
        author: str | None = None,
    ) -> str:
        """`message`, an error, without values of `sheet`'s masked columns: errors quote
        the values that didn't fit ("'123-45-6789' in ssn doesn't fit Int64").

        When what failed reads a masked column (`reads` are its texts, a step's label and
        the text in its params) or might (`always`), what's quoted or listed in the message
        is hidden, unless it's in `reads` (as a column's name is); and so, anywhere, is a
        word that's one of the column's values. `frame` is the data it ran on (default: the
        sheet's). The columns are those masked from `author` (from every agent, without one).
        """
        policy = policy or self.policy
        if not policy.active:
            return message
        lf = self.workspace._workbook.sheets[sheet].lf
        if frame is not None:
            try:
                frame.lazy().collect_schema()
                lf = frame.lazy()
            except Exception:
                pass  # (The sheet's own data, then)
        masked = policy.masked_columns(lf.collect_schema().names(), self.pii(sheet), author)
        if not masked or not (always or references_any(" ".join(reads), masked)):
            return message
        # (A text quoted with quotes in it, as a step's label can be, is set aside first,
        # so its quotes don't pair with others)
        kept = sorted({t for t in reads if "'" in t or '"' in t}, key=len, reverse=True)
        for i, text in enumerate(kept):
            message = message.replace(text, f"\0{i}\0")

        def hide(match: re.Match[str]) -> str:
            text = match.group(0)
            if "\0" in text or _written(text[1:-1], reads):
                return text
            return text[0] + REDACTED + text[-1]

        message = _QUOTED.sub(hide, message)
        for i, text in enumerate(kept):
            message = message.replace(f"\0{i}\0", text)
        words = [w for w in set(_WORD.findall(message)) - {REDACTED} if not _written(w, reads)]
        values: set[str] = set()
        for column in masked if words else []:
            try:
                text = pl.col(column).cast(pl.String)
                found = lf.select(text.filter(text.is_in(words)).unique()).collect()
            except Exception:
                continue
            values.update(v for v in found.get_column(column).to_list() if v)
        for value in sorted(values, key=len, reverse=True):
            word = rf"(?<!{_WORD_CHAR}){re.escape(value)}(?!{_WORD_CHAR})"
            message = re.sub(word, REDACTED, message)
        return message

    def _diff_summary(
        self,
        result: TableDiff,
        sheet: str,
        author: str,
        sample: int = 5,
        policy: Policy | None = None,
    ) -> dict[str, Any]:
        out = result.to_dict()
        if result.frame is not None and sample:
            rows = result.frame.filter(pl.col("__sweet_status") != "=").head(sample).collect()
            rows = self._mask_rows(rows, sheet, author, policy)
            out["samples"] = [
                {k: v for k, v in r.items() if not k.startswith(CHANGED_PREFIX) and v is not None}
                | {"status": r["__sweet_status"]}
                for r in rows.to_dicts()
            ]
            for entry in out["samples"]:
                for k in [k for k in entry if k.startswith(OLD_PREFIX)]:
                    entry["was:" + k[len(OLD_PREFIX) :]] = entry.pop(k)
                entry.pop("__sweet_status", None)
        return out

    # -- changing data --------------------------------------------------------------

    def propose_step(
        self,
        step: Step | dict[str, Any] | str,
        *,
        sheet: str | None = None,
        note: str | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """Add a step (a `Step`, its dict form, or its line). Agents in 'propose' mode
        create a proposal; in 'auto' mode it applies.

        On a sheet with rules (see `Workspace.set_rules`), the result's `rules` say what the
        step does to them, and an agent's step that breaks an error rule, or makes it worse,
        doesn't apply in 'auto' mode: it waits for the person, as a proposal (`held`), or,
        with no viewer to accept it, isn't added.

        Args:
            note: A line for the person about the step, kept with it (see `Step.note`).
        """
        name = self._sheet_name(sheet, author)
        self._require(author, "propose")
        line = isinstance(step, str)
        step = self._read_step(step, name, author)
        self._allow_step(author, step)
        if note is not None:
            step.note = " ".join(str(note).split())
        diff, preview = self._preview(step, name, None, author, line)
        proposing = is_agent(author) and self.policy.mode == "propose"
        guard = [] if proposing else self._guard(step, name)
        held = is_agent(author) and any(c.blocks for c in guard)
        if held and self.ui is None:
            lines = "\n".join(self._guard_lines(guard, name, author))
            raise SessionError(
                f"Not applied: it breaks rules the data is checked against\n{lines}\nWith no "
                "viewer here to accept it anyway, change the step so they hold, or call "
                "launch_session to propose it to the person."
            )
        if proposing or held:
            under = len(self.workspace.pending(name))
            proposal = self.workspace.propose(step, author=author, sheet_name=name)
            self.emit("proposal", sheet=name, proposal=proposal.id, label=step.label, author=author)
            result = {
                "status": "proposed",
                "proposal": proposal.id,
                "label": step.label,
                "stacked_on": under,
                "preview": preview,
            }
            if proposal.guard:
                result["rules"] = self._guard_lines(proposal.guard, name, author)
            if held:
                result["held"] = (
                    "It breaks rules the data is checked against, so it waits for the person "
                    "to accept it."
                )
            elif self.ui is None:
                result["note"] = (
                    "Nobody can accept it here: this session has no viewer. Call "
                    "launch_session (or attach, once the person has opened Sweet) to propose "
                    "it where they can decide, or ask them to start `sweet mcp` with --mode auto."
                )
            return result
        self._apply(step, name, author, line=line)
        shows = is_agent(author) and self.demo is not None and hasattr(self.ui, "show_step")
        if shows and isinstance(step, Step):
            self.ui.show_step(name, step, diff)  # (A demonstration shows each change)
        result = {"status": "applied", "step": step.id, "label": step.label, "preview": preview}
        if guard:
            result["rules"] = self._guard_lines(guard, name, author)
        return result

    def _guard(self, step: Step | TableStep, name: str) -> list[RuleChange]:
        """What `step` would do to `name`'s rules, applied now (none, if it can't tell)."""
        if isinstance(step, TableStep) or not self.workspace.rules(name):
            return []
        try:
            return self.workspace.guard(step, sheet_name=name, stacked=False)
        except (StepError, ValueError, pl.exceptions.PolarsError):
            return []  # (Applying it fails, and says why)

    def _guard_lines(self, changes: list[RuleChange], name: str, author: str) -> list[str]:
        """Each of a step's `changes` to the rules in a line, as `author` may see it: a rule
        that fails for the whole table says why, which can quote its values."""
        lines = [c.text() for c in changes]
        if not is_agent(author):
            return lines
        return [
            self._scrub(
                text,
                name,
                [c.rule.name, c.rule.check, c.rule.column or ""],
                always=True,
                author=author,
            )
            for c, text in zip(changes, lines)
        ]

    def _apply(
        self, step: Step | TableStep, sheet: str, author: str, *, line: bool = False
    ) -> None:
        previous = self.workspace.current_sheet_name
        self.workspace._workbook.set_current_sheet(sheet)
        try:
            self.workspace.apply_step(step, author=author)
        except (StepError, ValueError) as e:
            if is_agent(author):
                e = self._masked_error(e, sheet, step, author)
            raise _step_error(step, e, author, line=line) from e
        finally:
            if previous in self.workspace._workbook.sheets:
                self.workspace._workbook.set_current_sheet(previous)

    def decide(self, proposal_id: str, accept: bool, *, author: str = "human") -> dict[str, Any]:
        """Accept or reject a proposal. Agents can't decide on proposals (only people can)."""
        if is_agent(author):
            raise PolicyError("Only the person can accept or reject proposals")
        try:
            if accept:
                self.workspace.accept(proposal_id, author=author)
            else:
                self.workspace.reject(proposal_id, author=author)
        except ValueError as e:
            raise SessionError(str(e)) from e
        return {"status": "accepted" if accept else "rejected", "proposal": proposal_id}

    def step_action(
        self,
        action: str,
        step_id: str,
        *,
        sheet: str | None = None,
        index: int | None = None,
        step: dict[str, Any] | str | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """toggle / remove / move (to `index`) / replace (with `step`, its dict form or
        its line) an existing step."""
        name = self._sheet_name(sheet, author)
        self._require(author, "auto")
        ws = self.workspace
        try:
            if action == "toggle":
                ws.toggle_step(step_id, author=author, sheet_name=name)
            elif action == "remove":
                ws.remove_step(step_id, author=author, sheet_name=name)
            elif action == "move":
                ws.move_step(step_id, int(index or 0), author=author, sheet_name=name)
            elif action == "replace":
                new = self._read_step(step or {}, name, author)
                self._allow_step(author, new)
                if is_agent(author) and self.policy.active:
                    self._check_unmasking(new, self.policy, name, author)
                ws.replace_step(step_id, new, author=author, sheet_name=name)
            else:
                raise SessionError(f"Unknown action '{action}' (toggle, remove, move, replace)")
        except (StepError, ValueError) as e:
            if is_agent(author):
                # (Any of the sheet's steps may be the one that failed, run again)
                reads = [t for s in ws.steps(name) for t in _reads(s)] + _texts(step)
                raise SessionError(
                    self._scrub(str(e), name, reads, always=True, author=author)
                ) from e
            raise SessionError(str(e)) from e
        return self.steps(name, author=author)

    def undo(self, *, author: str = "human") -> dict[str, Any]:
        self._require(author, "auto")
        self._undoing(author)
        try:
            self.workspace.undo()
        except ValueError as e:
            raise SessionError(str(e)) from e
        return {"status": "undone"}

    def redo(self, *, author: str = "human") -> dict[str, Any]:
        self._require(author, "auto")
        self._undoing(author, redo=True)
        try:
            self.workspace.redo()
        except ValueError as e:
            raise SessionError(str(e)) from e
        return {"status": "redone"}

    def _undoing(self, author: str, *, redo: bool = False) -> None:
        """Check `author` may see the sheet an undo (or redo) would change."""
        sheet = self.workspace.next_undone(redo=redo)
        if sheet is not None and not self.policy.may_see(author, sheet):
            raise PolicyError(
                f"The last change {'undone ' if redo else ''}is to a sheet not granted to "
                f"{author}"
            )

    def export(
        self,
        path: str,
        *,
        what: str | None = None,
        sheet: str | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """Write data, the table (made by the sheet's table steps, saved as the path's suffix
        says: .html, .png, .pdf, .docx, ...), or the pipeline (as .sweet.yaml, polars, python
        (which makes the table too), r (the data with DuckDB and the table with gt), sql,
        dbt, or marimo). Without `what`, it's the table for a table's file (an .xlsx only
        with table steps), as `sweet do -o` and the viewer's `w` say, else the data.

        Agents can't export data or the table while masks are active (the file would hold
        raw values), nor the pipeline of a sheet made in Sweet, which holds its data (except
        as dbt); nor what their grants don't, or where (see `_guard_export`).
        """
        name = self._sheet_name(sheet, author)
        if what is None:
            from .table_steps import is_table_path

            table = is_table_path(path, bool(self.workspace.table_steps(name)))
            what = "table" if table else "data"
        if is_agent(author):
            self._guard_export(path, what, author)
            if self.policy.export_folders(author):
                # (A folder it's granted may not be made yet, and the agent can't make it)
                Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        if what in ("data", "table"):
            if is_agent(author) and self.masked_columns(name, author):
                raise PolicyError(
                    f"{what.title()} export is blocked while masks are active; export the "
                    "pipeline instead"
                )
            df = self.workspace._workbook.sheets[name].df
            if what == "data":
                from .io import write_file

                write_file(df, path)
            else:
                from .renderers import save_table

                try:
                    save_table(self.workspace.build_table(name), path)
                except (StepError, ValueError) as e:
                    raise SessionError(str(e)) from e
            result = {"path": path, "rows": df.height}
        else:
            pipeline = self.workspace.pipeline(name)
            if is_agent(author) and what != "dbt" and self.masked_columns(name, author):
                from .create import is_inline

                if is_inline(pipeline.source):
                    raise PolicyError(
                        "This sheet was made in Sweet, so its pipeline holds its data: while "
                        "masks are active, only the dbt export (which doesn't) is allowed"
                    )
            if is_agent(author) and what != "dbt" and self.policy.active:
                from .queries import is_query, keeps_data

                if is_query(pipeline.source) and keeps_data(pipeline.source):
                    raise PolicyError(
                        "This sheet's query read sheets made in Sweet, so its pipeline holds "
                        "their data: while masks are active, only the dbt export (which "
                        "doesn't) is allowed"
                    )
            text = {
                "pipeline": pipeline.to_yaml,
                "polars": pipeline.to_polars_script,
                "python": pipeline.to_python_script,
                "r": pipeline.to_r_script,
                "sql": pipeline.to_sql,
                "dbt": pipeline.to_dbt,
                "marimo": pipeline.to_marimo,
            }.get(what)
            if text is None:
                raise SessionError(
                    f"Unknown export '{what}' (data, table, pipeline, polars, python, r, sql, "
                    "dbt, marimo)"
                )
            try:
                Path(path).write_text(text())
            except Exception as e:
                raise SessionError(str(e)) from e
            result = {"path": path, "steps": len(pipeline.active_steps)}
        self.workspace.audit.append(
            "export", sheet=name, author=author, payload={"what": what, "path": path}
        )
        self.emit("export", sheet=name, author=author, what=what, path=path)
        return result

    def _guard_export(self, path: str, what: str, author: str) -> None:
        """Check `author`, an agent, may export `what` to `path`: its grants say what, and
        into which of the project's folders; and no agent writes into the project's
        `.sweet/` (the policy and the audit log), or over a file a sheet was read from."""
        self._allow(author, "export")
        target = Path(path).expanduser().resolve()
        suffix = target.suffix.lstrip(".").lower()
        if not self.policy.may_export(author, what, suffix):
            said = f"{what} (as .{suffix})" if suffix and suffix != what else what
            raise PolicyError(f"Exporting {said} isn't granted to {author}")
        settings = self.policy.path.parent if self.policy.path is not None else None
        project = (settings.parent if settings is not None else Path.cwd()).resolve()
        for folders in self.policy.export_folders(author):
            if not any(target.is_relative_to((project / f).resolve()) for f in folders):
                raise PolicyError(
                    f"{author} may export only into {', '.join(folders)} (in {project})"
                )
        if target.is_relative_to((settings or project / ".sweet").resolve()):
            raise PolicyError(
                "Agents can't write into .sweet/, which holds the policy and the audit log"
            )
        for source in self.workspace._sources.values():
            read = source.get("path")
            if read and Path(read).expanduser().resolve() == target:
                raise PolicyError(f"A sheet was read from {path}: export to another file")

    # -- policy -----------------------------------------------------------------------

    def set_policy(
        self,
        *,
        mask: str | None = None,
        method: str = "redact",
        unmask: str | None = None,
        mask_pii: bool | None = None,
        mode: str | None = None,
        author: str = "human",
    ) -> dict[str, Any]:
        """Change masks or the agent mode. Agents may only tighten the policy."""
        if mode is not None:
            self.policy.set_mode(mode, author=author)
        if mask is not None:
            pii = {c: k for s in self.workspace.sheet_names for c, k in self.pii(s).items()}
            self.policy.add_mask(mask, method, author=author, pii=pii)
        if unmask is not None:
            self.policy.remove_mask(unmask, author=author)
        if mask_pii is not None:
            self.policy.set_mask_pii(mask_pii, author=author)
        for sheet in self.workspace.sheet_names:
            self._retaint(sheet)
        self.workspace.audit.append("policy", author=author, payload=self.policy.to_dict())
        self.emit("policy", policy=self.policy.to_dict(), author=author)
        return self._policy_for(author)

    def _policy_for(self, author: str) -> dict[str, Any]:
        """The policy, as `author` may read it: an agent reads its own grant (in `status`),
        not every agent's."""
        out = self.policy.to_dict()
        if is_agent(author):
            out.pop("grants", None)
        return out

    # -- attention -----------------------------------------------------------------------

    def set_selection(self, selection: Selection | None) -> None:
        self.selection = selection
        self.emit("selection", selection=asdict(selection) if selection else None)

    def get_selection(self, *, author: str = "human") -> dict[str, Any]:
        """The person's selection with its values (masked for agents)."""
        sel = self.selection
        if sel is None:
            return {"selection": None}
        if not self.policy.may_see(author, sel.sheet):
            note = "The person's selection is on a sheet not granted to you"
            return {"selection": None, "note": note}
        view = self.view_for(sel.sheet)
        window = view.fetch(sel.start, max(sel.end - sel.start, 1))
        columns = [c for c in sel.columns if c in window.columns]
        window = self._mask_rows(window.select([ROW_ID, *columns]), sel.sheet, author)
        markdown, shown = _markdown(window, 6000)
        return {
            "selection": {"sheet": sel.sheet, "rows": [sel.start, sel.end], "columns": columns},
            "markdown": markdown,
            "rows": window.head(shown).to_dicts(),
        }

    def highlight(
        self,
        *,
        sheet: str | None = None,
        row: int | None = None,
        column: str | None = None,
        color: str = "yellow",
        note: str = "",
        author: str = "human",
    ) -> dict[str, Any]:
        """Point at a row (by row id), a column, or a cell, optionally with a note."""
        name = self._sheet_name(sheet, author)
        self._allow(author, "present")
        if row is None and column is None:
            raise SessionError("Give a row, a column, or both")
        if column is not None and column not in self.view_for(name).columns:
            raise SessionError(f"Unknown column '{column}'")
        kind = (
            "cell"
            if row is not None and column is not None
            else ("row" if row is not None else "column")
        )
        highlight = Highlight(uuid.uuid4().hex[:8], name, kind, row, column, color, note, author)
        self.highlights[highlight.id] = highlight
        self.emit("highlight", highlight=asdict(highlight))
        return asdict(highlight)

    def clear_highlights(self, *, author: str = "human") -> dict[str, Any]:
        removed = [
            h for h in self.highlights.values() if not is_agent(author) or h.author == author
        ]
        for h in removed:
            del self.highlights[h.id]
        self.emit("highlight", cleared=[h.id for h in removed])
        return {"cleared": len(removed)}

    def narrate(self, text: str, *, author: str = "human") -> dict[str, Any]:
        self._allow(author, "present")
        self.narration = text
        self.emit("narrate", text=text, author=author)
        return {"ok": True}

    def goto(
        self,
        sheet: str | None = None,
        *,
        row: int | None = None,
        column: str | None = None,
        extend: bool = False,
        anchor: tuple[int, str] | None = None,
        author: str = "human",
        viewer: Any = None,
    ) -> dict[str, Any]:
        """Move the viewer's cursor (`viewer`'s, a guest's, else the host's): show `sheet`,
        and go to row `row` (a position in the view, as shown) and column `column`. With
        `extend`, select from where the cursor was to there (as shift and an arrow do); with
        `anchor` (a row and a column), select from there to there. (The HTML view's clicks,
        shift-clicks, and drags come here: the selection then is in the answer, as the HTML
        view is shown it.)"""
        if is_agent(author):
            raise PolicyError("Only the person moves the cursor: point at a cell with highlight")
        ui = viewer if viewer is not None else self.ui
        if ui is None or not hasattr(ui, "goto"):
            raise SessionError("No viewer is attached")
        name = self._sheet_name(sheet, author)
        columns = self._view_of(ui, name).columns
        for where in [(row, column), *([anchor] if anchor is not None else [])]:
            if where[1] is not None and (is_internal(where[1]) or where[1] not in columns):
                raise SessionError(f"Unknown column '{where[1]}'")
            if where[0] is not None and where[0] < 0:
                raise SessionError("row must be 0 or more")
        selection = ui.goto(name, row=row, column=column, extend=extend, anchor=anchor)
        return {"ok": True, "sheet": name, "row": row, "column": column, "selection": selection}

    def _view_of(self, ui: Any, sheet: str) -> TableView:
        """The view of `sheet` in the viewer `ui` (a guest has views of its own)."""
        views = getattr(ui, "views", None) or {}
        return views[sheet] if sheet in views else self.view_for(sheet)

    # -- changes from the HTML view ----------------------------------------------------

    def _page(self, author: str, viewer: Any = None) -> Any:
        """The viewer that makes the HTML view's changes, as the person's: `viewer` (a
        guest's, for its own HTML view), else the host's."""
        if is_agent(author):
            raise PolicyError("Only the person changes data from the HTML view")
        ui = viewer if viewer is not None else self.ui
        if ui is None or not hasattr(ui, "page_change"):
            raise SessionError("No viewer is attached")
        return ui

    def page_change(
        self,
        sheet: str,
        *,
        proposal: str | None = None,
        author: str = "human",
        viewer: Any = None,
    ) -> str:
        """Why the HTML view can't change `sheet` now ("" if it can): see the viewer's
        `page_change`. (Each of these takes the `viewer` whose HTML view it is: a guest's,
        else the host's.)"""
        return self._page(author, viewer).page_change(sheet, proposal)

    def page_edit(
        self,
        sheet: str,
        row: int,
        column: str,
        text: str,
        *,
        author: str = "human",
        viewer: Any = None,
    ) -> dict[str, Any]:
        """Set a cell from the HTML view: the one in row `row` (its place in the data, not
        the view) and `column` of `sheet`, to `text`, as Enter in the viewer's grid does."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        if is_internal(column) or column not in self._view_of(ui, name).columns:
            raise SessionError(f"Unknown column '{column}'")
        return {"ok": True, "said": ui.page_edit(name, row, column, text)}

    def page_cells(
        self,
        sheet: str,
        selection: dict[str, Any],
        text: str,
        *,
        author: str = "human",
        viewer: Any = None,
    ) -> dict[str, Any]:
        """Set the cells selected in the viewer from the HTML view, to `text`, as Enter in
        the viewer's grid does with cells selected: if they're still the `selection` the
        page was shown (see the viewer's `page_selection`)."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        return {"ok": True, "said": ui.page_cells(name, selection, text)}

    def page_copy(
        self, sheet: str, selection: dict[str, Any], *, author: str = "human", viewer: Any = None
    ) -> dict[str, Any]:
        """Copy the cells selected in the viewer from the HTML view, as y does in the viewer
        (if they're still the `selection` the page was shown): as tab-separated text, and as
        an HTML table for spreadsheets. (It changes nothing, so it needs no control.)"""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        return {"ok": True, **ui.page_copy(name, selection)}

    def page_paste(
        self,
        sheet: str,
        selection: dict[str, Any],
        text: str,
        *,
        place: str | None = None,
        header: bool | None = None,
        author: str = "human",
        viewer: Any = None,
    ) -> dict[str, Any]:
        """Paste `text` from the HTML view, as the viewer's paste does, if the cells selected
        in the viewer are still the `selection` the page was shown: a value sets them, and a
        table (from a spreadsheet, say) goes where `place` says (into the cells, after the
        last row, or as a new sheet, its first row as names with `header`). Without a
        `place`, the answer asks where (as the viewer's paste dialog does)."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        return {"ok": True, **ui.page_paste(name, selection, text, place=place, header=header)}

    def page_undo(
        self, sheet: str, *, redo: bool = False, author: str = "human", viewer: Any = None
    ) -> dict[str, Any]:
        """Undo the last change to `sheet` from the HTML view (or, with `redo`, redo the
        last undone), as u (U) does in the viewer."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        return {"ok": True, "said": ui.page_undo(name, redo=redo)}

    def page_line(
        self, sheet: str, text: str, *, author: str = "human", viewer: Any = None
    ) -> dict[str, Any]:
        """Run a line of steps on `sheet` from the HTML view, as the viewer's command line
        (:) does."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        if not text.strip():
            raise SessionError("Write a step, like filter revenue > 0")
        return {"ok": True, "said": ui.page_line(name, text)}

    def page_decide(
        self,
        sheet: str,
        proposal: str,
        accept: bool,
        *,
        confirmed: bool = False,
        author: str = "human",
        viewer: Any = None,
    ) -> dict[str, Any]:
        """Accept or reject a proposal waiting on `sheet` from the HTML view, as a and r do
        in the viewer (raising `Unconfirmed` for one that breaks error rules, unless it's
        `confirmed`)."""
        ui = self._page(author, viewer)
        name = self._sheet_name(sheet, author)
        return {"ok": True, "said": ui.page_decide(name, proposal, accept, confirmed=confirmed)}

    # -- interface control and demonstrations ---------------------------------------------

    def screen(
        self,
        *,
        author: str = "human",
        images: bool = False,
        host: bool = False,
        viewer: Any = None,
    ) -> dict[str, Any]:
        """What's on screen, as data (requires an attached UI): the viewer in control's, or
        with `host`, the host viewer's (or `viewer`'s, a guest's: an HTML view's, which
        follows it). With `images`, a plugin panel's image too, as a data: URI (for the HTML
        view; never an agent's)."""
        ui, own = (viewer, True) if viewer is not None else (self.ui, host)
        if ui is None or not hasattr(ui, "screen_state"):
            return {"ui": False, "note": "No viewer is attached; use view for data."}
        state = ui.screen_state(host=True) if own else ui.screen_state()
        if state.get("sheet") and not self.policy.may_see(author, state["sheet"]):
            state = {"note": "The person is on a sheet not granted to you"}
        state["sheets"] = self._visible(author)
        image = state.pop("panel_image", None)
        if images and image and not is_agent(author):
            state["panel_image"] = image
        if is_agent(author) and state.get("visible_window") is not None and state.get("sheet"):
            window = pl.DataFrame(state.pop("visible_window"))
            window = self._mask_rows(window, state["sheet"], author)
            state["visible_markdown"], _ = _markdown(window, 6000)
        else:
            state.pop("visible_window", None)
        if is_agent(author) and state.get("plot_text") and state.get("sheet"):
            plot = self.workspace.plot(state["sheet"])
            masked = self.masked_columns(state["sheet"], author)
            if plot is not None and set(plot.columns) & set(masked):
                state["plot_text"] = "(The plot is of a column masked from agents)"
        if is_agent(author) and state.get("panel_text") and state.get("sheet"):
            # (A plugin's panel may say anything of the sheet's data, and its linked sheets':
            # of a sheet with masked columns, agents don't see what)
            linked = self.workspace.linked_sheets(state["sheet"]).values()
            if any(self.masked_columns(s, author) for s in [state["sheet"], *linked]):
                state["panel_text"] = "(The panel is of a sheet with columns masked from agents)"
        state["highlights"] = [
            asdict(h) for h in self.highlights.values() if self.policy.may_see(author, h.sheet)
        ]
        state["narration"] = self.narration
        state["control"] = self.control
        if self.viewers:  # (Whose screen this is: the viewer in control's, or its own)
            state["viewer"] = (getattr(ui, "seat", None) or self.host_name) if own else self.holder
        return state

    def command(self, command_id: str, *, author: str = "human") -> dict[str, Any]:
        """Run a registered viewer command by id (requires an attached UI)."""
        if self.ui is None or not hasattr(self.ui, "run_command"):
            raise SessionError("No viewer is attached")
        commands = getattr(self.ui, "command_ids", lambda: [])()
        if command_id not in commands:
            raise SessionError(f"Unknown command '{command_id}'. Commands: {', '.join(commands)}")
        if is_agent(author) and command_id in getattr(self.ui, "HUMAN_ONLY", ()):
            raise PolicyError(f"Only the person can run '{command_id}'")
        self._allow(author, "present")
        if is_agent(author) and command_id in getattr(self.ui, "DATA_COMMANDS", ()):
            self._require(author, "auto")
        self.ui.run_command(command_id)
        self.emit("command", command=command_id, author=author)
        return {"ok": True, "command": command_id}

    def start_demo(
        self, mode: str = "continuous", speed: float = 1.0, *, author: str = "human"
    ) -> dict[str, Any]:
        self._allow(author, "present")
        if mode not in ("continuous", "step"):
            raise SessionError("mode must be 'continuous' or 'step'")
        self.demo = {"mode": mode, "speed": max(0.25, min(float(speed), 4.0)), "author": author}
        self.control = "shared"
        self.emit("demo", demo=self.demo)
        return self.status()

    def end_demo(self, *, author: str = "human") -> dict[str, Any]:
        self.demo = None
        self.narration = ""
        self.emit("demo", demo=None)
        return self.status()

    def play(self, path: str, *, input: str | None = None, author: str = "human") -> dict[str, Any]:
        """Play a demonstration: a pipeline file whose steps have notes (see
        `sweet.core.lesson`). The viewer opens its data before the first step, and the
        person steps through it; without one, the result is the lesson as text.

        Args:
            input: Data to play it on, instead of the pipeline's source.
        """
        from . import lesson
        from .pipeline import Pipeline

        self._allow(author, "present")
        try:
            pipeline = Pipeline.load(path)
        except FileNotFoundError as e:
            raise SessionError(f"No lesson at {path}") from e
        except (OSError, StepError, ValueError) as e:
            raise SessionError(f"Couldn't read the lesson {path}: {e}") from e
        steps = len(pipeline.active_steps)
        if not steps:
            raise SessionError(f"The lesson {path} has no steps to play")
        result: dict[str, Any] = {"lesson": lesson.title(pipeline, path), "steps": steps}
        if self.ui is not None and hasattr(self.ui, "play_lesson"):
            error = self.ui.play_lesson(pipeline, path=path, input=input)
            if error:
                raise SessionError(error)
            self.workspace.audit.append("play", author=author, payload={"path": str(path)})
            self.emit("play", path=str(path), author=author)
            result["status"] = "playing"
            result["outline"] = lesson.outline(pipeline)
            result["note"] = (
                "The person steps through it in the viewer: space shows the next step's "
                "diff with its caption, backspace goes back, and Esc leaves the lesson."
            )
            return result
        try:
            frame = lesson.load_input(pipeline, path, input)
        except StepError as e:
            raise SessionError(str(e)) from e
        result["status"] = "read"
        result["text"] = lesson.to_text(pipeline, frame, lesson=path, input=input)
        result["note"] = "No viewer is attached, so this is the lesson as text."
        return result

    def set_speed(self, speed: float) -> None:
        if self.demo is not None:
            self.demo["speed"] = max(0.25, min(speed, 4.0))
            self.emit("demo", demo=self.demo)

    def take_control(self) -> None:
        """The person pressed a key mid-demo: agents pause until `resume()`."""
        if self.demo is not None and self.control != "human":
            self.control = "human"
            self.workspace.audit.append("take_control", author="human")
            self.emit("control", control="human")
            self._advance.set()  # Wake any waiting agent call so it can see the change

    def resume(self) -> None:
        """Hand control back to agents (explicit, by the person)."""
        if self.control == "human":
            self.control = "shared"
            self.workspace.audit.append("resume", author="human")
            self.emit("control", control="shared")

    def advance(self) -> None:
        """Step-by-step demos: let the agent's next action through."""
        self._advance.set()

    async def gate(self, author: str) -> None:
        """Pace an agent's visible action according to the demo state.

        Raises:
            ControlError: If the person has taken control.
        """
        if not is_agent(author):
            return
        if self.control == "human":
            raise ControlError(
                "The person took control. Wait for them to resume (status shows control='shared')."
            )
        if self.demo is None:
            return
        if self.demo["mode"] == "step":
            self._advance.clear()
            await self._advance.wait()
        else:
            delay = 1.2 / self.demo["speed"]
            self._advance.clear()
            try:
                await asyncio.wait_for(self._advance.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
        if self.control == "human":
            raise ControlError("The person took control. Wait for them to resume.")


def _viewer_name(name: str) -> str:
    """`name` as a viewer's name: letters, digits, `.`, `_` and `-`, at most 32."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")[:32]


def _markdown(frame: pl.DataFrame, max_chars: int) -> tuple[str, int]:
    """Render `frame` as a Markdown table within ~max_chars; returns (text, rows shown)."""
    cols = [c for c in frame.columns if not c.startswith("__sweet_") or c == ROW_ID]
    names = ["#" if c == ROW_ID else c for c in cols]
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(cols)]
    size = sum(len(line) + 1 for line in lines)
    shown = 0
    for row in frame.select(cols).iter_rows():
        cells = []
        for value in row:
            text = "∅" if value is None else str(value).replace("|", "\\|").replace("\n", " ")
            cells.append(text if len(text) <= 40 else text[:39] + "…")
        line = "| " + " | ".join(cells) + " |"
        if size + len(line) + 1 > max_chars and shown:
            lines.append(f"… ({frame.height - shown} more rows not shown; use offset)")
            break
        lines.append(line)
        size += len(line) + 1
        shown += 1
    return "\n".join(lines), shown


#: What an error quotes ('...' or "...", not an apostrophe) or lists ([...]), any of which
#: may be a value
_QUOTED = re.compile(r"(?<![A-Za-z])'[^'\n]*'|\"[^\"\n]*\"|\[[^\]\n]*\]")
#: A word in an error, as a number or a code is written there
_WORD_CHAR = r"[^\s'\"\[\](),;]"
_WORD = re.compile(_WORD_CHAR + "+")


def _reads(step: Step) -> list[str]:
    """A step's texts, its label and the text in its params: the columns it reads, and
    the values it was written with."""
    try:
        label = step.label
    except Exception:  # (Its params may be what failed)
        label = step.kind
    return [label, *_texts(step.params)]


def _written(text: str, reads: list[str]) -> bool:
    """Whether `text` is in what was written (`reads`), as a whole word or more."""
    word = re.compile(rf"(?<!{_WORD_CHAR}){re.escape(text)}(?!{_WORD_CHAR})")
    return any(text == t or word.search(t) for t in reads)


def _texts(value: Any) -> list[str]:
    """The text in `value`: its strings and numbers, and its dicts' keys."""
    if isinstance(value, dict):
        return [t for k, v in value.items() for t in [str(k), *_texts(v)]]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _texts(v)]
    return [] if value is None else [str(value)]


def _step_error(step: Step, error: Exception, author: str, *, line: bool = False) -> SessionError:
    """A step's failure as a SessionError. For an agent's strict cast that met a value that
    doesn't fit, it says which params (or, for a step sent as its `line`, which line) would
    let the cast through, as the cast form does."""
    message = str(error)
    # (As "Step 'Cast: amount → Float64' failed: '$1,234' in amount doesn't fit Float64")
    misfit = re.search(r"failed: (.+?) in .+ doesn't fit", message)
    if not is_agent(author) or step.kind != "cast" or misfit is None:
        return SessionError(message)
    params = step.params
    targets = (params.get("columns") or {}).values()
    numbers = (
        not params.get("numbers")
        and re.search(r"\d", misfit[1])
        and any(parse_dtype(t).is_numeric() for t in targets)
    )
    lenient = step_line(Step("cast", {**params, "strict": False}))
    if line and lenient is not None:
        hint = f"Write `{lenient}` to make the values that don't fit null."
        if numbers:
            reading = step_line(Step("cast", {**params, "numbers": True}))
            hint = (
                f'Write `{reading}` to read the number in each value (as in "$1,234.50"), or '
                f"`{lenient}` to make the values that don't fit null."
            )
        return SessionError(f"{message}. {hint}")
    if numbers:
        hint = (
            'Pass "numbers": true to read the number in each value (as in "$1,234.50"), '
            'or "strict": false to make the values that don\'t fit null.'
        )
    else:
        hint = 'Pass "strict": false to make the values that don\'t fit null.'
    return SessionError(f"{message}. {hint}")


__all__ = [
    "MODES",
    "ControlError",
    "Highlight",
    "PolicyError",
    "Selection",
    "Session",
    "SessionError",
]
