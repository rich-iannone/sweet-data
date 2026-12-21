"""Learning from use: a workspace's steps, watched, become patterns (`sweet_labs.patterns`)
kept in `~/.sweet/memory/patterns.json`, and suggestions from them.

Sweet itself doesn't learn: a workspace learns once it's watched (the legacy MCP server's
workspace is).

    from sweet_labs import learning

    stop = learning.watch(ws)
    ws.do("cast price to Float64")
    learning.learned_suggestions(ws)
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import polars as pl

from sweet.core.workspace import Workspace

from .patterns import PatternStore, observe_transform

# (Each workspace's store, once it's asked for one)
_STORES: weakref.WeakKeyDictionary[Workspace, PatternStore] = weakref.WeakKeyDictionary()
# (The workspaces watched, and what each hears its steps with)
_LISTENERS: weakref.WeakKeyDictionary[Workspace, Callable[..., None]] = (
    weakref.WeakKeyDictionary()
)

# (Steps there's nothing to learn from: SQL, and data replaced by hand)
_UNLEARNED = ("sql", "manual")


def pattern_store(ws: Workspace, store: PatternStore | None = None) -> PatternStore:
    """The workspace's pattern store (`store`, if given: it's the workspace's from then on;
    else the one in `~/.sweet/memory`)."""
    if store is not None:
        _STORES[ws] = store
    elif ws not in _STORES:
        _STORES[ws] = PatternStore()
    return _STORES[ws]


def watch(ws: Workspace, store: PatternStore | None = None) -> Callable[[], None]:
    """Learn from each step applied to the workspace from now on (into `store`, or its
    pattern store). Returns a function that stops it. (Watching a workspace twice watches it
    once.)"""
    pattern_store(ws, store)
    ref = weakref.ref(ws)  # (Held weakly throughout, so a watched workspace can go)
    if ws not in _LISTENERS:
        _LISTENERS[ws] = _listener(ref)
        ws.subscribe(_LISTENERS[ws])

    def stop() -> None:
        workspace = ref()
        heard = _LISTENERS.pop(workspace, None) if workspace is not None else None
        if heard is not None and heard in workspace._listeners:
            workspace._listeners.remove(heard)

    return stop


def watched(ws: Workspace) -> bool:
    """Whether the workspace is learned from."""
    return ws in _LISTENERS


def _listener(ref: weakref.ref[Workspace]) -> Callable[[str, dict[str, Any]], None]:
    def heard(event: str, details: dict[str, Any]) -> None:
        workspace = ref()
        step = details.get("step") or {}
        if workspace is None or event != "step" or step.get("kind") in _UNLEARNED:
            return
        op = next(
            (o for o in reversed(workspace._journal) if o.id == details.get("operation")), None
        )
        if op is None or op.snapshot is None:
            return
        before = op.snapshot
        schema = before.collect_schema() if isinstance(before, pl.LazyFrame) else before.schema
        try:
            observe_transform(
                pattern_store(workspace),
                details.get("expr") or "",
                {col: str(dtype) for col, dtype in schema.items()},
                description=step.get("description", ""),
            )
        except Exception:
            pass  # Learning is best-effort, never block transforms

    return heard


def learned_suggestions(ws: Workspace, *, min_count: int | None = None) -> list[dict[str, Any]]:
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
    sheet = ws._require_active_sheet()
    if sheet.df is None:
        raise ValueError("No data loaded in the active sheet.")

    columns = {col: str(dtype) for col, dtype in sheet.df.schema.items()}
    return pattern_store(ws).suggestions_for(columns, min_count=min_count)


def patterns_summary(ws: Workspace) -> dict[str, Any]:
    """Get a summary of learned usage patterns.

    Returns:
        Dict with total_patterns, actionable_patterns, kinds breakdown,
        and top patterns.
    """
    return pattern_store(ws).summary()


def forget_patterns(ws: Workspace, *, kind: str | None = None, trigger: str | None = None) -> int:
    """Remove learned patterns.

    Args:
        kind: Remove only this kind. None = all.
        trigger: Remove only this trigger. None = all.

    Returns:
        Number of patterns removed.
    """
    return pattern_store(ws).forget(kind=kind, trigger=trigger)
