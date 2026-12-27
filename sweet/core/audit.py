"""The audit log a project keeps (`sweet audit verify|export`).

A project with a policy (`.sweet/policy.yaml`) keeps every session's journal in
`.sweet/audit.jsonl`, beside it: one line per entry, each naming its session's chain. Each
entry carries the hash of the one before it, so changing, removing, or reordering an entry
breaks its chain from there on. Removing a chain's last entries can't be seen that way: the
chain only looks as if its session stopped sooner. Keep a chain's head hash elsewhere to
check that too.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .journal import GENESIS_HASH, Journal
from .policy import Policy

#: The log's file, beside `.sweet/policy.yaml`
AUDIT_FILE = "audit.jsonl"
#: An export's columns, in order
COLUMNS = (
    "chain", "seq", "timestamp", "author", "action", "sheet", "payload", "prev_hash", "hash",
    "intact",
)  # fmt: skip


class NoLog(FileNotFoundError):
    """There's no audit log to read."""


def find_log(start: str | Path | None = None) -> Path:
    """The project's audit log: `.sweet/audit.jsonl` beside the nearest `.sweet/policy.yaml`,
    from `start` (default: the working directory) up.

    Raises:
        NoLog: There's no policy, or no log beside it yet.
    """
    policy = Policy.find(start)
    if policy is None:
        raise NoLog(
            "No audit log: a project keeps one in .sweet/audit.jsonl once it has a policy "
            "(.sweet/policy.yaml)"
        )
    path = policy.parent / AUDIT_FILE
    if not path.is_file():
        raise NoLog(f"No audit log yet: {path} starts with the first session here")
    return path


def read_chains(path: str | Path) -> dict[str, Journal]:
    """The log's chains, by id, in the order they began.

    Raises:
        ValueError: A line isn't an entry (it isn't JSON, or lacks an entry's fields).
    """
    try:
        return Journal.chains(path)
    except (ValueError, TypeError, AttributeError) as e:
        raise ValueError(f"{path} isn't an audit log: {e}") from None


def verify(path: str | Path) -> list[dict[str, Any]]:
    """Each chain in the log at `path`: its id, its entries, when it began and ended, its
    head hash, and where it breaks (the first entry that's been changed, removed, or moved),
    if it does."""
    found = []
    for chain, journal in read_chains(path).items():
        entries = journal.entries
        broken = journal.verify()
        found.append(
            {
                "chain": chain,
                "entries": len(entries),
                "began": entries[0].timestamp if entries else None,
                "ended": entries[-1].timestamp if entries else None,
                "head": journal.head_hash if entries else GENESIS_HASH,
                "intact": broken is None,
                "broken_at": broken,
            }
        )
    return found


def records(
    path: str | Path,
    *,
    chain: str | None = None,
    author: str | None = None,
    since: datetime | None = None,
) -> list[dict[str, Any]]:
    """The log's entries, as rows of `COLUMNS` (the payload as JSON text; `intact`: whether
    its chain holds up to and including it), of the chain `chain` (or one starting so), by
    `author` (or, given "agent", any agent's; "human", any person's), from `since` on."""
    rows = []
    for name, journal in read_chains(path).items():
        if chain is not None and not name.startswith(chain):
            continue
        broken = journal.verify()
        for entry in journal.entries:
            if author is not None and not _by(entry.author, author):
                continue
            if since is not None and _when(entry.timestamp, since) < since:
                continue
            rows.append(
                {
                    "chain": name,
                    "seq": entry.seq,
                    "timestamp": entry.timestamp,
                    "author": entry.author,
                    "action": entry.action,
                    "sheet": entry.sheet,
                    "payload": json.dumps(entry.payload, sort_keys=True, default=str),
                    "prev_hash": entry.prev_hash,
                    "hash": entry.hash,
                    "intact": broken is None or entry.seq < broken,
                }
            )
    return rows


def _by(recorded: str, author: str) -> bool:
    return recorded == author or (":" not in author and recorded.startswith(f"{author}:"))


def _when(timestamp: str, like: datetime) -> datetime:
    """`timestamp`, comparable with `like` (with a time zone, or not)."""
    try:
        when = datetime.fromisoformat(timestamp)
    except ValueError:
        return datetime.min.replace(tzinfo=like.tzinfo)
    return when if like.tzinfo else when.replace(tzinfo=None)


def write(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write `rows` (of `records`) to `path`: JSON Lines, JSON, CSV, Parquet, ... (by its
    extension)."""
    import polars as pl

    from .io import write_file

    schema = {
        "chain": pl.String, "seq": pl.Int64, "timestamp": pl.String, "author": pl.String,
        "action": pl.String, "sheet": pl.String, "payload": pl.String, "prev_hash": pl.String,
        "hash": pl.String, "intact": pl.Boolean,
    }  # fmt: skip
    write_file(pl.DataFrame(rows, schema=schema), path)
