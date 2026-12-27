"""Append-only, hash-chained audit journal.

Every entry records who did what to which sheet, and carries the hash of the
previous entry. Changing, removing, or reordering any past entry breaks the
chain, which `verify()` detects.

This is separate from the undo stack: undoing a step *appends* an "undo" entry
here rather than deleting history.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

GENESIS_HASH = "0" * 64


def _canonical(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class JournalEntry:
    """One audit record.

    Attributes:
        seq: Position in the journal (0-based).
        action: What happened ("load", "step", "undo", "redo", "branch", ...).
        sheet: Sheet the action targeted (or "" for workspace-level actions).
        author: "human", "human:<name>" (a person at another viewer), "agent:<name>",
            "system", ...
        payload: JSON-serializable details (step dict, source, hashes...).
        timestamp: ISO-8601 UTC timestamp.
        id: Unique entry id.
        prev_hash: Hash of the previous entry (GENESIS_HASH for the first).
        hash: SHA-256 over this entry's content and `prev_hash`.
    """

    seq: int
    action: str
    sheet: str
    author: str
    payload: dict[str, Any]
    timestamp: str
    id: str
    prev_hash: str
    hash: str = field(default="")

    def content(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("hash")
        return d

    def compute_hash(self) -> str:
        return hashlib.sha256(_canonical(self.content()).encode()).hexdigest()


class Journal:
    """An append-only list of hash-chained `JournalEntry` records.

    With `keep`, each entry is also written to a JSONL file as it's made. Several sessions
    can keep theirs in one file: each line names its session's chain (`chains` reads them
    apart).
    """

    def __init__(self) -> None:
        self._entries: list[JournalEntry] = []
        self._kept: Path | None = None
        self.chain = uuid.uuid4().hex[:12]
        # (Turns an author into the one recorded: a workspace several viewers share records a
        # person at another viewer as "human:<name>")
        self.attribute: Callable[[str], str] | None = None

    @property
    def entries(self) -> list[JournalEntry]:
        return list(self._entries)

    @property
    def head_hash(self) -> str:
        return self._entries[-1].hash if self._entries else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._entries)

    def append(
        self,
        action: str,
        *,
        sheet: str = "",
        author: str = "human",
        payload: dict[str, Any] | None = None,
    ) -> JournalEntry:
        # Round-trip the payload through JSON so the stored entry is exactly what
        # gets hashed and exported (no live DataFrames or mutable references).
        clean_payload = json.loads(_canonical(payload or {}))
        if self.attribute is not None:
            author = self.attribute(author)
        entry = JournalEntry(
            seq=len(self._entries),
            action=action,
            sheet=sheet,
            author=author,
            payload=clean_payload,
            timestamp=datetime.now(timezone.utc).isoformat(),
            id=uuid.uuid4().hex,
            prev_hash=self.head_hash,
        )
        entry = JournalEntry(**{**entry.content(), "hash": entry.compute_hash()})
        self._entries.append(entry)
        if self._kept is not None:
            self._write([entry])
        return entry

    def keep(self, path: str | Path) -> Journal:
        """Write the entries so far to `path` (a JSONL file, added to), and each new one as
        it's made."""
        self._kept = Path(path)
        self._kept.parent.mkdir(parents=True, exist_ok=True)
        self._write(self._entries)
        return self

    @property
    def kept(self) -> Path | None:
        """The file the entries are written to, if any."""
        return self._kept

    def _write(self, entries: list[JournalEntry]) -> None:
        # (One write per entry, to a file opened for appending: sessions' lines don't mix)
        with self._kept.open("a") as f:
            for entry in entries:
                f.write(_canonical({"chain": self.chain, **asdict(entry)}) + "\n")

    def verify(self) -> int | None:
        """Check the chain. Returns the seq of the first bad entry, or None if intact."""
        prev = GENESIS_HASH
        for i, entry in enumerate(self._entries):
            if entry.seq != i or entry.prev_hash != prev or entry.compute_hash() != entry.hash:
                return i
            prev = entry.hash
        return None

    def to_records(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self._entries]

    def export_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("w") as f:
            for record in self.to_records():
                f.write(_canonical(record) + "\n")
        return path

    @classmethod
    def from_records(cls, records: list[dict[str, Any]]) -> Journal:
        """Rebuild a journal from exported records (call `verify()` afterwards)."""
        journal = cls()
        journal._entries = [
            JournalEntry(**{k: v for k, v in r.items() if k != "chain"}) for r in records
        ]
        return journal

    @classmethod
    def load_jsonl(cls, path: str | Path) -> Journal:
        lines = Path(path).read_text().splitlines()
        return cls.from_records([json.loads(line) for line in lines if line.strip()])

    @classmethod
    def chains(cls, path: str | Path) -> dict[str, Journal]:
        """The journals kept in one file (by `keep`), by chain, in the order they began."""
        records: dict[str, list[dict[str, Any]]] = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                records.setdefault(record.get("chain", ""), []).append(record)
        journals = {}
        for chain, chain_records in records.items():
            journals[chain] = cls.from_records(chain_records)
            journals[chain].chain = chain
        return journals
