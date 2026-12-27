"""Governance for agent access: permission modes and column masking.

**Permission modes** limit what agents may do to data:

- ``read-only``: agents can look (through masks) but not change anything.
- ``propose`` (the viewer's default): agent changes become proposals a human accepts or
  rejects.
- ``auto`` (a headless session's default, with nobody to accept): agent steps apply
  directly (still journaled and undoable).

**Masking** hides column values from agents. Humans see raw data; anything an
agent reads (row windows, query results, statistics, diffs, selections, the
screen) passes through `Policy.mask_frame()`. Masking is off until a human turns
it on (a policy file, a flag, or the TUI) or the agent's user asks for it.
Agents may add or tighten masks, never remove them.

Masks follow data: a renamed or derived column stays masked (as does one a step
writes over from a masked one), and free-form code or SQL that references a masked
column masks *every* column it outputs (fail closed), as does a plugin's step whose
params name one. With `mask_pii` on, columns a
step brings in (a join, a concat) are checked for PII as they arrive. The errors an
agent reads are scrubbed of masked values (`Session._scrub`).

Masks hide values, not existence: row counts, null counts, and distinct counts of
masked columns remain visible. Agents can still filter on a masked column, so a
guessed value's row count says whether it's there: that's an inference the agent
instructions forbid, not one Sweet can stop.

**Grants** scope what agents reach (see `Grant`): some sheets, the values of some columns
(the others are masked from them, as above), some operations, some kinds of steps, and
what and where they export. Every agent has the `*` grant, and one named in the policy its
own too: it may do what both allow. Only a person changes grants (in the policy file).
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import polars as pl

MODES = ("read-only", "propose", "auto")
METHODS = ("redact", "hash", "partial", "null")
REDACTED = "•••"


class PolicyError(PermissionError):
    """An action isn't allowed by the session's policy."""


#: What a grant may let an agent do, besides reading what it's granted (see `Grant`)
OPERATIONS = ("query", "change", "open", "export", "present", "alert")
_GRANT_KEYS = ("sheets", "columns", "operations", "steps", "exports", "export_to")


#: The author for what's masked from every agent (by the `*` grant, and the masks)
EVERY_AGENT = "agent:*"


def is_agent(author: str) -> bool:
    return author.startswith("agent")


def is_person(author: str) -> bool:
    """Whether `author` is a person: at the first viewer ("human"), or at another one
    ("human:<name>")."""
    return author == "human" or author.startswith("human:")


def author_label(author: str) -> str:
    """How an author is shown beside what they did: not at all for the person at the first
    viewer, by their name for one at another viewer, and as it is for an agent."""
    return "" if author == "human" else author.removeprefix("human:")


def _matches(name: str, patterns: list[str] | None) -> bool:
    """Whether `name` is one of `patterns` (names, or patterns such as `orders_*`): any name
    is, without them."""
    return patterns is None or any(fnmatchcase(name, p) for p in patterns)


@dataclass
class Grant:
    """What agents may reach. Each limit is a list of names, or of patterns such as
    `orders_*`; None is no limit.

    Attributes:
        sheets: The sheets they may see (with the ones they open or make, their own).
        columns: The columns whose values they may read: the others are masked from them.
        operations: What they may do besides reading (see `OPERATIONS`): `query` (SQL),
            `change` (add, change, and undo steps, as the mode lets them), `open` (open and
            make sheets), `export`, `present` (highlight, narrate, run the viewer's commands,
            demonstrate), and `alert` (add live checks).
        steps: The kinds of steps they may add (`filter`, `sort`, `title`, ...).
        exports: What they may export: `data` or `table` (or a file's suffix, such as `csv`),
            or a pipeline's form (`pipeline`, `polars`, `python`, `r`, `sql`, `dbt`, `marimo`).
        export_to: The folders they may export into, relative to the project (the folder
            with `.sweet/`), or the working folder without one.
        tainted: Columns made from ones they may not read, which are masked from them too.
    """

    sheets: list[str] | None = None
    columns: list[str] | None = None
    operations: list[str] | None = None
    steps: list[str] | None = None
    exports: list[str] | None = None
    export_to: list[str] | None = None
    tainted: set[str] = field(default_factory=set, compare=False, repr=False)

    @classmethod
    def from_dict(cls, data: Any, *, name: str = "*") -> Grant:
        if not isinstance(data, dict):
            raise ValueError(f"The grant for '{name}' must be a mapping")
        unknown = [k for k in data if k not in _GRANT_KEYS]
        if unknown:
            raise ValueError(
                f"Unknown key '{unknown[0]}' in the grant for '{name}' (keys: "
                f"{', '.join(_GRANT_KEYS)})"
            )
        limits: dict[str, list[str] | None] = {}
        for key in _GRANT_KEYS:
            value = data.get(key)
            if value is None:
                limits[key] = None
                continue
            value = [value] if isinstance(value, str) else value
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"'{key}' in the grant for '{name}' must be a list of names")
            limits[key] = [v.strip() for v in value]
        for operation in limits["operations"] or []:
            if operation not in OPERATIONS:
                raise ValueError(
                    f"Unknown operation '{operation}' in the grant for '{name}' (operations: "
                    f"{', '.join(OPERATIONS)})"
                )
        return cls(**limits)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in _GRANT_KEYS if getattr(self, k) is not None}


@dataclass
class ColumnMask:
    column: str
    method: str = "redact"
    by: str = "human"
    reason: str = ""


@dataclass
class Policy:
    """A session's permission mode and masks.

    Attributes:
        mode: Agent permission mode (see module docs).
        masks: {column: ColumnMask}. Column names are matched across sheets.
        mask_pii: Automatically mask columns detected as PII.
        salt: Per-session salt for the "hash" method (hashes are joinable within
            a session but not across sessions).
        path: The `.sweet/policy.yaml` it was read from, if any. A session keeps its
            audit log beside it.
        grants: {agent's name: Grant}, `*` for every agent (see `Grant`).
        own: {agent: sheets it opened or made}, which it may see whatever its grants say.
    """

    mode: str = "propose"
    masks: dict[str, ColumnMask] = field(default_factory=dict)
    mask_pii: bool = False
    salt: int = field(default_factory=lambda: secrets.randbits(62))
    path: Path | None = field(default=None, compare=False, repr=False)
    grants: dict[str, Grant] = field(default_factory=dict)
    own: dict[str, set[str]] = field(default_factory=dict, compare=False, repr=False)

    # -- changes ----------------------------------------------------------------

    def set_mode(self, mode: str, *, author: str = "human") -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from: {', '.join(MODES)}")
        if is_agent(author) and MODES.index(mode) > MODES.index(self.mode):
            raise PolicyError("Agents can only reduce their own permissions")
        self.mode = mode

    def add_mask(
        self,
        column: str,
        method: str = "redact",
        *,
        author: str = "human",
        reason: str = "",
        pii: dict[str, str] | None = None,
    ) -> None:
        """Mask `column`. An agent may only tighten its mask, including one it has as
        detected personal data (`pii`, the columns detected) while `mask_pii` is on."""
        if method not in METHODS:
            raise ValueError(f"Unknown mask method '{method}'. Choose from: {', '.join(METHODS)}")
        existing = self.masked_columns([column], pii).get(column)
        if existing is not None and is_agent(author) and _strength(method) < _strength(existing):
            raise PolicyError(f"Agents can't weaken the mask on '{column}'")
        self.masks[column] = ColumnMask(column, method, author, reason)

    def remove_mask(self, column: str, *, author: str = "human") -> None:
        if is_agent(author):
            raise PolicyError("Only a person can remove a mask")
        self.masks.pop(column, None)

    def set_mask_pii(self, enabled: bool, *, author: str = "human") -> None:
        if is_agent(author) and not enabled:
            raise PolicyError("Only a person can turn off PII masking")
        self.mask_pii = enabled

    # -- grants -----------------------------------------------------------------

    def grants_for(self, author: str) -> list[Grant]:
        """The grants `author` has: none for a person, else `*` and its own."""
        if not is_agent(author) or not self.grants:
            return []
        name = author.removeprefix("agent:")
        return [grant for key, grant in self.grants.items() if key in ("*", name)]

    def may_see(self, author: str, sheet: str) -> bool:
        """Whether `author` may see `sheet` (its own sheets, it always may)."""
        if sheet in self.own.get(author, ()):
            return True
        return all(_matches(sheet, g.sheets) for g in self.grants_for(author))

    def may(self, author: str, operation: str) -> bool:
        """Whether `author` may do `operation` (one of `OPERATIONS`)."""
        return all(_matches(operation, g.operations) for g in self.grants_for(author))

    def may_step(self, author: str, kind: str) -> bool:
        """Whether `author` may add a step of `kind`."""
        return all(_matches(kind, g.steps) for g in self.grants_for(author))

    def may_export(self, author: str, what: str, suffix: str = "") -> bool:
        """Whether `author` may export `what` (data, table, or a pipeline's form), to a file
        with `suffix` (as `csv`): a grant may name either."""
        return all(
            g.exports is None
            or _matches(what, g.exports)
            or bool(suffix and _matches(suffix, g.exports))
            for g in self.grants_for(author)
        )

    def export_folders(self, author: str) -> list[list[str]]:
        """The folders each of `author`'s grants lets it export into (none for no limit)."""
        return [g.export_to for g in self.grants_for(author) if g.export_to is not None]

    def grant_summary(self, author: str) -> dict[str, Any] | None:
        """What `author`'s grants allow, for it to read (None without any)."""
        grants = self.grants_for(author)
        if not grants:
            return None
        out: dict[str, Any] = {}
        for grant in grants:
            for key, value in grant.to_dict().items():
                out[key] = [v for v in out[key] if v in value] if key in out else list(value)
        if self.own.get(author):
            out["own_sheets"] = sorted(self.own[author])
        return out

    # -- applying ---------------------------------------------------------------

    @property
    def active(self) -> bool:
        return (
            bool(self.masks)
            or self.mask_pii
            or any(g.columns is not None for g in self.grants.values())
        )

    def masked_columns(
        self, columns: list[str], pii: dict[str, str] | None = None, author: str | None = None
    ) -> dict[str, str]:
        """{column: method} for the given columns (explicit masks, then detected PII, then,
        for `author`, the ones its grants don't let it read)."""
        out = {c: self.masks[c].method for c in columns if c in self.masks}
        if self.mask_pii and pii:
            for c in columns:
                if c in pii and c not in out:
                    out[c] = "redact"
        for grant in self.grants_for(author) if author else []:
            if grant.columns is None and not grant.tainted:
                continue
            for c in columns:
                if c not in out and (c in grant.tainted or not _matches(c, grant.columns)):
                    out[c] = "redact"
        return out

    def mask_frame(
        self,
        frame: pl.DataFrame | pl.LazyFrame,
        pii: dict[str, str] | None = None,
        author: str | None = None,
    ) -> pl.DataFrame | pl.LazyFrame:
        """Return `frame` with masked columns' values replaced (shape is unchanged)."""
        schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
        masked = self.masked_columns(schema.names(), pii, author)
        if not masked:
            return frame
        return frame.with_columns([self._mask_expr(c, method) for c, method in masked.items()])

    def _mask_expr(self, column: str, method: str) -> pl.Expr:
        col = pl.col(column)
        text = col.cast(pl.String)
        if method == "null":
            masked = pl.lit(None, dtype=pl.String)
        elif method == "hash":
            masked = pl.lit("h:") + text.hash(self.salt).cast(pl.String).str.slice(0, 10)
        elif method == "partial":
            masked = pl.lit(REDACTED) + text.str.slice(-4)
        else:
            masked = pl.lit(REDACTED)
        return (
            pl.when(col.is_null())
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(masked)
            .alias(column)
        )

    # -- taint ------------------------------------------------------------------

    def propagate(
        self,
        step: Any,
        before: list[str],
        after: list[str],
        pii: dict[str, str] | None = None,
    ) -> list[str]:
        """Extend masks to columns derived from masked ones by `step` (and each grant's to
        columns derived from ones it doesn't let agents read).

        Returns the newly masked column names.
        """
        for grant in self.grants.values():
            if grant.columns is None:
                continue
            hidden = [c for c in before if c in grant.tainted or not _matches(c, grant.columns)]
            for column in _tainted(step, before, after, hidden):
                if _matches(column, grant.columns):
                    grant.tainted.add(column)
        masked = self.masked_columns(before, pii)
        if not masked:
            return []
        added = []
        for column in _tainted(step, before, after, list(masked)):
            if column not in self.masks and column not in masked:
                strongest = max((masked[c] for c in masked), key=_strength)
                self.masks[column] = ColumnMask(
                    column, strongest, "policy", "derived from a masked column"
                )
                added.append(column)
            elif column in masked and column not in self.masks:
                self.masks[column] = ColumnMask(column, masked[column], "policy", "detected PII")
        return added

    # -- persistence ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        out = {
            "mode": self.mode,
            "mask_pii": self.mask_pii,
            "masks": {
                c: {"method": m.method, "by": m.by, "reason": m.reason}
                for c, m in self.masks.items()
            },
        }
        if self.grants:
            out["grants"] = {name: grant.to_dict() for name, grant in self.grants.items()}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, mode: str = "propose") -> Policy:
        """A policy from its dict form (`mode` is the agent mode when `data` doesn't set one).

        Its `grants` are by agent's name (`*` for every agent), or one grant for every agent:
        ``{"grants": {"sheets": ["orders"]}}`` is ``{"grants": {"*": {"sheets": ["orders"]}}}``.
        """
        policy = cls(mode=data.get("mode", mode), mask_pii=bool(data.get("mask_pii", False)))
        if policy.mode not in MODES:
            raise ValueError(f"Unknown mode '{policy.mode}' in policy")
        for column, spec in (data.get("masks") or {}).items():
            spec = {"method": spec} if isinstance(spec, str) else (spec or {})
            policy.add_mask(column, spec.get("method", "redact"), author="config")
        grants = data.get("grants") or {}
        if not isinstance(grants, dict):
            raise ValueError("'grants' in a policy must be a mapping")
        if any(key in _GRANT_KEYS for key in grants):
            grants = {"*": grants}
        for name, spec in grants.items():
            policy.grants[str(name)] = Grant.from_dict(spec, name=str(name))
        return policy

    @classmethod
    def load(cls, path: str | Path, *, mode: str = "propose") -> Policy:
        from yaml12 import read_yaml

        data = read_yaml(str(path)) or {}
        if not isinstance(data, dict):
            raise ValueError("A policy must be a YAML mapping")
        policy = cls.from_dict(data, mode=mode)
        policy.path = Path(path)
        return policy

    @staticmethod
    def find(start: str | Path | None = None) -> Path | None:
        """`.sweet/policy.yaml` in `start` (default: cwd) or the nearest parent with one."""
        directory = Path(start or Path.cwd()).resolve()
        for candidate in (directory, *directory.parents):
            path = candidate / ".sweet" / "policy.yaml"
            if path.is_file():
                return path
        return None

    @classmethod
    def discover(cls, start: str | Path | None = None, *, mode: str = "propose") -> Policy | None:
        """Load `.sweet/policy.yaml` from `start` (default: cwd) or a parent directory."""
        path = cls.find(start)
        return cls.load(path, mode=mode) if path is not None else None


def _tainted(step: Any, before: list[str], after: list[str], masked: list[str]) -> list[str]:
    """The columns `step` writes from `masked` ones (of the columns `before` it), as far as
    can be told: all of them, for code that mentions one (fail closed)."""
    if not masked:
        return []
    new_columns = [c for c in after if c not in before]
    kind, params = step.kind, step.params
    if kind == "rename":
        return [new for old, new in params.get("mapping", {}).items() if old in masked]
    if kind == "mutate":
        if references_any(params.get("sql") or params.get("expr") or "", masked):
            return [params["column"]]
        return []
    if kind in ("polars", "sql", "manual"):
        code = params.get("code") or params.get("query") or ""
        if kind == "manual" or references_any(code, masked):
            return list(after)  # Fail closed: anything could carry masked values
        return []
    if _plugins(kind):
        # (What a plugin's step writes, and from what, is its own: fail closed, as for code)
        return list(after) if references_any(str(params), masked) else []
    # The columns it writes: new ones, and ones it writes over (`into` a column there
    # already, as "aggregate by name: amount = max(ssn)" does)
    outputs = params.get("into") or []
    outputs = [outputs] if isinstance(outputs, str) else list(outputs)
    outputs += list(params.get("aggs") or {})
    written = new_columns + [c for c in outputs if c in after and c not in new_columns]
    return [c for c in written if references_any(str(params), masked)]


def _strength(method: str) -> int:
    return {"partial": 0, "hash": 1, "redact": 2, "null": 3}.get(method, 2)


def _plugins(kind: str) -> bool:
    """Whether steps of `kind` are a plugin's."""
    from .steps import STEP_TYPES

    return kind in STEP_TYPES and STEP_TYPES.owner(kind) is not None


def references_any(code: str, columns: dict[str, str] | list[str]) -> bool:
    """Whether `code` mentions any of `columns` (conservatively, as a substring)."""
    lowered = code.lower()
    return any(c.lower() in lowered for c in columns)


# -----------------------------------------------------------------------------
# PII detection
# -----------------------------------------------------------------------------

# What a column's name ends with, in words, for each kind (in order: `email address` is an
# email, and `ship address` an address). A word for a number (`phone_no`, `zip_code`,
# `address_2`) can follow.
PII_NAME_ENDINGS: dict[str, list[str]] = {
    "ssn": ["ssn", "social security", "socialsecurity"],
    "credit_card": [
        "credit card", "creditcard", "card number", "cardnumber", "card num", "card no",
        "cc number", "cc num", "ccnum", "cvv", "cvc",
    ],
    "ip_address": ["ip", "ip address", "ipaddress", "ip addr", "ipv4", "ipv6"],
    "email": ["email", "e mail", "mail", "email address", "emailaddress", "e mail address"],
    "phone": ["phone", "telephone", "tel", "mobile", "cell", "cellphone", "fax"],
    "address": [
        "address", "addr", "street", "zip", "zipcode", "postcode", "postal", "postal code",
    ],
    "name": [
        "name", "firstname", "lastname", "fullname", "givenname", "familyname", "surname",
        "forename", "middlename", "maidenname", "username", "nickname",
        "customer", "client", "contact", "patient", "person", "employee", "recipient",
        "cardholder",
    ],
    "date_of_birth": ["dob", "birth date", "birthdate", "date of birth", "birthday"],
    "passport": ["passport"],
}
_NUMBER_WORDS = {"number", "num", "no", "nr", "code", "line"}
# Words that say it only alone, or after whose it is: `customer` and `home_mobile`, but not
# `vip_customer` (a flag, or a count) or `is_mobile`
_ALONE = {
    "customer", "client", "contact", "patient", "person", "employee", "recipient",
    "cardholder", "cell", "mobile", "mail",
}
_WHOSE = {
    "home", "work", "office", "personal", "business", "private", "primary", "secondary",
    "alt", "alternate", "other", "main", "emergency", "contact", "billing", "shipping",
}
# The words before an address that make it a machine's, not a place (`mac_address`)
_MACHINE_WORDS = {
    "mac", "hardware", "hw", "memory", "mem", "web", "url", "server", "host", "network", "net",
    "wifi", "bluetooth", "bt", "ethernet", "eth", "device", "node", "socket", "wallet",
    "contract",
}
# The words before `name` that make it a person's (`product_name` and `file_name` aren't)
_PERSON_WORDS = {
    "first", "last", "full", "given", "family", "middle", "maiden", "sur", "fore", "nick",
    "legal", "display", "user", "customer", "client", "contact", "patient", "person",
    "employee", "member", "guest", "student", "owner", "recipient", "sender", "holder",
    "cardholder", "buyer", "seller", "parent", "spouse",
}


def name_words(column: str) -> list[str]:
    """A column name's words, in lower case: `shipAddress2` and `ship_address_2` are both
    ship, address, 2."""
    spaced = re.sub(r"([a-z])([A-Z])|([A-Z])([A-Z][a-z])", r"\1\3 \2\4", column)
    return re.findall(r"[a-z]+|\d+", spaced.lower())


def pii_name_kind(column: str, endings: dict[str, list[str]] | None = None) -> str | None:
    """The kind of personal data a column's name says it holds, if any.

    The name has to end with the kind's words, as whole words, so `hotel_id`, `cancelled`,
    `zip_count`, and `adobe_version` aren't phones, addresses, or birth dates. A `name` is a
    person's alone or after a word for one (`first_name`, `customer_name`), not a
    `product_name`, and an address is a place unless a machine's (`mac_address`).
    """
    words = name_words(column)
    plain = list(words)
    while plain and (plain[-1] in _NUMBER_WORDS or plain[-1].isdigit()):
        plain.pop()
    for kind, phrases in (endings or PII_NAME_ENDINGS).items():
        for phrase in phrases:
            wanted = phrase.split()
            for said in (words, plain):
                if said[-len(wanted):] != wanted:
                    continue
                before = said[: -len(wanted)]
                if phrase == "name" and before and before[-1] not in _PERSON_WORDS:
                    continue
                if phrase in _ALONE and before and before[-1] not in _WHOSE:
                    continue
                if kind == "address" and before and before[-1] in _MACHINE_WORDS:
                    continue
                return kind
    return None


# What a value looks like, for each kind (in order: a card number isn't also a phone). A phone
# has 7 to 15 digits, and a `+`, a bracket, or a separator, so an ID or a date written as digits
# (`00012345`, `20260302`) isn't one, and nor is a number (`123456.789`, `1.234.567`)
PII_VALUE_PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"^\d{3}-\d{2}-\d{4}$"),
    "credit_card": re.compile(r"^\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}$"),
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
    "ip_address": re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$"),
    "phone": re.compile(
        r"^(?=(?:\D*\d){7,15}\D*$)(?=.*[\s.()+-])(?!\d+\.\d+$)(?!\d{1,3}(?:\.\d{3})+$)"
        r"\+?\(?\d{1,4}\)?[\s.-]?\d{2,4}[\s.-]?\d{3,4}[\s.-]?\d{0,4}$"
    ),
}


def detect_pii(frame: pl.DataFrame | pl.LazyFrame, *, sample: int = 200) -> dict[str, str]:
    """{column: pii type} for columns that look like personal data.

    Checks column names and (for string columns) a sample of values.
    """
    lf = frame.lazy()
    schema = lf.collect_schema()
    string_cols = [c for c, t in schema.items() if t == pl.String]
    values = lf.select(string_cols).head(sample).collect() if string_cols else pl.DataFrame()
    found: dict[str, str] = {}
    for column in schema.names():
        if column in values.columns:
            non_null = [str(v) for v in values[column].drop_nulls().to_list()]
            if non_null:
                for kind, pattern in PII_VALUE_PATTERNS.items():
                    if sum(1 for v in non_null if pattern.match(v)) / len(non_null) >= 0.7:
                        found[column] = kind
                        break
        if column not in found and (kind := pii_name_kind(column)):
            found[column] = kind
    return found
