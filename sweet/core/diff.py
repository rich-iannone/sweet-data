"""Table diffs: what changed between two versions of a table.

`diff_frames()` compares a *before* and an *after* frame, matching rows by key
columns (or by lineage: the row ids Sweet carries through a step, or whole, by
their values), and returns a `TableDiff` with:

- schema changes (added, removed, and retyped columns)
- row counts by status: added, removed, changed, unchanged
- changed-cell counts per column
- a lazy *diff frame* for display: one row per before/after row, with a status
  column and the old value of every changed cell

Everything is lazy until counted or fetched, so diffs work on large data.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from .steps import Step, StepError, cast_expr
from .view import ROW_ID

#: Diff frame column holding each row's status: "=", "~" (changed), "+", or "-".
STATUS = "__sweet_status"
#: Prefix of diff frame columns holding a changed cell's previous value.
OLD_PREFIX = "__sweet_old::"
#: Prefix of diff frame columns flagging whether a cell changed.
CHANGED_PREFIX = "__sweet_chg::"

_IN_BEFORE = "__sweet_in_before"
_IN_AFTER = "__sweet_in_after"
_SUFFIX = "__sweet_after"
_EMPTIED = "__sweet_emptied::"
_ROW = "__sweet_row"
_SEEN = "__sweet_seen"


def old_column(name: str) -> str:
    return f"{OLD_PREFIX}{name}"


def changed_column(name: str) -> str:
    return f"{CHANGED_PREFIX}{name}"


def is_internal(name: str) -> bool:
    """Whether a column is Sweet bookkeeping (hidden from display)."""
    return name.startswith("__sweet_")


@dataclass
class TableDiff:
    """The result of comparing two tables.

    Attributes:
        key: Columns used to match rows (``[ROW_ID]`` for lineage diffs), or
            None if rows weren't matched by a key (whole, with `whole_rows`, or not at all:
            only schema and counts compared).
        added_columns / removed_columns: Column names (after-only / before-only).
        type_changes: {column: (before dtype, after dtype)}.
        rows_before / rows_after: Row counts.
        rows_added / rows_removed / rows_changed / rows_unchanged: By status.
        changed_by_column: Changed-cell counts per shared column.
        emptied_by_column: Per retyped column, the cells its new type left empty (values
            that don't fit it, as a cast "or null" makes them).
        reordered: Whether matched rows changed order (lineage diffs, and whole rows).
        whole_rows: Whether rows were matched whole, by their values, without a key: a
            changed row is one removed and one added.
        frame: The display frame (see module docs); None if rows aren't matched.
        after: The after frame (for display when rows aren't matched).
    """

    key: list[str] | None
    added_columns: list[str] = field(default_factory=list)
    removed_columns: list[str] = field(default_factory=list)
    type_changes: dict[str, tuple[str, str]] = field(default_factory=dict)
    rows_before: int = 0
    rows_after: int = 0
    rows_added: int = 0
    rows_removed: int = 0
    rows_changed: int = 0
    rows_unchanged: int = 0
    changed_by_column: dict[str, int] = field(default_factory=dict)
    emptied_by_column: dict[str, int] = field(default_factory=dict)
    reordered: bool = False
    whole_rows: bool = False
    frame: pl.LazyFrame | None = field(default=None, repr=False)
    after: pl.LazyFrame | None = field(default=None, repr=False)

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added_columns
            or self.removed_columns
            or self.type_changes
            or self.rows_added
            or self.rows_removed
            or self.rows_changed
            or self.reordered
            or (self.counted_only and self.rows_before != self.rows_after)
        )

    @property
    def counted_only(self) -> bool:
        """Whether rows weren't matched at all (only counted)."""
        return self.key is None and not self.whole_rows

    @property
    def cells_changed(self) -> int:
        return sum(self.changed_by_column.values())

    def summary(self) -> str:
        """One line, e.g. "−312 rows · +1 col · 2 cols changed (1,204 cells)"."""
        parts = []
        if self.counted_only and self.rows_before != self.rows_after:
            delta = self.rows_after - self.rows_before
            parts.append(f"{'+' if delta > 0 else '−'}{abs(delta):,} row{'s' * (abs(delta) > 1)}")
        if self.rows_added:
            parts.append(f"+{self.rows_added:,} row{'s' * (self.rows_added > 1)}")
        if self.rows_removed:
            parts.append(f"−{self.rows_removed:,} row{'s' * (self.rows_removed > 1)}")
        if self.added_columns:
            parts.append(f"+{len(self.added_columns)} col{'s' * (len(self.added_columns) > 1)}")
        if self.removed_columns:
            n = len(self.removed_columns)
            parts.append(f"−{n} col{'s' * (n > 1)}")
        if self.type_changes:
            n = len(self.type_changes)
            parts.append(f"{n} type change{'s' * (n > 1)}")
        changed_cols = [c for c, n in self.changed_by_column.items() if n]
        if changed_cols:
            parts.append(
                f"{len(changed_cols)} col{'s' * (len(changed_cols) > 1)} changed "
                f"({self.cells_changed:,} cell{'s' * (self.cells_changed != 1)})"
            )
        if self.reordered:
            parts.append("rows reordered")
        return " · ".join(parts) if parts else "no changes"

    def effect(self, *, renamed: dict[str, str] | None = None) -> str:
        """The change in words, as a demonstration captions a step: e.g. "removes 14 of
        2,310 rows" or "adds the column total and changes 12 cells in amount".

        Args:
            renamed: Columns the step renamed ({old: new}), said as renames rather than
                as a column dropped and another added.
        """
        renamed = {a: b for a, b in (renamed or {}).items() if a in self.removed_columns}
        renamed = {a: b for a, b in renamed.items() if b in self.added_columns}
        if self.counted_only:
            # Rows aren't matched (an aggregate, say): it's a new table, so say what it is
            names = self.after.collect_schema().names() if self.after is not None else []
            names = [c for c in names if not is_internal(c)]
            columns = f"{len(names)} columns" if len(names) > 4 else _listed(names or ["none"])
            if self.rows_before == self.rows_after:
                return f"makes a table of {_rows(self.rows_after)} with {columns}"
            return f"turns {_rows(self.rows_before)} into {self.rows_after:,} with {columns}"
        parts = []
        if self.rows_removed:
            if self.rows_removed == self.rows_before:
                parts.append(f"removes all {_rows(self.rows_before)}")
            else:
                parts.append(f"removes {self.rows_removed:,} of {_rows(self.rows_before)}")
        if self.rows_added:
            parts.append(f"adds {_rows(self.rows_added)}")
        if renamed:
            parts.append("renames " + _listed([f"{a} to {b}" for a, b in renamed.items()]))
        added = [c for c in self.added_columns if c not in renamed.values()]
        if added:
            parts.append("adds " + _columns(added))
        removed = [c for c in self.removed_columns if c not in renamed]
        if removed:
            parts.append("drops " + _columns(removed))
        if self.type_changes:
            if len(self.type_changes) > 3:
                retyped = f"retypes {len(self.type_changes)} columns"
            else:
                retyped = "makes " + _listed(
                    [f"{c} {new}" for c, (_, new) in self.type_changes.items()]
                )
            # (Values that don't fit the new type are lost, so the count is said)
            emptied = sum(self.emptied_by_column.values())
            if emptied:
                fit = "doesn't fit" if emptied == 1 else "don't fit"
                retyped += f", emptying {emptied:,} cell{'s' * (emptied != 1)} that {fit}"
            parts.append(retyped)
        # (A retyped column's values read differently, 10 as 10.0, say: its type says it)
        changed = {
            c: n for c, n in self.changed_by_column.items() if n and c not in self.type_changes
        }
        cells = sum(changed.values())
        if len(changed) == 1:
            parts.append(f"changes {cells:,} cell{'s' * (cells != 1)} in {next(iter(changed))}")
        elif changed:
            parts.append(f"changes {cells:,} cells in {len(changed)} columns")
        if self.reordered:
            parts.append("reorders the rows")
        if not parts:
            return "changes nothing"
        # (Commas alone between parts that list things with "and" themselves)
        return ", ".join(parts) if any(" and " in p for p in parts) else _listed(parts)

    def to_dict(self, *, sample: int = 0) -> dict[str, Any]:
        d = {
            "key": self.key,
            "summary": self.summary(),
            "has_changes": self.has_changes,
            "rows": {
                "before": self.rows_before,
                "after": self.rows_after,
                "added": self.rows_added,
                "removed": self.rows_removed,
                "changed": self.rows_changed,
                "unchanged": self.rows_unchanged,
            },
            "columns": {
                "added": self.added_columns,
                "removed": self.removed_columns,
                "type_changes": {c: list(t) for c, t in self.type_changes.items()},
                "changed_cells": self.changed_by_column,
                **({"emptied_cells": self.emptied_by_column} if self.emptied_by_column else {}),
            },
            "reordered": self.reordered,
            "whole_rows": self.whole_rows,
        }
        if sample:
            d["samples"] = self.samples(sample)
        return d

    def to_json(self, *, sample: int = 0) -> str:
        return json.dumps(self.to_dict(sample=sample), indent=2, default=str)

    def samples(self, n: int = 10, statuses: str = "~+-") -> list[dict[str, Any]]:
        """Up to `n` example rows with a non-"=" status, for reports."""
        if self.frame is None:
            return []
        rows = self.frame.filter(pl.col(STATUS).is_in(list(statuses))).head(n).collect().to_dicts()
        out = []
        for row in rows:
            entry: dict[str, Any] = {"status": row[STATUS]}
            if self.key and self.key != [ROW_ID]:
                entry["key"] = {k: row.get(k) for k in self.key}
            elif ROW_ID in row:
                entry["row"] = row[ROW_ID]
            elif _ROW in row:  # (Whole rows: where it is in its table, from 0)
                entry["row"] = row[_ROW]
            changes = {
                name[len(CHANGED_PREFIX) :]: {
                    "from": row.get(old_column(name[len(CHANGED_PREFIX) :])),
                    "to": row.get(name[len(CHANGED_PREFIX) :]),
                }
                for name, flag in row.items()
                if name.startswith(CHANGED_PREFIX) and flag
            }
            if row[STATUS] == "~":
                entry["changes"] = changes
            else:
                entry["values"] = {k: v for k, v in row.items() if not is_internal(k)}
            out.append(entry)
        return out

    def to_markdown(self, *, sample: int = 10) -> str:
        lines = [f"**Diff:** {self.summary()}", ""]
        lines.append("| | before | after |")
        lines.append("|---|---:|---:|")
        lines.append(f"| rows | {self.rows_before:,} | {self.rows_after:,} |")
        if self.added_columns:
            lines.append(f"\nAdded columns: {', '.join(self.added_columns)}")
        if self.removed_columns:
            lines.append(f"\nRemoved columns: {', '.join(self.removed_columns)}")
        for col, (old, new) in self.type_changes.items():
            lines.append(f"\nType change: `{col}` {old} → {new}")
        changed = {c: n for c, n in self.changed_by_column.items() if n}
        if changed:
            lines.append("\n| column | changed cells |\n|---|---:|")
            lines += [f"| {c} | {n:,} |" for c, n in sorted(changed.items(), key=lambda kv: -kv[1])]
        examples = self.samples(sample)
        if examples:
            lines.append("\nExamples:\n")
            lines += [f"- `{example_text(ex, width=None)}`" for ex in examples]
        return "\n".join(lines)


def example_text(example: dict[str, Any], width: int | None = 110) -> str:
    """One of `TableDiff.samples()` on a line: `~ sale_id 1: revenue 100 → 101`, `+ sale_id 7:
    region 'North', …`, or `− row 3: …` (counting from 1), cut off at `width`."""
    if "key" in example:
        where = ", ".join(f"{k} {_value_text(v)}" for k, v in example["key"].items())
    else:
        row = example.get("row")
        where = f"row {row + 1:,}" if isinstance(row, int) else "row ?"
    if example["status"] == "~":
        what = ", ".join(
            f"{c} {_value_text(ch['from'])} → {_value_text(ch['to'])}"
            for c, ch in example["changes"].items()
        )
    else:
        keys = example.get("key", {})
        what = ", ".join(
            f"{c} {_value_text(v)}" for c, v in example["values"].items() if c not in keys
        )
    status = {"-": "−"}.get(example["status"], example["status"])
    line = f"{status} {where}: {what}" if what else f"{status} {where}"
    return line if width is None or len(line) <= width else line[: width - 1] + "…"


def _value_text(value: Any) -> str:
    """A sample's value: text quoted, so that spaces show; null as null."""
    if value is None:
        return "null"
    return repr(value) if isinstance(value, str) else str(value)


def _rows(n: int) -> str:
    return f"{n:,} row{'s' * (n != 1)}"


def _listed(items: list[str]) -> str:
    """ "a", "a and b", or "a, b and c"."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _columns(names: list[str]) -> str:
    if len(names) > 3:
        return f"{len(names)} columns"
    return f"the column{'s' * (len(names) > 1)} {_listed(names)}"


#: Values to try casts on, as the first that makes a value of a type
_SAMPLES = (
    1,
    "1",
    True,
    dt.datetime(2026, 1, 2, 3),
    dt.date(2026, 1, 2),
    dt.time(3),
    dt.timedelta(1),
    b"1",
)


def _converts(source: pl.DataType, target: pl.DataType) -> bool:
    """Whether a non-strict cast from `source` to `target` works. Polars refuses some
    pairs (e.g. Duration to String) only once it meets a value, so this tries one."""
    if source == pl.Null:
        return True
    if source.is_nested() or target.is_nested():
        return False
    samples = source.categories[:1].to_list() if isinstance(source, pl.Enum) else _SAMPLES
    for value in samples:
        try:
            sample = pl.Series([value], dtype=source)
        except Exception:
            continue
        if sample.null_count():
            continue
        try:
            sample.to_frame("v").select(cast_expr(pl.col("v"), source, target, strict=False))
        except Exception:
            return False
        return True
    return False


def _as_type(expr: pl.Expr, source: pl.DataType, target: pl.DataType) -> pl.Expr:
    """`expr` read as `target`, null where it can't be (or if the types don't convert)."""
    if not _converts(source, target):
        return pl.lit(None, dtype=target)
    return cast_expr(expr, source, target, strict=False)


def _differs(old: pl.Expr, new: pl.Expr, source: pl.DataType, target: pl.DataType) -> pl.Expr:
    """Whether a retyped cell changed: the old value read as the new type, so 100 and 100.0
    are the same, and so are "100" and 100. A value the new type can't hold ("abc" as a
    number) changed. Between numbers, or dates and times, the new value is also read back
    as the old type, so 10.5 and 10 differ, as do a datetime and its date. If the types
    don't convert, they're compared as text, or (if either has no text form) wherever the
    cell isn't null on both sides."""
    if _converts(source, target):
        as_new = cast_expr(old, source, target, strict=False)
        differs = as_new.ne_missing(new) | (old.is_not_null() & as_new.is_null())
        alike = (source.is_numeric() and target.is_numeric()) or (
            source.is_temporal() and target.is_temporal()
        )
        if alike and _converts(target, source):
            differs = differs | cast_expr(new, target, source, strict=False).ne_missing(old)
        return differs
    if _converts(source, pl.String) and _converts(target, pl.String):
        return old.cast(pl.String).ne_missing(new.cast(pl.String))
    return ~(old.is_null() & new.is_null())


def check_key(frame: pl.DataFrame | pl.LazyFrame, keys: list[str], where: str) -> None:
    """Raise ValueError if `keys` don't pick out one row each in `frame` (rows with a
    missing key match nothing, so they're left out): matching rows by a key that repeats
    would pair every one of a value's rows with every other's."""
    repeated = (
        frame.lazy()
        .drop_nulls(keys)
        .group_by(keys)
        .agg(pl.len().alias("__sweet_n"))
        .filter(pl.col("__sweet_n") > 1)
        .sort("__sweet_n", *keys, descending=[True] + [False] * len(keys))
        .head(1)
        .collect()
    )
    if repeated.height:
        row = repeated.row(0, named=True)
        name, value = keys[0], repr(row[keys[0]])
        if len(keys) > 1:
            name = f"({', '.join(keys)})"
            value = f"({', '.join(repr(row[k]) for k in keys)})"
        raise ValueError(
            f"Key {name} isn't unique {where}: {value} is on {row['__sweet_n']:,} rows"
        )


def diff_frames(
    before: pl.DataFrame | pl.LazyFrame,
    after: pl.DataFrame | pl.LazyFrame,
    *,
    key: list[str] | str | None = None,
    reordered: bool | None = None,
    whole_rows: bool = False,
) -> TableDiff:
    """Compare `before` and `after`.

    Args:
        key: Column(s) identifying rows in both frames (one row each, or it raises
            ValueError). Without a key, only schema and row counts are compared
            (`frame` is None), unless `whole_rows`.
        reordered: Whether matched rows changed order. Computed for lineage
            (ROW_ID) diffs if not given.
        whole_rows: Without a key, match rows whole, by the values of the columns both
            frames have (read as `after`'s types): a row only `before` has is removed, and
            one only `after` has is added, so a changed row is both. A row repeated is
            matched as many times as both have it.
    """
    b, a = before.lazy(), after.lazy()
    b_schema, a_schema = b.collect_schema(), a.collect_schema()
    b_cols = [c for c in b_schema.names() if not is_internal(c)]
    a_cols = [c for c in a_schema.names() if not is_internal(c)]
    keys = [key] if isinstance(key, str) else (list(key) if key else None)

    result = TableDiff(key=keys, after=a)
    result.added_columns = [c for c in a_cols if c not in b_schema]
    result.removed_columns = [c for c in b_cols if c not in a_schema]
    shared = [c for c in a_cols if c in b_schema]
    result.type_changes = {
        c: (str(b_schema[c]), str(a_schema[c])) for c in shared if b_schema[c] != a_schema[c]
    }

    if keys is None and whole_rows:
        matched = [c for c in shared if c not in result.type_changes]
        matched += [c for c in result.type_changes if _converts(b_schema[c], a_schema[c])]
        if matched:
            return _diff_whole_rows(result, b, a, [c for c in shared if c in matched])
    if keys is None:
        counts = pl.concat(
            [b.select(pl.len().alias("n")), a.select(pl.len().alias("n"))]
        ).collect()["n"]
        result.rows_before, result.rows_after = int(counts[0]), int(counts[1])
        return result

    missing = [k for k in keys if k not in b_schema or k not in a_schema]
    if missing:
        said = "Key column" if len(missing) == 1 else "Key columns"
        raise ValueError(f"{said} not in both tables: {', '.join(missing)}")
    # A key whose type changed is matched as the second table's type, if it reads as it
    for k in keys:
        if k in result.type_changes:
            if not _converts(b_schema[k], a_schema[k]):
                raise ValueError(
                    f"Key {k} is {b_schema[k]} in the first table and {a_schema[k]} in the "
                    "second, and can't be matched"
                )
            b = b.with_columns(cast_expr(pl.col(k), b_schema[k], a_schema[k], strict=False))

    lineage = keys == [ROW_ID]
    if not lineage:  # (A step's rows can repeat a row id, as a join's matches do)
        check_key(b, keys, "in the first table")
        check_key(a, keys, "in the second table")
    if lineage and reordered is None:
        reordered = bool(
            a.select((pl.col(ROW_ID).drop_nulls().diff() < 0).any()).collect().item() or False
        )
    result.reordered = bool(reordered)

    values = [c for c in shared if c not in keys]
    b_side = b.select([*keys, *values, *result.removed_columns]).with_columns(
        pl.lit(True).alias(_IN_BEFORE)
    )
    a_side = a.select([*keys, *values, *result.added_columns]).with_columns(
        pl.lit(True).alias(_IN_AFTER)
    )
    joined = b_side.join(
        a_side,
        on=keys,
        how="full",
        coalesce=True,
        suffix=_SUFFIX,
        maintain_order="right_left" if result.reordered else "left_right",
    )

    in_b = pl.col(_IN_BEFORE).fill_null(False)
    in_a = pl.col(_IN_AFTER).fill_null(False)
    changed_flags = {}
    for c in values:
        old, new = pl.col(c), pl.col(f"{c}{_SUFFIX}")
        if c in result.type_changes:
            differs = _differs(old, new, b_schema[c], a_schema[c])
        else:
            differs = old.ne_missing(new)
        changed_flags[c] = in_b & in_a & differs
    any_changed = (
        pl.any_horizontal(list(changed_flags.values())) if changed_flags else pl.lit(False)
    )
    status = (
        pl.when(~in_b)
        .then(pl.lit("+"))
        .when(~in_a)
        .then(pl.lit("-"))
        .when(any_changed)
        .then(pl.lit("~"))
        .otherwise(pl.lit("="))
    )

    display = [pl.col(k) for k in keys]
    for c in a_cols:
        if c in keys:
            continue
        if c in values:
            old = pl.col(c)
            if c in result.type_changes:  # Shown as the new type (a removed row's value too)
                old = _as_type(old, b_schema[c], a_schema[c])
            display.append(pl.when(~in_a).then(old).otherwise(pl.col(f"{c}{_SUFFIX}")).alias(c))
        else:  # added column
            display.append(pl.col(c))
    display += [pl.col(c) for c in result.removed_columns]
    display.append(status.alias(STATUS))
    display += [
        pl.when(flag).then(pl.col(c)).otherwise(None).alias(old_column(c))
        for c, flag in changed_flags.items()
    ]
    flags_frame = joined.select(
        [*display, *[flag.alias(changed_column(c)) for c, flag in changed_flags.items()]]
    )

    stats = (
        flags_frame.select(
            [
                pl.len().alias("rows"),
                *[
                    (pl.col(STATUS) == s).sum().alias(name)
                    for s, name in (
                        ("+", "added"),
                        ("-", "removed"),
                        ("~", "changed"),
                        ("=", "same"),
                    )
                ],
                *[pl.col(changed_column(c)).sum().alias(c) for c in changed_flags],
                *[
                    (pl.col(changed_column(c)) & pl.col(c).is_null()).sum().alias(_EMPTIED + c)
                    for c in changed_flags
                    if c in result.type_changes
                ],
            ]
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    result.rows_added = int(stats["added"])
    result.rows_removed = int(stats["removed"])
    result.rows_changed = int(stats["changed"])
    result.rows_unchanged = int(stats["same"])
    result.rows_before = result.rows_removed + result.rows_changed + result.rows_unchanged
    result.rows_after = result.rows_added + result.rows_changed + result.rows_unchanged
    result.changed_by_column = {c: int(stats[c]) for c in changed_flags}
    result.emptied_by_column = {
        c: int(stats[_EMPTIED + c]) for c in changed_flags if stats.get(_EMPTIED + c)
    }
    result.frame = flags_frame
    return result


def _diff_whole_rows(
    result: TableDiff, b: pl.LazyFrame, a: pl.LazyFrame, columns: list[str]
) -> TableDiff:
    """`diff_frames` without a key, matching rows whole by `columns` (see `whole_rows`)."""
    b_schema, a_schema = b.collect_schema(), a.collect_schema()
    retyped = [_as_type(pl.col(c), b_schema[c], a_schema[c]).alias(c) for c in columns if b_schema[c] != a_schema[c]]  # fmt: skip

    def side(frame: pl.LazyFrame, row: str) -> pl.LazyFrame:
        # Each row's place, and which of the rows with its values it is (the first, say)
        return frame.select(columns).with_row_index(row).with_columns(
            pl.int_range(pl.len()).over(columns).alias(_SEEN)
        )

    before = f"{_ROW}::before"
    joined = side(b.with_columns(retyped), before).join(
        side(a, _ROW), on=[*columns, _SEEN], how="full", coalesce=True, nulls_equal=True,
        maintain_order="left_right",
    )  # fmt: skip
    status = (
        pl.when(pl.col(before).is_null())
        .then(pl.lit("+"))
        .when(pl.col(_ROW).is_null())
        .then(pl.lit("-"))
        .otherwise(pl.lit("="))
    )
    frame = joined.select(
        *columns, status.alias(STATUS), pl.coalesce(_ROW, before).alias(_ROW), pl.col(_ROW).alias("__sweet_after_row")
    )  # fmt: skip
    stats = (
        frame.select(
            *[(pl.col(STATUS) == s).sum().alias(s) for s in "+-="],
            # (The rows both have, in the first's order, are in the second's order too)
            (pl.col("__sweet_after_row").filter(pl.col(STATUS) == "=").diff() < 0)
            .any()
            .alias("reordered"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    result.whole_rows = True
    result.rows_added, result.rows_removed = int(stats["+"]), int(stats["-"])
    result.rows_unchanged = int(stats["="])
    result.rows_before = result.rows_removed + result.rows_unchanged
    result.rows_after = result.rows_added + result.rows_unchanged
    result.reordered = bool(stats["reordered"])
    result.frame = frame.drop("__sweet_after_row")
    return result


def diff_step(frame: pl.DataFrame | pl.LazyFrame, step: Step) -> TableDiff:
    """Preview the effect of `step` on `frame`, matching rows by lineage.

    Raises:
        StepError: If the step fails.
    """
    before = frame.lazy().with_row_index(ROW_ID)
    probe = step
    if step.kind == "select":
        # Keep the lineage column through a column selection
        probe = Step("select", {**step.params, "columns": [*step.params["columns"], ROW_ID]})
    after = probe.apply(before)
    if isinstance(after, pl.DataFrame):
        after = after.lazy()
    try:
        if ROW_ID not in after.collect_schema().names():
            # The step doesn't preserve row identity (e.g. an aggregation)
            return diff_frames(before.drop(ROW_ID), after)
        return diff_frames(before, after, key=[ROW_ID])
    except pl.exceptions.PolarsError as e:
        # A lazy step can fail only once rows are read (a strict cast meeting bad text)
        raise step.failure(frame, e) from e


def diff_lineage(
    before: pl.DataFrame | pl.LazyFrame, after_fn, *, reordered: bool | None = None
) -> TableDiff:
    """Diff `before` against `after_fn(before_with_row_ids)` by lineage."""
    b = before.lazy().with_row_index(ROW_ID)
    a = after_fn(b)
    a = a.lazy() if isinstance(a, pl.DataFrame) else a
    if ROW_ID not in a.collect_schema().names():
        return diff_frames(b.drop(ROW_ID), a)
    return diff_frames(b, a, key=[ROW_ID], reordered=reordered)


__all__ = [
    "CHANGED_PREFIX",
    "OLD_PREFIX",
    "changed_column",
    "STATUS",
    "StepError",
    "TableDiff",
    "diff_frames",
    "diff_lineage",
    "diff_step",
    "example_text",
    "is_internal",
    "old_column",
]
