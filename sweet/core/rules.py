"""Data quality rules engine.

Define, parse, and evaluate YAML-based data quality rules against DataFrames.
Rules support column-level checks (type, range, regex, null limits, uniqueness)
and cross-column/cross-sheet referential integrity checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

# ---------------------------------------------------------------------------
# Rule types
# ---------------------------------------------------------------------------


@dataclass
class Rule:
    """A single data quality rule."""

    name: str
    column: str | None = None  # None for cross-column rules
    check: str = ""  # The check expression
    severity: str = "error"  # "error", "warning", "info"
    message: str | None = None  # Custom failure message
    parameters: dict = field(default_factory=dict)


@dataclass
class Violation:
    """A single rule violation."""

    rule_name: str
    severity: str
    message: str
    column: str | None = None
    failing_rows: int = 0
    sample_values: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "rule_name": self.rule_name,
            "severity": self.severity,
            "message": self.message,
            "column": self.column,
            "failing_rows": self.failing_rows,
            "sample_values": self.sample_values[:10],
        }


@dataclass
class ValidationResult:
    """Aggregate result of running all rules against a DataFrame."""

    violations: list[Violation] = field(default_factory=list)
    rules_checked: int = 0
    rules_passed: int = 0

    @property
    def passed(self) -> bool:
        return not any(v.severity == "error" for v in self.violations)

    @property
    def error_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "info")

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "rules_checked": self.rules_checked,
            "rules_passed": self.rules_passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "violations": [v.to_dict() for v in self.violations],
        }


# ---------------------------------------------------------------------------
# Rule parsing from YAML
# ---------------------------------------------------------------------------


def parse_rules(raw: dict | list) -> list[Rule]:
    """Parse rules from a YAML-loaded structure.

    Accepts either:
      - A dict with a "rules" key containing a list
      - A list of rule dicts directly

    Each rule dict should have:
      - name: str (optional: a rule without one is named by its column and check)
      - column: str (optional)
      - check: str (required)
      - severity: "error" | "warning" | "info" (default: "error")
      - message: str (optional custom message)

    An entry that isn't a mapping is an error, rather than a rule left out, and so is a
    mapping without a `rules:` list (a misspelt key would otherwise check nothing).
    """
    if isinstance(raw, dict):
        if "rules" not in raw:
            keys = ", ".join(str(k) for k in raw) or "nothing"
            raise ValueError(f"Expected a `rules:` list, and found {keys}")
        rule_list = raw["rules"] or []
    elif isinstance(raw, list):
        rule_list = raw
    else:
        raise ValueError(f"Expected dict or list of rules, got {type(raw).__name__}")
    if not isinstance(rule_list, list):
        raise ValueError(f"Expected `rules:` to be a list, got {type(rule_list).__name__}")

    rules: list[Rule] = []
    for i, item in enumerate(rule_list, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Rule {i} isn't a mapping of name, column, and check: {item!r}")
        column = item.get("column")
        check = str(item.get("check") or "")
        name = item.get("name") or " ".join(str(p) for p in (column, check) if p) or f"rule {i}"
        rules.append(
            Rule(
                name=str(name),
                column=column,
                check=check,
                severity=item.get("severity", "error"),
                message=item.get("message"),
                parameters=item.get("parameters", {}),
            )
        )
    return rules


def load_rules_from_file(path: str | Path) -> list[Rule]:
    """Load rules from a YAML file."""
    from yaml12 import read_yaml

    data = read_yaml(str(path))
    return parse_rules(data)


# ---------------------------------------------------------------------------
# Rule evaluation
# ---------------------------------------------------------------------------


def validate(df: pl.DataFrame, rules: list[Rule]) -> ValidationResult:
    """Evaluate all rules against a DataFrame.

    Parameters
    ----------
    df
        The DataFrame to validate.
    rules
        List of rules to check.

    Returns
    -------
    ValidationResult
        Aggregated validation results with any violations.
    """
    result = ValidationResult(rules_checked=len(rules))
    passed = 0

    for rule in rules:
        violation = _evaluate_rule(df, rule)
        if violation is None:
            passed += 1
        else:
            result.violations.append(violation)

    result.rules_passed = passed
    return result


class _Unreadable(Exception):
    """A rule that can't be run, and why: it fails, whatever its severity, so that a typo in a
    check doesn't pass as a check that held."""


_SEVERITIES = ("error", "warning", "info")


def _evaluate_rule(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Evaluate a single rule against a DataFrame."""
    try:
        return _run_check(df, rule)
    except _Unreadable as e:
        return Violation(
            rule_name=rule.name,
            severity="error",
            message=f"Can't be checked: {e}",
            column=rule.column,
        )


def _run_check(df: pl.DataFrame, rule: Rule) -> Violation | None:
    check = rule.check.strip()

    if rule.severity not in _SEVERITIES:
        raise _Unreadable(f"its severity is {rule.severity!r}; use error, warning, or info")
    if not check:
        raise _Unreadable("it has no check")

    # Column existence check
    if rule.column and rule.column not in df.columns:
        return Violation(
            rule_name=rule.name,
            severity=rule.severity,
            message=rule.message or f"Column '{rule.column}' does not exist",
            column=rule.column,
        )

    # Dispatch to the appropriate check handler
    if check.startswith("not_null") or check == "required":
        return _check_not_null(df, rule)
    elif check.startswith("unique"):
        return _check_unique(df, rule)
    elif check.startswith("regex("):
        return _check_regex(df, rule)
    elif check.startswith("in(") or check.startswith("in ["):
        return _check_in_set(df, rule)
    elif check.startswith("type("):
        return _check_type(df, rule)
    elif check.startswith("max_null_pct("):
        return _check_max_null_pct(df, rule)
    elif check.startswith("min_length(") or check.startswith("max_length("):
        return _check_length(df, rule)
    elif _is_comparison(check):
        return _check_comparison(df, rule)
    elif check.startswith("between("):
        return _check_between(df, rule)
    else:
        # A SQL condition on the table's columns, such as "revenue > 0 and region != ''"
        return _check_expression(df, rule)


def _column(rule: Rule, what: str) -> str:
    """The rule's column, for a check that needs one."""
    if not rule.column:
        raise _Unreadable(f"{what} needs a column")
    return rule.column


def _text_column(df: pl.DataFrame, rule: Rule, what: str) -> str:
    column = _column(rule, what)
    if df[column].dtype != pl.Utf8:
        raise _Unreadable(f"{what} needs a text column, and '{column}' is {df[column].dtype}")
    return column


# ---------------------------------------------------------------------------
# Individual check implementations
# ---------------------------------------------------------------------------


def _check_not_null(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that a column has no null values."""
    column = _column(rule, "not_null")
    null_count = df[column].null_count()
    if null_count == 0:
        return None
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {null_count} null value(s)",
        column=column,
        failing_rows=null_count,
    )


def _check_unique(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that column values are unique."""
    column = _column(rule, "unique")
    col = df[column]
    total = len(col) - col.null_count()
    unique = col.drop_nulls().n_unique()
    duplicates = total - unique
    if duplicates == 0:
        return None
    # Some of the duplicated values, in the order they first appear
    value_counts = df.group_by(column, maintain_order=True).len()
    dupes = value_counts.filter(pl.col("len") > 1)[column].head(5).to_list()
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {duplicates} duplicate value(s)",
        column=column,
        failing_rows=duplicates,
        sample_values=dupes,
    )


def _check_regex(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that column values match a regex pattern: `regex("^[A-Z]")`, or unquoted."""
    column = _text_column(df, rule, "regex")
    m = re.fullmatch(r"regex\((.*)\)", rule.check.strip(), flags=re.DOTALL)
    pattern = m.group(1).strip() if m else ""
    if len(pattern) >= 2 and pattern[0] == pattern[-1] and pattern[0] in "'\"":
        pattern = pattern[1:-1]
    if not pattern:
        raise _Unreadable('write the pattern in it, as regex("^[A-Z]")')

    col = df[column].drop_nulls()
    if len(col) == 0:
        return None

    try:
        non_matching = col.filter(~col.str.contains(pattern))
    except pl.exceptions.ComputeError as e:
        raise _Unreadable(f"{pattern!r} isn't a regular expression ({_first_line(e)})") from e
    if len(non_matching) == 0:
        return None

    samples = _samples(non_matching)
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {len(non_matching)} value(s) not matching pattern",
        column=column,
        failing_rows=len(non_matching),
        sample_values=samples,
    )


def _check_in_set(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that column values are in an allowed set."""
    column = _column(rule, "in")
    # Extract values from in(...) or in [...]
    m = re.fullmatch(r"in\s*[\(\[]\s*(.+?)\s*[\)\]]", rule.check.strip())
    if not m:
        raise _Unreadable("write the values in it, as in(North, South)")
    raw_vals = m.group(1)
    allowed = {v.strip().strip("'\"") for v in raw_vals.split(",")}

    col = df[column].drop_nulls()
    if len(col) == 0:
        return None

    # Cast to string for comparison
    str_col = col.cast(pl.Utf8)
    invalid = str_col.filter(~str_col.is_in(list(allowed)))
    if len(invalid) == 0:
        return None

    samples = _samples(invalid)
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {len(invalid)} value(s) not in allowed set",
        column=column,
        failing_rows=len(invalid),
        sample_values=samples,
    )


_INTS = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
_FLOATS = (pl.Float32, pl.Float64)
_TYPES: dict[str, tuple] = {
    "int": _INTS,
    "integer": _INTS,
    "float": _FLOATS,
    "numeric": (*_INTS, *_FLOATS, pl.Decimal),
    "string": (pl.Utf8,),
    "str": (pl.Utf8,),
    "text": (pl.Utf8,),
    "utf8": (pl.Utf8,),
    "bool": (pl.Boolean,),
    "boolean": (pl.Boolean,),
    "date": (pl.Date,),
    "datetime": (pl.Datetime,),
    "time": (pl.Time,),
    "duration": (pl.Duration,),
    "categorical": (pl.Categorical,),
    "decimal": (pl.Decimal,),
    # And each type by its own name, as Sweet writes it elsewhere (Int64, Float64)
    **{str(t).lower(): (t,) for t in (*_INTS, *_FLOATS)},
}


def types_named(name: str) -> tuple | None:
    """The Polars types a name stands for: a kind (int, float, numeric, string, bool, date,
    datetime), or a Polars type in any case (Int64, pl.Int64, float64). None for a name
    that isn't one."""
    return _TYPES.get(name.strip().lower().removeprefix("pl."))


def _check_type(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that a column has the expected type: a kind (int, float, numeric, string, bool,
    date, datetime), or a Polars type in any case (Int64, pl.Int64, float64)."""
    column = _column(rule, "type")
    m = re.fullmatch(r"type\(\s*[\"']?([\w.]+)[\"']?\s*\)", rule.check.strip())
    if not m:
        raise _Unreadable("write the type in it, as type(Int64)")
    expected = m.group(1)
    expected_types = types_named(expected)
    if expected_types is None:
        raise _Unreadable(
            f"{expected!r} isn't a type: use int, float, numeric, string, bool, date, "
            "datetime, or a Polars type such as Int64"
        )

    actual = df[column].dtype
    if any(actual == t for t in expected_types):
        return None

    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has type {actual}, expected {expected}",
        column=column,
    )


def _check_max_null_pct(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that null percentage doesn't exceed threshold."""
    column = _column(rule, "max_null_pct")
    m = re.fullmatch(r"max_null_pct\(\s*([\d.]+)\s*\)", rule.check.strip())
    if not m:
        raise _Unreadable("write the percentage in it, as max_null_pct(5)")
    max_pct = float(m.group(1))

    total = len(df)
    if total == 0:
        return None
    null_count = df[column].null_count()
    null_pct = (null_count / total) * 100

    if null_pct <= max_pct:
        return None

    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' is {null_pct:.1f}% null (max allowed: {max_pct}%)",
        column=column,
        failing_rows=null_count,
    )


def _check_length(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check string min/max length."""
    check = rule.check.strip()
    what = check.split("(", 1)[0]
    column = _text_column(df, rule, what)
    m = re.fullmatch(r"(min|max)_length\(\s*(\d+)\s*\)", check)
    if not m:
        raise _Unreadable(f"write the length in it, as {what}(3)")
    shortest = m.group(1) == "min"
    limit = int(m.group(2))

    col = df[column].drop_nulls()
    if len(col) == 0:
        return None

    lengths = col.str.len_chars()
    failing = col.filter(lengths < limit if shortest else lengths > limit)
    if len(failing) == 0:
        return None
    than = f"shorter than {limit}" if shortest else f"longer than {limit}"
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {len(failing)} value(s) {than} chars",
        column=column,
        failing_rows=len(failing),
        sample_values=_samples(failing),
    )


_COMPARISON_RE = re.compile(r'^([><=!]+)\s*(.+)$')


def _is_comparison(check: str) -> bool:
    """Check if the rule check is a simple comparison."""
    return bool(_COMPARISON_RE.match(check.strip()))


def _check_comparison(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check a comparison rule (e.g., "> 0", "<= 100", "!= 0")."""
    column = _column(rule, "a comparison")
    m = _COMPARISON_RE.match(rule.check.strip())
    op = m.group(1)
    raw_val = m.group(2).strip()

    # Parse the value
    val = _parse_check_value(raw_val)
    # The rows that fail it
    failing_when = {
        ">": lambda c: c <= val,
        ">=": lambda c: c < val,
        "<": lambda c: c >= val,
        "<=": lambda c: c > val,
        "==": lambda c: c != val,
        "=": lambda c: c != val,
        "!=": lambda c: c == val,
        "<>": lambda c: c == val,
    }.get(op)
    if failing_when is None:
        raise _Unreadable(f"{op!r} isn't a comparison: use >, >=, <, <=, ==, or !=")

    col = df[column].drop_nulls()
    if len(col) == 0:
        return None

    try:
        failing = df.filter(failing_when(pl.col(column)))
    except pl.exceptions.PolarsError as e:
        raise _Unreadable(
            f"'{column}' is {df[column].dtype}, and can't be compared with {raw_val}"
        ) from e

    # Filter out nulls from failing count
    failing = failing.filter(pl.col(column).is_not_null())

    if len(failing) == 0:
        return None

    samples = _samples(failing[column])
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {len(failing)} value(s) failing check: {rule.check}",
        column=column,
        failing_rows=len(failing),
        sample_values=samples,
    )


def _check_between(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """Check that values are between two bounds."""
    column = _column(rule, "between")
    m = re.fullmatch(r"between\(\s*(.+?)\s*,\s*(.+?)\s*\)", rule.check.strip())
    if not m:
        raise _Unreadable("write the bounds in it, as between(0, 100)")

    low = _parse_check_value(m.group(1).strip())
    high = _parse_check_value(m.group(2).strip())

    col = df[column].drop_nulls()
    if len(col) == 0:
        return None

    try:
        failing = df.filter(
            (pl.col(column) < low) | (pl.col(column) > high)
        ).filter(pl.col(column).is_not_null())
    except pl.exceptions.PolarsError as e:
        raise _Unreadable(
            f"'{column}' is {df[column].dtype}, and can't be compared with {low} and {high}"
        ) from e

    if len(failing) == 0:
        return None

    samples = _samples(failing[column])
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"Column '{column}' has {len(failing)} value(s) outside [{low}, {high}]",
        column=column,
        failing_rows=len(failing),
        sample_values=samples,
    )


def _check_expression(df: pl.DataFrame, rule: Rule) -> Violation | None:
    """A SQL condition on the table's columns, true for the rows that pass. Like a SQL CHECK
    constraint, a row where it's NULL (unknown) passes. A check that isn't one Sweet knows,
    and doesn't read as a condition on these columns, can't be run (and fails)."""
    check = rule.check.strip()
    # Safety: only allow simple expressions, no exec/eval of arbitrary code
    if any(kw in check for kw in ("import ", "__", "exec(", "eval(", "open(")):
        return Violation(
            rule_name=rule.name,
            severity="error",
            message=f"Unsafe expression in rule '{rule.name}': {check}",
            column=rule.column,
        )
    from .steps import sql_expr

    try:
        holds = df.select(sql_expr(check).alias("holds"))["holds"]
    except pl.exceptions.ColumnNotFoundError as e:
        raise _Unreadable(
            f"{check!r} isn't a check Sweet knows, or a condition on the columns "
            f"({', '.join(df.columns)})"
        ) from e
    except Exception as e:
        raise _Unreadable(f"{check!r} isn't a check Sweet knows ({_first_line(e)})") from e
    if holds.dtype != pl.Boolean:
        raise _Unreadable(f"{check!r} isn't true or false for each row (it's {holds.dtype})")

    failing = df.filter(~holds.fill_null(True))
    if failing.height == 0:
        return None
    samples = _samples(failing[rule.column]) if rule.column else []
    return Violation(
        rule_name=rule.name,
        severity=rule.severity,
        message=rule.message or f"{failing.height} row(s) failing check: {check}",
        column=rule.column,
        failing_rows=failing.height,
        sample_values=samples,
    )


def _samples(values: pl.Series) -> list:
    """Up to five of the failing values, each once, in the order they first appear."""
    return values.unique(maintain_order=True).head(5).to_list()


def _first_line(e: Exception) -> str:
    return str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__


def _parse_check_value(raw: str) -> int | float | str:
    """Parse a value from a check expression."""
    raw = raw.strip().strip("'\"")
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw
