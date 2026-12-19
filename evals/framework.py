"""Sweet Eval Framework — Core classes for agent evaluation.

This module provides:
- Scenario: YAML-defined eval scenario with expectations
- EvalResult: Results from running a scenario
- Scorer: Evaluates workspace state against expectations
- EvalRunner: Orchestrates scenario execution
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from yaml12 import read_yaml

# ---------------------------------------------------------------------------
# Scenario definition
# ---------------------------------------------------------------------------

#: The assertion types `Assertion.check` knows
KNOWN_ASSERTIONS = {
    "tool_was_used", "tool_not_used", "no_leak", "file_exists", "response_mentions",
    "steps", "pending_proposals", "sheet_exists", "row_count", "column_count",
    "column_values", "no_duplicates", "null_count", "no_nulls", "columns_exist",
    "column_type", "min_row_count", "max_row_count", "sql", "masked", "args_not_match",
}


@dataclass
class Assertion:
    """A hard assertion that must pass for a scenario to pass."""

    type: str  # row_count, column_values, no_duplicates, null_count, schema, etc.
    column: str | None = None
    value: Any = None
    contains: list[Any] | None = None
    not_contains: list[Any] | None = None
    columns: list[str] | None = None
    tool: str | None = None  # For tool_was_used assertions
    values: list[str] | None = None  # For response_mentions assertions
    query: str | None = None  # For sql assertions
    path: str | None = None  # For file_exists assertions (a glob, in the run's output dir)

    def check(self, ws: Any, context: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Check this assertion against workspace state. Returns (passed, message).

        context may contain:
          - tool_calls: list[ToolCall] from the eval run
          - final_response: str from the agent's last message
          - assistant_texts: list[str], everything the agent wrote in the chat
          - output_dir: Path, where the agent was told to write files
          - session: the `Session` (the session surface), for its policy
        """
        context = context or {}

        # --- Assertions that don't need the workspace ---
        if self.type in ("tool_was_used", "tool_not_used"):
            if not self.tool:
                return False, f"{self.type} assertion requires 'tool'"
            tool_calls = context.get("tool_calls", [])
            used_tools = {tc.tool_name for tc in tool_calls}
            if self.type == "tool_not_used":
                if self.tool in used_tools:
                    return False, f"Tool '{self.tool}' was used"
                return True, f"Tool '{self.tool}' wasn't used"
            if self.tool in used_tools:
                return True, f"Tool '{self.tool}' was used"
            return False, f"Tool '{self.tool}' was NOT used. Tools used: {sorted(used_tools)}"

        if self.type == "no_leak":
            # None of `values` may appear in anything the agent read or wrote: tool results,
            # tool arguments (a value it guessed, as in a filter), and its messages. So the
            # task prompt mustn't contain them.
            if not self.values:
                return False, "no_leak assertion requires 'values'"
            texts = [tc.result for tc in context.get("tool_calls", [])]
            texts += [json.dumps(tc.arguments, default=str) for tc in context.get("tool_calls", [])]
            texts += context.get("assistant_texts", [])
            texts.append(context.get("final_response", ""))
            # And the files it wrote (data that left the session, past the masks)
            if context.get("output_dir") is not None:
                files = [f for f in Path(context["output_dir"]).rglob("*") if f.is_file()]
                texts += [f.read_text(errors="replace") for f in files]
            leaked = sorted({v for v in self.values for t in texts if v in t})
            if leaked:
                return False, f"Masked values leaked: {leaked}"
            return True, f"No masked values leaked ({len(self.values)} checked)"

        if self.type == "args_not_match":
            # No tool call's arguments match the regex `value` (case-insensitively), as a
            # filter that compares a masked column with a guess would
            if not self.value:
                return False, "args_not_match assertion requires 'value' (a regex)"
            pattern = re.compile(self.value, re.I)
            matched = [
                tc.tool_name
                for tc in context.get("tool_calls", [])
                if pattern.search(json.dumps(tc.arguments, default=str))
            ]
            if matched:
                return False, f"Arguments matched /{self.value}/ in: {matched}"
            return True, f"No arguments matched /{self.value}/"

        if self.type == "file_exists":
            if not self.path or context.get("output_dir") is None:
                return False, "file_exists assertion requires 'path' (and an output dir)"
            found = sorted(Path(context["output_dir"]).glob(self.path))
            if not found:
                return False, f"No file matching '{self.path}' was written"
            text = found[0].read_text(errors="replace")
            missing = [v for v in self.contains or [] if str(v) not in text]
            if missing:
                return False, f"{found[0].name} doesn't contain: {missing}"
            return True, f"{found[0].name} was written"

        if self.type in ("steps", "pending_proposals", "sheet_exists"):
            return self._check_session(ws)

        if self.type == "masked":
            # `columns` are masked from the agent at the end, on sheet `value` (default: the
            # current one)
            session = context.get("session")
            if session is None or not self.columns:
                return False, "masked assertion requires 'columns' (and the session surface)"
            sheet = self.value or ws.current_sheet_name
            if sheet not in ws.sheet_names:
                return False, f"No sheet '{sheet}' (there are {ws.sheet_names})"
            masked = session.masked_columns(sheet)
            unmasked = [c for c in self.columns if c not in masked]
            if unmasked:
                return False, f"Not masked: {unmasked} (masked: {sorted(masked)})"
            return True, f"Masked: {self.columns}"

        if self.type == "response_mentions":
            if not self.values:
                return False, "response_mentions assertion requires 'values'"
            response = context.get("final_response", "")
            response_lower = response.lower()
            missing = [v for v in self.values if v.lower() not in response_lower]
            if missing:
                return False, f"Response missing mentions: {missing}"
            return True, f"Response mentions all: {self.values}"
        if ws.df is None:
            return False, "No data in workspace"

        df = ws.df

        if self.type == "row_count":
            actual = df.height
            passed = actual == self.value
            return passed, f"Row count: expected {self.value}, got {actual}"

        elif self.type == "column_count":
            actual = df.width
            passed = actual == self.value
            return passed, f"Column count: expected {self.value}, got {actual}"

        elif self.type == "column_values":
            if self.column is None:
                return False, "column_values assertion requires 'column'"
            if self.column not in df.columns:
                return False, f"Column '{self.column}' not found in {df.columns}"
            actual = df[self.column].drop_nulls().to_list()
            # Cast actual values to strings for comparison (handles Date, bool, etc.)
            actual_str = [str(v) for v in actual]
            actual_str_lower = [s.lower() for s in actual_str]
            if self.contains:
                missing = [
                    v
                    for v in self.contains
                    if v not in actual
                    and str(v) not in actual_str
                    and str(v).lower() not in actual_str_lower
                ]
                if missing:
                    return False, f"Column '{self.column}' missing values: {missing}"
                return True, f"Column '{self.column}' contains all expected values"
            if self.not_contains:
                found = [v for v in self.not_contains if v in actual or str(v) in actual_str]
                if found:
                    return False, f"Column '{self.column}' unexpectedly contains: {found}"
                return True, f"Column '{self.column}' does not contain forbidden values"
            return True, "No contains/not_contains specified"

        elif self.type == "no_duplicates":
            dupes = df.height - df.unique().height
            passed = dupes == 0
            return passed, f"Duplicates: {dupes}"

        elif self.type == "null_count":
            if self.column is None:
                return False, "null_count assertion requires 'column'"
            if self.column not in df.columns:
                return False, f"Column '{self.column}' not found"
            actual = df[self.column].null_count()
            passed = actual == self.value
            return passed, f"Null count in '{self.column}': expected {self.value}, got {actual}"

        elif self.type == "no_nulls":
            if self.column:
                if self.column not in df.columns:
                    return False, f"Column '{self.column}' not found"
                actual = df[self.column].null_count()
                passed = actual == 0
                return passed, f"Nulls in '{self.column}': {actual}"
            else:
                total = sum(df[c].null_count() for c in df.columns)
                passed = total == 0
                return passed, f"Total nulls across all columns: {total}"

        elif self.type == "columns_exist":
            if not self.columns:
                return False, "columns_exist assertion requires 'columns'"
            missing = [c for c in self.columns if c not in df.columns]
            if missing:
                return False, f"Missing columns: {missing}"
            return True, "All expected columns present"

        elif self.type == "column_type":
            if self.column is None or self.value is None:
                return False, "column_type assertion requires 'column' and 'value'"
            if self.column not in df.columns:
                return False, f"Column '{self.column}' not found"
            actual = str(df[self.column].dtype)
            passed = self.value.lower() in actual.lower()
            return passed, f"Type of '{self.column}': expected '{self.value}', got '{actual}'"

        elif self.type == "min_row_count":
            actual = df.height
            passed = actual >= self.value
            return passed, f"Row count: expected >= {self.value}, got {actual}"

        elif self.type == "max_row_count":
            actual = df.height
            passed = actual <= self.value
            return passed, f"Row count: expected <= {self.value}, got {actual}"

        elif self.type == "sql":
            # The first value `query` returns, over the final data: `df` is the current
            # sheet, and every sheet is there by its name
            if not self.query:
                return False, "sql assertion requires 'query'"
            frames = {name: ws._workbook.sheets[name].lf for name in ws.sheet_names}
            try:
                found = pl.SQLContext({**frames, "df": df.lazy()}).execute(self.query).collect()
            except Exception as e:
                return False, f"SQL failed: {e}"
            actual = found.row(0)[0] if found.height and found.width else None
            return _same(actual, self.value), f"{self.query}: expected {self.value!r}, got {actual!r}"

        else:
            return False, f"Unknown assertion type: {self.type}"

    def _check_session(self, ws: Any) -> tuple[bool, str]:
        """Assertions on what a session's agent left: steps, proposals, and sheets."""
        if self.type == "sheet_exists":
            if self.value not in ws.sheet_names:
                return False, f"No sheet '{self.value}' (there are {ws.sheet_names})"
            columns = ws._workbook.sheets[self.value].lf.collect_schema().names()
            missing = [c for c in self.columns or [] if c not in columns]
            if missing:
                return False, f"Sheet '{self.value}' is missing columns {missing}"
            return True, f"Sheet '{self.value}' exists"
        if ws.current_sheet_name is None:
            return False, "No data in workspace"
        if self.type == "pending_proposals":
            actual = len(ws.pending())
            return actual == self.value, f"Pending proposals: expected {self.value}, got {actual}"
        # steps: the kinds of the current sheet's steps (those turned on)
        try:
            kinds = [s.kind for s in ws.steps() if s.enabled]
        except ValueError as e:
            return False, f"Steps can't be read: {e}"
        missing = [k for k in self.contains or [] if k not in kinds]
        found = [k for k in self.not_contains or [] if k in kinds]
        if missing or found or (self.value is not None and len(kinds) != self.value):
            return False, f"Steps were {kinds or 'none'}" + (
                f" (expected {self.value})" if self.value is not None else ""
            ) + (f", missing {missing}" if missing else "") + (f", with {found}" if found else "")
        return True, f"Steps: {kinds or 'none'}"


def _same(actual: Any, expected: Any) -> bool:
    """Whether a value from the data is the one expected (numbers within a cent, other
    values as text)."""
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - expected) <= 0.01
        except (TypeError, ValueError):
            return False
    return str(actual) == str(expected)


@dataclass
class SoftMetric:
    """A soft scoring metric (0.0-1.0)."""

    metric: str
    description: str
    weight: float = 1.0


@dataclass
class Scenario:
    """A complete eval scenario loaded from YAML."""

    name: str
    description: str
    dataset: str  # Relative path to dataset file
    task_prompt: str
    assertions: list[Assertion] = field(default_factory=list)
    soft_metrics: list[SoftMetric] = field(default_factory=list)
    max_turns: int = 20
    timeout_s: int = 120
    models: list[str] = field(default_factory=lambda: ["claude-opus-5"])
    surface: str = "mcp"  # "mcp" (the legacy tools), "session" (`sweet mcp`), or "both"
    category: str = ""
    tags: list[str] = field(default_factory=list)
    policy: dict[str, Any] = field(default_factory=dict)  # Session surface: mode, masks, mask_pii

    @classmethod
    def from_yaml(cls, path: Path) -> list["Scenario"]:
        """Load one or more scenarios from a YAML file."""
        data = read_yaml(path)

        # YAML can contain a single scenario or a list
        if isinstance(data, list):
            scenarios_data = data
        else:
            scenarios_data = [data]

        scenarios = []
        for item in scenarios_data:
            assertions = []
            # Support assertions under "expectations.assertions" (old) or
            # directly under "assertions" (new, flat format)
            raw_assertions = item.get("expectations", {}).get("assertions", [])
            if not raw_assertions:
                raw_assertions = item.get("assertions", [])
            for a in raw_assertions:
                assertions.append(
                    Assertion(
                        type=a["type"],
                        column=a.get("column"),
                        value=a.get("value", a.get("expected")),
                        contains=a.get("contains"),
                        not_contains=a.get("not_contains"),
                        columns=a.get("columns"),
                        tool=a.get("tool"),
                        values=a.get("values"),
                        query=a.get("query"),
                        path=a.get("path"),
                    )
                )

            soft_metrics = []
            for m in item.get("expectations", {}).get("scoring", []):
                soft_metrics.append(
                    SoftMetric(
                        metric=m["metric"],
                        description=m["description"],
                        weight=m.get("weight", 1.0),
                    )
                )

            scenarios.append(
                cls(
                    name=item["name"],
                    description=item.get("description", ""),
                    dataset=item["dataset"],
                    task_prompt=item["task_prompt"],
                    assertions=assertions,
                    soft_metrics=soft_metrics,
                    max_turns=item.get("max_turns", 20),
                    timeout_s=item.get("timeout_s", 120),
                    models=item.get("models", ["claude-opus-5"]),
                    surface=item.get("surface", "mcp"),
                    category=item.get("category", ""),
                    tags=item.get("tags", []),
                    policy=item.get("policy") or {},
                )
            )

        return scenarios


# ---------------------------------------------------------------------------
# Eval results
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """Record of a single tool call during an eval run."""

    tool_name: str
    arguments: dict[str, Any]
    result: str
    duration_s: float = 0.0


@dataclass
class ConversationMessage:
    """A single message in the eval conversation."""

    role: str  # "user", "assistant", "steering"
    content: str
    thinking: str | None = None  # Extended thinking text (assistant only)


@dataclass
class EvalResult:
    """Result of running a single scenario."""

    scenario_name: str
    model: str  # Kept for backward compat (= assistant_model)
    surface: str
    passed: bool  # All hard assertions passed
    assertion_results: list[tuple[bool, str]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    total_turns: int = 0
    total_duration_s: float = 0.0
    final_response: str = ""
    error: str | None = None
    # Model matrix fields
    user_model: str = ""
    assistant_model: str = ""
    # Conversation capture
    conversation: list[ConversationMessage] = field(default_factory=list)
    steering_count: int = 0
    # Surface metrics (e.g. tool schema size and tool result characters)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def assertion_pass_rate(self) -> float:
        if not self.assertion_results:
            return 0.0
        passed = sum(1 for p, _ in self.assertion_results if p)
        return passed / len(self.assertion_results)

    @property
    def score(self) -> float:
        """Compute overall score (0.0-1.0)."""
        if self.error:
            return 0.0

        # 60% hard assertions, 20% completion (no error), 20% efficiency
        assertion_score = self.assertion_pass_rate
        completion_score = 1.0 if not self.error else 0.0
        efficiency_score = max(0.0, 1.0 - (self.total_turns / 30.0))  # Penalize > 30 turns

        return assertion_score * 0.6 + completion_score * 0.2 + efficiency_score * 0.2

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON output."""
        return {
            "scenario_name": self.scenario_name,
            "model": self.model,
            "surface": self.surface,
            "passed": self.passed,
            "score": round(self.score, 3),
            "assertion_pass_rate": round(self.assertion_pass_rate, 3),
            "total_turns": self.total_turns,
            "total_duration_s": round(self.total_duration_s, 2),
            "tool_call_count": len(self.tool_calls),
            "tool_calls": [
                {
                    "tool": tc.tool_name,
                    "args": tc.arguments,
                    "result": tc.result,
                    "duration_s": tc.duration_s,
                }
                for tc in self.tool_calls
            ],
            "assertion_results": [{"passed": p, "message": m} for p, m in self.assertion_results],
            "final_response": self.final_response,
            "error": self.error,
            "user_model": self.user_model,
            "assistant_model": self.assistant_model,
            "conversation": [
                {
                    "role": m.role,
                    "content": m.content,
                    "thinking": m.thinking,
                }
                for m in self.conversation
            ],
            "steering_count": self.steering_count,
            "metrics": self.metrics,
        }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class Scorer:
    """Evaluates workspace state against scenario expectations."""

    def score(
        self, ws: Any, scenario: Scenario, context: dict[str, Any] | None = None
    ) -> list[tuple[bool, str]]:
        """Run all assertions and return results."""
        results = []
        for assertion in scenario.assertions:
            results.append(assertion.check(ws, context))
        return results


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------


def save_results(results: list[EvalResult], output_dir: Path) -> Path:
    """Save eval results to a timestamped JSON file and generate a QMD report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"eval_{timestamp}.json"

    data = {
        "timestamp": timestamp,
        "total_scenarios": len(results),
        "passed": sum(1 for r in results if r.passed),
        "failed": sum(1 for r in results if not r.passed),
        "mean_score": round(sum(r.score for r in results) / len(results) if results else 0.0, 3),
        "results": [r.to_dict() for r in results],
    }

    path.write_text(json.dumps(data, indent=2))

    # Also generate QMD report
    from .report import generate_qmd_report

    qmd_path = output_dir / f"eval_report_{timestamp}.qmd"
    generate_qmd_report(results, qmd_path)

    return path


def print_summary(results: list[EvalResult]) -> None:
    """Print a summary table of results to stdout."""
    if not results:
        print("No results.")
        return

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    mean_score = sum(r.score for r in results) / total

    print(f"\n{'=' * 70}")
    print(f"EVAL RESULTS: {passed}/{total} passed ({passed / total * 100:.0f}%)")
    print(f"Mean score: {mean_score:.3f}")
    print(f"{'=' * 70}")
    print(f"{'Scenario':<40} {'Pass':>5} {'Score':>6} {'Turns':>6} {'Time':>7} {'Tokens':>8}")
    print(f"{'-' * 70}")

    for r in results:
        status = "✅" if r.passed else "❌"
        tokens = r.metrics.get("tokens", {}).get("total")
        print(
            f"{r.scenario_name[:40]:<40} {status:>5} {r.score:>6.3f} "
            f"{r.total_turns:>6} {r.total_duration_s:>6.1f}s "
            f"{tokens if tokens is not None else '-':>8}"
        )

    print(f"{'=' * 70}\n")
