"""Compare the two tool surfaces on the same tasks: ROADMAP.md §5.4's token target.

Runs each `surface: both` scenario on the legacy tools (all 70 of them, the surface the
target is measured against) and on `sweet mcp`'s slim ones, with the same model and no
steering, then reports each surface's pass rate and tokens per completed task. The target:
at least 30% fewer tokens on the slim surface, at an equal or better pass rate.

Run with (it needs ANTHROPIC_API_KEY, in the environment or .env):
  python -m evals.compare_surfaces
  python -m evals.compare_surfaces --models claude-opus-5,claude-sonnet-5 --repeat 3
  python -m evals.compare_surfaces --scenario "Paired: delete two orders" --reasoning none
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .framework import EvalResult, Scenario, save_results

EVALS_DIR = Path(__file__).parent
TARGET = 0.30  # Fewer tokens per completed task than the legacy surface


def paired_scenarios(names: list[str] | None = None) -> list[Scenario]:
    scenarios = [
        s
        for path in sorted((EVALS_DIR / "scenarios").glob("*.yaml"))
        for s in Scenario.from_yaml(path)
        if s.surface == "both"
    ]
    if names:
        scenarios = [s for s in scenarios if s.name in names]
    return scenarios


def compare(results: list[EvalResult]) -> dict[str, Any]:
    """Each surface's pass rate and mean tokens, and the slim surface's saving.

    Tokens per completed task are the mean over passed runs; `paired_tokens` is the mean
    over the tasks both surfaces passed (each task's runs averaged first), the fairer
    comparison when one surface fails the harder tasks.
    """

    def by_task(surface: str) -> dict[str, list[EvalResult]]:
        tasks: dict[str, list[EvalResult]] = {}
        for r in results:
            if r.surface == surface:
                tasks.setdefault(f"{r.assistant_model or r.model}: {r.scenario_name}", []).append(r)
        return tasks

    def tokens(runs: list[EvalResult]) -> float | None:
        counts = [r.metrics["tokens"]["total"] for r in runs if r.passed]
        return sum(counts) / len(counts) if counts else None

    tasks = {surface: by_task(surface) for surface in ("mcp", "session")}
    both = sorted(
        t
        for t in tasks["mcp"]
        if t in tasks["session"]
        and tokens(tasks["mcp"][t]) is not None
        and tokens(tasks["session"][t]) is not None
    )
    report: dict[str, Any] = {"tasks": len(set(tasks["mcp"]) | set(tasks["session"]))}
    for surface, runs_by_task in tasks.items():
        runs = [r for rs in runs_by_task.values() for r in rs]
        passed = [r for r in runs if r.passed]
        paired = [tokens(runs_by_task[t]) for t in both]
        report[surface] = {
            "runs": len(runs),
            "pass_rate": len(passed) / len(runs) if runs else None,
            "tokens_per_completed_task": tokens(runs),
            "paired_tokens": sum(paired) / len(paired) if paired else None,
            "tool_count": runs[0].metrics.get("tool_count") if runs else None,
            "tool_schema_chars": runs[0].metrics.get("tool_schema_chars") if runs else None,
        }
    legacy, slim = report["mcp"], report["session"]
    report["tasks_both_passed"] = len(both)
    saving = None
    if legacy["paired_tokens"] and slim["paired_tokens"] is not None:
        saving = 1 - slim["paired_tokens"] / legacy["paired_tokens"]
    report["saving"] = saving
    report["met"] = (
        saving is not None
        and saving >= TARGET
        and slim["pass_rate"] is not None
        and slim["pass_rate"] >= (legacy["pass_rate"] or 0)
    )
    return report


def print_report(report: dict[str, Any]) -> None:
    def fmt(value: Any, spec: str = ",.0f") -> str:
        return "-" if value is None else format(value, spec)

    print(f"\n{'Surface':<10} {'Tools':>5} {'Schema':>8} {'Runs':>5} {'Pass':>6} "
          f"{'Tokens/done':>12} {'Paired':>10}")  # fmt: skip
    for surface, label in (("mcp", "legacy"), ("session", "sweet mcp")):
        row = report[surface]
        print(
            f"{label:<10} {fmt(row['tool_count'], 'd'):>5} {fmt(row['tool_schema_chars']):>8} "
            f"{row['runs']:>5} {fmt(row['pass_rate'], '.0%'):>6} "
            f"{fmt(row['tokens_per_completed_task']):>12} {fmt(row['paired_tokens']):>10}"
        )
    print(
        f"\nTasks both passed: {report['tasks_both_passed']} of {report['tasks']}. "
        f"Saving: {fmt(report['saving'], '.0%')} (target {TARGET:.0%}, at an equal or "
        f"better pass rate): {'met' if report['met'] else 'not met'}.\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="claude-opus-5", help="Comma-separated")
    parser.add_argument("--scenario", action="append", help="Only this one (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per task and surface")
    parser.add_argument("--reasoning", default="medium", help="low..max, a budget, or none")
    parser.add_argument("--out", type=Path, default=EVALS_DIR / "results")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(EVALS_DIR.parent / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY isn't set (in the environment or .env)", file=sys.stderr)
        return 2

    from sweet_labs.mcp import list_tools

    from .surfaces.mcp_client import MCPAgentClient
    from .surfaces.session_client import SessionAgentClient

    reasoning: str | int | None = args.reasoning
    if args.reasoning.lower() in ("none", "off", ""):
        reasoning = None
    elif args.reasoning.isdigit():
        reasoning = int(args.reasoning)
    legacy_tools = {t.name for t in asyncio.run(list_tools())}
    scenarios = paired_scenarios(args.scenario)
    if not scenarios:
        print("No paired scenarios match", file=sys.stderr)
        return 2

    results: list[EvalResult] = []
    for model in [m.strip() for m in args.models.split(",")]:
        for scenario in scenarios:
            for _ in range(args.repeat):
                for client in (
                    MCPAgentClient(
                        tool_subset=legacy_tools, **_options(model, scenario, reasoning)
                    ),
                    SessionAgentClient(**_options(model, scenario, reasoning)),
                ):
                    start = time.time()
                    result = client.run_scenario(scenario, EVALS_DIR / "datasets")
                    results.append(result)
                    print(
                        f"{'✅' if result.passed else '❌'} {client.surface:<8} {scenario.name} "
                        f"({result.metrics['tokens']['total']:,} tokens, "
                        f"{time.time() - start:.0f}s)"
                        + (f": {result.error}" if result.error else "")
                    )

    report = compare(results)
    print_report(report)
    path = save_results(results, args.out)
    path.with_name(path.stem + "_comparison.json").write_text(json.dumps(report, indent=2))
    print(f"Results: {path}")
    return 0


def _options(model: str, scenario: Scenario, reasoning: str | int | None) -> dict[str, Any]:
    return {
        "assistant_model": model,
        "max_turns": scenario.max_turns,
        "max_steering_turns": 0,  # (Steering would add the user model's turns and tokens)
        "reasoning": reasoning,
    }


if __name__ == "__main__":
    sys.exit(main())
