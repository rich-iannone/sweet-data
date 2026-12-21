"""The labs commands: `sweet scan`, `sweet memory`, `sweet nl`, and the rest that moved out
of Sweet, each added with `sweet.plugin.command`.

They use the CLI's own helpers (`--json`, the previews, its errors), as they did inside it.
"""

from __future__ import annotations

import click

from sweet import plugin
from sweet.cli import Failed, _head, _message, _preview, _schema, json_option, print_json

from . import workspace as labs


@plugin.command
@click.command()
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def scan(file: str, as_json: bool):
    """Deep statistical scan of a data file via Pointblank (no TUI).

    Shows per-column statistics: type, missingness, uniqueness, descriptive
    statistics (mean, median, std, quartiles), and sample values. For a text
    column, the statistics are of its values' lengths.

    \b
    Examples:
        sweet scan data.csv
        sweet scan data.parquet --json
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = labs.scan(ws)

    if as_json:
        print_json(result)
    else:
        click.echo(f"  Sheet: {result['name']}")
        click.echo(f"  Shape: {result['shape'][0]:,} rows × {result['shape'][1]} columns")
        click.echo("  Column Profiles:")
        for col in result["columns"]:
            col_name = col.get("colname", "?")
            col_type = col.get("coltype", "?")
            n_missing = col.get("n_missing", 0)
            n_unique = col.get("n_unique", "?")
            mean = col.get("mean")
            median = col.get("median")

            click.echo(f"    {col_name:<20} {col_type:<10} missing={n_missing} unique={n_unique}")
            if mean is not None and col.get("stats_of") == "length":
                low, high = col.get("min"), col.get("max")
                span = f"{low}" if low == high else f"{low}–{high} (mean {mean:.3g})"
                click.echo(f"      {'':20} length {span}")
            elif mean is not None:
                std = col.get("std", "?")
                min_val = col.get("min", "?")
                max_val = col.get("max", "?")
                click.echo(
                    f"      {'':20} mean={mean:.4g}  std={std:.4g}  "
                    f"min={min_val}  max={max_val}  median={median:.4g}"
                    if isinstance(std, (int, float))
                    else f"      {'':20} mean={mean}  min={min_val}  max={max_val}"
                )


@plugin.command
@click.command()
@click.option(
    "--mcp", "protocol", flag_value="mcp", default=True, help="Use MCP protocol (default)"
)
@click.option("--http", "protocol", flag_value="http", help="Use HTTP REST API")
@click.option("--port", type=int, default=8421, help="Port for HTTP mode (default: 8421)")
@click.option("--host", type=str, default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
def serve(protocol: str, port: int, host: str):
    """Start Sweet as a server for AI agents or HTTP clients.

    \b
    Examples:
        sweet serve --mcp
        sweet serve --http
        sweet serve --http --port 9000 --host 0.0.0.0
    """
    import asyncio

    if protocol == "mcp":
        from .mcp import run_mcp_server

        click.echo("Starting Sweet MCP server (stdio)...", err=True)
        asyncio.run(run_mcp_server())
    else:
        from .http_api import run_http_server

        click.echo(f"Starting Sweet HTTP API on {host}:{port}...", err=True)
        run_http_server(host=host, port=port)


# =============================================================================
# Memory commands
# =============================================================================


@plugin.command
@click.group()
def memory():
    """Manage agent memory (preferences, domain rules, run history)."""
    pass


@memory.command("show")
@json_option()
def memory_show(as_json: bool):
    """Show a summary of what the agent remembers.

    \b
    Examples:
        sweet memory show
    """
    from .memory import AgentMemory

    mem = AgentMemory.load()
    info = mem.summary()
    if as_json:
        print_json(info)
        return
    click.echo(f"  Agent Memory ({info['memory_dir']})")
    click.echo(f"    Preferences:  {info['n_preferences']}")
    click.echo(f"    Domain rules: {info['n_domain_rules']}")
    click.echo(
        f"    Run history:  {info['n_run_records']} ({info['n_successful_runs']} successful)"
    )


@memory.command("preferences")
@json_option()
def memory_preferences(as_json: bool):
    """List all stored preferences.

    \b
    Examples:
        sweet memory preferences
    """
    from .memory import AgentMemory

    mem = AgentMemory.load()
    if as_json:
        print_json(dict(sorted(mem.preferences.items())))
        return
    if not mem.preferences:
        click.echo("  No preferences stored.")
        return
    click.echo("  Preferences:")
    for key, value in sorted(mem.preferences.items()):
        click.echo(f"    {key}: {value}")


@memory.command("set")
@click.argument("key")
@click.argument("value")
@json_option()
def memory_set(key: str, value: str, as_json: bool):
    """Set a preference (key-value pair).

    \b
    Examples:
        sweet memory set date_format ISO-8601
        sweet memory set null_handling explicit
    """
    import json as json_mod

    from .memory import AgentMemory

    mem = AgentMemory.load()
    # Try to parse as JSON for booleans, numbers, objects
    try:
        parsed = json_mod.loads(value)
    except (json_mod.JSONDecodeError, ValueError):
        parsed = value
    mem.set_preference(key, parsed)
    mem.save()
    if as_json:
        print_json({"key": key, "value": parsed})
    else:
        click.echo(f"  ✓ Set '{key}' = {parsed}")


@memory.command("rules")
@json_option()
def memory_rules(as_json: bool):
    """List all domain rules.

    \b
    Examples:
        sweet memory rules
    """
    from .memory import AgentMemory

    mem = AgentMemory.load()
    rules = mem.list_rules()
    if as_json:
        print_json(rules)
        return
    if not rules:
        click.echo("  No domain rules stored.")
        return
    click.echo("  Domain Rules:")
    for rule in rules:
        name = rule.pop("name")
        click.echo(f"    {name}: {rule}")


@memory.command("history")
@click.option("--limit", "-n", default=10, help="Number of records to show")
@json_option()
def memory_history(limit: int, as_json: bool):
    """Show recent agent run history.

    \b
    Examples:
        sweet memory history
        sweet memory history -n 20
    """
    from .memory import AgentMemory

    mem = AgentMemory.load()
    recent = mem.run_history[-limit:]
    if as_json:
        print_json([record.to_dict() for record in reversed(recent)])
        return
    if not recent:
        click.echo("  No run history recorded.")
        return
    click.echo(f"  Recent runs (last {len(recent)}):")
    for record in reversed(recent):
        icon = "✓" if record.success else "✗"
        recipe_info = f" ({record.recipe_name})" if record.recipe_name else ""
        click.echo(
            f"    {icon} {record.timestamp[:19]}{recipe_info} "
            f"— {record.n_passed} passed, {record.n_failed} failed "
            f"[{record.duration_s:.2f}s]"
        )


@memory.command("clear")
@click.option("--confirm", is_flag=True, help="Skip confirmation prompt")
@json_option()
def memory_clear(confirm: bool, as_json: bool):
    """Clear all agent memory.

    \b
    Examples:
        sweet memory clear --confirm
    """
    from .memory import AgentMemory

    if not confirm:
        click.confirm("  Clear all agent memory? This cannot be undone", abort=True)
    mem = AgentMemory.load()
    mem.preferences = {}
    mem.domain_rules = {}
    mem.run_history = []
    mem.save()
    if as_json:
        print_json({"cleared": True})
    else:
        click.echo("  ✓ Agent memory cleared.")


@memory.command("patterns")
@click.option("--limit", "-n", type=int, default=10, help="Number of patterns to show")
@json_option()
def memory_patterns(limit: int, as_json: bool):
    """Show learned usage patterns.

    \b
    Examples:
        sweet memory patterns
        sweet memory patterns -n 20
    """
    from .patterns import PatternStore

    store = PatternStore()
    info = store.summary()
    top = store.top_patterns(limit)
    if as_json:
        print_json(info | {"top": top})
        return

    click.echo(f"  Learned Patterns ({info['total_patterns']} total, "
               f"{info['actionable_patterns']} actionable)")

    if info["kinds"]:
        click.echo("  By kind:")
        for kind, count in info["kinds"].items():
            click.echo(f"    {kind}: {count}")

    if top:
        click.echo("  Top patterns:")
        for p in top:
            click.echo(f"    [{p['kind']}] {p['trigger']} → {p['action']} (×{p['count']})")
    elif not info["total_patterns"]:
        click.echo("  No patterns learned yet. Use Sweet to build up your knowledge base.")


@memory.command("forget")
@click.option("--kind", "-k", type=str, default=None, help="Pattern kind to forget")
@click.option("--trigger", "-t", type=str, default=None, help="Pattern trigger to forget")
@click.option("--all", "forget_all", is_flag=True, help="Forget all patterns")
@click.option("--confirm", is_flag=True, help="Skip confirmation prompt")
@json_option()
def memory_forget(kind: str | None, trigger: str | None, forget_all: bool, confirm: bool, as_json: bool):
    """Forget learned usage patterns.

    \b
    Examples:
        sweet memory forget --all --confirm
        sweet memory forget --kind cast
        sweet memory forget --trigger "dtype:Utf8"
    """
    from .patterns import PatternStore

    if forget_all:
        kind = None
        trigger = None

    if not confirm:
        msg = "  Forget"
        if kind:
            msg += f" kind='{kind}'"
        if trigger:
            msg += f" trigger='{trigger}'"
        if forget_all:
            msg = "  Forget ALL patterns?"
        click.confirm(f"{msg}? This cannot be undone", abort=True)

    store = PatternStore()
    removed = store.forget(kind=kind, trigger=trigger)
    if as_json:
        print_json({"removed": removed})
    else:
        click.echo(f"  ✓ Removed {removed} pattern(s).")


# =============================================================================
# Pipeline commands
# =============================================================================


@plugin.command
@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--stages",
    "-s",
    multiple=True,
    help="Stages to run (ingestion, quality, transform, export). Repeatable.",
)
@click.option("--no-validate", is_flag=True, help="Disable validation between transform steps.")
@json_option()
def pipeline(file: str, stages: tuple[str, ...], no_validate: bool, as_json: bool):
    """Run a multi-agent pipeline on a data file.

    Without --stages, runs the standard pipeline:
    ingest → quality → transform → export.

    \b
    Examples:
        sweet pipeline data.csv
        sweet pipeline data.csv -s ingestion -s quality
        sweet pipeline data.csv --no-validate
    """
    from .pipeline import (
        ExportAgent,
        IngestionAgent,
        Pipeline,
        QualityAgent,
        TransformAgent,
    )
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    if stages:
        agent_map = {
            "ingestion": IngestionAgent,
            "quality": QualityAgent,
            "transform": TransformAgent,
            "export": ExportAgent,
        }
        pipe = Pipeline(workspace=ws)
        for stage_name in stages:
            agent_cls = agent_map.get(stage_name)
            if agent_cls is None:
                raise click.BadParameter(
                    f"no stage '{stage_name}' (there are {', '.join(agent_map)})",
                    param_hint="'--stages'",
                )
            kwargs = {}
            if stage_name == "transform":
                kwargs["validate_between_steps"] = not no_validate
            pipe.add_stage(stage_name, agent_cls(ws, **kwargs))
    else:
        pipe = Pipeline.standard(ws, validate=not no_validate)

    result = pipe.run()

    if as_json:
        print_json(result.to_dict())
    else:
        _print_stages(result)
    if not result.success:
        raise SystemExit(1)


def _print_stages(result) -> None:
    icon = "✓" if result.success else "✗"
    click.echo(f"  {icon} {result.summary} ({result.total_duration_s:.2f}s)")

    for stage_info in result.stages:
        s_icon = "✓" if stage_info["success"] else "✗"
        click.echo(
            f"    {s_icon} [{stage_info['domain']}] {stage_info['name']}: "
            f"{stage_info['n_passed']} passed, {stage_info['n_failed']} failed, "
            f"{stage_info['n_rolled_back']} rolled back"
        )


# =============================================================================
# Semantic understanding commands
# =============================================================================


@plugin.command
@click.command(name="semantic-types")
@click.argument("file", type=click.Path(exists=True))
@click.option("--min-confidence", "-c", default=0.4, type=float, help="Minimum confidence threshold")
@json_option(legacy="flag")
def semantic_types(file: str, min_confidence: float, as_json: bool):
    """Infer semantic types for columns in a dataset.

    \b
    Examples:
        sweet semantic-types sales.csv
        sweet semantic-types data.parquet --min-confidence 0.7
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    results = labs.semantic_types(ws, min_confidence=min_confidence)

    if as_json:
        print_json(results)
    else:
        click.echo(f"  Semantic types for: {file}")
        click.echo(f"  {'Column':<25} {'Type':<15} {'Confidence':<12} Reasoning")
        click.echo(f"  {'─' * 25} {'─' * 15} {'─' * 12} {'─' * 30}")
        for r in results:
            conf = f"{r['confidence']:.0%}"
            click.echo(f"  {r['column']:<25} {r['semantic_type']:<15} {conf:<12} {r['reasoning']}")


@plugin.command
@click.command(name="discover-joins")
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--min-confidence", "-c", default=0.6, type=float, help="Minimum confidence threshold")
@click.option("--min-overlap", "-o", default=0.3, type=float, help="Minimum value overlap ratio")
@json_option(legacy="flag")
def discover_joins(files: tuple[str, ...], min_confidence: float, min_overlap: float, as_json: bool):
    """Discover potential joins across multiple datasets.

    \b
    Examples:
        sweet discover-joins orders.csv customers.csv
        sweet discover-joins *.csv --min-overlap 0.5
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    for f in files:
        ws.load(f)
    results = labs.discover_joins(ws, min_confidence=min_confidence, min_overlap=min_overlap)

    if as_json:
        print_json(results)
    elif not results:
        click.echo("  No join relationships discovered.")
    else:
        click.echo(f"  Discovered joins ({len(results)}):")
        for i, r in enumerate(results, 1):
            click.echo(f"  {i}. {r['description']}")
            click.echo(f"     Confidence: {r['confidence']:.0%} | Overlap: {r['overlap_ratio']:.0%}")


# =============================================================================
# Data synthesis & augmentation commands
# =============================================================================


@plugin.command
@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--rows", "-n", default=1000, type=int, help="Number of rows to generate")
@click.option("--seed", "-s", default=None, type=int, help="Random seed for reproducibility")
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@json_option()
def synthesize(file: str, rows: int, seed: int | None, output: str | None, as_json: bool):
    """Generate synthetic data matching a dataset's schema and profile.

    \b
    Examples:
        sweet synthesize customers.csv -n 5000 -o fake_customers.csv
        sweet synthesize data.parquet --rows 10000 --seed 42
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    labs.synthesize(ws, rows=rows, seed=seed)

    if output:
        ws.export(output)
    if as_json:
        print_json(_made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Generated {rows:,} synthetic rows → {output}")
    else:
        click.echo(f"  ✓ Generated {rows:,} synthetic rows from {file}")
        click.echo(_preview(ws.df, 5))


def _made(df, output: str | None, show: int = 5) -> dict:
    """What a command that makes data made, for --json: its shape, schema, and first rows
    (none, if it was written to `output`)."""
    return {
        "rows": df.height, "columns": df.width, "schema": _schema(df), "output": output,
        "head": [] if output else _head(df, show),
    }  # fmt: skip


@plugin.command
@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("column")
@click.option(
    "--method", "-m", default="median",
    type=click.Choice(["mean", "median", "mode", "forward", "backward", "zero", "interpolate"]),
    help="Imputation strategy",
)
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@json_option()
def impute(file: str, column: str, method: str, output: str | None, as_json: bool):
    """Fill missing values in a column.

    \b
    Examples:
        sweet impute sales.csv revenue --method mean -o filled.csv
        sweet impute data.csv name --method mode
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    before_nulls = ws.df[column].null_count()
    labs.impute(ws, column, method=method)
    after_nulls = ws.df[column].null_count()

    if output:
        ws.export(output)
    if as_json:
        print_json(
            {"column": column, "method": method, "nulls_before": before_nulls,
             "nulls_after": after_nulls} | _made(ws.df, output)
        )  # fmt: skip
    else:
        to = f" → {output}" if output else ""
        click.echo(f"  ✓ Imputed '{column}' ({method}): {before_nulls} → {after_nulls} nulls{to}")


@plugin.command
@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("kind", type=click.Choice(["fill_rate", "row_hash", "row_number"]))
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@json_option()
def augment(file: str, kind: str, output: str | None, as_json: bool):
    """Add a derived column to a dataset.

    \b
    Examples:
        sweet augment data.csv fill_rate -o enriched.csv
        sweet augment data.csv row_hash
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    labs.augment(ws, kind)

    col_name = f"_{kind}"
    if output:
        ws.export(output)
    if as_json:
        print_json({"column": col_name} | _made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Added '{col_name}' column → {output}")
    else:
        click.echo(f"  ✓ Added '{col_name}' column ({ws.df.height:,} rows × {ws.df.width} columns)")
        click.echo(_preview(ws.df, 5))


# =============================================================================
# Conventions commands
# =============================================================================


@plugin.command
@click.group()
def conventions():
    """Manage team conventions (.sweet/conventions.yaml)."""


@conventions.command(name="init")
@click.option("--path", "-p", default=".sweet/conventions.yaml", help="Output path")
@json_option()
def conventions_init(path: str, as_json: bool):
    """Create a starter conventions.yaml file.

    \b
    Examples:
        sweet conventions init
        sweet conventions init -p custom/path.yaml
    """
    from pathlib import Path

    from .conventions import generate_default_yaml

    p = Path(path)
    if p.exists():
        raise Failed(f"File already exists: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(generate_default_yaml())
    if as_json:
        print_json({"created": str(p)})
        return
    click.echo(f"  ✓ Created conventions file: {p}")
    click.echo("    Edit this file to define your team's standards.")


@conventions.command(name="check")
@click.argument("file", type=click.Path(exists=True))
@click.option("--conventions-file", "-c", default=None, type=click.Path(exists=True), help="Path to conventions.yaml")
@json_option(legacy="flag")
def conventions_check(file: str, conventions_file: str | None, as_json: bool):
    """Validate a dataset against team conventions.

    \b
    Examples:
        sweet conventions check data.csv
        sweet conventions check data.csv -c .sweet/conventions.yaml
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    labs.load_conventions(ws, conventions_file)
    violations = labs.check_conventions(ws)
    errors = [v for v in violations if v["severity"] == "error"]

    if as_json:
        print_json(violations)
    elif not violations:
        click.echo(f"  ✓ {file} passes all conventions.")
    else:
        warnings = [v for v in violations if v["severity"] == "warning"]
        click.echo(f"  Conventions check: {file}: {len(errors)} error(s), {len(warnings)} warning(s)")
        for v in violations:
            icon = "✗" if v["severity"] == "error" else "⚠"
            click.echo(f"  {icon} [{v['rule']}] {v['message']}")
    if errors:
        raise SystemExit(1)


@conventions.command(name="show")
@click.option("--conventions-file", "-c", default=None, type=click.Path(exists=True), help="Path to conventions.yaml")
@json_option()
def conventions_show(conventions_file: str | None, as_json: bool):
    """Show the active conventions.

    \b
    Examples:
        sweet conventions show
        sweet conventions show -c path/to/conventions.yaml
    """
    from dataclasses import asdict
    from pathlib import Path

    from .conventions import find_conventions_file, load_conventions

    path = Path(conventions_file) if conventions_file else find_conventions_file()
    if path is None:
        if as_json:
            print_json({"path": None})
            return
        click.echo("  No .sweet/conventions.yaml found.")
        click.echo("  Run 'sweet conventions init' to create one.")
        return

    conv = load_conventions(path)
    if as_json:
        print_json({"path": str(path)} | asdict(conv))
        return
    click.echo(f"  Conventions: {path}")
    if conv.naming.columns or conv.naming.sheets:
        click.echo("  Naming:")
        if conv.naming.columns:
            click.echo(f"    Columns: {conv.naming.columns}")
        if conv.naming.sheets:
            click.echo(f"    Sheets: {conv.naming.sheets}")
    if conv.quality.max_null_pct < 100.0 or conv.quality.require_unique or conv.quality.banned_values:
        click.echo("  Quality:")
        if conv.quality.max_null_pct < 100.0:
            click.echo(f"    Max null %: {conv.quality.max_null_pct}")
        if conv.quality.require_unique:
            click.echo(f"    Require unique: {conv.quality.require_unique}")
        if conv.quality.banned_values:
            click.echo(f"    Banned values: {conv.quality.banned_values}")


# =============================================================================
# Natural language transform commands
# =============================================================================


@plugin.command
@click.command(name="nl")
@click.argument("file", type=click.Path(exists=True))
@click.argument("text")
@click.option("--dry-run", is_flag=True, help="Show the expression without applying it")
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@json_option()
def nl_transform(file: str, text: str, dry_run: bool, output: str | None, as_json: bool):
    """Apply a natural language transform to a dataset.

    \b
    Examples:
        sweet nl data.csv "filter rows where price greater than 100"
        sweet nl data.csv "sort by name descending" -o sorted.csv
        sweet nl data.csv "rename column old_name to new_name" --dry-run
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    if dry_run:
        result = labs.nl_translate(ws, text)
        if result is None:
            raise Failed("Could not translate to a Polars expression.")
        if as_json:
            print_json(result)
            return
        click.echo(f"  Translation (confidence: {result['confidence']:.0%}):")
        click.echo(f"    {result['expression']}")
        click.echo(f"    Operation: {result['operation']}")
        return
    labs.nl_transform(ws, text)
    if output:
        ws.export(output)
    if as_json:
        print_json({"text": text} | _made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Applied → {output} ({ws.df.height:,} rows)")
    else:
        click.echo(f"  ✓ Applied: {text}")
        click.echo(f"    Result: {ws.df.height:,} rows × {ws.df.width} columns")


@plugin.command
@click.command(name="nl-pipeline")
@click.argument("file", type=click.Path(exists=True))
@click.argument("text")
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@json_option()
def nl_pipeline(file: str, text: str, output: str | None, as_json: bool):
    """Apply multiple natural language transforms (separated by 'then' or ';').

    \b
    Examples:
        sweet nl-pipeline data.csv "filter price > 10; then sort by name"
        sweet nl-pipeline sales.csv "keep rows where country is US then sort by revenue descending"
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    labs.nl_pipeline(ws, text)

    if output:
        ws.export(output)
    if as_json:
        print_json({"text": text} | _made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Pipeline applied → {output} ({ws.df.height:,} rows)")
    else:
        click.echo(f"  ✓ Pipeline applied: {ws.df.height:,} rows × {ws.df.width} columns")


# =============================================================================
# Anomaly explanation commands
# =============================================================================


@plugin.command
@click.command(name="anomalies")
@click.argument("file", type=click.Path(exists=True))
@click.option("--z-threshold", default=3.0, type=float, help="Z-score threshold for outliers")
@json_option()
def anomalies_cmd(file: str, z_threshold: float, as_json: bool):
    """Detect and explain anomalies in a dataset.

    \b
    Examples:
        sweet anomalies data.csv
        sweet anomalies data.csv --z-threshold 2.5
        sweet anomalies data.csv --json
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    results = labs.explain_anomalies(ws, z_threshold=z_threshold)

    if as_json:
        print_json(results)
    elif not results:
        click.echo("  ✓ No anomalies detected.")
    else:
        click.echo(f"  Found {len(results)} anomaly/anomalies:")
        for i, a in enumerate(results, 1):
            sev_icon = {"low": "○", "medium": "◑", "high": "●"}.get(a["severity"], "?")
            click.echo(f"  {i}. [{sev_icon} {a['severity']}] {a['description']}")
            if a.get("explanation"):
                click.echo(f"     → {a['explanation']}")


# =============================================================================
# Cross-dataset intelligence commands
# =============================================================================


@plugin.command
@click.command(name="relationships")
@click.argument("files", nargs=-1, type=click.Path(exists=True))
@click.option("--min-match", default=0.5, type=float, help="Minimum match rate (0.0-1.0)")
@json_option()
def relationships_cmd(files: tuple[str, ...], min_match: float, as_json: bool):
    """Discover relationships between multiple datasets.

    \b
    Examples:
        sweet relationships orders.csv customers.csv
        sweet relationships *.csv --min-match 0.7
    """
    from sweet.core.workspace import Workspace

    if len(files) < 2:
        raise click.UsageError("Need at least 2 files to discover relationships.")

    ws = Workspace()
    for f in files:
        ws.load(f)

    results = labs.discover_relationships(ws, min_match_rate=min_match)

    if as_json:
        print_json(results)
    elif not results:
        click.echo("  No relationships discovered between the loaded datasets.")
    else:
        click.echo(f"  Discovered {len(results)} relationship(s):")
        for i, r in enumerate(results, 1):
            click.echo(f"  {i}. {r['description']}")
            click.echo(f"     Match rate: {r['match_rate']:.0%} | Confidence: {r['confidence']:.0%}")


@plugin.command
@click.command(name="auto-join")
@click.argument("left_file", type=click.Path(exists=True))
@click.argument("right_file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, type=click.Path(), help="Output file path")
@click.option("--join-type", default=None, type=click.Choice(["inner", "left"]), help="Join type")
@click.option("--min-match", default=0.5, type=float, help="Minimum match rate")
@json_option()
def auto_join_cmd(left_file: str, right_file: str, output: str | None, join_type: str | None, min_match: float, as_json: bool):
    """Automatically join two datasets by discovering the best key.

    \b
    Examples:
        sweet auto-join orders.csv customers.csv -o enriched.csv
        sweet auto-join sales.csv products.csv --join-type left
    """
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load(left_file)
    left_name = ws.sheet_names[-1]
    ws.load(right_file)
    right_name = ws.sheet_names[-1]

    labs.auto_join(ws, left_name, right_name, min_match_rate=min_match, join_type=join_type)

    if output:
        ws.export(output)
    if as_json:
        print_json(_made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Auto-joined → {output} ({ws.df.height:,} rows × {ws.df.width} cols)")
    else:
        click.echo(f"  ✓ Auto-joined: {ws.df.height:,} rows × {ws.df.width} columns")


# ---------------------------------------------------------------------------
# recipe commands
# ---------------------------------------------------------------------------


@plugin.command
@click.group()
def recipe():
    """Manage and run reusable data recipes."""


@recipe.command(name="list")
@click.option("--recipe-dir", "-d", default=None, type=click.Path(exists=True), help="Directory with recipe YAML files")
@json_option(legacy="flag")
def recipe_list(recipe_dir: str | None, as_json: bool):
    """List available recipes.

    \b
    Examples:
        sweet recipe list
        sweet recipe list -d ./my-recipes
    """
    from .recipes import list_recipes

    recipes = list_recipes(include_builtin=True, recipe_dir=recipe_dir)

    if as_json:
        print_json(recipes)
        return

    if not recipes:
        click.echo("  No recipes found.")
        return

    click.echo("  Available Recipes:")
    for r in recipes:
        tags_str = f" [{', '.join(r['tags'])}]" if r.get("tags") else ""
        click.echo(f"    {r['name']}{tags_str}")
        click.echo(f"      {r['description']}")
        click.echo(f"      Steps: {r['steps']}  Source: {r['source']}")


@recipe.command(name="run")
@click.argument("name")
@click.argument("file", type=click.Path(exists=True))
@click.option("--param", "-p", multiple=True, help="Parameter as key=value")
@click.option("--output", "-o", default=None, type=click.Path(), help="Output CSV path")
@click.option("--stop-on-error/--no-stop-on-error", default=True, help="Stop at first error")
@json_option(legacy="flag")
def recipe_run(name: str, file: str, param: tuple, output: str | None, stop_on_error: bool, as_json: bool):
    """Run a recipe against a data file.

    \b
    Examples:
        sweet recipe run clean-csv data.csv
        sweet recipe run my-recipe.yaml data.csv -p sample_size=500
        sweet recipe run clean-csv data.csv -o cleaned.csv
    """
    import polars as pl

    from .recipes import BUILTIN_RECIPES, execute_recipe, load_recipe

    # Parse params
    params: dict = {}
    for p in param:
        if "=" in p:
            k, v = p.split("=", 1)
            # Try to parse as int/float
            try:
                params[k] = int(v)
            except ValueError:
                try:
                    params[k] = float(v)
                except ValueError:
                    params[k] = v
        else:
            raise click.BadParameter(f"{p} isn't key=value", param_hint="'--param'")

    # Load recipe
    try:
        if name in BUILTIN_RECIPES:
            recipe_obj = BUILTIN_RECIPES[name]
        else:
            recipe_obj = load_recipe(name)
    except Exception as e:
        raise Failed(f"Failed to load recipe: {_message(e)}") from e

    # Load data
    try:
        df = pl.read_csv(file)
    except Exception as e:
        raise Failed(f"Failed to read file: {_message(e)}") from e

    # Execute
    result_df, result = execute_recipe(df, recipe_obj, params, stop_on_error=stop_on_error)
    written = output if output and result.success else None
    if written:
        result_df.write_csv(written)

    if as_json:
        print_json(result.to_dict() | {"output": written})
    else:
        click.echo(f"  Recipe: {result.recipe_name}")
        click.echo(f"  Status: {'✓ Success' if result.success else '✗ Failed'}")
        click.echo(f"  Steps:  {result.steps_completed}/{result.total_steps} completed")
        for sr in result.step_results:
            icon = "✓" if sr.success else "✗"
            click.echo(f"    {icon} [{sr.action}] {sr.message}")
            if sr.rows_before != sr.rows_after:
                click.echo(f"      Rows: {sr.rows_before} → {sr.rows_after}")
        if result.error:
            click.echo(f"  Error: {result.error}")
        if written:
            click.echo(f"  → {written}")

    if not result.success:
        raise SystemExit(1)
