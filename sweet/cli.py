import functools
import json
import os
import sys
from pathlib import Path

import click


class Failed(click.ClickException):
    """The command couldn't do what it was asked (its input wouldn't read, say).

    Every command exits with 0 when it did its job, 1 when it ran and found something
    (differences, failed checks), and 2 when it couldn't run, as for click's usage errors.
    """

    exit_code = 2


def _message(error: BaseException) -> str:
    """An error's first paragraph (Polars follows it with the query plan)."""
    text = str(error).strip().split("\n\n")[0].strip()
    return text or type(error).__name__


def json_option(legacy: str | None = None):
    """`--json`: print the result as one JSON document, for scripts and agents.

    `legacy` keeps an older spelling working, unlisted: "format" for `--format json`,
    "flag" for `--json-output`.
    """

    def decorate(command):
        @functools.wraps(command)
        def run(*args, as_json=False, legacy_json=None, **kwargs):
            return command(*args, as_json=as_json or legacy_json in (True, "json"), **kwargs)

        run = click.option("--json", "as_json", is_flag=True, help="Print the result as JSON")(run)
        if legacy == "format":
            choice = click.Choice(["text", "json"])
            run = click.option("--format", "legacy_json", type=choice, hidden=True)(run)
        elif legacy == "flag":
            run = click.option("--json-output", "legacy_json", is_flag=True, hidden=True)(run)
        return run

    return decorate


def json_text(data) -> str:
    from .core.stats import jsonable

    return json.dumps(jsonable(data), indent=2, ensure_ascii=False)


def print_json(data) -> None:
    click.echo(json_text(data))


def _preview(frame, show: int, total: int | None = None) -> str:
    """A frame's first `show` rows as a text table, under its columns' names and types (of
    `total` rows, when `frame` is only the first of them)."""
    from .core.text_table import draw

    return draw(frame.head(show), total=frame.height if total is None else total)


def _head(frame, show: int) -> list[dict]:
    return frame.head(show).to_dicts()


def _schema(frame) -> list[dict[str, str]]:
    return [{"name": name, "type": str(dtype)} for name, dtype in frame.schema.items()]


def _finish(frame, output_path: str | None, output_format: str | None, show: int):
    """Write the whole of `frame` to `output_path`, or (with none) take its first `show` rows
    to preview, and return its row count and those rows.

    A lazy frame isn't collected to be previewed: its rows are counted, and only the first
    ones are read.
    """
    import polars as pl

    if output_path is None and hasattr(frame, "collect"):
        rows = frame.select(pl.len()).collect(engine="streaming").item()
        return rows, frame.head(show).collect()
    df = frame.collect(engine="streaming") if hasattr(frame, "collect") else frame
    if output_path:
        _write_output(df, output_path, output_format)
    return df.height, df.head(show)


def _saves_table(output_path: str | None, output_format: str | None, table_steps: list) -> bool:
    """Whether -o is for the table (.html, .docx, ...: .xlsx only with table steps) rather
    than the data. --to says it's the data."""
    from .core.table_steps import is_table_path

    if not output_path or output_path == "-" or output_format:
        return False
    return is_table_path(output_path, bool(table_steps))


def _finish_table(frame, steps: list, output_path: str | None, show: int):
    """Make the steps' table of `frame`: of all its rows, saved at `output_path`, or (with
    none) of its first `show`, drawn in text. Return its row count, those rows, the text
    (None when saved), and what to say if it's long for a presentation table."""
    from .core.renderers import save_table, table_text
    from .core.table_steps import build_table, check_table, table_warning
    from .core.text_table import output_width, use_color

    if output_path is None:
        rows, first = _finish(frame, None, None, show)
        df = first
    else:
        df = frame.collect(engine="streaming") if hasattr(frame, "collect") else frame
        rows, first = df.height, df.head(show)
    try:
        table = build_table(df, steps)
        if output_path:
            save_table(table, output_path)
            text = None
        else:
            text = table_text(table, width=output_width(), color=use_color())
    except Exception:
        check_table(first, steps)  # (Which names the step it fails at, if one does)
        raise
    return rows, first, text, table_warning(rows)


def _saves_plot(output_path: str | None, output_format: str | None) -> bool:
    """Whether -o is a plot's file (.png, .svg, .pdf, .html, or .txt). --to says it's the
    data."""
    from .core.renderers import is_plot_path

    if not output_path or output_path == "-" or output_format:
        return False
    return is_plot_path(output_path)


def _plot_text(figure) -> str:
    """A plot drawn in braille, to fit the terminal."""
    from .core.plots import braille
    from .core.text_table import output_width

    width = min(output_width(), 100)
    return braille(figure, width=width, height=min(max(round(width * 0.3), 12), 30))


def _write_output(df, output_path: str, output_format: str | None) -> None:
    """Write `df` to `output_path` (its format from its extension, or `output_format`), or for
    "-" to stdout, as CSV unless `output_format` says otherwise."""
    import io

    from .core.io import WRITERS, write_file

    if output_path != "-":
        write_file(df, output_path, output_format)
        return
    name = (output_format or "csv").lower()
    if name not in WRITERS:
        raise ValueError(f"Unsupported file format: {name}")
    buffer = io.BytesIO()
    WRITERS.get(name).write(df, buffer)
    sys.stdout.flush()
    sys.stdout.buffer.write(buffer.getvalue())
    sys.stdout.buffer.flush()


def output_options(func):
    """`-o`/`--output` and `--to`, for a command that writes its result."""
    func = click.option(
        "--to",
        "output_format",
        help="Write in this format (csv, parquet, json, ndjson, ipc, or excel) instead of "
        "the one -o's extension says",
    )(func)
    return click.option(
        "--output",
        "-o",
        "output_path",
        help="Write the result here (format from extension), or to stdout with - (as CSV, "
        "unless --to says otherwise). A table's extension (.html, .png, .pdf, .docx, .pptx, "
        ".rtf, .typ, .tex, .svg, .txt, or .xlsx with table steps) saves the table",
    )(func)


class SweetGroup(click.Group):
    """A command group that also accepts things to open as positional arguments.

    ``sweet data.parquet 'logs/*.csv'`` opens the viewer; ``sweet profile data.csv``
    runs the `profile` subcommand. Arguments are only treated as targets when the
    first positional argument isn't a subcommand name.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        value_options = {
            name
            for param in self.params
            if isinstance(param, click.Option) and not param.is_flag
            for name in param.opts
        }
        positional: list[int] = []
        skip = False
        for i, arg in enumerate(args):
            if skip:
                skip = False
            elif arg in value_options:
                skip = True
            elif arg == "-" or not arg.startswith("-"):
                positional.append(i)
        if positional and args[positional[0]] not in self.commands:
            ctx.meta["sweet_targets"] = [args[i] for i in positional]
            args = [a for i, a in enumerate(args) if i not in positional]
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context):
        """Run the command; an error it didn't expect prints as one line and exits with 2
        (SWEET_DEBUG=1 shows the traceback instead)."""
        try:
            return super().invoke(ctx)
        except Exception as e:
            if _broken_pipe(e):  # (As `| head` closes it: nothing more is wanted)
                _quiet_stdout()
                raise click.exceptions.Exit(0) from None
            if isinstance(e, (click.ClickException, click.exceptions.Exit, click.Abort)):
                raise
            if os.environ.get("SWEET_DEBUG", "") not in ("", "0"):
                raise
            raise Failed(_message(e)) from e


def _broken_pipe(e: BaseException | None) -> bool:
    """Whether `e` (or what caused it) is a write to a pipe its reader closed."""
    while e is not None:
        if isinstance(e, BrokenPipeError):
            return True
        e = e.__cause__ or e.__context__
    return False


def _quiet_stdout() -> None:
    """Point stdout at /dev/null, so what's still buffered for the closed pipe doesn't
    raise again as Python exits."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError):
        pass


def _reattach_tty() -> None:
    try:
        tty_fd = os.open("/dev/tty", os.O_RDONLY)
        os.dup2(tty_fd, 0)
        os.close(tty_fd)
    except OSError:
        pass


def _read_piped_stdin() -> bytes | None:
    """Read piped stdin (if any), then reattach stdin to the terminal for the TUI."""
    if sys.stdin.isatty():
        return None
    data = sys.stdin.buffer.read()
    _reattach_tty()
    return data if data.strip() else None


def _check_rules_file(path: str) -> None:
    """Raise a usage error if there are no rules to read in the file at `path` (before the
    viewer starts, rather than in it)."""
    from .core.rules import load_rules_from_file

    try:
        found = load_rules_from_file(path)
    except Exception as e:  # (It isn't YAML, or a rule in it isn't one)
        raise click.BadParameter(_message(e), param_hint="'--rules'") from e
    if not found:
        raise click.BadParameter(f"{path} has no rules", param_hint="'--rules'")


def _keep_piped_stdin() -> int | None:
    """For following stdin: keep the pipe open on a new descriptor, reattach the terminal."""
    if sys.stdin.isatty():
        return None
    pipe_fd = os.dup(0)
    _reattach_tty()
    return pipe_fd


@click.group(cls=SweetGroup, invoke_without_command=True)
# (By the name on PyPI: a distribution called `sweet` could be another project)
@click.version_option(package_name="sweet-data")
@click.option("--file", "-f", type=str, help="Data to open (same as a positional TARGET)")
@click.option(
    "--db", type=str, help="Database to open (e.g. postgres://user:pass@host:5432/db, or a file)"
)
@click.option(
    "--lazy/--eager",
    default=None,
    help="Force lazy scanning or in-memory loading (default: lazy for large or remote data)",
)
@click.option("--session", "session_name", help="Name for the live session agents attach to")
@click.option("--no-session", is_flag=True, help="Don't let agents attach to this viewer")
@click.option("--mask-pii", is_flag=True, help="Mask detected personal data from agents")
@click.option(
    "--follow", "-F", is_flag=True, help="Follow targets live (growing files, or stdin) as rows arrive"
)
@click.option(
    "--rules",
    "-r",
    "rules_file",
    type=click.Path(exists=True, dir_okay=False),
    help="Check the sheets against data quality rules from a YAML file (V shows them)",
)
@click.pass_context
def main(
    ctx,
    file: str | None,
    db: str | None,
    lazy: bool | None,
    session_name: str | None,
    no_session: bool,
    mask_pii: bool,
    follow: bool,
    rules_file: str | None,
):
    """Sweet: look at, understand, and reshape data in your terminal.

    Open files, globs, directories, URLs, databases, or stdin in the viewer (see the
    examples), or run a subcommand. Each subcommand takes --json, and exits 0 when it
    did its job, 1 when it found something (a failed check, changes, a step that
    failed), and 2 when it couldn't run. Set SWEET_DEBUG=1 to see the traceback of an
    error.

    \b
    Examples:
        sweet data.parquet
        sweet 'logs/2026-*.csv' customers.xlsx
        sweet s3://bucket/events/
        sweet shop.duckdb app.sqlite postgres://user:pass@host/db
        sweet orders.csv --rules rules.yaml
        cat data.csv | sweet
    """
    # If a subcommand is invoked, don't run the TUI
    if ctx.invoked_subcommand is not None:
        return
    if rules_file:
        _check_rules_file(rules_file)

    targets = list(ctx.meta.get("sweet_targets", []))
    if file:
        targets.insert(0, file)
    if db:
        targets.append(db)

    try:
        stdin_data, stdin_fd = None, None
        if follow and (not targets or "-" in targets):
            stdin_fd = _keep_piped_stdin()
            if stdin_fd is not None and not targets:
                targets = ["-"]
        else:
            stdin_data = _read_piped_stdin()
            if stdin_data is not None and not targets:
                targets = ["-"]

        from .ui.viewer import run_viewer

        run_viewer(
            targets,
            stdin_data=stdin_data,
            lazy=lazy,
            session=None if no_session else (session_name or ""),
            mask_pii=mask_pii or os.environ.get("SWEET_MASK_PII", "") not in ("", "0"),
            follow=follow,
            stdin_fd=stdin_fd,
            rules=rules_file,
        )
    except KeyboardInterrupt:
        click.echo("\nGoodbye!")


@main.command(name="mcp")
@click.option("--attach", "attach", help="Attach to the running session with this name")
@click.option("--headless", is_flag=True, help="Don't attach to a viewer; work in a private session")
@click.option("--launch", "launch", multiple=True, help="Open a viewer on this data in a pane beside the agent (Rex, tmux, Zellij, WezTerm, kitty, or iTerm2), then attach")
@click.option("--labs", is_flag=True, help="Also expose the older, larger tool set (headless only)")
@click.option("--client", "client_name", default="mcp", help="Name agents appear under (agent:NAME)")
@click.option("--mode", "mode", type=click.Choice(["read-only", "propose", "auto"]), help="The agent's mode while headless (default: auto, or .sweet/policy.yaml's); a viewer's own mode applies once attached")
def mcp_cmd(attach: str | None, headless: bool, launch: tuple[str, ...], labs: bool, client_name: str, mode: str | None):
    """Run Sweet's MCP server for AI agents (stdio).

    By default, attaches to the most recently started viewer so the person sees
    every change and approves proposals. With none running, it works headless and
    attaches to the first viewer the person opens (until the agent opens data itself).

    Headless, with nobody to accept proposals, the agent's steps apply directly
    (auto mode; each is still undoable). .sweet/policy.yaml, read as the viewer
    reads it, can set masks and a mode, and --mode overrides its mode.

    \b
    Examples:
        sweet mcp
        sweet mcp --attach demo                # the viewer session named demo
        sweet mcp --launch sales.parquet       # a viewer in a pane beside the agent
        sweet mcp --headless --mode propose
    """
    import asyncio

    try:
        from .session.mcp import serve
    except ImportError as e:
        raise Failed(
            f"The MCP server needs the 'mcp' package ({e}). Install it with: pip install 'sweet-data[mcp]'"
        ) from e

    asyncio.run(
        serve(
            attach=attach,
            headless=headless,
            launch=list(launch) if launch else None,
            labs=labs,
            client_name=client_name,
            mode=mode,
        )
    )


@main.command(name="sessions")
@json_option()
def sessions_cmd(as_json: bool):
    """List running viewer sessions that agents can attach to."""
    from .session import list_sessions

    found = list_sessions()
    if as_json:
        keys = ("name", "pid", "cwd", "title", "started")  # (Not the socket or its token)
        print_json([{key: getattr(info, key) for key in keys} for info in found])
        return
    if not found:
        click.echo("  No running sessions. Start one with `sweet <data>`.")
        return
    for info in found:
        click.echo(f"  {info.name:<20} pid {info.pid:<7} {info.cwd}  {info.title}")


@main.command(name="new")
@click.argument("columns", nargs=-1)
@click.option("--csv", "csv_text", help="The table as CSV (or tab-separated) text; - reads it from stdin")
@click.option("--row", "-r", "rows", multiple=True, help="A row of comma-separated values, in the order of COLUMNS (repeatable)")
@click.option("--no-header", is_flag=True, help="The CSV's first line is data (COLUMNS name its columns)")
@click.option("--name", "-n", default="untitled", show_default=True, help="Sheet name")
@click.option("--output", "-o", "output_path", help="Write the table to this file instead of opening it")
@click.option("--session", "session_name", help="Name for the live session agents attach to")
@click.option("--no-session", is_flag=True, help="Don't let agents attach to this viewer")
@json_option()
def new_cmd(
    columns: tuple[str, ...],
    csv_text: str | None,
    rows: tuple[str, ...],
    no_header: bool,
    name: str,
    output_path: str | None,
    session_name: str | None,
    no_session: bool,
    as_json: bool,
):
    """Make a sheet: from column names (and types), rows, or a CSV snippet.

    From CSV text, its first line names the columns, and COLUMNS can type them.
    Types are String, Int64, Float64, Boolean, Date, Datetime, and Time; columns
    without one are read as numbers, true/false, or dates where all their values are.
    The sheet's pipeline keeps its data, so p saves it and `sweet run` replays it.

    \b
    Examples:
        # A table to type into, or one with rows
        sweet new region "revenue: Int64" "closed: Date"
        sweet new region revenue -r East,120 -r West,95
        # From CSV text
        sweet new --csv $'region,revenue\\nEast,120\\nWest,95'
        pbpaste | sweet new --csv - "revenue: Float64"
        # Written to a file instead of opened
        sweet new region revenue -r East,120 -o regions.csv
    """
    from .core.create import make_frame

    if csv_text is not None and rows:
        raise click.UsageError("Give rows (-r) or --csv, not both")
    if csv_text == "-":
        data = _read_piped_stdin()
        if data is None:
            raise click.UsageError("--csv - reads CSV text piped in: pipe some in, or give it inline")
        csv_text = data.decode("utf-8-sig")
    if rows and not columns:
        raise click.UsageError("Rows (-r) need COLUMNS to name them, like: sweet new region revenue -r East,120")
    if as_json and not output_path:
        raise click.UsageError("--json reports the table written with -o: give -o too")
    try:
        if rows:
            frame = make_frame(csv="\n".join(rows), columns=list(columns), header=False)
        elif csv_text is not None:
            frame = make_frame(csv=csv_text, columns=list(columns) or None, header=not no_header)
        else:
            frame = make_frame(columns=list(columns)) if columns else None
    except ValueError as e:
        raise Failed(str(e)) from e

    if output_path:
        from .core.io import write_file

        if frame is None:
            raise click.UsageError("Name the columns (or give rows or --csv) to write a table")
        try:
            write_file(frame, output_path)
        except Exception as e:
            raise Failed(f"Couldn't write {output_path}: {_message(e)}") from e
        if as_json:
            print_json(
                {"output": output_path, "rows": frame.height, "columns": frame.width,
                 "schema": _schema(frame)}
            )  # fmt: skip
            return
        types = ", ".join(f"{c} {t}" for c, t in frame.schema.items())
        size = f"{frame.height:,} row{'' if frame.height == 1 else 's'} × {frame.width} column{'' if frame.width == 1 else 's'}"
        click.echo(f"Wrote {output_path}: {size} ({types})")
        return

    from .ui.viewer import run_viewer

    try:
        run_viewer(
            [],
            new_sheet=(name, frame),
            session=None if no_session else (session_name or ""),
            mask_pii=os.environ.get("SWEET_MASK_PII", "") not in ("", "0"),
        )
    except KeyboardInterrupt:
        click.echo("\nGoodbye!")


@main.command(name="demo")
@click.argument("lesson", type=click.Path(exists=True, dir_okay=False))
@click.option("--input", "-i", "input_path", help="Play it on this data instead of the lesson's own")
@click.option("--print", "print_only", is_flag=True, help="Print each step's caption instead of opening the viewer")
@click.option("--session", "session_name", help="Name for the live session agents attach to")
@click.option("--no-session", is_flag=True, help="Don't let agents attach to this viewer")
@json_option()
def demo_cmd(
    lesson: str,
    input_path: str | None,
    print_only: bool,
    session_name: str | None,
    no_session: bool,
    as_json: bool,
):
    """Play a demonstration: a pipeline file, a step at a time.

    The viewer opens the lesson's data before its first step. Space shows the
    next step's changes in the grid, under a caption saying what it did (and the
    step's note); backspace takes it back, and Esc leaves the lesson. Or read it
    as text with --print (or JSON with --json), each step's caption run on the data.

    A lesson is any .sweet.yaml pipeline (p saves one in the viewer); a step's
    note: says why it's there. An agent can make one by demonstrating steps in
    the viewer and exporting the pipeline. Printed, a lesson with a step that
    fails exits with 1.

    \b
    Examples:
        sweet demo tidy.sweet.yaml
        sweet demo tidy.sweet.yaml -i signups_2026.csv    # on other data
        sweet demo tidy.sweet.yaml --print
    """
    from .core import lesson as lessons
    from .core.pipeline import Pipeline
    from .core.steps import StepError

    try:
        pipeline = Pipeline.load(lesson)
    except (OSError, StepError, ValueError) as e:
        raise Failed(f"Couldn't read the lesson {lesson}: {_message(e)}") from e
    if not pipeline.active_steps:
        raise Failed(f"The lesson {lesson} has no steps to play")
    if print_only or as_json:
        try:
            frame = lessons.load_input(pipeline, lesson, input_path)
        except StepError as e:
            raise Failed(str(e)) from e
        played = lessons.to_dict(pipeline, frame, lesson=lesson, input=input_path)
        if as_json:
            print_json(played)
        else:
            click.echo(lessons.as_text(played))
        if "failed" in played:
            raise SystemExit(1)
        return

    from .ui.viewer import run_viewer

    try:
        run_viewer(
            [],
            lesson=(pipeline, lesson, input_path),
            session=None if no_session else (session_name or ""),
            mask_pii=os.environ.get("SWEET_MASK_PII", "") not in ("", "0"),
        )
    except KeyboardInterrupt:
        click.echo("\nGoodbye!")


# ---------------------------------------------------------------------------
# Subcommands: Headless operations
# ---------------------------------------------------------------------------


@main.command(name="peek")
@click.argument("target")
@click.option("--rows", "-n", "show", type=click.IntRange(min=0), default=10, show_default=True, help="Rows to show")
@click.option("--columns", "-c", help="Only these columns (comma-separated)")
@click.option("--table", help="For a database, the table or view to peek at")
@click.option("--format", "input_format", help="The input's format (detected by default)")
@click.option("--width", type=click.IntRange(min=20), help="Fit the table to this many characters (default: the terminal's, or 120)")
@click.option("--budget", type=click.IntRange(min=0), default=2000, show_default=True, help="Stay under about this many tokens, showing fewer rows (then columns); 0 for no limit")
@json_option()
def peek_cmd(
    target: str,
    show: int,
    columns: str | None,
    table: str | None,
    input_format: str | None,
    width: int | None,
    budget: int,
    as_json: bool,
):
    """Print a table's columns and first rows as text: a look without the viewer.

    Each column's header has its name, type, share of nulls, and a sparkline of
    its values (over all the rows, as in the viewer), and the first rows follow,
    fitted to the terminal's width. Columns that don't fit are listed below.

    The output stays under --budget tokens (about four bytes each), for an agent
    reading it: with too many rows for that, fewer show, then fewer columns. With
    --json, it gives each column's type, nulls, distinct values (about), range,
    and sparkline, and the first rows (as many as the budget allows).

    \b
    Examples:
        sweet peek orders.csv
        sweet peek shop.duckdb --table orders -n 5
        cat orders.csv | sweet peek -
        sweet peek orders.parquet --json
    """
    import polars as pl

    from .core.sources import open_sources
    from .core.stats import summarize
    from .core.text_table import SPARK_WIDTH, draw, estimate_tokens

    try:
        stdin = sys.stdin.buffer if target == "-" else None
        opened = open_sources(target, format=input_format, table=table, stdin=stdin)
    except (FileNotFoundError, ValueError) as e:
        raise Failed(_message(e)) from e
    if len(opened) > 1:
        names = ", ".join(o.name for o in opened)
        raise click.UsageError(f"{target} has {len(opened)} tables ({names}): pass --table")
    (source,) = opened
    frame = source.frame.lazy()
    if columns:
        wanted = [c.strip() for c in columns.split(",") if c.strip()]
        missing = [c for c in wanted if c not in frame.collect_schema()]
        if missing:
            names = ", ".join(frame.collect_schema().names())
            raise Failed(f"No column {', '.join(missing)} in {target} (it has {names})")
        frame = frame.select(wanted)
    try:
        stats = summarize(frame)
        head = frame.head(show).collect()
        rows = next(iter(stats.values())).count if stats else frame.select(pl.len()).collect().item()
    except pl.exceptions.PolarsError as e:
        raise Failed(f"Couldn't read {target}: {_message(e)}") from e
    label = "stdin" if target == "-" else target
    if source.database is not None:
        label = f"{source.name} in {label}"

    if as_json:
        payload = {
            "source": label,
            "rows": rows,
            "columns": head.width,
            "schema": [
                {
                    "name": name,
                    "type": str(dtype),
                    "nulls": stats[name].null_count,
                    "approx_distinct": stats[name].n_unique,
                    "min": stats[name].min,
                    "max": stats[name].max,
                    "sparkline": stats[name].sparkline(SPARK_WIDTH),
                }
                for name, dtype in head.schema.items()
            ],
            "head": head.to_dicts(),
        }
        text = json_text(payload)
        if budget and estimate_tokens(text) > budget:  # The most rows that fit
            low, high, everything = 0, head.height - 1, payload["head"]
            while low < high:
                middle = (low + high + 1) // 2
                payload["head"] = everything[:middle]
                fits = estimate_tokens(json_text(payload)) <= budget
                low, high = (middle, high) if fits else (low, middle - 1)
            payload["head"] = everything[:low]
            text = json_text(payload)
        click.echo(text)
        return
    count = f"{rows:,} row{'s' * (rows != 1)} × {head.width} column{'s' * (head.width != 1)}"
    click.echo(
        draw(head, total=rows, stats=stats, title=f"{label}: {count}", width=width, budget=budget or None)
    )


@main.command()
@click.argument("source")
@click.option("--name", "-n", type=str, default=None, help="Sheet name.")
@click.option(
    "--format", "fmt", type=str, default=None, help="Force format (csv, parquet, json, etc.)"
)
@click.option("--query", "-q", type=str, default=None, help="SQL query (for database sources).")
@click.option("--table", type=str, default=None, help="Table name (for database sources).")
@click.option("--selector", type=int, default=0, help="Table index (for web pages with multiple tables).")
@click.option("--export", "-e", "export_path", type=click.Path(), help="Export result to file.")
@click.option("--show", type=int, default=5, show_default=True, help="Rows to preview when not exporting")
@json_option()
def load(source: str, name: str | None, fmt: str | None, query: str | None, table: str | None, selector: int, export_path: str | None, show: int, as_json: bool):
    """Load data from a file, URL, database, or web page.

    SOURCE can be a local file path, HTTP(S) URL, database connection string,
    or a web page URL (tables will be extracted).

    \b
    Examples:
        sweet load data.csv
        sweet load https://example.com/data.csv
        sweet load "sqlite:///my.db" --table users
        sweet load "https://en.wikipedia.org/wiki/List_of_countries" --selector 0
        sweet load s3://bucket/path/file.parquet
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(source, name=name, format=fmt, query=query, table=table, selector=selector)
    df = ws.df
    if export_path:
        ws.export(export_path)
    if as_json:
        print_json(
            {"name": ws.current_sheet.name, "rows": df.height, "columns": df.width, "schema": _schema(df),
             "output": export_path, "head": [] if export_path else _head(df, show)}
        )  # fmt: skip
        return
    click.echo(f"  ✓ Loaded: {ws.current_sheet.name} ({df.height:,} rows × {df.width} cols)")
    if export_path:
        click.echo(f"  ✓ Exported to: {export_path}")
    else:
        click.echo(_preview(df, show))


@main.command()
@click.argument("source", type=click.Path(exists=True))
@click.argument("dest")
@click.option(
    "--format", "-f", "fmt", type=str, default=None,
    help="Force export format (csv, parquet, json, tsv, ndjson, ipc)."
)
@click.option("--table", type=str, default=None, help="Table name (for database destinations).")
@click.option(
    "--mode", type=click.Choice(["replace", "append", "fail"]), default="replace",
    help="Write mode for databases."
)
@json_option()
def export(source: str, dest: str, fmt: str | None, table: str | None, mode: str, as_json: bool):
    """Export data to a file, database, or cloud storage.

    Load SOURCE, then export to DEST. DEST can be a file path, cloud URL
    (s3://, gs://), or database connection string.

    \b
    Examples:
        sweet export data.csv output.parquet
        sweet export data.csv s3://bucket/path/data.parquet
        sweet export data.csv "sqlite:///my.db" --table results
        sweet export data.csv output.tsv --format tsv
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(source)
    ws.export(dest, format=fmt, table=table, mode=mode)
    if as_json:
        print_json({"source": source, "output": dest, "rows": ws.shape[0], "columns": ws.shape[1]})
        return
    click.echo(f"  ✓ Exported {ws.shape[0]:,} rows × {ws.shape[1]} cols to: {dest}")


@main.command()
@click.argument("source", type=click.Path(exists=True))
@click.argument("dest", type=click.Path())
@click.argument("steps", nargs=-1)
@click.option("--title", type=str, default=None, help="Table title.")
@click.option("--subtitle", type=str, default=None, help="Table subtitle.")
@click.option("--rowname-col", type=str, default=None, help="Column to use as row names.")
@click.option("--groupname-col", type=str, default=None, help="Column to use for grouping.")
@click.option("--fmt-number", multiple=True, help="Column(s) to format as numbers.")
@click.option("--fmt-currency", multiple=True, help="Column(s) to format as currency.")
@click.option("--fmt-percent", multiple=True, help="Column(s) to format as percentages.")
@click.option("--fmt-integer", multiple=True, help="Column(s) to format as integers.")
@click.option("--striping", is_flag=True, help="Enable row striping.")
@click.option("--stylize", type=int, default=None, help="Style preset (1-6).")
@click.option("--source-note", type=str, default=None, help="Source note at table footer.")
@json_option()
def gt(
    source: str,
    dest: str,
    steps: tuple[str, ...],
    title: str | None,
    subtitle: str | None,
    rowname_col: str | None,
    groupname_col: str | None,
    fmt_number: tuple,
    fmt_currency: tuple,
    fmt_percent: tuple,
    fmt_integer: tuple,
    striping: bool,
    stylize: int | None,
    source_note: str | None,
    as_json: bool,
):
    """Save data as a presentation table made with Great Tables, as DEST's extension
    says: .html, .png, .pdf, .docx, .pptx, .rtf, .typ, .tex, .svg, .txt, or .xlsx.

    STEPS, written as in `sweet do`, shape the data and the table first (run `sweet do
    TARGET` alone to see how each is written). The options are table steps that come
    after them.

    \b
    Examples:
        sweet gt data.csv report.html --title "Summary"
        sweet gt data.csv table.docx --fmt-currency revenue --striping
        sweet gt data.csv styled.html --stylize 3 --groupname-col region
        sweet gt orders.csv table.rtf "aggregate by region: revenue = sum(revenue)" \\
            "format revenue currency" "label revenue 'Revenue'"
    """
    from .core.gt_export import great_table_steps
    from .core.steps import StepError
    from .core.workspace import Workspace

    ws = Workspace()
    try:
        ws.load(source)
        if steps:
            ws.do("\n".join(steps))
        extra = great_table_steps(
            ws.df.columns,
            title=title,
            subtitle=subtitle,
            rowname_col=rowname_col,
            groupname_col=groupname_col,
            fmt_number=list(fmt_number) or None,
            fmt_currency=list(fmt_currency) or None,
            fmt_percent=list(fmt_percent) or None,
            fmt_integer=list(fmt_integer) or None,
            source_note=source_note,
            striping=striping,
            stylize=stylize,
        )
        table_steps = [*ws.table_steps(), *extra]
        rows, first, _, warning = _finish_table(ws.df, table_steps, dest, 20)
    except (StepError, ValueError, FileNotFoundError) as e:
        raise Failed(str(e)) from e
    if as_json:
        print_json(
            {"source": source, "output": dest, "rows": rows, "columns": first.width,
             "steps": len(ws.pipeline().active_steps), "table_steps": len(table_steps),
             "table_warning": warning}
        )  # fmt: skip
        return
    if warning:
        click.echo(f"  ⚠ {warning}", err=True)
    click.echo(f"  ✓ Great Tables export: {dest}")


@main.command(name="install-chrome")
@click.option(
    "--version",
    "chrome_version",
    default="stable",
    show_default=True,
    help="A release channel (stable, beta, dev, canary), a milestone (156), or an exact version",
)
@click.option("--force", is_flag=True, help="Download it again, even if it's there")
@json_option()
def install_chrome(chrome_version: str, force: bool, as_json: bool):
    """Download a headless Chrome for PNGs and PDFs of tables.

    A table saved as .png or .pdf (and shown as an image in the viewer, in a terminal
    that shows images) is drawn in Chrome or Chromium. Sweet uses one that's installed;
    this downloads Chrome's headless shell, from Chrome for Testing, for where there's
    none (a server, say, or a sandbox where Chrome won't start). It's kept in a cache,
    and used from then on.

    \b
    Examples:
        sweet install-chrome
        sweet install-chrome --version 156 --force
    """
    import nokap

    try:
        path = nokap.install_chrome(chrome_version, force=force)
    except nokap.NokapError as e:
        raise Failed(f"Couldn't download Chrome: {e}") from e
    if as_json:
        print_json({"path": path, "version": chrome_version})
        return
    click.echo(f"  ✓ Chrome's headless shell is at {path}: tables are drawn with it")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--transform", "-t", multiple=True, help="Polars expression(s) to apply")
@click.option("--export", "-e", "export_path", type=click.Path(), help="Export result to file")
@click.option(
    "--format", "fmt", type=click.Choice(["csv", "parquet", "json"]), help="Export format"
)
@click.option("--show", type=int, default=10, help="Rows to preview when not exporting")
@json_option()
def transform(file: str, transform: tuple[str, ...], export_path: str | None, fmt: str | None, show: int, as_json: bool):
    """Load a file, apply transforms, and optionally export (no TUI).

    Without --export, the first rows show (--show of them).

    \b
    Examples:
        sweet transform data.csv -t "df.filter(pl.col('x') > 5)" -e out.parquet
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    for expr in transform:
        ws.transform(expr)
        if not as_json:
            click.echo(f"  ✓ {expr} → {ws.shape[0]:,} rows × {ws.shape[1]} cols")

    if export_path:
        ws.export(export_path, format=fmt)
    df = ws.df
    if as_json:
        print_json(
            {"transforms": len(transform), "rows": df.height, "columns": df.width,
             "schema": _schema(df), "output": export_path,
             "head": [] if export_path else _head(df, show)}
        )  # fmt: skip
    elif export_path:
        click.echo(f"  → {export_path}")
    else:
        click.echo(_preview(df, show))


@main.command()
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def profile(file: str, as_json: bool):
    """Profile a data file: show its shape, its schema with null counts, and its first
    rows (no TUI). For statistics, see `sweet scan`.

    \b
    Examples:
        sweet profile data.csv
        sweet profile data.parquet --json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    info = ws.inspect(n_rows=5)

    if as_json:
        print_json(info)
        return
    click.echo(f"  Sheet: {info['name']}")
    click.echo(f"  Shape: {info['shape'][0]:,} rows × {info['shape'][1]} columns")
    click.echo("  Schema:")
    for col, dtype in info["schema"].items():
        nulls = info["null_counts"].get(col, 0)
        null_str = f" ({nulls:,} nulls)" if nulls > 0 else ""
        click.echo(f"    {col:<20} {dtype}{null_str}")
    click.echo(_preview(ws.df, 5))


@main.command()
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.scan()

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


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("sql")
@click.option("--export", "-e", "export_path", type=click.Path(), help="Export result to file")
@click.option("--show", type=int, default=10, help="Rows to preview when not exporting")
@json_option()
def query(file: str, sql: str, export_path: str | None, show: int, as_json: bool):
    """Run a SQL query against a data file via DuckDB (no TUI).

    Without --export, the result's first rows show (--show of them).

    \b
    Examples:
        sweet query data.csv "SELECT name, COUNT(*) as n FROM data GROUP BY name"
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.query(sql)

    if export_path:
        ws.export(export_path)
    df = ws.df
    if as_json:
        print_json(
            {"rows": df.height, "columns": df.width, "schema": _schema(df), "output": export_path,
             "head": [] if export_path else _head(df, show)}
        )  # fmt: skip
    elif export_path:
        click.echo(f"  ✓ Exported {df.height:,} rows to: {export_path}")
    else:
        click.echo(_preview(df, show))


@main.command(name="detect-types")
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def detect_types(file: str, as_json: bool):
    """Detect semantic types and suggest casts for string columns (no TUI).

    Identifies dates, emails, URLs, integers, booleans in string columns.
    Also flags potential PII columns.

    \b
    Examples:
        sweet detect-types data.csv
        sweet detect-types data.csv --format json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.detect_types()

    if as_json:
        print_json(result)
    else:
        click.echo(f"  Type Detection: {result['name']}")
        has_suggestions = False
        for s in result["suggestions"]:
            if s["detected_type"] or s["pii"]:
                has_suggestions = True
                pii_flag = " ⚠ PII" if s["pii"] else ""
                if s["detected_type"]:
                    click.echo(
                        f"    {s['column']:<20} {s['current_type']:<10} → "
                        f"detected: {s['detected_type']} "
                        f"(confidence: {s['confidence']:.0%}){pii_flag}"
                    )
                    if s["suggestion"]:
                        click.echo(f"      {'':20} Suggestion: {s['suggestion']}")
                elif s["pii"]:
                    click.echo(f"    {s['column']:<20} {s['current_type']:<10}{pii_flag}")
        if not has_suggestions:
            click.echo("    No type suggestions or PII flags detected.")


@main.command(name="detect-outliers")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--method", type=click.Choice(["iqr", "zscore"]), default="iqr", help="Detection method"
)
@click.option("--threshold", type=float, default=1.5, help="IQR multiplier or z-score threshold")
@json_option(legacy="format")
def detect_outliers(file: str, method: str, threshold: float, as_json: bool):
    """Detect statistical outliers in numeric columns (no TUI).

    Rows are counted from 1, as in the viewer (in --json, `outlier_indices` count from
    0).

    \b
    Examples:
        sweet detect-outliers data.csv
        sweet detect-outliers data.csv --method zscore --threshold 3.0
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.detect_outliers(method=method, threshold=threshold)

    if as_json:
        print_json(result)
    else:
        click.echo(
            f"  Outlier Detection: {result['name']} (method={result['method']}, threshold={result['threshold']})"
        )
        if not result["columns"]:
            click.echo("    No outliers detected.")
        else:
            for col in result["columns"]:
                if col["n_outliers"] > 0:
                    click.echo(
                        f"    {col['column']:<20} {col['n_outliers']} outlier(s) "
                        f"[bounds: {col['lower_bound']:.4g} – {col['upper_bound']:.4g}]"
                    )
                    if col["outlier_indices"]:  # (Counted from 1, as in the viewer)
                        rows = col["outlier_indices"]
                        idx_str = ", ".join(f"{i + 1:,}" for i in rows[:10])
                        more = f", and {len(rows) - 10:,} more" if len(rows) > 10 else ""
                        click.echo(f"      {'':20} rows: {idx_str}{more}")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@json_option()
def describe(file: str, as_json: bool):
    """Generate a plain-English description of a data file (no TUI).

    \b
    Examples:
        sweet describe data.csv
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    description = ws.describe()
    if as_json:
        print_json({"rows": ws.df.height, "columns": ws.df.width, "description": description})
    else:
        click.echo(description)


@main.command()
@click.argument("file", type=click.Path(exists=True))
@json_option()
def codegen(file: str, as_json: bool):
    """Generate Polars Python code from a data file's inferred operations.

    This is primarily useful after an interactive session — shows the
    reproducible code for all transforms applied.
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    code = ws.generate_code()
    if as_json:
        print_json({"code": code})
    else:
        click.echo(code)


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--format",
    "-f",
    "fmt",
    type=click.Choice(["polars", "sql", "dbt", "script"]),
    default="polars",
    help="Output format.",
)
@click.option("--output", "-o", type=str, default=None, help="Output file path for the pipeline.")
@click.option("--name", "-n", type=str, default=None, help="Pipeline/model name.")
@click.option("--steps", "-s", multiple=True, help="Steps to run before generating (repeatable).")
@click.option("--recipe", "-r", type=str, default=None, help="Recipe to run before generating.")
@json_option()
def generate(
    file: str, fmt: str, output: str | None, name: str | None, steps: tuple, recipe: str | None,
    as_json: bool,
):  # fmt: skip
    """Generate production-ready pipeline code from data transforms.

    Optionally run a recipe or steps first, then export the transform
    history as a standalone script.

    \b
    Examples:
        sweet generate data.csv --format polars
        sweet generate data.csv --format sql --name my_model
        sweet generate data.csv --format dbt -r clean-csv
        sweet generate data.csv -f script -s detect_and_cast_types -s trim_whitespace
    """
    from .agents import DataAgent, RecipeRegistry
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    # Run transforms if requested
    if recipe:
        registry = RecipeRegistry()
        r = registry.get(recipe)
        if r is None:
            raise Failed(f"Unknown recipe: '{recipe}'")
        agent = DataAgent(workspace=ws, validate_between_steps=False)
        agent.run_recipe(r)
    elif steps:
        agent = DataAgent(workspace=ws, validate_between_steps=False)
        agent.run_steps(list(steps))

    code = ws.generate_pipeline(format=fmt, source=file, output=output, name=name)
    if as_json:
        print_json({"format": fmt, "code": code})
    else:
        click.echo(code)


@main.command(name="detect-pii")
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def detect_pii(file: str, as_json: bool):
    """Detect columns likely containing PII (no TUI).

    \b
    Examples:
        sweet detect-pii data.csv
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.detect_pii()

    if as_json:
        print_json(result)
    else:
        if result["has_pii"]:
            click.echo("  ⚠ PII Detected:")
            for col_info in result["pii_columns"]:
                click.echo(
                    f"    • {col_info['column']}: {col_info['pii_type']} "
                    f"(confidence: {col_info['confidence']:.0%}, "
                    f"detected by: {col_info['detected_by']})"
                )
        else:
            click.echo("  ✓ No PII detected.")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--method", type=click.Choice(["pearson", "spearman"]), default="pearson")
@click.option("--min-abs", type=float, default=0.3, help="Min |correlation| to display")
@json_option(legacy="format")
def correlations(file: str, method: str, min_abs: float, as_json: bool):
    """Compute pairwise correlations between numeric columns (no TUI).

    \b
    Examples:
        sweet correlations data.csv --min-abs 0.5
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.correlations(method=method, min_abs=min_abs)

    if as_json:
        print_json(result)
    else:
        click.echo(
            f"  Correlations ({method}, |r| >= {min_abs}): "
            f"{result['n_numeric_columns']} numeric columns"
        )
        if not result["pairs"]:
            click.echo("    No correlations found above threshold.")
        for pair in result["pairs"]:
            r = pair["correlation"]
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            click.echo(f"    {pair['column_a']} ↔ {pair['column_b']}: {r:+.4f} ({strength})")


@main.command(name="suggest-casts")
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def suggest_casts(file: str, as_json: bool):
    """Suggest type casts for string columns containing typed data (no TUI).

    \b
    Examples:
        sweet suggest-casts data.csv
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    suggestions = ws.suggest_casts()

    if as_json:
        print_json(suggestions)
    else:
        if not suggestions:
            click.echo("  ✓ No cast suggestions — all columns have appropriate types.")
        else:
            click.echo("  Suggested casts:")
            for s in suggestions:
                click.echo(
                    f"    • {s['column']}: {s['from_type']} → {s['to_type']} "
                    f"(confidence: {s['confidence']:.0%})"
                )
                click.echo(f"      Expression: {s['expression']}")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--max", "max_suggestions", type=int, default=20, help="Max suggestions to show")
@json_option(legacy="format")
def suggest(file: str, max_suggestions: int, as_json: bool):
    """Suggest transforms based on data patterns (no TUI).

    Analyzes data for currency extraction, whitespace, date parsing,
    column merging, naming normalization, and more.

    \b
    Examples:
        sweet suggest data.csv
        sweet suggest messy.csv --max 5 --format json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    suggestions = ws.suggest(max_suggestions=max_suggestions)

    if as_json:
        print_json(suggestions)
    else:
        if not suggestions:
            click.echo("  ✓ No suggestions — data looks clean.")
        else:
            click.echo(f"  {len(suggestions)} suggestion(s):")
            for i, s in enumerate(suggestions, 1):
                conf = f"{s['confidence']:.0%}"
                click.echo(f"  {i}. [{s['kind']}] {s['description']} ({conf})")
                click.echo(f"     → {s['expression']}")


@main.command(name="infer-contract")
@click.argument("file", type=click.Path(exists=True))
@json_option()
def infer_contract(file: str, as_json: bool):
    """Infer a schema contract for a data file (always printed as JSON).

    \b
    Examples:
        sweet infer-contract data.csv > contract.json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    contract = ws.infer_contract()
    print_json(contract)


def _run_agent_steps(
    file: str, steps: tuple[str, ...], as_json: bool, no_validate: bool, no_rollback: bool,
    show: int,
) -> None:  # fmt: skip
    """Run a sequence of agent steps on a data file (`sweet run FILE STEP...`).

    Available steps: detect_and_cast_types, remove_duplicates,
    standardize_nulls, trim_whitespace, drop_all_null_columns,
    drop_all_null_rows, detect_outliers, validate, generate_report.

    \b
    Examples:
        sweet run data.csv detect_and_cast_types remove_duplicates validate
    """
    from .agents import DataAgent
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    agent = DataAgent(
        workspace=ws,
        validate_between_steps=not no_validate,
        rollback_on_failure=not no_rollback,
    )
    result = agent.run_steps(list(steps))

    df = ws.df
    if as_json:
        print_json(
            result.to_dict()
            | {"rows": df.height, "columns": df.width, "schema": _schema(df), "head": _head(df, show)}
        )
    else:
        icon = "✓" if result.success else "✗"
        click.echo(
            f"  {icon} Agent run: {result.n_passed} passed, "
            f"{result.n_failed} failed, {result.n_rolled_back} rolled back "
            f"({result.total_duration_s:.2f}s)"
        )
        for step in result.steps:
            s_icon = {"passed": "✓", "failed": "✗", "rolled_back": "↩", "skipped": "⊘"}.get(
                step.status.value, "?"
            )
            said = step.message or (step.error or "").split("\n\n")[0].strip()  # (Not the plan)
            click.echo(f"    {s_icon} {step.step_name}: {said}")
        click.echo(f"  {result.summary}")
        click.echo(_preview(df, show))
    if not result.success:
        raise SystemExit(1)


@main.command()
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


@main.group()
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
    from .agents import AgentMemory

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
    from .agents import AgentMemory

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

    from .agents import AgentMemory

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
    from .agents import AgentMemory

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
    from .agents import AgentMemory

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
    from .agents import AgentMemory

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
    from .core.patterns import PatternStore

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
    from .core.patterns import PatternStore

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


@main.command()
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
    from .agents import (
        ExportAgent,
        IngestionAgent,
        Pipeline,
        QualityAgent,
        TransformAgent,
    )
    from .core.workspace import Workspace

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
# Version control commands
# =============================================================================


@main.command(name="commit")
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option("--message", "-m", required=True, help="Commit message describing this state")
@json_option()
def vc_commit(file: str, message: str, as_json: bool):
    """Snapshot a file's data as it is now, with a message.

    The commits are kept in .sweet/commits/ beside the file (the data as
    Parquet, and a log), so `sweet log` lists them and `sweet diff FILE`
    compares the file with the last one.

    \b
    Examples:
        sweet commit sales.csv -m "raw data loaded"
    """
    from .core.versioning import commits_beside
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.keep_commits(commits_beside(file))
    result = ws.commit(message)
    if as_json:
        print_json(result)
        return
    click.echo(f"  ✓ Committed [{result['id']}] \"{result['message']}\"")
    click.echo(f"    {result['shape'][0]:,} rows × {result['shape'][1]} columns")


@main.command(name="log")
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option("--limit", "-n", type=int, default=None, help="Number of commits to show")
@json_option()
def vc_log(file: str, limit: int | None, as_json: bool):
    """Show a file's commits, the most recent first.

    \b
    Examples:
        sweet log sales.csv
        sweet log sales.csv -n 5
    """
    from .core.versioning import VersionStore, commits_beside

    commits = VersionStore(commits_beside(file)).log(limit=limit)
    entries = [
        {
            "id": c.id,
            "message": c.message,
            "timestamp": c.timestamp.isoformat(),
            "sheet": c.sheet_name,
            "shape": c.shape,
            "parent_id": c.parent_id,
        }
        for c in commits
    ]

    if as_json:
        print_json(entries)
        return
    if not entries:
        click.echo(f"  No commits yet (sweet commit {file} -m MESSAGE makes one).")
        return

    click.echo(f"  {len(entries)} commit{'s' * (len(entries) != 1)}:")
    for entry in entries:
        ts = entry["timestamp"][:19].replace("T", " ")
        shape = f"{entry['shape'][0]:,} × {entry['shape'][1]}"
        click.echo(f"  [{entry['id']}] {ts} UTC · {shape} · {entry['message']}")


@main.command(name="diff")
@click.argument("file1")
@click.argument("file2", required=False)
@click.option(
    "--key", "-k", multiple=True,
    help="Key column(s) for row matching (repeat it, or separate them with commas)",
)
@click.option(
    "--format", "fmt", type=click.Choice(["text", "json", "markdown"]), default="text"
)
@click.option("--sample", "-n", type=int, default=5, help="Example changed rows to show")
@json_option()
def vc_diff(
    file1: str, file2: str | None, key: tuple[str, ...], fmt: str, sample: int, as_json: bool
):
    """Diff two datasets (schema, added/removed/changed rows, changed cells).

    Inputs can be any files, globs, or URLs Sweet can open. With one file,
    it's compared with its last commit (see `sweet commit`). Without --key,
    only schema and row counts are compared. Exits 1 if the data changed, 0
    if not, and 2 if they can't be compared.

    \b
    Examples:
        sweet diff before.parquet after.parquet --key id
        sweet diff old.csv new.csv -k id --format json
        sweet diff data.csv            # against its last commit
    """
    fmt = "json" if as_json else fmt
    key = tuple(k.strip() for part in key for k in part.split(",") if k.strip())
    from .core.diff import diff_frames
    from .core.sources import open_source

    try:
        if file2 is None:
            before = _last_commit(file1).snapshot.lazy()
            after = open_source(file1, lazy=True).frame
        else:
            before = open_source(file1, lazy=True).frame
            after = open_source(file2, lazy=True).frame
        result = diff_frames(before, after, key=list(key) or None)
    except (FileNotFoundError, ValueError) as e:
        raise Failed(str(e)) from e

    if fmt == "json":
        print_json(result.to_dict(sample=sample))
    elif fmt == "markdown":
        click.echo(result.to_markdown(sample=sample))
    else:
        _print_diff(result, sample)
    raise SystemExit(1 if result.has_changes else 0)


def _print_diff(result, sample: int) -> None:
    click.echo(f"  {result.summary()}")
    click.echo(f"  rows: {result.rows_before:,} → {result.rows_after:,}")
    if result.key:
        click.echo(
            f"  added {result.rows_added:,} · removed {result.rows_removed:,} · "
            f"changed {result.rows_changed:,} · unchanged {result.rows_unchanged:,}"
        )
    for col in result.added_columns:
        click.echo(f"  + column {col}")
    for col in result.removed_columns:
        click.echo(f"  − column {col}")
    for col, (old, new) in result.type_changes.items():
        click.echo(f"  ~ column {col}: {old} → {new}")
    changed = {c: n for c, n in result.changed_by_column.items() if n}
    if changed:
        click.echo("\n  changed cells by column:")
        for col, n in sorted(changed.items(), key=lambda kv: -kv[1]):
            click.echo(f"    {col:<24} {n:>10,}")
    examples = result.samples(sample)
    if examples:
        click.echo("\n  examples:")
        for ex in examples:
            click.echo(f"    {_example(ex)}")


def _example(ex: dict, width: int = 110) -> str:
    """An example row of a diff on one line: `~ sale_id 1: revenue 100 → 101`, `+ sale_id 7:
    region 'North', …`, or `− row 3: …`."""
    if "key" in ex:
        where = ", ".join(f"{k} {_sample(v)}" for k, v in ex["key"].items())
    else:
        where = f"row {ex.get('row', '?')}"
    if ex["status"] == "~":
        what = ", ".join(
            f"{c} {_sample(ch['from'])} → {_sample(ch['to'])}" for c, ch in ex["changes"].items()
        )
    else:
        keys = ex.get("key", {})
        what = ", ".join(f"{c} {_sample(v)}" for c, v in ex["values"].items() if c not in keys)
    status = {"-": "−"}.get(ex["status"], ex["status"])
    line = f"{status} {where}: {what}" if what else f"{status} {where}"
    return line if len(line) <= width else line[: width - 1] + "…"


def _last_commit(file: str):
    """A file's last commit, as `sweet commit` kept it."""
    from .core.versioning import VersionStore, commits_beside

    commits = VersionStore(commits_beside(file)).log(limit=1)
    if not commits:
        raise Failed(
            f"{file} has no commits to compare with (sweet commit {file} -m MESSAGE makes one)"
        )
    return commits[0]


@main.command(name="run")
@click.argument("target", type=click.Path(exists=True, dir_okay=False))
@click.argument("steps", nargs=-1)
@click.option("--input", "-i", "input_path", help="Run on this data instead of the pipeline's source")
@output_options
@json_option(legacy="format")
@click.option(
    "--lazy/--eager",
    default=None,
    help="Force lazy scanning or in-memory loading (default: lazy for large or remote data)",
)
@click.option("--show", type=int, default=10, help="Rows to preview when not writing output")
@click.option("--no-validate", is_flag=True, help="Agent steps: skip validation between steps")
@click.option("--no-rollback", is_flag=True, help="Agent steps: don't roll back on failure")
@click.option("--follow", "-F", is_flag=True, help="Run continuously on a live source (file tail, stdin, ws://)")
@click.option("--max-rows", type=int, help="With --follow: stop after this many input rows")
@click.option("--duration", type=float, help="With --follow: stop after this many seconds")
@click.option("--append", is_flag=True, help="With --follow: add to the output, not replace it")
@click.option(
    "--plot",
    "plot_only",
    is_flag=True,
    help="The pipeline's plot: -o saves it (.png, .svg, .pdf, .html, or .txt) even with table "
    "steps, or else it's drawn alone",
)
def run(
    target: str,
    steps: tuple[str, ...],
    input_path: str | None,
    output_path: str | None,
    output_format: str | None,
    as_json: bool,
    lazy: bool | None,
    show: int,
    no_validate: bool,
    no_rollback: bool,
    follow: bool,
    max_rows: int | None,
    duration: float | None,
    append: bool,
    plot_only: bool,
):
    """Replay a .sweet.yaml pipeline, or run agent steps on a data file.

    A pipeline replays on its own source, or on new data with --input. Given a
    dash, -o writes the rows to stdout, and what's said of them to stderr. A
    pipeline with table steps shows its table, or saves it with -o (as .html,
    .png, .pdf, .docx, .pptx, .rtf, .typ, .tex, .svg, .txt, or .xlsx). One with
    a plot draws it in braille, or saves it with -o (as .png, .svg, .pdf, .html,
    or .txt; with table steps too, --plot says -o is the plot's). With
    --follow, it runs continuously on a stream (row-by-row steps only),
    replacing what an earlier run wrote unless you pass --append. The agent
    steps are detect_and_cast_types, remove_duplicates, standardize_nulls,
    trim_whitespace, drop_all_null_columns, drop_all_null_rows,
    detect_outliers, validate, and generate_report.

    \b
    Examples:
        # Replay a pipeline, on its source or on new data
        sweet run clean.sweet.yaml
        sweet run clean.sweet.yaml -i orders_2026.csv -o clean_2026.parquet
        # Rebuild its table from new data
        sweet run report.sweet.yaml -i sales_2027.csv -o table.docx
        # Draw its plot again, as a PNG
        sweet run ozone.sweet.yaml -o ozone.png
        # Run it continuously on a stream
        sweet run clean.sweet.yaml --follow -i events.ndjson -o clean.ndjson
        tail -f app.log | sweet run parse.sweet.yaml --follow -i - -o parsed.parquet
        # Run agent steps
        sweet run data.csv detect_and_cast_types remove_duplicates validate
    """
    if not target.endswith((".yaml", ".yml")):
        if not steps:
            raise click.UsageError("Give agent steps to run, or a .sweet.yaml pipeline")
        _run_agent_steps(target, steps, as_json, no_validate, no_rollback, show)
        return
    if steps:
        raise click.UsageError("Agent steps can't be combined with a pipeline file")
    if follow:
        if plot_only:
            raise click.UsageError("--plot isn't for --follow: run without it to draw the plot")
        if output_format:
            raise click.UsageError("--to isn't for --follow: a stream's format is -o's extension")
        output_path = None if output_path == "-" else output_path  # (NDJSON to stdout)
        _follow_pipeline(target, input_path, output_path, as_json, max_rows, duration, append)
        return
    _replay_pipeline(target, input_path, output_path, as_json, show, output_format, lazy, plot_only)


def _follow_pipeline(
    pipeline_file: str,
    input_path: str | None,
    output_path: str | None,
    as_json: bool,
    max_rows: int | None,
    duration: float | None,
    append: bool = False,
) -> None:
    import asyncio

    from .core.pipeline import Pipeline
    from .core.stats import jsonable
    from .core.stream import StreamSink, run_stream, stream_source

    pipeline = Pipeline.load(pipeline_file)
    if _saves_table(output_path, None, pipeline.active_table):
        raise click.UsageError(
            f"--follow writes a stream's rows, not a table ({output_path}): "
            "run without --follow to save the table"
        )
    source_spec = pipeline.source or {}
    target = input_path or source_spec.get("url") or source_spec.get("path")
    if target is None:
        raise click.UsageError("Give a stream to follow with --input (a file, -, or ws://)")
    stream_format = source_spec.get("format", "auto") if not input_path else "auto"
    if stream_format not in ("ndjson", "csv", "tsv", "text"):
        stream_format = "auto"
    stdin = sys.stdin.buffer if target == "-" else None
    try:
        source = stream_source(target, format=stream_format, stdin=stdin)
        sink = StreamSink(output_path, append=append)
        progress = None
        if output_path and not as_json:
            progress = lambda i, o: click.echo(f"\r  {i:,} in → {o:,} out", nl=False, err=True)  # noqa: E731
        summary = asyncio.run(
            run_stream(pipeline.steps, source, sink, max_rows=max_rows, duration=duration, on_batch=progress)
        )
    except KeyboardInterrupt:
        click.echo("\n  Stopped.", err=True)
        return
    except ValueError as e:
        raise Failed(str(e)) from e
    if as_json:  # On one line: it follows the rows, when they go to stdout
        click.echo(json.dumps(jsonable(summary), ensure_ascii=False))
    elif output_path:
        click.echo(f"\n  ✓ {summary['rows_in']:,} rows in → {summary['rows_out']:,} out → {output_path}", err=True)


def _replay_pipeline(
    pipeline_file: str,
    input_path: str | None,
    output_path: str | None,
    as_json: bool,
    show: int,
    output_format: str | None = None,
    lazy: bool | None = None,
    plot_only: bool = False,
) -> None:
    import time

    from .core.lesson import source_path
    from .core.pipeline import Pipeline
    from .core.plots import figure
    from .core.queries import loads_itself
    from .core.renderers import plot_suffixes, save_plot
    from .core.sources import is_database, open_source
    from .core.steps import StepError

    start = time.perf_counter()
    pipeline = Pipeline.load(pipeline_file)
    plot = pipeline.plot
    saves_plot = plot is not None and _saves_plot(output_path, output_format)
    if plot_only:
        if plot is None:
            raise click.UsageError("The pipeline has no plot (P in the viewer gives a sheet one)")
        if output_path and not saves_plot:
            raise click.UsageError(
                f"A plot is saved as {', '.join(plot_suffixes())}, not {output_path}"
            )
    elif pipeline.active_table:
        saves_plot = False  # (-o is the table's, without --plot)
    source = pipeline.source or {}
    # (A sheet made in Sweet keeps its data in the pipeline, and a query's sheet the
    # pipelines of the sheets it read)
    inline = input_path is None and loads_itself(source)
    # (A relative path not in the working directory is read beside the pipeline, as a
    # lesson's is)
    target = input_path or source_path(pipeline, pipeline_file)
    if target is None and not inline:
        raise click.UsageError("The pipeline has no file source; pass --input")
    if target and "***" in target:
        raise click.UsageError(
            f"The pipeline's source ({target}) has its password removed; "
            "pass the connection string with --input"
        )
    try:
        if inline:
            frame, drift = pipeline.load_source(beside=pipeline_file), []
        else:
            # A database input is read at the pipeline's table (or query), even a new one
            database = is_database(target)
            frame = open_source(
                target,
                format=None if input_path else source.get("format"),
                lazy=lazy,
                table=source.get("table") if database else None,
                query=source.get("query") if database else None,
            ).frame
            drift = _schema_drift(pipeline.schema, frame)
    except FileNotFoundError as e:
        beside = "" if input_path else f", here or beside {pipeline_file}"
        raise Failed(f"{e}{beside}") from e
    except (StepError, ValueError) as e:
        raise Failed(str(e)) from e
    steps = pipeline.active_steps
    try:
        for n, step in enumerate(steps, 1):
            frame = step.apply(frame)
    except ValueError as e:
        for message in drift:  # (Which likely say why)
            click.echo(f"  ⚠ {message}", err=True)
        why = str(e).removeprefix(f"Step '{step.label}' failed: ")
        raise Failed(f"Step {n} of {len(steps)} ({step.label}): {why}") from e
    table_steps = pipeline.active_table
    saves_table = not saves_plot and _saves_table(output_path, output_format, table_steps)
    text = warning = plot_text = None
    try:
        if saves_plot or (plot is not None and not output_path):
            frame = frame.collect(engine="streaming") if hasattr(frame, "collect") else frame
            drawn = figure(plot, frame)
            if saves_plot:
                save_plot(drawn, output_path)
            else:
                plot_text = _plot_text(drawn)
        if saves_plot or (plot_only and not output_path):
            rows, first = frame.height, frame.head(show)
        elif saves_table or (table_steps and not output_path):
            rows, first, text, warning = _finish_table(frame, table_steps, output_path, show)
        else:
            rows, first = _finish(frame, output_path, output_format, show)
    except (StepError, ValueError, FileNotFoundError) as e:
        for message in drift:
            click.echo(f"  ⚠ {message}", err=True)
        raise Failed(str(e)) from e
    elapsed = time.perf_counter() - start

    summary = {
        "pipeline": pipeline_file,
        "input": target,
        "output": output_path,
        "output_kind": (
            ("plot" if saves_plot else "table" if saves_table else "data") if output_path else None
        ),
        "steps": len(steps),
        "table_steps": len(table_steps),
        "plot": plot.to_dict() if plot else None,
        "rows": rows,
        "columns": first.width,
        "seconds": round(elapsed, 3),
        "schema_drift": drift,
        "schema": _schema(first),
        "head": [] if output_path else _head(first, show),
        "table": text,
        "table_warning": warning,
        "plot_text": plot_text,
    }
    aside = output_path == "-"  # (The rows are on stdout)
    if as_json:
        click.echo(json_text(summary), err=aside)
        return
    for message in [*drift, *filter(None, [warning])]:
        click.echo(f"  ⚠ {message}", err=True)
    click.echo(
        f"  ✓ {_counted(len(steps), len(table_steps))} on {target or 'the data it holds'}: "
        f"{rows:,} rows × {first.width} cols in {elapsed:.2f}s",
        err=aside,
    )
    if saves_plot:
        click.echo(f"  → {output_path} (the plot)")
        return
    if not plot_only:
        _say_output(output_path, saves_table, text, first, show, rows)
    if plot_text is not None:
        click.echo(plot_text)


def _counted(steps: int, table_steps: int) -> str:
    """"3 step(s)", or with table steps, "3 step(s) and 2 table step(s)"."""
    return f"{steps} step(s)" + (f" and {table_steps} table step(s)" if table_steps else "")


def _say_output(
    output_path: str | None, saves_table: bool, text: str | None, first, show: int, rows: int
) -> None:
    """Say where the result went, or show it: the table drawn in text, or the first rows."""
    if output_path and output_path != "-":
        click.echo(f"  → {output_path}" + (" (the table)" if saves_table else ""))
    elif text is not None:
        click.echo(text)
        if rows > first.height:
            click.echo(f"  (the first {first.height:,} of {rows:,} rows: --show for more)")
    elif not output_path:
        click.echo(_preview(first, show, total=rows))


def _schema_drift(expected: dict[str, str] | None, frame) -> list[str]:
    """Differences between a pipeline's recorded input schema and the actual input."""
    if not expected:
        return []
    schema = frame.collect_schema() if hasattr(frame, "collect_schema") else frame.schema
    actual = {c: str(t) for c, t in schema.items()}
    messages = [f"missing input column '{c}'" for c in expected if c not in actual]
    messages += [f"new input column '{c}'" for c in actual if c not in expected]
    messages += [
        f"column '{c}' is {actual[c]} (pipeline expects {t})"
        for c, t in expected.items()
        if c in actual and actual[c] != t
    ]
    return messages


@main.command(name="do")
@click.argument("target")
@click.argument("steps", nargs=-1)
@output_options
@click.option("--save", "save_path", help="Save the steps as a .sweet.yaml pipeline")
@click.option("--table", help="For a database, run on this table or view")
@click.option("--format", "input_format", help="The input's format (detected by default)")
@click.option(
    "--lazy/--eager",
    default=None,
    help="Force lazy scanning or in-memory loading (default: lazy for large or remote data)",
)
@click.option("--show", type=int, default=10, help="Rows to preview when not writing output")
@json_option()
def do_cmd(
    target: str,
    steps: tuple[str, ...],
    output_path: str | None,
    output_format: str | None,
    save_path: str | None,
    table: str | None,
    input_format: str | None,
    lazy: bool | None,
    show: int,
    as_json: bool,
):
    """Run steps, written as lines, on a file, URL, database, or stdin (-).

    Each step is an argument of its own (or several share one, between |s),
    written as in the viewer's command line (:). Run `sweet do TARGET` alone to see
    how each step is written. A pipeline saved with --save replays with `sweet run`.
    Given a dash, -o writes the rows to stdout, and what's said of them to stderr.
    Table steps (title, label, format, ...) make the data a presentation table,
    shown in text, or saved with -o (as .html, .png, .pdf, .docx, .pptx, .rtf,
    .typ, .tex, .svg, .txt, or .xlsx).

    \b
    Examples:
        sweet do orders.csv "filter revenue > 0" "sort revenue desc"
        sweet do orders.csv "filter region = 'West' | select region, revenue" -o west.csv
        sweet do orders.csv "dedupe on order_id" --save clean.sweet.yaml
        sweet do orders.csv "filter revenue > 0" -o - --to ndjson | jq .region
        sweet do orders.csv "aggregate by region: revenue = sum(revenue)" \\
            "title 'Revenue by region'" "format revenue currency" -o table.docx
    """
    import time

    from .core.steps import StepError
    from .core.text_form import FORMS, TABLE_FORMS, plugin_forms
    from .core.workspace import Workspace

    if not steps:
        forms = "\n".join(f"  {form}" for form, _ in FORMS.values())
        tables = "\n".join(f"  {form}" for form, _ in TABLE_FORMS.values())
        added = "\n".join(f"  {form}" for form, _ in plugin_forms().values())
        raise click.UsageError(
            f'Give steps to run, like "filter revenue > 0". Steps:\n{forms}\n'
            + (f"Plugins' steps:\n{added}\n" if added else "")
            + f"Table steps:\n{tables}"
        )
    start = time.perf_counter()
    ws = Workspace()
    text = warning = None
    try:
        stdin = sys.stdin.buffer if target == "-" else None
        sheets = ws.read_sheets(target, format=input_format, lazy=lazy, table=table, stdin=stdin)
        if len(sheets) > 1:
            raise click.UsageError(
                f"{target} has {len(sheets)} tables ({', '.join(sheets)}): pass --table"
            )
        ws.do("\n".join(steps))
        table_steps = ws.table_steps()
        saves_table = _saves_table(output_path, output_format, table_steps)
        if saves_table or (table_steps and not output_path):
            rows, first, text, warning = _finish_table(ws.lazy, table_steps, output_path, show)
        else:
            rows, first = _finish(ws.lazy, output_path, output_format, show)
        if save_path:
            ws.save_pipeline(save_path)
    except (StepError, ValueError, FileNotFoundError) as e:
        raise Failed(str(e)) from e
    elapsed = time.perf_counter() - start
    applied = len(ws.pipeline().active_steps)
    aside = output_path == "-"  # (The rows are on stdout)
    if as_json:
        kind = ("table" if saves_table else "data") if output_path else None
        click.echo(
            json_text(
                {"target": target, "steps": applied, "table_steps": len(table_steps),
                 "rows": rows, "columns": first.width, "schema": _schema(first),
                 "seconds": round(elapsed, 3), "output": output_path, "output_kind": kind,
                 "pipeline": save_path, "head": [] if output_path else _head(first, show),
                 "table": text, "table_warning": warning}
            ),
            err=aside,
        )  # fmt: skip
        return
    if warning:
        click.echo(f"  ⚠ {warning}", err=True)
    click.echo(
        f"  ✓ {_counted(applied, len(table_steps))} on {target}: {rows:,} rows × "
        f"{first.width} cols in {elapsed:.2f}s",
        err=aside,
    )
    if save_path:
        click.echo(
            f"  ✓ Pipeline saved: {save_path} (replay it with `sweet run {save_path}`)", err=aside
        )
    _say_output(output_path, saves_table, text, first, show, rows)


class _Targets(click.Choice):
    """`sweet compile --to`'s targets: Sweet's own, and those its plugins add (found when
    they're asked for, so importing the CLI doesn't load the plugins)."""

    def __init__(self) -> None:
        super().__init__([])

    @property
    def choices(self):
        from .core.pipeline import EXPORTERS, TARGETS

        return (*TARGETS, *EXPORTERS.names())

    @choices.setter
    def choices(self, _value) -> None:
        pass


@main.command(name="compile")
@click.argument("pipeline_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--to", "target", type=_Targets(), default="polars")
@click.option("--output", "-o", "output_path", help="Write here instead of printing")
@click.option(
    "--save-as",
    help="For polars, python, and r: the file the script saves (the table, for .html, "
    ".docx, ...; else the data)",
)
@click.option("--source-name", default="raw", help="dbt source name")
@json_option()
def compile_pipeline_cmd(
    pipeline_file: str,
    target: str,
    output_path: str | None,
    save_as: str | None,
    source_name: str,
    as_json: bool,
):
    """Export a .sweet.yaml pipeline as a Polars script, a Python script that makes its
    table too (with Great Tables), an R script (DuckDB and gt), DuckDB SQL, a dbt
    model, or marimo; or as a target a plugin adds.

    \b
    Examples:
        sweet compile clean.sweet.yaml --to polars -o clean.py
        sweet compile report.sweet.yaml --to python --save-as table.html -o report.py
        sweet compile report.sweet.yaml --to r --save-as table.docx -o report.R
        sweet compile clean.sweet.yaml --to dbt -o models/clean_orders.sql
    """
    from .core.pipeline import EXPORTERS, TARGETS, Pipeline
    from .core.steps import NotExportable
    from .core.table_steps import r_save, r_untranslated

    if save_as and target not in ("polars", "python", "r"):
        raise click.UsageError("--save-as is for --to polars, python, or r")
    pipeline = Pipeline.load(pipeline_file)
    try:
        if target in TARGETS:
            code = {
                "polars": lambda: pipeline.to_polars_script(output=save_as),
                "python": lambda: pipeline.to_python_script(output=save_as),
                "r": lambda: pipeline.to_r_script(output=save_as),
                "sql": pipeline.to_sql,
                "dbt": lambda: pipeline.to_dbt(source_name=source_name),
                "marimo": pipeline.to_marimo,
            }[target]()
        else:
            code = _plugin_export(target, EXPORTERS.get(target), pipeline)
    except NotExportable as e:
        raise Failed(str(e)) from e
    untranslated = [s.label for s in r_untranslated(pipeline.table)] if target == "r" else []
    if untranslated and not as_json:
        click.echo(
            f"  ⚠ Not written in R (a comment in the script says so): {', '.join(untranslated)}",
            err=True,
        )
    unsaved = target == "r" and save_as and r_save(save_as, bool(pipeline.active_table))
    if unsaved and unsaved.startswith("# ") and not as_json:
        click.echo(f"  ⚠ {unsaved.removeprefix('# ')}", err=True)
    written = []
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(code if code.endswith("\n") else code + "\n")
        written.append(output_path)
        if target == "dbt":
            sources = Path(output_path).with_name("sources.yml")
            if not sources.exists():
                sources.write_text(pipeline.to_dbt_sources(source_name=source_name))
                written.append(str(sources))
    if as_json:
        out = {"to": target, "code": code, "written": written}
        if target == "r":
            out["untranslated"] = untranslated
        print_json(out)
    elif written:
        for path in written:
            click.echo(f"  → {path}")
    else:
        click.echo(code, nl=not code.endswith("\n"))


def _plugin_export(target: str, exporter, pipeline) -> str:
    """The pipeline as a plugin's target writes it (a plugin's bug said as Sweet's errors
    are, naming the plugin)."""
    from .core.pipeline import EXPORTERS
    from .core.steps import NotExportable

    owner = EXPORTERS.owner(target)
    what = f"The {target} target" + (f" (the plugin {owner}'s)" if owner else "")
    try:
        code = exporter.export(pipeline)
    except NotExportable:
        raise
    except Exception as e:
        raise Failed(f"{what} failed: {_message(e)}") from e
    if not isinstance(code, str):
        raise Failed(f"{what} gave a {type(code).__name__}, not text")
    return code


# =============================================================================
# Bundle commands (shareable workspaces)
# =============================================================================


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("output", type=click.Path())
@click.option("--description", "-d", default="", help="Description for the bundle")
@click.option("--no-journal", is_flag=True, help="Exclude operation history")
@json_option()
def share(file: str, output: str, description: str, no_journal: bool, as_json: bool):
    """Save a dataset as a shareable .sweet bundle.

    \b
    Examples:
        sweet share sales.csv sales-analysis
        sweet share data.csv my-bundle -d "Cleaned Q4 data"
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.save(output, description=description, include_journal=not no_journal)
    size = result.stat().st_size
    if as_json:
        print_json(
            {"bundle": str(result), "bytes": size, "sheets": list(ws.sheet_names),
             "description": description}
        )  # fmt: skip
        return
    click.echo(f"  ✓ Bundle saved: {result} ({size / 1024:.1f} KB)")
    click.echo(f"    Sheets: {len(ws.sheet_names)} | Description: {description or '(none)'}")


@main.command(name="open")
@click.argument("bundle", type=click.Path(exists=True))
@click.option("--info", "info_only", is_flag=True, help="Just show bundle info, don't open TUI")
@json_option()
def open_bundle(bundle: str, info_only: bool, as_json: bool):
    """Open a .sweet bundle (inspect or launch TUI).

    \b
    Examples:
        sweet open analysis.sweet --info
        sweet open analysis.sweet
    """
    if info_only:
        from .core.workspace import Workspace

        info = Workspace.inspect_bundle(bundle)
        if as_json:
            print_json(info)
            return
        manifest = info["manifest"]
        click.echo(f"  Bundle: {bundle}")
        click.echo(f"  Created: {manifest['created_at'][:19]}")
        click.echo(f"  Description: {manifest.get('description') or '(none)'}")
        click.echo(f"  File size: {info['file_size'] / 1024:.1f} KB")
        click.echo(f"  Sheets ({len(manifest['sheets'])}):")
        for s in manifest["sheets"]:
            shape = f"{s['shape'][0]}×{s['shape'][1]}"
            click.echo(f"    • {s['name']} ({shape}, {s['n_transforms']} transforms)")
    else:
        from .core.workspace import Workspace

        ws = Workspace.open(bundle)
        if as_json:
            print_json({"bundle": bundle, "sheets": list(ws.sheet_names), "active": ws.current_sheet_name})
            return
        click.echo(f"  ✓ Restored workspace from {bundle}")
        click.echo(f"    Sheets: {', '.join(ws.sheet_names)}")
        click.echo(f"    Active: {ws.current_sheet_name}")


# =============================================================================
# Semantic understanding commands
# =============================================================================


@main.command(name="semantic-types")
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    results = ws.semantic_types(min_confidence=min_confidence)

    if as_json:
        print_json(results)
    else:
        click.echo(f"  Semantic types for: {file}")
        click.echo(f"  {'Column':<25} {'Type':<15} {'Confidence':<12} Reasoning")
        click.echo(f"  {'─' * 25} {'─' * 15} {'─' * 12} {'─' * 30}")
        for r in results:
            conf = f"{r['confidence']:.0%}"
            click.echo(f"  {r['column']:<25} {r['semantic_type']:<15} {conf:<12} {r['reasoning']}")


@main.command(name="discover-joins")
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
    from .core.workspace import Workspace

    ws = Workspace()
    for f in files:
        ws.load(f)
    results = ws.discover_joins(min_confidence=min_confidence, min_overlap=min_overlap)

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


@main.command()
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.synthesize(rows=rows, seed=seed)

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


@main.command()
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    before_nulls = ws.df[column].null_count()
    ws.impute(column, method=method)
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


@main.command()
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.augment(kind)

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


@main.group()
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

    from .core.conventions import generate_default_yaml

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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.load_conventions(conventions_file)
    violations = ws.check_conventions()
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

    from .core.conventions import find_conventions_file, load_conventions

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


@main.command(name="nl")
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)

    if dry_run:
        result = ws.nl_translate(text)
        if result is None:
            raise Failed("Could not translate to a Polars expression.")
        if as_json:
            print_json(result)
            return
        click.echo(f"  Translation (confidence: {result['confidence']:.0%}):")
        click.echo(f"    {result['expression']}")
        click.echo(f"    Operation: {result['operation']}")
        return
    ws.nl_transform(text)
    if output:
        ws.export(output)
    if as_json:
        print_json({"text": text} | _made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Applied → {output} ({ws.df.height:,} rows)")
    else:
        click.echo(f"  ✓ Applied: {text}")
        click.echo(f"    Result: {ws.df.height:,} rows × {ws.df.width} columns")


@main.command(name="nl-pipeline")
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    ws.nl_pipeline(text)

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


@main.command(name="anomalies")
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    results = ws.explain_anomalies(z_threshold=z_threshold)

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


@main.command(name="relationships")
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
    from .core.workspace import Workspace

    if len(files) < 2:
        raise click.UsageError("Need at least 2 files to discover relationships.")

    ws = Workspace()
    for f in files:
        ws.load(f)

    results = ws.discover_relationships(min_match_rate=min_match)

    if as_json:
        print_json(results)
    elif not results:
        click.echo("  No relationships discovered between the loaded datasets.")
    else:
        click.echo(f"  Discovered {len(results)} relationship(s):")
        for i, r in enumerate(results, 1):
            click.echo(f"  {i}. {r['description']}")
            click.echo(f"     Match rate: {r['match_rate']:.0%} | Confidence: {r['confidence']:.0%}")


@main.command(name="auto-join")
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
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(left_file)
    left_name = ws.sheet_names[-1]
    ws.load(right_file)
    right_name = ws.sheet_names[-1]

    ws.auto_join(left_name, right_name, min_match_rate=min_match, join_type=join_type)

    if output:
        ws.export(output)
    if as_json:
        print_json(_made(ws.df, output))
    elif output:
        click.echo(f"  ✓ Auto-joined → {output} ({ws.df.height:,} rows × {ws.df.width} cols)")
    else:
        click.echo(f"  ✓ Auto-joined: {ws.df.height:,} rows × {ws.df.width} columns")


# =============================================================================
# Data quality validation commands
# =============================================================================


@main.command(name="validate")
@click.argument("file", type=click.Path(exists=True))
@click.option("--rules", "-r", required=True, type=click.Path(exists=True), help="YAML rules file")
@json_option()
def validate_cmd(file: str, rules: str, as_json: bool):
    """Validate a dataset against data quality rules.

    Exits 1 if a rule fails with severity error (warnings alone exit 0). A rule
    Sweet can't check (a check it doesn't know, or one that doesn't suit the
    column) fails as an error, rather than passing.

    \b
    Examples:
        sweet validate data.csv --rules rules.yaml
        sweet validate data.csv -r quality-checks.yaml --json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.validate_rules(rules)

    if result["rules_checked"] == 0:
        raise Failed(f"{rules} has no rules")

    if as_json:
        print_json(result)
    else:
        checked = result["rules_checked"]
        passed = result["rules_passed"]

        if not result["violations"]:
            click.echo(f"  ✓ All {checked} rules passed.")
        else:
            click.echo(
                f"  Checked {checked} rules: {passed} passed, {result['error_count']} error(s), "
                f"{result['warning_count']} warning(s), {result['info_count']} info"
            )
            icons = {"error": "✗", "warning": "⚠", "info": "ℹ"}
            for v in result["violations"]:
                click.echo(f"  {icons[v['severity']]} [{v['severity']}] {v['rule_name']}: {v['message']}")
                if v.get("sample_values"):
                    samples = ", ".join(_sample(s) for s in v["sample_values"])
                    click.echo(f"    Samples: {samples}")

    if result["error_count"] > 0:
        raise SystemExit(1)


def _sample(value) -> str:
    """A sample value as validate prints it: text quoted, so that spaces show; null as null."""
    if value is None:
        return "null"
    return repr(value) if isinstance(value, str) else str(value)


# ---------------------------------------------------------------------------
# recipe commands
# ---------------------------------------------------------------------------


@main.group()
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
    from .core.recipes import list_recipes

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

    from .core.recipes import BUILTIN_RECIPES, execute_recipe, load_recipe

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


# =============================================================================
# Plugins
# =============================================================================


@main.group()
def plugins():
    """See the installed plugins (packages that add steps, readers, viewer panels, and
    more), check them, and start a new one."""


@plugins.command(name="list")
@json_option()
def plugins_list(as_json: bool):
    """List the installed plugins: what each adds, and why any didn't load.

    \b
    Examples:
        sweet plugins list
        SWEET_PLUGINS=0 sweet plugins list
    """
    from .core import plugins as found

    every = sorted(found.plugins(), key=lambda p: p.builtin)  # (Sweet's own last)
    if as_json:
        print_json({"enabled": found.enabled(), "plugins": [p.to_dict() for p in every]})
        return
    if not found.enabled():
        click.echo("  Plugins are off (SWEET_PLUGINS=0): none is loaded but Sweet's own")
    for plugin in every:
        _say_plugin(plugin)
        if plugin.error:
            click.echo(f"      {plugin.error}")
        if plugin.hint:
            click.echo(f"      → {plugin.hint}")
    if all(p.builtin for p in every):
        click.echo("  No other plugins are installed. `sweet plugins new NAME` starts one.")


def _say_plugin(plugin, mark: str | None = None) -> None:
    """A plugin's line (its name and package, marked as loaded or not, or with `mark`),
    and what it adds."""
    package = " ".join(x for x in (plugin.dist, plugin.version) if x)
    if plugin.builtin:
        package = "built in"
    line = f"{plugin.name} ({package})" if package else plugin.name
    if mark is None:
        mark = {"loaded": "✓", "failed": "✗"}.get(plugin.state, "○")
        line += {"failed": ": didn't load", "off": ": off"}.get(plugin.state, "")
    click.echo(f"  {mark} {line}")
    adds = plugin.adds()
    if adds:
        click.echo("      " + " · ".join(f"{what}: {', '.join(n)}" for what, n in adds.items()))


@plugins.command(name="doctor")
@click.argument("pipeline_file", required=False, type=click.Path(exists=True, dir_okay=False))
@json_option()
def plugins_doctor(pipeline_file: str | None, as_json: bool):
    """Check the installed plugins: why one didn't load, and what's wrong with what one
    adds (a step that can't run, an example line that doesn't read, a missing package).
    Given a pipeline, check that what it needs is here too. Exits 1 when it finds a
    problem.

    \b
    Examples:
        sweet plugins doctor
        sweet plugins doctor clean.sweet.yaml
    """
    from .core import plugins as found

    checkups = sorted(found.doctor(), key=lambda c: c.plugin.builtin)  # (Sweet's own last)
    of_pipeline: list[str] = []
    if pipeline_file:
        from yaml12 import parse_yaml

        try:
            data = parse_yaml(Path(pipeline_file).read_text())
        except Exception as e:
            raise Failed(f"{pipeline_file} doesn't read as YAML: {_message(e)}") from e
        if not isinstance(data, dict):
            raise Failed(f"{pipeline_file} isn't a pipeline (a mapping of its source, steps, ...)")
        of_pipeline = found.check_pipeline(data)
    problems = sum(len(c.problems) for c in checkups) + len(of_pipeline)
    if as_json:
        out = {
            "enabled": found.enabled(),
            "plugins": [c.to_dict() for c in checkups],
            "problems": problems,
        }
        if pipeline_file:
            out["pipeline"] = {"path": pipeline_file, "problems": of_pipeline}
        print_json(out)
    else:
        for checkup in checkups:
            _say_plugin(checkup.plugin, "✗" if checkup.problems else "✓")
            for i, problem in enumerate(checkup.problems):
                click.echo(f"      ✗ {problem}")
                if i == 0 and checkup.plugin.hint:  # (What to do about its not loading)
                    click.echo(f"        → {checkup.plugin.hint}")
            for note in checkup.notes:
                click.echo(f"      · {note}")
        if all(c.plugin.builtin for c in checkups):
            click.echo("  No other plugins are installed")
        if pipeline_file:
            click.echo(f"  {'✗' if of_pipeline else '✓'} {pipeline_file}")
            for problem in of_pipeline:
                click.echo(f"      ✗ {problem}")
        if problems:
            click.echo(f"\n  {problems} problem{'s' if problems != 1 else ''}")
        elif checkups or pipeline_file:
            click.echo("\n  No problems")
    if problems:
        raise SystemExit(1)


@plugins.command(name="new")
@click.argument("name")
@click.option(
    "--dir", "directory", type=click.Path(file_okay=False), help="Its folder (default: NAME)"
)
@json_option()
def plugins_new(name: str, directory: str | None, as_json: bool):
    """Start a plugin: a package to change, with one of each thing a plugin can add (a
    step, a reader, a target for `sweet compile`, and a viewer panel), the entry point
    Sweet finds it by, and its tests.

    \b
    Examples:
        sweet plugins new sweet-geo
        sweet plugins new sweet-geo --dir plugins/geo
    """
    from . import __version__
    from .core import plugin_template

    folder = Path(directory or name)
    try:
        dist, module, plugin = plugin_template.names(name)
        written = plugin_template.write(name, folder, __version__)
    except (ValueError, FileExistsError) as e:
        raise Failed(str(e)) from e
    if as_json:
        print_json(
            {"name": plugin, "package": dist, "module": module, "folder": str(folder),
             "written": [str(p) for p in written]}
        )  # fmt: skip
        return
    click.echo(f"  ✓ The plugin {plugin} ({dist}) is in {folder}")
    for path in written:
        click.echo(f"  → {path}")
    click.echo(f"  Install it with `pip install -e {folder}`, then `sweet plugins list` shows it")


if __name__ == "__main__":
    main()
