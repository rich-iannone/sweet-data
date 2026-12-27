import functools
import json
import os
import re
import sys
from pathlib import Path

import click

from .core.display import counted, shape_text
from .core.registry import Registry

#: Subcommands plugins add (with `sweet.plugin.command`): `sweet NAME` runs one, beside
#: Sweet's own
CLI_COMMANDS: Registry[click.Command] = Registry("command")

#: What a plugin's subcommand can be called
_COMMAND_NAME = re.compile(r"[a-z][a-z0-9_-]*")

#: The commands that moved to the sweet-labs plugin, so `sweet NAME` says what to install
LABS = frozenset(
    {
        "anomalies",
        "augment",
        "auto-join",
        "conventions",
        "discover-joins",
        "impute",
        "memory",
        "nl",
        "nl-pipeline",
        "pipeline",
        "recipe",
        "relationships",
        "scan",
        "semantic-types",
        "serve",
        "synthesize",
    }
)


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


def union_option(command):
    """`--union-by-name`: read the files of a glob or folder whose columns differ."""
    return click.option(
        "--union-by-name",
        is_flag=True,
        help="Read a glob's or folder's files by their columns' names, with nulls where a "
        "file hasn't a column (their columns can differ)",
    )(command)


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
        if positional and not self._is_command(args[positional[0]]):
            ctx.meta["sweet_targets"] = [args[i] for i in positional]
            args = [a for i, a in enumerate(args) if i not in positional]
        return super().parse_args(ctx, args)

    def _is_command(self, name: str) -> bool:
        """Whether `name` is a subcommand: Sweet's, a plugin's, or one sweet-labs has (a
        path to open can't be a plugin's, so the plugins load only for a word)."""
        if name in self.commands or name in LABS:
            return True
        return bool(_COMMAND_NAME.fullmatch(name)) and name in CLI_COMMANDS

    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted({*self.commands, *CLI_COMMANDS})

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name in self.commands:
            return self.commands[cmd_name]
        if cmd_name in CLI_COMMANDS:
            return CLI_COMMANDS.get(cmd_name)
        if cmd_name in LABS and not ctx.resilient_parsing:
            raise click.UsageError(
                f"`sweet {cmd_name}` is in the sweet-labs plugin, with Sweet's other "
                "experimental features: pip install sweet-labs",
                ctx,
            )
        return None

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
            name = ctx.invoked_subcommand
            command = self.get_command(ctx, name) if name else None
            raise Failed(_for_command(e, name, command)) from e


def _for_command(error: BaseException, name: str | None, command: click.Command | None) -> str:
    """An error's message, saying what to do as command `name` can: open one of a
    database's tables (with --table, or, without it, from a file of its own), or read a
    glob's files whose columns differ (with --union-by-name, or into one file)."""
    import shlex

    from .core.sources import ColumnsDiffer, ManyTables

    params = {p.name for p in command.params} if command is not None else set()
    if isinstance(error, ManyTables):
        # (`export`'s --table is the table it writes to)
        if "table" in params and name != "export":
            return error.saying("pass --table")
        first = error.tables[0]
        return error.saying(
            f"sweet {name} reads one, from a file of its own (sweet load "
            f"{shlex.quote(error.label)} --table {shlex.quote(first)} -e {shlex.quote(first + '.parquet')})"
        )
    if isinstance(error, ColumnsDiffer) and "union_by_name" not in params:
        where = shlex.quote(error.target or "FILES")
        return error.saying(
            f"sweet load {where} --union-by-name -e all.parquet makes one file of them, "
            f"matching the columns by their names, for sweet {name} to read"
        )
    return _message(error)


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
@union_option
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
    union_by_name: bool,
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
            union_by_name=union_by_name,
        )
    except KeyboardInterrupt:
        click.echo("\nGoodbye!")


@main.command(name="mcp")
@click.option("--attach", "attach", help="Attach to the running session with this name")
@click.option("--headless", is_flag=True, help="Don't attach to a viewer; work in a private session")
@click.option("--launch", "launch", multiple=True, help="Open a viewer on this data in a pane beside the agent (Rex, tmux, Zellij, WezTerm, kitty, or iTerm2), then attach")
@click.option("--labs", is_flag=True, help="Also expose the sweet-labs plugin's larger tool set (headless only)")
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
        from .session.mcp import legacy_tools, serve
    except ImportError as e:
        raise Failed(
            f"The MCP server needs the 'mcp' package ({e}). Install it with: pip install 'sweet-data[mcp]'"
        ) from e
    if labs:
        try:
            legacy_tools()
        except RuntimeError as e:
            raise Failed(str(e)) from None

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


@main.group(name="sessions", invoke_without_command=True)
@json_option()
# (For `sessions forward`, over SSH from another machine: the socket, and its token)
@click.option("--with-token", is_flag=True, hidden=True)
@click.pass_context
def sessions_cmd(ctx, as_json: bool, with_token: bool):
    """List running viewer sessions that agents and other viewers can attach to (and reach
    one on another machine, with `sessions forward`).

    \b
    Examples:
        sweet sessions
        sweet sessions forward gpu-box
    """
    if ctx.invoked_subcommand is not None:
        return
    from .session import list_sessions

    found = list_sessions()
    if as_json:
        keys = ("name", "pid", "cwd", "title", "started")  # (Not the socket or its token)
        keys += ("socket", "token") if with_token else ()
        print_json([{key: getattr(info, key) for key in keys} for info in found])
        return
    if not found:
        click.echo("  No running sessions. Start one with `sweet <data>`.")
        return
    for info in found:
        click.echo(f"  {info.name:<20} pid {info.pid:<7} {info.cwd}  {info.title}")


@sessions_cmd.command(name="forward")
@click.argument("host")
@click.argument("name", required=False)
@click.option(
    "--remote-sweet",
    default="sweet",
    show_default=True,
    help="The command that runs Sweet on HOST, like 'uvx --from sweet-data sweet'",
)
def sessions_forward(host: str, name: str | None, remote_sweet: str):
    """Reach a session running on another machine (HOST, as ssh knows it: an HPC login
    node, a cloud VM), from this one, until Ctrl+C.

    SSH forwards a socket here to the session's (NAME, or the most recent one there), and
    it's listed here as NAME@HOST: an agent attaches to it with `sweet mcp --attach
    NAME@HOST`, and you with `sweet attach NAME@HOST`. Only the data the agent asks for,
    or the screen, travels.

    \b
    Examples:
        sweet sessions forward gpu-box
        sweet sessions forward me@login.hpc.example.edu demo
        sweet sessions forward vm --remote-sweet 'uvx --from sweet-data sweet'
    """
    import signal

    from .session.forward import Forward

    forward = Forward(host, name, sweet=remote_sweet)
    try:
        info = forward.start()
    except ConnectionError as e:
        raise Failed(str(e)) from None
    click.echo(f"  Forwarding {info.title} as {info.name}")
    click.echo(f"    An agent attaches with:  sweet mcp --attach {info.name}")
    click.echo(f"    You attach with:         sweet attach {info.name}")
    click.echo("  Ctrl+C stops forwarding.")
    previous = signal.signal(signal.SIGTERM, lambda *_: forward.stop())
    try:
        while forward.running:
            forward.process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        forward.stop()
        signal.signal(signal.SIGTERM, previous)
    click.echo(f"  Stopped forwarding {info.name}")


@main.command(name="attach")
@click.argument("name", required=False)
@click.option("--as", "as_name", help="Your name, as the others see it (default: your user name)")
@click.option("--ssh", "ssh_host", metavar="HOST", help="Attach to a session on HOST, over SSH")
@click.option(
    "--remote-sweet",
    default="sweet",
    show_default=True,
    help="With --ssh: the command that runs Sweet on HOST, like 'uvx --from sweet-data sweet'",
)
def attach_cmd(name: str | None, as_name: str | None, ssh_host: str | None, remote_sweet: str):
    """Join a running session (NAME, or the most recent) from this terminal, as another
    viewer.

    Each viewer has its own cursor, sheet, and panels; one at a time has control, to
    change the data (at first, the viewer the session started in). ^ asks for control,
    and gives it to the one asking (or takes it back, at the session's own viewer).

    With --ssh, the session runs on HOST (an HPC login node, a cloud VM): this runs
    `sweet attach` there, so only the screen travels.

    \b
    Examples:
        sweet attach
        sweet attach demo --as sam
        sweet attach demo --ssh gpu-box
    """
    if ssh_host:
        from .session.attach import over_ssh

        command = over_ssh(ssh_host, name, as_name, remote_sweet)
        try:
            os.execvp(command[0], command)
        except OSError as e:
            raise Failed(f"Couldn't run ssh: {e}") from None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise Failed("sweet attach needs a terminal (its keys and its screen)")
    from .session.attach import attach
    from .session.client import RemoteError

    try:
        visited = attach(name, as_name=as_name)
    except (ConnectionError, OSError, RemoteError) as e:
        raise Failed(_message(e)) from None
    errors = [s for s in visited.said if s.get("type") == "error"]
    for said in visited.said:
        text = str(said.get("text") or "").rstrip()
        if text:
            click.echo(text, err=said.get("type") == "error")
    if errors:
        raise click.exceptions.Exit(2)


@main.command(name="web")
@click.argument("targets", nargs=-1)
@click.option("--attach", "session_name", help="Serve the running session with this name")
@click.option("--host", default="localhost", show_default=True, help="The address to listen on")
@click.option("--port", default=8000, show_default=True, type=int, help="The port to listen on")
@click.option(
    "--as",
    "as_name",
    default="web",
    show_default=True,
    help="The name each browser's viewer is known by (web, web-2, ...)",
)
def web_cmd(
    targets: tuple[str, ...], session_name: str | None, host: str, port: int, as_name: str
):
    """Open the viewer in a browser: TARGETS, in a new session, or a running session.

    Without TARGETS, it's the session named with --attach, or the most recent. Each browser
    tab is another viewer of the session, as `sweet attach` is. The link
    printed has a token: anyone with it can work in the session (and open files as you),
    so keep it to yourself. On a remote machine, keep the default host and forward the
    port (ssh -L 8000:localhost:8000 HOST) rather than listening on a network.

    \b
    Examples:
        sweet web sales.parquet
        sweet web --attach demo
        sweet web data.csv --port 8080
    """
    from .session.web import LOCAL, NoWeb, run

    if targets and session_name:
        raise click.UsageError("Give TARGETS to open, or --attach a running session: not both")
    if host not in LOCAL:
        click.echo(
            f"  Listening on {host}: the page and its token travel unencrypted. On a remote "
            f"machine, ssh -L {port}:localhost:{port} reaches it more safely.",
            err=True,
        )
    try:
        run(
            targets=list(targets) or None,
            session=session_name,
            host=host,
            port=port,
            name=as_name,
        )
    except NoWeb as e:
        raise Failed(str(e)) from None
    except (ConnectionError, OSError) as e:
        raise Failed(_message(e)) from None


@main.group(name="audit")
def audit_cmd():
    """Check and export a project's audit log: every session's record of what people and
    agents did (kept in .sweet/audit.jsonl once the project has a .sweet/policy.yaml)."""


def _audit_log(path: str | None):
    from .core.audit import NoLog, find_log

    if path is not None:
        return Path(path)
    try:
        return find_log()
    except NoLog as e:
        raise Failed(str(e)) from None


@audit_cmd.command(name="verify")
@click.argument("path", required=False, type=click.Path(exists=True, dir_okay=False))
@json_option()
def audit_verify(path: str | None, as_json: bool):
    """Check that no entry in the audit log (PATH, or the project's) was changed, removed,
    or moved. Exits 1 if one was.

    Each session's entries form a chain, each holding the hash of the one before: a change
    breaks its chain from there on. Entries removed from a chain's end look as if its
    session stopped sooner, so keep a chain's head hash (--json has it) elsewhere to check
    those too.

    \b
    Examples:
        sweet audit verify
        sweet audit verify .sweet/audit.jsonl --json
    """
    from .core.audit import verify

    log = _audit_log(path)
    try:
        chains = verify(log)
    except ValueError as e:
        raise Failed(str(e)) from None
    broken = [c for c in chains if not c["intact"]]
    if as_json:
        print_json({"path": str(log), "intact": not broken, "chains": chains})
    else:
        entries = sum(c["entries"] for c in chains)
        try:  # (The project's own log, from in it, as .sweet/audit.jsonl)
            shown = log.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            shown = log
        click.echo(
            f"  {shown}: {counted(len(chains), 'chain')}, {counted(entries, 'entry', 'entries')}"
        )
        for chain in chains:
            when = (chain["began"] or "")[:16].replace("T", " ")
            state = "intact" if chain["intact"] else f"BROKEN at entry {chain['broken_at']}"
            entries = counted(chain["entries"], "entry", "entries")
            click.echo(f"  {chain['chain']:<12}  {when:<16}  {entries:<9}  {state}")
        click.echo("  Intact." if not broken else f"  {counted(len(broken), 'chain')} broken.")
    if broken:
        raise click.exceptions.Exit(1)


@audit_cmd.command(name="export")
@click.argument("path", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--output",
    "-o",
    "output_path",
    help="Write the entries to this file (.jsonl, .json, .csv, .parquet, .xlsx, ...), not stdout",
)
@click.option("--chain", help="Only this session's chain (or chains starting so)")
@click.option(
    "--author", help="Only this author's entries: human, agent (any of either), or agent:NAME"
)
@click.option("--since", help="Only entries from this time on (ISO 8601: 2026-12-01, or a time)")
@json_option()
def audit_export(
    path: str | None,
    output_path: str | None,
    chain: str | None,
    author: str | None,
    since: str | None,
    as_json: bool,
):
    """Export the audit log's entries (PATH's, or the project's), as JSON Lines to stdout or
    to a file, with whether each one's chain holds up to it (`intact`).

    \b
    Examples:
        sweet audit export --author agent
        sweet audit export --since 2026-12-01 -o audit.csv
    """
    from datetime import datetime

    from .core.audit import records, write

    log = _audit_log(path)
    when = None
    if since is not None:
        try:
            when = datetime.fromisoformat(since)
        except ValueError:
            raise click.BadParameter(f"'{since}' isn't an ISO 8601 time", param_hint="'--since'")
    try:
        rows = records(log, chain=chain, author=author, since=when)
    except ValueError as e:
        raise Failed(str(e)) from None
    if output_path is None:
        if as_json:
            print_json(rows)
        else:
            for row in rows:
                click.echo(json.dumps(row, ensure_ascii=False))
        return
    try:
        write(rows, output_path)
    except (OSError, ValueError) as e:
        raise Failed(_message(e)) from None
    if as_json:
        print_json({"path": output_path, "entries": len(rows)})
    else:
        click.echo(f"  Wrote {counted(len(rows), 'entry', 'entries')} to {output_path}")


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
@click.option("--table", help="For a database (or a workbook, or a bundle), the table to peek at")
@click.option("--format", "input_format", help="The input's format (detected by default)")
@click.option("--width", type=click.IntRange(min=20), help="Fit the table to this many characters (default: the terminal's, or 120)")
@click.option("--budget", type=click.IntRange(min=0), default=2000, show_default=True, help="Stay under about this many tokens, showing fewer rows (then columns); 0 for no limit")
@union_option
@json_option()
def peek_cmd(
    target: str,
    show: int,
    columns: str | None,
    table: str | None,
    input_format: str | None,
    width: int | None,
    budget: int,
    union_by_name: bool,
    as_json: bool,
):
    """Print a table's columns and first rows as text: a look without the viewer.

    Each column's header has its name, type, share of nulls, and a sparkline of
    its values (over all the rows, as in the viewer), and the first rows follow,
    fitted to the terminal's width. Columns that don't fit are listed below.

    The output stays under --budget tokens (about four bytes each), for an agent
    reading it: with too many rows for that, fewer show, then fewer columns. With
    --json, it gives each column's type, nulls, distinct values (estimated past a
    million rows), range, and sparkline, and the first rows (as many as the budget
    allows).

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
        opened = open_sources(
            target, format=input_format, table=table, stdin=stdin, union_by_name=union_by_name
        )
    except (FileNotFoundError, ValueError) as e:
        raise Failed(_message(e)) from e
    worksheets = 0
    if len(opened) > 1 and opened[0].database.default_table() is not None:
        # (A workbook is read at its first worksheet, as a command reading one table reads it)
        worksheets, opened = len(opened), opened[:1]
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
    if source.database is not None and source.name != source.database.name:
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
                    "distinct": stats[name].n_unique,
                    "distinct_exact": stats[name].distinct_exact,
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
    title = f"{label}: {shape_text(rows, head.width)}"
    if worksheets:
        title += f" (the first of {worksheets} worksheets: --table reads another)"
    click.echo(draw(head, total=rows, stats=stats, title=title, width=width, budget=budget or None))


@main.command()
@click.argument("source")
@click.option("--name", "-n", type=str, default=None, help="Sheet name.")
@click.option(
    "--format", "fmt", type=str, default=None, help="Force format (csv, parquet, json, etc.)"
)
@click.option("--query", "-q", type=str, default=None, help="SQL query (for database sources).")
@click.option("--table", type=str, default=None, help="Table name (for a database, a workbook, or a bundle).")
@click.option("--selector", type=int, default=0, help="Table index (for web pages with multiple tables).")
@click.option("--export", "-e", "export_path", type=click.Path(), help="Export result to file.")
@click.option("--show", type=int, default=5, show_default=True, help="Rows to preview when not exporting")
@union_option
@json_option()
def load(source: str, name: str | None, fmt: str | None, query: str | None, table: str | None, selector: int, export_path: str | None, show: int, union_by_name: bool, as_json: bool):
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
    ws.load(
        source,
        name=name,
        format=fmt,
        query=query,
        table=table,
        selector=selector,
        union_by_name=union_by_name,
    )
    df = ws.df
    if export_path:
        ws.export(export_path)
    if as_json:
        print_json(
            {"name": ws.current_sheet.name, "rows": df.height, "columns": df.width, "schema": _schema(df),
             "output": export_path, "head": [] if export_path else _head(df, show)}
        )  # fmt: skip
        return
    click.echo(f"  ✓ Loaded: {ws.current_sheet.name} ({shape_text(df.height, df.width)})")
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
    click.echo(f"  ✓ Exported {shape_text(*ws.shape)} to: {dest}")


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
            click.echo(f"  ✓ {expr} → {shape_text(*ws.shape)}")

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
    rows (no TUI). For each column's statistics, the sweet-labs plugin has `sweet scan`.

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
    click.echo(f"  Shape: {shape_text(*info['shape'])}")
    click.echo("  Schema:")
    for col, dtype in info["schema"].items():
        nulls = info["null_counts"].get(col, 0)
        null_str = f" ({nulls:,} nulls)" if nulls > 0 else ""
        click.echo(f"    {col:<20} {dtype}{null_str}")
    click.echo(_preview(ws.df, 5))


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("sql")
@click.option("--export", "-e", "export_path", type=click.Path(), help="Export result to file")
@click.option("--show", type=int, default=10, help="Rows to preview when not exporting")
@json_option()
def query(file: str, sql: str, export_path: str | None, show: int, as_json: bool):
    """Run a SQL query against a data file via DuckDB (no TUI).

    The table is named after the file (`orders` for orders.csv); a database's tables
    (and a workbook's worksheets, and a bundle's sheets) each have their own name. Without
    --export, the result's first rows show (--show of them).

    \b
    Examples:
        sweet query orders.csv "SELECT region, COUNT(*) AS n FROM orders GROUP BY region"
        sweet query shop.duckdb "SELECT * FROM orders JOIN customers USING (customer_id)"
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.read_sheets(file)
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

    Identifies dates, emails, URLs, integers, booleans, and numbers written as text
    ($1,234.50, 15%, 1,250 g) in string columns. Also flags potential PII columns. Exits 1 when it finds any, so a script can stop on
    it.

    \b
    Examples:
        sweet detect-types data.csv
        sweet detect-types data.csv --format json
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.detect_types()
    found = [s for s in result["suggestions"] if s["detected_type"] or s["pii"]]

    if as_json:
        print_json(result)
    else:
        click.echo(f"  Type Detection: {result['name']}")
        for s in found:
            pii_flag = " ⚠ PII" if s["pii"] else ""
            if s["detected_type"]:
                click.echo(
                    f"    {s['column']:<20} {s['current_type']:<10} → "
                    f"detected: {s['detected_type']} "
                    f"(confidence: {s['confidence']:.0%}){pii_flag}"
                )
                if s["suggestion"]:
                    click.echo(f"      {'':20} Suggestion: {s['suggestion']}")
            else:
                click.echo(f"    {s['column']:<20} {s['current_type']:<10}{pii_flag}")
        if not found:
            click.echo("    No type suggestions or PII flags detected.")
    if found:
        raise SystemExit(1)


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
    0). Exits 1 when it finds an outlier, so a script can stop on it.

    \b
    Examples:
        sweet detect-outliers data.csv
        sweet detect-outliers data.csv --method zscore --threshold 3.0
    """
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file)
    result = ws.detect_outliers(method=method, threshold=threshold)
    found = [col for col in result["columns"] if col["n_outliers"] > 0]

    if as_json:
        print_json(result)
    else:
        click.echo(
            f"  Outlier Detection: {result['name']} (method={result['method']}, threshold={result['threshold']})"
        )
        if not found:
            click.echo("    No outliers detected.")
        for col in found:
            click.echo(
                f"    {col['column']:<20} {counted(col['n_outliers'], 'outlier')} "
                f"[bounds: {col['lower_bound']:.4g} – {col['upper_bound']:.4g}]"
            )
            if col["outlier_indices"]:  # (Counted from 1, as in the viewer)
                rows = col["outlier_indices"]
                idx_str = ", ".join(f"{i + 1:,}" for i in rows[:10])
                more = f", and {len(rows) - 10:,} more" if len(rows) > 10 else ""
                click.echo(f"      {'':20} rows: {idx_str}{more}")
    if found:
        raise SystemExit(1)


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--table", help="For a database (or a workbook, or a bundle), the table to describe")
@click.option("--width", type=click.IntRange(min=20), help="Wrap to this many characters (default: the terminal's, or 120)")
@union_option
@json_option()
def describe(file: str, table: str | None, width: int | None, union_by_name: bool, as_json: bool):
    """Describe a table in plain English: its shape, types, missing values, numbers'
    ranges, categories, and duplicates (no TUI).

    Each sentence starts a line, and lines wrap to the terminal (or --width). With
    --json, the description is one line.

    \b
    Examples:
        sweet describe data.csv
        sweet describe shop.duckdb --table orders
    """
    from .core.text_table import output_width
    from .core.workspace import Workspace

    ws = Workspace()
    ws.load(file, table=table, union_by_name=union_by_name)
    if as_json:
        description = ws.describe()
        print_json({"rows": ws.df.height, "columns": ws.df.width, "description": description})
    else:
        click.echo(ws.describe(width=width or output_width()))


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
@click.option(
    "--steps", "-s", multiple=True,
    help="An agent step to run first, by name, as `sweet run FILE STEPS` takes them (repeatable)",
)
@click.option("--recipe", "-r", type=str, default=None, help="Recipe to run before generating.")
@json_option()
def generate(
    file: str, fmt: str, output: str | None, name: str | None, steps: tuple, recipe: str | None,
    as_json: bool,
):  # fmt: skip
    """Generate production-ready pipeline code from data transforms.

    Optionally run a recipe or agent steps (detect_and_cast_types,
    trim_whitespace, ...) first, then export the transform history as a
    standalone script. For steps written as lines, as `sweet do` takes
    them, `sweet codegen` prints their code.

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
    result = None
    if recipe:
        registry = RecipeRegistry()
        r = registry.get(recipe)
        if r is None:
            raise Failed(f"Unknown recipe: '{recipe}'")
        agent = DataAgent(workspace=ws, validate_between_steps=False)
        result = agent.run_recipe(r)
    elif steps:
        agent = DataAgent(workspace=ws, validate_between_steps=False)
        result = agent.run_steps(list(steps))
    if result is not None and not result.success:
        # (A step it doesn't know, or one that failed, isn't left out of the code unsaid)
        failed = [s for s in result.steps if s.status.value in ("failed", "rolled_back")]
        said = [(s.error or s.message or "failed").strip() for s in failed]
        said = [e if s.step_name in e else f"{s.step_name}: {e}" for s, e in zip(failed, said)]
        hint = " (`sweet codegen FILE STEPS` takes steps written as lines, as `sweet do` does)"
        raise Failed("; ".join(said) + hint * bool(steps))

    code = ws.generate_pipeline(format=fmt, source=file, output=output, name=name)
    if as_json:
        print_json({"format": fmt, "code": code})
    else:
        click.echo(code)


@main.command(name="detect-pii")
@click.argument("file", type=click.Path(exists=True))
@json_option(legacy="format")
def detect_pii(file: str, as_json: bool):
    """Detect columns likely containing PII (no TUI). Exits 1 when it finds any, so a
    script can stop on it.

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
    if result["has_pii"]:
        raise SystemExit(1)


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
            click.echo(f"  {counted(len(suggestions), 'suggestion')}:")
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
    click.echo(f"    {shape_text(*result['shape'])}")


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
@union_option
@json_option()
def vc_diff(
    file1: str,
    file2: str | None,
    key: tuple[str, ...],
    fmt: str,
    sample: int,
    union_by_name: bool,
    as_json: bool,
):
    """Diff two datasets (schema, added/removed/changed rows, changed cells).

    Inputs can be any files, globs, or URLs Sweet can open. With one file,
    it's compared with its last commit (see `sweet commit`). Without --key,
    rows are compared whole, so a changed row is one removed and one added
    (and the same rows in another order are reordered). Exits 1 if the data
    changed, 0 if not, and 2 if they can't be compared.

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
        def read(target):
            return open_source(target, lazy=True, union_by_name=union_by_name).frame

        if file2 is None:
            before = _last_commit(file1).snapshot.lazy()
            after = read(file1)
        else:
            before, after = read(file1), read(file2)
        result = diff_frames(before, after, key=list(key) or None, whole_rows=not key)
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
    from .core.diff import example_text

    click.echo(f"  {result.summary()}")
    click.echo(f"  rows: {result.rows_before:,} → {result.rows_after:,}")
    if result.key:
        click.echo(
            f"  added {result.rows_added:,} · removed {result.rows_removed:,} · "
            f"changed {result.rows_changed:,} · unchanged {result.rows_unchanged:,}"
        )
    elif result.whole_rows:
        click.echo(
            f"  added {result.rows_added:,} · removed {result.rows_removed:,} · "
            f"unchanged {result.rows_unchanged:,}"
        )
        if result.rows_added or result.rows_removed:
            click.echo(
                "  (rows are compared whole: a changed row is one removed and one added; "
                "--key matches them)"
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
            click.echo(f"    {example_text(ex)}")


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
@union_option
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
    union_by_name: bool,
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
    _replay_pipeline(
        target,
        input_path,
        output_path,
        as_json,
        show,
        output_format,
        lazy,
        plot_only,
        union_by_name,
    )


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
    union_by_name: bool = False,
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
            # (And a glob's files by their columns' names, as the pipeline's were read)
            by_name = union_by_name or (not input_path and bool(source.get("union_by_name")))
            frame = open_source(
                target,
                format=None if input_path else source.get("format"),
                lazy=lazy,
                table=source.get("table") if database else None,
                query=source.get("query") if database else None,
                union_by_name=by_name,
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
        f"{shape_text(rows, first.width)} in {elapsed:.2f}s",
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
    """"3 steps", or with table steps, "3 steps and 2 table steps"."""
    said = counted(steps, "step")
    return said + (f" and {counted(table_steps, 'table step')}" if table_steps else "")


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
@click.option("--table", help="For a database (or a workbook, or a bundle), run on this table")
@click.option("--format", "input_format", help="The input's format (detected by default)")
@click.option(
    "--lazy/--eager",
    default=None,
    help="Force lazy scanning or in-memory loading (default: lazy for large or remote data)",
)
@click.option("--show", type=int, default=10, help="Rows to preview when not writing output")
@union_option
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
    union_by_name: bool,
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
        _read_one(ws, target, input_format, table, union_by_name, lazy=lazy)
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
        f"  ✓ {_counted(applied, len(table_steps))} on {target}: "
        f"{shape_text(rows, first.width)} in {elapsed:.2f}s",
        err=aside,
    )
    if save_path:
        click.echo(
            f"  ✓ Pipeline saved: {save_path} (replay it with `sweet run {save_path}`)", err=aside
        )
    _say_output(output_path, saves_table, text, first, show, rows)


def _read_one(
    ws, target: str, fmt: str | None, table: str | None, union_by_name: bool, *, lazy=None
) -> None:
    """Read `target` (or stdin, for -) into `ws`: one table of it, for steps to run on."""
    stdin = sys.stdin.buffer if target == "-" else None
    sheets = ws.read_sheets(
        target, format=fmt, lazy=lazy, table=table, stdin=stdin, union_by_name=union_by_name
    )
    # (A workbook is read at its first worksheet, the sheet that's active)
    if len(sheets) > 1 and ws._sources[sheets[0]].get("format") != "excel":
        raise click.UsageError(
            f"{target} has {len(sheets)} tables ({', '.join(sheets)}): pass --table"
        )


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
    from .core.pipeline import Pipeline
    from .core.table_steps import r_save, r_untranslated

    if save_as and target not in ("polars", "python", "r"):
        raise click.UsageError("--save-as is for --to polars, python, or r")
    pipeline = Pipeline.load(pipeline_file)
    code = _compiled(pipeline, target, save_as=save_as, source_name=source_name)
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


def _compiled(pipeline, target: str, *, save_as: str | None = None, source_name: str = "raw") -> str:
    """A pipeline's code for `sweet compile --to` `target`."""
    from .core.pipeline import EXPORTERS, TARGETS
    from .core.steps import NotExportable

    try:
        if target in TARGETS:
            return {
                "polars": lambda: pipeline.to_polars_script(output=save_as),
                "python": lambda: pipeline.to_python_script(output=save_as),
                "r": lambda: pipeline.to_r_script(output=save_as),
                "sql": pipeline.to_sql,
                "dbt": lambda: pipeline.to_dbt(source_name=source_name),
                "marimo": pipeline.to_marimo,
            }[target]()
        return _plugin_export(target, EXPORTERS.get(target), pipeline)
    except NotExportable as e:
        raise Failed(str(e)) from e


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


@main.command()
@click.argument("target")
@click.argument("steps", nargs=-1)
@click.option(
    "--to", "to", type=_Targets(), default="polars",
    help="The code to write, as `sweet compile --to` does (by default, a Polars script)",
)  # fmt: skip
@click.option("--table", help="For a database (or a workbook, or a bundle), read this table")
@click.option("--format", "input_format", help="The input's format (detected by default)")
@union_option
@json_option()
def codegen(
    target: str,
    steps: tuple[str, ...],
    to: str,
    table: str | None,
    input_format: str | None,
    union_by_name: bool,
    as_json: bool,
):
    """Print the code that reads a file, URL, or database, and runs steps on it.

    The steps are written as lines, as `sweet do` takes them; without any, the
    code reads the data, as Sweet does. It's a Polars script, or what --to says.
    To keep the steps, `sweet do --save` saves them as a pipeline, which `sweet
    run` replays and `sweet compile` writes as code.

    \b
    Examples:
        sweet codegen orders.csv
        sweet codegen orders.csv "filter revenue > 0" "sort revenue desc"
        sweet codegen orders.csv "aggregate by region: revenue = sum(revenue)" --to sql
        sweet codegen shop.duckdb --table orders "dedupe on order_id"
    """
    from .core.steps import StepError
    from .core.workspace import Workspace

    ws = Workspace()
    try:
        _read_one(ws, target, input_format, table, union_by_name, lazy=True)
        if steps:
            ws.do("\n".join(steps))
    except (StepError, ValueError, FileNotFoundError) as e:
        raise Failed(str(e)) from e
    code = _compiled(ws.pipeline(), to)
    if as_json:
        print_json({"to": to, "steps": len(ws.pipeline().active_steps), "code": code})
    else:
        click.echo(code, nl=not code.endswith("\n"))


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
    """Save a dataset, or a pipeline with its data, as a shareable .sweet bundle.

    A pipeline (a .sweet.yaml file) reads its data as `sweet run` does, and the
    bundle keeps the data with the pipeline's steps, to be edited again when
    `sweet open` opens it. In the viewer, saving as .sweet keeps every sheet.

    \b
    Examples:
        sweet share sales.csv sales-analysis
        sweet share data.csv my-bundle -d "Cleaned Q4 data"
        sweet share orders.sweet.yaml orders
    """
    from .core.pipeline import PIPELINE_SUFFIX
    from .core.workspace import Workspace

    ws = Workspace()
    if file.endswith(PIPELINE_SUFFIX):
        ws.read_pipeline(file)
    else:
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
@click.option("--info", "info_only", is_flag=True, help="Just show bundle info, don't open the viewer")
@json_option()
def open_bundle(bundle: str, info_only: bool, as_json: bool):
    """Open a .sweet bundle in the viewer, each sheet with its steps (or describe it).

    A bundle is what `sweet share` (or saving as .sweet in the viewer) makes. Its sheets'
    steps can be edited again, and the sheet it was saved on is shown. With --json, it
    says what it holds instead (and with --info, without reading its data).

    \b
    Examples:
        sweet open analysis.sweet
        sweet open analysis.sweet --info
    """
    from .core.workspace import Workspace

    if info_only:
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
            shape = shape_text(*s["shape"])
            click.echo(f"    • {s['name']} ({shape}, {counted(s['n_transforms'], 'step')})")
    elif as_json:
        ws = Workspace.open(bundle)
        print_json({"bundle": bundle, "sheets": list(ws.sheet_names), "active": ws.current_sheet_name})
    else:
        Workspace.inspect_bundle(bundle)  # (A file that isn't a bundle fails here, not in the viewer)
        from .ui.viewer import run_viewer

        try:
            run_viewer([bundle])
        except KeyboardInterrupt:
            click.echo("\nGoodbye!")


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
            click.echo(f"  ✓ {'The rule' if checked == 1 else f'All {checked} rules'} passed.")
        else:
            click.echo(
                f"  Checked {counted(checked, 'rule')}: {passed} passed, "
                f"{counted(result['error_count'], 'error')}, "
                f"{counted(result['warning_count'], 'warning')}, {result['info_count']} info"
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
        import textwrap

        from .core.text_table import output_width

        said = " · ".join(f"{what}: {', '.join(n)}" for what, n in adds.items())
        wrapped = textwrap.wrap(
            said,
            width=max(output_width() - 1, 40),
            initial_indent="      ",
            subsequent_indent="        ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        click.echo("\n".join(wrapped))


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
