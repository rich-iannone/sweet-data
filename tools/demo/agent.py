"""A scripted agent for demos: a chat that drives `sweet mcp` over stdio, as an agent does.

    python tools/demo/agent.py chat.json

`chat.json` has the chat's `turns`, each shown in the terminal as it happens:

    {"say": text}               the person's message
    {"call": tool, "args": {}}  a tool call (dimmed while it runs), and the first `lines`
                                (default 2) of its result
    {"bash": command}           a shell command, run as an agent's shell tool runs one (with
                                no terminal, and `sweet` this Python's), and the first
                                `lines` (default 2) of its output, cut to the pane (or,
                                with `wrap: true`, wrapped if it fails, as an error's prose
                                is best shown); it's stopped after `timeout` seconds
                                (default 10)
    {"reply": text}             the agent's answer
    {"person": [args]}          the person runs `sweet args` in a pane beside the agent's
                                (or, with `beside: n`, beside the nth pane they opened),
                                with `env` added to its environment ({"USER": "ana"}, say)
    {"pause": seconds}          a wait (every turn is followed by one, of 1.5 s by default)

and optionally `server_env`, changes to the server's environment (a null removes a
variable), and `server_args`, more of its arguments (`--headless`, say). The server is this
Python's `sweet mcp --client claude`, given this process's environment, so it knows which
terminal it's in as it would under a real agent. After each turn, the turn's
number is written to $SWEET_DEMO_PROGRESS, and after the last the script waits (staying
attached) until the recorder closes its pane.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

PAUSE = 1.5
TYPE_GAP = 0.025

DIM, BOLD, RESET = "\x1b[2m", "\x1b[1m", "\x1b[0m"
GREEN, RED, PROMPT = "\x1b[32m", "\x1b[38;5;203m", "\x1b[48;5;236m"


def width() -> int:
    return shutil.get_terminal_size().columns


def wrap(text: str, indent: int) -> list[str]:
    """`text` in lines that fit the pane after `indent` (broken at spaces, not hyphens, so a
    result's JSON isn't broken inside an id)."""
    lines = []
    for paragraph in text.splitlines() or [""]:
        lines += textwrap.wrap(paragraph, width() - indent - 1, break_on_hyphens=False) or [""]
    return lines


async def say(text: str) -> None:
    """The person's message, typed out, on a band as wide as the pane (wrapped at words,
    so the band runs under every line)."""
    for n, line in enumerate(wrap(text, 2)):
        sys.stdout.write(f"{PROMPT}{DIM}{'> ' if n == 0 else '  '}{RESET}{PROMPT}")
        for ch in line:
            sys.stdout.write(ch)
            sys.stdout.flush()
            await asyncio.sleep(TYPE_GAP)
        sys.stdout.write(" " * max(width() - len(line) - 2, 0) + f"{RESET}\n")
    sys.stdout.write("\n")


def call_head(tool: str, args: dict[str, Any] | str) -> str:
    """`tool(args)`, cut to the pane; `args` as JSON, or as it is if it's text (a
    command)."""
    shown = args if isinstance(args, str) else ", ".join(
        f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in args.items()
    )  # fmt: skip
    head = f"{tool}({shown})"
    return head if len(head) <= width() - 3 else head[: width() - 5] + "…)"


def show_running(head: str) -> None:
    """A call's head, dimmed while it runs (it fits on a line, so it's redrawn after)."""
    sys.stdout.write(f"{DIM}● {head}{RESET}")
    sys.stdout.flush()


def show_call(
    head: str, result: str, error: bool, lines: int, *, output: bool = False, wrapped: bool = False
) -> None:
    """A call's head and the first `lines` of its result: wrapped, and dimmed, or, for a
    command's `output` (a table, say), as it is, cut to the pane (or `wrapped`)."""
    print(f"\r\x1b[2K{RED if error else GREEN}●{RESET} {BOLD}{head}{RESET}")
    cut = output and not wrapped
    body = [line[: width() - 5] for line in result.splitlines()] if cut else wrap(result, 5)
    if len(body) > lines:
        body = [*body[: lines - 1], f"… +{len(body) - lines + 1} lines"]
    for n, line in enumerate(body):
        style = RED if error and (n == 0 or not output) else "" if output else DIM
        print(f"  {DIM}{'⎿' if n == 0 else ' '}{RESET}  {style}{line}{RESET}")
    print()


def run_bash(command: str, timeout: float) -> tuple[str, bool]:
    """What `command` prints (its stdout, then its stderr), and whether it failed, run as an
    agent's shell tool runs one: its output piped, with no terminal, and stopped after
    `timeout` seconds. `sweet` is this Python's, as for `person_opens`."""
    words = shlex.split(command)
    if words[0] == "sweet":
        words = [sys.executable, "-m", "sweet", *words[1:]]
    process = subprocess.Popen(
        words, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=dict(os.environ, COLUMNS=str(width() - 5)), start_new_session=True,
    )  # fmt: skip
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return f"Command timed out after {timeout:g}s", True
    printed = (out + err).rstrip("\n")
    if process.returncode:
        return f"Exit code {process.returncode}\n{printed}", True
    return printed, False


def reply(text: str) -> None:
    for n, line in enumerate(wrap(text, 2)):
        print(f"{'●' if n == 0 else ' '} {line}")
    print()


#: How many panes the person has opened (each is labeled `person-N`, to open another beside)
OPENED = 0


def person_opens(args: list[str], more: dict[str, str] | None = None, beside: int = 0) -> None:
    """The person starts Sweet in a pane to the right (of the agent's, or of the `beside`th
    one they opened), as they would by hand, with `more` in its environment (kept open, so
    a command that fails, as a base's might, leaves its error on screen)."""
    global OPENED
    block = os.environ["REX_BLOCK"]
    env = [f"{name}={os.environ[name]}" for name in ("PYTHONPATH", "SWEET_SESSIONS_DIR")]
    env += [f"{name}={value}" for name, value in (more or {}).items()]
    OPENED += 1
    subprocess.run(
        ["rex", "split", "-s", block, "-b", f"person-{beside}" if beside else block,
         "--label", f"person-{OPENED}", "--cwd", os.getcwd(), "--focus=false", "--keep-open",
         "--shell=none", "--", "env", *env, sys.executable, "-m", "sweet", *args],
        check=True, capture_output=True,
    )  # fmt: skip


async def main(path: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    chat = json.loads(path.read_text())
    env = dict(os.environ)
    for name, value in chat.get("server_env", {}).items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    args = ["-m", "sweet", "mcp", "--client", "claude", *chat.get("server_args", [])]
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    progress = os.environ.get("SWEET_DEMO_PROGRESS")
    sys.stdout.write("\x1b[?25l")  # No cursor
    await asyncio.sleep(chat.get("intro", 0.8))
    with open(os.devnull, "w") as quiet:
        async with stdio_client(params, errlog=quiet) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                for n, turn in enumerate(chat["turns"], 1):
                    if "say" in turn:
                        await say(turn["say"])
                    elif "call" in turn:
                        head = call_head(turn["call"], turn.get("args", {}))
                        show_running(head)
                        result = await client.call_tool(turn["call"], turn.get("args", {}))
                        # (An image, the table as a PNG, say, is shown as Claude Code shows it)
                        text = "\n".join(
                            c.text if c.type == "text" else "[Image]" for c in result.content
                        )
                        show_call(head, text, bool(result.is_error), turn.get("lines", 2))
                    elif "bash" in turn:
                        head = call_head("Bash", turn["bash"])
                        show_running(head)
                        printed, failed = await asyncio.to_thread(
                            run_bash, turn["bash"], turn.get("timeout", 10)
                        )
                        show_call(
                            head, printed, failed, turn.get("lines", 2), output=True,
                            wrapped=failed and turn.get("wrap", False),
                        )  # fmt: skip
                    elif "reply" in turn:
                        reply(turn["reply"])
                    elif "person" in turn:
                        person_opens(turn["person"], turn.get("env"), turn.get("beside", 0))
                    sys.stdout.flush()
                    if progress:
                        Path(progress).write_text(str(n))
                    await asyncio.sleep(turn.get("pause", PAUSE))
                await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
