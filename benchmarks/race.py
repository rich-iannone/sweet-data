"""Race Sweet against other terminal data viewers on the same large file.

Each tool runs in a pseudo-terminal (120×40) whose output feeds a terminal emulator
(pyte), and the race reads the screen to time, for each tool:

- first rows:  from launch until the header and the first rows are on screen
- last row:    from launch until the last row is on screen, pressing the tool's key for
               the bottom once rows show (and again each half second, for tools that are
               still loading, whose bottom moves)
- sort:        from the key that sorts by fare, largest first, until the screen is full of
               the largest fare (96.99), once the tool has loaded everything
- peak memory: the most memory the tool's process used (its maximum resident set size)

Times count from when the screen output arrives, so the emulator's own work isn't
counted. The tools are found on PATH (or given with --sweet, --visidata, --tabiew, and
--csvlens); one that isn't found is skipped. csvlens reads only CSV.

Usage:
    uv run --with pyte python benchmarks/race.py --rows 10_000_000 --data-dir /tmp/sweet-bench
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import select
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import termios
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyte

from bench_viewer import make_data

COLS, LINES = 120, 40


@dataclass(frozen=True)
class Tool:
    """How to drive one viewer: its keys for the bottom, the top, sorting, and quitting.

    `sort` maps a format to the keys that sort the fare column (the third), largest
    first: groups sent a moment apart, from the last of which the sort is timed.
    """

    name: str
    program: str
    formats: tuple[str, ...]
    bottom: str
    top: str
    sort: dict[str, list[str]]
    quit: str


TOOLS = {
    "sweet": Tool(
        "Sweet",
        "sweet",
        ("parquet", "csv"),
        bottom="G",
        top="g",
        sort={"parquet": ["ll", "S"], "csv": ["ll", "S"]},
        quit="q",
    ),
    "visidata": Tool(
        "VisiData",
        "vd",
        ("parquet", "csv"),
        bottom="gj",
        top="gk",
        # (CSV columns are text until typed: % makes fare a float, so it sorts as one)
        sort={"parquet": ["ll", "]"], "csv": ["ll", "%]"]},
        quit="gq",
    ),
    "tabiew": Tool(
        "tabiew",
        "tw",
        ("parquet", "csv"),
        bottom="G",
        top="g",
        # (`:` opens the command palette, and "o " in it an ORDER BY)
        sort={f: [":", "o ", "fare DESC", "\r"] for f in ("parquet", "csv")},
        quit="Q",
    ),
    "csvlens": Tool(
        "csvlens",
        "csvlens",
        ("csv",),
        bottom="G",
        top="g",
        # (TAB selects columns; J sorts by one, ascending, and again, descending)
        sort={"csv": ["\t", "ll", "JJ"]},
        quit="q",
    ),
}


class _Screen(pyte.Screen):
    """A pyte screen that answers the terminal reports it knows (the cursor position and
    the device attributes), as some tools wait for an answer before they draw."""

    def __init__(self, columns: int, lines: int, fd: int) -> None:
        super().__init__(columns, lines)
        self._fd = fd

    def write_process_input(self, data: str) -> None:
        os.write(self._fd, data.encode())


def _controlling_tty() -> None:
    os.setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


def _rss(pid: int) -> int:
    """The resident memory (bytes) of a process, now."""
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) * 1024


class Terminal:
    """A program running in a pseudo-terminal, and the screen it draws.

    The process is reaped with `os.wait4` (never `Popen.poll`), for its peak memory.
    """

    def __init__(self, command: list[str], memory_cap: int) -> None:
        master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", LINES, COLS, 0, 0))
        env = {
            **os.environ,
            "TERM": "xterm-256color",
            "COLORTERM": "truecolor",
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
        }
        self.start = time.perf_counter()
        self.process = subprocess.Popen(
            command, stdin=slave, stdout=slave, stderr=slave, env=env,
            preexec_fn=_controlling_tty, close_fds=True,
        )  # fmt: skip
        os.close(slave)
        self.fd = master
        self.screen = _Screen(COLS, LINES, master)
        self.stream = pyte.ByteStream(self.screen)
        self.memory_cap = memory_cap
        self.over_cap = False
        self.usage: object | None = None  # Resource usage, once reaped
        self.changed = self.start  # When the latest screen output arrived
        self._checked = 0.0

    @property
    def alive(self) -> bool:
        if self.usage is None:
            pid, _, usage = os.wait4(self.process.pid, os.WNOHANG)
            if pid:
                self.usage = usage
                self.process.returncode = 0  # (So Popen doesn't wait for it again)
        return self.usage is None

    def pump(self, timeout: float = 0.01) -> None:
        """Read what the program drew (waiting up to `timeout` seconds for something)."""
        ready, _, _ = select.select([self.fd], [], [], timeout)
        while ready:
            arrived = time.perf_counter()
            try:
                data = os.read(self.fd, 1 << 16)
            except OSError:  # (The program exited)
                break
            if not data:
                break
            self.stream.feed(data)
            self.changed = arrived
            ready, _, _ = select.select([self.fd], [], [], 0)
        now = time.perf_counter()
        if now - self._checked > 0.5 and self.alive:
            self._checked = now
            if _rss(self.process.pid) > self.memory_cap:
                self.over_cap = True
                os.kill(self.process.pid, signal.SIGKILL)

    @property
    def text(self) -> str:
        return "\n".join(self.screen.display)

    def send(self, keys: str) -> float:
        os.write(self.fd, keys.encode())
        return time.perf_counter()

    def wait_for(
        self, done: Callable[[str], bool], timeout: float, *, again: str | None = None
    ) -> float | None:
        """When (as `perf_counter`) the output that made `done(text)` true arrived, or
        None if it didn't in `timeout` seconds. `again`: keys to send each half second."""
        deadline = time.perf_counter() + timeout
        sent = time.perf_counter()
        while time.perf_counter() < deadline and self.alive:
            self.pump()
            if done(self.text):
                return self.changed
            if again and time.perf_counter() - sent > 0.5:
                sent = self.send(again)
        return None

    def settle(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end and self.alive:
            self.pump()

    def finish(self, quit_keys: str) -> int:
        """Quit (or kill) the program, and return its peak memory in bytes."""
        if self.alive:
            self.send(quit_keys)
            end = time.perf_counter() + 10
            while time.perf_counter() < end and self.alive:
                self.pump()
        if self.alive:
            os.kill(self.process.pid, signal.SIGKILL)
            _, _, self.usage = os.wait4(self.process.pid, 0)
            self.process.returncode = 0
        os.close(self.fd)
        # (ru_maxrss is in bytes on macOS, and kilobytes on Linux)
        return self.usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@dataclass
class Result:
    first_rows: float | None = None
    last_row: float | None = None
    sort: float | None = None
    memory: int | None = None
    note: str = ""
    screen: str = ""  # What was on screen when a step failed


def race(tool: Tool, program: str, path: Path, fmt: str, rows: int, args) -> Result:
    """One run of `tool` on `path`."""
    last_id = re.compile(r"(?<![\d,.])" + f"{rows - 1:,}".replace(",", ",?") + r"(?![\d,.])")
    first_id = re.compile(r"(?<![\d,.])0[^\w.,-]+CMT\b")  # trip 0, of vendor CMT
    result = Result()
    term = Terminal([program, str(path)], args.memory_cap)
    try:
        shown = term.wait_for(lambda t: "fare" in t and "CMT" in t and "VTS" in t, args.timeout)
        if shown is None:
            result.note = "no rows"
            return result
        result.first_rows = shown - term.start
        # The bottom, pressed again while the tool loads (VisiData and csvlens read on)
        term.send(tool.bottom)
        found = term.wait_for(lambda t: bool(last_id.search(t)), args.timeout, again=tool.bottom)
        if found is None:
            result.note = "no last row"
            return result
        result.last_row = found - term.start
        term.send(tool.top)
        term.wait_for(lambda t: bool(first_id.search(t)), 30)
        keys = tool.sort[fmt]
        for group in keys[:-1]:
            term.send(group)
            term.settle(0.3)
        pressed = term.send(keys[-1])
        sorted_at = term.wait_for(lambda t: t.count("96.99") >= 10, args.timeout)
        if sorted_at is None:
            result.note = "no sort"
            return result
        result.sort = sorted_at - pressed
        term.settle(0.2)
    finally:
        if result.note:
            result.screen = term.text
        result.memory = term.finish(tool.quit)
        if term.over_cap:
            result.note = f"over {args.memory_cap / 2**30:.0f} GB, stopped"
    return result


def version(program: str) -> str:
    try:
        out = subprocess.run([program, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "?"
    return (out.stdout or out.stderr).strip().splitlines()[0] if out.stdout or out.stderr else "?"


def _seconds(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value * 1000:,.0f} ms" if value < 1 else f"{value:,.1f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=lambda s: int(s.replace("_", "")), default=10_000_000)
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/sweet-bench"))
    parser.add_argument("--formats", default="parquet,csv")
    parser.add_argument("--tools", default=",".join(TOOLS))
    parser.add_argument("--repeat", type=int, default=1, help="runs per tool (the median)")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per step")
    parser.add_argument("--show", action="store_true", help="print the screen when a step fails")
    parser.add_argument(
        "--memory-cap", type=lambda s: int(float(s) * 2**30), default=12 * 2**30,
        help="GB a tool may use before it's stopped",
    )  # fmt: skip
    for key, tool in TOOLS.items():
        parser.add_argument(f"--{key}", help=f"path to {tool.name} (default: {tool.program})")
    args = parser.parse_args()

    files = make_data(args.rows, args.data_dir)
    print(f"{args.rows:,} rows · {COLS}×{LINES} · {args.repeat} run(s) each, the median\n")
    for fmt in args.formats.split(","):
        path = files[fmt]
        path.read_bytes()  # (Into the OS's file cache, so no tool reads it cold)
        print(f"{fmt} ({path.stat().st_size / 2**20:,.0f} MB)")
        print(f"  {'tool':<28} {'first rows':>11} {'last row':>11} {'sort':>11} {'memory':>9}")
        for key in args.tools.split(","):
            tool = TOOLS[key]
            program = shutil.which(getattr(args, key) or tool.program)
            if fmt not in tool.formats or program is None:
                continue
            runs = [race(tool, program, path, fmt, args.rows, args) for _ in range(args.repeat)]

            def median(name: str) -> float | None:
                values = [getattr(r, name) for r in runs if getattr(r, name) is not None]
                return statistics.median(values) if values else None

            memory = median("memory")
            notes = sorted({r.note for r in runs if r.note})
            print(
                f"  {tool.name + ' ' + version(program).split()[-1]:<28}"
                f" {_seconds(median('first_rows')):>11} {_seconds(median('last_row')):>11}"
                f" {_seconds(median('sort')):>11}"
                f" {(f'{memory / 2**20:,.0f} MB' if memory else '–'):>9}"
                + (f"  ({'; '.join(notes)})" if notes else "")
            )
            for run in runs if args.show else []:
                if run.screen:
                    print(run.screen)
        print()


if __name__ == "__main__":
    main()
