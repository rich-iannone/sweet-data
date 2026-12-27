"""Scenes recorded in a real terminal: a scratch Rex session, with its panes side by side.

A scene with `rex: true` runs in a Rex session of its own (never one of the person's): its
first pane runs the scripted agent (`tools/demo/agent.py`) on the scene's `chat`, in the
working directory, and a pane opened beside it (the viewer `launch_session` opens, say)
joins it on the right. The screen is captured as it changes, in real time, so the player
shows how long things take. Sweet comes from the `sweet` on sys.path (a base's, for
"before" captures), for the agent's server and the panes it or the person opens.

Scene keys, besides `id`, `title`, `note`, and `compare`:

    rex: true
    panes: [[cols, rows], ...]  each pane's size, left to right
    chat: [turns]               the agent's turns (see tools/demo/agent.py)
    server_env: {name: value}   changes to the agent's server's environment (null: unset)
    server_args: [args]         more of `sweet mcp`'s arguments, for the agent's server
    plugins: [folders]          plugins to install, as in other scenes, for the agent's
                                server and shell and the panes it or the person opens
    steps[]:
      send: keys                first, the person types these in the rightmost pane (the
                                viewer, say): characters, or names like enter, escape, and down,
                                space-separated
      pane: n                   send them to the nth pane from the left instead (the agent's
                                is 0)
      turn: n                   wait until the chat's turn n is over
      until: regex              and until this is on screen (giving up after `timeout`)
      settle: seconds           then let the screen settle (default 0.8)
      caption, highlight        as in other scenes (highlights: `match` or `region`)
      hold: seconds             the last step's time on screen (others last until the next)
      still, compare            as in other scenes
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.cells import get_character_cell_size
from rich.style import Style
from rich.text import Text

from ..keys import written
from .capture import (
    HOLD,
    KEY_GAP,
    _cell_style,
    _keys,
    plugin_paths,
    resolve_highlights,
    row_line,
    row_text,
)

FG, BG = "#e0e0e0", "#1e1e1e"
#: Between panes
DIVIDER = ["│", "#454545", BG, "", 1]
#: How often the screen is captured, and how long a step waits for its text by default
TICK, TIMEOUT = 0.12, 30.0
#: What `send` types for named keys
SENT = {
    "enter": "\r", "escape": "\x1b", "space": " ", "tab": "\t", "backspace": "\x7f",
    "up": "\x1b[A", "down": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D",
    "home": "\x1b[H", "end": "\x1b[F",
}  # fmt: skip


def _rex(*args: str) -> str:
    done = subprocess.run(["rex", *args], check=True, capture_output=True, text=True)
    return done.stdout


def vt_cells(vt: str, cols: int, rows: int) -> list[list[list[Any]]]:
    """A pane captured with `rex capture --format=vt` as rows of cells (as `screen_cells`
    makes them), its screen being the last `rows` lines."""
    lines = vt.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [line.rstrip("\r") for line in lines[-rows:]]
    lines += [""] * (rows - len(lines))
    out = []
    for line in lines:
        text = Text.from_ansi(line)
        styles = [Style.null()] * len(text.plain)
        for span in text.spans:
            for i in range(span.start, min(span.end, len(styles))):
                styles[i] = styles[i] + span.style
        cells: list[list[Any]] = []
        for ch, style in zip(text.plain, styles, strict=True):
            size = get_character_cell_size(ch)
            if size == 0 and cells:
                cells[-1][0] += ch
                continue
            cells.append([ch, *_cell_style(style, FG, BG), size])
            if size == 2:
                cells.append(["", *_cell_style(style, FG, BG), 0])
        cells = cells[:cols]
        cells += [[" ", FG, BG, "", 1] for _ in range(cols - len(cells))]
        out.append(cells)
    return out


def _python(source: Path, tmp: Path, plugins: list[str] = ()) -> str:
    """A Python that imports `sweet` from `source`, its `plugins` from theirs (their src
    folders), and the rest from this one's packages.

    A pane gets none of its opener's environment (PYTHONPATH included), and
    `launch_session` runs the `sweet` script beside the server's Python, so under this
    process's Python a base's agent would open this tree's viewer (the editable install).
    This one has no `sweet` script, so the viewer runs `python -m sweet` with it, and since
    its packages are added by a path, their .pth files (the editable install's finder)
    aren't read. (All its site-packages: under `uv run --with`, this Python's own has only
    the extras, and the project's is another, added by a .pth.)"""
    venv = tmp / "py"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    site = next((venv / "lib").glob("python*/site-packages"))
    packages = [p for p in sys.path if Path(p).name == "site-packages"]
    (site / "demo.pth").write_text("\n".join([str(source), *plugins, *packages]) + "\n")
    return str(venv / "bin" / "python")


def _blocks(session: str) -> list[str]:
    """The session's blocks, left to right."""
    found: list[tuple[float, str]] = []

    def walk(node: dict[str, Any]) -> None:
        if "block_id" in node:
            found.append((node["rect"][0], node["block_id"]))
        for key in ("before", "after"):
            if key in node.get("split", {}):
                walk(node["split"][key])

    layout = json.loads(_rex("session", "inspect", session, "--json"))
    walk(layout["windows"][0]["layers"][0]["layout"])
    return [block for _, block in sorted(found)]


def run_rex_scene(scene: dict[str, Any], workdir: Path) -> dict[str, Any]:
    import sweet

    if shutil.which("rex") is None:
        raise RuntimeError("Rex scenes need the `rex` command")
    sizes = [tuple(size) for size in scene.get("panes", [[80, 30]])]
    width = sum(cols for cols, _ in sizes) + len(sizes) - 1
    height = max(rows for _, rows in sizes)
    source = Path(sweet.__file__).resolve().parents[1]
    tmp = Path(tempfile.mkdtemp(dir="/tmp", prefix="swd"))  # (Short, for unix sockets)
    (tmp / "sessions").mkdir()
    chat = tmp / "chat.json"
    chat.write_text(
        json.dumps(
            {
                "turns": scene["chat"],
                "server_env": scene.get("server_env", {}),
                "server_args": scene.get("server_args", []),
            }
        )
    )
    plugins = plugin_paths(scene.get("plugins", []), workdir)
    progress = tmp / "progress"
    env = {
        "PYTHONPATH": str(source),  # This `sweet` (a base's may come with older demo tools)
        "SWEET_SESSIONS_DIR": str(tmp / "sessions"),
        "SWEET_DEMO_PROGRESS": str(progress),
    }
    created = json.loads(
        _rex(
            # (Kept open, so an agent that fails leaves its error on screen)
            "new", f"sweet-demo-{scene['id']}", "--json", "--keep-open", "--cwd", str(workdir),
            *[f"--env={name}={value}" for name, value in env.items()],
            "--", _python(source, tmp, plugins), str(Path(__file__).with_name("agent.py")), str(chat),
        )
    )  # fmt: skip
    session = created["session_id"]
    sized: set[str] = set()
    shots: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    presses: list[dict[str, Any]] = []  # (The keycast's keys)
    began = time.perf_counter()

    def now() -> float:
        return round(time.perf_counter() - began, 3)

    def tick() -> list[list[list[Any]]]:
        """Capture the screen, and keep it as a shot if it changed."""
        panes = []
        for n, block in enumerate(_blocks(session)):
            cols, rows = sizes[min(n, len(sizes) - 1)]  # (Any more are cut off)
            if block not in sized:
                size = json.dumps({"columns": cols, "rows": rows})
                _rex("block", "call", "-s", session, "-b", block, "resize", size)
                sized.add(block)
            vt = _rex("capture", "-s", session, "-b", block, "--format=vt")
            panes.append(vt_cells(vt, cols, rows))
        # (As wide as all the panes from the start: the ones still to open are blank)
        cells = []
        for y in range(height):
            row: list[list[Any]] = []
            for n, pane in enumerate(panes):
                if n:
                    row.append(list(DIVIDER))
                row += pane[y] if y < len(pane) else [[" ", FG, BG, "", 1]] * len(pane[0])
            cells.append((row + [[" ", FG, BG, "", 1]] * (width - len(row)))[:width])
        lines = [row_line(row, BG) for row in cells]
        if not shots or shots[-1]["lines"] != lines:
            shots.append({"time": now(), "size": [width, height], "lines": lines})
        return cells

    def turns_done() -> int:
        try:
            return int(progress.read_text() or 0)
        except (OSError, ValueError):
            return 0

    def watch(seconds: float) -> list[list[list[Any]]]:
        """Keep capturing the screen for a while."""
        until = time.perf_counter() + seconds
        cells = tick()
        while time.perf_counter() < until:
            time.sleep(TICK)
            cells = tick()
        return cells

    try:
        cells = tick()
        for step in scene.get("steps", []):
            keys = []
            for n, key in enumerate(_keys(step.get("send", []))):
                if n:
                    cells = watch(KEY_GAP)
                try:
                    pane = _blocks(session)[step.get("pane", -1)]
                    _rex("send", "-s", session, "-b", pane, SENT.get(key, key))
                except subprocess.CalledProcessError:
                    # The pane's program has exited (as a base's failing command does)
                    print(f"  couldn't send {key!r}: the pane has exited", file=sys.stderr)
                    break
                keys.append(written(key))
                presses.append({"time": now(), "label": keys[-1]})
                cells = tick()
            end = time.perf_counter() + step.get("timeout", TIMEOUT)
            pattern = re.compile(step["until"]) if step.get("until") else None
            while turns_done() < step.get("turn", 0) or (
                pattern and not any(pattern.search(row_text(r)[0]) for r in cells)
            ):
                if time.perf_counter() > end:
                    if turns_done() < step.get("turn", 0):
                        screen = "\n".join(row_text(r)[0].rstrip() for r in cells)
                        raise RuntimeError(f"turn {step['turn']} didn't finish:\n{screen}")
                    print(f"  {step['until']!r} didn't appear", file=sys.stderr)
                    break
                time.sleep(TICK)
                cells = tick()
            start = now()
            cells = watch(step.get("settle", 0.8))
            caption = step.get("caption")
            steps.append(
                {
                    "time": start,
                    "shown": shots[-1]["time"],
                    "hold": step.get("hold", HOLD if caption else 1.0),
                    "shot": len(shots) - 1,
                    "keys": keys,
                    "calls": [],
                    "caption": caption,
                    "still": step.get("still", caption is not None),
                    "compare": step.get("compare", True),
                    "took": None,
                    "highlights": resolve_highlights(None, cells, step.get("highlight")),
                }
            )
    finally:
        subprocess.run(["rex", "kill", session], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
    # A step lasts until the next one starts, and the last for its hold
    for step, following in zip(steps, steps[1:], strict=False):
        step["hold"] = round(max(following["time"] - step["shown"], 0.5), 3)
    duration = max(steps[-1]["shown"] + steps[-1]["hold"], shots[-1]["time"]) if steps else now()
    return {
        "id": scene["id"],
        "size": shots[-1]["size"],
        "fg": FG,
        "bg": BG,
        "duration": round(duration, 3),
        "shots": shots,
        "steps": steps,
        "keys": presses,
    }
