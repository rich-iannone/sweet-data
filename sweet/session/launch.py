"""Opening a viewer in a pane beside the agent, in whatever terminal the agent runs in.

The terminal is known from the environment the agent's process inherited. Multiplexers
come first, since they run inside a terminal (a tmux pane in Rex is tmux's to split). Each
launcher splits the agent's own pane where it can and leaves the focus there, so what the
person types still goes to the chat.

    launcher = open_pane(viewer_command("agent-1", ["sales.csv"]))
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

Env = Mapping[str, str]

#: Finds the session the agent's own iTerm2 pane is in (by the id in $ITERM_SESSION_ID, else
#: the current one), splits it, starts the viewer there, and gives the focus back
ITERM_SCRIPT = """
on run argv
    set targetId to item 1 of argv
    set commandLine to item 2 of argv
    tell application "iTerm2"
        set found to missing value
        repeat with w in windows
            repeat with t in tabs of w
                repeat with s in sessions of t
                    if (id of s) is targetId then set found to s
                end repeat
            end repeat
        end repeat
        if found is missing value then set found to current session of current window
        tell found to set newSession to (split vertically with same profile)
        tell newSession to write text commandLine
        tell found to select
    end tell
end run
"""


class LaunchError(Exception):
    """No pane could be opened. The message says why."""


@dataclass(frozen=True)
class Launcher:
    name: str
    detect: Callable[[Env], bool]
    #: The commands that open the pane (the first) and then tidy up, such as moving the
    #: focus back (the rest, which may fail without failing the launch)
    commands: Callable[[list[str], str, Env], list[list[str]]]
    #: What to tell the person when the terminal refuses
    hint: str = ""


def _tmux(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    split = ["tmux", "split-window", "-h", "-d", "-c", cwd]
    if env.get("TMUX_PANE"):
        split += ["-t", env["TMUX_PANE"]]
    return [[*split, shlex.join(command)]]


def _zellij(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    return [
        [
            "zellij", "run", "--direction", "right", "--cwd", cwd, "--close-on-exit",
            "--name", "sweet", "--", *command,
        ]
    ]  # fmt: skip


def _rex(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    # (A block's full id also names its session, which commands otherwise take from
    # $REX_SESSION)
    block = env["REX_BLOCK"]
    return [
        [
            "rex", "split", "-s", block, "-b", block, "--cwd", cwd, "--focus=false",
            "--label", "sweet", "--shell=none", "--", *command,
        ]
    ]  # fmt: skip


def _wezterm(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    pane = env["WEZTERM_PANE"]
    return [
        [
            "wezterm",
            "cli",
            "split-pane",
            "--pane-id",
            pane,
            "--right",
            "--cwd",
            cwd,
            "--",
            *command,
        ],
        ["wezterm", "cli", "activate-pane", "--pane-id", pane],
    ]


def _kitty(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    kitten = ["kitten"] if shutil.which("kitten") or not shutil.which("kitty") else ["kitty"]
    return [
        [
            *kitten, "@", "launch", "--type=window", "--self", "--location=vsplit",
            "--keep-focus", f"--cwd={cwd}", *command,
        ]
    ]  # fmt: skip


def _iterm(command: list[str], cwd: str, env: Env) -> list[list[str]]:
    session = env.get("ITERM_SESSION_ID", "").partition(":")[2]
    line = f"cd {shlex.quote(cwd)} && exec {shlex.join(command)}"
    return [["osascript", "-e", ITERM_SCRIPT, session, line]]


#: In the order they're tried: the first one the environment names is used
LAUNCHERS = [
    Launcher("tmux", lambda env: bool(env.get("TMUX")), _tmux),
    Launcher("Zellij", lambda env: "ZELLIJ" in env, _zellij),
    Launcher("Rex", lambda env: bool(env.get("REX_BLOCK")), _rex),
    Launcher("WezTerm", lambda env: bool(env.get("WEZTERM_PANE")), _wezterm),
    Launcher(
        "kitty",
        lambda env: bool(env.get("KITTY_WINDOW_ID")),
        _kitty,
        hint="kitty opens panes for other programs only with remote control on: add "
        "`allow_remote_control yes` to kitty.conf",
    ),
    Launcher(
        "iTerm2",
        lambda env: env.get("TERM_PROGRAM") == "iTerm.app" or bool(env.get("ITERM_SESSION_ID")),
        _iterm,
        hint="macOS asks once to let the agent's terminal control iTerm2; allow it in "
        "System Settings › Privacy & Security › Automation",
    ),
]

NAMES = ", ".join(launcher.name for launcher in LAUNCHERS)


def detect(env: Env | None = None) -> Launcher | None:
    """The launcher for the terminal the environment says this process is in."""
    env = os.environ if env is None else env
    return next((launcher for launcher in LAUNCHERS if launcher.detect(env)), None)


def viewer_command(session: str, targets: list[str]) -> list[str]:
    """Starts a viewer on `targets` as session `session`, from this installation of Sweet
    (whose `sweet` may not be on the new pane's PATH), in the sessions directory this
    process uses."""
    script = Path(sys.executable).with_name("sweet")
    program = [str(script)] if script.is_file() else [sys.executable, "-m", "sweet"]
    directory = os.environ.get("SWEET_SESSIONS_DIR")
    env = ["env", f"SWEET_SESSIONS_DIR={directory}"] if directory else []
    return [*env, *program, "--session", session, *targets]


def open_pane(command: list[str], *, env: Env | None = None, cwd: str | None = None) -> Launcher:
    """Run `command` in a new pane beside the agent's, and return the launcher that did."""
    env = os.environ if env is None else env
    launcher = detect(env)
    if launcher is None:
        raise LaunchError(f"this terminal isn't one Sweet can open panes in ({NAMES})")
    first, *rest = launcher.commands(command, cwd or os.getcwd(), env)
    try:
        subprocess.run(first, check=True, capture_output=True, text=True, timeout=20)
    except FileNotFoundError as e:
        raise LaunchError(f"{launcher.name}'s `{first[0]}` command isn't on the PATH") from e
    except subprocess.TimeoutExpired as e:
        raise LaunchError(f"{launcher.name} didn't answer within 20 seconds") from e
    except subprocess.CalledProcessError as e:
        lines = (e.stderr or e.stdout or "").strip().splitlines()
        detail = lines[-1].strip() if lines else f"exit status {e.returncode}"
        hint = f". {launcher.hint}" if launcher.hint else ""
        raise LaunchError(f"{launcher.name} couldn't open a pane ({detail}){hint}") from e
    for argv in rest:
        try:
            subprocess.run(argv, capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return launcher
