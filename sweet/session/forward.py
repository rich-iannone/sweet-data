"""`sweet sessions forward`: a session on another machine, here, over SSH.

SSH forwards a socket here to the session's socket there (`ssh -N -L`), and the forward is
listed with this machine's sessions as `NAME@HOST`, so agents (`sweet mcp --attach`) and
viewers (`sweet attach`) reach it as they would one running here. The session's token
comes over the same SSH connection, from `sweet sessions --json --with-token` there.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .registry import SessionInfo, safe_name, sessions_dir, write_info

#: How long to wait for SSH to connect and forward the socket, in seconds
WAIT = 30.0


def remote_sessions(host: str, sweet: str = "sweet") -> list[dict[str, Any]]:
    """The sessions running on `host` (most recent first), with their sockets and tokens,
    as `sweet` (the command that runs Sweet there) lists them.

    Raises:
        ConnectionError: SSH couldn't run the command there, or it didn't list sessions.
    """
    command = shlex.join([*shlex.split(sweet), "sessions", "--json", "--with-token"])
    try:
        done = subprocess.run(
            ["ssh", "--", host, command],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=WAIT * 2,
        )
    except FileNotFoundError:
        raise ConnectionError("ssh isn't installed (it's needed to reach another machine)")
    except subprocess.TimeoutExpired:
        raise ConnectionError(f"ssh {host} didn't answer in {WAIT * 2:g}s") from None
    if done.returncode != 0:
        said = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
        raise ConnectionError(f"ssh {host} {command} failed: {said}")
    try:
        found = json.loads(done.stdout)
    except ValueError:
        found = None
    if not isinstance(found, list) or not all(isinstance(s, dict) for s in found):
        raise ConnectionError(
            f"{command} on {host} didn't list sessions (update Sweet there, or say how to "
            "run it with --remote-sweet)"
        )
    return found


class Forward:
    """A session on `host` (`name`, else the most recent one there), forwarded here while
    it runs (see `start` and `stop`)."""

    def __init__(self, host: str, name: str | None = None, *, sweet: str = "sweet") -> None:
        self.host, self.name, self.sweet = host, name, sweet
        self.process: subprocess.Popen | None = None
        self.info: SessionInfo | None = None
        self._listing: Path | None = None

    def start(self) -> SessionInfo:
        """Forward the session, and list it here: as it's listed, once SSH has connected.

        Raises:
            ConnectionError: There's no such session there, or SSH couldn't forward it.
        """
        found = remote_sessions(self.host, self.sweet)
        remote = next((s for s in found if self.name in (None, s.get("name"))), None)
        if remote is None or not remote.get("socket") or not remote.get("token"):
            raise ConnectionError(
                f"No running Sweet session{f' named {self.name!r}' if self.name else ''} on "
                f"{self.host}"
                + (f" (there: {', '.join(str(s.get('name')) for s in found)})" if found else "")
            )
        name = f"{remote['name']}@{safe_name(self.host)}"
        directory = sessions_dir()
        socket = directory / f"{name}.sock"
        socket.unlink(missing_ok=True)
        self.process = subprocess.Popen(
            [
                "ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "StreamLocalBindUnlink=yes",
                "-L", f"{socket}:{remote['socket']}", "--", self.host,
            ],
            stdin=subprocess.DEVNULL,
        )  # fmt: skip
        deadline = time.monotonic() + WAIT
        while not socket.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.stop()
                raise ConnectionError(f"ssh couldn't forward {remote['name']} from {self.host}")
            time.sleep(0.1)
        self.info = SessionInfo(
            name=name,
            socket=str(socket),
            token=str(remote["token"]),
            pid=self.process.pid,
            started=datetime.now(timezone.utc).isoformat(),
            cwd=f"{self.host}:{remote.get('cwd', '')}",
            title=f"{remote.get('title') or remote['name']} (on {self.host})",
        )
        self._listing = write_info(self.info, directory)
        return self.info

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        """Stop forwarding, and take the session off the list here."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self._listing is not None:
            self._listing.unlink(missing_ok=True)
        if self.info is not None:
            Path(self.info.socket).unlink(missing_ok=True)
