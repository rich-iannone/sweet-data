"""Record a demo script and write its page, bundles, and (with --png) stills.

    uv run python -m tools.demo demos/r1-look.yml [--base main] [--png] [--open]

Writes `demos/out/<script name>/index.html`, one `<scene>.termshow.json` bundle per scene,
and with --png, `stills/<scene>-<n>.png` for each still (with --captures, each scene's capture
too, `<scene>.capture.json`, from which `python -m tools.docs scenes` draws the docs' stills).
Scenes with `compare: true` are also recorded from the base ref (in a temporary git worktree)
and shown before and after.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def load_script(path: Path) -> dict[str, Any]:
    from yaml12 import parse_yaml

    script = parse_yaml(path.read_text())
    for n, scene in enumerate(script.get("scenes", []), 1):
        scene.setdefault("id", f"scene-{n}")
        scene.setdefault("size", script.get("size", [100, 30]))
    return script


def write_files(script: dict[str, Any], script_path: Path, workdir: Path) -> None:
    """Write the files the scenes open (or list in `files`, or install as `plugins`): from
    the script's `data` module (a `FILES` mapping of file names to functions that write
    them), or copied from beside the script. A URL (like trialforge://...) is opened as it
    is."""
    builders: dict[str, Any] = {}
    if script.get("data"):
        spec = importlib.util.spec_from_file_location(
            "demo_data", script_path.parent / script["data"]
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        builders = module.FILES
    for scene in script["scenes"]:
        rules = [scene["rules"]] if scene.get("rules") else []
        names = [*scene.get("open", []), *scene.get("files", []), *scene.get("plugins", [])]
        for name in [*names, *rules]:
            target = workdir / name
            if "://" in name or target.exists():
                continue
            if name in builders:
                builders[name](target)
            elif (script_path.parent / name).is_dir():
                shutil.copytree(script_path.parent / name, target)  # (A plugin's package)
            else:
                shutil.copy(script_path.parent / name, target)


def capture(
    script_path: Path, scene_ids: list[str] | None = None, keep_going: bool = False
) -> dict[str, dict]:
    """Record the script's scenes (all, or those in `scene_ids`) with the `sweet` on sys.path.
    With `keep_going`, a scene that fails is left out (an older checkout may not run it)."""
    from .capture import run_scene
    from .rex import run_rex_scene

    script = load_script(script_path)
    scenes = [s for s in script["scenes"] if scene_ids is None or s["id"] in scene_ids]
    results = {}
    with tempfile.TemporaryDirectory(prefix="sweet-demo-") as tmp:
        workdir = Path(tmp)
        write_files(script, script_path, workdir)
        for scene in scenes:
            print(f"  {scene['id']}", file=sys.stderr)
            try:
                if scene.get("rex"):
                    results[scene["id"]] = run_rex_scene(scene, workdir)
                else:
                    results[scene["id"]] = asyncio.run(run_scene(scene, workdir))
            except Exception as e:
                if not keep_going:
                    raise
                print(f"  {scene['id']} failed: {e!r}", file=sys.stderr)
    return results


def capture_base(script_path: Path, ref: str, scene_ids: list[str]) -> dict[str, dict]:
    """Record scenes from `ref`: its `sweet` (in a worktree) with this checkout's recorder."""
    with tempfile.TemporaryDirectory(prefix="sweet-demo-base-") as tmp:
        tree, out = Path(tmp) / "tree", Path(tmp) / "capture.json"
        subprocess.run(
            ["git", "worktree", "add", "--detach", "--quiet", str(tree), ref], cwd=ROOT, check=True
        )
        try:
            command = [
                sys.executable,
                "-m",
                "tools.demo",
                str(script_path),
                "--capture-to",
                str(out),
            ]
            command += ["--source", str(tree), "--scenes", ",".join(scene_ids)]
            done = subprocess.run(command, cwd=ROOT)
            return json.loads(out.read_text()) if done.returncode == 0 else {}
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT)


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip()


def build(args: argparse.Namespace) -> Path:
    from . import page, termshow

    script_path = args.script.resolve()
    script = load_script(script_path)
    out = (args.out or ROOT / "demos" / "out") / script_path.stem.removesuffix(".demo")
    out.mkdir(parents=True, exist_ok=True)

    branch = _git("branch", "--show-current") or "HEAD"
    sha = _git("rev-parse", "--short", "HEAD")
    dirty = " (with uncommitted changes)" if _git("status", "--porcelain") else ""
    base = args.base or script.get("base")
    compared = [s["id"] for s in script["scenes"] if s.get("compare")]

    print(f"Recording {script_path.name} on {branch}", file=sys.stderr)
    after = capture(script_path)
    before = {}
    if base and compared:
        print(f"Recording {len(compared)} scene(s) on {base}", file=sys.stderr)
        before = capture_base(script_path, base, compared)

    sections = []
    for n, scene in enumerate(script["scenes"], 1):
        data = termshow.manifest(after[scene["id"]], scene["title"])
        (out / f"{scene['id']}.termshow.json").write_text(json.dumps(data, separators=(",", ":")))
        if args.captures:
            # (With each shot's frame in the bundle, which `manifest` adds)
            kept = json.dumps(after[scene["id"]], separators=(",", ":"))
            (out / f"{scene['id']}.capture.json").write_text(kept)
        then = None
        if scene["id"] in before:
            then = (termshow.manifest(before[scene["id"]], scene["title"]), before[scene["id"]])
        sections.append(
            page.scene_html(n, scene, (data, after[scene["id"]]), then, (base or "", branch))
        )
    meta = (
        f"Recorded {dt.date.today():%Y-%m-%d} on <code>{branch}</code> at <code>{sha}</code>{dirty}"
    )
    if base and compared:
        meta += f" · “before” from <code>{base}</code>"
    index = out / "index.html"
    index.write_text(page.page_html(script, sections, meta))
    print(
        f"Wrote {index.relative_to(ROOT) if index.is_relative_to(ROOT) else index}", file=sys.stderr
    )

    if args.png:
        write_stills(index, out / "stills")
    if args.open:
        webbrowser.open(index.as_uri())
    return index


def write_stills(index: Path, folder: Path) -> None:
    """Each still on the page as a PNG (needs nokap and Chrome)."""
    import re

    import nokap

    folder.mkdir(exist_ok=True)
    ids = re.findall(r'<figure class="still" id="still-([^"]+)"', index.read_text())
    for still in ids:
        nokap.webshot(
            index,
            folder / f"{still}.png",
            selector=f"#still-{still}",
            vwidth=1320,
            vheight=900,
            zoom=2,
            expand=1,
            wait_js="document.fonts.ready.then(() => true)",
        )
    print(f"Wrote {len(ids)} stills to {folder}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.demo", description=__doc__.split("\n")[0]
    )
    parser.add_argument("script", type=Path, help="a demo script (YAML)")
    parser.add_argument("--out", type=Path, help="output folder (default: demos/out)")
    parser.add_argument("--base", help="git ref for the “before” captures (default: the script's)")
    parser.add_argument("--png", action="store_true", help="also write each still as a PNG")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    parser.add_argument("--captures", action="store_true", help="also write each scene's capture")
    # For the "before" captures, run in a subprocess on another checkout's `sweet`
    parser.add_argument("--capture-to", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source", help=argparse.SUPPRESS)
    parser.add_argument("--scenes", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.capture_to:
        # (`tools` is a namespace package: imported after the source is on sys.path, its
        # modules would be the source's; the recorder, and its names for keys, are this one's)
        from .. import keys  # noqa: F401

        if args.source:
            sys.path.insert(0, args.source)
        import sweet

        print(f"  (sweet from {Path(sweet.__file__).parent})", file=sys.stderr)
        scenes = args.scenes.split(",") if args.scenes else None
        args.capture_to.write_text(json.dumps(capture(args.script.resolve(), scenes, True)))
        return
    build(args)


if __name__ == "__main__":
    main()
