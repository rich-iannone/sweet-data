"""Make the docs site's terminal recordings and its animated logo (see `tools/docs/__init__.py`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ..keys import written

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECORDINGS = HERE / "recordings"
WORK = ROOT / ".docs-work"
SITE = ROOT / "docs"
BUNDLES = SITE / "assets" / "termshow"
STILLS = SITE / "assets" / "stills"
OUTPUTS = SITE / "assets" / "outputs"
LOGO = SITE / "assets"
DEMOS = ROOT / "demos"
AGENTS = DEMOS / "docs-agents.yml"
VIDEO = ROOT / "tools" / "launch" / "video.yml"
#: The player's fonts (vendored with `tools.demo`), for a scene's stills to carry
FONTS = ROOT / "tools" / "demo" / "player"

#: Sweet's own background and text (as in `tools.demo`), so the terminal is the viewer's color
THEME = {"base": "default", "bg": "#1e1e1e", "fg": "#e0e0e0", "cursor": "#ff4f9a"}

#: Where an `at:` names a marker: "label", or "label + seconds"
MARKER_AT = re.compile(r"^(?P<label>.*?)(?:\s+\+\s*(?P<plus>\d+(?:\.\d+)?))?$")

#: Code in a marker's label, like `` `t`{.key} ``, which an `at:` names as its text (`t`)
CODE_SPAN = re.compile(r"`([^`]+)`(?:\{[^}]*\})?")


# -----------------------------------------------------------------------------
# The logo
# -----------------------------------------------------------------------------


def hero_svg(theme: str) -> str:
    """The lockup as the README's hero draws it: the icing slides onto the mark and pours
    down it, the letters drop in, and a drop falls from the last drip every few seconds."""
    from ..readme import hero
    from ..readme import logo as mark
    from ..readme.svg import STILL_CSS, num

    pad = 6
    width = hero.MARK + hero.GAP + mark.width(hero.WORD) + 2 * pad
    height = hero.MARK + 2 * pad
    w, h = num(width), num(height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'role="img" aria-label="Sweet Data"><title>Sweet Data</title>'
        f"<style>{hero.CSS.replace(chr(10), '')}{STILL_CSS}</style>"
        + "".join(hero._logo(theme, pad, pad))
        + "</svg>\n"
    )


def write_logo() -> None:
    LOGO.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        path = LOGO / f"hero.{theme}.svg"
        path.write_text(hero_svg(theme))
        print(f"Wrote {path.relative_to(ROOT)}", file=sys.stderr)


# -----------------------------------------------------------------------------
# Recordings
# -----------------------------------------------------------------------------


def _great_docs() -> str:
    found = os.environ.get("GREAT_DOCS") or shutil.which("great-docs")
    if not found:
        sys.exit("Great Docs isn't on the PATH: install it, or set GREAT_DOCS to its command")
    return found


def _sweet_bin() -> str:
    """The folder with this checkout's `sweet` in it."""
    venv = ROOT / ".venv" / "bin"
    if (venv / "sweet").exists():
        return str(venv)
    found = shutil.which("sweet")
    if not found:
        sys.exit("There's no `sweet` to record: run `uv sync` first")
    return str(Path(found).parent)


def _tables(names: list[str]) -> Path:
    """The sample tables in `names` (from `demos/docs_data.py`), written once into the work
    folder."""
    sys.path.insert(0, str(ROOT))
    from demos.docs_data import FILES

    tables = WORK / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in FILES:
            sys.exit(f"There's no sample table {name} (there are {', '.join(FILES)})")
        if not (tables / name).exists():
            print(f"  writing {name}", file=sys.stderr)
            FILES[name](tables / name)
    return tables


def _folder(name: str, files: list[str], write: dict[str, str]) -> Path:
    """A fresh folder for a recording to run in, with the files it needs: sample tables by
    name, files from the repository by their paths (like `examples/sensor_feed.py`), and
    the files in `write` (names and their text)."""
    tables = _tables([f for f in files if "/" not in f])
    folder = WORK / "runs" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for file in files:
        if "/" in file:
            shutil.copy2(ROOT / file, folder / Path(file).name)
            continue
        if (tables / file).is_dir():  # (A sample folder, like the logs)
            shutil.copytree(tables / file, folder / file)
            continue
        # (The trips are big, and only read, so they're linked; the rest are copied, since a
        # recording that writes over one, as `cp` does, would write over the shared table too)
        if (tables / file).stat().st_size > 50_000_000:
            try:
                os.link(tables / file, folder / file)
                continue
            except OSError:
                pass
        shutil.copy2(tables / file, folder / file)
    for file, text in write.items():
        (folder / file).write_text(text)
    return folder


def _plain(label: str) -> str:
    return CODE_SPAN.sub(r"\1", label)


def _markers(recording: Path) -> dict[str, float]:
    """Each marker's time in a recording, by its label as text (as `snap --chapter` takes it)."""
    out, now = {}, 0.0
    with recording.open() as f:
        next(f)
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            delay, code, data = json.loads(line)
            now += delay
            if code == "m":
                out[_plain(data)] = round(now, 3)
    return out


def _resolve(items: list[dict[str, Any]], markers: dict[str, float], speed: float) -> list:
    """Timeline items with `at:` naming a marker, at that marker's time."""
    out = []
    for item in items:
        at = item["at"]
        if isinstance(at, str):
            m = MARKER_AT.match(at)
            label = _plain(m["label"])
            if label not in markers:
                sys.exit(f"No marker {label!r} (there are {', '.join(markers)})")
            at = markers[label] / speed + float(m["plus"] or 0)
        out.append(item | {"at": round(at, 3)})
    return out


def script_as_run(name: str, folder: Path | None, recording: Path | None) -> dict[str, Any]:
    """A recording's script with the shell, its environment, and the terminal filled in, and
    `at:`s that name markers (with the recording made) turned into times."""
    script = yaml.safe_load((RECORDINGS / f"{name}.termshow.yml").read_text())
    plugins = script.pop("plugins", [])
    for key in ("files", "write", "title", "clipboard", "stills", "player"):  # (Ours)
        script.pop(key, None)
    home = WORK / "home"
    record = {
        "shell": "bash --norc --noprofile",
        "cols": 100,
        "rows": 28,
        "typing_delay": 0.06,
        "timeout": 30,
        **script.get("record", {}),
    }
    record["env"] = {
        "PATH": f"{WORK / 'shims'}:{_sweet_bin()}:/usr/bin:/bin",
        "COLORTERM": "truecolor",
        "LANG": "en_US.UTF-8",
        "HOME": str(home),
        "SWEET_SESSIONS_DIR": str(home / "sessions"),
        # (The recorder doesn't answer the viewer's question about images, and textual-image
        # prints a traceback when it isn't answered)
        "SWEET_IMAGES": "0",
        **record.get("env", {}),
    }
    if folder:
        record["cwd"] = str(folder)
        if plugins:  # (Installed as `pip install -e` would, as a scene's are)
            from ..demo.capture import plugin_paths

            record["env"]["PYTHONPATH"] = os.pathsep.join(plugin_paths(plugins, folder))
    script["record"] = record
    script["settings"] = {
        "theme": THEME,
        "window_chrome": "colorful",
        "show_cursor": False,  # (Sweet's grid has its own cursor)
        "keycast": True,
        **script.get("settings", {}),
    }
    # The keycast names a key as the guide does (Termshow's own names differ for a few)
    for step in script.get("steps", []):
        if isinstance(step, dict) and isinstance(step.get("key"), str):
            step.setdefault("label", written(step["key"]))
    if recording:
        markers = _markers(recording)
        speed = float(script["settings"].get("speed", 1.0))
        for key in ("chapters", "annotations", "highlights", "snippets"):
            if key in script:
                script[key] = _resolve(script[key], markers, speed)
    return script


def _write_script(name: str, script: dict[str, Any]) -> Path:
    path = WORK / f"{name}.termshow.yml"
    path.write_text(yaml.safe_dump(script, sort_keys=False, allow_unicode=True))
    return path


#: Stand-ins for the system clipboard's commands, ahead of them on the recordings' PATH, so
#: a recording that copies or pastes uses a file in its home (with the script's `clipboard:`
#: in it to paste) and leaves yours alone
SHIMS = {
    "pbcopy": 'cat > "$HOME/clipboard"',
    "pbpaste": 'cat "$HOME/clipboard" 2>/dev/null',
}


def _home(clipboard: str | None) -> None:
    home, shims = WORK / "home", WORK / "shims"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    shims.mkdir(parents=True, exist_ok=True)
    for command, body in SHIMS.items():
        shim = shims / command
        shim.write_text(f"#!/bin/sh\n{body}\n")
        shim.chmod(0o755)
    if clipboard is not None:
        (home / "clipboard").write_text(clipboard)


def record(name: str) -> None:
    source = yaml.safe_load((RECORDINGS / f"{name}.termshow.yml").read_text())
    folder = _folder(name, source.get("files", []), source.get("write", {}))
    _home(source.get("clipboard"))
    recording = WORK / f"{name}.termshow"
    steps = _write_script(name, script_as_run(name, folder, None))
    print(f"Recording {name}", file=sys.stderr)
    subprocess.run(
        [_great_docs(), "termshow", "record", str(recording), "--steps", str(steps)], check=True
    )


def _player_font() -> Path:
    """The font the site's player draws the terminal in (Great Docs' JetBrains Mono), for a
    still to carry: an SVG shown as an image can't use the page's fonts, and in another
    monospace font a row's text drifts off its cells."""
    python = Path(_great_docs()).resolve().parent / "python"
    found = subprocess.run(
        [str(python), "-c", "import great_docs; print(great_docs.__file__)"],
        capture_output=True,
        text=True,
        check=True,
    )
    termshow = Path(found.stdout.strip()).parent / "assets" / "_extensions" / "termshow"
    return termshow / "JetBrainsMono-Regular.subset.woff2"


def stills(name: str, recording: Path, script: Path, wanted: list[dict[str, Any]]) -> None:
    """The pictures of a recording that the pages show (its script's `stills:`), as SVGs."""
    STILLS.mkdir(parents=True, exist_ok=True)
    markers, font = _markers(recording), _player_font()
    speed = float(yaml.safe_load(script.read_text())["settings"].get("speed", 1.0))
    for still in wanted:
        if _plain(still["at"]) in markers:
            moment = ["--chapter", _plain(still["at"])]  # (Its last screen)
        else:
            moment = ["--at", str(_resolve([still], markers, speed)[0]["at"])]
        out = STILLS / f"{name}-{still['name']}.svg"
        keycast = [] if still.get("keycast", True) else ["--no-keycast"]
        subprocess.run(
            [_great_docs(), "termshow", "snap", str(recording), *moment, "--script", str(script)]
            + [*keycast, "--font-file", str(font), "-o", str(out)],
            check=True,
            capture_output=True,
        )
        print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB)")


def export(name: str, snap: bool = False) -> None:
    recording = WORK / f"{name}.termshow"
    if not recording.exists():
        sys.exit(f"There's no recording of {name}: record it first")
    source = yaml.safe_load((RECORDINGS / f"{name}.termshow.yml").read_text())
    script = _write_script(name, script_as_run(name, None, recording))
    if source.get("player", True):
        BUNDLES.mkdir(parents=True, exist_ok=True)
        bundle = BUNDLES / f"{name}.termshow.json"
        command = [_great_docs(), "termshow", "export", str(recording), "--bundle"]
        subprocess.run([*command, "--script", str(script), "-o", str(bundle)], check=True)
        # The player's label for it (a recording is titled with its file's name)
        if source.get("title"):
            data = json.loads(bundle.read_text())
            data["title"] = source["title"]
            bundle.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        print(f"Wrote {bundle.relative_to(ROOT)} ({bundle.stat().st_size / 1024:.0f} KB)")
    if source.get("stills"):
        stills(name, recording, script, source["stills"])
    if snap:
        snaps = WORK / "snaps"
        snaps.mkdir(exist_ok=True)
        moments = [["--chapter", label] for label in _markers(recording)] + [["--end"]]
        for n, moment in enumerate(moments, 1):
            out = snaps / f"{name}-{n:02d}.png"
            subprocess.run(
                [_great_docs(), "termshow", "snap", str(recording), *moment]
                + ["--script", str(script), "--png", "-o", str(out)],
                check=True,
                capture_output=True,
            )
        print(f"  {len(moments)} snaps in {snaps.relative_to(ROOT)}/{name}-*.png")


def _names(given: list[str]) -> list[str]:
    known = sorted(p.name.removesuffix(".termshow.yml") for p in RECORDINGS.glob("*.termshow.yml"))
    for name in given:
        if name not in known:
            sys.exit(f"There's no recording {name} (there are {', '.join(known)})")
    return given or known


# -----------------------------------------------------------------------------
# Scenes: the agent scenes, and the views a terminal recording can't show
# -----------------------------------------------------------------------------


def scene_files(given: list[str]) -> list[Path]:
    """The scene files named (all of `demos/docs-*.yml`, by default)."""
    known = sorted(DEMOS.glob("docs-*.yml"))
    paths = [Path(name).resolve() for name in given]
    for path in paths:
        if path not in known:
            sys.exit(f"{path} isn't a scene file (there are {', '.join(p.name for p in known)})")
    return paths or known


def _fonts() -> str:
    """The player's font, as CSS for an SVG to carry: an SVG shown as an image can't use the
    page's fonts, and in another monospace font a row's text drifts off its cells."""
    import base64

    faces = []
    for name, weight in [("Regular", 400), ("Bold", 700)]:
        data = base64.b64encode((FONTS / f"JetBrainsMono-{name}.subset.woff2").read_bytes())
        faces.append(
            '@font-face{font-family:"JetBrains Mono";font-weight:%d;'
            "src:url(data:font/woff2;base64,%s)}" % (weight, data.decode())
        )
    return "".join(faces)


def scene_still(data: dict[str, Any], capture: dict[str, Any], step: dict[str, Any]) -> str:
    """A scene's step as a still, as `tools.demo` draws it (with its highlights, the PNGs on
    screen, in 256 colors, and the keycast), with the player's font in it."""
    import base64

    from ..demo import termshow

    shot = capture["shots"][step["shot"]]

    def src(index: int) -> str:
        return base64.b64encode(_png(base64.b64decode(capture["images"][index]))).decode()

    images = [{**item, "src": src(item["image"])} for item in shot.get("images", [])]
    svg = termshow.frame_svg(
        data, shot["frame"], step["highlights"], tuple(shot["size"]), images, step["shown"]
    )
    return svg.replace("<style>", f"<style>{_fonts()}", 1) + "\n"


def _png(data: bytes) -> bytes:
    """A PNG in 256 colors: a shot of the HTML view's page, or a panel's plot, table, or report
    (text and flat color lose nothing you'd see, at a third of the size or less)."""
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(data)).convert("RGB")
    out = io.BytesIO()
    image.quantize(256, method=Image.Quantize.MEDIANCUT).save(out, "PNG", optimize=True)
    return min(out.getvalue(), data, key=len)


def scenes(files: list[Path], snap: bool = False) -> None:
    """Record scene files with `tools.demo` (an agent scene in a scratch Rex session), and
    publish them: each scene's bundle as `<prefix><id>.termshow.json` (but a scene's with
    `player: false`), and each step's still that has a name (`still: name`) as
    `<prefix><id>-<name>.svg`, or for a `browser` step, the HTML view's page, as
    `<prefix><id>-<name>.png`. With `snap`, `tools.demo` writes its PNGs of the stills too."""
    import base64

    BUNDLES.mkdir(parents=True, exist_ok=True)
    STILLS.mkdir(parents=True, exist_ok=True)
    for file in files:
        script = yaml.safe_load(file.read_text())
        command = [sys.executable, "-m", "tools.demo", str(file), "--captures"]
        subprocess.run(command + (["--png"] if snap else []), cwd=ROOT, check=True)
        out = DEMOS / "out" / file.stem
        for scene in script["scenes"]:
            name = script.get("prefix", "") + scene["id"]
            bundle = out / f"{scene['id']}.termshow.json"
            if scene.get("player", True):
                shutil.copy2(bundle, BUNDLES / f"{name}.termshow.json")
                target = BUNDLES / f"{name}.termshow.json"
                print(f"Wrote {target.relative_to(ROOT)} ({target.stat().st_size / 1024:.0f} KB)")
            data = json.loads(bundle.read_text())
            capture = json.loads((out / f"{scene['id']}.capture.json").read_text())
            for step in capture["steps"]:
                if not isinstance(step["still"], str):
                    continue
                if step.get("browser"):
                    target = STILLS / f"{name}-{step['still']}.png"
                    shot = capture["browsers"][step["browser"]["image"]]
                    target.write_bytes(_png(base64.b64decode(shot)))
                else:
                    target = STILLS / f"{name}-{step['still']}.svg"
                    target.write_text(scene_still(data, capture, step))
                print(f"Wrote {target.relative_to(ROOT)} ({target.stat().st_size / 1024:.0f} KB)")


# -----------------------------------------------------------------------------
# Outputs: the files Sweet writes that the pages show
# -----------------------------------------------------------------------------


def _trimmed(path: Path, margin: int = 24) -> None:
    """A PNG of a page, cut down to what's on it (and a margin of white)."""
    from PIL import Image, ImageChops

    image = Image.open(path).convert("RGB")
    ink = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    if ink:
        left, top, right, bottom = ink
        box = (
            max(0, left - margin),
            max(0, top - margin),
            min(image.width, right + margin),
            min(image.height, bottom + margin),
        )
        image.crop(box).save(path, optimize=True)


def _shot(folder: Path, shot: dict[str, Any], path: Path) -> None:
    """A PNG of a page a command wrote (a notebook's, say): of the parts `select:` names, once
    the page has drawn them and `ready:` (a script, which can tidy the page first) is true."""
    import nokap

    select = shot["select"] if isinstance(shot["select"], list) else [shot["select"]]
    drawn = " && ".join(f"document.querySelector({json.dumps(part)})" for part in select)
    nokap.webshot(
        folder / shot["page"],
        path,
        vwidth=shot.get("width", 1000),
        vheight=shot.get("height", 2600),
        selector=select,
        expand=16,
        zoom=2,
        delay=1,
        wait_js=f"({drawn}) && ({shot.get('ready', 'true')})",
        strict=True,
    )


def outputs(wanted: list[str]) -> None:
    """Run the commands in `outputs.yml`, each output's in a fresh folder with this checkout's
    `sweet` first on the PATH, and keep the file each one names, as `docs/assets/outputs/`."""
    declared = yaml.safe_load((HERE / "outputs.yml").read_text())["outputs"]
    known = [output["name"] for output in declared]
    for name in wanted:
        if name not in known:
            sys.exit(f"There's no output {name} (there are {', '.join(known)})")
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _home(None)
    home = WORK / "home"
    env = {
        **os.environ,
        "PATH": f"{_sweet_bin()}:{os.environ['PATH']}",
        "HOME": str(home),
        "SWEET_SESSIONS_DIR": str(home / "sessions"),
        # (For a command that runs in an environment uvx makes, with this checkout in it, and
        # uv's own cache, which the HOME here would leave empty)
        "SWEET_ROOT": str(ROOT),
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", str(Path.home() / ".cache" / "uv")),
    }
    for output in declared:
        if wanted and output["name"] not in wanted:
            continue
        files, write = output.get("files", []), output.get("write", {})
        folder = _folder(f"output-{output['name']}", files, write)
        print(f"Making {output['name']}", file=sys.stderr)
        for command in output["run"]:
            subprocess.run(command, shell=True, cwd=folder, env=env, check=True)
        made = folder / output.get("file", output["name"])
        if output.get("shot"):
            _shot(folder, output["shot"], made)
        if output.get("trim"):
            _trimmed(made)
        target = OUTPUTS / output["name"]
        shutil.copy2(made, target)
        print(f"Wrote {target.relative_to(ROOT)} ({target.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.docs", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("logo", help="write the hero's animated logo")
    for command, about in [
        ("record", "record scripts in tools/docs/recordings/, and write their bundles"),
        ("export", "write the bundles again from the kept recordings"),
    ]:
        sub = commands.add_parser(command, help=about)
        sub.add_argument("names", nargs="*", help="recordings (default: all of them)")
        sub.add_argument("--snap", action="store_true", help="also a PNG at each marker")
    sub = commands.add_parser("scenes", help="record the scenes in demos/docs-*.yml (tools.demo)")
    sub.add_argument("files", nargs="*", help="scene files (default: all of them)")
    sub.add_argument("--snap", action="store_true", help="also a PNG of each still")
    sub = commands.add_parser("agents", help="record the agent scenes (in a scratch Rex session)")
    sub.add_argument("--snap", action="store_true", help="also a PNG of each still")
    commands.add_parser("video", help="record the launch video's take (in a scratch Rex session)")
    sub = commands.add_parser("outputs", help="make the files in tools/docs/outputs.yml")
    sub.add_argument("names", nargs="*", help="outputs (default: all of them)")
    args = parser.parse_args()

    if args.command == "logo":
        write_logo()
    elif args.command == "scenes":
        scenes(scene_files(args.files), args.snap)
    elif args.command == "agents":
        scenes([AGENTS], args.snap)
    elif args.command == "video":
        scenes([VIDEO])
    elif args.command == "outputs":
        outputs(args.names)
    else:
        for name in _names(args.names):
            if args.command == "record":
                record(name)
            export(name, args.snap)


if __name__ == "__main__":
    main()
