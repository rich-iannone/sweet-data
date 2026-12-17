"""Record the README's scenes and draw its figures, a light and a dark SVG of each.

    uv run --with fonttools --with brotli python -m tools.readme [--png DIR]

Writes `assets/readme/<figure>.<theme>.svg` for the hero and each scene in `scenes.yml`,
and the logo's files to `assets/logo/`. With fontTools (and brotli) the embedded font is cut
down to the characters each figure uses; without them it's embedded whole, which works but
adds about 60 KB a figure. With `--png DIR`, also writes stills of each figure partway through each step (and as it shows
with reduced motion), to check them by eye. `--captures FILE` keeps the recording in FILE
and reuses it next time, for working on the drawing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..demo.__main__ import ROOT, capture, load_script
from . import hero, logo, terminal
from .svg import THEMES

HERE = Path(__file__).resolve().parent
OUT = ROOT / "assets" / "readme"
LOGO = ROOT / "assets" / "logo"


def _seek(seconds: float) -> str:
    """JavaScript that stops every animation at `seconds` into its cycle."""
    return (
        "document.fonts.ready.then(() => document.getAnimations()"
        ".every(a => { a.pause(); a.currentTime = %d; return true; }))" % round(seconds * 1000)
    )


def write_stills(folder: Path, scenes: list[dict], captures: dict[str, dict]) -> None:
    import nokap

    folder.mkdir(parents=True, exist_ok=True)
    shots = [("hero", "dark", 9.0, False), ("hero", "light", 9.0, False)]
    for scene in scenes:
        cap = captures[scene["id"]]
        offset = terminal.prompt_time(scene)
        lead = offset or cap["steps"][0]["shown"]  # The command, or the question, being typed
        if lead > 1:
            shots.append((scene["id"], "dark", lead / 2, False))
        for step in cap["steps"]:
            at = step["shown"] + offset + min(0.6, step["hold"] / 2)
            shots.append((scene["id"], "dark", at, False))
        shots.append((scene["id"], "light", cap["steps"][-1]["shown"] + offset + 0.6, False))
        shots.append((scene["id"], "light", 0, True))
    for name, theme, at, still in shots:
        path = OUT / f"{name}.{theme}.svg"
        label = "still" if still else f"{at:05.1f}s"
        nokap.webshot(
            path,
            folder / f"{name}.{theme}.{label}.png",
            selector="svg",
            vwidth=1200,
            vheight=900,
            zoom=2,
            reduced_motion=still,
            wait_js=_seek(at),
        )
    print(f"Wrote {len(shots)} stills to {folder}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.readme", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--png", type=Path, help="also write stills of the figures here")
    parser.add_argument("--captures", type=Path, help="keep (and reuse) the recording here")
    args = parser.parse_args()

    script_path = HERE / "scenes.yml"
    scenes = load_script(script_path)["scenes"]
    if args.captures and args.captures.exists():
        captures = json.loads(args.captures.read_text())
    else:
        print("Recording the scenes", file=sys.stderr)
        captures = capture(script_path)
        if args.captures:
            args.captures.write_text(json.dumps(captures))

    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"hero.{theme}.svg").write_text(hero.figure(theme))
        for scene in scenes:
            (OUT / f"{scene['id']}.{theme}.svg").write_text(
                terminal.figure(scene, captures[scene["id"]], theme)
            )
    LOGO.mkdir(exist_ok=True)
    for name, drawing in logo.files().items():
        (LOGO / name).write_text(drawing)
    for path in sorted([*LOGO.glob("*.svg"), *OUT.glob("*.svg")]):
        print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1000:.0f} KB", file=sys.stderr)
    if args.png:
        write_stills(args.png, scenes, captures)


if __name__ == "__main__":
    main()
