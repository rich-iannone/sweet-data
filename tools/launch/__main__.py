"""Make the launch GIF (and an MP4) for a release; see `tools/launch/__init__.py`."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..demo.__main__ import ROOT, capture, load_script
from ..readme import hero, terminal
from ..readme.__main__ import _seek
from ..readme.svg import PINK, THEMES, num, svg, text

HERE = Path(__file__).resolve().parent
OUT = ROOT / "demos" / "out" / "launch"
THEME = "dark"

#: How long the card shows, and when its animation has finished (the GIF starts there, so
#: its first frame, which some sites show until it plays, is the finished card)
CARD, SETTLED = 4.6, 3.4
#: The card's version pill: its height, the space under it, and when it pops in
PILL_H, PILL_GAP, PILL_AT = 34, 26, 2.7
#: Frames a second, and how much larger than the figures they're drawn (then scaled down)
FPS, ZOOM = 10, 2


def card(version: str, width: float, height: float) -> str:
    """The README's hero, `width` by `height`, with the version in a pill over it."""
    t = THEMES[THEME]
    css, body, title = hero.parts(THEME)
    scale = min(1.0, (width - 2 * terminal.MARGIN) / hero.WIDTH)
    # The hero's words and logo run from TOP down to the bottom of its install box
    shown = (hero.HEIGHT - 2 * hero.TOP) * scale
    top = (height - PILL_H - PILL_GAP - shown) / 2
    label = f"Version {version} is out"
    pill_w = len(label) * 8.6 + 40
    pill = (
        f'<g class="pop" style="--t:{PILL_AT}s">'
        f'<rect x="{num((width - pill_w) / 2)}" y="{num(top)}" width="{num(pill_w)}" '
        f'height="{PILL_H}" rx="{PILL_H / 2}" fill="{t["surface"]}" stroke="{PINK}"/>'
        f'<text x="{num(width / 2)}" y="{num(top + 22.5)}" text-anchor="middle" class="pill" '
        f'fill="{t["accent"]}">{text(label)}</text></g>'
    )
    y = top + PILL_H + PILL_GAP - hero.TOP * scale
    return svg(
        t,
        width,
        height,
        f"Sweet Data {version} is out. {title}",
        css + ".pill{font-size:16px;font-weight:600}",
        [f'<g transform="translate({num((width - hero.WIDTH * scale) / 2)},{num(y)}) '
         f'scale({num(scale)})">', *body, "</g>", pill],
    )  # fmt: skip


def _size(drawing: str) -> tuple[float, float]:
    width, height = re.search(r'<svg [^>]*width="([\d.]+)" height="([\d.]+)"', drawing).groups()
    return float(width), float(height)


def _times(start: float, end: float) -> list[float]:
    return [start + n / FPS for n in range(math.ceil(round((end - start) * FPS, 6)))]


def write_frames(clips: list[tuple[Path, list[float]]], folder: Path, size: tuple) -> int:
    """Each clip (an SVG, and the times in it to show) as numbered PNGs in `folder`."""
    import nokap

    width, height = size
    n = 0
    with nokap.Renderer() as renderer:
        for path, times in clips:
            print(f"  {path.name}: {len(times)} frames", file=sys.stderr)
            for at in times:
                nokap.webshot(
                    path,
                    folder / f"{n:05d}.png",
                    renderer=renderer,
                    selector="svg",
                    # (Wider than the figure: one as wide as the window is measured again
                    # in a wider one, through document.body, which an SVG doesn't have)
                    vwidth=math.ceil(width) + 100,
                    vheight=math.ceil(height) + 100,
                    zoom=ZOOM,
                    delay=0,
                    background=THEMES[THEME]["panel"],
                    wait_js=_seek(at),
                )
                n += 1
    return n


def encode(folder: Path, gif: Path, mp4: Path, width: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg isn't on the PATH (brew install ffmpeg)")
    frames = ["-framerate", str(FPS), "-i", str(folder / "%05d.png")]
    scale = f"scale={width}:-2:flags=lanczos"
    quiet = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    # One palette for the whole GIF, and only the part of each frame that changed is stored
    palette = (
        f"{scale},split[a][b];[a]palettegen=stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    subprocess.run([*quiet, *frames, "-vf", palette, "-loop", "0", str(gif)], check=True)
    subprocess.run(
        [*quiet, *frames, "-vf", f"{scale},format=yuv420p", "-c:v", "libx264", "-crf", "18",
         "-preset", "slow", "-r", "30", "-movflags", "+faststart", str(mp4)],
        check=True,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.launch", description=__doc__.split("\n")[0]
    )
    parser.add_argument("version", help="the release's version, e.g. 0.4.0")
    parser.add_argument("--width", type=int, default=1000, help="the GIF's width (default 1000)")
    parser.add_argument("--captures", type=Path, help="keep (and reuse) the recording here")
    parser.add_argument("--frames", type=Path, help="keep the frames (PNGs) here")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder")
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

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for scene in scenes:
        drawing = terminal.figure(scene, captures[scene["id"]], THEME)
        path = out / f"{scene['id']}.svg"
        path.write_text(drawing)
        duration = captures[scene["id"]]["duration"] + terminal.prompt_time(scene)
        clips.append((path, _times(0, duration), _size(drawing)))
    sizes = {size for _, _, size in clips}
    if len(sizes) > 1:
        sys.exit(f"The scenes must be the same size, and they're {sorted(sizes)}")
    (size,) = sizes
    path = out / "card.svg"
    path.write_text(card(args.version, *size))
    order = [(path, _times(SETTLED, CARD))]
    order += [(path, times) for path, times, _ in clips]
    order.append((path, _times(0, SETTLED)))

    with tempfile.TemporaryDirectory(prefix="sweet-launch-") as tmp:
        folder = args.frames or Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.png"):
            old.unlink()
        print("Drawing the frames", file=sys.stderr)
        count = write_frames(order, folder, size)
        name = f"sweet-{args.version}"
        gif, mp4 = out / f"{name}.gif", out / f"{name}.mp4"
        encode(folder, gif, mp4, args.width)
    for path in (gif, mp4):
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"  {shown}  {path.stat().st_size / 1e6:.1f} MB", file=sys.stderr)
    print(f"{count} frames, {count / FPS:.1f} s at {FPS} fps", file=sys.stderr)


if __name__ == "__main__":
    main()
