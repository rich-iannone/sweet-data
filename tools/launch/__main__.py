"""Make the launch GIF (and an MP4), or the video, for a release; see
`tools/launch/__init__.py`."""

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
#: How long the video's closing card shows, and the space under its footnote
CLOSING, FOOT_GAP = 5.0, 30


def card(version: str, width: float, height: float, footnote: str = "") -> str:
    """The README's hero, `width` by `height`, with the version in a pill over it (and a
    `footnote` at the bottom, as the video's closing card has)."""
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
    foot = ""
    if footnote:
        foot = (
            f'<text x="{num(width / 2)}" y="{num(height - FOOT_GAP)}" text-anchor="middle" '
            f'class="foot" fill="{t["muted"]}">{text(footnote)}</text>'
        )
    return svg(
        t,
        width,
        height,
        f"Sweet Data {version} is out. {title}" + (f" {footnote}" if footnote else ""),
        css + ".pill{font-size:16px;font-weight:600}.foot{font-size:15px}",
        [f'<g transform="translate({num((width - hero.WIDTH * scale) / 2)},{num(y)}) '
         f'scale({num(scale)})">', *body, "</g>", pill, foot],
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


def encode(folder: Path, gif: Path | None, mp4: Path, width: int, height: int = 0) -> None:
    """The frames in `folder` as a GIF (unless `gif` is None) and an MP4, `width` wide (and,
    with a `height`, fitted into that and centered, as a video's 1920 by 1080 is)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg isn't on the PATH (brew install ffmpeg)")
    frames = ["-framerate", str(FPS), "-i", str(folder / "%05d.png")]
    scale = f"scale={width}:-2:flags=lanczos"
    if height:
        scale = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={THEMES[THEME]['panel']}"
        )
    quiet = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    # One palette for the whole GIF, and only the part of each frame that changed is stored
    palette = (
        f"{scale},split[a][b];[a]palettegen=stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    if gif is not None:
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
    parser.add_argument(
        "--video", action="store_true", help="make the video (video.yml), an MP4, instead"
    )
    parser.add_argument(
        "--width", type=int, help="the GIF's width (default 1000), or the video's (1920, at 16:9)"
    )
    parser.add_argument("--captures", type=Path, help="keep (and reuse) the recording here")
    parser.add_argument("--frames", type=Path, help="keep the frames (PNGs) here")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder")
    args = parser.parse_args()

    script_path = HERE / ("video.yml" if args.video else "scenes.yml")
    script = load_script(script_path)
    scenes = script["scenes"]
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
    if args.video:
        # The card plays in, then the take, then the card again (settled) with the footnote
        closing = out / "closing.svg"
        closing.write_text(card(args.version, *size, script.get("footnote", "").strip()))
        order = [(path, _times(0, CARD))]
        order += [(path, times) for path, times, _ in clips]
        order.append((closing, _times(SETTLED, SETTLED + CLOSING)))
    else:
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
        if args.video:
            gif, mp4 = None, out / f"{name}-video.mp4"
        else:
            gif, mp4 = out / f"{name}.gif", out / f"{name}.mp4"
        width = args.width or (1920 if args.video else 1000)
        encode(folder, gif, mp4, width, width * 9 // 16 if args.video else 0)
    for path in (gif, mp4):
        if path is None:
            continue
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"  {shown}  {path.stat().st_size / 1e6:.1f} MB", file=sys.stderr)
    print(f"{count} frames, {count / FPS:.1f} s at {FPS} fps", file=sys.stderr)


if __name__ == "__main__":
    main()
