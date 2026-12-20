"""Captures as Termshow version 2 manifests, and single frames as SVG stills.

The manifest is what Great Docs' player reads (`<termshow-player>`, vendored in `player/`).
The SVG mirrors the player's `renderFrameSvg()` so a still looks like the paused player.
"""

from __future__ import annotations

import itertools
import json
from html import escape
from typing import Any

FONT_FAMILY = "JetBrains Mono, SF Mono, Menlo, Consolas, DejaVu Sans Mono, monospace"
FONT_SIZE = 14
LINE_HEIGHT = 1.25
PADDING = 12

#: Around a window smaller than the scene's largest, and the window's outline
DESK = "#26262e"
OUTLINE = "#7f849c"
#: Highlights, and the text on their labels
HIGHLIGHT = "#f9e2af"
HIGHLIGHT_INK = "#1e1e2e"


def step_label(step: dict[str, Any]) -> str:
    """A step's chapter label: its keys, then its caption's first sentence (as plain text)."""
    caption = (step.get("caption") or "").strip().split(". ")[0].rstrip(".")
    caption = caption.replace("`", "").replace("**", "")
    return f"{step['keys']}  ·  {caption}" if step.get("keys") and caption else caption


def _padded(shot: dict[str, Any], cols: int, rows: int) -> list[list[Any]]:
    """A shot's lines on a canvas of `cols` x `rows`, with the desk around a smaller window."""
    width, height = shot["size"]
    lines = [
        [bg + ([[width, cols - width, DESK]] if width < cols else []), text]
        for bg, text in shot["lines"]
    ]
    return lines + [[[[0, cols, DESK]], []] for _ in range(rows - height)]


def _windows(capture: dict[str, Any], cols: int, rows: int) -> list[dict[str, Any]]:
    """Time ranges where the window is smaller than the canvas, as outline highlights."""
    ranges: list[dict[str, Any]] = []
    for shot in capture["shots"]:
        size = shot["size"]
        if ranges and ranges[-1]["size"] == size:
            continue
        if ranges:
            ranges[-1]["end"] = shot["time"]
        ranges.append({"time": shot["time"], "size": size, "end": capture["duration"]})
    return [
        {
            "time": r["time"],
            "duration": round(r["end"] - r["time"], 3),
            "target": {
                "region": {"row": 0, "col": 0, "width": r["size"][0], "height": r["size"][1]}
            },
            "style": "outline",
            "color": OUTLINE,
            "fade_in": 0,
            "fade_out": 0,
        }
        for r in ranges
        if r["size"] != [cols, rows]
    ]


def _highlight(step: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    label = item.get("label")
    return {
        "time": step["shown"],
        "duration": step["hold"],
        "target": {"region": item["region"]},
        "style": item.get("style", "badge-before" if label else "box"),
        "color": item.get("color", HIGHLIGHT),
        **({"badge_text": label} if label else {}),
    }


def manifest(capture: dict[str, Any], title: str) -> dict[str, Any]:
    """A Termshow version 2 manifest for a scene's capture."""
    shots = capture["shots"]
    cols = max(s["size"][0] for s in shots)
    rows = max(s["size"][1] for s in shots)
    lines: list[Any] = []
    line_ids: dict[str, int] = {}
    frames: list[dict[str, Any]] = []
    frame_ids: dict[tuple[int, ...], int] = {}
    keyframes: list[dict[str, Any]] = []
    for shot in shots:
        ids = []
        for line in _padded(shot, cols, rows):
            key = json.dumps(line, separators=(",", ":"))
            if key not in line_ids:
                line_ids[key] = len(lines)
                lines.append(line)
            ids.append(line_ids[key])
        frame = frame_ids.setdefault(tuple(ids), len(frames))
        if frame == len(frames):
            frames.append({"lines": ids})
        if not keyframes or keyframes[-1]["frame"] != frame:
            keyframes.append({"time": shot["time"], "frame": frame})
        shot["frame"] = frame  # For stills

    steps = capture["steps"]
    chapters = [{"time": 0, "label": title}]
    for step in steps:
        if step.get("caption"):
            chapters.append({"time": step["time"], "label": step_label(step)})
    highlights = [_highlight(step, item) for step in steps for item in step["highlights"]]
    return {
        "version": 2,
        "title": title,
        "duration": capture["duration"],
        "term": {"cols": cols, "rows": rows},
        "theme": "custom",
        "window_chrome": "minimal",
        "chapters": chapters,
        "keyframes": keyframes,
        "screen": {
            "font_family": FONT_FAMILY,
            "font_size": FONT_SIZE,
            "line_height": LINE_HEIGHT,
            "padding": PADDING,
            "fg": capture["fg"],
            "bg": capture["bg"],
        },
        "lines": lines,
        "frames": frames,
        "highlights": _windows(capture, cols, rows) + highlights,
    }


# -----------------------------------------------------------------------------
# Stills
# -----------------------------------------------------------------------------


def _f(n: float) -> str:
    return f"{n:.1f}"


#: For the clip paths of images in stills, unique on a page of them
_CLIPS = itertools.count(1)


def frame_svg(
    data: dict[str, Any],
    frame: int,
    highlights: list[dict[str, Any]] = (),
    window: tuple[int, int] | None = None,
    images: list[dict[str, Any]] = (),
) -> str:
    """Frame `frame` of a manifest as SVG, with highlight boxes. With `window` (cols, rows),
    only that much of the canvas: a window smaller than the scene's largest, without the desk.
    `images` are PNGs drawn over the frame (as a terminal that shows images shows them), each
    `{"src", "region", "shown"}`: base64, the cells it's drawn in, and those on top."""
    screen = data["screen"]
    cols, height = window or (data["term"]["cols"], data["term"]["rows"])
    rows = data["frames"][frame]["lines"][:height]
    cell_w = screen["font_size"] * 0.6
    cell_h = screen["font_size"] * screen["line_height"]
    pad = screen["padding"]
    width, height = cols * cell_w + pad * 2, len(rows) * cell_h + pad * 2
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(width)} {_f(height)}" '
        f'width="{_f(width)}" height="{_f(height)}" role="img">',
        "<style>"
        f".gd-tp-text{{font-family:{screen['font_family']};font-size:{screen['font_size']}px;"
        "white-space:pre;dominant-baseline:text-before-edge}"
        ".gd-tp-bold{font-weight:700}.gd-tp-italic{font-style:italic}"
        ".gd-tp-underline{text-decoration:underline}"
        ".gd-tp-strikethrough{text-decoration:line-through}"
        ".badge{font:600 11px system-ui,sans-serif;dominant-baseline:middle}"
        "</style>",
        f'<rect width="{_f(width)}" height="{_f(height)}" fill="{screen["bg"]}" rx="8" ry="8"/>',
        f'<g transform="translate({pad},{pad})">',
    ]
    for y, index in enumerate(rows):
        bg_spans, text_spans = data["lines"][index]
        top = _f(y * cell_h)
        bg_spans = [span for span in bg_spans if span[0] < cols]
        if bg_spans:
            out.append('<g shape-rendering="crispEdges">')
            for col, length, color in bg_spans:
                out.append(
                    f'<rect x="{_f(col * cell_w)}" y="{top}" width="{_f(length * cell_w)}" '
                    f'height="{_f(cell_h)}" fill="{color}"/>'
                )
            out.append("</g>")
        for span in text_spans:
            col, text, color = span[:3]
            classes = "gd-tp-text " + span[3] if len(span) > 3 else "gd-tp-text"
            out.append(
                f'<text x="{_f(col * cell_w)}" y="{top}" class="{classes}" fill="{color}">'
                f"{escape(text, quote=False)}</text>"
            )

    def box(region: dict[str, int]) -> tuple[float, float, float, float]:
        return (
            region["col"] * cell_w,
            region["row"] * cell_h,
            region["width"] * cell_w,
            region["height"] * cell_h,
        )

    for image in images:
        clip = f"gd-demo-clip-{next(_CLIPS)}"
        out.append(f'<clipPath id="{clip}">')
        for region in image["shown"]:
            x, y, w, h = box(region)
            out.append(f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"/>')
        x, y, w, h = box(image["region"])
        out.append(
            f'</clipPath><image href="data:image/png;base64,{image["src"]}" x="{_f(x)}" '
            f'y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" preserveAspectRatio="none" '
            f'clip-path="url(#{clip})"/>'
        )

    for item in highlights:
        color = item.get("color", HIGHLIGHT)
        x, y, w, h = box(item["region"])
        out.append(
            f'<rect x="{_f(x - 1)}" y="{_f(y - 1)}" width="{_f(w + 2)}" height="{_f(h + 2)}" '
            f'rx="3" fill="{color}" fill-opacity="0.08" stroke="{color}" stroke-width="2"/>'
        )
        if item.get("label"):
            label = escape(item["label"])
            badge_w, badge_h = 7 * len(item["label"]) + 12, 16
            badge_y = y - badge_h - 2 if y - badge_h - 2 > -pad else y + 2
            out.append(
                f'<rect x="{_f(x - 1)}" y="{_f(badge_y)}" width="{badge_w}" height="{badge_h}" '
                f'rx="3" fill="{color}"/>'
                f'<text x="{_f(x + 5)}" y="{_f(badge_y + badge_h / 2)}" class="badge" '
                f'fill="{HIGHLIGHT_INK}">{label}</text>'
            )
    out.append("</g></svg>")
    return "\n".join(out)
