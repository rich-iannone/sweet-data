"""Captures as Termshow version 2 manifests, and single frames as SVG stills.

The manifest is what Great Docs' player reads (`<termshow-player>`, vendored in `player/`),
with the keycast on: the keys the steps press show below the screen. The SVG mirrors the
player's `renderFrameSvg()` so a still looks like the paused player, and draws the keycast
as Great Docs' `termshow snap` does.
"""

from __future__ import annotations

import itertools
import json
import re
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

#: The keycast, as Great Docs has it (`_term_player/keys.py`, and `snap.py`'s strip): how long
#: a key shows after its last press, and the most at once; then the strip and its keycaps
KEY_LINGER, KEY_MOST = 1.5, 4
KEYCAST_HEIGHT = 40.0
KEY_FONT_SIZE = 13
KEY_GAP = 10.0
KEY_MARGIN = 12.0
UI_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
UI_CHAR_WIDTH = 0.56


def step_label(step: dict[str, Any]) -> str:
    """A step's chapter label: its keys, as `` `t`{.key} `` (which the player draws as keys, a
    key pressed again counted, as `` `↓`{.key} ×3 ``), then its caption's first sentence (as
    plain text). A caption that starts with the key says it once: `` `a`{.key} accepts it ``."""
    caption = (step.get("caption") or "").strip().split(". ")[0].rstrip(".")
    caption = caption.replace("`", "").replace("**", "")
    keys = [[key, len(list(run))] for key, run in itertools.groupby(step.get("keys") or [])]
    if not keys or not caption:
        return caption
    marked = " ".join(f"`{key}`{{.key}}" + (f" ×{n}" if n > 1 else "") for key, n in keys)
    said = len(keys) == 1 and keys[0][1] == 1 and caption.startswith(keys[0][0] + " ")
    return f"{marked} {caption[len(keys[0][0]) + 1 :]}" if said else f"{marked} · {caption}"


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
            # (The first screen shows from the start, as the format has it)
            keyframes.append({"time": shot["time"] if keyframes else 0, "frame": frame})
        shot["frame"] = frame  # For stills

    steps = capture["steps"]
    keys = capture.get("keys", [])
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
        **({"keys": keys, "keycast": True} if keys else {}),
    }


# -----------------------------------------------------------------------------
# Stills
# -----------------------------------------------------------------------------


def _f(n: float) -> str:
    return f"{n:.1f}"


#: For the clip paths of images in stills, unique on a page of them
_CLIPS = itertools.count(1)


def visible_keys(keys: list[dict[str, Any]], time: float) -> list[tuple[str, int]]:
    """The keycast's chips at `time`, oldest first, as (label, times pressed): a key pressed
    again before its chip goes adds to the chip."""
    groups: list[list[Any]] = []  # [label, count, last press]
    for key in keys:
        if key["time"] > time + 1e-9:
            break
        last = groups[-1] if groups else None
        if last and last[0] == key["label"] and key["time"] - last[2] <= KEY_LINGER:
            last[1] += 1
            last[2] = key["time"]
        else:
            groups.append([key["label"], 1, key["time"]])
    chips = [(label, n) for label, n, last in groups if time - last < KEY_LINGER - 1e-9]
    return chips[-KEY_MOST:]


def key_caps(label: str) -> list[str]:
    """A key's keycaps: `Ctrl+Shift+P` is Ctrl, Shift, and P, and `Ctrl++` is Ctrl and +."""
    if re.search(r"\s", label.strip()):
        return [label]
    caps, rest = [], label
    while rest:
        cap, plus, after = rest.partition("+")
        if not plus:
            cap, after = rest, ""
        elif not cap:
            cap = "+"
        caps.append(cap)
        rest = after
    return caps


def _keycast(chips: list[tuple[str, int]], top: float, width: float, fg: str, bg: str) -> list[str]:
    """The keycast strip at `top`, with its chips centered (the oldest left out, if they don't
    all fit)."""
    size = KEY_FONT_SIZE
    char_w = size * (UI_CHAR_WIDTH + 0.06)  # (Keycaps are bold)
    cap_h, sep_w = size * 1.7, char_w + 0.3 * size

    def cap_w(text: str) -> float:
        return max(1.7 * size, len(text) * char_w + 0.8 * size)

    def chip_w(label: str, count: int) -> float:
        caps = key_caps(label)
        times = f"×{count}" if count > 1 else ""
        width = sum(cap_w(c) for c in caps) + sep_w * (len(caps) - 1)
        return width + (0.4 * size + len(times) * char_w if times else 0.0)

    def total() -> float:
        return sum(chip_w(*c) for c in chips) + KEY_GAP * max(0, len(chips) - 1)

    while len(chips) > 1 and total() > width - 2 * KEY_MARGIN:
        chips = chips[1:]
    out = [
        f'<rect y="{_f(top)}" width="{_f(width)}" height="{_f(KEYCAST_HEIGHT)}" fill="{fg}" '
        'fill-opacity="0.04"/>',
        f'<line x1="0" y1="{_f(top)}" x2="{_f(width)}" y2="{_f(top)}" stroke="{fg}" '
        'stroke-opacity="0.12"/>',
    ]
    x, mid = (width - total()) / 2, top + KEYCAST_HEIGHT / 2
    text = f'class="ui" font-size="{size}" font-weight="600" dominant-baseline="central"'
    for label, count in chips:
        for i, cap in enumerate(key_caps(label)):
            if i:
                out.append(
                    f'<text x="{_f(x + sep_w / 2)}" y="{_f(mid)}" {text} text-anchor="middle" '
                    f'fill="{fg}" fill-opacity="0.6">+</text>'
                )
                x += sep_w
            w, y = cap_w(cap), mid - cap_h / 2
            # (A 1px border, and 2px along the bottom)
            out.append(
                f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(cap_h)}" rx="4" '
                f'fill="{fg}" fill-opacity="0.3"/>'
                f'<rect x="{_f(x + 1)}" y="{_f(y + 1)}" width="{_f(w - 2)}" '
                f'height="{_f(cap_h - 3)}" rx="3" fill="{bg}"/>'
                f'<text x="{_f(x + w / 2)}" y="{_f(mid - 0.5)}" {text} text-anchor="middle" '
                f'fill="{fg}">{escape(cap, quote=False)}</text>'
            )
            x += w
        if count > 1:
            x += 0.4 * size
            out.append(
                f'<text x="{_f(x)}" y="{_f(mid)}" {text} fill="{fg}" fill-opacity="0.6">'
                f"×{count}</text>"
            )
            x += len(f"×{count}") * char_w
        x += KEY_GAP
    return out


def frame_svg(
    data: dict[str, Any],
    frame: int,
    highlights: list[dict[str, Any]] = (),
    window: tuple[int, int] | None = None,
    images: list[dict[str, Any]] = (),
    time: float | None = None,
) -> str:
    """Frame `frame` of a manifest as SVG, with highlight boxes. With `window` (cols, rows),
    only that much of the canvas: a window smaller than the scene's largest, without the desk.
    `images` are PNGs drawn over the frame (as a terminal that shows images shows them), each
    `{"src", "region", "shown"}`: base64, the cells it's drawn in, and those on top. With the
    keycast on, the strip below has the keys showing at `time` (the same height without any,
    so a scene's stills are all one size)."""
    screen = data["screen"]
    cols, height = window or (data["term"]["cols"], data["term"]["rows"])
    rows = data["frames"][frame]["lines"][:height]
    cell_w = screen["font_size"] * 0.6
    cell_h = screen["font_size"] * screen["line_height"]
    pad = screen["padding"]
    keycast = data.get("keycast") and data.get("keys")
    term_h = len(rows) * cell_h + pad * 2
    width, height = cols * cell_w + pad * 2, term_h + (KEYCAST_HEIGHT if keycast else 0)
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
        f".ui{{font-family:{UI_FONT}}}"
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
    out.append("</g>")
    if keycast:
        chips = visible_keys(data["keys"], time) if time is not None else []
        out += _keycast(chips, term_h, width, screen["fg"], screen["bg"])
    out.append("</svg>")
    return "\n".join(out)
