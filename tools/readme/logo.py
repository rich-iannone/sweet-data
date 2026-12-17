"""Sweet Data's logo: pink icing over a dark sheet, its drips a bar chart, and the wordmark.

The mark is drawn here on a 100-unit square, from parts the hero animates. The wordmark is
Bricolage Grotesque ExtraBold (under the SIL Open Font License), as outlines so that it
shows without the font. They're in `wordmark.json`, made from Google Fonts' variable
`BricolageGrotesque[opsz,wdth,wght].ttf` with

    uv run --with fonttools --with uharfbuzz python -m tools.readme.logo FONT

`python -m tools.readme` writes the logo's files to `assets/logo/` with the figures.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from .svg import BERRY, ICING, PINK, num

WORDMARK = Path(__file__).resolve().parent / "wordmark.json"

#: The icing's band across the top, then its drips: their width, the gap between them, and
#: where each ends (a bar chart, like the sparkline in a column's header)
BAND, DRIP_W, DRIP_GAP = 30, 15.2, 6.0
DRIPS = [55, 77, 61, 88, 49]
#: Where a drip starts, under the band
DRIP_TOP = BAND - 4
#: The drop falling from the last drip, and its radius
DROP = (4 * (DRIP_W + DRIP_GAP) + DRIP_W / 2, 64.0)
DROP_R = 3.6

#: The mark on a dark page and on a light one, and the color of "sweet" beside it
THEMES = {
    "dark": {"sheet": ("#2E2338", "#1A1421"), "line": "#FFFFFF", "edge": ("#FFFFFF", 0.1)},
    "light": {"sheet": ("#FFF6EE", "#FFE6D2"), "line": "#7A4A2A", "edge": ("#783C14", 0.1)},
}
INK = {"dark": "#F3F1F7", "light": "#1F1B24"}

#: The wordmark's font, how tightly it's set (in thousandths of an em), and the space
#: between its words
FONT = {"wght": 800, "opsz": 72, "wdth": 100}
TRACKING, SPACE = -30, 260


def squircle(x: float, y: float, size: float, k: float = 5.0, points: int = 120) -> str:
    """A superellipse (an app icon's rounded square) as a path."""
    cx, cy, a = x + size / 2, y + size / 2, size / 2
    out = []
    for i in range(points):
        angle = 2 * math.pi * i / points
        c, s = math.cos(angle), math.sin(angle)
        px = cx + a * math.copysign(abs(c) ** (2 / k), c)
        py = cy + a * math.copysign(abs(s) ** (2 / k), s)
        out.append(f"{'M' if i == 0 else 'L'}{num(px)} {num(py)}")
    return "".join(out) + "Z"


def parts(theme: str, uid: str = "m") -> dict:
    """The mark's parts: its `defs`, the `sheet` under the icing, the `drips` (one each),
    the `band` of icing over them, the `drop`, and the `edge` around it all.

    Everything but the edge is drawn inside the clip `url(#{uid}c)`, in that order."""
    t = THEMES[theme]
    top, bottom = t["sheet"]
    defs = (
        f'<defs><clipPath id="{uid}c"><path d="{squircle(0, 0, 100)}"/></clipPath>'
        f'<linearGradient id="{uid}s" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/>'
        "</linearGradient>"
        # In the mark's units, so the band and the drips are one icing
        f'<linearGradient id="{uid}i" x1="0" y1="-2" x2="0" y2="{max(DRIPS)}" '
        'gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{ICING}"/><stop offset=".55" stop-color="{PINK}"/>'
        f'<stop offset="1" stop-color="{BERRY}"/></linearGradient></defs>'
    )
    lines = "".join(f"M{v} 0V100M0 {v}H100" for v in (20, 40, 60, 80))
    sheet = (
        f'<rect width="100" height="100" fill="url(#{uid}s)"/>'
        f'<path d="{lines}" stroke="{t["line"]}" stroke-opacity=".06" stroke-width=".6"/>'
    )
    drips, band = [], ["M-2 -2V", num(BAND)]
    r = DRIP_W / 2
    for k, end in enumerate(DRIPS):
        x0 = k * (DRIP_W + DRIP_GAP)
        x1 = x0 + DRIP_W
        drips.append(
            f'<path d="M{num(x0)} {DRIP_TOP}V{num(end - r)}A{num(r)} {num(r)} 0 0 0 '
            f'{num(x1)} {num(end - r)}V{DRIP_TOP}Z" fill="url(#{uid}i)"/>'
            # A shine near its end
            f'<rect x="{num(x0 + 3.4)}" y="{end - 17}" width="2.4" height="8" rx="1.2" '
            'fill="#fff" fill-opacity=".55"/>'
        )
        if k < len(DRIPS) - 1:
            # The icing curves up between drips
            g = DRIP_GAP / 2
            band.append(f"H{num(x1)}A{num(g)} {num(g)} 0 0 1 {num(x1 + DRIP_GAP)} {BAND}")
    band.append("H102V-2Z")
    cx, cy = DROP
    a = DROP_R
    drop = (
        f'<path d="M{num(cx)} {num(cy - 7)}C{num(cx + 1)} {num(cy - 4)} {num(cx + a)} '
        f"{num(cy - 2)} {num(cx + a)} {num(cy + 0.6)}A{num(a)} {num(a)} 0 1 1 {num(cx - a)} "
        f"{num(cy + 0.6)}C{num(cx - a)} {num(cy - 2)} {num(cx - 1)} {num(cy - 4)} {num(cx)} "
        f'{num(cy - 7)}Z" fill="{PINK}"/>'
    )
    color, opacity = t["edge"]
    edge = (
        f'<path d="{squircle(0.5, 0.5, 99)}" fill="none" stroke="{color}" '
        f'stroke-opacity="{opacity}"/>'
    )
    band_path = f'<path d="{"".join(band)}" fill="url(#{uid}i)"/>'
    return {
        "defs": defs,
        "sheet": sheet,
        "drips": drips,
        "band": band_path,
        "drop": drop,
        "edge": edge,
    }


def mark(theme: str, uid: str = "m") -> str:
    """The mark, on a 100-unit square."""
    p = parts(theme, uid)
    return (
        f'{p["defs"]}<g clip-path="url(#{uid}c)">{p["sheet"]}{"".join(p["drips"])}'
        f"{p['band']}{p['drop']}</g>{p['edge']}"
    )


def wordmark() -> dict:
    """The wordmark: `letters` (each a dict with its `word` and its outline `d`) in
    thousandths of an em with the baseline at 0, and the `box` its ink is in."""
    return json.loads(WORDMARK.read_text())


def baseline(height: float, size: float) -> float:
    """Where the wordmark's baseline goes, set at `size` beside a mark `height` high.

    As a browser centers a line of it (its ascent and descent are .93 and .27 of an em)."""
    return height / 2 + size * (0.93 - 0.27) / 2


def letters(theme: str, x: float, y: float, size: float, attrs=lambda n: "") -> list[str]:
    """The wordmark's letters at `size`, starting (in ink) at `x`, on the baseline `y`.

    `attrs(n)` adds attributes to the nth letter's path."""
    word = wordmark()
    scale = size / 1000
    out = [f'<g transform="translate({num(x - word["box"][0] * scale)},{num(y)}) scale({scale})">']
    for n, letter in enumerate(word["letters"]):
        color = PINK if letter["word"] == "data" else INK[theme]
        out.append(f'<path d="{letter["d"]}" fill="{color}"{attrs(n)}/>')
    out.append("</g>")
    return out


def width(size: float) -> float:
    """How wide the wordmark's ink is at `size`."""
    x0, _, x1, _ = wordmark()["box"]
    return (x1 - x0) * size / 1000


def _file(width: float, height: float, body: str) -> str:
    w, h = num(width), num(height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="Sweet Data">'
        f"<title>Sweet Data</title>{body}</svg>\n"
    )


def files() -> dict[str, str]:
    """The logo's files: the mark alone, and the mark with the wordmark beside it, each for
    a dark page and a light one."""
    out = {}
    for theme in THEMES:
        out[f"mark.{theme}.svg"] = _file(256, 256, f'<g transform="scale(2.56)">{mark(theme)}</g>')
        # As the wordmark was drawn: two-thirds as tall as the mark, and 20 px from it at 96
        height, size, gap = 96, 64, 20
        body = f'<g transform="scale({height / 100})">{mark(theme)}</g>' + "".join(
            letters(theme, height + gap, baseline(height, size), size)
        )
        out[f"lockup.{theme}.svg"] = _file(height + gap + width(size), height, body)
    return out


# -----------------------------------------------------------------------------
# The wordmark's outlines
# -----------------------------------------------------------------------------


def outline(font_path: Path) -> dict:
    """The wordmark's letters, as outlines from the font, set as `FONT`, `TRACKING`, and
    `SPACE` say (and kerned)."""
    import io

    import uharfbuzz as hb
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    font = instantiateVariableFont(TTFont(font_path), FONT)
    assert font["head"].unitsPerEm == 1000
    data = io.BytesIO()
    font.save(data)
    shaper = hb.Font(hb.Face(data.getvalue()))
    glyphs = font.getGlyphSet()
    bounds = BoundsPen(glyphs)
    letters, x = [], 0
    for word in ("sweet", "data"):
        buffer = hb.Buffer()
        buffer.add_str(word)
        buffer.guess_segment_properties()
        hb.shape(shaper, buffer, {"liga": False})
        for char, info, pos in zip(word, buffer.glyph_infos, buffer.glyph_positions):
            glyph = glyphs[font.getGlyphName(info.codepoint)]
            at = (1, 0, 0, -1, x + pos.x_offset, -pos.y_offset)  # SVG's y is down
            pen = SVGPathPen(glyphs, ntos=lambda v: str(round(v)))  # To a thousandth of an em
            glyph.draw(TransformPen(pen, at))
            glyph.draw(TransformPen(bounds, at))
            letters.append({"char": char, "word": word, "d": pen.getCommands()})
            x += pos.x_advance + TRACKING
        x += SPACE
    return {
        "font": f"Bricolage Grotesque ExtraBold at {FONT}, under the SIL Open Font License 1.1",
        "box": [round(v) for v in bounds.bounds],
        "letters": letters,
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    WORDMARK.write_text(json.dumps(outline(Path(sys.argv[1])), indent=1) + "\n")
    print(f"Wrote {WORDMARK}", file=sys.stderr)


if __name__ == "__main__":
    main()
