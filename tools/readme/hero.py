"""The README's hero: the Sweet Data wordmark over a grid of cells lighting up.

The candy bar is Sweet's logo (`assets/sweet-logo.svg`), its letters dropping in one at a
time, and "data" is typed beside it in the terminal's font. Everything finishes on the
still picture, so with reduced motion the hero is complete as it stands.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

from .svg import BLUE, PEACH, PINK, SANS, THEMES, font_css, num, svg, text

LOGO = Path(__file__).resolve().parents[2] / "assets" / "sweet-logo.svg"
WIDTH, HEIGHT = 960, 360

#: Each letter's gradient in the logo (start, end, angle as x1 y1 x2 y2)
LETTERS = {
    "s": ("#ffecd2", PEACH, "0 0 1 1"),
    "w": (BLUE, "#c2e9fb", "1 0 0 1"),
    "e1": (PINK, "#a6c1ee", "0 1 1 0"),
    "e2": (PEACH, "#ffecd2", "1 1 0 0"),
    "t": ("#a6c1ee", PINK, "0 0 1 1"),
}

TAGLINE = "Fast, friendly data viewing and editing, right in your terminal"
SUBLINE = (
    "Ten million rows in under a second · every change previewed · agents that show their work"
)
CHIPS = [
    "Parquet",
    "CSV",
    "Excel",
    "JSON",
    "Arrow",
    "S3 · GCS · Azure",
    "Hugging Face",
    "live streams",
]
INSTALL = "pip install sweet-data"

# Widths of the chips row and the install box (the code font is 15px, 9px a character)
CHIPS_W = sum(len(chip) * 7.4 + 26 for chip in CHIPS) + 8 * (len(CHIPS) - 1)
INSTALL_W = (len(INSTALL) + 2) * 9 + 32

CSS = """
.rise{animation:rise .7s cubic-bezier(.2,.8,.2,1) var(--t,0s) both}
@keyframes rise{from{opacity:0;transform:translateY(8px)}}
.drop{animation:drop .65s cubic-bezier(.3,1.5,.5,1) var(--t,0s) both}
@keyframes drop{from{opacity:0;transform:translateY(-34px)}}
.pop{transform-box:fill-box;transform-origin:center;animation:pop .5s cubic-bezier(.3,1.6,.5,1) var(--t,0s) both}
@keyframes pop{from{transform:scale(0)}}
.key{animation:key .01s step-end var(--t,0s) both}
@keyframes key{from{opacity:0}}
.caret{animation:caret .48s steps(4,end) 1.1s both}
@keyframes caret{from{transform:translateX(-201.6px)}}
.blink{animation:blink 1.1s step-end 1.6s infinite}
@keyframes blink{50%{opacity:0}}
.lit{opacity:0;animation:lit 9s ease-in-out var(--t,0s) infinite}
@keyframes lit{0%,100%{opacity:0}12%{opacity:var(--o,.5)}34%{opacity:0}}
"""


def _paths() -> list[str]:
    """The logo's letter shapes, with their coordinates rounded off."""
    source = LOGO.read_text()
    shapes = re.findall(r'<path [^>]*?d="([^"]*)"', source)

    def short(match: re.Match) -> str:
        return f"{float(match.group()):.1f}".rstrip("0").rstrip(".")

    return [re.sub(r"-?\d+\.\d+", short, d) for d in shapes]


def _grid(t: dict, clear: list[tuple[float, float, float, float]]) -> list[str]:
    """A faint grid of cells over the panel, some lighting up in candy colors.

    No cell lights up behind the boxes in `clear` (x0, y0, x1, y1), where the words are.
    """
    cw, ch = 64, 26
    rng = random.Random(7)
    spots = [
        (col, row)
        for col in range(WIDTH // cw)
        for row in range(HEIGHT // ch + 1)
        if not any(
            col * cw < x1 and (col + 1) * cw > x0 and row * ch < y1 and (row + 1) * ch > y0
            for x0, y0, x1, y1 in clear
        )
    ]
    cells = []
    for n, (col, row) in enumerate(rng.sample(spots, min(26, len(spots)))):
        color = (BLUE, PINK, PEACH)[n % 3]
        cells.append(
            f'<rect x="{col * cw + 1}" y="{row * ch + 1}" width="{cw - 1}" height="{ch - 1}" '
            f'fill="{color}" class="lit" style="--t:{num(rng.uniform(0, 9))}s;'
            f'--o:{num(rng.uniform(0.35, 0.7))}"/>'
        )
    return [
        f'<defs><pattern id="cells" width="{cw}" height="{ch}" patternUnits="userSpaceOnUse">'
        f'<path d="M{cw} 0H0V{ch}" fill="none" stroke="{t["border"]}"/></pattern>'
        '<radialGradient id="fade" cx="50%" cy="45%" r="62%">'
        '<stop offset="0" stop-color="#fff" stop-opacity=".9"/>'
        '<stop offset=".55" stop-color="#fff" stop-opacity=".35"/>'
        '<stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>'
        f'<mask id="soft"><rect width="{WIDTH}" height="{HEIGHT}" fill="url(#fade)"/></mask>'
        f'<clipPath id="panel"><rect x="1" y="1" width="{WIDTH - 2}" height="{HEIGHT - 2}" '
        'rx="13"/></clipPath></defs>',
        '<g clip-path="url(#panel)"><g mask="url(#soft)">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#cells)"/>',
        *cells,
        "</g></g>",
    ]


def _wordmark(t: dict, x: float, y: float, scale: float) -> list[str]:
    """The candy bar with "sweet" on it, at (x, y), then "data" typed beside it."""
    defs = []
    for name, (start, end, angle) in LETTERS.items():
        x1, y1, x2, y2 = angle.split()
        defs.append(
            f'<linearGradient id="{name}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">'
            f'<stop offset="0" stop-color="{start}"/><stop offset="1" stop-color="{end}"/>'
            "</linearGradient>"
        )
    defs.append(
        f'<linearGradient id="bar" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BLUE}"/>'
        f'<stop offset="1" stop-color="{PINK}"/></linearGradient>'
        f'<linearGradient id="sheen" x1="1" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{PINK}"/>'
        f'<stop offset="1" stop-color="{BLUE}"/></linearGradient>'
        '<filter id="lift" x="-20%" y="-20%" width="140%" height="160%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="2" flood-color="#000" flood-opacity=".18"/>'
        "</filter>"
        '<filter id="glow" x="-10%" y="-20%" width="120%" height="160%">'
        f'<feDropShadow dx="0" dy="10" stdDeviation="14" flood-color="{PINK}" '
        f'flood-opacity="{".35" if t["panel"] == "#ffffff" else ".22"}"/></filter>'
    )
    letters = []
    for n, (d, name) in enumerate(zip(_paths(), LETTERS)):
        letters.append(
            f'<path d="{d}" fill="url(#{name})" stroke="#fff" stroke-width="3" '
            f'filter="url(#lift)" class="drop" style="--t:{num(0.3 + 0.11 * n)}s"/>'
        )
    bar_w, bar_h = 529, 165
    out = [
        f"<defs>{''.join(defs)}</defs>",
        f'<g transform="translate({num(x)},{num(y)}) scale({scale})">',
        f'<g class="pop" style="--t:.05s">'
        f'<rect width="{bar_w}" height="{bar_h}" rx="16" fill="url(#bar)" opacity=".9" '
        'filter="url(#glow)"/>'
        f'<rect width="{bar_w}" height="{bar_h}" rx="16" fill="url(#sheen)" opacity=".4"/>'
        f'<rect x="4" y="4" width="{bar_w - 8}" height="{bar_h - 8}" rx="13" fill="none" '
        'stroke="#fff" stroke-opacity=".35" stroke-width="3"/></g>',
        '<g transform="translate(24.3,18.9)">',
        *letters,
        "</g></g>",
    ]
    # "data", a key at a time, with the cursor moving along and then blinking
    size = 84
    dx = x + bar_w * scale + 26
    baseline = y + bar_h * scale / 2 + 0.73 * size / 2
    for n, ch in enumerate("data"):
        out.append(
            f'<text x="{num(dx + n * 0.6 * size)}" y="{num(baseline)}" class="word key" '
            f'fill="{t["ink"]}" style="--t:{num(1.1 + 0.12 * (n + 1))}s">{ch}</text>'
        )
    cursor_x = dx + 4 * 0.6 * size + 8
    out.append(
        f'<g class="caret"><rect x="{num(cursor_x)}" y="{num(baseline - 0.73 * size)}" '
        f'width="{num(0.45 * size)}" height="{num(0.73 * size)}" rx="3" fill="{t["accent"]}" '
        'class="blink"/></g>'
    )
    return out


def _chips(t: dict, y: float) -> list[str]:
    widths = [len(chip) * 7.4 + 26 for chip in CHIPS]
    gap = 8
    x = (WIDTH - CHIPS_W) / 2
    out = []
    for n, (chip, w) in enumerate(zip(CHIPS, widths)):
        out.append(
            f'<g class="pop" style="--t:{num(2.2 + 0.07 * n)}s">'
            f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="28" rx="14" '
            f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
            f'<text x="{num(x + w / 2)}" y="{num(y + 18.5)}" text-anchor="middle" class="chip" '
            f'fill="{t["ink"]}">{text(chip)}</text></g>'
        )
        x += w + gap
    return out


def _install(t: dict, y: float) -> list[str]:
    w = INSTALL_W
    x = (WIDTH - w) / 2
    return [
        f'<g class="rise" style="--t:2.9s">'
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="36" rx="8" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
        f'<text x="{num(x + 16)}" y="{num(y + 23)}" class="code">'
        f'<tspan fill="{t["accent"]}">$ </tspan><tspan fill="{t["ink"]}">{INSTALL}</tspan>'
        "</text></g>"
    ]


def figure(theme: str) -> str:
    t = THEMES[theme]
    scale = 0.56
    mark_w = 529 * scale + 26 + 4 * 0.6 * 84 + 8 + 0.45 * 84
    # Where the words are, roughly (the sans text at about half its size a character)
    clear = [
        ((WIDTH - mark_w) / 2, 40, (WIDTH + mark_w) / 2, 40 + 165 * scale),
        *[
            (WIDTH / 2 - w / 2, y0, WIDTH / 2 + w / 2, y1)
            for w, y0, y1 in [
                (len(TAGLINE) * 12, 162, 194),
                (len(SUBLINE) * 7.5, 200, 220),
                (CHIPS_W, 238, 266),
                (INSTALL_W, 292, 328),
            ]
        ],
    ]
    body = [
        *_grid(t, clear),
        *_wordmark(t, (WIDTH - mark_w) / 2, 40, scale),
        f'<text x="{WIDTH / 2}" y="186" text-anchor="middle" class="tagline rise" '
        f'fill="{t["ink"]}" style="--t:1.7s">{text(TAGLINE)}</text>',
        f'<text x="{WIDTH / 2}" y="214" text-anchor="middle" class="sub rise" '
        f'fill="{t["muted"]}" style="--t:1.9s">{text(SUBLINE)}</text>',
        *_chips(t, 238),
        *_install(t, 292),
    ]
    css = (
        font_css("$ " + INSTALL, "data")
        + f"text{{font-family:{SANS}}}"
        + ".word{font:700 84px JBM,'JetBrains Mono',ui-monospace,monospace}"
        + ".code{font:15px JBM,'JetBrains Mono',ui-monospace,monospace}"
        + ".tagline{font-size:24px;font-weight:600;letter-spacing:-.01em}"
        + ".sub{font-size:15px}.chip{font-size:13px;font-weight:500}"
        + CSS.replace("\n", "")
    )
    title = (
        "Sweet Data: the candy-colored Sweet logo with 'data' typed beside it, over a grid of "
        f"cells lighting up. {TAGLINE}. {SUBLINE.replace(' · ', ', ')}. It opens "
        f"{', '.join(CHIPS[:-1])}, and {CHIPS[-1]}. Install it with {INSTALL}."
    )
    return svg(t, WIDTH, HEIGHT, title, css, body)
