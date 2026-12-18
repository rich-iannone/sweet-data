"""The README's hero: Sweet Data's logo over a grid of cells lighting up.

The logo is drawn as in `assets/logo/` (by `logo.py`): the icing slides onto the mark and
pours down it in drips, the wordmark's letters drop in beside it, and then a drop of icing
falls from the last drip every few seconds. Everything else finishes on the still picture,
so with reduced motion the hero is complete as it stands.
"""

from __future__ import annotations

import random

from . import logo
from .svg import CARAMEL, ICING, PINK, SANS, THEMES, font_css, num, svg, text

WIDTH, HEIGHT = 960, 360

#: How far down the logo is, the mark's size, the wordmark's, and the space between them
TOP, MARK, WORD, GAP = 30, 108, 74, 22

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

#: When each drip starts to pour (irregular, as icing is)
POUR = [0.5, 0.62, 0.55, 0.68, 0.58]
#: How often a drop falls, and when the first one starts to form
DRIP_EVERY, FIRST_DROP = 3.4, 1.6

CSS = """
.rise{animation:rise .7s cubic-bezier(.2,.8,.2,1) var(--t,0s) both}
@keyframes rise{from{opacity:0;transform:translateY(8px)}}
.pop{transform-box:fill-box;transform-origin:center;animation:pop .5s cubic-bezier(.3,1.6,.5,1) var(--t,0s) both}
@keyframes pop{from{transform:scale(0)}}
.appear{transform-box:fill-box;transform-origin:center;animation:appear .5s cubic-bezier(.3,1.4,.5,1) var(--t,0s) both}
@keyframes appear{from{opacity:0;transform:scale(.6)}}
.slide{animation:slide .45s cubic-bezier(.3,0,.3,1) var(--t,0s) both}
@keyframes slide{from{transform:translateY(-34px)}}
.pour{animation:pour 1s cubic-bezier(.25,.75,.3,1) var(--t,0s) both}
@keyframes pour{from{transform:translateY(var(--d))}}
.land{animation:land .6s cubic-bezier(.3,1.5,.5,1) var(--t,0s) both}
@keyframes land{from{opacity:0;transform:translateY(-450px)}}
.fall{transform-box:fill-box;transform-origin:50% 0;animation:fall var(--p) linear var(--t,0s) infinite backwards}
@keyframes fall{0%{transform:translateY(-14px) scale(0);animation-timing-function:ease-out}
30%{transform:translateY(-10px) scale(1);animation-timing-function:ease-in-out}
42%{transform:translateY(-9px) scale(1);animation-timing-function:cubic-bezier(.5,0,1,.5)}
72%,100%{transform:translateY(48px) scale(1)}}
.lit{opacity:0;animation:lit 9s ease-in-out var(--t,0s) infinite}
@keyframes lit{0%,100%{opacity:0}12%{opacity:var(--o,.5)}34%{opacity:0}}
"""


def _grid(t: dict, clear: list[tuple[float, float, float, float]]) -> list[str]:
    """A faint grid of cells over the panel, some lighting up in the logo's colors.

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
        color = (ICING, PINK, CARAMEL)[n % 3]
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


def _logo(theme: str, x: float, y: float) -> list[str]:
    """The mark at (x, y), and the wordmark beside it."""
    p = logo.parts(theme, "m")
    pours = [
        # Each drip starts tucked up under the band, and pours out from under it
        f'<g class="pour" style="--t:{num(start)}s;--d:{num(logo.DRIP_TOP - end)}px">{drip}</g>'
        for drip, end, start in zip(p["drips"], logo.DRIPS, POUR)
    ]
    out = [
        f'<g transform="translate({num(x)},{num(y)}) scale({num(MARK / 100)})">',
        f'<g class="appear" style="--t:.05s">{p["defs"]}<g clip-path="url(#mc)">{p["sheet"]}',
        '<g class="slide" style="--t:.2s">',
        *pours,
        p["band"],
        "</g>",
        f'<g class="fall" style="--t:{num(FIRST_DROP)}s;--p:{num(DRIP_EVERY)}s">{p["drop"]}</g>',
        f"</g>{p['edge']}</g></g>",
    ]
    # The letters of "sweet", then of "data"
    sweet = len("sweet")
    out += logo.letters(
        theme,
        x + MARK + GAP,
        y + logo.baseline(MARK, WORD),
        WORD,
        lambda n: f' class="land" style="--t:{num(0.75 + 0.07 * n + 0.12 * (n >= sweet))}s"',
    )
    return out


def _chips(t: dict, y: float) -> list[str]:
    widths = [len(chip) * 7.4 + 26 for chip in CHIPS]
    gap = 8
    x = (WIDTH - CHIPS_W) / 2
    out = []
    for n, (chip, w) in enumerate(zip(CHIPS, widths)):
        out.append(
            f'<g class="pop" style="--t:{num(1.85 + 0.07 * n)}s">'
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
        f'<g class="rise" style="--t:2.45s">'
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="36" rx="8" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
        f'<text x="{num(x + 16)}" y="{num(y + 23)}" class="code">'
        f'<tspan fill="{t["accent"]}">$ </tspan><tspan fill="{t["ink"]}">{INSTALL}</tspan>'
        "</text></g>"
    ]


def figure(theme: str) -> str:
    css, body, title = parts(theme)
    return svg(THEMES[theme], WIDTH, HEIGHT, title, css, body)


def parts(theme: str) -> tuple[str, list[str], str]:
    """The hero's CSS, what's drawn (WIDTH by HEIGHT), and its title, for `figure` (and
    for the launch GIF's card, which draws it at another size)."""
    t = THEMES[theme]
    logo_w = MARK + GAP + logo.width(WORD)
    x = (WIDTH - logo_w) / 2
    # Where the words are, roughly (the sans text at about half its size a character)
    clear = [
        (x, TOP, x + logo_w, TOP + MARK),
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
        *_logo(theme, x, TOP),
        f'<text x="{WIDTH / 2}" y="186" text-anchor="middle" class="tagline rise" '
        f'fill="{t["ink"]}" style="--t:1.45s">{text(TAGLINE)}</text>',
        f'<text x="{WIDTH / 2}" y="214" text-anchor="middle" class="sub rise" '
        f'fill="{t["muted"]}" style="--t:1.6s">{text(SUBLINE)}</text>',
        *_chips(t, 238),
        *_install(t, 292),
    ]
    css = (
        font_css("$ " + INSTALL)
        + f"text{{font-family:{SANS}}}"
        + ".code{font:15px JBM,'JetBrains Mono',ui-monospace,monospace}"
        + ".tagline{font-size:24px;font-weight:600;letter-spacing:-.01em}"
        + ".sub{font-size:15px}.chip{font-size:13px;font-weight:500}"
        + CSS.replace("\n", "")
    )
    title = (
        "Sweet Data: its logo, pink icing pouring down a square in drips that make a bar chart, "
        "beside the words 'sweet data', over a grid of cells lighting up. "
        f"{TAGLINE}. {SUBLINE.replace(' · ', ', ')}. It opens "
        f"{', '.join(CHIPS[:-1])}, and {CHIPS[-1]}. Install it with {INSTALL}."
    )
    return css, body, title
