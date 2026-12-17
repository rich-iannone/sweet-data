"""What the README's figures are drawn with: themes, fonts, and CSS animation over a cycle.

A README image can't run a script or load a font, but it does play the CSS animations in its
own <style> and use fonts embedded in it. Each figure loops over one cycle; what shows when
is `visibility` keyframes over that cycle, so a shot of the viewer is on screen for exactly
as long as it was when recorded.
"""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path

PLAYER = Path(__file__).resolve().parents[1] / "demo" / "player"

SANS = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
#: The terminal's font, embedded (as `JBM`), then what's there if it can't be
MONO = "JBM, 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

#: The page around a figure; the terminal is dark in both
THEMES = {
    "light": {
        "ink": "#0f172a",
        "muted": "#64748b",
        "faint": "#94a3b8",
        "panel": "#ffffff",
        "surface": "#f6f7f9",
        "border": "#e2e5ea",
        "accent": "#db2777",
        "shadow": "0.16",
    },
    "dark": {
        "ink": "#e6edf3",
        "muted": "#8b949e",
        "faint": "#6e7681",
        "panel": "#0d1117",
        "surface": "#161b22",
        "border": "#30363d",
        "accent": "#f9a8d4",
        "shadow": "0.5",
    },
}

#: Sweet's colors (from the logo): its pink icing, lighter at the top and deeper at the
#: bottom, and a caramel to go with it
PINK, ICING, BERRY, CARAMEL = "#FF4F9A", "#FF8CC0", "#F0368A", "#FFA62B"

STILL_CSS = (
    "@media (prefers-reduced-motion:reduce){*{animation:none!important}.moving{display:none}}"
)


def num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if v % 1 else str(int(v))


def text(s: str) -> str:
    return escape(s, quote=False)


def svg(t: dict, width: float, height: float, title: str, css: str, body: list[str]) -> str:
    """A figure: a rounded panel in the theme's colors, with `body` on it."""
    w, h = num(width), num(height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}" xml:space="preserve">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>{css}{STILL_CSS}</style>\n"
        f'<rect x="0.5" y="0.5" width="{num(width - 1)}" height="{num(height - 1)}" rx="14" '
        f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


# -----------------------------------------------------------------------------
# Fonts
# -----------------------------------------------------------------------------


def _subset(path: Path, chars: str) -> bytes:
    """The font with only `chars` in it, if fontTools (and brotli) are installed."""
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
    except ImportError:
        return path.read_bytes()
    font = TTFont(path, recalcTimestamp=False)  # The same figure every run, for git
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = []  # No ligatures: a terminal has none
    options.name_IDs = []
    subsetter = subset.Subsetter(options)
    subsetter.populate(text=chars)
    subsetter.subset(font)
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def font_css(regular: str, bold: str = "") -> str:
    """@font-face rules embedding JetBrains Mono (as `JBM`) for these characters."""
    rules = []
    for chars, weight, name in ((regular, 400, "Regular"), (bold, 700, "Bold")):
        if not chars:
            continue
        data = _subset(PLAYER / f"JetBrainsMono-{name}.subset.woff2", chars + " ")
        rules.append(
            f"@font-face{{font-family:JBM;font-weight:{weight};"
            f"src:url(data:font/woff2;base64,{base64.b64encode(data).decode()}) format('woff2')}}"
        )
    return "".join(rules)


# -----------------------------------------------------------------------------
# Timing
# -----------------------------------------------------------------------------


class Timeline:
    """Animations over one cycle of `duration` seconds, as CSS classes.

    `shown(intervals)` is a class that makes an element visible during those intervals (and
    hidden otherwise); elements with the same intervals share it. With `poster` set, the
    element is also visible where nothing animates (reduced motion)."""

    def __init__(self, duration: float):
        self.duration = duration
        self.rules: list[str] = []
        self._classes: dict[tuple, str] = {}

    def pct(self, seconds: float) -> str:
        share = min(100.0, max(0.0, 100 * seconds / self.duration))
        return f"{share:.3f}".rstrip("0").rstrip(".") + "%"

    def _rule(self, key: tuple, css: str, keyframes: str) -> str:
        if key not in self._classes:
            name = f"k{len(self._classes)}"
            self._classes[key] = name
            self.rules.append(f".{name}{{animation:{name} {css}}}@keyframes {name}{{{keyframes}}}")
        return self._classes[key]

    def shown(self, intervals: list[tuple[float, float]]) -> str:
        """Classes for an element shown during `intervals` (seconds), or "" if always."""
        intervals = [(a, b) for a, b in intervals if b > a]
        if intervals == [(0, self.duration)] or (
            len(intervals) == 1 and intervals[0][0] <= 0 and intervals[0][1] >= self.duration
        ):
            return ""
        stops = []
        for a, b in intervals:
            stops.append(f"{self.pct(a)}{{visibility:visible}}")
            if b < self.duration:
                stops.append(f"{self.pct(b)}{{visibility:hidden}}")
        if intervals[0][0] > 0:
            stops.insert(0, "0%{visibility:hidden}")
        key = ("shown", tuple(intervals))
        return "v " + self._rule(key, f"{num(self.duration)}s step-end infinite", "".join(stops))

    def fade(self, start: float, end: float, ease: float = 0.2) -> str:
        """Classes for an element that fades in at `start` and out by `end`."""
        a, b = start, max(start + 2 * ease, end)
        stops = (
            f"0%,{self.pct(a)}{{opacity:0}}{self.pct(a + ease)},{self.pct(b - ease)}{{opacity:1}}"
            f"{self.pct(b)},100%{{opacity:0}}"
        )
        return "o " + self._rule(("fade", a, b), f"{num(self.duration)}s linear infinite", stops)

    def typing(self, start: float, chars: int, rate: float, width: float) -> str:
        """A class that moves an element `width` to the right a step per character typed."""
        end = start + chars * rate
        stops = (
            f"0%,{self.pct(start)}{{transform:translateX(0)}}"
            f"{self.pct(end)},100%{{transform:translateX({num(width)}px)}}"
        )
        css = f"{num(self.duration)}s steps({chars},end) infinite"
        return self._rule(("typing", start, chars, rate, width), css, stops)

    def css(self) -> str:
        # Hidden until shown, and the poster (with no animation) is shown
        return ".v{visibility:hidden}.o{opacity:0}.p{visibility:visible}.o.p{opacity:1}" + "".join(
            self.rules
        )
