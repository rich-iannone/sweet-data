"""A recorded scene as an animated SVG: Sweet in a terminal window, playing the scene as it
was recorded, with each step's keys and caption under the window.

The screen comes from the capture's rows. Each distinct row is drawn once (in `<defs>`) and
placed with `<use>` wherever and whenever it shows, so a row that never changes is one
element and a cursor moving down a column is two rows changing. A scene can start at a shell
prompt (`prompt`), and can have an agent's chat beside the viewer (`chat`), with what it
said and the tools it called appearing as the agent's steps play. A scene recorded in Rex
(`rex: true`) is its panes side by side, as recorded (its chat is one of them), with a title
over each (`window`, a list).
"""

from __future__ import annotations

import textwrap
from typing import Any

from .svg import ICING, MONO, PINK, SANS, THEMES, Timeline, font_css, num, svg, text

CELL_W, CELL_H = 8.4, 17.5  # JetBrains Mono at 14px, with a line height of 1.25
BASELINE = 13.8
PAD = 14  # Around the screen, in the window
BAR = 32  # The window's title bar
MARGIN = 24  # Around the window
STRIP = 58  # Under the window: the caption, and the progress track

#: The terminal and the window around it (dark, on either theme)
TERM = {
    "bg": "#121212",
    "fg": "#e0e0e0",
    "bar": "#1c1c21",
    "edge": "#2e2e36",
    "title": "#8b8b96",
    "muted": "#8a8a8a",
    "dots": ("#ff5f57", "#febc2e", "#28c840"),
}
#: Colors in the shell and the agent's chat
SHELL = {"path": "#7aa2f7", "command": "#9ece6a", "claude": "#d97757", "tool": "#4eba65"}

#: How the shell prompt plays: typing starts, a character's time, Enter, and how long Sweet
#: took to show its first rows (a 10M-row Parquet file, measured from the command: 0.46 to
#: 0.52 s on an M3 Pro)
TYPE_START, TYPE_RATE, ENTER_PAUSE, STARTUP = 0.6, 0.07, 0.3, 0.5


class Colors:
    """Each color used, as a class (`.c3{fill:...}`)."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def __getitem__(self, color: str) -> str:
        return self.names.setdefault(color.lower(), f"c{len(self.names)}")

    def css(self) -> str:
        return "".join(f".{name}{{fill:{color}}}" for color, name in self.names.items())


class Glyphs:
    """The characters drawn in the embedded font, by weight (for its subset)."""

    def __init__(self) -> None:
        self.regular: set[str] = set()
        self.bold: set[str] = set()

    def add(self, s: str, bold: bool = False) -> str:
        (self.bold if bold else self.regular).update(s)
        return s

    def css(self) -> str:
        return font_css("".join(sorted(self.regular)), "".join(sorted(self.bold)))


class Rows:
    """Distinct terminal rows, each drawn once as `<g id="rN">` for `<use>` to place."""

    def __init__(self, colors: Colors, glyphs: Glyphs) -> None:
        self.colors, self.glyphs = colors, glyphs
        self.defs: list[str] = []
        self._ids: dict[str, str] = {}

    def id(self, line: list[Any]) -> str | None:
        bg_spans, text_spans = line
        if not bg_spans and not text_spans:
            return None
        key = repr(line)
        if key not in self._ids:
            self._ids[key] = f"r{len(self._ids)}"
            self.defs.append(f'<g id="{self._ids[key]}">{self._draw(line)}</g>')
        return self._ids[key]

    def _draw(self, line: list[Any]) -> str:
        bg_spans, text_spans = line
        out = [
            f'<rect x="{num(col * CELL_W)}" width="{num(length * CELL_W)}" height="{CELL_H}" '
            f'class="{self.colors[color]}"/>'
            for col, length, color in bg_spans
        ]
        spans = []
        for span in text_spans:
            col, s, color = span[:3]
            classes = span[3] if len(span) > 3 else ""
            bold = "bold" in classes
            names = [self.colors[color]] + ["B"] * bold + ["I"] * ("italic" in classes)
            spans.append(
                f'<tspan x="{num(col * CELL_W)}" class="{" ".join(names)}">'
                f"{text(self.glyphs.add(s, bold))}</tspan>"
            )
            x, width = num(col * CELL_W), num(len(s) * CELL_W)
            if "underline" in classes:
                out.append(
                    f'<rect x="{x}" y="15.6" width="{width}" height="1" class="{names[0]}"/>'
                )
            if "strike" in classes:
                out.append(
                    f'<rect x="{x}" y="9.2" width="{width}" height="1.2" class="{names[0]}"/>'
                )
        if spans:
            out.append(f'<text y="{BASELINE}">{"".join(spans)}</text>')
        return "".join(out)


def _counted(labels: list[str]) -> list[str]:
    """Labels with a run of the same one counted: ["→", "→", "i"] is ["→ ×2", "i"]."""
    runs: list[list[Any]] = []
    for label in labels:
        if runs and runs[-1][0] == label:
            runs[-1][1] += 1
        else:
            runs.append([label, 1])
    return [f"{label} ×{n}" if n > 1 else label for label, n in runs]


# -----------------------------------------------------------------------------
# Layers
# -----------------------------------------------------------------------------


def _screen(capture: dict, offset: float, tl: Timeline, rows: Rows, poster: float) -> list[str]:
    """The viewer's rows, each shown when it was on screen (from `offset` into the cycle)."""
    shots = capture["shots"]
    times = [shot["time"] + offset for shot in shots] + [tl.duration]
    shown: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for shot, start, end in zip(shots, times, times[1:]):
        if end <= start:
            continue  # Replaced by a shot taken at the same time
        for y, line in enumerate(shot["lines"]):
            row = rows.id(line)
            if row is None:
                continue
            intervals = shown.setdefault((y, row), [])
            if intervals and intervals[-1][1] == start:
                intervals[-1] = (intervals[-1][0], end)
            else:
                intervals.append((start, end))
    out = []
    for (y, row), intervals in shown.items():
        classes = tl.shown(intervals)
        if classes and any(a <= poster < b for a, b in intervals):
            classes += " p"
        attr = f' class="{classes}"' if classes else ""
        out.append(f'<use href="#{row}" y="{num(y * CELL_H)}"{attr}/>')
    return out


def _highlights(capture: dict, offset: float, tl: Timeline, poster_step: int) -> list[str]:
    out = []
    for n, step in enumerate(capture["steps"]):
        start = step["shown"] + offset
        for item in step["highlights"]:
            r = item["region"]
            classes = tl.fade(start, start + step["hold"]) + (" p" if n == poster_step else "")
            out.append(
                f'<rect x="{num(r["col"] * CELL_W - 2)}" y="{num(r["row"] * CELL_H - 1)}" '
                f'width="{num(r["width"] * CELL_W + 4)}" height="{num(r["height"] * CELL_H + 2)}" '
                f'rx="4" class="hl {classes}"/>'
            )
    return out


def _shell(command: str, tl: Timeline, colors: Colors, glyphs: Glyphs) -> tuple[list[str], float]:
    """A shell prompt where `command` is typed and run; and when the viewer's first rows show."""
    path = "~/data"
    typed = TYPE_START + len(command) * TYPE_RATE
    enter = typed + ENTER_PAUSE
    ready = enter + STARTUP
    x = (len(path) + 3) * CELL_W
    name, _, rest = command.partition(" ")
    glyphs.add(path + " $ " + command)
    return [
        f'<g class="{tl.shown([(0, ready)])}">',
        f'<text y="{BASELINE}"><tspan class="{colors[SHELL["path"]]}">{path}</tspan>'
        f'<tspan class="{colors[TERM["muted"]]}"> $ </tspan>'
        f'<tspan x="{num(x)}" class="{colors[SHELL["command"]]}">{text(name)}</tspan>'
        f'<tspan class="{colors[TERM["fg"]]}"> {text(rest)}</tspan></text>',
        f'<g class="{tl.shown([(0, enter)])}">',
        *_typing(tl, "typed-command", command, x, TYPE_RATE, colors),
        "</g>",
        f'<rect y="{CELL_H}" width="{CELL_W}" height="{CELL_H}" '
        f'class="cursor {tl.shown([(enter, ready)])}"/>',
        "</g>",
    ], ready


def _typing(
    tl: Timeline, name: str, typed: str, x: float, rate: float, colors: Colors
) -> list[str]:
    """A cursor and a cover over `typed` (drawn at `x`), moving right a character at a time
    from TYPE_START, so the text shows as it's typed. The cover is cut off at the end of the
    text, so it never hides anything beyond (`name` names the clip that does that)."""
    moving = tl.typing(TYPE_START, len(typed), rate, len(typed) * CELL_W)
    span = (len(typed) + 1) * CELL_W
    return [
        f'<clipPath id="{name}"><rect x="{num(x)}" width="{num(span)}" height="{CELL_H}"/>'
        f'</clipPath><g clip-path="url(#{name})"><g class="{moving}">'
        f'<rect x="{num(x)}" width="{CELL_W}" height="{CELL_H}" class="cursor"/>'
        f'<rect x="{num(x + CELL_W)}" width="{num(span)}" '
        f'height="{CELL_H}" class="{colors[TERM["bg"]]}"/></g></g>'
    ]


def _chat(
    scene: dict, capture: dict, cols: int, rows: int, tl: Timeline, colors: Colors, glyphs: Glyphs,
    offset: float, poster: float,
) -> list[str]:  # fmt: skip
    """The agent's side: its chat, filling in as the scene's agent steps play.

    The scene's own `chat` is typed in first (what you asked); each step's `chat` entries
    (`you`, `agent`, or a `tool` call and its `result`) appear as the step starts, a little
    apart, or at `at` seconds into the step."""
    fg, muted = colors[TERM["fg"]], colors[TERM["muted"]]
    width = cols - 2
    out = [
        # A welcome box, as Claude Code starts with
        f'<rect x="0.5" y="{num(CELL_H * 0.5)}" width="{num(cols * CELL_W - 1)}" '
        f'height="{num(CELL_H * 2)}" rx="6" fill="none" stroke="{SHELL["claude"]}"/>',
        _star(CELL_W * 1.5, CELL_H * 1.5, SHELL["claude"]),
        f'<text y="{num(CELL_H + BASELINE)}"><tspan x="{num(CELL_W * 3)}" class="{fg} B">'
        f"{glyphs.add('Claude Code', True)}</tspan>"
        f'<tspan class="{muted}">{glyphs.add("  ~/data")}</tspan></text>',
    ]

    entries: list[tuple[float, dict]] = []
    asked = scene.get("chat", [])
    question = asked[0]["you"] if asked else ""
    typed = TYPE_START + len(question) * TYPE_RATE * 0.8
    sent = typed + ENTER_PAUSE
    for entry in asked:
        entries.append((sent, entry))
    for step, source in zip(capture["steps"], scene["steps"]):
        for n, entry in enumerate(source.get("chat", [])):
            entries.append((step["time"] + offset + entry.get("at", 0.8 * n), entry))

    y = 4
    for start, entry in entries:
        lines: list[str] = []
        top = num(y * CELL_H)
        if "you" in entry:
            for n, line in enumerate(textwrap.wrap(entry["you"], width)):
                lines.append(
                    f'<text y="{num(n * CELL_H + BASELINE)}"><tspan class="{muted}">'
                    f'{"> " if n == 0 else "  "}</tspan><tspan class="{fg}">'
                    f"{text(glyphs.add(line))}</tspan></text>"
                )
            glyphs.add("> ")
        elif "tool" in entry:
            name, _, args = entry["tool"].partition("(")
            lines.append(_dot(SHELL["tool"]))
            lines.append(
                f'<text y="{BASELINE}"><tspan x="{num(2 * CELL_W)}" class="{fg} B">'
                f"{text(glyphs.add(name, True))}</tspan>"
                f'<tspan class="{fg}">{text(glyphs.add("(" + args if args else ""))}</tspan></text>'
            )
            if entry.get("result"):
                result = glyphs.add("└ " + entry["result"])
                lines.append(
                    f'<text y="{num(CELL_H + BASELINE)}"><tspan x="{num(2 * CELL_W)}" '
                    f'class="{muted}">{text(result)}</tspan></text>'
                )
        else:
            lines.append(_dot(TERM["fg"]))
            for n, line in enumerate(textwrap.wrap(entry["agent"], width)):
                lines.append(
                    f'<text y="{num(n * CELL_H + BASELINE)}"><tspan x="{num(2 * CELL_W)}" '
                    f'class="{fg}">{text(glyphs.add(line))}</tspan></text>'
                )
        height = sum(1 for line in lines if line.startswith("<text"))
        longest = max(len(entry.get("result", "")) + 4, len(entry.get("tool", "")) + 2)
        if longest > cols:
            raise ValueError(f"{entry} is wider than the chat ({cols} columns)")
        classes = tl.shown([(start, tl.duration)]) + (" p" if start <= poster else "")
        out.append(f'<g transform="translate(0,{top})" class="{classes}">{"".join(lines)}</g>')
        y += height + 1
    if y > rows - 3:
        raise ValueError(f"The chat needs {y} rows, and there are {rows - 3} above its input")

    # The input box, where the question is typed and sent
    box_y = (rows - 3) * CELL_H + CELL_H / 2
    out.append(
        f'<rect x="0.5" y="{num(box_y)}" width="{num(cols * CELL_W - 1)}" '
        f'height="{num(CELL_H * 2)}" rx="6" fill="none" stroke="#4a4a52"/>'
    )
    line_y = (rows - 2) * CELL_H
    out.append(
        f'<g transform="translate(0,{num(line_y)})"><text y="{BASELINE}">'
        f'<tspan x="{num(CELL_W)}" class="{muted}">&gt;</tspan></text>'
    )
    if question:
        out += [
            f'<g class="{tl.shown([(0, sent)])}"><text y="{BASELINE}">'
            f'<tspan x="{num(3 * CELL_W)}" class="{fg}">{text(glyphs.add(question))}</tspan></text>',
            *_typing(tl, "typed-question", question, 3 * CELL_W, TYPE_RATE * 0.8, colors),
            "</g>",
        ]
    out.append(
        f'<rect x="{num(3 * CELL_W)}" width="{CELL_W}" height="{CELL_H}" '
        f'class="cursor {tl.shown([(sent, tl.duration)])}"/></g>'
    )
    return out


def _dot(color: str) -> str:
    return f'<circle cx="{num(CELL_W * 0.6)}" cy="{num(CELL_H / 2)}" r="3.4" fill="{color}"/>'


def _star(cx: float, cy: float, color: str) -> str:
    """Claude's asterisk."""
    r = 5.2
    spokes = "".join(
        f"M{num(cx + dx * r)},{num(cy + dy * r)}L{num(cx - dx * r)},{num(cy - dy * r)}"
        for dx, dy in ((1, 0), (0, 1), (0.7071, 0.7071), (0.7071, -0.7071))
    )
    return f'<path d="{spokes}" stroke="{color}" stroke-width="1.8" stroke-linecap="round"/>'


def _captions(
    capture: dict, offset: float, tl: Timeline, t: dict, x: float, y: float, width: float,
    glyphs: Glyphs, poster_step: int,
) -> list[str]:  # fmt: skip
    """Under the window: each step's keys (or agent calls) as badges, and its caption."""
    steps = capture["steps"]
    starts = [0.0] + [step["time"] + offset for step in steps[1:]] + [tl.duration]
    out = []
    numbered = [n for n, step in enumerate(steps) if step.get("caption")]
    for n, step in enumerate(steps):
        parts, bx = [], x
        badges = [(label, False) for label in _counted((step.get("keys") or "").split())]
        badges += [(label, True) for label in _counted(step.get("calls", []))]
        for label, agent in badges:
            w = len(label) * 7.2 + 16
            stroke = t["accent"] if agent else t["border"]
            ink = t["accent"] if agent else t["ink"]
            parts.append(
                f'<rect x="{num(bx)}" y="{num(y)}" width="{num(w)}" height="24" rx="6" '
                f'fill="{t["surface"]}" stroke="{stroke}"/>'
                f'<text x="{num(bx + 8)}" y="{num(y + 16.5)}" class="m" fill="{ink}">'
                f"{text(glyphs.add(label))}</text>"
            )
            bx += w + 6
        if step.get("caption"):
            parts.append(
                f'<text x="{num(bx + (6 if badges else 0))}" y="{num(y + 17)}" class="cap" '
                f'fill="{t["ink"]}">{text(step["caption"])}</text>'
            )
        if n in numbered:
            label = f"{numbered.index(n) + 1} / {len(numbered)}"
            parts.append(
                f'<text x="{num(x + width)}" y="{num(y + 16.5)}" class="m" text-anchor="end" '
                f'fill="{t["faint"]}">{glyphs.add(label)}</text>'
            )
        classes = tl.shown([(starts[n], starts[n + 1])]) + (" p" if n == poster_step else "")
        out.append(f'<g class="{classes}">{"".join(parts)}</g>')

    # The progress track, with a tick where each captioned step starts
    track_y = y + 38
    ticks = "".join(
        f'<circle cx="{num(x + width * starts[n] / tl.duration)}" cy="{num(track_y + 1.5)}" '
        f'r="2.5" fill="{t["faint"]}"/>'
        for n in numbered
        if n
    )
    out.append(
        f'<g class="moving"><rect x="{num(x)}" y="{num(track_y)}" width="{num(width)}" '
        f'height="3" rx="1.5" fill="{t["border"]}"/>{ticks}'
        f'<rect x="{num(x)}" y="{num(track_y)}" width="{num(width)}" height="3" rx="1.5" '
        f'fill="url(#candy)" class="progress"/></g>'
    )
    return out


# -----------------------------------------------------------------------------
# The figure
# -----------------------------------------------------------------------------


def prompt_time(scene: dict) -> float:
    """How long a scene's shell prompt plays before the viewer shows (0 without one)."""
    if not scene.get("prompt"):
        return 0.0
    return TYPE_START + len(scene["prompt"]) * TYPE_RATE + ENTER_PAUSE + STARTUP


def figure(scene: dict, capture: dict, theme: str) -> str:
    """The scene as an SVG for the README, in the light or dark theme."""
    t = THEMES[theme]
    cols, rows = capture["size"]
    # (A Rex scene's chat is on screen already, in a pane of its own)
    chat_cols = scene.get("chat_width", 36) if "chat" in scene and not scene.get("rex") else 0
    colors, glyphs = Colors(), Glyphs()
    lines = Rows(colors, glyphs)

    offset = prompt_time(scene)
    tl = Timeline(capture["duration"] + offset)
    poster_step = scene.get("poster", 1) - 1
    step = capture["steps"][poster_step]
    poster = step["shown"] + offset + min(0.6, step["hold"] / 2)

    screen_w, screen_h = cols * CELL_W, rows * CELL_H
    chat_w = chat_cols * CELL_W
    split = chat_w + 2 * PAD if chat_cols else 0
    win_w = PAD + split + screen_w + PAD
    win_h = BAR + PAD + screen_h + PAD
    width, height = 2 * MARGIN + win_w, MARGIN + win_h + STRIP + MARGIN
    wx, wy = MARGIN, MARGIN
    sx, sy = wx + PAD + split, wy + BAR + PAD

    body = [
        # (In sRGB, as the default linear RGB rounds the window's dark gray off)
        f'<defs>{{rows}}<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%" '
        'color-interpolation-filters="sRGB">'
        f'<feDropShadow dx="0" dy="8" stdDeviation="12" flood-opacity="{t["shadow"]}"/></filter>'
        f'<linearGradient id="candy"><stop offset="0" stop-color="{ICING}"/>'
        f'<stop offset="1" stop-color="{PINK}"/></linearGradient>'
        f'<clipPath id="window"><rect x="{wx}" y="{wy}" width="{num(win_w)}" '
        f'height="{num(win_h)}" rx="10"/></clipPath></defs>',
        # The window
        f'<rect x="{wx}" y="{wy}" width="{num(win_w)}" height="{num(win_h)}" rx="10" '
        f'fill="{TERM["bg"]}" filter="url(#shadow)"/>',
        f'<g clip-path="url(#window)"><rect x="{wx}" y="{wy}" width="{num(win_w)}" '
        f'height="{BAR}" fill="{TERM["bar"]}"/>'
        f'<rect x="{wx}" y="{wy + BAR - 1}" width="{num(win_w)}" height="1" fill="{TERM["edge"]}"/>',
    ]
    for n, dot in enumerate(TERM["dots"]):
        body.append(f'<circle cx="{wx + 18 + n * 20}" cy="{wy + BAR / 2}" r="6" fill="{dot}"/>')
    titles = [(sx + screen_w / 2, scene.get("window", "sweet"))]
    if scene.get("rex"):
        # Over each pane (with a column between each, as recorded), the last one Sweet's
        panes = [pane_cols for pane_cols, _ in scene.get("panes", [[cols, rows]])]
        names = scene.get("window") or [""] * (len(panes) - 1) + ["sweet"]
        if len(names) != len(panes):
            raise ValueError(f"{scene['id']} has {len(panes)} panes and {len(names)} titles")
        starts = [sum(panes[:n]) + n for n in range(len(panes))]
        titles = [
            (sx + (start + pane_cols / 2) * CELL_W, name)
            for start, pane_cols, name in zip(starts, panes, names, strict=True)
        ]
    if chat_cols:
        divider = wx + PAD + chat_w + PAD
        body.append(
            f'<rect x="{num(divider)}" y="{wy + BAR}" width="1" height="{num(win_h - BAR)}" '
            f'fill="{TERM["edge"]}"/>'
        )
        titles.append((wx + PAD + chat_w / 2, "claude"))
    for cx, title in titles:
        body.append(
            f'<text x="{num(cx)}" y="{num(wy + BAR / 2 + 4.5)}" class="title" '
            f'text-anchor="middle">{text(title)}</text>'
        )
    body.append("</g>")

    # The screen, and the shell before it
    body.append(f'<g transform="translate({num(sx)},{num(sy)})"><g shape-rendering="crispEdges">')
    if scene.get("prompt"):
        shell, _ = _shell(scene["prompt"], tl, colors, glyphs)
        body += shell
    body += _screen(capture, offset, tl, lines, poster)
    body.append("</g>")
    body += _highlights(capture, offset, tl, poster_step)
    body.append("</g>")
    if chat_cols:
        body.append(f'<g transform="translate({num(wx + PAD)},{num(sy)})">')
        body += _chat(scene, capture, chat_cols, rows, tl, colors, glyphs, offset, poster)
        body.append("</g>")

    body += _captions(capture, offset, tl, t, wx, wy + win_h + 18, win_w, glyphs, poster_step)
    body[0] = body[0].replace("{rows}", "".join(lines.defs))

    css = (
        glyphs.css()
        + f"text{{font-family:{MONO};font-size:14px;white-space:pre;font-variant-ligatures:none}}"
        f".B{{font-weight:700}}.I{{font-style:italic}}"
        f".m{{font-size:12px}}.cap{{font-family:{SANS};font-size:15px;font-weight:500}}"
        f".title{{font-family:{SANS};font-size:13px;fill:{TERM['title']}}}"
        f".cursor{{fill:{TERM['fg']}}}"
        f".hl{{fill:{PINK};fill-opacity:.1;stroke:{PINK};stroke-width:2}}"
        f".progress{{transform-box:fill-box;transform-origin:left;"
        f"animation:progress {num(tl.duration)}s linear infinite}}"
        "@keyframes progress{from{transform:scaleX(0)}to{transform:scaleX(1)}}"
        + colors.css()
        + tl.css()
    )
    return svg(t, width, height, scene.get("alt", scene["title"]), css, body)
